//! meta (JSON) を読み、検証済みのグラフとメタデータにする。
//!
//! 知らないキーは、最上位と `provenance` (情報だけの節) では無視し、ほかの節では拒む。意味を変える
//! キーを古い読み手が黙って読み飛ばさないように。意味のある値には既定値を置かず、すべて必須にする。

use std::collections::HashSet;

use miwake_core::{Error, Result};
use serde_json::{Map, Value};

use crate::format::{self, ALIGN, Container};
use crate::graph::{Constant, Graph, MAX_RANK, MAX_VALUE_ELEMENTS, Node, Ref, Weights};
use crate::kernels::widen;
use crate::meta::{
    ClassTable, ColorConversion, ConverterInfo, DetectionSpec, Dim, GoldenMap, GoldenRecord,
    GoldenSpec, InputSpec, ModelKind, ModelMeta, Normalize, OutputSpec, OutputValues, Provenance,
    RecognitionSpec, Resize, SourceFile, Symbol, Tolerance, ValueSpec,
};
use crate::op::{Activation, Binary, Conv2d, Op, Pool2d, PoolKind, Unary};

/// 窓・ストライド・埋め草の上限 (あふれの心配をなくすため)。
const MAX_WINDOW: u64 = 1 << 16;
/// 記号の値の上限。
const MAX_SYMBOL_VALUE: u64 = 1 << 20;

const OP_FEATURES: &[&str] = &[
    "gelu",
    "hard_sigmoid",
    "global_avg_pool2d",
    "relu",
    "resize_nearest2d",
];

pub(crate) struct Parsed {
    pub graph: Graph,
    pub meta: ModelMeta,
}

/// 検証済みの区間から、グラフとメタデータを作る。
pub(crate) fn parse(container: &Container<'_>) -> Result<Parsed> {
    let mut root = Obj::new("meta", &container.meta, false)?;

    // 必須の機能を最初に見る。新しい機能を使うモデルは、ほかの検査より先にその旨を報告する
    let mut features = HashSet::new();
    for f in root.req("required_features")?.array()? {
        let name = f.str().unwrap_or("?");
        if OP_FEATURES.contains(&name) || name == "ocr.detection.db" {
            features.insert(name);
            continue;
        }
        return Err(Error::unsupported(format!(
            "the model requires the feature {name:?}, which this reader does not support; \
             use a newer miwake"
        )));
    }
    let kind_name = root.req("kind")?.str()?;
    let kind = ModelKind::parse(kind_name)
        .ok_or_else(|| Error::unsupported(format!("unknown model kind {kind_name:?}")))?;

    let symbols = root
        .req("symbols")?
        .array()?
        .into_iter()
        .map(parse_symbol)
        .collect::<Result<Vec<_>>>()?;
    let values = root
        .req("values")?
        .array()?
        .into_iter()
        .map(|v| parse_value(v, symbols.len()))
        .collect::<Result<Vec<_>>>()?;
    let tensors = parse_tensors(root.req("tensors")?, container.data)?;
    let nodes = root
        .req("nodes")?
        .array()?
        .into_iter()
        .map(|n| parse_node(n, symbols.len(), &features))
        .collect::<Result<Vec<_>>>()?;
    let input = single_id(root.req("inputs")?)?;
    let output = single_id(root.req("outputs")?)?;
    let recognition_field = root.opt("recognition");
    let detection_field = root.opt("detection");
    let golden_field = root.req("golden")?;
    let provenance = parse_provenance(root.req("provenance")?)?;
    root.finish()?;

    let parameters = tensors.iter().map(|t| t.data.len()).sum();
    let node_count = nodes.len();
    let mut graph = Graph {
        packed_rhs: None,
        symbols,
        values,
        tensors,
        nodes,
        input,
        output,
        frees: Vec::new(),
        last_use: Vec::new(),
    };
    graph.validate()?;

    let recognition = match (kind, recognition_field) {
        (ModelKind::OcrDetectionDb, None) => None,
        (ModelKind::OcrDetectionDb, Some(f)) => {
            return Err(invalid(
                &f.path,
                "unexpected recognition metadata in a detection model",
            ));
        }
        (ModelKind::OcrRecognitionCtc, Some(f)) => Some(parse_recognition(f, &graph)?),
        (ModelKind::OcrRecognitionCtc, None) => {
            return Err(Error::decode(format!(
                "invalid metadata: meta.recognition is required for kind {:?}",
                kind.name()
            )));
        }
    };
    let detection = match (kind, detection_field) {
        (ModelKind::OcrDetectionDb, Some(f)) if features.contains("ocr.detection.db") => {
            Some(parse_detection(f, &graph)?)
        }
        (ModelKind::OcrDetectionDb, _) => {
            return Err(invalid(
                "meta.detection",
                "DB detection needs its required feature and preprocessing metadata",
            ));
        }
        (ModelKind::OcrRecognitionCtc, _) => None,
    };
    let golden = parse_golden(golden_field, &graph, kind)?;

    let meta = ModelMeta {
        version: (container.major, container.minor),
        kind,
        symbols: graph.symbols.clone(),
        input: graph.values[graph.input].clone(),
        output: graph.values[graph.output].clone(),
        recognition,
        detection,
        provenance,
        golden,
        nodes: node_count,
        parameters,
    };
    Ok(Parsed { graph, meta })
}

// ---------------------------------------------------------------------------------------------
// JSON の取り出し
// ---------------------------------------------------------------------------------------------

fn invalid(path: &str, what: impl std::fmt::Display) -> Error {
    Error::decode(format!("invalid metadata: {path}: {what}"))
}

/// JSON の値と、その場所 (エラーの表示用)。
struct Owned<'a> {
    path: String,
    value: &'a Value,
}

impl<'a> Owned<'a> {
    fn array(&self) -> Result<Vec<Owned<'a>>> {
        let items = self
            .value
            .as_array()
            .ok_or_else(|| invalid(&self.path, "expected an array"))?;
        Ok(items
            .iter()
            .enumerate()
            .map(|(i, value)| Owned {
                path: format!("{}[{i}]", self.path),
                value,
            })
            .collect())
    }

    fn obj(&self, strict: bool) -> Result<Obj<'a>> {
        Obj::new(&self.path, self.value, strict)
    }

    fn str(&self) -> Result<&'a str> {
        self.value
            .as_str()
            .ok_or_else(|| invalid(&self.path, "expected a string"))
    }

    fn u64(&self) -> Result<u64> {
        self.value
            .as_u64()
            .ok_or_else(|| invalid(&self.path, "expected a non-negative integer"))
    }

    fn usize_max(&self, max: u64) -> Result<usize> {
        let v = self.u64()?;
        if v > max {
            return Err(invalid(&self.path, format!("{v} is larger than {max}")));
        }
        usize::try_from(v).map_err(|_| invalid(&self.path, "does not fit in usize"))
    }

    /// 値・テンソル・記号・クラスの番号 (`u32` の範囲)。
    fn index(&self) -> Result<usize> {
        self.usize_max(u32::MAX as u64)
    }

    fn i64(&self) -> Result<i64> {
        self.value
            .as_i64()
            .ok_or_else(|| invalid(&self.path, "expected an integer"))
    }

    /// 有限の `f32`。JSON の数を最も近い `f32` に丸める (書き手は `f32` の値をそのまま書く)。
    fn f32(&self) -> Result<f32> {
        let v = self
            .value
            .as_f64()
            .ok_or_else(|| invalid(&self.path, "expected a number"))?;
        let f = v as f32;
        if !f.is_finite() {
            return Err(invalid(&self.path, "expected a finite f32 value"));
        }
        Ok(f)
    }

    /// 知らない名前 `name` (種類は `what`) の誤り。新しい読み手が要る形式として報告する。
    fn unknown(&self, what: &str, name: &str) -> Error {
        Error::unsupported(format!("{}: unknown {what} {name:?}", self.path))
    }

    /// 名前を表 `table` で引く。表にない名前は `unknown` の誤りにする。
    fn choice<T: Copy>(&self, what: &str, table: &[(&str, T)]) -> Result<T> {
        let name = self.str()?;
        table
            .iter()
            .find(|&&(n, _)| n == name)
            .map(|&(_, v)| v)
            .ok_or_else(|| self.unknown(what, name))
    }
}

/// JSON のオブジェクト。読んだキーを覚え、`finish` で残りを調べる。
struct Obj<'a> {
    path: String,
    map: &'a Map<String, Value>,
    used: HashSet<&'a str>,
    strict: bool,
}

impl<'a> Obj<'a> {
    fn new(path: &str, value: &'a Value, strict: bool) -> Result<Obj<'a>> {
        let map = value
            .as_object()
            .ok_or_else(|| invalid(path, "expected an object"))?;
        Ok(Obj {
            path: path.to_string(),
            map,
            used: HashSet::new(),
            strict,
        })
    }

    fn opt(&mut self, key: &'a str) -> Option<Owned<'a>> {
        let value = self.map.get(key)?;
        self.used.insert(key);
        Some(Owned {
            path: format!("{}.{key}", self.path),
            value,
        })
    }

    fn req(&mut self, key: &'a str) -> Result<Owned<'a>> {
        self.opt(key)
            .ok_or_else(|| invalid(&self.path, format!("the key {key:?} is required")))
    }

    /// 厳格な節では、読まなかったキーを拒む。
    fn finish(self) -> Result<()> {
        if !self.strict {
            return Ok(());
        }
        match self.map.keys().find(|k| !self.used.contains(k.as_str())) {
            Some(k) => Err(Error::unsupported(format!(
                "unknown metadata key {}.{k} (the model may need a newer reader)",
                self.path
            ))),
            None => Ok(()),
        }
    }
}

fn single_id(field: Owned<'_>) -> Result<usize> {
    let items = field.array()?;
    if items.len() != 1 {
        return Err(invalid(
            &field.path,
            format!("exactly one entry is required, not {}", items.len()),
        ));
    }
    items[0].index()
}

fn pair(field: &Owned<'_>, min: u64) -> Result<[usize; 2]> {
    fixed::<2>(field, min)
}

fn fixed<const N: usize>(field: &Owned<'_>, min: u64) -> Result<[usize; N]> {
    let items = field.array()?;
    if items.len() != N {
        return Err(invalid(&field.path, format!("expected {N} integers")));
    }
    let mut out = [0usize; N];
    for (slot, item) in out.iter_mut().zip(&items) {
        let v = item.usize_max(MAX_WINDOW)?;
        if (v as u64) < min {
            return Err(invalid(&item.path, format!("must be at least {min}")));
        }
        *slot = v;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// 記号・値・テンソル
// ---------------------------------------------------------------------------------------------

fn parse_symbol(field: Owned<'_>) -> Result<Symbol> {
    let mut o = field.obj(true)?;
    let name = o.req("name")?.str()?.to_string();
    let min = o.req("min")?.usize_max(MAX_SYMBOL_VALUE)?;
    let max = o.req("max")?.usize_max(MAX_SYMBOL_VALUE)?;
    let multiple_of = o.req("multiple_of")?.usize_max(MAX_SYMBOL_VALUE)?;
    o.finish()?;
    if name.is_empty() || min == 0 || max < min || multiple_of == 0 {
        return Err(invalid(
            &field.path,
            "needs a name, 1 <= min <= max and multiple_of >= 1",
        ));
    }
    let symbol = Symbol {
        name,
        min,
        max,
        multiple_of,
    };
    if symbol.values().next().is_none() {
        return Err(invalid(&field.path, "no value satisfies the constraints"));
    }
    Ok(symbol)
}

/// 次元。0 以上の整数か、`{"sym", "mul", "add", "div"}` (すべて必須)。
fn parse_dim(field: &Owned<'_>, nsymbols: usize) -> Result<Dim> {
    if field.value.is_object() {
        let mut o = field.obj(true)?;
        let symbol = o.req("sym")?.index()?;
        let mul = o.req("mul")?.i64()?;
        let add = o.req("add")?.i64()?;
        let div = o.req("div")?.i64()?;
        o.finish()?;
        if symbol >= nsymbols {
            return Err(invalid(
                &field.path,
                format!("refers to unknown symbol {symbol}"),
            ));
        }
        if mul < 0 || div < 1 {
            return Err(invalid(&field.path, "needs mul >= 0 and div >= 1"));
        }
        Ok(Dim::Expr {
            symbol,
            mul,
            add,
            div,
        })
    } else {
        let c = field.usize_max(MAX_VALUE_ELEMENTS)?;
        Ok(Dim::Const(c as i64))
    }
}

fn parse_value(field: Owned<'_>, nsymbols: usize) -> Result<ValueSpec> {
    let mut o = field.obj(true)?;
    let name = o.req("name")?.str()?.to_string();
    let shape = o.req("shape")?;
    o.finish()?;
    let dims = shape
        .array()?
        .iter()
        .map(|d| parse_dim(d, nsymbols))
        .collect::<Result<Vec<_>>>()?;
    if dims.len() > MAX_RANK {
        return Err(invalid(&shape.path, format!("rank is above {MAX_RANK}")));
    }
    Ok(ValueSpec { name, dims })
}

/// この要素の数以上の `f16` のテンソルは、`f16` のまま持つ (読む演算が動くときに `f32` に広げる)。
const COMPACT_HALF_MIN_ELEMENTS: u64 = 4096;

/// テンソルを読む。`f16` は [`COMPACT_HALF_MIN_ELEMENTS`] 要素以上なら `f16` のまま持ち、ほかは
/// `f32` で持つ。payload は ID 順に、64 バイト境界で隙間なく並ぶ (正準形)。
fn parse_tensors(field: Owned<'_>, data: &[u8]) -> Result<Vec<Constant>> {
    let mut end: u64 = 0;
    let mut out = Vec::new();
    for item in field.array()? {
        let (constant, stop) = parse_tensor(&item, data, end)?;
        out.push(constant);
        end = stop;
    }
    if end != data.len() as u64 {
        return Err(Error::decode(format!(
            "invalid metadata: the tensors end at byte {end} of the payload but it has {} bytes",
            data.len()
        )));
    }
    Ok(out)
}

/// テンソルを 1 つ読む。`end` は前のテンソルの終わり (payload の中の位置)。読んだテンソルと、
/// その終わりを返す。
fn parse_tensor(item: &Owned<'_>, data: &[u8], end: u64) -> Result<(Constant, u64)> {
    let mut o = item.obj(true)?;
    o.req("name")?.str()?;
    let dtype = o.req("dtype")?;
    let shape_field = o.req("shape")?;
    let offset = o.req("offset")?.u64()?;
    let length = o.req("length")?.u64()?;
    o.finish()?;

    let width = dtype.choice("tensor dtype", &[("f16", 2u64), ("f32", 4)])?;
    let dims = shape_field.array()?;
    if dims.len() > MAX_RANK {
        return Err(invalid(
            &shape_field.path,
            format!("rank is above {MAX_RANK}"),
        ));
    }
    let mut shape = Vec::with_capacity(dims.len());
    let mut count: u64 = 1;
    for d in &dims {
        let n = d.u64()?;
        count = count
            .checked_mul(n)
            .ok_or_else(|| invalid(&shape_field.path, "the element count overflows"))?;
        shape.push(n);
    }
    let expected = count
        .checked_mul(width)
        .ok_or_else(|| invalid(&item.path, "the byte length overflows"))?;
    if length != expected {
        return Err(invalid(
            &item.path,
            format!("length is {length} bytes but the shape needs {expected}"),
        ));
    }
    let start = format::align_up(end).ok_or_else(|| invalid(&item.path, "offset overflows"))?;
    if offset != start {
        return Err(invalid(
            &item.path,
            format!(
                "offset must be {start} (tensors are packed in order at {ALIGN}-byte boundaries)"
            ),
        ));
    }
    let stop = offset
        .checked_add(length)
        .filter(|&s| s <= data.len() as u64)
        .ok_or_else(|| invalid(&item.path, "the tensor runs past the end of the payload"))?;
    if data[end as usize..offset as usize].iter().any(|&b| b != 0) {
        return Err(invalid(&item.path, "padding before the tensor is not zero"));
    }
    // 長さは要素の幅の倍数であることを確かめてある
    let weights = decode_weights(&data[offset as usize..stop as usize], width, count);
    if !weights.all_finite() {
        return Err(invalid(&item.path, "contains a non-finite value"));
    }
    let shape = shape
        .into_iter()
        .map(|n| usize::try_from(n).map_err(|_| invalid(&shape_field.path, "too large")))
        .collect::<Result<Vec<_>>>()?;
    let constant = Constant {
        shape,
        data: weights,
    };
    Ok((constant, stop))
}

/// payload のバイト列 (幅 `width` バイトの要素が `count` 個) を値にする。`f16` は
/// [`COMPACT_HALF_MIN_ELEMENTS`] 個以上なら `f16` のまま持ち、少なければ `f32` に広げる。
fn decode_weights(bytes: &[u8], width: u64, count: u64) -> Weights {
    if width == 2 && count >= COMPACT_HALF_MIN_ELEMENTS {
        let halves = bytes.as_chunks::<2>().0.iter();
        Weights::Half(
            halves
                .map(|&b| half::f16::from_bits(u16::from_le_bytes(b)))
                .collect(),
        )
    } else if width == 2 {
        let halves = bytes.as_chunks::<2>().0.iter();
        Weights::Float(
            halves
                .map(|&b| widen::scalar(u16::from_le_bytes(b)))
                .collect(),
        )
    } else {
        let floats = bytes.as_chunks::<4>().0.iter();
        Weights::Float(floats.map(|&b| f32::from_le_bytes(b)).collect())
    }
}

// ---------------------------------------------------------------------------------------------
// ノード
// ---------------------------------------------------------------------------------------------

fn parse_ref(field: &Owned<'_>) -> Result<Ref> {
    let mut o = field.obj(true)?;
    let value = o.opt("value");
    let tensor = o.opt("tensor");
    o.finish()?;
    match (value, tensor) {
        (Some(v), None) => Ok(Ref::Value(v.index()?)),
        (None, Some(t)) => Ok(Ref::Tensor(t.index()?)),
        _ => Err(invalid(
            &field.path,
            "expected exactly one of \"value\" and \"tensor\"",
        )),
    }
}

fn parse_node(field: Owned<'_>, nsymbols: usize, features: &HashSet<&str>) -> Result<Node> {
    let mut o = field.obj(true)?;
    let name = o.req("name")?.str()?.to_string();
    let op_field = o.req("op")?;
    let inputs = o
        .req("inputs")?
        .array()?
        .iter()
        .map(parse_ref)
        .collect::<Result<Vec<_>>>()?;
    let output = o.req("output")?.index()?;
    let params = o.req("params")?;
    o.finish()?;

    let mut p = params.obj(true)?;
    let op_name = op_field.str()?;
    if OP_FEATURES.contains(&op_name) && !features.contains(op_name) {
        return Err(invalid(
            &op_field.path,
            format!("{op_name} must be declared in required_features"),
        ));
    }
    let op = match op_name {
        "conv2d" => Op::Conv2d(parse_conv2d(&mut p)?),
        name @ ("max_pool2d" | "avg_pool2d") => {
            let kind = if name == "max_pool2d" {
                PoolKind::Max
            } else {
                PoolKind::Avg
            };
            let pool = Pool2d {
                kernel: pair(&p.req("kernel")?, 1)?,
                stride: pair(&p.req("stride")?, 1)?,
                pad: fixed::<4>(&p.req("pad")?, 0)?,
            };
            Op::Pool2d(kind, pool)
        }
        "matmul" => Op::MatMul,
        "layer_norm" => {
            let axis = parse_axis(&mut p)?;
            let eps = p.req("epsilon")?;
            let epsilon = eps.f32()?;
            if epsilon <= 0.0 {
                return Err(invalid(&eps.path, "must be positive"));
            }
            Op::LayerNorm { axis, epsilon }
        }
        "softmax" => Op::Softmax {
            axis: parse_axis(&mut p)?,
        },
        "reshape" => Op::Reshape,
        "transpose" => Op::Transpose {
            perm: parse_perm(&p.req("perm")?)?,
        },
        "concat" => Op::Concat {
            axis: parse_axis(&mut p)?,
        },
        "slice" => parse_slice(&mut p, nsymbols)?,
        "add" => Op::Binary(Binary::Add),
        "mul" => Op::Binary(Binary::Mul),
        "sigmoid" => Op::Unary(Unary::Sigmoid),
        "resize_nearest2d" => Op::ResizeNearest2d {
            scale: pair(&p.req("scale")?, 1)?,
        },
        "relu" => Op::Unary(Unary::Relu),
        "gelu" => Op::Unary(Unary::Gelu),
        "hard_sigmoid" => Op::Unary(Unary::HardSigmoid {
            alpha: p.req("alpha")?.f32()?,
            beta: p.req("beta")?.f32()?,
        }),
        "global_avg_pool2d" => Op::GlobalAvgPool2d,
        other => return Err(op_field.unknown("operator", other)),
    };
    p.finish()?;
    Ok(Node {
        name,
        op,
        inputs,
        output,
    })
}

/// 演算の引数のうち、軸 (`axis`)。
fn parse_axis(p: &mut Obj<'_>) -> Result<usize> {
    p.req("axis")?.usize_max(MAX_RANK as u64)
}

/// 畳み込みの引数。
fn parse_conv2d(p: &mut Obj<'_>) -> Result<Conv2d> {
    let stride = pair(&p.req("stride")?, 1)?;
    let pad = fixed::<4>(&p.req("pad")?, 0)?;
    let groups = p.req("groups")?.usize_max(MAX_VALUE_ELEMENTS)?;
    let activation = p.req("activation")?.choice(
        "activation",
        &[("none", Activation::None), ("relu", Activation::Relu)],
    )?;
    if groups == 0 {
        return Err(invalid(&p.path, "groups must be at least 1"));
    }
    Ok(Conv2d {
        stride,
        pad,
        groups,
        activation,
    })
}

/// 軸の並べ替え。`0..perm.len()` の並べ替えであること。
fn parse_perm(field: &Owned<'_>) -> Result<Vec<usize>> {
    let perm = field
        .array()?
        .iter()
        .map(|v| v.usize_max(MAX_RANK as u64))
        .collect::<Result<Vec<_>>>()?;
    let mut seen = [false; MAX_RANK + 1];
    let is_perm = perm.len() <= MAX_RANK
        && perm
            .iter()
            .all(|&a| a < perm.len() && !std::mem::replace(&mut seen[a], true));
    if !is_perm {
        return Err(invalid(&field.path, "is not a permutation"));
    }
    Ok(perm)
}

/// 切り出しの引数 (軸、始め、終わり、間隔)。
fn parse_slice(p: &mut Obj<'_>, nsymbols: usize) -> Result<Op> {
    let axis = parse_axis(p)?;
    let start = parse_dim(&p.req("start")?, nsymbols)?;
    let end = parse_dim(&p.req("end")?, nsymbols)?;
    let s = p.req("step")?;
    let step = s.usize_max(MAX_VALUE_ELEMENTS)?;
    if step == 0 {
        return Err(invalid(&s.path, "must be at least 1"));
    }
    Ok(Op::Slice {
        axis,
        start,
        end,
        step,
    })
}

// ---------------------------------------------------------------------------------------------
// 文字認識・golden・出自
// ---------------------------------------------------------------------------------------------

fn parse_recognition(field: Owned<'_>, graph: &Graph) -> Result<RecognitionSpec> {
    let mut o = field.obj(true)?;
    let input_field = o.req("input")?;
    let output_field = o.req("output")?;
    let classes_field = o.req("classes")?;
    o.finish()?;
    let input = parse_input_spec(&input_field, graph)?;
    let output = parse_output_spec(&output_field)?;
    let classes = parse_class_table(&classes_field, output.blank, graph)?;
    Ok(RecognitionSpec {
        input,
        output,
        classes,
    })
}

/// 前処理の規則。グラフの入力は `[1, channels, height, W]` で、W は記号そのもの。
fn parse_input_spec(field: &Owned<'_>, graph: &Graph) -> Result<InputSpec> {
    let mut i = field.obj(true)?;
    let channels = i.req("channels")?.usize_max(MAX_WINDOW)?;
    let height = i.req("height")?.usize_max(MAX_WINDOW)?;
    let color = i.req("color")?.choice(
        "color conversion",
        &[("gray_bt601_q8", ColorConversion::GrayBt601Q8)],
    )?;
    let resize = i.req("resize")?.choice(
        "resize rule",
        &[("bilinear_asymmetric", Resize::BilinearAsymmetric)],
    )?;
    let mut n = i.req("normalize")?.obj(true)?;
    let normalize = Normalize {
        scale: n.req("scale")?.f32()?,
        offset: n.req("offset")?.f32()?,
    };
    n.finish()?;
    let pad_value = i.req("pad_value")?.f32()?;
    i.finish()?;

    let dims = &graph.values[graph.input].dims;
    let width_symbol = match dims.as_slice() {
        [Dim::Const(1), Dim::Const(c), Dim::Const(h), w]
            if *c == channels as i64 && *h == height as i64 =>
        {
            w.as_symbol()
        }
        _ => None,
    }
    .ok_or_else(|| {
        invalid(
            &field.path,
            format!(
                "the graph input must be [1, {channels}, {height}, W] with W a symbol, not {dims:?}"
            ),
        )
    })?;
    let width = &graph.symbols[width_symbol];
    // 前処理で決める入力の幅 (InputSpec::input_width) が、いつも受ける幅になるように
    if !(width.min.is_multiple_of(width.multiple_of) && width.max.is_multiple_of(width.multiple_of))
    {
        return Err(invalid(
            &field.path,
            format!(
                "the width limits {}..={} must be multiples of {}",
                width.min, width.max, width.multiple_of
            ),
        ));
    }
    Ok(InputSpec {
        channels,
        height,
        min_width: width.min,
        max_width: width.max,
        width_multiple: width.multiple_of,
        color,
        resize,
        normalize,
        pad_value,
    })
}

/// 出力の意味 (値の種類と blank のクラス)。
fn parse_output_spec(field: &Owned<'_>) -> Result<OutputSpec> {
    let mut out = field.obj(true)?;
    let values = out.req("values")?.choice(
        "output values",
        &[
            ("probabilities", OutputValues::Probabilities),
            ("logits", OutputValues::Logits),
            ("log_probabilities", OutputValues::LogProbabilities),
        ],
    )?;
    let blank = out.req("blank")?.index()?;
    out.finish()?;
    Ok(OutputSpec { values, blank })
}

/// クラスの表。null は blank のクラス `blank` だけで、クラスの数はグラフの出力 `[1, T, C]` の C。
fn parse_class_table(field: &Owned<'_>, blank: usize, graph: &Graph) -> Result<ClassTable> {
    let mut labels = Vec::new();
    for item in field.array()? {
        match item.value {
            Value::Null => labels.push(None),
            Value::String(s) if !s.is_empty() => labels.push(Some(s.clone())),
            _ => return Err(invalid(&item.path, "expected a non-empty string or null")),
        }
    }
    let nulls: Vec<usize> = (0..labels.len()).filter(|&i| labels[i].is_none()).collect();
    if nulls != [blank] {
        return Err(invalid(
            &field.path,
            format!("the blank class {blank} must be the only null entry"),
        ));
    }
    match graph.values[graph.output].dims.as_slice() {
        [Dim::Const(1), _, Dim::Const(c)] if *c == labels.len() as i64 => {}
        dims => {
            return Err(invalid(
                &field.path,
                format!(
                    "{} classes do not match the graph output {dims:?} (expected [1, T, {}])",
                    labels.len(),
                    labels.len()
                ),
            ));
        }
    }
    Ok(ClassTable { labels, blank })
}

fn parse_detection(field: Owned<'_>, graph: &Graph) -> Result<DetectionSpec> {
    let mut spec = field.obj(true)?;
    for (key, expected) in [
        ("color", "bgr"),
        ("normalize", "imagenet_255"),
        ("resize", "bilinear_half_pixel_round32"),
        ("output", "probability_map"),
    ] {
        let item = spec.req(key)?;
        if item.str()? != expected {
            return Err(invalid(&item.path, format!("expected {expected:?}")));
        }
    }
    spec.finish()?;
    let [height, width] = graph.symbols.as_slice() else {
        return Err(invalid(
            &field.path,
            "detection needs height and width symbols",
        ));
    };
    if height.multiple_of != 32 || width.multiple_of != 32 {
        return Err(invalid(
            &field.path,
            "detection dimensions must be multiples of 32",
        ));
    }
    for (id, channels) in [(graph.input, 3), (graph.output, 1)] {
        let dims = &graph.values[id].dims;
        if !matches!(dims.as_slice(), [Dim::Const(1),Dim::Const(c),h,w]
            if *c == channels && h.as_symbol()==Some(0) && w.as_symbol()==Some(1))
        {
            return Err(invalid(
                &field.path,
                "detection needs [1,3,H,W] input and [1,1,H,W] output",
            ));
        }
    }
    Ok(DetectionSpec {
        height: height.clone(),
        width: width.clone(),
    })
}

fn parse_golden_map(item: Owned<'_>, graph: &Graph) -> Result<GoldenMap> {
    let mut r = item.obj(true)?;
    let seed = r.req("seed")?.usize_max(u32::MAX as u64)? as u32;
    let dims = r.req("symbols")?.array()?;
    let [h, w] = dims.as_slice() else {
        return Err(invalid(&item.path, "expected [H,W]"));
    };
    let size = [
        h.usize_max(MAX_SYMBOL_VALUE)?,
        w.usize_max(MAX_SYMBOL_VALUE)?,
    ];
    if !size.iter().zip(&graph.symbols).all(|(&n, s)| s.accepts(n)) {
        return Err(invalid(&item.path, "unsupported detection dimensions"));
    }
    let shape = r
        .req("output_shape")?
        .array()?
        .iter()
        .map(|n| n.usize_max(MAX_VALUE_ELEMENTS))
        .collect::<Result<Vec<_>>>()?;
    let pixels = r.req("probabilities")?.array()?;
    r.finish()?;
    if shape != [1, 1, size[0], size[1]] || size[0].checked_mul(size[1]) != Some(pixels.len()) {
        return Err(invalid(
            &item.path,
            "detection map shape or length mismatch",
        ));
    }
    let probabilities = pixels
        .iter()
        .map(|p| {
            let v = p.f32()?;
            if !(0.0..=1.0).contains(&v) {
                return Err(invalid(&p.path, "expected a probability"));
            }
            Ok(v)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(GoldenMap {
        seed,
        size,
        probabilities,
    })
}

fn parse_golden(field: Owned<'_>, graph: &Graph, kind: ModelKind) -> Result<GoldenSpec> {
    let mut o = field.obj(true)?;
    let tol_field = o.req("tolerance")?;
    let records_field = o.req("records")?;
    o.finish()?;
    let tolerance = parse_tolerance(&tol_field)?;

    if kind == ModelKind::OcrDetectionDb {
        let maps = records_field
            .array()?
            .into_iter()
            .map(|r| parse_golden_map(r, graph))
            .collect::<Result<Vec<_>>>()?;
        if maps.is_empty() {
            return Err(invalid(
                &records_field.path,
                "at least one record is required",
            ));
        }
        return Ok(GoldenSpec {
            tolerance,
            maps,
            records: Vec::new(),
        });
    }
    // 文字認識の golden の入力は記号 1 つ (幅) で決まる
    let width_symbol = match graph.values[graph.input].dims.as_slice() {
        [.., w] => w.as_symbol(),
        _ => None,
    }
    .filter(|_| graph.symbols.len() == 1)
    .ok_or_else(|| {
        invalid(
            &field.path,
            "golden records need a model whose only symbol is the input width",
        )
    })?;

    let items = records_field.array()?;
    if items.is_empty() {
        return Err(invalid(
            &records_field.path,
            "at least one record is required",
        ));
    }
    let records = items
        .iter()
        .map(|item| parse_golden_record(item, graph, width_symbol, &tolerance))
        .collect::<Result<Vec<_>>>()?;
    Ok(GoldenSpec {
        tolerance,
        records,
        maps: Vec::new(),
    })
}

/// golden の許容誤差。`abs >= 0`、`0 <= rel < 1`。
fn parse_tolerance(field: &Owned<'_>) -> Result<Tolerance> {
    let mut t = field.obj(true)?;
    let tolerance = Tolerance {
        abs: t.req("abs")?.f32()?,
        rel: t.req("rel")?.f32()?,
    };
    t.finish()?;
    if !(tolerance.abs >= 0.0 && (0.0..1.0).contains(&tolerance.rel)) {
        return Err(invalid(&field.path, "needs abs >= 0 and 0 <= rel < 1"));
    }
    Ok(tolerance)
}

/// golden の記録を 1 つ読む。幅はモデルが受ける幅 (記号 `width_symbol` の値)、出力の形は
/// その幅でのモデルの出力 `[1, T, C]` で、T フレームの上位 2 クラスを持つ。
fn parse_golden_record(
    item: &Owned<'_>,
    graph: &Graph,
    width_symbol: usize,
    tolerance: &Tolerance,
) -> Result<GoldenRecord> {
    let mut r = item.obj(true)?;
    let seed = r.req("seed")?.usize_max(u32::MAX as u64)? as u32;
    let width_field = r.req("width")?;
    let width = width_field.usize_max(MAX_SYMBOL_VALUE)?;
    let shape_field = r.req("output_shape")?;
    let output_shape = shape_field
        .array()?
        .iter()
        .map(|d| d.usize_max(MAX_VALUE_ELEMENTS))
        .collect::<Result<Vec<_>>>()?;
    let top2_field = r.req("top2")?;
    r.finish()?;

    if !graph.symbols[width_symbol].accepts(width) {
        return Err(invalid(
            &width_field.path,
            "the width is not accepted by the model",
        ));
    }
    let declared = graph
        .shapes(&[width as i64])
        .map_err(|e| invalid(&item.path, e))?;
    if declared[graph.output] != output_shape {
        return Err(invalid(
            &shape_field.path,
            format!(
                "does not match the model output {:?}",
                declared[graph.output]
            ),
        ));
    }
    let (frames, classes) = match output_shape.as_slice() {
        [1, t, c] => (*t, *c),
        _ => {
            return Err(invalid(
                &shape_field.path,
                "golden needs an output [1, T, C]",
            ));
        }
    };
    let frames_field = top2_field.array()?;
    if frames_field.len() != frames {
        return Err(invalid(
            &top2_field.path,
            format!(
                "{} frames recorded for {frames} output frames",
                frames_field.len()
            ),
        ));
    }
    let top2 = frames_field
        .iter()
        .map(|frame| parse_top2(frame, classes, tolerance))
        .collect::<Result<Vec<_>>>()?;
    Ok(GoldenRecord {
        seed,
        width,
        output_shape,
        top2,
    })
}

/// 1 フレームの上位 2 クラス `[[class, value], [class, value]]`。クラスは `classes` 未満。
fn parse_top2(
    frame: &Owned<'_>,
    classes: usize,
    tolerance: &Tolerance,
) -> Result<[(usize, f32); 2]> {
    let pairs = frame.array()?;
    if pairs.len() != 2 {
        return Err(invalid(&frame.path, "expected two [class, value] pairs"));
    }
    let mut entry = [(0usize, 0f32); 2];
    for (slot, p) in entry.iter_mut().zip(&pairs) {
        let pv = p.array()?;
        if pv.len() != 2 {
            return Err(invalid(&p.path, "expected [class, value]"));
        }
        let class = pv[0].index()?;
        if class >= classes {
            return Err(invalid(&pv[0].path, "class is out of range"));
        }
        *slot = (class, pv[1].f32()?);
    }
    let [(c1, v1), (c2, v2)] = entry;
    // 1 位と 2 位の差が許容幅の和より大きいこと (誤差の範囲で順位が入れ替わらない)
    if c1 == c2 || v1 - v2 <= tolerance.band(v1) + tolerance.band(v2) {
        return Err(invalid(
            &frame.path,
            "the top two classes must differ by more than the tolerance",
        ));
    }
    Ok(entry)
}

fn parse_source(field: Owned<'_>) -> Result<SourceFile> {
    let mut o = field.obj(false)?;
    let path = o.req("path")?.str()?.to_string();
    let sha = o.req("sha256")?;
    let sha256 = sha.str()?.to_string();
    if sha256.len() != 64
        || !sha256
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(invalid(&sha.path, "expected 64 lowercase hex digits"));
    }
    Ok(SourceFile { path, sha256 })
}

fn parse_provenance(field: Owned<'_>) -> Result<Provenance> {
    let mut o = field.obj(false)?;
    let repository = o
        .opt("repository")
        .map(|f| f.str().map(str::to_string))
        .transpose()?;
    let revision = o
        .opt("revision")
        .map(|f| f.str().map(str::to_string))
        .transpose()?;
    let model = parse_source(o.req("model")?)?;
    let charset = o.opt("charset").map(parse_source).transpose()?;
    let license = o.req("license")?.str()?.to_string();
    let conv_field = o.req("converter")?;
    let mut c = conv_field.obj(false)?;
    let name = c.req("name")?.str()?.to_string();
    let version = c.req("version")?.str()?.to_string();
    let options_field = c.req("options")?;
    if !options_field.value.is_object() {
        return Err(invalid(&options_field.path, "expected an object"));
    }
    let options = options_field.value.to_string();
    Ok(Provenance {
        repository,
        revision,
        model,
        charset,
        license,
        converter: ConverterInfo {
            name,
            version,
            options,
        },
    })
}

#[cfg(test)]
mod tests {
    use miwake_core::{ErrorKind, Execution};
    use serde_json::json;

    use super::*;
    use crate::exec;
    use crate::golden;
    use crate::kernels::Kernel;
    use crate::kernels::testutil::{fast_kernels, same_bits};
    use crate::testutil::{TINY, container, halves};

    /// 小さなモデルに、1 次元の定数 `[count]` (型 `dtype`、中身 `bytes`) を足したファイル。定数の先頭の
    /// クラスの数だけの要素を切り出し、出力の softmax の手前で足す (グラフの検証が通るように)。
    fn tiny_with_constant(dtype: &str, count: usize, bytes: &[u8]) -> Vec<u8> {
        let (mut meta, mut payload) = container::split(TINY);
        let offset = payload.len().next_multiple_of(64);
        payload.resize(offset, 0);
        payload.extend_from_slice(bytes);
        let tensor = meta["tensors"].as_array().unwrap().len();
        meta["tensors"].as_array_mut().unwrap().push(json!({
            "name": "extra",
            "dtype": dtype,
            "shape": [count],
            "offset": offset,
            "length": bytes.len(),
        }));
        let classes = meta["recognition"]["classes"].as_array().unwrap().len();
        let last = meta["nodes"].as_array().unwrap().len() - 1;
        assert_eq!(meta["nodes"][last]["output"], meta["outputs"][0]);
        let x = meta["nodes"][last]["inputs"][0]["value"].as_u64().unwrap();
        let head = meta["values"].as_array().unwrap().len();
        let sum = head + 1;
        let shape = meta["values"][x as usize]["shape"].clone();
        let values = meta["values"].as_array_mut().unwrap();
        values.push(json!({"name": "extra.head", "shape": [classes]}));
        values.push(json!({"name": "extra.sum", "shape": shape}));
        let nodes = meta["nodes"].as_array_mut().unwrap();
        nodes[last]["inputs"][0] = json!({"value": sum});
        nodes.insert(
            last,
            json!({
                "name": "extra.sum",
                "op": "add",
                "inputs": [{"value": x}, {"value": head}],
                "output": sum,
                "params": {},
            }),
        );
        nodes.insert(
            last,
            json!({
                "name": "extra.head",
                "op": "slice",
                "inputs": [{"tensor": tensor}],
                "output": head,
                "params": {"axis": 0, "start": 0, "end": classes, "step": 1},
            }),
        );
        container::frame(meta, payload)
    }

    /// 読み込みの入口 (コンテナの検証と meta の解析) を通す。
    fn load(file: &[u8]) -> Result<Parsed> {
        parse(&format::parse(file)?)
    }

    /// 足した定数 (最後の定数)。
    fn extra(parsed: &Parsed) -> &Constant {
        parsed.graph.tensors.last().unwrap()
    }

    #[test]
    fn f16_constants_of_4096_elements_or_more_stay_compact() {
        let values = halves(1, 4096);
        let f16_bytes =
            |n: usize| -> Vec<u8> { values[..n].iter().flat_map(|v| v.to_le_bytes()).collect() };
        let mut models = Vec::new();
        for (count, compact) in [(4095, false), (4096, true)] {
            let parsed = load(&tiny_with_constant("f16", count, &f16_bytes(count))).unwrap();
            let t = extra(&parsed);
            assert_eq!(t.shape, [count]);
            // 読み戻した値は、元の f16 の値そのもの
            match &t.data {
                Weights::Float(v) if !compact => {
                    let want: Vec<u32> = values[..count]
                        .iter()
                        .map(|v| v.to_f32().to_bits())
                        .collect();
                    assert_eq!(v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
                }
                Weights::Half(v) if compact => {
                    let want: Vec<u16> = values.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
                }
                _ => panic!("{count} elements are held in the wrong precision"),
            }
            models.push(parsed);
        }
        // 2 つのモデルは同じ値 (先頭の要素) を足すので、出力のビット列も同じ
        let shape = models[0].meta.recognition().unwrap().input.shape(16);
        let x = golden::input(7, &shape);
        for kernel in std::iter::once(Kernel::Reference).chain(fast_kernels()) {
            let [a, b] = [&models[0], &models[1]].map(|m| {
                let mut workspace = crate::Workspace::new();
                exec::run(
                    &m.graph,
                    &x,
                    &Execution::default(),
                    kernel,
                    None,
                    &mut workspace,
                    crate::plan::Budget::Total,
                )
                .unwrap()
            });
            assert_eq!(a.shape(), b.shape());
            assert!(same_bits(a.data(), b.data()), "{kernel:?}");
        }

        // f32 の定数は、要素の数によらず f32 で持つ
        let floats: Vec<u8> = values
            .iter()
            .flat_map(|v| v.to_f32().to_le_bytes())
            .collect();
        let parsed = load(&tiny_with_constant("f32", 4096, &floats)).unwrap();
        let Weights::Float(v) = &extra(&parsed).data else {
            panic!("f32 constants are held as f32");
        };
        assert_eq!(v.len(), values.len());
        assert!(
            v.iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_f32().to_bits())
        );

        // f16 のまま持つ定数でも、有限でない値は拒む
        let tensor = container::split(TINY).0["tensors"]
            .as_array()
            .unwrap()
            .len();
        for bits in [0x7c00u16, 0xfc00, 0x7e00] {
            // 最後の要素
            let mut bytes = f16_bytes(4096);
            let at = bytes.len() - 2;
            bytes[at..].copy_from_slice(&bits.to_le_bytes());
            let err = load(&tiny_with_constant("f16", 4096, &bytes))
                .err()
                .expect("a non-finite value is rejected");
            assert_eq!(err.kind(), ErrorKind::Decode);
            assert_eq!(
                err.to_string(),
                format!("invalid metadata: meta.tensors[{tensor}]: contains a non-finite value")
            );
        }
    }
}
