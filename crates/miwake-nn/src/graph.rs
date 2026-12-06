//! 実行するグラフ。読み込み時に、参照・順序・形・メモリの量をすべて確かめる。
//!
//! 形は、記号 (入力の幅など) が取りうるすべての値で演算ごとに推論し、meta に宣言された形と照合する。
//! 実行時は宣言された形をそのまま使うので、受け付けた入力なら演算の前提が崩れることはない。

use miwake_core::{Error, Result};

use crate::kernels::gemm;
use crate::meta::{Dim, Symbol, ValueSpec};

/// 値とテンソルの軸の数の上限。
pub(crate) const MAX_RANK: usize = 8;
/// 1 つの値 (と作業領域) の要素数の上限。
pub(crate) const MAX_VALUE_ELEMENTS: u64 = 1 << 28;
/// 同時に生きている値と作業領域の要素数の上限。
pub(crate) const MAX_LIVE_ELEMENTS: u64 = 1 << 30;
/// 形を推論する記号の値の組の数の上限。
pub(crate) const MAX_SYMBOL_COMBINATIONS: u64 = 4096;
/// 読み込み時の形の推論の量 (記号の値の組の数 × (ノード数 + 値の数)) の上限。
/// 細工したファイルで読み込みが長くかからないように。
pub(crate) const MAX_SHAPE_CHECKS: u64 = 1 << 26;

/// ノードの入力。グラフの値か、定数のテンソル。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ref {
    Value(usize),
    Tensor(usize),
}

/// 畳み込みの後に掛ける活性化。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    None,
    Relu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Conv2d {
    /// `[縦, 横]`。
    pub stride: [usize; 2],
    /// `[上, 左, 下, 右]`。
    pub pad: [usize; 4],
    pub groups: usize,
    pub activation: Activation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pool2d {
    /// `[縦, 横]`。
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    /// `[上, 左, 下, 右]`。
    pub pad: [usize; 4],
}

/// 演算。意味は `docs/model-format.md` の「演算」の節。
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Op {
    Conv2d(Conv2d),
    MaxPool2d(Pool2d),
    AvgPool2d(Pool2d),
    MatMul,
    LayerNorm {
        axis: usize,
        epsilon: f32,
    },
    Softmax {
        axis: usize,
    },
    Reshape,
    Transpose {
        perm: Vec<usize>,
    },
    Concat {
        axis: usize,
    },
    Slice {
        axis: usize,
        start: Dim,
        end: Dim,
        step: usize,
    },
    Add,
    Mul,
    Sigmoid,
}

impl Op {
    /// meta での名前。
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Op::Conv2d(_) => "conv2d",
            Op::MaxPool2d(_) => "max_pool2d",
            Op::AvgPool2d(_) => "avg_pool2d",
            Op::MatMul => "matmul",
            Op::LayerNorm { .. } => "layer_norm",
            Op::Softmax { .. } => "softmax",
            Op::Reshape => "reshape",
            Op::Transpose { .. } => "transpose",
            Op::Concat { .. } => "concat",
            Op::Slice { .. } => "slice",
            Op::Add => "add",
            Op::Mul => "mul",
            Op::Sigmoid => "sigmoid",
        }
    }

    /// 入力の数の範囲。
    fn arity(&self) -> (usize, usize) {
        match self {
            Op::Conv2d(_) => (2, 3),
            Op::LayerNorm { .. } => (3, 3),
            Op::MatMul | Op::Add | Op::Mul => (2, 2),
            Op::Concat { .. } => (1, usize::MAX),
            _ => (1, 1),
        }
    }
}

pub(crate) struct Node {
    /// 診断用の名前。
    pub name: String,
    pub op: Op,
    pub inputs: Vec<Ref>,
    pub output: usize,
}

/// Large f16 constants stay compact between calls. Other weights are directly usable.
pub(crate) enum Weights {
    Float(Vec<f32>),
    Half(Vec<half::f16>),
}

impl Weights {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Half(v) => v.len(),
        }
    }
}

/// A constant tensor in canonical logical order.
pub(crate) struct Constant {
    pub shape: Vec<usize>,
    pub data: Weights,
}

pub(crate) struct Graph {
    pub packed_rhs: Option<(usize, std::sync::OnceLock<Vec<f32>>)>,
    pub symbols: Vec<Symbol>,
    pub values: Vec<ValueSpec>,
    pub tensors: Vec<Constant>,
    pub nodes: Vec<Node>,
    pub input: usize,
    pub output: usize,
    /// ノードごとに、そのノードの後で要らなくなる値。
    pub frees: Vec<Vec<usize>>,
    /// 値ごとに、最後に読むノードの番号 (グラフの出力は `nodes.len()`)。
    pub last_use: Vec<usize>,
}

/// 推論で起きた食い違い。呼び出し側がノードと記号の値を添えてエラーにする。
type InferResult<T> = std::result::Result<T, String>;

impl Graph {
    /// 参照と順序を確かめ、値の寿命を求め、すべての記号の値で形とメモリの量を確かめる。
    pub(crate) fn validate(&mut self) -> Result<()> {
        self.check_references()?;
        self.compute_lifetimes();
        self.check_shapes()?;
        // One shared panel cache for the largest eligible constant right operand.
        // Never reserve more than 9 MiB per model, regardless of shape or callers.
        self.packed_rhs = self
            .nodes
            .iter()
            .filter_map(|node| {
                if node.op != Op::MatMul {
                    return None;
                }
                let Ref::Tensor(id) = node.inputs[1] else {
                    return None;
                };
                let t = &self.tensors[id];
                let [k, n] = *t.shape.as_slice() else {
                    return None;
                };
                let len = gemm::packed_len(k as u64, n as u64);
                (matches!(t.data, Weights::Half(_)) && k > 0 && n > 0 && len <= (9 << 20) / 4)
                    .then_some((len, id))
            })
            .max()
            .map(|(_, id)| (id, std::sync::OnceLock::new()));
        Ok(())
    }

    /// 参照先、単一代入、トポロジカル順、使われない値とテンソルを確かめる。
    fn check_references(&self) -> Result<()> {
        let nvalues = self.values.len();
        let ntensors = self.tensors.len();
        if self.input >= nvalues {
            return Err(Error::decode(format!(
                "graph input refers to unknown value {}",
                self.input
            )));
        }
        if self.output >= nvalues {
            return Err(Error::decode(format!(
                "graph output refers to unknown value {}",
                self.output
            )));
        }
        let mut written = vec![false; nvalues];
        let mut read = vec![false; nvalues];
        let mut tensor_read = vec![false; ntensors];
        written[self.input] = true;
        for (i, node) in self.nodes.iter().enumerate() {
            let at = || node_label(i, node);
            let (lo, hi) = node.op.arity();
            if node.inputs.len() < lo || node.inputs.len() > hi {
                return Err(Error::decode(format!(
                    "{}: {} takes {} inputs, not {}",
                    at(),
                    node.op.name(),
                    if lo == hi {
                        lo.to_string()
                    } else if hi == usize::MAX {
                        format!("at least {lo}")
                    } else {
                        format!("{lo} to {hi}")
                    },
                    node.inputs.len()
                )));
            }
            for (slot, r) in node.inputs.iter().enumerate() {
                match *r {
                    Ref::Value(v) => {
                        if v >= nvalues {
                            return Err(Error::decode(format!(
                                "{}: input {slot} refers to unknown value {v}",
                                at()
                            )));
                        }
                        if !written[v] {
                            return Err(Error::decode(format!(
                                "{}: input {slot} reads value {v} before it is produced \
                                 (nodes must be in topological order)",
                                at()
                            )));
                        }
                        read[v] = true;
                    }
                    Ref::Tensor(t) => {
                        if t >= ntensors {
                            return Err(Error::decode(format!(
                                "{}: input {slot} refers to unknown tensor {t}",
                                at()
                            )));
                        }
                        tensor_read[t] = true;
                    }
                }
            }
            // 重みと係数は定数に限る (読み込み時に並べ替えや検証ができるように)
            let constant_slots: &[usize] = match node.op {
                Op::Conv2d(_) => &[1, 2],
                Op::LayerNorm { .. } => &[1, 2],
                _ => &[],
            };
            for &slot in constant_slots {
                if let Some(Ref::Value(_)) = node.inputs.get(slot) {
                    return Err(Error::decode(format!(
                        "{}: input {slot} of {} must be a tensor",
                        at(),
                        node.op.name()
                    )));
                }
            }
            if node.output >= nvalues {
                return Err(Error::decode(format!(
                    "{}: output refers to unknown value {}",
                    at(),
                    node.output
                )));
            }
            if written[node.output] {
                return Err(Error::decode(format!(
                    "{}: value {} is written twice (values are single-assignment)",
                    at(),
                    node.output
                )));
            }
            written[node.output] = true;
        }
        if self.output == self.input {
            return Err(Error::decode("graph output is the graph input"));
        }
        for v in 0..nvalues {
            if !written[v] {
                return Err(Error::decode(format!("value {v} is never produced")));
            }
            if !read[v] && v != self.output {
                return Err(Error::decode(format!("value {v} is never used")));
            }
        }
        if let Some(t) = tensor_read.iter().position(|&r| !r) {
            return Err(Error::decode(format!("tensor {t} is never used")));
        }
        Ok(())
    }

    fn compute_lifetimes(&mut self) {
        let mut last = vec![0usize; self.values.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            for r in &node.inputs {
                if let Ref::Value(v) = *r {
                    last[v] = i;
                }
            }
        }
        last[self.output] = self.nodes.len();
        let mut frees = vec![Vec::new(); self.nodes.len()];
        for (v, &i) in last.iter().enumerate() {
            if v != self.output {
                frees[i].push(v);
            }
        }
        self.frees = frees;
        self.last_use = last;
    }

    /// 記号が取りうるすべての値の組で形を推論し、宣言と照合する。メモリの量もここで確かめる。
    fn check_shapes(&self) -> Result<()> {
        // 入力の次元は定数か記号そのもの (実行時に入力の形から記号の値を決めるため)
        let input_dims = &self.values[self.input].dims;
        let mut bound = vec![false; self.symbols.len()];
        for d in input_dims {
            match *d {
                Dim::Const(_) => {}
                _ => match d.as_symbol() {
                    Some(s) => bound[s] = true,
                    None => {
                        return Err(Error::decode(
                            "graph input dimensions must be constants or plain symbols",
                        ));
                    }
                },
            }
        }
        if let Some(s) = bound.iter().position(|&b| !b) {
            return Err(Error::decode(format!(
                "symbol {s} ({}) does not appear in the graph input",
                self.symbols[s].name
            )));
        }

        let mut combos: u64 = 1;
        for s in &self.symbols {
            let n = s.values().count() as u64;
            combos = combos.saturating_mul(n);
        }
        if combos > MAX_SYMBOL_COMBINATIONS {
            return Err(Error::LimitExceeded(format!(
                "the symbols allow {combos} input sizes; at most {MAX_SYMBOL_COMBINATIONS} are supported"
            )));
        }
        let checks = combos.saturating_mul((self.nodes.len() + self.values.len()) as u64);
        if checks > MAX_SHAPE_CHECKS {
            return Err(Error::LimitExceeded(format!(
                "checking the shapes needs {checks} steps ({combos} input sizes x {} nodes and values); \
                 at most {MAX_SHAPE_CHECKS} are supported",
                self.nodes.len() + self.values.len()
            )));
        }
        let lists: Vec<Vec<i64>> = self
            .symbols
            .iter()
            .map(|s| s.values().map(|v| v as i64).collect())
            .collect();
        let mut index = vec![0usize; lists.len()];
        loop {
            let symbols: Vec<i64> = index.iter().zip(&lists).map(|(&i, l)| l[i]).collect();
            self.check_shapes_for(&symbols)?;
            // 次の組へ (最後の記号から数える)
            let mut k = lists.len();
            loop {
                if k == 0 {
                    return Ok(());
                }
                k -= 1;
                index[k] += 1;
                if index[k] < lists[k].len() {
                    break;
                }
                index[k] = 0;
            }
        }
    }

    fn check_shapes_for(&self, symbols: &[i64]) -> Result<()> {
        let at_symbols = || {
            self.symbols
                .iter()
                .zip(symbols)
                .map(|(s, v)| format!("{}={v}", s.name))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let declared = self
            .shapes(symbols)
            .map_err(|e| Error::decode(format!("{e} (with {})", at_symbols())))?;
        let mut live = elements(&declared[self.input]);
        let mut peak = live;
        for (i, node) in self.nodes.iter().enumerate() {
            let inferred = self.infer(node, &declared, symbols).map_err(|e| {
                Error::decode(format!(
                    "{}: {e} (with {})",
                    node_label(i, node),
                    at_symbols()
                ))
            })?;
            let out = &declared[node.output];
            if inferred.shape != *out {
                return Err(Error::decode(format!(
                    "{}: the output shape is {:?} but the model declares {:?} (with {})",
                    node_label(i, node),
                    inferred.shape,
                    out,
                    at_symbols()
                )));
            }
            let out_elems = elements(out);
            if inferred.scratch > MAX_VALUE_ELEMENTS {
                return Err(Error::LimitExceeded(format!(
                    "{}: needs {} work elements (limit {MAX_VALUE_ELEMENTS}) with {}",
                    node_label(i, node),
                    inferred.scratch,
                    at_symbols()
                )));
            }
            let mut expanded = 0u64;
            for (slot, input) in node.inputs.iter().enumerate() {
                let Ref::Tensor(i) = *input else { continue };
                let t = &self.tensors[i];
                let Weights::Half(v) = &t.data else { continue };
                let need = match (&node.op, slot) {
                    (Op::Conv2d(p), 1) if p.groups == 1 => gemm::half_panel_scratch(
                        t.shape[0] as u64,
                        elements(&t.shape[1..]),
                        elements(&out[2..]),
                    ),
                    (Op::Conv2d(_), 1) => (v.len() as u64).saturating_mul(out[0] as u64),
                    _ => v.len() as u64,
                };
                expanded = expanded.saturating_add(need);
            }
            peak = peak.max((live + out_elems + inferred.scratch).saturating_add(expanded));
            live += out_elems;
            for &v in &self.frees[i] {
                live -= elements(&declared[v]);
            }
        }
        if peak > MAX_LIVE_ELEMENTS {
            return Err(Error::LimitExceeded(format!(
                "running the model needs {peak} elements at once (limit {MAX_LIVE_ELEMENTS}) with {}",
                at_symbols()
            )));
        }
        Ok(())
    }

    /// 記号の値を入れて、すべての値の宣言された形を求める。
    pub(crate) fn shapes(&self, symbols: &[i64]) -> std::result::Result<Vec<Vec<usize>>, String> {
        self.values
            .iter()
            .enumerate()
            .map(|(v, spec)| {
                let mut count: u64 = 1;
                let shape = spec
                    .dims
                    .iter()
                    .map(|d| {
                        let n = d
                            .eval(symbols)
                            .filter(|&n| (0..=MAX_VALUE_ELEMENTS as i64).contains(&n))
                            .ok_or_else(|| {
                                format!("value {v} ({}) has an invalid dimension", spec.name)
                            })?;
                        count = count.saturating_mul(n as u64);
                        Ok(n as usize)
                    })
                    .collect::<std::result::Result<Vec<_>, String>>()?;
                if count > MAX_VALUE_ELEMENTS {
                    return Err(format!(
                        "value {v} ({}) has {count} elements (limit {MAX_VALUE_ELEMENTS})",
                        spec.name
                    ));
                }
                Ok(shape)
            })
            .collect()
    }

    fn input_shape<'a>(&'a self, r: Ref, values: &'a [Vec<usize>]) -> &'a [usize] {
        match r {
            Ref::Value(v) => &values[v],
            Ref::Tensor(t) => &self.tensors[t].shape,
        }
    }

    /// 演算の規則で出力の形と作業領域の要素数を求める。
    fn infer(&self, node: &Node, values: &[Vec<usize>], symbols: &[i64]) -> InferResult<Inferred> {
        let shape = |slot: usize| self.input_shape(node.inputs[slot], values);
        let x = shape(0);
        let plain = |shape: Vec<usize>| Ok(Inferred { shape, scratch: 0 });
        match &node.op {
            Op::Conv2d(p) => {
                let w = shape(1);
                let [n, c, h, wd] = rank4(x, "input")?;
                let [m, cg, kh, kw] = rank4(w, "weight")?;
                if let Some(&b) = node.inputs.get(2) {
                    let b = self.input_shape(b, values);
                    if b != [m] {
                        return Err(format!(
                            "bias shape {b:?} does not match {m} output channels"
                        ));
                    }
                }
                if p.groups == 1 {
                    if cg != c {
                        return Err(format!(
                            "weight expects {cg} input channels but the input has {c}"
                        ));
                    }
                } else if !(p.groups == c && m == c && cg == 1) {
                    return Err(format!(
                        "groups={} is only supported as a depthwise convolution \
                         (groups = input channels = output channels, weight [C, 1, kh, kw])",
                        p.groups
                    ));
                }
                let out_h = window_out(h, p.pad[0], p.pad[2], kh, p.stride[0])?;
                let out_w = window_out(wd, p.pad[1], p.pad[3], kw, p.stride[1])?;
                let scratch = if p.groups == 1 {
                    let k = (c as u64)
                        .saturating_mul(kh as u64)
                        .saturating_mul(kw as u64);
                    gemm::packed_len(k, (out_h as u64).saturating_mul(out_w as u64))
                } else {
                    0
                };
                Ok(Inferred {
                    shape: vec![n, m, out_h, out_w],
                    scratch,
                })
            }
            Op::MaxPool2d(p) | Op::AvgPool2d(p) => {
                let [n, c, h, w] = rank4(x, "input")?;
                let [kh, kw] = p.kernel;
                if p.pad[0] >= kh || p.pad[2] >= kh || p.pad[1] >= kw || p.pad[3] >= kw {
                    return Err("pooling padding must be smaller than the kernel".into());
                }
                let out_h = window_out(h, p.pad[0], p.pad[2], kh, p.stride[0])?;
                let out_w = window_out(w, p.pad[1], p.pad[3], kw, p.stride[1])?;
                plain(vec![n, c, out_h, out_w])
            }
            Op::MatMul => {
                let b = shape(1);
                let (ra, rb) = (x.len(), b.len());
                if ra < 2 || rb < 2 {
                    return Err(format!("matmul needs rank >= 2 (got {x:?} x {b:?})"));
                }
                let (m, k) = (x[ra - 2], x[ra - 1]);
                let (k2, n) = (b[rb - 2], b[rb - 1]);
                if k != k2 {
                    return Err(format!("inner dimensions differ: {x:?} x {b:?}"));
                }
                if rb != 2 && (ra != rb || x[..ra - 2] != b[..rb - 2]) {
                    return Err(format!(
                        "batch dimensions must match, or the right side must be a matrix: {x:?} x {b:?}"
                    ));
                }
                // 右が共通の行列なら並べ直しは 1 回、そうでなければ積ごと (同時に並ぶこともある)
                let items = if rb == 2 { 1 } else { elements(&x[..ra - 2]) };
                let mut out = x[..ra - 2].to_vec();
                out.extend([m, n]);
                Ok(Inferred {
                    shape: out,
                    scratch: items.saturating_mul(gemm::packed_len(k as u64, n as u64)),
                })
            }
            Op::LayerNorm { axis, .. } => {
                let inner = axis_ok(x, *axis).map(|_| x[*axis..].iter().product::<usize>())?;
                for (slot, what) in [(1, "scale"), (2, "bias")] {
                    let count: usize = shape(slot).iter().product();
                    if count != inner {
                        return Err(format!(
                            "{what} has {count} elements but the normalized axes have {inner}"
                        ));
                    }
                }
                plain(x.to_vec())
            }
            Op::Softmax { axis } => {
                axis_ok(x, *axis)?;
                plain(x.to_vec())
            }
            Op::Reshape => {
                let out = &values[node.output];
                let (a, b) = (elements(x), elements(out));
                if a != b {
                    return Err(format!(
                        "cannot reshape {x:?} ({a} elements) to {out:?} ({b} elements)"
                    ));
                }
                plain(out.clone())
            }
            Op::Transpose { perm } => {
                if perm.len() != x.len() {
                    return Err(format!("perm {perm:?} does not match rank {}", x.len()));
                }
                plain(perm.iter().map(|&p| x[p]).collect())
            }
            Op::Concat { axis } => {
                axis_ok(x, *axis)?;
                let mut out = x.to_vec();
                for slot in 1..node.inputs.len() {
                    let s = shape(slot);
                    let same_rest = s.len() == x.len()
                        && s.iter()
                            .zip(x)
                            .enumerate()
                            .all(|(d, (a, b))| d == *axis || a == b);
                    if !same_rest {
                        return Err(format!(
                            "cannot concatenate {s:?} with {x:?} on axis {axis}"
                        ));
                    }
                    out[*axis] = out[*axis]
                        .checked_add(s[*axis])
                        .ok_or("concatenated axis overflows")?;
                }
                plain(out)
            }
            Op::Slice {
                axis,
                start,
                end,
                step,
            } => {
                axis_ok(x, *axis)?;
                let size = x[*axis] as i64;
                let (s, e) = match (start.eval(symbols), end.eval(symbols)) {
                    (Some(s), Some(e)) => (s, e),
                    _ => return Err("slice bounds overflow".into()),
                };
                if !(0 <= s && s <= e && e <= size) {
                    return Err(format!(
                        "slice [{s}, {e}) is outside axis {axis} of size {size}"
                    ));
                }
                let mut out = x.to_vec();
                out[*axis] = ((e - s) as usize).div_ceil(*step);
                plain(out)
            }
            Op::Add | Op::Mul => plain(broadcast(x, shape(1))?),
            Op::Sigmoid => plain(x.to_vec()),
        }
    }
}

struct Inferred {
    shape: Vec<usize>,
    /// 作業領域の要素数 (行列の積で B を並べ直す領域)。
    scratch: u64,
}

pub(crate) fn node_label(i: usize, node: &Node) -> String {
    if node.name.is_empty() {
        format!("node {i} ({})", node.op.name())
    } else {
        format!("node {i} ({} {:?})", node.op.name(), node.name)
    }
}

/// 要素数。宣言された形は上限で抑えてあるので、あふれない。
pub(crate) fn elements(shape: &[usize]) -> u64 {
    shape.iter().map(|&d| d as u64).product()
}

fn rank4(shape: &[usize], what: &str) -> InferResult<[usize; 4]> {
    <[usize; 4]>::try_from(shape).map_err(|_| format!("{what} must have rank 4, not {shape:?}"))
}

fn axis_ok(shape: &[usize], axis: usize) -> InferResult<()> {
    if axis < shape.len() {
        Ok(())
    } else {
        Err(format!("axis {axis} is out of range for {shape:?}"))
    }
}

/// 窓の出力の大きさ `(size + before + after - kernel) / stride + 1`。
fn window_out(
    size: usize,
    before: usize,
    after: usize,
    kernel: usize,
    stride: usize,
) -> InferResult<usize> {
    let padded = size + before + after;
    if padded < kernel {
        return Err(format!(
            "the window {kernel} is larger than the padded input {padded}"
        ));
    }
    Ok((padded - kernel) / stride + 1)
}

/// numpy の規則で 2 つの形を揃える。
pub(crate) fn broadcast(a: &[usize], b: &[usize]) -> InferResult<Vec<usize>> {
    let rank = a.len().max(b.len());
    let at = |s: &[usize], i: usize| {
        let off = rank - s.len();
        if i < off { 1 } else { s[i - off] }
    };
    (0..rank)
        .map(|i| {
            let (x, y) = (at(a, i), at(b, i));
            if x == y || y == 1 {
                Ok(x)
            } else if x == 1 {
                Ok(y)
            } else {
                Err(format!("shapes {a:?} and {b:?} cannot be broadcast"))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use miwake_core::ErrorKind;

    use super::*;
    use crate::testutil::{constant, graph, halves, node};

    /// 検証が報告する、同時に要る要素の数。上限以内で検証が通れば `None`。
    #[track_caller]
    fn peak(mut graph: Graph) -> Option<u64> {
        let err = graph.validate().err()?;
        let message = err.to_string();
        let tail = format!(" elements at once (limit {MAX_LIVE_ELEMENTS}) with ");
        let peak = message
            .strip_prefix("running the model needs ")
            .and_then(|rest| rest.strip_suffix(tail.as_str()))
            .and_then(|n| n.parse().ok());
        assert!(
            err.kind() == ErrorKind::LimitExceeded && peak.is_some(),
            "{message}"
        );
        peak
    }

    /// 入力 `x` (値 0) のシグモイドを 2 つ作ってから `op` を実行し、最後に 3 つを足すグラフ。`op` の
    /// 出力は `x` と同じ形。`op` が動くときに生きている値 (`x`、2 つのシグモイド、`op` の出力) の
    /// 要素数は `x` の 4 倍で、ほかのノードが動くときより多い。
    fn around(x: &[usize], op: Op, inputs: &[Ref], tensors: Vec<Constant>) -> Graph {
        let v = Ref::Value;
        graph(
            &[x, x, x, x, x, x],
            tensors,
            vec![
                node(Op::Sigmoid, &[v(0)], 1),
                node(Op::Sigmoid, &[v(0)], 2),
                node(op, inputs, 3),
                node(Op::Add, &[v(1), v(2)], 4),
                node(Op::Add, &[v(4), v(3)], 5),
            ],
        )
    }

    /// 形の並びの定数。`compact` なら `f16` のまま持つ。
    fn constants(shapes: &[&[usize]], compact: bool) -> Vec<Constant> {
        shapes
            .iter()
            .enumerate()
            .map(|(i, s)| constant(s, &halves(i as u32, s.iter().product()), compact))
            .collect()
    }

    #[test]
    fn the_peak_memory_counts_work_areas_and_widened_constants() {
        // 同時に要る要素の数は、生きている値、出力、作業領域 (詰めた右辺) と、f16 の定数を f32 に
        // 広げる量の和。f16 の定数は、実行時に広げずに読む場合も、読む枠ごとに数える
        let (v, t) = (Ref::Value, Ref::Tensor);
        let full = 4 << 28;

        // 行列の積の右辺 [64, 64]。作業領域は右辺を詰めた 64 × 64、広げる量は右辺の要素の数
        let build = |compact| {
            let tensors = constants(&[&[64, 64]], compact);
            around(&[1 << 22, 64], Op::MatMul, &[v(0), t(0)], tensors)
        };
        assert_eq!(peak(build(false)), Some(full + 64 * 64));
        assert_eq!(peak(build(true)), Some(full + 64 * 64 + 4096));

        // 前の軸がある右辺 [2, 64, 64]。作業領域は積ごと (2 つ)
        let build = |compact| {
            let tensors = constants(&[&[2, 64, 64]], compact);
            around(&[2, 1 << 21, 64], Op::MatMul, &[v(0), t(0)], tensors)
        };
        assert_eq!(peak(build(false)), Some(full + 2 * 64 * 64));
        assert_eq!(peak(build(true)), Some(full + 2 * 64 * 64 + 8192));

        // 左辺の定数 [64, 64]。作業領域は値の右辺 [64, 2^22] を詰めた分
        let build = |compact| {
            let tensors = constants(&[&[64, 64]], compact);
            around(&[64, 1 << 22], Op::MatMul, &[t(0), v(0)], tensors)
        };
        assert_eq!(peak(build(false)), Some(full + 64 * (1 << 22)));
        assert_eq!(peak(build(true)), Some(full + 64 * (1 << 22) + 4096));

        // 1×1 の畳み込み (300 → 300 チャネル、幅 894783) と f16 のバイアス。作業領域は im2col の
        // 行列 (k = 300) を 16 列の帯に詰めた分。重みを広げる量は、出力のチャネル × k の区間
        // (256 で打ち切る) × 帯の数 (55924)、バイアスは要素の数
        let w = 894_783;
        let conv = |groups| Conv2d {
            stride: [1, 1],
            pad: [0; 4],
            groups,
            activation: Activation::Relu,
        };
        let build = |compact| {
            let tensors = constants(&[&[300, 300, 1, 1], &[300]], compact);
            let inputs = [v(0), t(0), t(1)];
            around(&[1, 300, 1, w], Op::Conv2d(conv(1)), &inputs, tensors)
        };
        let base = 4 * 300 * w as u64 + 300 * 894_784;
        assert_eq!(peak(build(false)), Some(base));
        assert_eq!(peak(build(true)), Some(base + 300 * 256 * 55_924 + 300));

        // depthwise の 3×3 (512 チャネル、バッチ 2)。作業領域はなく、重みを広げる量は
        // 重みの要素の数 × バッチ。f32 の重みならちょうど上限に収まる
        let build = |compact| {
            let p = Conv2d {
                pad: [1; 4],
                ..conv(512)
            };
            let tensors = constants(&[&[512, 1, 3, 3]], compact);
            around(&[2, 512, 1, 1 << 18], Op::Conv2d(p), &[v(0), t(0)], tensors)
        };
        assert_eq!(full, MAX_LIVE_ELEMENTS);
        assert_eq!(peak(build(false)), None);
        assert_eq!(peak(build(true)), Some(full + 512 * 9 * 2));

        // 同じ定数を係数とバイアスの 2 つの枠で読む LayerNorm。広げる量は枠ごとに数える
        let build = |compact| {
            let tensors = constants(&[&[4096]], compact);
            let norm = Op::LayerNorm {
                axis: 1,
                epsilon: 1e-5,
            };
            around(&[1 << 16, 4096], norm, &[v(0), t(0), t(0)], tensors)
        };
        assert_eq!(peak(build(false)), None);
        assert_eq!(peak(build(true)), Some(full + 2 * 4096));

        // ほかの演算が読む定数は要素の数
        let build = |compact| {
            let tensors = constants(&[&[4096]], compact);
            around(&[1 << 16, 4096], Op::Add, &[v(0), t(0)], tensors)
        };
        assert_eq!(peak(build(false)), None);
        assert_eq!(peak(build(true)), Some(full + 4096));
    }

    #[test]
    fn a_node_whose_work_area_is_too_large_is_rejected() {
        // 2×2 の畳み込み。作業領域は im2col の行列 (k = 4) を詰めた 4 × (出力の幅を 16 の倍数に
        // 切り上げた数) で、1 つの値の上限 (2^28) まではよい
        let build = |width: usize| {
            let p = Conv2d {
                stride: [1, 1],
                pad: [0; 4],
                groups: 1,
                activation: Activation::None,
            };
            let tensors = vec![constant(&[1, 1, 2, 2], &halves(0, 4), false)];
            let nodes = vec![node(Op::Conv2d(p), &[Ref::Value(0), Ref::Tensor(0)], 1)];
            graph(&[&[1, 1, 2, width + 1], &[1, 1, 1, width]], tensors, nodes)
        };
        build(1 << 26).validate().unwrap();
        let err = build((1 << 26) + 1).validate().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded);
        assert_eq!(
            err.to_string(),
            format!(
                "node 0 (conv2d): needs {} work elements (limit {MAX_VALUE_ELEMENTS}) with ",
                4 * ((1 << 26) + 16)
            )
        );
    }

    #[test]
    fn broadcast_follows_numpy() {
        assert_eq!(broadcast(&[2, 3], &[3]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast(&[1, 3], &[2, 1]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast(&[0, 3], &[1, 3]).unwrap(), vec![0, 3]);
        assert_eq!(broadcast(&[], &[4]).unwrap(), vec![4]);
        assert!(broadcast(&[2, 3], &[3, 2]).is_err());
    }

    #[test]
    fn window_sizes() {
        assert_eq!(window_out(48, 1, 1, 3, 2).unwrap(), 24);
        assert_eq!(window_out(5, 0, 1, 2, 1).unwrap(), 5);
        assert!(window_out(1, 0, 0, 2, 1).is_err());
    }
}
