//! 実行するグラフ。読み込み時に、参照・順序・形・メモリの量をすべて確かめる。
//!
//! 形は、記号 (入力の幅など) が取りうるすべての値で演算ごとに推論し、meta に宣言された形と照合する。
//! 実行時は宣言された形をそのまま使うので、受け付けた入力なら演算の前提が崩れることはない。

use miwake_core::{Error, Result};

use crate::kernels::gemm;
use crate::meta::{Dim, Symbol, ValueSpec};
use crate::op::{Conv2d, Op, Pool2d};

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
    /// 行列の積の右辺にだけ使う `f16` の行列 `[k, n]`。行列の積が読む帯の順に並べ替えて持つ
    /// ([`gemm::strips_of`])。値は同じで、メモリは端の帯の埋め草の分だけ増える。
    HalfStrips(Strips),
}

/// 帯の順に並べ替えた `f16` の行列。
pub(crate) struct Strips {
    /// 帯の順の値 (長さは [`gemm::packed_len`])。
    pub values: Vec<half::f16>,
    /// 並べ替える前の要素数 (`k × n`)。
    len: usize,
}

impl Weights {
    /// 要素数 (並べ替える前の、テンソルの形の要素数)。
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Half(v) => v.len(),
            Self::HalfStrips(s) => s.len,
        }
    }

    /// `f16` のまま持つ定数なら、その要素数 (`f32` に広げたときの大きさ)。
    pub(crate) fn compact_len(&self) -> Option<usize> {
        match self {
            Self::Float(_) => None,
            Self::Half(_) | Self::HalfStrips(_) => Some(self.len()),
        }
    }

    /// すべての値が有限かどうか。
    pub(crate) fn all_finite(&self) -> bool {
        // 区画の中では途中で抜けず、複数の要素をまとめて検査できるようにする。
        fn check<T: Copy>(values: &[T], finite: impl Fn(T) -> bool) -> bool {
            values
                .chunks(4096)
                .all(|chunk| chunk.iter().fold(true, |ok, &x| ok & finite(x)))
        }
        match self {
            Self::Float(v) => check(v, f32::is_finite),
            Self::Half(v) => check(v, half::f16::is_finite),
            Self::HalfStrips(s) => check(&s.values, half::f16::is_finite),
        }
    }
}

/// A constant tensor. Its shape is logical; see [`Weights`] for how the values are stored.
pub(crate) struct Constant {
    pub shape: Vec<usize>,
    pub data: Weights,
}

impl Constant {
    /// 値を、行優先の `f32` に広げて `dst` に書く (`f16` のまま持つ定数だけ)。
    pub(crate) fn widen_into(&self, dst: &mut [f32], kernel: crate::kernels::Kernel) {
        match &self.data {
            Weights::Float(v) => dst.copy_from_slice(v),
            Weights::Half(v) => crate::kernels::widen::slice(v, dst, kernel),
            Weights::HalfStrips(s) => {
                gemm::widen_strips(&s.values, self.shape[0], self.shape[1], dst, kernel)
            }
        }
    }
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
        self.arrange_matmul_operands();
        Ok(())
    }

    /// 行列の積の右辺にだけ使う `f16` の行列を、帯の順に並べ替える (詰めた形を共有する 1 枚は、
    /// 行優先のまま残す)。
    ///
    /// 行列の積は右辺を 16 列ずつの帯で読む。行優先のままだと、実行のたびに全体を `f32` に広げ、
    /// さらに帯の順に並べ直す (文字認識の分類層 `[192, 18710]` で、約 14 MiB を 2 回)。帯の順で
    /// 持てば、タスクが自分の帯だけを小さい領域に広げて、すぐに掛けられる。
    fn arrange_matmul_operands(&mut self) {
        let shared = self.packed_rhs.as_ref().map(|(id, _)| *id);
        // テンソルごとの、行列の積の右辺に使う回数と、ほかの使い方の回数
        let mut uses = vec![(0usize, 0usize); self.tensors.len()];
        for node in &self.nodes {
            for (slot, input) in node.inputs.iter().enumerate() {
                if let Ref::Tensor(t) = *input {
                    if node.op == Op::MatMul && slot == 1 {
                        uses[t].0 += 1;
                    } else {
                        uses[t].1 += 1;
                    }
                }
            }
        }
        for (id, t) in self.tensors.iter_mut().enumerate() {
            let [k, n] = *t.shape.as_slice() else {
                continue;
            };
            if Some(id) == shared || uses[id].0 == 0 || uses[id].1 != 0 || k == 0 || n == 0 {
                continue;
            }
            if let Weights::Half(values) = &t.data {
                t.data = Weights::HalfStrips(Strips {
                    values: gemm::strips_of(values, k, n),
                    len: values.len(),
                });
            }
        }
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
            for &slot in node.op.constant_slots() {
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
        // 記号の値と各値の形は組ごとに上書きする。軸の数は宣言で決まっている。
        let mut declared = self.shape_buffers();
        let first: Vec<i64> = self
            .symbols
            .iter()
            .map(|s| s.values().next().expect("validated symbol") as i64)
            .collect();
        let mut symbols = first.clone();
        for _ in 0..combos {
            self.check_shapes_for(&symbols, &mut declared)?;
            // 最後の記号から順に次の倍数へ進め、上限を超えた桁だけ先頭に戻す。
            for (i, s) in self.symbols.iter().enumerate().rev() {
                symbols[i] += s.multiple_of as i64;
                if symbols[i] <= s.max as i64 {
                    break;
                }
                symbols[i] = first[i];
            }
        }
        Ok(())
    }

    fn check_shapes_for(&self, symbols: &[i64], declared: &mut [Vec<usize>]) -> Result<()> {
        let at_symbols = || {
            self.symbols
                .iter()
                .zip(symbols)
                .map(|(s, v)| format!("{}={v}", s.name))
                .collect::<Vec<_>>()
                .join(", ")
        };
        self.fill_shapes(symbols, declared)
            .map_err(|e| Error::decode(format!("{e} (with {})", at_symbols())))?;
        let mut live = elements(&declared[self.input]);
        let mut peak = live;
        for (i, node) in self.nodes.iter().enumerate() {
            let inferred = self.infer(node, declared, symbols).map_err(|e| {
                Error::decode(format!(
                    "{}: {e} (with {})",
                    node_label(i, node),
                    at_symbols()
                ))
            })?;
            let out = &declared[node.output];
            if inferred.shape() != out {
                return Err(Error::decode(format!(
                    "{}: the output shape is {:?} but the model declares {:?} (with {})",
                    node_label(i, node),
                    inferred.shape(),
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
        let mut shapes = self.shape_buffers();
        self.fill_shapes(symbols, &mut shapes)?;
        Ok(shapes)
    }

    fn shape_buffers(&self) -> Vec<Vec<usize>> {
        self.values
            .iter()
            .map(|spec| vec![0; spec.dims.len()])
            .collect()
    }

    fn fill_shapes(&self, symbols: &[i64], shapes: &mut [Vec<usize>]) -> InferResult<()> {
        for (v, (spec, shape)) in self.values.iter().zip(shapes).enumerate() {
            let mut count: u64 = 1;
            for (d, size) in spec.dims.iter().zip(shape) {
                let n = d
                    .eval(symbols)
                    .filter(|&n| (0..=MAX_VALUE_ELEMENTS as i64).contains(&n))
                    .ok_or_else(|| format!("value {v} ({}) has an invalid dimension", spec.name))?;
                *size = n as usize;
                count = count.saturating_mul(n as u64);
            }
            if count > MAX_VALUE_ELEMENTS {
                return Err(format!(
                    "value {v} ({}) has {count} elements (limit {MAX_VALUE_ELEMENTS})",
                    spec.name
                ));
            }
        }
        Ok(())
    }

    /// 入力 `r` の形。値の形は `values` から、定数の形はテンソルから取る。
    pub(crate) fn input_shape<'a>(&'a self, r: Ref, values: &'a [Vec<usize>]) -> &'a [usize] {
        match r {
            Ref::Value(v) => &values[v],
            Ref::Tensor(t) => &self.tensors[t].shape,
        }
    }

    /// 演算の規則で出力の形と作業領域の要素数を求める。
    fn infer(&self, node: &Node, values: &[Vec<usize>], symbols: &[i64]) -> InferResult<Inferred> {
        let shape = |slot: usize| self.input_shape(node.inputs[slot], values);
        let x = shape(0);
        match &node.op {
            Op::Conv2d(p) => {
                let bias = node.inputs.get(2).map(|&b| self.input_shape(b, values));
                infer_conv2d(p, x, shape(1), bias)
            }
            Op::Pool2d(_, p) => infer_pool2d(p, x),
            Op::ResizeNearest2d { scale: [sy, sx] } => {
                let [n, c, h, w] = rank4(x, "input")?;
                let oh = h.checked_mul(*sy).ok_or("resized height overflows")?;
                let ow = w.checked_mul(*sx).ok_or("resized width overflows")?;
                Ok(Inferred::new(&[n, c, oh, ow]))
            }
            Op::GlobalAvgPool2d => {
                let [n, c, h, w] = rank4(x, "input")?;
                if h == 0 || w == 0 {
                    return Err("global_avg_pool2d needs a nonempty spatial plane".into());
                }
                Ok(Inferred::new(&[n, c, 1, 1]))
            }
            Op::MatMul => infer_matmul(x, shape(1)),
            Op::LayerNorm { axis, .. } => infer_layer_norm(x, *axis, shape(1), shape(2)),
            Op::Softmax { axis } => {
                axis_ok(x, *axis)?;
                Ok(Inferred::new(x))
            }
            Op::Reshape => {
                let out = &values[node.output];
                let (a, b) = (elements(x), elements(out));
                if a != b {
                    return Err(format!(
                        "cannot reshape {x:?} ({a} elements) to {out:?} ({b} elements)"
                    ));
                }
                Ok(Inferred::new(out))
            }
            Op::Transpose { perm } => {
                if perm.len() != x.len() {
                    return Err(format!("perm {perm:?} does not match rank {}", x.len()));
                }
                let mut out = Inferred::new(x);
                for (i, &p) in perm.iter().enumerate() {
                    out.dims[i] = x[p];
                }
                Ok(out)
            }
            Op::Concat { axis } => infer_concat(*axis, x, (1..node.inputs.len()).map(shape)),
            Op::Slice {
                axis,
                start,
                end,
                step,
            } => infer_slice(x, *axis, start, end, *step, symbols),
            Op::Binary(_) => broadcast(x, shape(1)),
            Op::Unary(_) => Ok(Inferred::new(x)),
        }
    }
}

struct Inferred {
    // 軸の数は読み込み時に検査済み。ノードごとにヒープを確保せず、先頭 rank 個だけ使う。
    dims: [usize; MAX_RANK],
    rank: usize,
    /// 作業領域の要素数 (行列の積で B を並べ直す領域)。
    scratch: u64,
}

impl Inferred {
    fn new(shape: &[usize]) -> Self {
        let mut dims = [0; MAX_RANK];
        dims[..shape.len()].copy_from_slice(shape);
        Self {
            dims,
            rank: shape.len(),
            scratch: 0,
        }
    }

    fn shape(&self) -> &[usize] {
        &self.dims[..self.rank]
    }
}

/// 畳み込みの出力の形と、im2col の行列を詰める作業領域 (depthwise は 0)。
fn infer_conv2d(
    p: &Conv2d,
    x: &[usize],
    w: &[usize],
    bias: Option<&[usize]>,
) -> InferResult<Inferred> {
    let [n, c, h, wd] = rank4(x, "input")?;
    let [m, cg, kh, kw] = rank4(w, "weight")?;
    if let Some(b) = bias
        && b != [m]
    {
        return Err(format!(
            "bias shape {b:?} does not match {m} output channels"
        ));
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
    let [out_h, out_w] = window2d([h, wd], [kh, kw], p.stride, p.pad)?;
    let scratch = if p.groups == 1 {
        let k = (c as u64)
            .saturating_mul(kh as u64)
            .saturating_mul(kw as u64);
        gemm::packed_len(k, (out_h as u64).saturating_mul(out_w as u64))
    } else {
        0
    };
    Ok(Inferred {
        scratch,
        ..Inferred::new(&[n, m, out_h, out_w])
    })
}

/// プーリングの出力の形。
fn infer_pool2d(p: &Pool2d, x: &[usize]) -> InferResult<Inferred> {
    let [n, c, h, w] = rank4(x, "input")?;
    let [kh, kw] = p.kernel;
    if p.pad[0] >= kh || p.pad[2] >= kh || p.pad[1] >= kw || p.pad[3] >= kw {
        return Err("pooling padding must be smaller than the kernel".into());
    }
    let [out_h, out_w] = window2d([h, w], p.kernel, p.stride, p.pad)?;
    Ok(Inferred::new(&[n, c, out_h, out_w]))
}

/// 行列の積 `a × b` の出力の形と、右辺を詰める作業領域。
fn infer_matmul(a: &[usize], b: &[usize]) -> InferResult<Inferred> {
    let (ra, rb) = (a.len(), b.len());
    if ra < 2 || rb < 2 {
        return Err(format!("matmul needs rank >= 2 (got {a:?} x {b:?})"));
    }
    let k = a[ra - 1];
    let (k2, n) = (b[rb - 2], b[rb - 1]);
    if k != k2 {
        return Err(format!("inner dimensions differ: {a:?} x {b:?}"));
    }
    if rb != 2 && (ra != rb || a[..ra - 2] != b[..rb - 2]) {
        return Err(format!(
            "batch dimensions must match, or the right side must be a matrix: {a:?} x {b:?}"
        ));
    }
    // 右が共通の行列なら並べ直しは 1 回、そうでなければ積ごと (同時に並ぶこともある)
    let items = if rb == 2 { 1 } else { elements(&a[..ra - 2]) };
    let mut out = Inferred::new(a);
    out.dims[ra - 1] = n;
    out.scratch = items.saturating_mul(gemm::packed_len(k as u64, n as u64));
    Ok(out)
}

/// LayerNorm の出力の形 (入力と同じ)。係数とバイアスの要素数は、正規化する軸の要素数と同じ。
fn infer_layer_norm(
    x: &[usize],
    axis: usize,
    scale: &[usize],
    bias: &[usize],
) -> InferResult<Inferred> {
    let inner = axis_ok(x, axis).map(|_| x[axis..].iter().product::<usize>())?;
    for (what, shape) in [("scale", scale), ("bias", bias)] {
        let count: usize = shape.iter().product();
        if count != inner {
            return Err(format!(
                "{what} has {count} elements but the normalized axes have {inner}"
            ));
        }
    }
    Ok(Inferred::new(x))
}

/// `x` に `rest` を順に `axis` でつないだ形。
fn infer_concat<'a>(
    axis: usize,
    x: &[usize],
    rest: impl Iterator<Item = &'a [usize]>,
) -> InferResult<Inferred> {
    axis_ok(x, axis)?;
    let mut out = Inferred::new(x);
    for s in rest {
        let same_rest = s.len() == x.len()
            && s.iter()
                .zip(x)
                .enumerate()
                .all(|(d, (a, b))| d == axis || a == b);
        if !same_rest {
            return Err(format!(
                "cannot concatenate {s:?} with {x:?} on axis {axis}"
            ));
        }
        out.dims[axis] = out.dims[axis]
            .checked_add(s[axis])
            .ok_or("concatenated axis overflows")?;
    }
    Ok(out)
}

/// `x` の `axis` を `[start, end)` から `step` おきに切り出した形。
fn infer_slice(
    x: &[usize],
    axis: usize,
    start: &Dim,
    end: &Dim,
    step: usize,
    symbols: &[i64],
) -> InferResult<Inferred> {
    axis_ok(x, axis)?;
    let size = x[axis] as i64;
    let (s, e) = match (start.eval(symbols), end.eval(symbols)) {
        (Some(s), Some(e)) => (s, e),
        _ => return Err("slice bounds overflow".into()),
    };
    if !(0 <= s && s <= e && e <= size) {
        return Err(format!(
            "slice [{s}, {e}) is outside axis {axis} of size {size}"
        ));
    }
    let mut out = Inferred::new(x);
    out.dims[axis] = ((e - s) as usize).div_ceil(step);
    Ok(out)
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

/// 2 次元の窓の出力の大きさ `[縦, 横]` (縦から確かめる)。`pad` は `[上, 左, 下, 右]`。
fn window2d(
    size: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 4],
) -> InferResult<[usize; 2]> {
    Ok([
        window_out(size[0], pad[0], pad[2], kernel[0], stride[0])?,
        window_out(size[1], pad[1], pad[3], kernel[1], stride[1])?,
    ])
}

/// numpy の規則で 2 つの形を揃える。
fn broadcast(a: &[usize], b: &[usize]) -> InferResult<Inferred> {
    let rank = a.len().max(b.len());
    let at = |s: &[usize], i: usize| {
        let off = rank - s.len();
        if i < off { 1 } else { s[i - off] }
    };
    let mut out = Inferred::new(if a.len() >= b.len() { a } else { b });
    for i in 0..rank {
        let (x, y) = (at(a, i), at(b, i));
        out.dims[i] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(format!("shapes {a:?} and {b:?} cannot be broadcast"));
        };
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use miwake_core::ErrorKind;

    use super::*;
    use crate::op::{Activation, Binary, PoolKind};
    use crate::testutil::{constant, graph, halves, node};

    #[test]
    fn nonfinite_weights_are_rejected_across_chunk_boundaries() {
        use half::f16;

        let len = 2 * 4096 + 7;
        assert!(Weights::Float(vec![f32::MAX; len]).all_finite());
        assert!(Weights::Half(vec![f16::MAX; len]).all_finite());
        for i in [0, 4095, 4096, 4097, 8191, 8192, len - 1] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut floats = vec![0.0; len];
                floats[i] = bad;
                assert!(!Weights::Float(floats).all_finite(), "f32 at {i}");
                let mut halves = vec![f16::ZERO; len];
                halves[i] = f16::from_f32(bad);
                assert!(!Weights::Half(halves).all_finite(), "f16 at {i}");
            }
        }
    }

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
                node(Op::Unary(crate::op::Unary::Sigmoid), &[v(0)], 1),
                node(Op::Unary(crate::op::Unary::Sigmoid), &[v(0)], 2),
                node(op, inputs, 3),
                node(Op::Binary(Binary::Add), &[v(1), v(2)], 4),
                node(Op::Binary(Binary::Add), &[v(4), v(3)], 5),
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
            let add = Op::Binary(Binary::Add);
            around(&[1 << 16, 4096], add, &[v(0), t(0)], tensors)
        };
        assert_eq!(peak(build(false)), None);
        assert_eq!(peak(build(true)), Some(full + 4096));

        // 上限をちょうど 1 つ超える形 (4 × 20145 × 13325 + 13325 = 2^30 + 1)。変換器の試験も
        // 同じ形で同じ値を確かめる
        let build = |compact| {
            let tensors = constants(&[&[13_325]], compact);
            let add = Op::Binary(Binary::Add);
            around(&[20_145, 13_325], add, &[v(0), t(0)], tensors)
        };
        assert_eq!(peak(build(false)), None);
        assert_eq!(peak(build(true)), Some(full + 1));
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
    fn each_operator_reports_the_first_mismatch_it_checks() {
        /// 入力 `x` (値 0) と、形 `tensors` の定数を順に読む 1 つのノードのグラフ (出力は [1]) を
        /// 検証したときの誤りの、ノードと記号の値を除いた部分。
        fn first(x: &[usize], op: Op, tensors: &[&[usize]]) -> String {
            let prefix = format!("node 0 ({}): ", op.name());
            let mut inputs = vec![Ref::Value(0)];
            inputs.extend((0..tensors.len()).map(Ref::Tensor));
            let nodes = vec![node(op, &inputs, 1)];
            let mut g = graph(&[x, &[1]], constants(tensors, false), nodes);
            let message = g.validate().unwrap_err().to_string();
            message
                .strip_prefix(&prefix)
                .and_then(|m| m.strip_suffix(" (with )"))
                .unwrap_or_else(|| panic!("{message}"))
                .to_string()
        }
        // 食い違いが複数あっても、演算の規則が先に確かめる 1 つだけを報告する
        let conv = |groups| {
            Op::Conv2d(Conv2d {
                stride: [1, 1],
                pad: [0; 4],
                groups,
                activation: Activation::None,
            })
        };
        let pool = Op::Pool2d(
            PoolKind::Max,
            Pool2d {
                kernel: [4, 4],
                stride: [1, 1],
                pad: [4, 0, 0, 0],
            },
        );
        let norm = |axis| Op::LayerNorm {
            axis,
            epsilon: 1e-5,
        };
        let slice = |axis, start, end| Op::Slice {
            axis,
            start,
            end,
            step: 1,
        };
        // 記号の表にない記号 (評価できない)
        let unknown = Dim::Expr {
            symbol: 0,
            mul: 1,
            add: 0,
            div: 1,
        };
        let add = Op::Binary(Binary::Add);

        // 畳み込み: 入力と重みの軸の数、バイアス、groups、縦の窓 (横も合わない) の順
        let x = [1, 2, 3, 3];
        assert_eq!(
            first(&[1, 2, 3], conv(1), &[&[4, 2, 1]]),
            "input must have rank 4, not [1, 2, 3]"
        );
        assert_eq!(
            first(&x, conv(1), &[&[4, 2, 1], &[3]]),
            "weight must have rank 4, not [4, 2, 1]"
        );
        assert_eq!(
            first(&x, conv(1), &[&[4, 3, 5, 6], &[3]]),
            "bias shape [3] does not match 4 output channels"
        );
        assert_eq!(
            first(&x, conv(1), &[&[4, 3, 5, 6]]),
            "weight expects 3 input channels but the input has 2"
        );
        assert_eq!(
            first(&x, conv(2), &[&[4, 1, 5, 6]]),
            "groups=2 is only supported as a depthwise convolution \
             (groups = input channels = output channels, weight [C, 1, kh, kw])"
        );
        assert_eq!(
            first(&x, conv(1), &[&[4, 2, 5, 6]]),
            "the window 5 is larger than the padded input 3"
        );

        // プーリング: 軸の数、埋め草、窓の順
        assert_eq!(
            first(&[1, 1, 1], pool.clone(), &[]),
            "input must have rank 4, not [1, 1, 1]"
        );
        assert_eq!(
            first(&[1, 1, 1, 1], pool, &[]),
            "pooling padding must be smaller than the kernel"
        );

        // 行列の積: 軸の数、内側の次元、前の軸の順
        assert_eq!(
            first(&[3], Op::MatMul, &[&[3, 4]]),
            "matmul needs rank >= 2 (got [3] x [3, 4])"
        );
        assert_eq!(
            first(&[2, 2, 3], Op::MatMul, &[&[3, 4, 5]]),
            "inner dimensions differ: [2, 2, 3] x [3, 4, 5]"
        );
        assert_eq!(
            first(&[2, 2, 3], Op::MatMul, &[&[3, 3, 5]]),
            "batch dimensions must match, or the right side must be a matrix: \
             [2, 2, 3] x [3, 3, 5]"
        );

        // LayerNorm: 軸、係数、バイアスの順
        assert_eq!(
            first(&[2, 3], norm(2), &[&[2], &[4]]),
            "axis 2 is out of range for [2, 3]"
        );
        assert_eq!(
            first(&[2, 3], norm(1), &[&[2], &[4]]),
            "scale has 2 elements but the normalized axes have 3"
        );
        assert_eq!(
            first(&[2, 3], norm(1), &[&[3], &[4]]),
            "bias has 4 elements but the normalized axes have 3"
        );

        assert_eq!(
            first(&[2, 3], Op::Softmax { axis: 2 }, &[]),
            "axis 2 is out of range for [2, 3]"
        );
        assert_eq!(
            first(&[2, 3], Op::Reshape, &[]),
            "cannot reshape [2, 3] (6 elements) to [1] (1 elements)"
        );
        let perm = vec![1, 0, 2];
        assert_eq!(
            first(&[2, 3], Op::Transpose { perm }, &[]),
            "perm [1, 0, 2] does not match rank 2"
        );

        // 連結: 軸、合わない入力 (先に読むもの) の順
        assert_eq!(
            first(&[2, 3], Op::Concat { axis: 2 }, &[&[3, 3]]),
            "axis 2 is out of range for [2, 3]"
        );
        assert_eq!(
            first(&[2, 3], Op::Concat { axis: 1 }, &[&[3, 3], &[2]]),
            "cannot concatenate [3, 3] with [2, 3] on axis 1"
        );

        // 切り出し: 軸、端の評価、範囲の順
        assert_eq!(
            first(&[2, 3], slice(2, Dim::Const(5), unknown), &[]),
            "axis 2 is out of range for [2, 3]"
        );
        assert_eq!(
            first(&[2, 3], slice(1, Dim::Const(5), unknown), &[]),
            "slice bounds overflow"
        );
        assert_eq!(
            first(&[2, 3], slice(1, Dim::Const(2), Dim::Const(1)), &[]),
            "slice [2, 1) is outside axis 1 of size 3"
        );

        assert_eq!(
            first(&[2, 3], add, &[&[3, 2]]),
            "shapes [2, 3] and [3, 2] cannot be broadcast"
        );
    }

    #[test]
    fn symbol_values_are_tried_in_order_with_the_last_symbol_changing_fastest() {
        // 入力 [A, B] (A は 1〜2、B は 1〜3) のシグモイドの出力を `declared` と宣言したグラフで、
        // 検証が報告する誤り。報告されるのは、宣言と合わない最初の組
        let sym = |symbol| Dim::Expr {
            symbol,
            mul: 1,
            add: 0,
            div: 1,
        };
        let check = |declared: [Dim; 2]| {
            let symbol = |name: &str, max| Symbol {
                name: name.into(),
                min: 1,
                max,
                multiple_of: 1,
            };
            let nodes = vec![node(
                Op::Unary(crate::op::Unary::Sigmoid),
                &[Ref::Value(0)],
                1,
            )];
            let mut g = graph(&[&[1, 1], &[1, 1]], Vec::new(), nodes);
            g.symbols = vec![symbol("A", 2), symbol("B", 3)];
            g.values[0].dims = vec![sym(0), sym(1)];
            g.values[1].dims = declared.to_vec();
            g.validate().unwrap_err().to_string()
        };
        // [1, 1] と合うのは最初の組 (A=1, B=1) だけ。次に試すのは B を 1 つ進めた組
        assert_eq!(
            check([Dim::Const(1), Dim::Const(1)]),
            "node 0 (sigmoid): the output shape is [1, 2] but the model declares [1, 1] \
             (with A=1, B=2)"
        );
        // [1, B] と合うのは A=1 の組。B を最後まで進めてから、A を進めて B を最初に戻す
        assert_eq!(
            check([Dim::Const(1), sym(1)]),
            "node 0 (sigmoid): the output shape is [2, 1] but the model declares [1, 1] \
             (with A=2, B=1)"
        );
    }

    #[test]
    fn only_multiples_inside_the_symbol_range_are_checked() {
        let nodes = vec![node(
            Op::Unary(crate::op::Unary::Sigmoid),
            &[Ref::Value(0)],
            1,
        )];
        let mut g = graph(&[&[4], &[4]], Vec::new(), nodes);
        g.symbols = vec![Symbol {
            name: "W".into(),
            min: 3,
            max: 10,
            multiple_of: 4,
        }];
        g.values[0].dims[0] = Dim::Expr {
            symbol: 0,
            mul: 1,
            add: 0,
            div: 1,
        };
        // W=4 は宣言と合う。次に検査するのは W=8。
        assert_eq!(
            g.validate().unwrap_err().to_string(),
            "node 0 (sigmoid): the output shape is [8] but the model declares [4] (with W=8)"
        );
    }

    #[test]
    fn broadcast_follows_numpy() {
        assert_eq!(broadcast(&[2, 3], &[3]).unwrap().shape(), [2, 3]);
        assert_eq!(broadcast(&[1, 3], &[2, 1]).unwrap().shape(), [2, 3]);
        assert_eq!(broadcast(&[0, 3], &[1, 3]).unwrap().shape(), [0, 3]);
        assert_eq!(broadcast(&[], &[4]).unwrap().shape(), [4]);
        assert!(broadcast(&[], &[]).unwrap().shape().is_empty());
        let full = [2; MAX_RANK];
        assert_eq!(broadcast(&[1], &full).unwrap().shape(), full);
        assert!(broadcast(&[2, 3], &[3, 2]).is_err());
    }

    #[test]
    fn window_sizes() {
        assert_eq!(window_out(48, 1, 1, 3, 2).unwrap(), 24);
        assert_eq!(window_out(5, 0, 1, 2, 1).unwrap(), 5);
        assert!(window_out(1, 0, 0, 2, 1).is_err());
    }
}
