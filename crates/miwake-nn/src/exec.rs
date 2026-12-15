//! グラフの実行。ノードを順に実行し、最後の読み手が済んだ値の領域は、すぐに次の値へ回す。

use std::time::{Duration, Instant};

use miwake_core::{Error, Execution, Parallelism, Result};

use crate::graph::{Graph, MAX_LIVE_ELEMENTS, Node, Ref, Weights, elements};
use crate::kernels::conv::{self, ConvArgs};
use crate::kernels::{Kernel, elementwise, gemm, layout, norm, pool};
use crate::meta::Dim;
use crate::op::{Binary, Conv2d, Op};
use crate::plan::{Budget, NO_SLOT, Plan};
use crate::tensor::Tensor;
use crate::workspace::{Buf, Slots, Workspace};

/// ノードごとの実行時間 ([`crate::Model::run_profiled`])。
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct NodeTiming {
    /// ノードの番号 (実行の順)。
    pub index: usize,
    /// ノードの名前 (診断用)。
    pub name: String,
    /// 演算の名前 (`conv2d` など)。
    pub op: &'static str,
    pub elapsed: Duration,
    /// 入力の形 (枠の順。値も定数も含む)。畳み込みなら `[入力, 重み, バイアス]`。
    pub input_shapes: Vec<Vec<usize>>,
    /// 出力の形。
    pub output_shape: Vec<usize>,
    /// 積和の回数 (畳み込みと行列の積。ほかの演算は 0)。速さを積和あたりで比べるのに使う。
    pub multiply_adds: u64,
}

/// ノードの積和の回数 (畳み込みは出力の要素ごとに重みの 1 出力ぶん、行列の積は出力の要素ごとに
/// 内側の長さ)。
fn multiply_adds(op: &Op, inputs: &[&[usize]], output: &[usize]) -> u64 {
    match op {
        Op::Conv2d(_) => inputs
            .get(1)
            .map_or(0, |w| elements(output).saturating_mul(elements(&w[1..]))),
        Op::MatMul => inputs
            .first()
            .and_then(|a| a.last())
            .map_or(0, |&k| elements(output).saturating_mul(k as u64)),
        _ => 0,
    }
}

/// 値。グラフの入力は呼び出し側の列を借りたまま読む (写さない)。ほかは作業領域の領域に持つ。
enum Value<'a> {
    Input(&'a [f32]),
    Owned(Buf),
}

impl Value<'_> {
    fn as_slice(&self) -> &[f32] {
        match self {
            Value::Input(data) => data,
            Value::Owned(buf) => buf.as_slice(),
        }
    }
}

type Registers<'a> = [Option<Value<'a>>];

/// グラフを実行する。中断と期限は、計算を始める前、各ノードの前と、成功を返す直前に確かめる
/// (大きな演算は途中の区切りでも確かめる)。
///
/// 値の領域は、実行の前に寿命から割り当てを決め ([`Plan`])、`workspace` の領域を当てて使う。
/// `budget` は、実行の後も作業領域を使い回すか ([`Budget::Total`])、この実行で手放すか
/// ([`Budget::Peak`])。途中で失敗したときは、その時点で値が使っていた領域を捨てる (作業領域は、
/// そのまま次の実行に使える)。
pub(crate) fn run(
    graph: &Graph,
    input: &Tensor,
    execution: &Execution,
    kernel: Kernel,
    timings: Option<&mut Vec<NodeTiming>>,
    workspace: &mut Workspace,
    budget: Budget,
) -> Result<Tensor> {
    let symbols = bind(graph, input.shape())?;
    // 受け付けた入力の形は、読み込み時にすべて確かめてある
    let shapes = graph.shapes(&symbols).map_err(Error::internal)?;
    execution.check()?;
    // 領域を持ち続ける割り当ては、合計が、読み込み時に確かめた「同時に生きている要素の数」の上限を
    // 超えうる (寿命が重なる値は領域を分け合えない)。超えるときは、持つ量を抑える割り当てで実行する
    let (plan, budget) = Plan::within(
        graph,
        &shapes,
        budget,
        MAX_LIVE_ELEMENTS,
        // 出力に要素が無いノードは計算をしないので、定数も広げない
        |i, slot, _| {
            let node = &graph.nodes[i];
            elements(&shapes[node.output]) != 0 && widens(graph, node, slot, kernel)
        },
        |i| scratch_len(graph, &graph.nodes[i], &shapes, kernel),
    );
    let mut slots = workspace.bind(&plan, budget);
    let run = Run {
        graph,
        shapes: &shapes,
        symbols: &symbols,
        execution,
        kernel,
        plan: &plan,
    };
    let result = run.nodes(input, timings, &mut slots);
    workspace.release(slots);
    result
}

/// ノードの枠 `slot` の入力が大きい `f16` の定数のとき、このノードの間だけ `f32` に広げるか。
/// 畳み込みの重みは畳み込みが使う分だけを自分で広げ、行列の積の右辺のうち、詰めた形を共有する
/// ものと帯の順で持つものは、速い経路がそのまま読むので、広げない。
fn widens(graph: &Graph, node: &Node, slot: usize, kernel: Kernel) -> bool {
    !(slot == 1
        && (matches!(node.op, Op::Conv2d(_))
            || shares_packed_rhs(graph, node, kernel)
            || strips_rhs(graph, node, kernel).is_some()))
}

/// 行列の積 `node` の右辺が、帯の順で持つ定数なら、その値 (速い経路だけ。基準の経路は、行優先に
/// 広げたものを読む)。
fn strips_rhs<'g>(graph: &'g Graph, node: &Node, kernel: Kernel) -> Option<&'g [half::f16]> {
    match (&node.op, node.inputs.get(1), kernel) {
        (Op::MatMul, Some(&Ref::Tensor(id)), Kernel::Fast { .. }) => {
            match &graph.tensors[id].data {
                Weights::HalfStrips(strips) => Some(&strips.values),
                _ => None,
            }
        }
        _ => None,
    }
}

/// ノードの演算が要る作業用の領域の要素数 (行列の積と畳み込みが、帯を共有する領域)。出力に要素が
/// 無いノードは計算をしないので、領域も要らない。
fn scratch_len(graph: &Graph, node: &Node, shapes: &[Vec<usize>], kernel: Kernel) -> usize {
    if kernel == Kernel::Reference || elements(&shapes[node.output]) == 0 {
        return 0;
    }
    let shape = |slot: usize| graph.input_shape(node.inputs[slot], shapes);
    match &node.op {
        Op::Conv2d(p) => match (
            rank4(shape(0)),
            rank4(shape(1)),
            rank4(&shapes[node.output]),
        ) {
            (Ok(x), Ok(w), Ok(out)) => conv::shared_len(x, w, out, p),
            _ => 0,
        },
        Op::MatMul if !shares_packed_rhs(graph, node, kernel) => {
            let (a, b) = (shape(0), shape(1));
            let (ra, rb) = (a.len(), b.len());
            if ra < 2 || rb < 2 {
                return 0;
            }
            let (m, k, n) = (a[ra - 2], a[ra - 1], b[rb - 1]);
            // 右が共通の行列なら、前の軸を行にまとめた 1 つの積。そうでなければ積ごと (順に計算する)
            let rows = if rb == 2 {
                a[..ra - 1].iter().product()
            } else {
                m
            };
            // 帯の順で持つ定数は、帯ごとに広げる (1 帯が大きいときだけ、共有の領域を使う)
            let kind = match strips_rhs(graph, node, kernel) {
                Some(_) => gemm::RhsKind::HalfStrips,
                None => gemm::RhsKind::Dense,
            };
            gemm::shared_len(rows, k, n, kind)
        }
        _ => 0,
    }
}

/// 行列の積 `node` の右辺が、詰めた形を共有する定数か (速い経路だけ)。
fn shares_packed_rhs(graph: &Graph, node: &Node, kernel: Kernel) -> bool {
    matches!(
        (&node.op, node.inputs.get(1), &graph.packed_rhs, kernel),
        (Op::MatMul, Some(Ref::Tensor(id)), Some((selected, _)), Kernel::Fast { .. })
            if id == selected
    )
}

/// 1 回の実行。グラフと、実行の条件 (値の形、記号の値、中断、経路、領域の割り当て) を借りる。
struct Run<'a> {
    graph: &'a Graph,
    /// 値ごとの形。
    shapes: &'a [Vec<usize>],
    symbols: &'a [i64],
    execution: &'a Execution,
    kernel: Kernel,
    plan: &'a Plan,
}

impl Run<'_> {
    /// ノードを順に実行して、グラフの出力を返す。
    fn nodes(
        &self,
        input: &Tensor,
        mut timings: Option<&mut Vec<NodeTiming>>,
        slots: &mut Slots,
    ) -> Result<Tensor> {
        let (graph, shapes, execution) = (self.graph, self.shapes, self.execution);
        let mut regs: Vec<Option<Value<'_>>> = (0..graph.values.len()).map(|_| None).collect();
        regs[graph.input] = Some(Value::Input(input.data()));
        for (i, node) in graph.nodes.iter().enumerate() {
            execution.check()?;
            let started = timings.is_some().then(Instant::now);
            let step = Step {
                graph,
                index: i,
                node,
                shapes,
                symbols: self.symbols,
                execution,
                kernel: self.kernel,
                plan: self.plan,
            };
            let out = step.run(&mut regs, slots)?;
            regs[node.output] = Some(Value::Owned(out));
            for &v in &graph.frees[i] {
                if let Some(Value::Owned(buf)) = regs[v].take() {
                    slots.give(buf, i);
                }
            }
            if let (Some(t), Some(s)) = (timings.as_deref_mut(), started) {
                let elapsed = s.elapsed();
                let inputs: Vec<&[usize]> = node
                    .inputs
                    .iter()
                    .map(|&r| graph.input_shape(r, shapes))
                    .collect();
                let output = &shapes[node.output];
                t.push(NodeTiming {
                    index: i,
                    name: node.name.clone(),
                    op: node.op.name(),
                    elapsed,
                    multiply_adds: multiply_adds(&node.op, &inputs, output),
                    input_shapes: inputs.iter().map(|s| s.to_vec()).collect(),
                    output_shape: output.clone(),
                });
            }
        }
        let out = match regs[graph.output].take() {
            Some(Value::Owned(buf)) => buf,
            // グラフの出力は入力と別の値 (読み込み時に確かめてある)
            _ => return Err(Error::internal("the graph output was not produced")),
        };
        // 期限を過ぎてから、または中断を求められてから成功を返さない
        execution.check()?;
        Ok(slots.output_tensor(out, shapes[graph.output].clone()))
    }
}
/// 入力の形を宣言と照らし、記号の値を決める。
fn bind(graph: &Graph, shape: &[usize]) -> Result<Vec<i64>> {
    let dims = &graph.values[graph.input].dims;
    if shape.len() != dims.len() {
        return Err(Error::invalid(format!(
            "the model takes a rank-{} input, not {shape:?}",
            dims.len()
        )));
    }
    let mut symbols: Vec<Option<i64>> = vec![None; graph.symbols.len()];
    for (axis, (d, &n)) in dims.iter().zip(shape).enumerate() {
        if let Dim::Const(c) = *d {
            if n as i64 != c {
                return Err(Error::invalid(format!(
                    "input axis {axis} must be {c}, not {n}"
                )));
            }
            continue;
        }
        let s = d
            .as_symbol()
            .ok_or_else(|| Error::internal("graph input dimension is not a plain symbol"))?;
        let sym = &graph.symbols[s];
        if !sym.accepts(n) {
            return Err(Error::invalid(format!(
                "input axis {axis} ({}) must be in {}..={} and a multiple of {}, not {n}",
                sym.name, sym.min, sym.max, sym.multiple_of
            )));
        }
        match symbols[s] {
            Some(v) if v != n as i64 => {
                return Err(Error::invalid(format!(
                    "input axes that share the symbol {} differ ({v} and {n})",
                    sym.name
                )));
            }
            _ => symbols[s] = Some(n as i64),
        }
    }
    symbols
        .into_iter()
        .map(|v| v.ok_or_else(|| Error::internal("a symbol is not bound by the input")))
        .collect()
}

/// このノードの間だけ `f32` に広げた定数 (テンソルの番号と値)。
type Expanded = [(usize, Buf)];

/// 1 つのノードの実行。グラフと、実行の条件 (値の形、記号の値、中断、経路、領域の割り当て) を借りる。
struct Step<'a> {
    graph: &'a Graph,
    /// ノードの番号 (実行の順)。
    index: usize,
    node: &'a Node,
    /// 値ごとの形。
    shapes: &'a [Vec<usize>],
    symbols: &'a [i64],
    execution: &'a Execution,
    kernel: Kernel,
    plan: &'a Plan,
}

impl<'a> Step<'a> {
    /// ノードを実行し、出力の値を返す。このノードの間だけ使う領域 (広げた定数、演算の作業用) は、
    /// 割り当てに戻す。
    fn run(&self, regs: &mut Registers<'_>, slots: &mut Slots) -> Result<Buf> {
        if elements(self.out_shape()) == 0 {
            // 出力に要素が無い。定数を広げたり詰めたりせずに、空の値を返す (読み終わる入力の領域は、
            // 呼び出し側が戻す)
            return slots.take(NO_SLOT, 0);
        }
        let packed = self.packed_rhs();
        let expanded = self.widen_constants(slots)?;
        let (slot, len) = self.plan.scratch[self.index];
        let mut scratch = slots.take(slot, len)?;
        let out = self.compute(packed, regs, &expanded, slots, scratch.as_mut_slice());
        slots.give(scratch, self.index);
        for (_, buf) in expanded {
            slots.give(buf, self.index);
        }
        out
    }

    fn compute(
        &self,
        packed: Option<&[f32]>,
        regs: &mut Registers<'_>,
        expanded: &Expanded,
        slots: &mut Slots,
        scratch: &mut [f32],
    ) -> Result<Buf> {
        let out_shape = self.out_shape();
        match &self.node.op {
            // 入力の領域をそのまま使える演算
            Op::Reshape => self.take_or_copy(regs, expanded, slots),
            Op::Unary(op) => {
                let mut buf = self.take_or_copy(regs, expanded, slots)?;
                elementwise::unary(*op, buf.as_mut_slice(), self.parallelism(), self.kernel);
                Ok(buf)
            }
            Op::Binary(op) => self.binary(*op, regs, expanded, slots),
            // 出力の領域を借りる演算
            Op::Conv2d(p) => self.conv2d(p, regs, expanded, slots, scratch),
            Op::MatMul => self.matmul(packed, regs, expanded, slots, scratch),
            Op::ResizeNearest2d { scale } => {
                let mut out = self.output(slots)?;
                let (x, shape) = self.arg(regs, expanded, 0)?;
                layout::resize_nearest2d(
                    x,
                    rank4(shape)?,
                    *scale,
                    out.as_mut_slice(),
                    self.kernel.parallelism(self.execution),
                );
                Ok(out)
            }
            Op::GlobalAvgPool2d => {
                let mut out = self.output(slots)?;
                let x = self.data(regs, expanded, 0)?;
                pool::global_avg_pool2d(x, out.as_mut_slice(), self.execution, self.kernel)?;
                Ok(out)
            }
            Op::Pool2d(kind, p) => {
                let mut out = self.output(slots)?;
                let (x, xs) = self.arg(regs, expanded, 0)?;
                pool::pool2d(
                    *kind,
                    x,
                    rank4(xs)?,
                    p,
                    out.as_mut_slice(),
                    rank4(out_shape)?,
                    self.execution,
                    self.kernel,
                )?;
                Ok(out)
            }
            Op::LayerNorm { axis, epsilon } => {
                let mut out = self.output(slots)?;
                let (x, xs) = self.arg(regs, expanded, 0)?;
                let inner: usize = xs[*axis..].iter().product();
                let (gamma, _) = self.arg(regs, expanded, 1)?;
                let (beta, _) = self.arg(regs, expanded, 2)?;
                norm::layer_norm(
                    x,
                    inner,
                    *epsilon,
                    gamma,
                    beta,
                    out.as_mut_slice(),
                    self.execution,
                    self.kernel,
                )?;
                Ok(out)
            }
            Op::Softmax { axis } => {
                let mut out = self.output(slots)?;
                let (x, xs) = self.arg(regs, expanded, 0)?;
                let inner: usize = xs[axis + 1..].iter().product();
                norm::softmax(
                    x,
                    xs[*axis],
                    inner,
                    out.as_mut_slice(),
                    self.execution,
                    self.kernel,
                )?;
                Ok(out)
            }
            Op::Transpose { perm } => {
                let mut out = self.output(slots)?;
                let (x, xs) = self.arg(regs, expanded, 0)?;
                layout::transpose(
                    x,
                    xs,
                    perm,
                    out.as_mut_slice(),
                    out_shape,
                    self.parallelism(),
                );
                Ok(out)
            }
            Op::Concat { axis } => {
                let mut out = self.output(slots)?;
                let parts = (0..self.node.inputs.len())
                    .map(|slot| self.arg(regs, expanded, slot))
                    .collect::<Result<Vec<_>>>()?;
                layout::concat(
                    &parts,
                    *axis,
                    out.as_mut_slice(),
                    out_shape,
                    self.parallelism(),
                );
                Ok(out)
            }
            Op::Slice {
                axis, start, step, ..
            } => {
                let mut out = self.output(slots)?;
                let (x, xs) = self.arg(regs, expanded, 0)?;
                let start = start
                    .eval(self.symbols)
                    .and_then(|s| usize::try_from(s).ok())
                    .ok_or_else(|| Error::internal("slice start is out of range"))?;
                layout::slice(x, xs, *axis, start, *step, out.as_mut_slice(), out_shape);
                Ok(out)
            }
        }
    }

    /// 行列の積の右辺が、詰めた形を共有する定数なら、その詰めた値。最初に使うときに詰め、
    /// 呼び出しの間で共有する。
    fn packed_rhs(&self) -> Option<&'a [f32]> {
        let graph = self.graph;
        if !shares_packed_rhs(graph, self.node, self.kernel) {
            return None;
        }
        let (Some(Ref::Tensor(id)), Some((_, cache))) =
            (self.node.inputs.get(1), &graph.packed_rhs)
        else {
            return None;
        };
        let t = &graph.tensors[*id];
        let Weights::Half(values) = &t.data else {
            unreachable!("only compact matrices are cached")
        };
        let packed =
            cache.get_or_init(|| gemm::pack_half_rhs(values, t.shape[0], t.shape[1], self.kernel));
        Some(packed.as_slice())
    }

    /// このノードが読む大きい `f16` の定数を、このノードの間だけ `f32` に広げる (重みそのものは
    /// 書き換えないので、同時に走る呼び出しが共有できる)。どの定数を広げるかは割り当てが決めて
    /// いる ([`widens`])。
    fn widen_constants(&self, slots: &mut Slots) -> Result<Vec<(usize, Buf)>> {
        let mut expanded: Vec<(usize, Buf)> = Vec::new();
        for &(t, slot) in &self.plan.widen[self.index] {
            let constant = &self.graph.tensors[t];
            let Some(len) = constant.data.compact_len() else {
                return Err(Error::internal("a widened constant is not compact"));
            };
            let mut buf = slots.take(slot, len)?;
            constant.widen_into(buf.as_mut_slice(), self.kernel);
            expanded.push((t, buf));
        }
        Ok(expanded)
    }

    /// 畳み込み。`f16` の重みは広げずに渡す (畳み込みが使う分だけを自分で広げる)。
    fn conv2d(
        &self,
        p: &Conv2d,
        regs: &Registers<'_>,
        expanded: &Expanded,
        slots: &mut Slots,
        scratch: &mut [f32],
    ) -> Result<Buf> {
        let mut out = self.output(slots)?;
        let (x, xs) = self.arg(regs, expanded, 0)?;
        let weight = match self.node.inputs[1] {
            Ref::Tensor(t) if let Weights::Half(values) = &self.graph.tensors[t].data => {
                gemm::Matrix::Half(values)
            }
            _ => gemm::Matrix::Float(self.arg(regs, expanded, 1)?.0),
        };
        let w_shape = self.shape(1);
        let bias = match self.node.inputs.get(2) {
            Some(_) => Some(self.data(regs, expanded, 2)?),
            None => None,
        };
        let args = ConvArgs {
            x,
            x_shape: rank4(xs)?,
            weight,
            w_shape: rank4(w_shape)?,
            bias,
            params: p,
            out_shape: rank4(self.out_shape())?,
        };
        conv::conv2d(
            &args,
            out.as_mut_slice(),
            self.execution,
            self.kernel,
            scratch,
        )?;
        Ok(out)
    }

    /// 行列の積。右辺が、詰めた値 `packed` を共有する定数か、帯の順で持つ定数なら、それを読む。
    fn matmul(
        &self,
        packed: Option<&[f32]>,
        regs: &Registers<'_>,
        expanded: &Expanded,
        slots: &mut Slots,
        scratch: &mut [f32],
    ) -> Result<Buf> {
        let mut out = self.output(slots)?;
        let (a, a_shape) = self.arg(regs, expanded, 0)?;
        let strips = strips_rhs(self.graph, self.node, self.kernel);
        let arranged = match (packed, strips) {
            (Some(packed), _) => Some(gemm::Rhs::Packed(packed)),
            (None, Some(strips)) => Some(gemm::Rhs::HalfStrips(strips)),
            (None, None) => None,
        };
        if let Some(b) = arranged {
            let dims = self.shape(1);
            let g = gemm::Gemm {
                m: a.len() / dims[0],
                n: dims[1],
                k: dims[0],
                a: gemm::Matrix::Float(a),
                b,
                bias: None,
                relu: false,
            };
            gemm::gemm(
                &g,
                out.as_mut_slice(),
                self.execution,
                self.kernel,
                self.parallelism(),
                scratch,
            )?;
        } else {
            let (b, b_shape) = self.arg(regs, expanded, 1)?;
            gemm::matmul(
                a,
                a_shape,
                b,
                b_shape,
                out.as_mut_slice(),
                self.execution,
                self.kernel,
                scratch,
            )?;
        }
        Ok(out)
    }

    /// 要素ごとの演算。割り当てが「入力の領域に書く」と決めていれば、その入力の領域を引き取って
    /// 書く。そうでなければ出力の領域を借りる。
    fn binary(
        &self,
        op: Binary,
        regs: &mut Registers<'_>,
        expanded: &Expanded,
        slots: &mut Slots,
    ) -> Result<Buf> {
        let out_shape = self.out_shape();
        if let Some(v) = self.plan.inplace[self.index] {
            let slot = self
                .node
                .inputs
                .iter()
                .position(|&r| r == Ref::Value(v))
                .ok_or_else(|| Error::internal("the value to write into is not an input"))?;
            let mut acc = take(regs, v)?;
            let b = self.arg(regs, expanded, 1 - slot)?;
            elementwise::binary_assign(op, acc.as_mut_slice(), out_shape, b, self.parallelism());
            return Ok(acc);
        }
        let mut out = self.output(slots)?;
        elementwise::binary(
            op,
            self.arg(regs, expanded, 0)?,
            self.arg(regs, expanded, 1)?,
            out.as_mut_slice(),
            out_shape,
            self.parallelism(),
        );
        Ok(out)
    }

    /// 枠 `slot` の入力の値。`f16` の定数は `expanded` に広げたものを読む。
    fn data<'r>(
        &self,
        regs: &'r Registers<'_>,
        expanded: &'r Expanded,
        slot: usize,
    ) -> Result<&'r [f32]>
    where
        'a: 'r,
    {
        match self.node.inputs[slot] {
            Ref::Value(v) => regs[v]
                .as_ref()
                .map(Value::as_slice)
                .ok_or_else(|| unavailable(v)),
            Ref::Tensor(t) => match &self.graph.tensors[t].data {
                Weights::Float(v) => Ok(v),
                Weights::Half(_) | Weights::HalfStrips(_) => expanded
                    .iter()
                    .find(|(id, _)| *id == t)
                    .map(|(_, v)| v.as_slice())
                    .ok_or_else(|| Error::internal("missing expanded constant")),
            },
        }
    }

    /// 枠 `slot` の入力の形。
    fn shape(&self, slot: usize) -> &'a [usize] {
        self.graph.input_shape(self.node.inputs[slot], self.shapes)
    }

    /// 枠 `slot` の入力の値と形。
    fn arg<'r>(
        &self,
        regs: &'r Registers<'_>,
        expanded: &'r Expanded,
        slot: usize,
    ) -> Result<(&'r [f32], &'a [usize])>
    where
        'a: 'r,
    {
        Ok((self.data(regs, expanded, slot)?, self.shape(slot)))
    }

    /// 最初の入力の領域を引き取るか (割り当てがそう決めていれば)、出力の領域に写しを作る。
    fn take_or_copy(
        &self,
        regs: &mut Registers<'_>,
        expanded: &Expanded,
        slots: &mut Slots,
    ) -> Result<Buf> {
        match self.plan.inplace[self.index] {
            Some(v) => take(regs, v),
            None => {
                let mut out = self.output(slots)?;
                out.as_mut_slice()
                    .copy_from_slice(self.data(regs, expanded, 0)?);
                Ok(out)
            }
        }
    }

    /// 出力の形。
    fn out_shape(&self) -> &'a [usize] {
        &self.shapes[self.node.output]
    }

    /// 割り当てが決めた出力の領域。中身は決まっていないので、演算が全要素を書く。
    fn output(&self, slots: &mut Slots) -> Result<Buf> {
        slots.take(
            self.plan.out_slot[self.index],
            elements(self.out_shape()) as usize,
        )
    }

    /// この経路で演算の内側のループに使う並列。
    fn parallelism(&self) -> Parallelism {
        self.kernel.parallelism(self.execution)
    }
}

/// 値 `v` の領域を引き取る (割り当てが、このノードで読み終わる値だと決めている)。
fn take(regs: &mut Registers<'_>, v: usize) -> Result<Buf> {
    match regs[v].take() {
        Some(Value::Owned(buf)) => Ok(buf),
        // グラフの入力は借りたままなので、割り当ては引き取らせない
        Some(Value::Input(_)) => Err(Error::internal("the graph input cannot be written into")),
        None => Err(unavailable(v)),
    }
}

/// 読むはずの値がないときの誤り (検証済みのグラフでは起きない)。
fn unavailable(v: usize) -> Error {
    Error::internal(format!("value {v} is not available"))
}

fn rank4(shape: &[usize]) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(shape).map_err(|_| Error::internal("expected a rank-4 shape"))
}
#[cfg(test)]
mod tests {
    use half::f16;
    use miwake_core::Parallelism;

    use super::*;
    use crate::graph::Constant;
    use crate::kernels::testutil::{fast_kernels, lcg, same_bits};
    use crate::op::{Activation, Binary, Conv2d, Pool2d, PoolKind, Unary};
    use crate::testutil::{constant, graph, halves, node};

    const PARALLELISMS: [Parallelism; 2] = [Parallelism::Auto, Parallelism::Serial];

    /// 基準の経路、可搬の速い経路、(CPU が対応していれば) AVX2 の速い経路。
    fn kernels() -> impl Iterator<Item = Kernel> {
        std::iter::once(Kernel::Reference).chain(fast_kernels())
    }

    /// 形 `shape` の、`[-1, 1)` の決まった値の入力。
    fn input(shape: &[usize], seed: u32) -> Tensor {
        Tensor::from_parts(shape.to_vec(), lcg(seed, shape.iter().product()))
    }

    /// 読み込みと同じ検証 (寿命と詰めた右辺の選択を含む) を済ませたグラフ。
    fn validated(mut graph: Graph) -> Graph {
        graph.validate().unwrap();
        graph
    }

    /// 並列の指定だけを変えて実行する。
    fn execute(graph: &Graph, x: &Tensor, kernel: Kernel, parallelism: Parallelism) -> Tensor {
        let execution = Execution {
            parallelism,
            ..Execution::default()
        };
        // 1 回目は空の作業領域、2 回目は汚した作業領域で実行する。結果は作業領域の中身によらない
        let mut workspace = Workspace::new();
        let total = Budget::Total;
        let first = run(graph, x, &execution, kernel, None, &mut workspace, total).unwrap();
        workspace.recycle(first.clone());
        workspace.poison(f32::NAN);
        let second = run(graph, x, &execution, kernel, None, &mut workspace, total).unwrap();
        // 領域を手放しながらの実行 (作業領域を渡さない実行) も同じ
        let third = run(
            graph,
            x,
            &execution,
            kernel,
            None,
            &mut Workspace::new(),
            Budget::Peak,
        )
        .unwrap();
        for other in [&second, &third] {
            assert_eq!(first.shape(), other.shape());
            assert!(
                same_bits(first.data(), other.data()),
                "the result depends on how the buffers were handed out"
            );
        }
        first
    }

    /// 形と、すべての要素のビット列が同じかどうか。
    fn same(a: &Tensor, b: &Tensor) -> bool {
        a.shape() == b.shape() && same_bits(a.data(), b.data())
    }

    /// `build(true)` (定数を `f16` のまま持つグラフ) が、`build(false)` (同じ値をあらかじめ `f32` に
    /// 広げたグラフ) と、どの経路でも同じ形・同じビット列を出すことを確かめる。
    ///
    /// `f16` のグラフは経路ごとに新しく作る (速い経路が、先に走った基準の経路に頼らないことも見る)。
    /// 同じグラフで 2 回実行し、2 回目 (詰めた右辺を使い回す) も同じであることを見る。
    #[track_caller]
    fn assert_compact_matches_expanded(build: impl Fn(bool) -> Graph, x: &Tensor) {
        let is_float = |t: &Constant| matches!(t.data, Weights::Float(_));
        let expanded = validated(build(false));
        assert!(expanded.tensors.iter().all(is_float));
        let want = execute(&expanded, x, Kernel::Reference, Parallelism::Serial);
        for kernel in kernels() {
            for parallelism in PARALLELISMS {
                let at = format!("{kernel:?} {parallelism:?}");
                assert!(
                    same(&execute(&expanded, x, kernel, parallelism), &want),
                    "expanded, {at}"
                );
                let compact = validated(build(true));
                assert!(!compact.tensors.iter().all(is_float));
                for round in 0..2 {
                    let got = execute(&compact, x, kernel, parallelism);
                    assert_eq!(got.shape(), want.shape(), "{at}");
                    assert!(same_bits(got.data(), want.data()), "{at}, run {round}");
                }
            }
        }
    }

    /// 右辺 `b` (`k × n`、行優先) を 16 列の帯ごとに並べ直したもの。帯の中は行ごとに 16 列で、
    /// 足りない列は 0。
    fn strips(b: &[f32], k: usize, n: usize) -> Vec<f32> {
        let count = n.div_ceil(16);
        let mut out = vec![0.0; count * k * 16];
        for s in 0..count {
            for r in 0..k {
                for c in 0..16.min(n - s * 16) {
                    out[(s * k + r) * 16 + c] = b[r * n + s * 16 + c];
                }
            }
        }
        out
    }

    /// 入力 `[2, 5, k]` に、定数の行列 (`[k, n]`) を順に右から掛けるグラフ。
    fn matmul_chain(rhs: &[([usize; 2], Vec<f16>)], compact: bool) -> Graph {
        let mut shapes = vec![vec![2, 5, rhs[0].0[0]]];
        let mut tensors = Vec::new();
        let mut nodes = Vec::new();
        for (i, (shape, values)) in rhs.iter().enumerate() {
            tensors.push(constant(shape, values, compact));
            nodes.push(node(Op::MatMul, &[Ref::Value(i), Ref::Tensor(i)], i + 1));
            shapes.push(vec![2, 5, shape[1]]);
        }
        let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
        graph(&shapes, tensors, nodes)
    }

    /// 1 帯 (`k × 16` 要素) がスレッドの領域の上限 (1 MiB) を超える積は、帯を並べる領域を割り当てに
    /// 入れる (行優先の定数でも、帯の順で持つ `f16` の定数でも)。結果は、どの経路でも同じ。
    #[test]
    fn a_product_with_long_strips_takes_its_strip_area_from_the_plan() {
        let k = 16_385;
        // 1 つ目の定数が、詰めた形を共有する (詰めた長さが長い方)。2 つ目は帯の順で持つ
        let rhs = [([64, k], halves(51, 64 * k)), ([k, 2], halves(52, k * 2))];
        let chain = |compact| {
            let mut g = matmul_chain(&rhs, compact);
            // 入力は [1, 1, 64] (行は 1 本)
            for value in &mut g.values {
                value.dims[0] = crate::meta::Dim::Const(1);
                value.dims[1] = crate::meta::Dim::Const(1);
            }
            g
        };
        let shapes = vec![vec![1, 1, 64], vec![1, 1, k], vec![1, 1, 2]];
        for compact in [false, true] {
            let g = validated(chain(compact));
            assert_eq!(g.packed_rhs.is_some(), compact);
            for kernel in fast_kernels() {
                let lens: Vec<usize> = g
                    .nodes
                    .iter()
                    .map(|node| scratch_len(&g, node, &shapes, kernel))
                    .collect();
                // 行優先の定数は、どちらも帯を並べる。1 つ目は 1 帯が小さいので、スレッドの領域で足りる。
                // `f16` の定数は、1 つ目をそのまま読み、2 つ目を帯ごとに広げる
                assert_eq!(lens, [0, k * 16], "compact {compact} {kernel:?}");
            }
            let reference = Kernel::Reference;
            assert_eq!(scratch_len(&g, &g.nodes[1], &shapes, reference), 0);
        }
        assert_compact_matches_expanded(chain, &input(&[1, 1, 64], 9));
    }

    /// 出力に要素が無い積は計算をしないので、帯を並べる領域も取らない。
    #[test]
    fn a_product_without_elements_needs_no_strip_area() {
        let cut = Op::Slice {
            axis: 1,
            start: crate::meta::Dim::Const(0),
            end: crate::meta::Dim::Const(8),
            step: 1,
        };
        for batch in [2, 0] {
            let (a, b): (&[usize], &[usize]) = (&[batch, 129, 8], &[batch, 8, 8]);
            let g = graph(
                &[a, b, a],
                vec![],
                vec![
                    node(cut.clone(), &[Ref::Value(0)], 1),
                    node(Op::MatMul, &[Ref::Value(0), Ref::Value(1)], 2),
                ],
            );
            let shapes = vec![a.to_vec(), b.to_vec(), a.to_vec()];
            for kernel in fast_kernels() {
                let len = scratch_len(&g, &g.nodes[1], &shapes, kernel);
                // 129 行の積は、帯 (8 × 16 要素) を共有する
                assert_eq!(len, if batch == 0 { 0 } else { 8 * 16 }, "{kernel:?}");
            }
        }
    }

    /// 出力に要素が無いノードは、計算をしない。読む `f16` の定数を広げず、詰めた形も作らず、領域も
    /// 取らない。
    #[test]
    fn a_node_without_output_elements_neither_widens_nor_packs_its_constants() {
        let cut = Op::Slice {
            axis: 1,
            start: crate::meta::Dim::Const(0),
            end: crate::meta::Dim::Const(0),
            step: 1,
        };
        let (full, none): (&[usize], &[usize]) = (&[2, 5, 64], &[2, 0, 64]);
        let build = || {
            validated(graph(
                &[full, none, none, none],
                vec![
                    constant(&[64, 64], &halves(61, 64 * 64), true),
                    constant(&[64], &halves(62, 64), true),
                ],
                vec![
                    node(cut.clone(), &[Ref::Value(0)], 1),
                    // 右辺は、速い経路が詰めた形を共有する定数 (基準の経路は広げて読む)
                    node(Op::MatMul, &[Ref::Value(1), Ref::Tensor(0)], 2),
                    // 要素ごとの演算は、定数を広げて読む
                    node(Op::Binary(Binary::Add), &[Ref::Value(2), Ref::Tensor(1)], 3),
                ],
            ))
        };
        let x = input(full, 11);
        for kernel in kernels() {
            for budget in [Budget::Total, Budget::Peak] {
                let g = build();
                let (_, cache) = g.packed_rhs.as_ref().expect("an operand is selected");
                let mut workspace = Workspace::new();
                let execution = Execution::default();
                let out = run(&g, &x, &execution, kernel, None, &mut workspace, budget).unwrap();
                assert_eq!(out.shape(), none, "{kernel:?} {budget:?}");
                assert!(out.data().is_empty());
                assert!(cache.get().is_none(), "{kernel:?}: packed for nothing");
                assert_eq!(workspace.allocated_bytes(), 0, "{kernel:?} {budget:?}");
            }
        }
    }

    #[test]
    fn the_selected_compact_matmul_operand_is_packed_once_and_the_others_are_widened() {
        // (右辺の形の並び, 詰めた形を共有する定数の番号)。[64, 70] は 16 列の帯に端数がある。
        // 詰めた長さは [64, 64] が 4096、[64, 70] が 5120、[70, 64] が 4480。長い方を選び、同じ長さなら
        // 番号の大きい方を選ぶ
        let cases: [(&[[usize; 2]], usize); 5] = [
            (&[[64, 64]], 0),
            (&[[64, 70]], 0),
            (&[[64, 70], [70, 64]], 0),
            (&[[64, 64], [64, 70]], 1),
            (&[[64, 64], [64, 64]], 1),
        ];
        for (shapes, selected) in cases {
            let rhs: Vec<([usize; 2], Vec<f16>)> = shapes
                .iter()
                .enumerate()
                .map(|(i, &[k, n])| ([k, n], halves(40 + i as u32, k * n)))
                .collect();
            let build = |compact| matmul_chain(&rhs, compact);
            let x = input(&[2, 5, shapes[0][0]], 7);
            assert_compact_matches_expanded(build, &x);

            // `f32` で持つ定数は共有の対象にしない
            let expanded = validated(build(false));
            assert!(expanded.packed_rhs.is_none(), "{shapes:?}");
            let want = execute(&expanded, &x, Kernel::Reference, Parallelism::Serial);
            let ([k, n], values) = &rhs[selected];
            let floats: Vec<f32> = values.iter().map(|v| v.to_f32()).collect();
            let packed = strips(&floats, *k, *n);
            let shared = |graph: &Graph| -> Option<Vec<f32>> {
                let (id, cache) = graph.packed_rhs.as_ref().expect("an operand is selected");
                assert_eq!(*id, selected, "{shapes:?}");
                cache.get().cloned()
            };
            for kernel in kernels() {
                let compact = validated(build(true));
                assert!(
                    shared(&compact).is_none(),
                    "{shapes:?}: packed before a run"
                );
                let first = execute(&compact, &x, kernel, Parallelism::Auto);
                match kernel {
                    // 基準の経路は詰めず、広げて読む
                    Kernel::Reference => assert!(shared(&compact).is_none(), "{shapes:?}"),
                    // 速い経路は最初の実行で詰める
                    Kernel::Fast { .. } => {
                        let got = shared(&compact).expect("the first fast run packs the operand");
                        assert!(same_bits(&got, &packed), "{shapes:?} {kernel:?}");
                    }
                }
                let second = execute(&compact, &x, kernel, Parallelism::Auto);
                assert!(same(&first, &want), "{shapes:?} {kernel:?}");
                assert!(same(&second, &want), "{shapes:?} {kernel:?}");
            }

            // 詰めた後でも、基準の経路は元の並びの重みを読む
            for fast in fast_kernels() {
                let compact = validated(build(true));
                for kernel in [fast, Kernel::Reference, fast] {
                    let got = execute(&compact, &x, kernel, Parallelism::Serial);
                    assert!(same(&got, &want), "{shapes:?} {kernel:?}");
                    assert!(same_bits(&shared(&compact).unwrap(), &packed));
                }
            }
        }
    }

    #[test]
    fn compact_matmul_operands_that_are_not_shared_are_widened() {
        let matmul = |inputs: &[Ref]| vec![node(Op::MatMul, inputs, 1)];
        let (x, t) = (Ref::Value(0), Ref::Tensor(0));

        // 前の軸がある右辺 (積ごとに右辺が違う)
        let b = halves(21, 2 * 64 * 64);
        let build = |compact| {
            let tensors = vec![constant(&[2, 64, 64], &b, compact)];
            graph(&[&[2, 5, 64], &[2, 5, 64]], tensors, matmul(&[x, t]))
        };
        assert!(validated(build(true)).packed_rhs.is_none());
        assert_compact_matches_expanded(build, &input(&[2, 5, 64], 8));

        // 左辺の定数
        let a = halves(22, 64 * 64);
        let build = |compact| {
            let tensors = vec![constant(&[64, 64], &a, compact)];
            graph(&[&[64, 5], &[64, 5]], tensors, matmul(&[t, x]))
        };
        assert!(validated(build(true)).packed_rhs.is_none());
        assert_compact_matches_expanded(build, &input(&[64, 5], 9));

        // 行列の積でない演算が読む行列
        let c = halves(23, 64 * 64);
        let build = |compact| {
            let tensors = vec![constant(&[64, 64], &c, compact)];
            let nodes = vec![node(Op::Binary(Binary::Add), &[x, t], 1)];
            graph(&[&[64, 64], &[64, 64]], tensors, nodes)
        };
        assert!(validated(build(true)).packed_rhs.is_none());
        assert_compact_matches_expanded(build, &input(&[64, 64], 10));

        // 行か列のない右辺
        for (xs, ts, out) in [([5, 0], [0, 64], [5, 64]), ([5, 64], [64, 0], [5, 0])] {
            let tensors = vec![Constant {
                shape: ts.to_vec(),
                data: Weights::Half(Vec::new()),
            }];
            let empty = validated(graph(&[&xs, &out], tensors, matmul(&[x, t])));
            assert!(empty.packed_rhs.is_none(), "{ts:?}");
            for kernel in kernels() {
                let got = execute(&empty, &input(&xs, 11), kernel, Parallelism::Auto);
                assert_eq!(got.shape(), out);
                assert!(got.data().iter().all(|v| v.to_bits() == 0), "{ts:?}");
            }
        }
    }

    #[test]
    fn matmul_operands_are_kept_in_strip_order_unless_another_node_reads_them() {
        let (x, t) = (Ref::Value(0), |i| Ref::Tensor(i));
        let a = halves(41, 64 * 70);
        let b = halves(42, 70 * 64);
        let c = halves(43, 64 * 64);
        // テンソル 0 と 1 は行列の積の右辺だけ。テンソル 2 は、行列の積の右辺と、足し算の両方が読む
        let build = |compact| {
            let tensors = vec![
                constant(&[64, 70], &a, compact),
                constant(&[70, 64], &b, compact),
                constant(&[64, 64], &c, compact),
            ];
            let (s, w): (&[usize], &[usize]) = (&[64, 64], &[64, 70]);
            let nodes = vec![
                node(Op::MatMul, &[x, t(0)], 1),
                node(Op::MatMul, &[Ref::Value(1), t(1)], 2),
                node(Op::MatMul, &[Ref::Value(2), t(2)], 3),
                node(Op::MatMul, &[Ref::Value(3), t(0)], 4),
                node(Op::MatMul, &[Ref::Value(4), t(1)], 5),
                node(Op::Binary(Binary::Add), &[Ref::Value(5), t(2)], 6),
            ];
            graph(&[s, w, s, s, w, s, s], tensors, nodes)
        };
        let compact = validated(build(true));
        // 詰めた形を共有するのは 1 枚 (長い方のテンソル 0)。右辺だけのテンソル 1 は帯の順で持ち、
        // 足し算も読むテンソル 2 は行優先のまま持つ
        assert_eq!(compact.packed_rhs.as_ref().map(|(id, _)| *id), Some(0));
        assert!(matches!(compact.tensors[0].data, Weights::Half(_)));
        assert!(matches!(compact.tensors[1].data, Weights::HalfStrips(_)));
        assert!(matches!(compact.tensors[2].data, Weights::Half(_)));
        // 要素数は、並べ替える前のまま (帯の端数の埋め草を数えない)
        assert_eq!(compact.tensors[1].data.len(), 70 * 64);
        assert_compact_matches_expanded(build, &input(&[64, 64], 13));
    }

    #[test]
    fn the_shared_packed_operand_is_limited_to_nine_mebibytes() {
        // 詰めた長さが 2304 × 1024 = 2359296 要素 (9 MiB) までは共有し、帯が 1 つ増えると共有しない
        for (n, shared) in [(1024, true), (1025, false)] {
            let b = halves(31, 2304 * n);
            let build = |compact| {
                let tensors = vec![constant(&[2304, n], &b, compact)];
                let nodes = vec![node(Op::MatMul, &[Ref::Value(0), Ref::Tensor(0)], 1)];
                graph(&[&[3, 2304], &[3, n]], tensors, nodes)
            };
            let compact = validated(build(true));
            assert_eq!(compact.packed_rhs.is_some(), shared, "{n} columns");
            assert_compact_matches_expanded(build, &input(&[3, 2304], 12));
        }
    }

    #[test]
    fn compact_convolution_weights_match_expanded_weights() {
        struct Case {
            x: [usize; 4],
            weight: [usize; 4],
            /// バイアスがあるか。`Some(true)` ならバイアスも `f16` のまま持つ。
            bias: Option<bool>,
            params: Conv2d,
            out: [usize; 4],
        }
        let conv = |stride, pad, groups, activation| Conv2d {
            stride,
            pad,
            groups,
            activation,
        };
        let (none, relu) = (Activation::None, Activation::Relu);
        let cases = [
            // 1×1 (入力がそのまま右辺の行列になる)
            Case {
                x: [1, 64, 3, 7],
                weight: [64, 64, 1, 1],
                bias: Some(false),
                params: conv([1, 1], [0; 4], 1, relu),
                out: [1, 64, 3, 7],
            },
            // 重みの行が k の区間 (256) をまたぎ、8 個ずつ広げた残りが出る
            Case {
                x: [1, 300, 2, 9],
                weight: [16, 300, 1, 1],
                bias: None,
                params: conv([1, 1], [0; 4], 1, none),
                out: [1, 16, 2, 9],
            },
            // 3×3 (im2col)
            Case {
                x: [2, 32, 5, 9],
                weight: [16, 32, 3, 3],
                bias: Some(false),
                params: conv([2, 1], [1, 0, 1, 2], 1, none),
                out: [2, 16, 3, 9],
            },
            // バイアスも f16 のまま
            Case {
                x: [1, 1, 2, 3],
                weight: [4096, 1, 1, 1],
                bias: Some(true),
                params: conv([1, 1], [0; 4], 1, relu),
                out: [1, 4096, 2, 3],
            },
            // depthwise (チャネルごとに重みの行を広げる)
            Case {
                x: [2, 512, 2, 20],
                weight: [512, 1, 1, 8],
                bias: None,
                params: conv([1, 1], [0; 4], 512, none),
                out: [2, 512, 2, 13],
            },
            Case {
                x: [1, 1024, 3, 4],
                weight: [1024, 1, 2, 2],
                bias: Some(false),
                params: conv([1, 2], [1, 0, 0, 1], 1024, relu),
                out: [1, 1024, 3, 2],
            },
            Case {
                x: [1, 4096, 1, 2],
                weight: [4096, 1, 1, 1],
                bias: Some(true),
                params: conv([1, 1], [0; 4], 4096, none),
                out: [1, 4096, 1, 2],
            },
        ];
        for (i, case) in cases.iter().enumerate() {
            let weight = halves(70 + i as u32, case.weight.iter().product());
            let bias = halves(80 + i as u32, case.weight[0]);
            let build = |compact: bool| {
                let mut tensors = vec![constant(&case.weight, &weight, compact)];
                let mut inputs = vec![Ref::Value(0), Ref::Tensor(0)];
                if let Some(half) = case.bias {
                    tensors.push(constant(&[case.weight[0]], &bias, compact && half));
                    inputs.push(Ref::Tensor(1));
                }
                let nodes = vec![node(Op::Conv2d(case.params.clone()), &inputs, 1)];
                graph(&[&case.x, &case.out], tensors, nodes)
            };
            assert_compact_matches_expanded(build, &input(&case.x, 90 + i as u32));
        }
    }

    #[test]
    fn compact_constants_are_widened_for_the_node_that_reads_them() {
        // 最後の軸が 4096 の LayerNorm の係数とバイアス
        let (scale, bias) = (halves(51, 4096), halves(52, 4096));
        let (s, b) = (Ref::Tensor(0), Ref::Tensor(1));
        let build = |compact| {
            let norm = || Op::LayerNorm {
                axis: 2,
                epsilon: 1e-5,
            };
            let full: &[usize] = &[1, 3, 4096];
            graph(
                &[full, full, full, full, full, &[4096], full],
                vec![
                    constant(&[4096], &scale, compact),
                    constant(&[4096], &bias, compact),
                ],
                vec![
                    node(norm(), &[Ref::Value(0), s, b], 1),
                    // 同じ定数を 2 つの枠から読む
                    node(norm(), &[Ref::Value(1), s, s], 2),
                    // 値の領域を引き取って、定数を足す
                    node(Op::Binary(Binary::Add), &[Ref::Value(2), b], 3),
                    // 定数が左
                    node(Op::Binary(Binary::Mul), &[s, Ref::Value(3)], 4),
                    // 両方の枠が同じ定数
                    node(Op::Binary(Binary::Add), &[b, b], 5),
                    node(Op::Binary(Binary::Mul), &[Ref::Value(4), Ref::Value(5)], 6),
                ],
            )
        };
        assert_compact_matches_expanded(build, &input(&[1, 3, 4096], 3));
    }

    #[test]
    fn feature_operators_preserve_bits_across_kernels_and_thread_counts() {
        let samples = [
            -0.0,
            0.0,
            -12.0,
            -8.0,
            -5.0,
            -1.0,
            1.0,
            8.0,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ];
        let shape = [2, samples.len(), 2, 1024];
        let size = shape[2] * shape[3];
        let x = Tensor::from_parts(
            shape.to_vec(),
            (0..shape.iter().product::<usize>())
                .map(|i| samples[(i / size) % samples.len()])
                .collect(),
        );
        let pooled = [shape[0], shape[1], 1, 1];
        for (op, out_shape) in [
            (Op::Unary(Unary::Gelu), &shape),
            (
                Op::Unary(Unary::HardSigmoid {
                    alpha: 0.25,
                    beta: 0.5,
                }),
                &shape,
            ),
            (Op::GlobalAvgPool2d, &pooled),
        ] {
            let g = validated(graph(
                &[&shape, out_shape],
                vec![],
                vec![node(op.clone(), &[Ref::Value(0)], 1)],
            ));
            let want = execute(&g, &x, Kernel::Reference, Parallelism::Serial);
            let step = if out_shape == &pooled { 1 } else { size };
            let first: Vec<_> = want
                .data()
                .iter()
                .step_by(step)
                .take(samples.len())
                .copied()
                .collect();
            assert!(first.last().unwrap().is_nan());
            match op {
                Op::Unary(Unary::Gelu) => {
                    // erfc を倍精度で求めた参照値を最も近い f32 に丸めたビット列。
                    let bits = [
                        0x80000000, 0, 0x8add6065, 0xa7b34e96, 0xb5c05e5d, 0xbe227686, 0x3f57625f,
                        0x41000000, 0x80000000, 0x7f800000,
                    ];
                    for (&v, b) in first.iter().zip(bits) {
                        assert_eq!(v.to_bits(), b);
                    }
                }
                Op::Unary(Unary::HardSigmoid { .. }) => assert_eq!(
                    &first[..10],
                    &[0.5, 0.5, 0.0, 0.0, 0.0, 0.25, 0.75, 1.0, 0.0, 1.0]
                ),
                Op::GlobalAvgPool2d => assert_eq!(&first[..10], &samples[..10]),
                _ => unreachable!(),
            }
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                for kernel in kernels() {
                    let got = pool.install(|| execute(&g, &x, kernel, Parallelism::Auto));
                    assert!(same(&got, &want), "{op:?} {kernel:?} {threads}");
                }
            }
        }
    }

    #[test]
    fn every_other_operator_reads_compact_constants() {
        let values = halves(61, 4096);
        let t = Ref::Tensor(0);
        let pool = || Pool2d {
            kernel: [2, 2],
            stride: [2, 2],
            pad: [0; 4],
        };
        // (定数 [1, 1, 64, 64] を読む演算, その入力, 出力の形)
        let cases: Vec<(Op, Vec<Ref>, &[usize])> = vec![
            (Op::Unary(Unary::Sigmoid), vec![t], &[1, 1, 64, 64]),
            (Op::Unary(Unary::Gelu), vec![t], &[1, 1, 64, 64]),
            (
                Op::Unary(Unary::HardSigmoid {
                    alpha: 0.2,
                    beta: 0.5,
                }),
                vec![t],
                &[1, 1, 64, 64],
            ),
            (Op::GlobalAvgPool2d, vec![t], &[1, 1, 1, 1]),
            (Op::Reshape, vec![t], &[2, 32, 64]),
            (
                Op::Transpose {
                    perm: vec![3, 0, 2, 1],
                },
                vec![t],
                &[64, 1, 64, 1],
            ),
            (
                Op::Slice {
                    axis: 3,
                    start: Dim::Const(1),
                    end: Dim::Const(64),
                    step: 3,
                },
                vec![t],
                &[1, 1, 64, 21],
            ),
            (Op::Softmax { axis: 2 }, vec![t], &[1, 1, 64, 64]),
            (Op::Pool2d(PoolKind::Max, pool()), vec![t], &[1, 1, 32, 32]),
            (Op::Pool2d(PoolKind::Avg, pool()), vec![t], &[1, 1, 32, 32]),
            (Op::Concat { axis: 1 }, vec![t, t], &[1, 2, 64, 64]),
        ];
        for (op, inputs, out) in cases {
            // 演算の結果を、同じ形の入力に足して出力にする
            let build = |compact| {
                let tensors = vec![constant(&[1, 1, 64, 64], &values, compact)];
                let nodes = vec![
                    node(op.clone(), &inputs, 1),
                    node(Op::Binary(Binary::Add), &[Ref::Value(0), Ref::Value(1)], 2),
                ];
                graph(&[out, out, out], tensors, nodes)
            };
            assert_compact_matches_expanded(build, &input(out, 5));
        }
    }
}
