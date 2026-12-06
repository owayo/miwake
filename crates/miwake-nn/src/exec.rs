//! グラフの実行。ノードを順に実行し、最後の読み手が済んだ値はすぐに捨てる。

use std::time::{Duration, Instant};

use miwake_core::{Error, Execution, Result};

use crate::graph::{Graph, Node, Op, Ref, Weights, elements};
use crate::kernels::conv::{self, ConvArgs};
use crate::kernels::elementwise::{self, Binary};
use crate::kernels::pool::{self, PoolKind};
use crate::kernels::{Kernel, gemm, layout, norm};
use crate::meta::Dim;
use crate::tensor::Tensor;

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
}

type Registers = [Option<Vec<f32>>];

/// グラフを実行する。中断と期限は、計算を始める前、各ノードの前と、成功を返す直前に確かめる
/// (大きな演算は途中の区切りでも確かめる)。
pub(crate) fn run(
    graph: &Graph,
    input: &Tensor,
    execution: &Execution,
    kernel: Kernel,
    mut timings: Option<&mut Vec<NodeTiming>>,
) -> Result<Tensor> {
    let symbols = bind(graph, input.shape())?;
    // 受け付けた入力の形は、読み込み時にすべて確かめてある
    let shapes = graph.shapes(&symbols).map_err(Error::internal)?;
    execution.check()?;
    let mut regs: Vec<Option<Vec<f32>>> = vec![None; graph.values.len()];
    regs[graph.input] = Some(input.data().to_vec());
    for (i, node) in graph.nodes.iter().enumerate() {
        execution.check()?;
        let started = timings.is_some().then(Instant::now);
        let out = step(
            graph, i, node, &mut regs, &shapes, &symbols, execution, kernel,
        )?;
        regs[node.output] = Some(out);
        for &v in &graph.frees[i] {
            regs[v] = None;
        }
        if let (Some(t), Some(s)) = (timings.as_deref_mut(), started) {
            t.push(NodeTiming {
                index: i,
                name: node.name.clone(),
                op: node.op.name(),
                elapsed: s.elapsed(),
            });
        }
    }
    let data = regs[graph.output]
        .take()
        .ok_or_else(|| Error::internal("the graph output was not produced"))?;
    // 期限を過ぎてから、または中断を求められてから成功を返さない
    execution.check()?;
    Ok(Tensor::from_parts(shapes[graph.output].clone(), data))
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

type Expanded = [(usize, Vec<f32>)];

fn data<'a>(
    graph: &'a Graph,
    regs: &'a Registers,
    expanded: &'a Expanded,
    r: Ref,
) -> Result<&'a [f32]> {
    match r {
        Ref::Value(v) => regs[v]
            .as_deref()
            .ok_or_else(|| Error::internal(format!("value {v} is not available"))),
        Ref::Tensor(t) => match &graph.tensors[t].data {
            Weights::Float(v) => Ok(v),
            Weights::Half(_) => expanded
                .iter()
                .find(|(id, _)| *id == t)
                .map(|(_, v)| v.as_slice())
                .ok_or_else(|| Error::internal("missing expanded constant")),
        },
    }
}

fn shape<'a>(graph: &'a Graph, shapes: &'a [Vec<usize>], r: Ref) -> &'a [usize] {
    match r {
        Ref::Value(v) => &shapes[v],
        Ref::Tensor(t) => &graph.tensors[t].shape,
    }
}

fn rank4(shape: &[usize]) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(shape).map_err(|_| Error::internal("expected a rank-4 shape"))
}

/// 入力の枠 `slot` の領域を出力に使えるなら、その値の番号。値で、このノードが最後の読み手で、
/// 同じ値をほかの枠で読まないこと。
fn takeable(graph: &Graph, i: usize, node: &Node, slot: usize) -> Option<usize> {
    match node.inputs[slot] {
        Ref::Value(v)
            if graph.last_use[v] == i
                && node.inputs.iter().filter(|&&r| r == Ref::Value(v)).count() == 1 =>
        {
            Some(v)
        }
        _ => None,
    }
}

/// 入力の領域を引き取るか、写しを作る。
fn take_or_copy(
    graph: &Graph,
    i: usize,
    node: &Node,
    slot: usize,
    regs: &mut Registers,
    expanded: &Expanded,
) -> Result<Vec<f32>> {
    match takeable(graph, i, node, slot) {
        Some(v) => regs[v]
            .take()
            .ok_or_else(|| Error::internal(format!("value {v} is not available"))),
        None => Ok(data(graph, regs, expanded, node.inputs[slot])?.to_vec()),
    }
}

fn step(
    graph: &Graph,
    i: usize,
    node: &Node,
    regs: &mut Registers,
    shapes: &[Vec<usize>],
    symbols: &[i64],
    execution: &Execution,
    kernel: Kernel,
) -> Result<Vec<f32>> {
    let parallelism = kernel.parallelism(execution);
    // 行列積の右辺が、詰めた形を共有する定数なら、それを使う (最初に使うときに詰め、呼び出しの間で共有する)
    let packed_rhs = match (&node.op, node.inputs.get(1), &graph.packed_rhs, kernel) {
        (Op::MatMul, Some(Ref::Tensor(id)), Some((selected, cache)), Kernel::Fast { .. })
            if id == selected =>
        {
            let t = &graph.tensors[*id];
            let Weights::Half(values) = &t.data else {
                unreachable!("only compact matrices are cached")
            };
            Some(cache.get_or_init(|| gemm::pack_half_rhs(values, t.shape[0], t.shape[1], kernel)))
        }
        _ => None,
    };
    // このノードが読む大きい `f16` の定数を、このノードの間だけ `f32` に広げる (重みそのものは
    // 書き換えないので、同時に走る呼び出しが共有できる)。畳み込みの重みは畳み込みが使う分だけを
    // 自分で広げ、詰めた右辺は上で用意してあるので、ここでは広げない
    let mut temporary = Vec::new();
    for (slot, &input) in node.inputs.iter().enumerate() {
        if slot == 1 && (matches!(node.op, Op::Conv2d(_)) || packed_rhs.is_some()) {
            continue;
        }
        if let Ref::Tensor(t) = input
            && let Weights::Half(values) = &graph.tensors[t].data
            && !temporary.iter().any(|(id, _)| *id == t)
        {
            let mut wide = vec![0.0; values.len()];
            gemm::widen(values, &mut wide, kernel);
            temporary.push((t, wide));
        }
    }
    let expanded = temporary.as_slice();
    let out_shape = shapes[node.output].as_slice();
    let input_shape = |slot: usize| shape(graph, shapes, node.inputs[slot]);

    // 入力の領域をそのまま使える演算
    match &node.op {
        Op::Reshape => return take_or_copy(graph, i, node, 0, regs, expanded),
        Op::Sigmoid => {
            let mut buf = take_or_copy(graph, i, node, 0, regs, expanded)?;
            elementwise::sigmoid(&mut buf, parallelism);
            return Ok(buf);
        }
        Op::Add | Op::Mul => {
            let op = if node.op == Op::Add {
                Binary::Add
            } else {
                Binary::Mul
            };
            for slot in [0, 1] {
                if input_shape(slot) != out_shape {
                    continue;
                }
                if let Some(v) = takeable(graph, i, node, slot) {
                    let mut acc = regs[v]
                        .take()
                        .ok_or_else(|| Error::internal(format!("value {v} is not available")))?;
                    let other = node.inputs[1 - slot];
                    let b = (
                        data(graph, regs, expanded, other)?,
                        shape(graph, shapes, other),
                    );
                    elementwise::binary_assign(op, &mut acc, out_shape, b, parallelism);
                    return Ok(acc);
                }
            }
        }
        _ => {}
    }

    let mut out = vec![0.0f32; elements(out_shape) as usize];
    let arg = |slot: usize| -> Result<(&[f32], &[usize])> {
        Ok((
            data(graph, regs, expanded, node.inputs[slot])?,
            input_shape(slot),
        ))
    };
    match &node.op {
        Op::Conv2d(p) => {
            let (x, xs) = arg(0)?;
            let weight = match node.inputs[1] {
                Ref::Tensor(t) if let Weights::Half(values) = &graph.tensors[t].data => {
                    gemm::Matrix::Half(values)
                }
                _ => gemm::Matrix::Float(arg(1)?.0),
            };
            let ws = input_shape(1);
            let bias = match node.inputs.get(2) {
                Some(&r) => Some(data(graph, regs, expanded, r)?),
                None => None,
            };
            let args = ConvArgs {
                x,
                x_shape: rank4(xs)?,
                weight,
                w_shape: rank4(ws)?,
                bias,
                params: p,
                out_shape: rank4(out_shape)?,
            };
            conv::conv2d(&args, &mut out, execution, kernel)?;
        }
        Op::MaxPool2d(p) | Op::AvgPool2d(p) => {
            let kind = if matches!(node.op, Op::MaxPool2d(_)) {
                PoolKind::Max
            } else {
                PoolKind::Avg
            };
            let (x, xs) = arg(0)?;
            pool::pool2d(
                kind,
                x,
                rank4(xs)?,
                p,
                &mut out,
                rank4(out_shape)?,
                execution,
                kernel,
            )?;
        }
        Op::MatMul => {
            let (a, a_shape) = arg(0)?;
            if let Some(packed) = packed_rhs {
                let dims = input_shape(1);
                let g = gemm::Gemm {
                    m: a.len() / dims[0],
                    n: dims[1],
                    k: dims[0],
                    a: gemm::Matrix::Float(a),
                    b: gemm::Rhs::Packed(packed),
                    bias: None,
                    relu: false,
                };
                gemm::gemm(&g, &mut out, execution, kernel, parallelism)?;
            } else {
                let (b, b_shape) = arg(1)?;
                gemm::matmul(a, a_shape, b, b_shape, &mut out, execution, kernel)?;
            }
        }
        Op::LayerNorm { axis, epsilon } => {
            let (x, xs) = arg(0)?;
            let inner: usize = xs[*axis..].iter().product();
            let (gamma, _) = arg(1)?;
            let (beta, _) = arg(2)?;
            norm::layer_norm(x, inner, *epsilon, gamma, beta, &mut out, execution, kernel)?;
        }
        Op::Softmax { axis } => {
            let (x, xs) = arg(0)?;
            let inner: usize = xs[axis + 1..].iter().product();
            norm::softmax(x, xs[*axis], inner, &mut out, execution, kernel)?;
        }
        Op::Transpose { perm } => {
            let (x, xs) = arg(0)?;
            layout::transpose(x, xs, perm, &mut out, out_shape, parallelism);
        }
        Op::Concat { axis } => {
            let parts = (0..node.inputs.len())
                .map(arg)
                .collect::<Result<Vec<_>>>()?;
            layout::concat(&parts, *axis, &mut out, out_shape);
        }
        Op::Slice {
            axis, start, step, ..
        } => {
            let (x, xs) = arg(0)?;
            let start = start
                .eval(symbols)
                .and_then(|s| usize::try_from(s).ok())
                .ok_or_else(|| Error::internal("slice start is out of range"))?;
            layout::slice(x, xs, *axis, start, *step, &mut out, out_shape);
        }
        Op::Add | Op::Mul => {
            let op = if node.op == Op::Add {
                Binary::Add
            } else {
                Binary::Mul
            };
            elementwise::binary(op, arg(0)?, arg(1)?, &mut out, out_shape, parallelism);
        }
        Op::Reshape | Op::Sigmoid => unreachable!("handled above"),
    }
    Ok(out)
}
