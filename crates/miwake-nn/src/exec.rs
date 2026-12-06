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

#[cfg(test)]
mod tests {
    use half::f16;
    use miwake_core::Parallelism;

    use super::*;
    use crate::graph::{Activation, Constant, Conv2d, Pool2d};
    use crate::kernels::testutil::{lcg, same_bits};
    use crate::testutil::{constant, graph, halves, node};

    const PARALLELISMS: [Parallelism; 2] = [Parallelism::Auto, Parallelism::Serial];

    /// 基準の経路、可搬の速い経路、(CPU が対応していれば) AVX2 の速い経路。
    fn kernels() -> Vec<Kernel> {
        let mut v = vec![Kernel::Reference, Kernel::Fast { avx2: false }];
        if Kernel::fast() == (Kernel::Fast { avx2: true }) {
            v.push(Kernel::Fast { avx2: true });
        }
        v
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
        run(graph, x, &execution, kernel, None).unwrap()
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
            let compact = validated(build(true));
            for kernel in [Kernel::fast(), Kernel::Reference, Kernel::fast()] {
                let got = execute(&compact, &x, kernel, Parallelism::Serial);
                assert!(same(&got, &want), "{shapes:?} {kernel:?}");
                assert!(same_bits(&shared(&compact).unwrap(), &packed));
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
            let nodes = vec![node(Op::Add, &[x, t], 1)];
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
                    node(Op::Add, &[Ref::Value(2), b], 3),
                    // 定数が左
                    node(Op::Mul, &[s, Ref::Value(3)], 4),
                    // 両方の枠が同じ定数
                    node(Op::Add, &[b, b], 5),
                    node(Op::Mul, &[Ref::Value(4), Ref::Value(5)], 6),
                ],
            )
        };
        assert_compact_matches_expanded(build, &input(&[1, 3, 4096], 3));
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
            (Op::Sigmoid, vec![t], &[1, 1, 64, 64]),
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
            (Op::MaxPool2d(pool()), vec![t], &[1, 1, 32, 32]),
            (Op::AvgPool2d(pool()), vec![t], &[1, 1, 32, 32]),
            (Op::Concat { axis: 1 }, vec![t, t], &[1, 2, 64, 64]),
        ];
        for (op, inputs, out) in cases {
            // 演算の結果を、同じ形の入力に足して出力にする
            let build = |compact| {
                let tensors = vec![constant(&[1, 1, 64, 64], &values, compact)];
                let nodes = vec![
                    node(op.clone(), &inputs, 1),
                    node(Op::Add, &[Ref::Value(0), Ref::Value(1)], 2),
                ];
                graph(&[out, out, out], tensors, nodes)
            };
            assert_compact_matches_expanded(build, &input(out, 5));
        }
    }
}
