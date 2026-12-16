//! 単体試験が共有する部品。グラフと定数を直に組み立てる。

use half::f16;

use crate::graph::{Constant, Graph, Node, Ref, Weights};
use crate::kernels::testutil::lcg;
use crate::meta::{Dim, ValueSpec};
use crate::op::Op;

/// 試験用のモデルのファイルを組み立てる部品 (結合試験と同じもの)。
#[path = "../tests/common/container.rs"]
pub(crate) mod container;

/// 試験用の小さなモデル (結合試験と同じファイル)。
pub(crate) const TINY: &[u8] = include_bytes!("../tests/data/tiny.mwk");

/// `f16` で正確に表せる、ばらついた有限の値。両方の符号の 0、非正規化数、最大の有限値も混ぜる。
pub(crate) fn halves(seed: u32, n: usize) -> Vec<f16> {
    const SPECIAL: [u16; 8] = [
        0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0x7bff, 0xfbff, 0x3c00,
    ];
    lcg(seed, n)
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            if i % 61 == 7 {
                f16::from_bits(SPECIAL[i / 61 % SPECIAL.len()])
            } else {
                f16::from_f32(v)
            }
        })
        .collect()
}

/// 定数。`compact` なら `f16` のまま、そうでなければ同じ値を `f32` に広げて持つ。
pub(crate) fn constant(shape: &[usize], values: &[f16], compact: bool) -> Constant {
    assert_eq!(shape.iter().product::<usize>(), values.len());
    let data = if compact {
        Weights::Half(values.to_vec())
    } else {
        Weights::Float(values.iter().map(|v| v.to_f32()).collect())
    };
    Constant {
        shape: shape.to_vec(),
        data,
    }
}

/// 名前のないノード。
pub(crate) fn node(op: Op, inputs: &[Ref], output: usize) -> Node {
    Node {
        name: String::new(),
        op,
        inputs: inputs.to_vec(),
        output,
    }
}

/// 記号のないグラフ (検証の前)。値 0 が入力で、最後の値が出力。
pub(crate) fn graph(values: &[&[usize]], tensors: Vec<Constant>, nodes: Vec<Node>) -> Graph {
    let values = values
        .iter()
        .enumerate()
        .map(|(i, shape)| ValueSpec {
            name: format!("v{i}"),
            dims: shape.iter().map(|&d| Dim::Const(d as i64)).collect(),
        })
        .collect::<Vec<_>>();
    Graph {
        packed_rhs: None,
        symbols: Vec::new(),
        input: 0,
        output: values.len() - 1,
        values,
        tensors,
        nodes,
        frees: Vec::new(),
        last_use: Vec::new(),
    }
}

/// 読み込みと同じ検証 (寿命と詰めた右辺の選択を含む) を済ませたグラフ。
pub(crate) fn validated(mut graph: Graph) -> Graph {
    graph.validate().unwrap();
    graph
}
