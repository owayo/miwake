//! 演算の定義。意味は `docs/model-format.md` の「演算」の節。
//!
//! 演算の引数の型は、核 (`kernels`) がそのまま受け取る。形の規則はグラフの検証 (`graph`) が持つ。

use crate::meta::Dim;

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

/// プーリングの種類。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    Max,
    Avg,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Pool2d {
    /// `[縦, 横]`。
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    /// `[上, 左, 下, 右]`。
    pub pad: [usize; 4],
}

/// 2 つの入力の要素ごとの演算。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Binary {
    Add,
    Mul,
}

/// 形を変えない単項演算。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Unary {
    Relu,
    Sigmoid,
    Gelu,
    HardSigmoid { alpha: f32, beta: f32 },
}

/// 演算。
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Op {
    Conv2d(Conv2d),
    Pool2d(PoolKind, Pool2d),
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
    Binary(Binary),
    Unary(Unary),
    GlobalAvgPool2d,
    ResizeNearest2d {
        scale: [usize; 2],
    },
}

impl Op {
    /// meta での名前 (ノードごとの実行時間の `op` にも使う)。
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Op::Conv2d(_) => "conv2d",
            Op::Pool2d(PoolKind::Max, _) => "max_pool2d",
            Op::Pool2d(PoolKind::Avg, _) => "avg_pool2d",
            Op::MatMul => "matmul",
            Op::LayerNorm { .. } => "layer_norm",
            Op::Softmax { .. } => "softmax",
            Op::Reshape => "reshape",
            Op::Transpose { .. } => "transpose",
            Op::Concat { .. } => "concat",
            Op::Slice { .. } => "slice",
            Op::Binary(Binary::Add) => "add",
            Op::Binary(Binary::Mul) => "mul",
            Op::ResizeNearest2d { .. } => "resize_nearest2d",
            Op::Unary(Unary::Relu) => "relu",
            Op::Unary(Unary::Sigmoid) => "sigmoid",
            Op::Unary(Unary::Gelu) => "gelu",
            Op::Unary(Unary::HardSigmoid { .. }) => "hard_sigmoid",
            Op::GlobalAvgPool2d => "global_avg_pool2d",
        }
    }

    /// 入力の数の範囲。
    pub(crate) fn arity(&self) -> (usize, usize) {
        match self {
            Op::Conv2d(_) => (2, 3),
            Op::LayerNorm { .. } => (3, 3),
            Op::MatMul | Op::Binary(_) => (2, 2),
            Op::Concat { .. } => (1, usize::MAX),
            Op::Pool2d(..)
            | Op::Softmax { .. }
            | Op::Reshape
            | Op::Transpose { .. }
            | Op::Slice { .. }
            | Op::Unary(_)
            | Op::ResizeNearest2d { .. }
            | Op::GlobalAvgPool2d => (1, 1),
        }
    }

    /// 定数のテンソルに限る入力の枠 (重みと係数。読み込み時に並べ替えや検証ができるように)。
    pub(crate) fn constant_slots(&self) -> &'static [usize] {
        match self {
            Op::Conv2d(_) | Op::LayerNorm { .. } => &[1, 2],
            Op::Pool2d(..)
            | Op::MatMul
            | Op::Softmax { .. }
            | Op::Reshape
            | Op::Transpose { .. }
            | Op::Concat { .. }
            | Op::Slice { .. }
            | Op::Binary(_)
            | Op::Unary(_)
            | Op::ResizeNearest2d { .. }
            | Op::GlobalAvgPool2d => &[],
        }
    }
}
