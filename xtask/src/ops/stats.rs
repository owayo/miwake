//! 統計。画像ではない値を返すので、Pipeline には載らない。

use super::{param, single};
use crate::spec::{
    Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, Returns, RustTy, Ty, between,
    doc,
};

pub(crate) const HISTOGRAM: OpSpec = OpSpec {
    name: "histogram",
    category: Category::Stats,
    doc: doc(
        "Count a histogram per channel. 0 to 1 (normalized) is split into `bins` equal bins; with \
         u8 and 256 bins, the value is the bin index. NaN is not counted.",
        "チャネルごとのヒストグラムを数える。0〜1 (正規化した値) を bins 等分する。u8 で 256 ビン\
         なら値がそのままビンの番号になる。NaN は数えない。",
    ),
    receiver: Receiver::Image,
    args: &[single(
        "bins",
        RustTy::Copy("usize"),
        true,
        &[Param {
            range: between(1.0, 1048576.0),
            ..param(
                "bins",
                Ty::Usize,
                Presence::Default(Lit::Int(256)),
                doc("Number of bins.", "ビンの数。"),
            )
        }],
    )],
    returns: Returns {
        rust: "miwake_ops::stats::Histogram",
        fallible: true,
        doc: doc(
            "Counts per channel in memory order.",
            "チャネルごと (メモリ上の順) の度数。",
        ),
    },
    call: Call::Function("miwake_ops::stats::histogram"),
    facade: Facade::Ext,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};

pub(crate) const STATS: OpSpec = OpSpec {
    name: "stats",
    category: Category::Stats,
    doc: doc(
        "Minimum, maximum, mean, standard deviation and median per channel. Integer images are \
         normalized to 0 to 1; f32 images use the raw values and skip NaN.",
        "チャネルごとの最小値、最大値、平均、標準偏差、中央値。整数の画像は 0〜1 に正規化した値、\
         f32 の画像は生の値で、NaN を除いて数える。",
    ),
    receiver: Receiver::Image,
    args: &[],
    returns: Returns {
        rust: "Vec<miwake_ops::stats::ChannelStats>",
        fallible: true,
        doc: doc(
            "Statistics per channel in memory order.",
            "チャネルごと (メモリ上の順) の統計。",
        ),
    },
    call: Call::Function("miwake_ops::stats::stats"),
    facade: Facade::Ext,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};
