//! 画素の形式と色の操作。

use super::{GRAY_WEIGHTS, IMAGE_RESULT, LAYOUT, SAMPLE_TYPE, param, single};
use crate::spec::{
    Call, Category, Facade, Lit, OpSpec, Presence, Receiver, Returns, RustTy, Ty, doc,
};

pub(crate) const GRAY: OpSpec = OpSpec {
    name: "gray",
    category: Category::Color,
    doc: doc(
        "Convert to gray. Alpha is kept (the result is GrayA); a gray input is returned as is.",
        "グレーにする。アルファがあれば残す (結果は GrayA)。グレーの入力はそのまま返す。",
    ),
    receiver: Receiver::Image,
    args: &[single(
        "weights",
        RustTy::Copy("miwake_ops::color::GrayWeights"),
        true,
        &[param(
            "weights",
            Ty::Enum(&GRAY_WEIGHTS),
            Presence::Default(Lit::Str("bt601")),
            doc("Weights of R, G and B.", "R、G、B の重み。"),
        )],
    )],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::gray"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "gray", "weights": "bt709"}"#),
};

pub(crate) const TO: OpSpec = OpSpec {
    name: "to",
    category: Category::Color,
    doc: doc(
        "Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it, and convert \
         between gray (BT.601) and color. The same layout is returned as is.",
        "チャネルの並びを変える。RGB と BGR の入れ替え、アルファの追加 (不透明) と削除、グレー \
         (BT.601) とカラーの変換を行う。同じ並びならそのまま返す。",
    ),
    receiver: Receiver::Image,
    args: &[single(
        "layout",
        RustTy::Copy("miwake_core::Layout"),
        false,
        &[param(
            "layout",
            Ty::Enum(&LAYOUT),
            Presence::Required,
            doc("Target layout.", "変換先の並び。"),
        )],
    )],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::to_layout"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "to", "layout": "bgra"}"#),
};

pub(crate) const PREMULTIPLY: OpSpec = OpSpec {
    name: "premultiply",
    category: Category::Color,
    doc: doc(
        "Multiply color by alpha (premultiplied alpha). Images without alpha and images that are \
         already premultiplied are returned as is.",
        "色にアルファを掛けて、乗算済みにする。アルファの無い画像と、すでに乗算済みの画像は\
         そのまま返す。",
    ),
    receiver: Receiver::Image,
    args: &[],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::premultiply"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "premultiply"}"#),
};

pub(crate) const UNPREMULTIPLY: OpSpec = OpSpec {
    name: "unpremultiply",
    category: Category::Color,
    doc: doc(
        "Divide premultiplied color by alpha (straight alpha); color becomes 0 where alpha is 0. \
         Images without alpha and images that are not premultiplied are returned as is.",
        "乗算済みの色をアルファで割って、非乗算に戻す。アルファが 0 の画素の色は 0 にする。\
         アルファの無い画像と、乗算済みでない画像はそのまま返す。",
    ),
    receiver: Receiver::Image,
    args: &[],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::unpremultiply"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "unpremultiply"}"#),
};

pub(crate) const DEPTH: OpSpec = OpSpec {
    name: "depth",
    category: Category::Color,
    doc: doc(
        "Convert the sample type. u8 to u16 is v × 257, u16 to u8 is round(v / 257), integers to \
         f32 divide by the maximum, and f32 to integers clamp to 0–1 and round half up.",
        "サンプルの型を変える。u8 → u16 は v × 257、u16 → u8 は round(v / 257)、整数 → f32 は\
         最大値で割り、f32 → 整数は 0〜1 に収めて丸める (ちょうど半分は切り上げ)。",
    ),
    receiver: Receiver::Image,
    args: &[single(
        "sample",
        RustTy::Copy("miwake_core::SampleType"),
        false,
        &[param(
            "type",
            Ty::Enum(&SAMPLE_TYPE),
            Presence::Required,
            doc("Target sample type.", "変換先のサンプルの型。"),
        )],
    )],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::depth"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "depth", "type": "f32"}"#),
};

pub(crate) const CHANNEL: OpSpec = OpSpec {
    name: "channel",
    category: Category::Color,
    doc: doc(
        "Extract one channel as a gray image. The index is in memory order (0 is blue for BGR).",
        "1 つのチャネルを Gray の画像として取り出す。番号はメモリ上の順 (BGR の 0 番は青)。",
    ),
    receiver: Receiver::Image,
    args: &[single(
        "index",
        RustTy::Copy("usize"),
        false,
        &[param(
            "i",
            Ty::Usize,
            Presence::Required,
            doc(
                "Channel index in memory order.",
                "メモリ上のチャネルの番号。",
            ),
        )],
    )],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::channel"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "channel", "i": 3}"#),
};

pub(crate) const SPLIT: OpSpec = OpSpec {
    name: "split",
    category: Category::Color,
    doc: doc(
        "Split into one gray image per channel, in memory order.",
        "チャネルごとの Gray の画像に分ける (メモリ上の順)。",
    ),
    receiver: Receiver::Image,
    args: &[],
    returns: Returns {
        rust: "Vec<miwake_core::Image>",
        fallible: false,
        doc: doc(
            "One gray image per channel.",
            "チャネルごとの Gray の画像。",
        ),
    },
    call: Call::Function("miwake_ops::color::split"),
    facade: Facade::Ext,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};

pub(crate) const MERGE: OpSpec = OpSpec {
    name: "merge",
    category: Category::Color,
    doc: doc(
        "Build one image from gray planes, one per channel in memory order (the inverse of \
         `split`). The result has straight alpha.",
        "Gray の画像をチャネルごとにメモリ上の順に並べて、1 枚の画像にする (split の逆)。\
         結果は非乗算。",
    ),
    receiver: Receiver::Module,
    args: &[
        single(
            "planes",
            RustTy::Slice("miwake_core::Image"),
            false,
            &[param(
                "planes",
                Ty::ImageList,
                Presence::Required,
                doc(
                    "Gray images of the same size and sample type, as many as the channels of \
                     `layout`.",
                    "同じ大きさ、同じサンプルの型の Gray の画像。数は layout のチャネル数。",
                ),
            )],
        ),
        single(
            "layout",
            RustTy::Copy("miwake_core::Layout"),
            false,
            &[param(
                "layout",
                Ty::Enum(&LAYOUT),
                Presence::Required,
                doc("Layout of the result.", "結果の並び。"),
            )],
        ),
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::color::merge"),
    facade: Facade::Manual,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};
