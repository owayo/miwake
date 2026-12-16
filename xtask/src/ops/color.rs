//! 画素の形式と色の操作。

use super::{GRAY_WEIGHTS, IMAGE_RESULT, LAYOUT, SAMPLE_TYPE, param, single};
use crate::spec::{
    Arg, Build, Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, Returns, RustTy,
    Ty, between, doc,
};

const X: Arg = single(
    "x",
    RustTy::Copy("i32"),
    false,
    &[param(
        "x",
        Ty::I32,
        Presence::Required,
        doc("Left edge.", "左端。"),
    )],
);
const Y: Arg = single(
    "y",
    RustTy::Copy("i32"),
    false,
    &[param(
        "y",
        Ty::I32,
        Presence::Required,
        doc("Top edge.", "上端。"),
    )],
);
const SIZE: Arg = Arg {
    name: "size",
    ty: RustTy::Copy("(i32, i32)"),
    optional: true,
    default: Some("(1, 1)"),
    build: Build::Expr("(width, height)"),
    params: &[
        Param {
            get: Some("size.0"),
            ..param(
                "width",
                Ty::I32,
                Presence::Default(Lit::Int(1)),
                doc("Width in pixels.", "幅 (画素)。"),
            )
        },
        Param {
            get: Some("size.1"),
            ..param(
                "height",
                Ty::I32,
                Presence::Default(Lit::Int(1)),
                doc("Height in pixels.", "高さ (画素)。"),
            )
        },
    ],
};
const SAMPLE_LEVELS: Arg = single(
    "levels",
    RustTy::Copy("u32"),
    true,
    &[Param {
        range: between(2.0, 256.0),
        ..param(
            "levels",
            Ty::U32,
            Presence::Default(Lit::Int(256)),
            doc(
                "Levels per RGB channel, from 2 to 256. Round each averaged channel to the nearest equally spaced level.",
                "RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。",
            ),
        )
    }],
);
const PALETTE: Arg = single(
    "palette",
    RustTy::OptSlice("(String, [u8; 3])"),
    true,
    &[param(
        "palette",
        Ty::Palette,
        Presence::Optional {
            absent: doc("the built-in 19 colors", "既定の19色"),
        },
        doc(
            "Ordered color names and their RGB triples (0 to 255).",
            "色名と RGB 値 (0〜255) の組を優先順に指定する。",
        ),
    )],
);
const HEX_RESULT: Returns = Returns {
    rust: "String",
    fallible: true,
    doc: doc(
        "Uppercase #RRGGBB, or an empty string if there are no pixels in the intersection.",
        "大文字の #RRGGBB。画像と重なる画素がなければ空文字。",
    ),
};

pub(crate) const COLOR_AT: OpSpec = OpSpec {
    name: "color_at",
    category: Category::Color,
    doc: doc(
        "Sample the mean RGB color of a point or rectangle. Clip to the image, convert to straight 8-bit RGB and round the mean down per channel. Alpha is excluded from the average.",
        "点または矩形の平均色を読む。画像と重なる部分を非乗算の8 bit RGBとして読み、チャネルごとの平均の小数部を切り捨てる。アルファは平均から除く。",
    ),
    receiver: Receiver::Image,
    args: &[X, Y, SIZE, SAMPLE_LEVELS],
    returns: HEX_RESULT,
    call: Call::Function("miwake_ops::sample_color::color_at"),
    facade: Facade::Ext,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};

pub(crate) const COLOR_NAME_AT: OpSpec = OpSpec {
    name: "color_name_at",
    doc: doc(
        "Name the mean RGB color sampled by color_at. Choose the nearest palette entry by Euclidean RGB distance. The first entry wins a tie.",
        "color_at と同じ平均色に最も近い色名を RGB のユークリッド距離で選ぶ。同距離ならパレットの先頭側を採る。",
    ),
    args: &[
        X,
        Y,
        SIZE,
        SAMPLE_LEVELS,
        PALETTE,
        single(
            "quiet",
            RustTy::Copy("bool"),
            true,
            &[param(
                "quiet",
                Ty::Bool,
                Presence::Default(Lit::Bool(false)),
                doc(
                    "Return an empty string if sampling fails.",
                    "色を取得できなかった場合は空文字を返す。",
                ),
            )],
        ),
    ],
    returns: Returns {
        doc: doc(
            "Color name, or an empty string for an empty region.",
            "色名。空の領域は空文字。",
        ),
        ..HEX_RESULT
    },
    call: Call::Function("miwake_ops::sample_color::color_name_at"),
    ..COLOR_AT
};

pub(crate) const COUNT_COLOR: OpSpec = OpSpec {
    name: "count_color",
    doc: doc(
        "Count pixels whose R, G and B values all lie within the inclusive bounds. Use straight 8-bit RGB as in color_at and ignore alpha. Each lower bound must be at most its upper bound.",
        "R、G、B のすべてが下限以上かつ上限以下の画素を数える。color_at と同じ非乗算の 8 bit RGB に変換し、アルファは比較しない。各成分の下限は上限以下にする。",
    ),
    args: &[
        single(
            "rect",
            RustTy::Copy("(i32, i32, i32, i32)"),
            false,
            &[param(
                "rect",
                Ty::SampleRect,
                Presence::Required,
                doc(
                    "(x, y, width, height) in signed 32-bit pixels. Clip to the image. Python also accepts a Rect.",
                    "(x, y, 幅, 高さ)。各値は符号付き 32 bit の画素数。画像と重なる部分だけを調べる。Python では Rect も使える。",
                ),
            )],
        ),
        single(
            "lower",
            RustTy::Copy("[u8; 3]"),
            false,
            &[param(
                "lower",
                Ty::Rgb8,
                Presence::Required,
                doc(
                    "Minimum (R, G, B), each from 0 to 255.",
                    "下限 (R, G, B)。各値は 0〜255。",
                ),
            )],
        ),
        single(
            "upper",
            RustTy::Copy("[u8; 3]"),
            false,
            &[param(
                "upper",
                Ty::Rgb8,
                Presence::Required,
                doc(
                    "Maximum (R, G, B), each from 0 to 255.",
                    "上限 (R, G, B)。各値は 0〜255。",
                ),
            )],
        ),
    ],
    returns: Returns {
        rust: "u64",
        fallible: true,
        doc: doc(
            "Number of matching pixels, zero for an empty intersection.",
            "条件に合う画素数。画像と重なる画素がなければ 0。",
        ),
    },
    call: Call::Function("miwake_ops::sample_color::count_color"),
    ..COLOR_AT
};

pub(crate) const COLOR_RUN_LENGTH: OpSpec = OpSpec {
    name: "color_run_length",
    doc: doc(
        "Count consecutive pixels of a given color from left to right. Stop at the first mismatch or after length pixels. Use invert to count until the first match. Pixels outside the image have the empty color name.",
        "横一列を右に走査し、指定した色名が先頭から何画素続くか返す。不一致の画素か指定した長さで止まる。invert を有効にすると指定色が初めて現れるまでを数える。画像外の画素の色名は空文字。",
    ),
    args: &[
        Arg {
            name: "start",
            ty: RustTy::Copy("(i32, i32)"),
            optional: false,
            default: None,
            build: Build::Expr("(x, y)"),
            params: &[
                Param {
                    get: Some("start.0"),
                    ..X.params[0]
                },
                Param {
                    get: Some("start.1"),
                    ..Y.params[0]
                },
            ],
        },
        single(
            "length",
            RustTy::Copy("u32"),
            false,
            &[param(
                "length",
                Ty::U32,
                Presence::Required,
                doc("Maximum number of pixels to scan.", "走査する最大画素数。"),
            )],
        ),
        single(
            "color",
            RustTy::Ref("str"),
            false,
            &[param(
                "color",
                Ty::ColorName,
                Presence::Required,
                doc("Color name to compare.", "比較する色名。"),
            )],
        ),
        single(
            "invert",
            RustTy::Copy("bool"),
            true,
            &[param(
                "invert",
                Ty::Bool,
                Presence::Default(Lit::Bool(false)),
                doc(
                    "Count consecutive pixels with a different color.",
                    "指定色と異なる画素が続く間を数える。",
                ),
            )],
        ),
        SAMPLE_LEVELS,
        PALETTE,
    ],
    returns: Returns {
        rust: "u32",
        fallible: true,
        doc: doc(
            "Number of consecutive pixels, from zero to length.",
            "連続した画素数 (0 から length まで)。",
        ),
    },
    call: Call::Function("miwake_ops::sample_color::color_run_length"),
    ..COLOR_AT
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
