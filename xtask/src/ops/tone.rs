//! 階調の操作。どれも既定では色のチャネルだけを変え、アルファには触らない (`channels`)。

use super::{CHANNELS, IMAGE_RESULT, param, single};
use crate::spec::{
    Arg, Build, Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, RustTy, Ty, Unit,
    above, at_least, between, doc,
};

/// 正規化した値の `f64` の param。
const fn level(
    name: &'static str,
    default: f64,
    get: &'static str,
    en: &'static str,
    ja: &'static str,
) -> Param {
    Param {
        name,
        ty: Ty::F64,
        presence: Presence::Default(Lit::Float(default)),
        unit: Some(Unit::Normalized),
        range: None,
        doc: doc(en, ja),
        get: Some(get),
    }
}

pub(crate) const LEVELS: OpSpec = OpSpec {
    name: "levels",
    category: Category::Tone,
    doc: doc(
        "Levels (ImageMagick's -level with an output range). With t = clamp((v - black) / (white - \
         black), 0, 1) and s = t^(1/gamma), the result is out_black × (1 - s) + out_white × s. \
         `white` must be greater than `black` and `gamma` must be positive.",
        "レベル補正 (ImageMagick の -level に出力の範囲を足したもの)。t = clamp((v - black) / \
         (white - black), 0, 1)、s = t^(1/gamma) として、out_black × (1 - s) + out_white × s に\
         する。white は black より大きく、gamma は正であること。",
    ),
    receiver: Receiver::Image,
    args: &[
        Arg {
            name: "levels",
            ty: RustTy::CopyRef("miwake_ops::tone::Levels"),
            optional: false,
            default: None,
            build: Build::Expr(
                "miwake_ops::tone::Levels { black, white, gamma, out_black, out_white }",
            ),
            params: &[
                level(
                    "black",
                    0.0,
                    "levels.black",
                    "Input black point; values at or below it become `out_black`.",
                    "入力の黒点。これ以下は out_black になる。",
                ),
                level(
                    "white",
                    1.0,
                    "levels.white",
                    "Input white point; values at or above it become `out_white`.",
                    "入力の白点。これ以上は out_white になる。",
                ),
                Param {
                    unit: None,
                    range: above(0.0),
                    ..level(
                        "gamma",
                        1.0,
                        "levels.gamma",
                        "Gamma; above 1 brightens the midtones.",
                        "ガンマ。1 より大きいと中間調が明るくなる。",
                    )
                },
                level(
                    "out_black",
                    0.0,
                    "levels.out_black",
                    "Output black point.",
                    "出力の黒点。",
                ),
                level(
                    "out_white",
                    1.0,
                    "levels.out_white",
                    "Output white point. It may be below `out_black` (the result is inverted).",
                    "出力の白点。out_black より小さくてもよい (反転する)。",
                ),
            ],
        },
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::levels"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "levels", "black": 0.1, "white": 0.9, "gamma": 1.2}"#),
};

pub(crate) const GAMMA: OpSpec = OpSpec {
    name: "gamma",
    category: Category::Tone,
    doc: doc(
        "Gamma correction, v' = v^(1/g). Setting `g` above 1 brightens the midtones. For f32 \
         images, this formula also applies to inputs above 1 without clamping. Negative inputs \
         keep their sign with v' = -(-v)^(1/g).",
        "ガンマ補正。v' = v^(1/g)。g が 1 より大きいと中間調が明るくなる。f32 の画像では、1 を超える値も\
         そのまま式に通す。負の値は符号を保って v' = -(-v)^(1/g) とする。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "g",
            RustTy::Copy("f64"),
            false,
            &[Param {
                range: above(0.0),
                ..param("g", Ty::F64, Presence::Required, doc("Gamma.", "ガンマ。"))
            }],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::gamma"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "gamma", "g": 2.2}"#),
};

// Rust では 2 つとも必須、JSON とキーワード引数では既定 0。
pub(crate) const BRIGHTNESS_CONTRAST: OpSpec = OpSpec {
    name: "brightness_contrast",
    category: Category::Tone,
    doc: doc(
        "Brightness and contrast with the formula of ImageMagick 7.1.2-36's -brightness-contrast \
         (BrightnessContrastImage; the arguments are its percentages divided by 100). The slope \
         is 1 + contrast for a negative contrast and 1 / (1 - contrast) otherwise (1e14 at 1), \
         and v' = slope × (v - 0.5 + brightness) + 0.5, so the slope also scales the brightness. \
         With contrast 0, brightness is simply added. Integer images are rounded to the nearest \
         value (halves up) and clamped to their range; f32 images are not clamped.",
        "明るさとコントラスト。式は ImageMagick 7.1.2-36 の -brightness-contrast \
         (BrightnessContrastImage) と同じ (引数はその百分率を 100 で割ったもの)。傾きは contrast が\
         負なら 1 + contrast、それ以外は 1 / (1 - contrast) (1 では 1e14) で、v' = 傾き × (v - 0.5 + \
         brightness) + 0.5。明るさにも傾きが掛かる。contrast が 0 なら、明るさを足すだけ。整数の画像は\
         最近接 (ちょうど半分は切り上げ) に丸めて範囲に収め、f32 の画像は収めない。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "brightness",
            RustTy::Copy("f64"),
            false,
            &[Param {
                range: between(-1.0, 1.0),
                ..param(
                    "brightness",
                    Ty::F64,
                    Presence::Default(Lit::Float(0.0)),
                    doc("Brightness.", "明るさ。"),
                )
            }],
        ),
        single(
            "contrast",
            RustTy::Copy("f64"),
            false,
            &[Param {
                range: between(-1.0, 1.0),
                ..param(
                    "contrast",
                    Ty::F64,
                    Presence::Default(Lit::Float(0.0)),
                    doc("Contrast.", "コントラスト。"),
                )
            }],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::brightness_contrast"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "brightness_contrast", "brightness": 0.1, "contrast": 0.2}"#),
};

pub(crate) const CURVES: OpSpec = OpSpec {
    name: "curves",
    category: Category::Tone,
    doc: doc(
        "Tone curve through the given points (monotone cubic interpolation, Fritsch-Carlson). \
         Points are sorted by x; at least 2 are needed and x must not repeat. Left of the first \
         point and right of the last, the curve stays flat.",
        "点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる。点は x で並べ替える。\
         2 点以上が要り、x は重複できない。最初の点より左と最後の点より右は平らに延ばす。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "points",
            RustTy::Slice("(f64, f64)"),
            false,
            &[Param {
                unit: Some(Unit::Normalized),
                ..param(
                    "points",
                    Ty::Points,
                    Presence::Required,
                    doc("Control points (x, y).", "制御点 (x, y)。"),
                )
            }],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::curves"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "curves", "points": [[0, 0], [0.5, 0.6], [1, 1]]}"#),
};

pub(crate) const AUTO_LEVEL: OpSpec = OpSpec {
    name: "auto_level",
    category: Category::Tone,
    doc: doc(
        "Stretch the minimum and maximum of the chosen channels (taken together) to 0 and 1, \
         keeping the balance between channels. A uniform image is returned as is.",
        "対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす。チャネル間の釣り合いは\
         保つ。一様な画像はそのまま返す。",
    ),
    receiver: Receiver::Image,
    args: &[CHANNELS],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::auto_level"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "auto_level"}"#),
};

/// contrast_stretch の割合。
const fn share(name: &'static str, en: &'static str, ja: &'static str) -> Param {
    Param {
        unit: Some(Unit::Fraction),
        range: at_least(0.0),
        ..param(
            name,
            Ty::F64,
            Presence::Default(Lit::Float(0.0)),
            doc(en, ja),
        )
    }
}

// Rust では 2 つとも必須、JSON とキーワード引数では既定 0。
pub(crate) const CONTRAST_STRETCH: OpSpec = OpSpec {
    name: "contrast_stretch",
    category: Category::Tone,
    doc: doc(
        "Stretch contrast like ImageMagick's -contrast-stretch: the given fractions of the darkest \
         and the brightest pixels are saturated, and the rest is stretched to 0 to 1. `black` + \
         `white` must be below 1.",
        "コントラストを引き伸ばす (ImageMagick の -contrast-stretch)。暗い側と明るい側から指定の\
         割合の画素を飽和させ、残りを 0〜1 に引き伸ばす。black + white は 1 未満であること。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "black",
            RustTy::Copy("f64"),
            false,
            &[share(
                "black",
                "Fraction of pixels saturated to black.",
                "黒に飽和させる画素の割合。",
            )],
        ),
        single(
            "white",
            RustTy::Copy("f64"),
            false,
            &[share(
                "white",
                "Fraction of pixels saturated to white.",
                "白に飽和させる画素の割合。",
            )],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::contrast_stretch"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "contrast_stretch", "black": 0.01, "white": 0.01}"#),
};

pub(crate) const NORMALIZE: OpSpec = OpSpec {
    name: "normalize",
    category: Category::Tone,
    doc: doc(
        "`contrast_stretch` with black = 0.02 and white = 0.01, as ImageMagick's -normalize. \
         These fractions are part of pipeline version 1.",
        "black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ)。\
         この割合は Pipeline の v1 で固定する。",
    ),
    receiver: Receiver::Image,
    args: &[CHANNELS],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::normalize"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "normalize"}"#),
};

pub(crate) const INVERT: OpSpec = OpSpec {
    name: "invert",
    category: Category::Tone,
    doc: doc(
        "Invert, v' = 1 - v (maximum - v for integer samples).",
        "反転する。v' = 1 - v (整数は最大値 - v)。",
    ),
    receiver: Receiver::Image,
    args: &[CHANNELS],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::invert"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "invert"}"#),
};

pub(crate) const THRESHOLD: OpSpec = OpSpec {
    name: "threshold",
    category: Category::Tone,
    doc: doc(
        "Binarize: values above `value` become the maximum (1 for f32), the others 0.",
        "2 値化する。value より大きい値は最大値 (f32 は 1)、それ以外は 0 にする。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "value",
            RustTy::Copy("f64"),
            false,
            &[Param {
                unit: Some(Unit::Normalized),
                ..param(
                    "value",
                    Ty::F64,
                    Presence::Required,
                    doc("Threshold.", "しきい値。"),
                )
            }],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::threshold"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "threshold", "value": 0.5}"#),
};

pub(crate) const POSTERIZE: OpSpec = OpSpec {
    name: "posterize",
    category: Category::Tone,
    doc: doc(
        "Reduce each channel to `levels` steps. With L = `levels`, the result is \
         round(v × (L - 1)) / (L - 1). For f32 images, clamp v to the range 0 to 1 first.",
        "各チャネルを levels 段に減らす。L = levels として round(v × (L - 1)) / (L - 1) を求める。\
         f32 の画像では、計算の前に v を 0〜1 に収める。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "levels",
            RustTy::Copy("u32"),
            false,
            &[Param {
                range: at_least(2.0),
                ..param(
                    "levels",
                    Ty::U32,
                    Presence::Required,
                    doc("Number of steps.", "段の数。"),
                )
            }],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::posterize"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "posterize", "levels": 4}"#),
};

pub(crate) const LUT: OpSpec = OpSpec {
    name: "lut",
    category: Category::Tone,
    doc: doc(
        "Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear \
         interpolation in between). Inputs below 0 or above 1 take the end values. One table is \
         shared by all chosen channels.",
        "0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間)。0 より小さい入力と \
         1 より大きい入力は端の値になる。表は対象のチャネルすべてに共通。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "table",
            RustTy::Slice("f64"),
            false,
            &[Param {
                unit: Some(Unit::Normalized),
                ..param(
                    "table",
                    Ty::F64List,
                    Presence::Required,
                    doc("Output values.", "出力の値。"),
                )
            }],
        ),
        CHANNELS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::tone::lut"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "lut", "table": [0, 0.2, 1]}"#),
};
