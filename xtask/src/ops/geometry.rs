//! 幾何の操作。

use super::{FILTER, FIT, IMAGE_PLAIN, IMAGE_RESULT, PAD_MODE, param, px, single};
use crate::spec::{
    Arg, Build, Call, Category, CliForm, Facade, Joined, Lit, OpSpec, Param, Presence, Receiver,
    Returns, RustTy, Ty, Unit, at_least, doc,
};

pub(crate) const CROP: OpSpec = OpSpec {
    name: "crop",
    category: Category::Geometry,
    doc: doc(
        "Crop a rectangle. The result is a view that shares the source buffer; no pixels are \
         copied. An empty rectangle or one that reaches outside the image is an error.",
        "矩形を切り出す。結果は元のバッファを共有するビューで、画素はコピーしない。空の矩形と、\
         画像からはみ出す矩形はエラー。",
    ),
    receiver: Receiver::Image,
    args: &[Arg {
        name: "rect",
        ty: RustTy::Copy("miwake_core::Rect"),
        optional: false,
        default: None,
        build: Build::Expr("miwake_core::Rect::new(x, y, width, height)"),
        params: &[
            Param {
                get: Some("rect.x"),
                ..px("x", Presence::Required, doc("Left edge.", "左端。"))
            },
            Param {
                get: Some("rect.y"),
                ..px("y", Presence::Required, doc("Top edge.", "上端。"))
            },
            Param {
                get: Some("rect.width"),
                ..px("width", Presence::Required, doc("Width.", "幅。"))
            },
            Param {
                get: Some("rect.height"),
                ..px("height", Presence::Required, doc("Height.", "高さ。"))
            },
        ],
    }],
    returns: IMAGE_RESULT,
    call: Call::Method("crop"),
    facade: Facade::Inherent,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "crop", "x": 100, "y": 80, "width": 640, "height": 360}"#),
};

pub(crate) const VERTICAL_JOIN: OpSpec = OpSpec {
    name: "vertical_join",
    category: Category::Geometry,
    doc: doc(
        "Stack images from top to bottom, aligned to the left. Return an 8-bit RGB image as wide as the widest input, padding shorter rows with black.",
        "画像を左端にそろえて上から順に連結する。出力は最も広い入力と同じ幅の8 bit RGB。幅の短い行の右側は黒で埋める。",
    ),
    receiver: Receiver::Module,
    args: &[single(
        "images",
        RustTy::Slice("miwake_core::Image"),
        false,
        &[param(
            "images",
            Ty::ImageList,
            Presence::Required,
            doc(
                "One or more images in display order.",
                "表示する順に並べた1枚以上の画像。",
            ),
        )],
    )],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::geometry::vertical_join"),
    facade: Facade::Manual,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};

pub(crate) const COPY: OpSpec = OpSpec {
    name: "copy",
    category: Category::Geometry,
    doc: doc(
        "Copy the pixels into a new packed buffer, so that a small crop does not keep a large \
         source image alive.",
        "画素を、詰めて並べた新しいバッファにコピーする。小さな切り出しが大きな元画像を抱え続け\
         ないようにするときに使う。",
    ),
    receiver: Receiver::Image,
    args: &[],
    returns: IMAGE_PLAIN,
    call: Call::Method("copy"),
    facade: Facade::Inherent,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};

// pad の各辺は、Rust では必須、JSON とキーワード引数では既定 0。
pub(crate) const PAD: OpSpec = OpSpec {
    name: "pad",
    category: Category::Geometry,
    doc: doc(
        "Add borders. `mode` chooses how to fill them: a constant color, the edge pixels, or a \
         reflection. Without any border the input is returned as is.",
        "余白を足す。埋め方は mode で選ぶ (指定した色、端の画素、折り返し)。余白が無ければ入力を\
         そのまま返す。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "left",
            RustTy::Copy("u32"),
            false,
            &[px(
                "left",
                Presence::Default(Lit::Int(0)),
                doc("Pixels to add on the left.", "左に足す画素数。"),
            )],
        ),
        single(
            "top",
            RustTy::Copy("u32"),
            false,
            &[px(
                "top",
                Presence::Default(Lit::Int(0)),
                doc("Pixels to add at the top.", "上に足す画素数。"),
            )],
        ),
        single(
            "right",
            RustTy::Copy("u32"),
            false,
            &[px(
                "right",
                Presence::Default(Lit::Int(0)),
                doc("Pixels to add on the right.", "右に足す画素数。"),
            )],
        ),
        single(
            "bottom",
            RustTy::Copy("u32"),
            false,
            &[px(
                "bottom",
                Presence::Default(Lit::Int(0)),
                doc("Pixels to add at the bottom.", "下に足す画素数。"),
            )],
        ),
        single(
            "mode",
            RustTy::Copy("miwake_ops::geometry::PadMode"),
            true,
            &[param(
                "mode",
                Ty::Enum(&PAD_MODE),
                Presence::Default(Lit::Str("constant")),
                doc("How to fill the border.", "余白の埋め方。"),
            )],
        ),
        single(
            "fill",
            RustTy::Slice("f64"),
            true,
            &[Param {
                unit: Some(Unit::Normalized),
                ..param(
                    "fill",
                    Ty::F64List,
                    Presence::Default(Lit::FloatList(&[0.0])),
                    doc(
                        "Border color for `constant`; the default is opaque black. One value sets \
                         every color channel and makes alpha opaque; otherwise give one value per \
                         channel in memory order (B, G, R for BGR). Ignored by the other modes.",
                        "constant のときの余白の色。既定は不透明の黒。1 つなら色のチャネルすべてに\
                         同じ値を置き、アルファは不透明にする。それ以外はチャネルごとにメモリ上の\
                         順 (BGR なら B、G、R) で渡す。ほかの埋め方では使わない。",
                    ),
                )
            }],
        ),
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::geometry::pad"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "pad", "left": 8, "top": 8, "right": 8, "bottom": 8, "mode": "edge"}"#),
};

pub(crate) const TRIM: OpSpec = OpSpec {
    name: "trim",
    category: Category::Geometry,
    doc: doc(
        "Cut away a uniform border. Pixels that differ from the background color by at most \
         `fuzz` on every channel (alpha included) count as background. Returns the cropped view \
         and its rectangle in the input; when everything is background, the top-left 1x1 pixel.",
        "一様な縁を切り落とす。すべてのチャネル (アルファを含む) で背景の色との差が fuzz 以下の\
         画素を背景とみなす。切り出したビューと、入力の座標での矩形を返す。すべてが背景なら左上の \
         1×1 を返す。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "fuzz",
            RustTy::Copy("f64"),
            true,
            &[Param {
                unit: Some(Unit::Normalized),
                range: at_least(0.0),
                ..param(
                    "fuzz",
                    Ty::F64,
                    Presence::Default(Lit::Float(0.0)),
                    doc(
                        "Largest difference from the background that still counts as background.",
                        "背景とみなす、背景の色との差の上限。",
                    ),
                )
            }],
        ),
        single(
            "background",
            RustTy::OptSlice("f64"),
            true,
            &[Param {
                unit: Some(Unit::Normalized),
                ..param(
                    "background",
                    Ty::F64List,
                    Presence::Optional {
                        absent: doc("the color of the top-left pixel", "左上の画素の色"),
                    },
                    doc(
                        "Background color; same rules as `fill` of `pad`.",
                        "背景の色。規則は pad の fill と同じ。",
                    ),
                )
            }],
        ),
    ],
    returns: Returns {
        rust: "(miwake_core::Image, miwake_core::Rect)",
        fallible: true,
        doc: doc(
            "The cropped view and its rectangle in the input.",
            "切り出したビューと、入力の座標での矩形。",
        ),
    },
    call: Call::Function("miwake_ops::geometry::trim"),
    facade: Facade::Ext,
    pipeline: false,
    feature: None,
    any_of: &[],
    example: None,
};

pub(crate) const FLIP_VERTICAL: OpSpec = OpSpec {
    name: "flip_vertical",
    category: Category::Geometry,
    doc: doc("Flip upside down.", "上下を反転する。"),
    receiver: Receiver::Image,
    args: &[],
    returns: IMAGE_PLAIN,
    call: Call::Function("miwake_ops::geometry::flip_vertical"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "flip_vertical"}"#),
};

pub(crate) const FLIP_HORIZONTAL: OpSpec = OpSpec {
    name: "flip_horizontal",
    category: Category::Geometry,
    doc: doc("Flip left to right.", "左右を反転する。"),
    receiver: Receiver::Image,
    args: &[],
    returns: IMAGE_PLAIN,
    call: Call::Function("miwake_ops::geometry::flip_horizontal"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "flip_horizontal"}"#),
};

pub(crate) const ROTATE90: OpSpec = OpSpec {
    name: "rotate90",
    category: Category::Geometry,
    doc: doc(
        "Rotate by a multiple of 90 degrees. Positive turns are clockwise, negative ones \
         counterclockwise; only the remainder of 4 matters.",
        "90 度単位で回す。正の回数は時計回り、負は反時計回りで、4 で割った余りで決まる。",
    ),
    receiver: Receiver::Image,
    args: &[single(
        "turns",
        RustTy::Copy("i32"),
        false,
        &[Param {
            unit: Some(Unit::QuarterTurn),
            ..param(
                "turns",
                Ty::I32,
                Presence::Default(Lit::Int(1)),
                doc(
                    "Number of quarter turns clockwise.",
                    "時計回りに 90 度回す回数。",
                ),
            )
        }],
    )],
    returns: IMAGE_PLAIN,
    call: Call::Function("miwake_ops::geometry::rotate90"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(r#"{"op": "rotate90", "turns": 3}"#),
};

pub(crate) const RESIZE: OpSpec = OpSpec {
    name: "resize",
    category: Category::Geometry,
    doc: doc(
        "Scale up or down. With only `width` or only `height`, the other side keeps the aspect \
         ratio; with both, `fit` decides. At least one of them is required, and 0 is an error. \
         Images with straight alpha are resampled with color weighted by alpha.",
        "拡大・縮小する。width と height の片方だけなら、もう片方は縦横比を保つ。両方なら fit に\
         従う。少なくとも片方が要り、0 はエラー。非乗算のアルファを持つ画像は、色にアルファを\
         掛けた値で再標本化する。",
    ),
    receiver: Receiver::Image,
    args: &[Arg {
        name: "options",
        ty: RustTy::CopyRef("miwake_ops::resize::ResizeOptions"),
        optional: false,
        default: None,
        build: Build::Expr(
            "miwake_ops::resize::ResizeOptions::new(\
             miwake_ops::resize::TargetSize::from_sides(width, height)?)\
             .with_fit(fit).with_filter(filter).with_linear(linear)",
        ),
        params: &[
            Param {
                range: at_least(1.0),
                get: Some("options.target.width()"),
                ..px(
                    "width",
                    Presence::Optional {
                        absent: doc(
                            "decided from `height`, keeping the aspect ratio",
                            "height から縦横比を保って決める",
                        ),
                    },
                    doc("Output width.", "出力の幅。"),
                )
            },
            Param {
                range: at_least(1.0),
                get: Some("options.target.height()"),
                ..px(
                    "height",
                    Presence::Optional {
                        absent: doc(
                            "decided from `width`, keeping the aspect ratio",
                            "width から縦横比を保って決める",
                        ),
                    },
                    doc("Output height.", "出力の高さ。"),
                )
            },
            Param {
                get: Some("options.fit"),
                ..param(
                    "fit",
                    Ty::Enum(&FIT),
                    Presence::Default(Lit::Str("stretch")),
                    doc(
                        "How to fit when both width and height are given.",
                        "幅と高さの両方を指定したときの合わせ方。",
                    ),
                )
            },
            Param {
                get: Some("options.filter"),
                ..param(
                    "filter",
                    Ty::Enum(&FILTER),
                    Presence::Default(Lit::Str("lanczos3")),
                    doc("Resampling filter.", "再標本化のフィルタ。"),
                )
            },
            Param {
                get: Some("options.linear"),
                ..param(
                    "linear",
                    Ty::Bool,
                    Presence::Default(Lit::Bool(false)),
                    doc(
                        "Convert sRGB values to linear light before resampling and back \
                         afterwards.",
                        "sRGB の値をリニアに直してから計算し、sRGB に戻す。",
                    ),
                )
            },
        ],
    }],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::resize::resize"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &["width", "height"],
    example: Some(r#"{"op": "resize", "width": 320}"#),
};

/// コマンドでは、resize の width と height を `WIDTHxHEIGHT` の 1 項目に書く (`320x`、`x240`、
/// `320x240`)。
pub(crate) const RESIZE_CLI: CliForm = CliForm {
    joined: &[Joined {
        params: &["width", "height"],
        sep: 'x',
    }],
};
