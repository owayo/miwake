//! 操作の宣言。公開する操作の名前と引数の正本は設計文書の機能仕様 (03-spec)。
//!
//! 操作を足すときは、分類のモジュールに `OpSpec` を書き、[`all`] に並べてから
//! `cargo xtask codegen` を実行する。

mod color;
mod draw;
mod geometry;
mod io;
mod matching;
mod stats;
mod tone;

use crate::spec::{
    Arg, Build, CliForm, Doc, EnumSpec, IMAGE, Lit, OpSpec, Param, Presence, Returns, RustTy, Ty,
    Unit, Variant, doc,
};

/// 以前の公開名と、今の公開名の組。以前の名前は操作の一覧 ([`all`]) に入れず、画像のメソッドの
/// 別名として残す。
pub(crate) const IMAGE_ALIASES: &[(&str, &str)] = &[
    ("get_pixel_color", "color_at"),
    ("get_pixel_color_label", "color_name_at"),
];

/// すべての操作 (リファレンスに載せる順)。
pub fn all() -> Vec<&'static OpSpec> {
    vec![
        // 入出力
        &io::OPEN,
        &io::DECODE,
        &io::SAVE,
        &io::ENCODE,
        // 幾何
        &geometry::CROP,
        &geometry::COPY,
        &geometry::PAD,
        &geometry::TRIM,
        &geometry::FLIP_VERTICAL,
        &geometry::FLIP_HORIZONTAL,
        &geometry::ROTATE90,
        &geometry::RESIZE,
        &geometry::VERTICAL_JOIN,
        // 画素の形式と色
        &color::GRAY,
        &color::TO,
        &color::PREMULTIPLY,
        &color::UNPREMULTIPLY,
        &color::DEPTH,
        &color::CHANNEL,
        &color::SPLIT,
        &color::MERGE,
        &color::COLOR_AT,
        &color::COLOR_NAME_AT,
        &color::COUNT_COLOR,
        &color::COLOR_RUN_LENGTH,
        // 階調
        &tone::LEVELS,
        &tone::GAMMA,
        &tone::BRIGHTNESS_CONTRAST,
        &tone::CURVES,
        &tone::AUTO_LEVEL,
        &tone::CONTRAST_STRETCH,
        &tone::NORMALIZE,
        &tone::INVERT,
        &tone::THRESHOLD,
        &tone::POSTERIZE,
        &tone::LUT,
        // 描画
        &draw::DRAW_RECT,
        &draw::DRAW_CIRCLE,
        // 統計
        &stats::HISTOGRAM,
        &stats::STATS,
        // テンプレートマッチング
        &matching::FIND,
        &matching::FIND_ALL,
        &matching::SCORE_MAP,
    ]
}

/// コマンド (`miwake convert`) での値の書き方の例外。載っていない操作は既定の書き方
/// (param を宣言の順に `,` で区切る)。
pub fn cli_forms() -> Vec<(&'static OpSpec, &'static CliForm)> {
    vec![(&geometry::RESIZE, &geometry::RESIZE_CLI)]
}

/// 宣言に現れる列挙 (リファレンスと JSON Schema に載せる順)。
pub fn enums() -> Vec<&'static EnumSpec> {
    vec![
        &LAYOUT,
        &SAMPLE_TYPE,
        &GRAY_WEIGHTS,
        &PAD_MODE,
        &FIT,
        &FILTER,
        &METRIC,
        &FILE_FORMAT,
    ]
}

/// 新しい画像を返す (失敗しうる)。
pub(crate) const IMAGE_RESULT: Returns = Returns {
    rust: IMAGE,
    fallible: true,
    doc: doc("The new image.", "新しい画像。"),
};

/// 新しい画像を返す (失敗しない)。
pub(crate) const IMAGE_PLAIN: Returns = Returns {
    rust: IMAGE,
    fallible: false,
    doc: doc("The new image.", "新しい画像。"),
};

/// 単位も範囲も無い param。
pub(crate) const fn param(name: &'static str, ty: Ty, presence: Presence, doc: Doc) -> Param {
    Param {
        name,
        ty,
        presence,
        unit: None,
        range: None,
        doc,
        get: None,
    }
}

/// param 1 つをそのまま使う Rust の引数。
pub(crate) const fn single(
    name: &'static str,
    ty: RustTy,
    optional: bool,
    p: &'static [Param],
) -> Arg {
    Arg {
        name,
        ty,
        optional,
        default: None,
        build: Build::Single,
        params: p,
    }
}

/// 階調の操作の `channels`。
pub(crate) const CHANNELS: Arg = single(
    "channels",
    RustTy::Copy("miwake_ops::Channels"),
    true,
    &[param(
        "channels",
        Ty::Channels,
        Presence::Default(Lit::Str("color")),
        doc(
            "Channels to change: \"color\" (the color channels; alpha is left as is), \"all\", \
             \"alpha\", \"gray\", letters from r, g, b, a and y (\"r\" is red for both RGB and \
             BGR), or a bit mask of channel indices in memory order.",
            "変える対象のチャネル。\"color\" (色のチャネル。アルファは変えない)、\"all\"、\
             \"alpha\"、\"gray\"、r・g・b・a・y の組み合わせ (\"r\" は RGB でも BGR でも赤)、\
             またはメモリ上のチャネル番号のビットマスク。",
        ),
    )],
);

pub(crate) const LAYOUT: EnumSpec = EnumSpec {
    name: "layout",
    rust: "miwake_core::Layout",
    wire: "LayoutV1",
    doc: doc(
        "Channel layout. Memory is interleaved.",
        "チャネルの並び。メモリはインターリーブ。",
    ),
    variants: &[
        Variant {
            name: "gray",
            rust: "Gray",
            doc: doc("Gray.", "グレー。"),
        },
        Variant {
            name: "graya",
            rust: "GrayA",
            doc: doc("Gray and alpha.", "グレーとアルファ。"),
        },
        Variant {
            name: "rgb",
            rust: "Rgb",
            doc: doc("Red, green, blue.", "赤、緑、青。"),
        },
        Variant {
            name: "rgba",
            rust: "Rgba",
            doc: doc("Red, green, blue, alpha.", "赤、緑、青、アルファ。"),
        },
        Variant {
            name: "bgr",
            rust: "Bgr",
            doc: doc("Blue, green, red (OpenCV).", "青、緑、赤 (OpenCV)。"),
        },
        Variant {
            name: "bgra",
            rust: "Bgra",
            doc: doc("Blue, green, red, alpha.", "青、緑、赤、アルファ。"),
        },
    ],
};

pub(crate) const SAMPLE_TYPE: EnumSpec = EnumSpec {
    name: "sample_type",
    rust: "miwake_core::SampleType",
    wire: "SampleTypeV1",
    doc: doc("Sample type.", "サンプルの型。"),
    variants: &[
        Variant {
            name: "u8",
            rust: "U8",
            doc: doc("0 to 255.", "0〜255。"),
        },
        Variant {
            name: "u16",
            rust: "U16",
            doc: doc("0 to 65535.", "0〜65535。"),
        },
        Variant {
            name: "f32",
            rust: "F32",
            doc: doc(
                "Nominally 0.0 to 1.0; values outside are kept.",
                "公称の範囲は 0.0〜1.0。範囲外の値も保持する。",
            ),
        },
    ],
};

pub(crate) const GRAY_WEIGHTS: EnumSpec = EnumSpec {
    name: "gray_weights",
    rust: "miwake_ops::color::GrayWeights",
    wire: "GrayWeightsV1",
    doc: doc("Weights for converting color to gray.", "グレー化の重み。"),
    variants: &[
        Variant {
            name: "bt601",
            rust: "Bt601",
            doc: doc(
                "ITU-R BT.601 (0.299, 0.587, 0.114). For u8 and u16 the result matches OpenCV's \
                 COLOR_RGB2GRAY.",
                "ITU-R BT.601 (0.299, 0.587, 0.114)。u8 と u16 の結果は OpenCV の \
                 COLOR_RGB2GRAY と一致する。",
            ),
        },
        Variant {
            name: "bt709",
            rust: "Bt709",
            doc: doc(
                "ITU-R BT.709 (0.2126, 0.7152, 0.0722).",
                "ITU-R BT.709 (0.2126, 0.7152, 0.0722)。",
            ),
        },
        Variant {
            name: "average",
            rust: "Average",
            doc: doc("Mean of R, G and B.", "R、G、B の平均。"),
        },
    ],
};

pub(crate) const PAD_MODE: EnumSpec = EnumSpec {
    name: "pad_mode",
    rust: "miwake_ops::geometry::PadMode",
    wire: "PadModeV1",
    doc: doc("How `pad` fills the border.", "pad の余白の埋め方。"),
    variants: &[
        Variant {
            name: "constant",
            rust: "Constant",
            doc: doc("The color `fill`.", "指定した色 (fill)。"),
        },
        Variant {
            name: "edge",
            rust: "Edge",
            doc: doc(
                "Repeat the edge pixels (OpenCV's BORDER_REPLICATE).",
                "端の画素を延ばす (OpenCV の BORDER_REPLICATE)。",
            ),
        },
        Variant {
            name: "reflect",
            rust: "Reflect",
            doc: doc(
                "Reflect around the edge pixel without repeating it (OpenCV's BORDER_REFLECT_101).",
                "端の画素を軸に折り返す。端の画素は繰り返さない (OpenCV の BORDER_REFLECT_101)。",
            ),
        },
    ],
};

pub(crate) const FIT: EnumSpec = EnumSpec {
    name: "fit",
    rust: "miwake_ops::resize::Fit",
    wire: "FitV1",
    doc: doc(
        "How `resize` fits when both width and height are given.",
        "resize で幅と高さの両方を指定したときの合わせ方。",
    ),
    variants: &[
        Variant {
            name: "stretch",
            rust: "Stretch",
            doc: doc(
                "Exactly the given size; the aspect ratio is not kept.",
                "指定した大きさにそのまま引き伸ばす (縦横比は保たない)。",
            ),
        },
        Variant {
            name: "contain",
            rust: "Contain",
            doc: doc(
                "The largest size that fits in the box, keeping the aspect ratio.",
                "縦横比を保ち、枠に収まる最大の大きさにする。",
            ),
        },
        Variant {
            name: "cover",
            rust: "Cover",
            doc: doc(
                "The smallest size that covers the box, keeping the aspect ratio, then the center \
                 is cut to the box.",
                "縦横比を保ち、枠を覆う最小の大きさにしてから、中央を枠の大きさで切り出す。",
            ),
        },
    ],
};

pub(crate) const FILTER: EnumSpec = EnumSpec {
    name: "filter",
    rust: "miwake_ops::resize::Filter",
    wire: "FilterV1",
    doc: doc("Resampling filter.", "再標本化のフィルタ。"),
    variants: &[
        Variant {
            name: "nearest",
            rust: "Nearest",
            doc: doc("Nearest neighbor.", "最近傍。"),
        },
        Variant {
            name: "box",
            rust: "Box",
            doc: doc(
                "Box (support 0.5). When shrinking, weight each source pixel by the area it shares with the output pixel.",
                "箱 (台 0.5)。縮小では、出力画素と重なる面積に応じて入力画素を加重平均する。",
            ),
        },
        Variant {
            name: "bilinear",
            rust: "Bilinear",
            doc: doc("Bilinear (triangle, support 1).", "双線形 (三角、台 1)。"),
        },
        Variant {
            name: "bicubic",
            rust: "Bicubic",
            doc: doc(
                "Bicubic (Catmull-Rom, a = -0.5, support 2).",
                "双 3 次 (Catmull-Rom、a = -0.5、台 2)。",
            ),
        },
        Variant {
            name: "mitchell",
            rust: "Mitchell",
            doc: doc(
                "Mitchell-Netravali (B = C = 1/3, support 2).",
                "Mitchell-Netravali (B = C = 1/3、台 2)。",
            ),
        },
        Variant {
            name: "lanczos3",
            rust: "Lanczos3",
            doc: doc(
                "Lanczos with 3 lobes (support 3).",
                "Lanczos (3 ローブ、台 3)。",
            ),
        },
    ],
};

pub(crate) const METRIC: EnumSpec = EnumSpec {
    name: "metric",
    rust: "miwake_match::Metric",
    wire: "MetricV1",
    doc: doc(
        "Template matching metric. With several channels, one score sums all channels.",
        "照合の指標。複数のチャネルでは全チャネルの和で 1 つのスコアを出す。",
    ),
    variants: &[
        Variant {
            name: "auto",
            rust: "Auto",
            doc: doc(
                "Uses pixel for up to 256 visible pixels or per-channel RMS contrast up to 2/255, otherwise zncc.",
                "有効画素が256個以下、またはチャネル内の RMS コントラストが 2/255 以下なら pixel、それ以外は zncc。",
            ),
        },
        Variant {
            name: "pixel",
            rust: "Pixel",
            doc: doc(
                "One minus the largest absolute channel difference divided by the sample maximum. \
                 Among positions with the same score, the one with the smaller mean squared \
                 difference comes first.",
                "全画素・全色成分の最大絶対差を公称最大値で割り、1 から引いた値。スコアが同じ位置は、\
                 差の二乗の平均が小さいほうを先にする。",
            ),
        },
        Variant {
            name: "pixel_rms",
            rust: "PixelRms",
            doc: doc(
                "One minus the smaller of the largest absolute channel difference and three \
                 times the root mean square (RMS) of the differences, divided by the sample \
                 maximum. A few samples may differ more than the others when the squared error \
                 of the whole window is small. Never lower than pixel, and ordered like pixel \
                 among equal scores.",
                "最大絶対差と、差の二乗平均平方根 (RMS) の 3 倍の、小さいほうを公称最大値で割り、1 から\
                 引いた値。少数の要素に差が集中していても、窓全体の二乗誤差が小さければ高いスコアになる。\
                 pixel より低くなることはなく、スコアが同じ位置の順は pixel と同じ。",
            ),
        },
        Variant {
            name: "zncc",
            rust: "Zncc",
            doc: doc(
                "Zero-mean normalized cross-correlation (OpenCV's TM_CCOEFF_NORMED), -1 to 1, \
                 higher is better.",
                "平均を引いた正規化相互相関 (OpenCV の TM_CCOEFF_NORMED)。-1〜1、大きいほど良い。",
            ),
        },
        Variant {
            name: "ncc",
            rust: "Ncc",
            doc: doc(
                "Normalized cross-correlation (TM_CCORR_NORMED), 0 to 1 (-1 to 1 when an f32 image \
                 has negative values), higher is better.",
                "正規化相互相関 (TM_CCORR_NORMED)。0〜1 (f32 の画像に負の値があれば -1〜1)、大きいほど\
                 良い。",
            ),
        },
        Variant {
            name: "ssd",
            rust: "Ssd",
            doc: doc(
                "Sum of squared differences (TM_SQDIFF), lower is better.",
                "差の二乗和 (TM_SQDIFF)。小さいほど良い。",
            ),
        },
        Variant {
            name: "ssd_normed",
            rust: "SsdNormed",
            doc: doc(
                "Normalized sum of squared differences (TM_SQDIFF_NORMED), 0 or more with no upper \
                 bound (1 when the denominator is 0), lower is better.",
                "正規化した差の二乗和 (TM_SQDIFF_NORMED)。0 以上で上限なし (分母が 0 なら 1)、小さいほど\
                 良い。",
            ),
        },
        Variant {
            name: "ccorr",
            rust: "Ccorr",
            doc: doc(
                "Cross-correlation (TM_CCORR), 0 or more (negative too when an f32 image has \
                 negative values), higher is better.",
                "相互相関 (TM_CCORR)。0 以上 (f32 の画像に負の値があれば負にもなる)、大きいほど良い。",
            ),
        },
        Variant {
            name: "ccoeff",
            rust: "Ccoeff",
            doc: doc(
                "Zero-mean cross-correlation (TM_CCOEFF), higher is better.",
                "平均を引いた相互相関 (TM_CCOEFF)。大きいほど良い。",
            ),
        },
        Variant {
            name: "sad",
            rust: "Sad",
            doc: doc(
                "Sum of absolute differences, lower is better.",
                "差の絶対値の和。小さいほど良い。",
            ),
        },
        Variant {
            name: "sad_normed",
            rust: "SadNormed",
            doc: doc(
                "1 - SAD / (maximum × number of samples), where the maximum is 255 for u8, 65535 for \
                 u16 and 1 for f32. 0 to 1 (below 0 when an f32 image has values outside 0 to 1), \
                 higher is better.",
                "1 - SAD / (最大値 × 要素数)。最大値は u8 が 255、u16 が 65535、f32 が 1。0〜1 (f32 の\
                 画像に 0〜1 の外の値があれば 0 より小さくもなる)、大きいほど良い。",
            ),
        },
        Variant {
            name: "exact",
            rust: "Exact",
            doc: doc(
                "Score 1 when difference / maximum ≤ `tolerance` for every sample (the maximum as \
                 for sad_normed), otherwise 0.",
                "すべての要素で 差 / 最大値 ≤ tolerance なら 1 (最大値は sad_normed と同じ)、そうでなければ \
                 0。",
            ),
        },
    ],
};

pub(crate) const FILE_FORMAT: EnumSpec = EnumSpec {
    name: "file_format",
    rust: "miwake_codec::FileFormat",
    wire: "FileFormatV1",
    doc: doc("Image file format.", "画像ファイルの形式。"),
    variants: &[
        Variant {
            name: "png",
            rust: "Png",
            doc: doc(
                "PNG keeps alpha and gray, including 16-bit samples.",
                "PNG はアルファとグレーを保つ。16 ビットでも保存できる。",
            ),
        },
        Variant {
            name: "jpeg",
            rust: "Jpeg",
            doc: doc(
                "JPEG keeps gray but drops alpha without compositing. For a black background in Python, save `img.premultiply().to(\"rgb\")`. Only 8-bit samples are supported.",
                "JPEG はグレーを保ち、背景に合成せずにアルファを捨てる。Python で黒い背景に合成するには `img.premultiply().to(\"rgb\")` を保存する。8 ビットのみ。",
            ),
        },
        Variant {
            name: "webp",
            rust: "WebP",
            doc: doc(
                "Lossless WebP keeps alpha. Gray reads back as RGB or RGBA. Only 8-bit samples are supported.",
                "WebP は可逆で書き出し、アルファを保つ。グレーは読み直すと RGB または RGBA になる。8 ビットのみ。",
            ),
        },
        Variant {
            name: "bmp",
            rust: "Bmp",
            doc: doc(
                "BMP keeps alpha. Gray reads back as RGB or RGBA. Only 8-bit samples are supported.",
                "BMP はアルファを保つ。グレーは読み直すと RGB または RGBA になる。8 ビットのみ。",
            ),
        },
    ],
};

/// 画素を単位とする param。
pub(crate) const fn px(name: &'static str, presence: Presence, doc: Doc) -> Param {
    Param {
        unit: Some(Unit::Pixel),
        ..param(name, Ty::U32, presence, doc)
    }
}
