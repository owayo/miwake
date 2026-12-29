//! 入出力。ファイルとバイト列を扱うので、Pipeline には載らない。

use super::{FILE_FORMAT, IMAGE_RESULT, param, single};
use crate::spec::{
    Arg, Build, Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, Returns, RustTy,
    Ty, between, doc,
};

/// 読み込みの設定の引数 (`OpenOptions`。facade の io.rs にある)。
const OPEN_OPTIONS: Arg = Arg {
    name: "options",
    ty: RustTy::Ref("crate::OpenOptions"),
    optional: true,
    default: Some("&crate::OpenOptions::default()"),
    build: Build::Expr(
        "crate::OpenOptions::default().with_gray(gray).with_orient(orient)\
         .with_limit_pixels(limit_pixels)",
    ),
    params: &[
        Param {
            get: Some("options.gray"),
            ..param(
                "gray",
                Ty::Bool,
                Presence::Default(Lit::Bool(false)),
                doc(
                    "Read as gray (BT.601; alpha is kept). JPEG decodes only the luma.",
                    "グレーで読む (BT.601。アルファは残す)。JPEG は輝度だけを復号する。",
                ),
            )
        },
        Param {
            get: Some("options.orient"),
            ..param(
                "orient",
                Ty::Bool,
                Presence::Default(Lit::Bool(true)),
                doc(
                    "Apply the EXIF orientation to the pixels.",
                    "EXIF の向きを画素に反映する。",
                ),
            )
        },
        Param {
            get: Some("options.limit_pixels"),
            ..param(
                "limit_pixels",
                Ty::U64,
                Presence::Optional {
                    absent: doc(
                        "only the global limit (MIWAKE_LIMIT_PIXELS, 2^28 by default)",
                        "全体の上限 (MIWAKE_LIMIT_PIXELS、既定 2^28) だけ",
                    ),
                },
                doc(
                    "Largest number of pixels; larger images are an error before decoding. It \
                     cannot loosen the global limit.",
                    "画素数の上限。超える画像は復号せずにエラーにする。全体の上限より緩めることは\
                     できない。",
                ),
            )
        },
    ],
};

pub(crate) const OPEN: OpSpec = OpSpec {
    name: "open",
    category: Category::Io,
    doc: doc(
        "Read an image file. The format is decided by the contents, not the file name.",
        "画像ファイルを読む。形式はファイル名ではなく中身で判定する。",
    ),
    receiver: Receiver::Module,
    args: &[
        single(
            "path",
            RustTy::Path,
            false,
            &[param(
                "path",
                Ty::Path,
                Presence::Required,
                doc("File to read.", "読むファイル。"),
            )],
        ),
        OPEN_OPTIONS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("crate::open_with"),
    facade: Facade::Manual,
    pipeline: false,
    feature: Some("codec"),
    any_of: &[],
    example: None,
};

pub(crate) const DECODE: OpSpec = OpSpec {
    name: "decode",
    category: Category::Io,
    doc: doc(
        "Read an image from the bytes of a file. The format is decided by the contents.",
        "ファイルの中身のバイト列から画像を読む。形式は中身で判定する。",
    ),
    receiver: Receiver::Module,
    args: &[
        single(
            "bytes",
            RustTy::Slice("u8"),
            false,
            &[param(
                "bytes",
                Ty::Bytes,
                Presence::Required,
                doc("Contents of an image file.", "画像ファイルの中身。"),
            )],
        ),
        OPEN_OPTIONS,
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("crate::decode_with"),
    facade: Facade::Manual,
    pipeline: false,
    feature: Some("codec"),
    any_of: &[],
    example: None,
};

/// 書き出しの設定の引数 (`miwake_codec::EncodeOptions`)。
const ENCODE_OPTIONS: Arg = Arg {
    name: "options",
    ty: RustTy::Ref("miwake_codec::EncodeOptions"),
    optional: true,
    default: Some("&miwake_codec::EncodeOptions::default()"),
    build: Build::Expr("miwake_codec::EncodeOptions { quality, compression }"),
    params: &[
        Param {
            range: between(1.0, 100.0),
            get: Some("options.quality"),
            ..param(
                "quality",
                Ty::U8,
                Presence::Optional {
                    absent: doc("90", "90"),
                },
                doc(
                    "JPEG quality. Below 90, color is stored at half the resolution in each \
                     direction (4:2:0). Ignored by the other formats.",
                    "JPEG の品質。90 未満では、色の情報を縦横とも半分の解像度で持つ (4:2:0)。ほかの\
                     形式では使わない。",
                ),
            )
        },
        Param {
            range: between(0.0, 9.0),
            get: Some("options.compression"),
            ..param(
                "compression",
                Ty::U8,
                Presence::Optional {
                    absent: doc("the encoder's default (about 6)", "符号化器の既定 (6 相当)"),
                },
                doc(
                    "PNG compression level. Level 0 stores pixels uncompressed, 1–2 favor speed, \
                     and 3–9 use zlib-rs. Compared with miniz_oxide, photos usually encode faster. \
                     For large areas of solid color, 3–6 can produce larger files and 9 can take \
                     longer to produce a smaller file. Other formats ignore this setting.",
                    "PNG の圧縮の強さ。0 は無圧縮、1〜2 は速度優先。3〜9 は zlib-rs で圧縮する。\
                     従来の miniz_oxide と比べて写真は速く保存できることが多い。単色の面が多い画像では、\
                     3〜6 で容量が増えたり、9 で容量が減る代わりに保存に時間がかかったりする。\
                     ほかの形式では使わない。",
                ),
            )
        },
    ],
};

pub(crate) const SAVE: OpSpec = OpSpec {
    name: "save",
    category: Category::Io,
    doc: doc(
        "Write the image to a file, embedding its ICC profile.",
        "画像をファイルに書き出す。ICC プロファイルは埋め込む。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "path",
            RustTy::Path,
            false,
            &[param(
                "path",
                Ty::Path,
                Presence::Required,
                doc("File to write.", "書き出すファイル。"),
            )],
        ),
        single(
            "format",
            RustTy::Copy("Option<miwake_codec::FileFormat>"),
            true,
            &[param(
                "format",
                Ty::Enum(&FILE_FORMAT),
                Presence::Optional {
                    absent: doc(
                        "decided by the file extension",
                        "ファイルの拡張子から決める",
                    ),
                },
                doc("File format.", "ファイルの形式。"),
            )],
        ),
        ENCODE_OPTIONS,
        single(
            "sync_new_file",
            RustTy::Copy("bool"),
            true,
            &[param(
                "sync_new_file",
                Ty::Bool,
                Presence::Default(Lit::Bool(true)),
                doc(
                    "Wait for disk sync on new files. With false, skip it where hard links work. A power loss can leave an incomplete file and delayed disk space errors may go undetected. Replacements always wait.",
                    "新規保存時にディスクへの同期を待つ。false ならハードリンクを作れる場合に同期を省く。電源断で画像が欠けたり、遅れて分かる容量不足を検出できなかったりする。置換時は必ず同期する。",
                ),
            )],
        ),
    ],
    returns: Returns {
        rust: "()",
        fallible: true,
        doc: doc("Nothing.", "なし。"),
    },
    call: Call::Function("miwake_codec::write_file_with_sync"),
    facade: Facade::Ext,
    pipeline: false,
    feature: Some("codec"),
    any_of: &[],
    example: None,
};

pub(crate) const ENCODE: OpSpec = OpSpec {
    name: "encode",
    category: Category::Io,
    doc: doc(
        "Encode the image into the bytes of a file of the given format, embedding its ICC \
         profile.",
        "画像を、指定した形式のファイルの中身 (バイト列) にする。ICC プロファイルは埋め込む。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "format",
            RustTy::Copy("miwake_codec::FileFormat"),
            false,
            &[param(
                "format",
                Ty::Enum(&FILE_FORMAT),
                Presence::Required,
                doc("File format.", "ファイルの形式。"),
            )],
        ),
        ENCODE_OPTIONS,
    ],
    returns: Returns {
        rust: "Vec<u8>",
        fallible: true,
        doc: doc("Contents of the file.", "ファイルの中身。"),
    },
    call: Call::Function("miwake_codec::encode"),
    facade: Facade::Ext,
    pipeline: false,
    feature: Some("codec"),
    any_of: &[],
    example: None,
};
