//! 画像ファイルの読み書き。PNG、JPEG、WebP、BMP を扱う。
//!
//! 読み込みは信頼できない入力を前提にする。壊れたファイルや途中で切れたファイルは、
//! パニックせずに [`Error::Decode`] を返す。画素のバッファを確保する前に、ヘッダの幅と高さを
//! 画素数の上限 ([`limits::max_pixels`] と [`DecodeOptions::limit_pixels`]) で確かめる。
//!
//! 形式はファイルの中身 (先頭のバイト列) で判定し、拡張子は見ない。
//! 書き出しでは、画像の ICC プロファイルを埋め込む。

use std::any::Any;
use std::fs::File;
use std::io::{Read, Seek};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use miwake_core::{Error, Image, Layout, Result, SampleType, limits};

mod bmp;
mod bytes;
mod convert;
mod exif;
mod jpeg;
mod output;
mod png;
mod webp;

/// 画像ファイルの形式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FileFormat {
    /// PNG。
    Png,
    /// JPEG。
    Jpeg,
    /// WebP。
    WebP,
    /// BMP。
    Bmp,
}

impl FileFormat {
    /// すべての形式。
    pub const ALL: [FileFormat; 4] = [
        FileFormat::Png,
        FileFormat::Jpeg,
        FileFormat::WebP,
        FileFormat::Bmp,
    ];

    /// 名前 (`png` / `jpeg` / `webp` / `bmp`)。
    pub fn name(self) -> &'static str {
        match self {
            FileFormat::Png => "png",
            FileFormat::Jpeg => "jpeg",
            FileFormat::WebP => "webp",
            FileFormat::Bmp => "bmp",
        }
    }

    /// MIME タイプ。
    pub fn mime_type(self) -> &'static str {
        match self {
            FileFormat::Png => "image/png",
            FileFormat::Jpeg => "image/jpeg",
            FileFormat::WebP => "image/webp",
            FileFormat::Bmp => "image/bmp",
        }
    }

    /// 名前から作る。`jpg` などの別名も受け付ける。大文字と小文字は区別しない。
    pub fn parse(name: &str) -> Result<FileFormat> {
        from_name(&name.to_ascii_lowercase()).ok_or_else(|| {
            Error::unsupported(format!(
                "unknown image format {name:?} (expected png, jpeg, webp or bmp)"
            ))
        })
    }

    /// 拡張子から判定する。先頭の `.` はあってもなくてもよい。大文字と小文字は区別しない。
    pub fn from_extension(ext: &str) -> Option<FileFormat> {
        let ext = ext.strip_prefix('.').unwrap_or(ext);
        from_name(&ext.to_ascii_lowercase())
    }

    /// パスの拡張子から判定する。
    pub fn from_path(path: &Path) -> Option<FileFormat> {
        FileFormat::from_extension(path.extension()?.to_str()?)
    }

    /// 先頭のバイト列 (マジックナンバー) から判定する。
    pub fn detect(bytes: &[u8]) -> Option<FileFormat> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(FileFormat::Png)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(FileFormat::Jpeg)
        } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
            Some(FileFormat::WebP)
        } else if bmp::matches_signature(bytes) {
            Some(FileFormat::Bmp)
        } else {
            None
        }
    }
}

/// 形式の名前と別名 (小文字) から形式を引く。
fn from_name(lower: &str) -> Option<FileFormat> {
    match lower {
        "png" => Some(FileFormat::Png),
        "jpeg" | "jpg" | "jpe" | "jfif" => Some(FileFormat::Jpeg),
        "webp" => Some(FileFormat::WebP),
        "bmp" | "dib" => Some(FileFormat::Bmp),
        _ => None,
    }
}

/// 画素を復号せずに分かる画像の情報 ([`probe`] の結果)。
#[derive(Clone, Debug)]
pub struct ImageInfo {
    /// 幅。
    pub width: u32,
    /// 高さ。
    pub height: u32,
    /// ファイルの形式。
    pub format: FileFormat,
    /// 読み込んだときのサンプルの型。
    pub sample: SampleType,
    /// 読み込んだときのチャネルの並び ([`DecodeOptions::gray`] を使わないとき)。
    pub layout: Layout,
    /// EXIF の Orientation (1〜8)。無ければ 1。
    pub orientation: u8,
    /// ICC プロファイルを持つかどうか。
    pub has_icc: bool,
}

/// 読み込みの設定。
#[derive(Clone, Debug, Default)]
pub struct DecodeOptions {
    /// JPEG を輝度だけ復号し、`Gray` で返す。ほかの形式では無視する。
    pub gray: bool,
    /// 画素数の上限。全体の上限 ([`limits::max_pixels`]) に加えて確かめるので、
    /// 全体の上限より緩めることはできない。`None` なら全体の上限だけ。
    pub limit_pixels: Option<u64>,
}

/// 読み込んだ画像。
#[derive(Clone, Debug)]
pub struct Decoded {
    /// 画像。ファイルに ICC プロファイルがあれば付いている。
    pub image: Image,
    /// ファイルの形式。
    pub format: FileFormat,
    /// EXIF の Orientation (1〜8)。無ければ 1。画素には適用していない。
    pub orientation: u8,
}

/// 書き出しの設定。
#[derive(Clone, Debug, Default)]
pub struct EncodeOptions {
    /// JPEG の品質 (1〜100)。`None` なら 90。90 未満では、色差を縦横半分の解像度で持つ (4:2:0)。
    /// ほかの形式では無視する。
    pub quality: Option<u8>,
    /// PNG の圧縮の強さ (0〜9)。`None` なら既定 (6 相当)。
    /// 0 は無圧縮、1〜2 は速度優先。3〜9 は zlib-rs で圧縮する。
    /// 単色の面が多い画像では、9 にすると容量が減る一方で保存に時間がかかることがある。
    /// ほかの形式では無視する。
    pub compression: Option<u8>,
}

/// 画素を復号せずに、大きさや形式を返す。
///
/// 読むのはヘッダと、それに付く情報 (EXIF の Orientation と、ICC プロファイルの有無)。その情報が
/// ファイルの後ろにあれば、そこまでたどる。BI_RGB の 32 ビットの BMP は、読み込んだときの並びが
/// RGB か RGBA かを決めるために、画素の 4 バイト目も走査する。
///
/// 画素数の上限は確かめない。上限を超える画像でも大きさを返す。
pub fn probe(bytes: &[u8]) -> Result<ImageInfo> {
    let format = detect_or_err(bytes)?;
    guard_decode(format, || match format {
        FileFormat::Png => png::probe(bytes),
        FileFormat::Jpeg => jpeg::probe(bytes),
        FileFormat::WebP => webp::probe(bytes),
        FileFormat::Bmp => bmp::probe(bytes),
    })
}

/// ファイルの [`probe`]。通常ファイルの BMP はヘッダとファイル長から調べる。
/// BI_RGB の 32 ビットでは、アルファの有無が分かるまで画素も少しずつ読む。
/// ほかの形式とシークできない入力は丸ごと読み込む。
pub fn probe_file(path: impl AsRef<Path>) -> Result<ImageInfo> {
    let path = path.as_ref();
    File::open(path)
        .map_err(Error::from)
        .and_then(probe_open_file)
        .map_err(|e| match e {
            Error::Io(e) => with_path(e, path).into(),
            other => other,
        })
}

/// 開いたファイルの [`probe_file`]。入出力エラーにパスを添えない。
/// シークできる通常ファイルは先頭から、それ以外は現在の位置から読む。
pub fn probe_open_file(mut file: File) -> Result<ImageInfo> {
    if let Ok(meta) = file.metadata()
        && meta.is_file()
        && file.rewind().is_ok()
        && let Ok(len) = usize::try_from(meta.len())
        && len >= bmp::SIGNATURE_LEN
    {
        return probe_regular(&mut file, len);
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    probe(&bytes)
}

fn probe_regular(reader: &mut (impl Read + Seek), len: usize) -> Result<ImageInfo> {
    let mut prefix = [0; bmp::SIGNATURE_LEN];
    reader.read_exact(&mut prefix)?;
    if bmp::matches_signature(&prefix) {
        return guard_decode(FileFormat::Bmp, || bmp::probe_reader(reader, &prefix, len));
    }
    let mut bytes = prefix.to_vec();
    reader.read_to_end(&mut bytes)?;
    probe(&bytes)
}

/// 読み込む。形式は中身から判定する。
pub fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<Decoded> {
    let format = detect_or_err(bytes)?;
    let (image, orientation) = guard_decode(format, || match format {
        FileFormat::Png => png::decode(bytes, opts),
        FileFormat::Jpeg => jpeg::decode(bytes, opts),
        FileFormat::WebP => webp::decode(bytes, opts),
        FileFormat::Bmp => bmp::decode(bytes, opts),
    })?;
    Ok(Decoded {
        image,
        format,
        orientation,
    })
}

/// ファイルを読み込む。形式は拡張子ではなく中身から判定する。
pub fn read_file(path: impl AsRef<Path>, opts: &DecodeOptions) -> Result<Decoded> {
    decode(&read_bytes(path.as_ref())?, opts)
}

/// 書き出したファイルの中身を返す。
pub fn encode(img: &Image, format: FileFormat, opts: &EncodeOptions) -> Result<Vec<u8>> {
    guard_encode(format, || match format {
        FileFormat::Png => png::encode(img, opts),
        FileFormat::Jpeg => jpeg::encode(img, opts),
        FileFormat::WebP => webp::encode(img, opts),
        FileFormat::Bmp => bmp::encode(img, opts),
    })
}

/// ファイルに書き出す。`format` が `None` なら拡張子から決める。
///
/// 通常ファイルは同じディレクトリに一時ファイルを書き終えてから入れ替える。
/// そのため、保存先のディレクトリにも書き込み権限が要る。シンボリックリンクでは
/// リンク先を入れ替え、リンク先が存在しなければエラーを返す。他のハードリンクは元のまま。
/// BMP は一時ファイルに行ごとに書き、画像全体の出力バッファを確保しない。
pub fn write_file(
    img: &Image,
    path: impl AsRef<Path>,
    format: Option<FileFormat>,
    opts: &EncodeOptions,
) -> Result<()> {
    write_file_with_sync(img, path, format, opts, true)
}

/// [`write_file`] の新規保存時に、同期を待つか選ぶ。
///
/// `sync_new_file` が `false` なら、ハードリンクで新しい名前を作れる場合に限って
/// 同期を省く。保存直後の電源断で画像が欠けたり、遅れて報告される容量不足を
/// 検出できなかったりする。既存の通常ファイルを置き換える前には必ず同期する。
pub fn write_file_with_sync(
    img: &Image,
    path: impl AsRef<Path>,
    format: Option<FileFormat>,
    opts: &EncodeOptions,
    sync_new_file: bool,
) -> Result<()> {
    let path = path.as_ref();
    let format = match format {
        Some(f) => f,
        None => FileFormat::from_path(path).ok_or_else(|| {
            Error::unsupported(format!(
                "cannot tell the image format from the file name {} (expected .png, .jpg, .webp or .bmp)",
                path.display()
            ))
        })?,
    };
    if format == FileFormat::Bmp {
        return guard_encode(format, || {
            let encoder = bmp::prepare(img)?;
            output::write_buffered(path, encoder.file_size(), sync_new_file, |out| {
                encoder.write_to(out)
            })
            .map_err(|e| with_path(e, path).into())
        });
    }
    let bytes = encode(img, format, opts)?;
    output::write(path, &bytes, sync_new_file).map_err(|e| with_path(e, path).into())
}

/// 形式を判定する。判定できなければ [`Error::UnsupportedFormat`]。
fn detect_or_err(bytes: &[u8]) -> Result<FileFormat> {
    FileFormat::detect(bytes).ok_or_else(|| {
        Error::unsupported("unrecognized image data (expected PNG, JPEG, WebP or BMP)")
    })
}

/// ファイルを丸ごと読む。エラーにはパスを添える。
fn read_bytes(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| with_path(e, path).into())
}

/// 入出力のエラーの文にパスを添える (種類は変えない)。
fn with_path(e: std::io::Error, path: &Path) -> std::io::Error {
    std::io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}

/// 幅と高さが上限の中にあることを確かめる。画素のバッファを確保する前に呼ぶ。
pub(crate) fn check_limits(width: u32, height: u32, opts: &DecodeOptions) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::decode(format!(
            "image has no pixels ({width}x{height})"
        )));
    }
    limits::check_dimensions(width, height)?;
    if let Some(limit) = opts.limit_pixels {
        let pixels = width as u64 * height as u64;
        if pixels > limit {
            return Err(Error::LimitExceeded(format!(
                "image of {width}x{height} = {pixels} pixels exceeds the limit of {limit} pixels"
            )));
        }
    }
    Ok(())
}

/// 読み込みの処理を包み、パニックを [`Error::Decode`] にする。
fn guard_decode<T>(format: FileFormat, f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        Err(Error::decode(format!(
            "{} decoder panicked: {}",
            format.name(),
            panic_message(payload.as_ref())
        )))
    })
}

/// 書き出しの処理を包み、パニックを [`Error::Internal`] にする。
fn guard_encode<T>(format: FileFormat, f: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        Err(Error::internal(format!(
            "{} encoder panicked: {}",
            format.name(),
            panic_message(payload.as_ref())
        )))
    })
}

/// パニックの値から文を取り出す。
fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s
    } else {
        "unknown panic"
    }
}
