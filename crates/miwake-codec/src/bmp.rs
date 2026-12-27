//! BMP (自前の実装)。
//!
//! 読み: BITMAPCOREHEADER / BITMAPINFOHEADER / V2 / V3 / OS/2 2.x / V4 / V5。1/4/8 ビットのパレット、
//! 16 ビット (555 と BI_BITFIELDS)、24 ビット、32 ビット (BI_RGB と BI_BITFIELDS)、RLE8、RLE4。
//! 書き: Gray は 8 ビットのグレーのパレット、Rgb は 24 ビット、アルファつきは 32 ビットの
//! BITMAPV4HEADER + BI_BITFIELDS。ICC プロファイルがあるときだけ BITMAPV5HEADER で埋め込む。

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, SampleType};

use crate::bytes::{u16_le, u32_le};
use crate::{DecodeOptions, EncodeOptions, FileFormat, ImageInfo, check_limits, convert};

/// ファイルヘッダ (BITMAPFILEHEADER) の大きさ。DIB ヘッダはこの後ろから始まる。
const FILE_HEADER: usize = 14;
/// 形式の判定に必要な範囲 (DIB ヘッダの大きさまで)。
pub(crate) const SIGNATURE_LEN: usize = FILE_HEADER + 4;

const BI_RGB: u32 = 0;
const BI_RLE8: u32 = 1;
const BI_RLE4: u32 = 2;
const BI_BITFIELDS: u32 = 3;
const BI_JPEG: u32 = 4;
const BI_PNG: u32 = 5;
const BI_ALPHABITFIELDS: u32 = 6;

/// LCS_sRGB (`sRGB`)。
const LCS_SRGB: u32 = 0x7352_4742;
/// PROFILE_EMBEDDED (`MBED`)。
const PROFILE_EMBEDDED: u32 = 0x4D42_4544;
/// LCS_GM_IMAGES (知覚的)。
const LCS_GM_IMAGES: u32 = 4;

/// 32 ビットの BGRA のマスク (R、G、B、A)。
const BGRA_MASKS: [u32; 4] = [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000];

/// 圧縮していない画素の符号化。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plain {
    /// パレットの番号 (1/4/8 ビット)。
    Indexed,
    /// 24 ビットの BGR。
    Bgr24,
    /// 32 ビットの BGRX。X がすべて 0 ならアルファなし、そうでなければアルファ。
    Bgrx32,
    /// 32 ビットの BGRA (標準のビットマスク)。
    Bgra32 { alpha: bool },
    /// 16/32 ビットの任意のビットマスク (R、G、B、A)。
    Masks([u32; 4]),
}

/// 画素の符号化。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding {
    Plain(Plain),
    Rle8,
    Rle4,
}

/// 読んだヘッダ。
struct Header {
    width: u32,
    height: u32,
    /// 上の行から並ぶ (高さが負)。
    top_down: bool,
    bits: u16,
    encoding: Encoding,
    /// RGB の順のパレット。パレットを使わない形式では空。
    palette: Vec<[u8; 3]>,
    /// 画素のデータの位置 (ファイルの先頭から)。
    data_offset: usize,
    /// V5 ヘッダに埋め込まれた ICC プロファイルの範囲。
    icc: Option<(usize, usize)>,
}

/// `at` から始まるリトルエンディアンの i32 (幅と高さ)。足りなければ `None`。
fn i32_le(b: &[u8], at: usize) -> Option<i32> {
    u32_le(b, at).map(|v| v as i32)
}

/// 1 行のバイト数 (4 バイト境界まで詰め物を含む)。
fn row_stride(width: u32, bits: u16) -> u64 {
    (width as u64 * bits as u64).div_ceil(32) * 4
}

/// 形式の判定に使う。`BM` で始まり、DIB ヘッダの大きさの欄が読めて既知の大きさなら true。
pub(crate) fn matches_signature(b: &[u8]) -> bool {
    b.starts_with(b"BM") && u32_le(b, FILE_HEADER).is_some_and(known_header_size)
}

/// 読める DIB ヘッダの大きさ (CORE、INFO、V2、V3、OS/2 2.x、V4、V5) かどうか。
fn known_header_size(size: u32) -> bool {
    matches!(size, 12 | 40 | 52 | 56 | 64 | 108 | 124)
}

/// ヘッダやマスクの欄が欠けているときの誤り。
fn truncated_header() -> Error {
    Error::decode("BMP header is truncated")
}

/// ヘッダとパレットを読む。
///
/// 署名、画素の位置、DIB ヘッダの大きさ、DIB ヘッダの順に読み、それぞれ欠けていれば
/// その場で誤りにする (署名でなければ欠けより先に、未知の大きさは DIB ヘッダの欠けより先に)。
fn parse_header(b: &[u8], file_len: usize) -> Result<Header> {
    if !b.starts_with(b"BM") {
        return Err(Error::decode("not a BMP file"));
    }
    let data_offset = u32_le(b, 10).ok_or_else(truncated_header)? as usize;
    let size = u32_le(b, FILE_HEADER).ok_or_else(truncated_header)?;
    if !known_header_size(size) {
        return Err(Error::unsupported(format!(
            "unsupported BMP header size {size}"
        )));
    }
    let header_end = FILE_HEADER + size as usize;
    let dib = b
        .get(FILE_HEADER..header_end)
        .ok_or_else(truncated_header)?;
    let geo = geometry(dib)?;
    let (encoding, masks_after) = encoding(b, dib, header_end, &geo)?;
    // パレットの有無によらず、画素はヘッダとマスクより後ろにある
    let palette_start = header_end + masks_after;
    if data_offset < palette_start {
        return Err(Error::decode(format!(
            "BMP pixel data offset {data_offset} points into the header"
        )));
    }
    let indexed = matches!(
        encoding,
        Encoding::Plain(Plain::Indexed) | Encoding::Rle8 | Encoding::Rle4
    );
    let palette = if indexed {
        palette(b, dib, geo.bits, palette_start, data_offset)?
    } else {
        Vec::new()
    };
    Ok(Header {
        width: geo.width,
        height: geo.height,
        top_down: geo.top_down,
        bits: geo.bits,
        encoding,
        palette,
        data_offset,
        icc: embedded_icc(dib, file_len),
    })
}

/// DIB ヘッダから読んだ大きさと形式。
struct Geometry {
    width: u32,
    height: u32,
    /// 上の行から並ぶ (高さが負)。
    top_down: bool,
    bits: u16,
    compression: u32,
}

/// DIB ヘッダ (`dib` の長さがヘッダの大きさ) から大きさ・向き・ビット数・圧縮を読む。
/// 幅が負、画素が無い、OS/2 2.x の別の意味の圧縮は誤りにする。
fn geometry(dib: &[u8]) -> Result<Geometry> {
    let (width, height, top_down, bits, compression) = if dib.len() == 12 {
        // BITMAPCOREHEADER: 幅と高さは符号なし 16 ビット、常に下の行から
        (
            u16_le(dib, 4).ok_or_else(truncated_header)? as u32,
            u16_le(dib, 6).ok_or_else(truncated_header)? as u32,
            false,
            u16_le(dib, 10).ok_or_else(truncated_header)?,
            BI_RGB,
        )
    } else {
        let width = i32_le(dib, 4).ok_or_else(truncated_header)?;
        let height = i32_le(dib, 8).ok_or_else(truncated_header)?;
        if width < 0 {
            return Err(Error::decode(format!("BMP width {width} is negative")));
        }
        (
            width as u32,
            height.unsigned_abs(),
            height < 0,
            u16_le(dib, 14).ok_or_else(truncated_header)?,
            u32_le(dib, 16).ok_or_else(truncated_header)?,
        )
    };
    if width == 0 || height == 0 {
        return Err(Error::decode(format!(
            "BMP has no pixels ({width}x{height})"
        )));
    }
    // OS/2 2.x の 3 と 4 は Windows と意味が違う (ハフマン符号と RLE24)
    if dib.len() == 64 && compression >= BI_BITFIELDS {
        return Err(Error::unsupported(format!(
            "unsupported OS/2 BMP compression {compression}"
        )));
    }
    Ok(Geometry {
        width,
        height,
        top_down,
        bits,
        compression,
    })
}

/// 圧縮とビット数から画素の符号化を決め、DIB ヘッダの後ろ (`header_end`) に続くマスクの
/// バイト数と返す。マスクは V2 以降ならヘッダの中、BITMAPINFOHEADER ならヘッダの後ろから読む。
fn encoding(b: &[u8], dib: &[u8], header_end: usize, geo: &Geometry) -> Result<(Encoding, usize)> {
    let (compression, bits) = (geo.compression, geo.bits);
    // BITMAPINFOHEADER の BI_BITFIELDS は、ヘッダの後ろにマスクが続く
    let mut masks_after = 0usize;
    let encoding = match (compression, bits) {
        (BI_RGB, 1 | 4 | 8) => Encoding::Plain(Plain::Indexed),
        (BI_RGB, 16) => Encoding::Plain(Plain::Masks([0x7C00, 0x03E0, 0x001F, 0])),
        (BI_RGB, 24) => Encoding::Plain(Plain::Bgr24),
        (BI_RGB, 32) => Encoding::Plain(Plain::Bgrx32),
        (BI_RLE8, 8) => Encoding::Rle8,
        (BI_RLE4, 4) => Encoding::Rle4,
        (BI_BITFIELDS | BI_ALPHABITFIELDS, 16 | 32) => {
            let masks = if dib.len() >= 52 {
                // V2 はアルファのマスクを持たない
                let alpha = if dib.len() >= 56 {
                    u32_le(dib, 52)
                } else {
                    Some(0)
                };
                [u32_le(dib, 40), u32_le(dib, 44), u32_le(dib, 48), alpha]
            } else {
                let n = if compression == BI_ALPHABITFIELDS {
                    4
                } else {
                    3
                };
                masks_after = n * 4;
                let at = |i: usize| {
                    if i < n {
                        u32_le(b, header_end + i * 4)
                    } else {
                        Some(0)
                    }
                };
                [at(0), at(1), at(2), at(3)]
            };
            let [Some(r), Some(g), Some(bl), Some(a)] = masks else {
                return Err(truncated_header());
            };
            let masks = [r, g, bl, a];
            if bits == 32 && masks[..3] == BGRA_MASKS[..3] && (a == 0 || a == BGRA_MASKS[3]) {
                Encoding::Plain(Plain::Bgra32 { alpha: a != 0 })
            } else {
                Encoding::Plain(Plain::Masks(masks))
            }
        }
        (BI_JPEG | BI_PNG, _) => {
            return Err(Error::unsupported(
                "BMP with embedded JPEG or PNG data is not supported",
            ));
        }
        (BI_RLE8 | BI_RLE4 | BI_BITFIELDS | BI_ALPHABITFIELDS, 1 | 4 | 8 | 16 | 24 | 32) => {
            return Err(Error::decode(format!(
                "BMP compression {compression} does not fit {bits} bits per pixel"
            )));
        }
        (BI_RGB | BI_RLE8 | BI_RLE4 | BI_BITFIELDS | BI_ALPHABITFIELDS, _) => {
            return Err(Error::unsupported(format!(
                "unsupported BMP bit depth {bits}"
            )));
        }
        _ => {
            return Err(Error::unsupported(format!(
                "unsupported BMP compression {compression}"
            )));
        }
    };
    Ok((encoding, masks_after))
}

/// `start` からパレットを RGB の順で読む。宣言された色の数のうち、画素の位置 (ファイルの
/// 外ならファイルの終わり) までにある色だけを読み、1 色も無ければ誤りにする。
fn palette(
    b: &[u8],
    dib: &[u8],
    bits: u16,
    start: usize,
    data_offset: usize,
) -> Result<Vec<[u8; 3]>> {
    // BITMAPCOREHEADER の色は 3 バイトで、色の数の欄が無い
    let core = dib.len() == 12;
    let entry = if core { 3 } else { 4 };
    let max = 1usize << bits;
    let declared = if core {
        max
    } else {
        match u32_le(dib, 32).ok_or_else(truncated_header)? as usize {
            0 => max,
            n => n.min(max),
        }
    };
    // パレットは画素のデータより前にある
    let end = data_offset.min(b.len());
    let count = declared.min(end.saturating_sub(start) / entry);
    if count == 0 {
        return Err(Error::decode("BMP palette is missing"));
    }
    Ok((0..count)
        .map(|i| {
            let p = start + i * entry;
            [b[p + 2], b[p + 1], b[p]]
        })
        .collect())
}

/// V5 ヘッダに埋め込まれた ICC プロファイルの範囲。位置は V5 ヘッダの先頭から数える。
/// 埋め込みでない色空間、空、ファイルの範囲外なら無視して `None`。
fn embedded_icc(dib: &[u8], file_len: usize) -> Option<(usize, usize)> {
    if dib.len() != 124 || u32_le(dib, 56) != Some(PROFILE_EMBEDDED) {
        return None;
    }
    let offset = u32_le(dib, 112).unwrap_or(0) as usize;
    let len = u32_le(dib, 116).unwrap_or(0) as usize;
    let start = FILE_HEADER.saturating_add(offset);
    let end = start.saturating_add(len);
    (len > 0 && end <= file_len).then_some((start, end))
}

/// ヘッダから分かる並び。BI_RGB の 32 ビットだけ画素の走査が要る。
fn header_layout(h: &Header) -> Option<Layout> {
    match h.encoding {
        Encoding::Plain(Plain::Bgrx32) => None,
        Encoding::Plain(Plain::Bgra32 { alpha: true }) => Some(Layout::Rgba),
        Encoding::Plain(Plain::Masks(m)) if m[3] != 0 => Some(Layout::Rgba),
        _ => Some(Layout::Rgb),
    }
}

/// 32 ビットでは行末の詰め物がない。画素の後の ICC などと、端数のバイトは走査しない。
fn bgrx_len(h: &Header, available: usize) -> usize {
    let pixels = u64::from(h.width) * u64::from(h.height);
    pixels.min((available / 4) as u64) as usize * 4
}

fn bgrx_has_alpha(data: &[u8]) -> bool {
    data.as_chunks::<4>().0.iter().any(|p| p[3] != 0)
}

fn pixel_layout(h: &Header, data: &[u8]) -> Layout {
    header_layout(h).unwrap_or_else(|| {
        if bgrx_has_alpha(&data[..bgrx_len(h, data.len())]) {
            Layout::Rgba
        } else {
            Layout::Rgb
        }
    })
}

/// ヘッダを読む。BI_RGB の 32 ビットは、並びを決めるために画素の 4 バイト目も走査する。
pub(crate) fn probe(b: &[u8]) -> Result<ImageInfo> {
    let h = parse_header(b, b.len())?;
    let data = b.get(h.data_offset..).unwrap_or(&[]);
    Ok(info(&h, pixel_layout(&h, data)))
}

fn info(h: &Header, layout: Layout) -> ImageInfo {
    ImageInfo {
        width: h.width,
        height: h.height,
        format: FileFormat::Bmp,
        sample: SampleType::U8,
        layout,
        orientation: 1,
        has_icc: h.icc.is_some(),
    }
}

/// 形式を判定した直後から読む。ICC はヘッダの位置と長さを実際のファイル長と照合する。
pub(crate) fn probe_reader(
    reader: &mut (impl Read + Seek),
    prefix: &[u8; SIGNATURE_LEN],
    file_len: usize,
) -> Result<ImageInfo> {
    let size = u32_le(prefix, FILE_HEADER).ok_or_else(truncated_header)? as usize;
    let end = FILE_HEADER + size;
    if file_len < end {
        return Err(truncated_header());
    }
    // 最大の V5 ヘッダとパレットの先頭 1 色。外付けのマスクは 40 バイトのヘッダだけ。
    let mut bytes = [0; FILE_HEADER + 124 + 4];
    bytes[..SIGNATURE_LEN].copy_from_slice(prefix);
    reader.read_exact(&mut bytes[SIGNATURE_LEN..end])?;
    let geo = geometry(&bytes[FILE_HEADER..end])?;
    let extra = match (size, geo.bits, geo.compression) {
        (40, 16 | 32, BI_BITFIELDS) => 12,
        (40, 16 | 32, BI_ALPHABITFIELDS) => 16,
        // 並びはパレットの色によらない。1 色でもあれば probe は受け付ける。
        (12, 1 | 4 | 8, _) => 3,
        (_, 1 | 4 | 8, _) => 4,
        _ => 0,
    };
    let len = (end + extra).min(file_len);
    reader.read_exact(&mut bytes[end..len])?;
    let h = parse_header(&bytes[..len], file_len)?;
    let layout = match header_layout(&h) {
        Some(layout) => layout,
        None => bgrx_layout(reader, &h, file_len)?,
    };
    Ok(info(&h, layout))
}

fn bgrx_layout(reader: &mut (impl Read + Seek), h: &Header, file_len: usize) -> Result<Layout> {
    let mut left = bgrx_len(h, file_len.saturating_sub(h.data_offset));
    if left == 0 {
        return Ok(Layout::Rgb);
    }
    reader.seek(SeekFrom::Start(h.data_offset as u64))?;
    let mut block = [0; 16 * 1024];
    while left != 0 {
        let n = left.min(block.len());
        reader.read_exact(&mut block[..n])?;
        if bgrx_has_alpha(&block[..n]) {
            return Ok(Layout::Rgba);
        }
        left -= n;
    }
    Ok(Layout::Rgb)
}

/// 読み込む。
pub(crate) fn decode(b: &[u8], opts: &DecodeOptions) -> Result<(Image, u8)> {
    let h = parse_header(b, b.len())?;
    check_limits(h.width, h.height, opts)?;
    let data = b
        .get(h.data_offset..)
        .ok_or_else(|| Error::decode("BMP pixel data is missing"))?;
    let image = match h.encoding {
        Encoding::Plain(plain) => decode_plain(&h, plain, data)?,
        Encoding::Rle8 => decode_rle(&h, data, false)?,
        Encoding::Rle4 => decode_rle(&h, data, true)?,
    };
    let icc = h.icc.map(|(start, end)| Arc::from(&b[start..end]));
    Ok((image.with_icc_profile(icc), 1))
}

/// パレットを 256 色に広げる。範囲外の番号は 0 番の色にする。
fn palette_lut(palette: &[[u8; 3]]) -> [[u8; 3]; 256] {
    let mut lut = [palette[0]; 256];
    for (dst, src) in lut.iter_mut().zip(palette) {
        *dst = *src;
    }
    lut
}

/// ビットマスクから 1 チャネルを 8 ビットで取り出す。
#[derive(Clone, Copy)]
struct Channel {
    mask: u32,
    shift: u32,
    max: u64,
}

impl Channel {
    fn new(mask: u32) -> Channel {
        let shift = if mask == 0 { 0 } else { mask.trailing_zeros() };
        Channel {
            mask,
            shift,
            max: (mask >> shift) as u64,
        }
    }

    fn get(self, px: u32) -> u8 {
        if self.max == 0 {
            return 0;
        }
        let v = ((px & self.mask) >> self.shift) as u64;
        ((v * 255 + self.max / 2) / self.max) as u8
    }
}

/// 圧縮していない画素を読む。画素のデータの長さを、バッファを確保する前に確かめる。
fn decode_plain(h: &Header, plain: Plain, data: &[u8]) -> Result<Image> {
    let stride = row_stride(h.width, h.bits);
    let row_len = (h.width as u64 * h.bits as u64).div_ceil(8);
    // 最後の行は 4 バイト境界の詰め物が無くてもよい
    let need = stride
        .checked_mul(h.height as u64 - 1)
        .and_then(|v| v.checked_add(row_len))
        .unwrap_or(u64::MAX);
    if need > data.len() as u64 {
        return Err(Error::decode(format!(
            "BMP pixel data is truncated ({} of {need} bytes)",
            data.len()
        )));
    }
    let (stride, row_len) = (stride as usize, row_len as usize);
    let layout = pixel_layout(h, data);
    let mut buf = ImageBuf::new(h.width, h.height, PixelFormat::new(SampleType::U8, layout))?;
    // ファイルの行の順に、画素のデータの行と、それを置く画像の行の番号
    let height = h.height as usize;
    let rows = (0..height).map(|r| {
        let y = if h.top_down { r } else { height - 1 - r };
        (&data[r * stride..r * stride + row_len], y as u32)
    });
    // 行ごとの展開に要る表は、符号化を決めたところで 1 度だけ作る
    match plain {
        Plain::Indexed => {
            let lut = palette_lut(&h.palette);
            for (src, y) in rows {
                unpack_indexed(src, buf.row_mut(y), h.bits as usize, &lut);
            }
        }
        Plain::Bgr24 => {
            for (src, y) in rows {
                unpack_bgr24(src, buf.row_mut(y));
            }
        }
        Plain::Bgrx32 | Plain::Bgra32 { .. } => {
            let alpha = layout == Layout::Rgba;
            for (src, y) in rows {
                unpack_bgr32(src, buf.row_mut(y), alpha);
            }
        }
        Plain::Masks(masks) => {
            let channels = masks.map(Channel::new);
            let (bytes, n) = (h.bits as usize / 8, layout.channels());
            for (src, y) in rows {
                unpack_masks(src, buf.row_mut(y), bytes, channels, n);
            }
        }
    }
    Ok(buf.into_image())
}

/// パレットの番号 (1/4/8 ビット) の 1 行を、`lut` で RGB にする。
fn unpack_indexed(src: &[u8], dst: &mut [u8], bits: usize, lut: &[[u8; 3]; 256]) {
    let per_byte = 8 / bits;
    let mask = (1u16 << bits) as usize - 1;
    for (x, d) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let byte = src[x / per_byte] as usize;
        let shift = 8 - bits * (x % per_byte + 1);
        *d = lut[(byte >> shift) & mask];
    }
}

/// 24 ビットの BGR の 1 行を RGB にする。
fn unpack_bgr24(src: &[u8], dst: &mut [u8]) {
    let src = src.as_chunks::<3>().0;
    for (d, &[b, g, r]) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src) {
        *d = [r, g, b];
    }
}

/// 32 ビットの BGRX / BGRA の 1 行を、`alpha` なら RGBA、そうでなければ RGB にする。
fn unpack_bgr32(src: &[u8], dst: &mut [u8], alpha: bool) {
    let src = src.as_chunks::<4>().0;
    if alpha {
        for (d, &[b, g, r, a]) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
            *d = [r, g, b, a];
        }
    } else {
        for (d, &[b, g, r, _]) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src) {
            *d = [r, g, b];
        }
    }
}

/// 1 画素 `bytes` バイト (16/32 ビット) のビットマスクの 1 行を、`channels` (R、G、B、A) の
/// 先頭 `n` 個のチャネルにする。
fn unpack_masks(src: &[u8], dst: &mut [u8], bytes: usize, channels: [Channel; 4], n: usize) {
    for (d, s) in dst.chunks_exact_mut(n).zip(src.chunks_exact(bytes)) {
        let px = if bytes == 2 {
            u16::from_le_bytes([s[0], s[1]]) as u32
        } else {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        };
        for (o, c) in d.iter_mut().zip(channels) {
            *o = c.get(px);
        }
    }
}

/// RLE8 / RLE4 で書かれない画素を塗る先。範囲外の画素は捨てる。
struct RleCanvas {
    buf: ImageBuf,
    lut: [[u8; 3]; 256],
    width: usize,
    height: usize,
    top_down: bool,
}

impl RleCanvas {
    /// ファイル上の `r` 行目 (下から) の `x` に番号 `index` の色を置く。
    fn put(&mut self, x: usize, r: usize, index: u8) {
        if x < self.width && r < self.height {
            let y = if self.top_down {
                r
            } else {
                self.height - 1 - r
            };
            let color = self.lut[index as usize];
            self.buf.row_mut(y as u32)[x * 3..x * 3 + 3].copy_from_slice(&color);
        }
    }
}

/// RLE8 / RLE4 を読む。書かれない画素はパレットの 0 番の色にする。
fn decode_rle(h: &Header, data: &[u8], four: bool) -> Result<Image> {
    let truncated = || Error::decode("BMP RLE data is truncated");
    let lut = palette_lut(&h.palette);
    let mut buf = ImageBuf::new(
        h.width,
        h.height,
        PixelFormat::new(SampleType::U8, Layout::Rgb),
    )?;
    for px in buf.data_mut().as_chunks_mut::<3>().0 {
        *px = lut[0];
    }
    let mut c = RleCanvas {
        buf,
        lut,
        width: h.width as usize,
        height: h.height as usize,
        top_down: h.top_down,
    };
    let nibble = |byte: u8, i: usize| {
        if i.is_multiple_of(2) {
            byte >> 4
        } else {
            byte & 0x0F
        }
    };
    let (mut x, mut r, mut pos) = (0usize, 0usize, 0usize);
    while r < c.height {
        let (Some(&count), Some(&value)) = (data.get(pos), data.get(pos + 1)) else {
            // 最後の行を埋め終えていれば、終わりの印が無くてもよい
            if r + 1 == c.height && x >= c.width {
                break;
            }
            return Err(truncated());
        };
        pos += 2;
        if count > 0 {
            // 同じ番号 (RLE4 は 2 つの番号を交互に) の連続
            for i in 0..count as usize {
                let index = if four { nibble(value, i) } else { value };
                c.put(x, r, index);
                x += 1;
            }
            continue;
        }
        match value {
            // 行の終わり
            0 => {
                x = 0;
                r += 1;
            }
            // 画像の終わり
            1 => break,
            // 位置を飛ばす
            2 => {
                let (Some(&dx), Some(&dy)) = (data.get(pos), data.get(pos + 1)) else {
                    return Err(truncated());
                };
                pos += 2;
                x += dx as usize;
                r += dy as usize;
            }
            // そのままの番号の並び。2 バイト境界まで詰める
            n => {
                let n = n as usize;
                let len = if four { n.div_ceil(2) } else { n };
                let literal = data.get(pos..pos + len).ok_or_else(truncated)?;
                for i in 0..n {
                    let index = if four {
                        nibble(literal[i / 2], i)
                    } else {
                        literal[i]
                    };
                    c.put(x, r, index);
                    x += 1;
                }
                pos += len + (len & 1);
            }
        }
    }
    Ok(c.buf.into_image())
}

/// 書き出す。
pub(crate) fn encode(img: &Image, _opts: &EncodeOptions) -> Result<Vec<u8>> {
    let bmp = prepare(img)?;
    let mut bytes = Vec::with_capacity(bmp.file_size());
    bmp.write_to(&mut bytes)?;
    Ok(bytes)
}

pub(super) struct Encoder<'a> {
    img: &'a Image,
    order: Vec<usize>,
    stride: usize,
    header: OutHeader,
}

/// 保存先を開く前に、画素の型と各ヘッダ欄に書く大きさを検査する。
pub(super) fn prepare(img: &Image) -> Result<Encoder<'_>> {
    convert::require_u8(img, "BMP")?;
    // 幅と高さは符号つき 32 ビットの欄に書く
    convert::check_max_side(img, "BMP", i32::MAX as u32)?;
    let (width, height) = (img.width(), img.height());
    let layout = img.layout();
    // 出力の B、G、R (、A) に置く入力のチャネル
    let (bits, order): (u16, Vec<usize>) = match (layout.rgb_indices(), layout.alpha_index()) {
        (None, None) => (8, vec![0]),
        (None, Some(a)) => (32, vec![0, 0, 0, a]),
        (Some([r, g, b]), None) => (24, vec![b, g, r]),
        (Some([r, g, b]), Some(a)) => (32, vec![b, g, r, a]),
    };
    let icc = img.icc_profile();
    let header_size: u32 = if icc.is_some() {
        124
    } else if bits == 32 {
        108
    } else {
        40
    };
    let palette_len: u64 = if bits == 8 { 256 * 4 } else { 0 };
    let stride = row_stride(width, bits);
    let image_size = stride * height as u64;
    let data_offset = FILE_HEADER as u64 + header_size as u64 + palette_len;
    let icc_len = icc.map(|p| p.len() as u64);
    let file_size = data_offset + image_size + icc_len.unwrap_or(0);
    if file_size > u32::MAX as u64 {
        return Err(Error::encode(format!(
            "BMP file of {file_size} bytes would exceed 4 GiB"
        )));
    }

    Ok(Encoder {
        img,
        order,
        stride: stride as usize,
        header: OutHeader {
            width,
            height,
            bits,
            header_size,
            image_size,
            data_offset,
            icc_len,
            file_size,
        },
    })
}

impl Encoder<'_> {
    pub(super) fn file_size(&self) -> usize {
        self.header.file_size as usize
    }

    /// ヘッダとパレットを書いた領域を行の並べ替えにも使う。行末の詰め物は 0 のまま。
    pub(super) fn write_to(&self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        let offset = self.header.data_offset as usize;
        let mut row = Vec::with_capacity(self.stride.max(offset));
        write_header(&mut row, &self.header);
        debug_assert_eq!(row.len(), offset);
        out.write_all(&row)?;
        row.clear();
        row.resize(self.stride, 0);
        let img = self.img;
        let alpha = convert::premultiplied_alpha(img);
        let row_len = img.width() as usize * self.order.len();
        for y in (0..img.height()).rev() {
            convert::map_row(
                img.row(y),
                img.channels(),
                &self.order,
                alpha,
                &mut row[..row_len],
            );
            out.write_all(&row)?;
        }
        if let Some(icc) = img.icc_profile() {
            out.write_all(icc)?;
        }
        Ok(())
    }
}

/// 書き出すヘッダの値。
struct OutHeader {
    width: u32,
    height: u32,
    /// 1 画素のビット数 (8、24、32)。
    bits: u16,
    /// DIB ヘッダの大きさ (40、108、124)。
    header_size: u32,
    /// 画素のデータの大きさ (行の詰め物を含む)。
    image_size: u64,
    /// 画素のデータの位置 (ファイルの先頭から)。
    data_offset: u64,
    /// 画素のデータの後ろに埋め込む ICC プロファイルの大きさ。
    icc_len: Option<u64>,
    /// ファイル全体の大きさ。
    file_size: u64,
}

/// ファイルヘッダと DIB ヘッダを書き、8 ビットならグレーのパレットを続ける。
fn write_header(out: &mut Vec<u8>, h: &OutHeader) {
    // BITMAPFILEHEADER
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(h.file_size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&(h.data_offset as u32).to_le_bytes());
    // BITMAPINFOHEADER の部分。高さを正にして下の行から並べる
    out.extend_from_slice(&h.header_size.to_le_bytes());
    out.extend_from_slice(&(h.width as i32).to_le_bytes());
    out.extend_from_slice(&(h.height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&h.bits.to_le_bytes());
    let compression = if h.bits == 32 { BI_BITFIELDS } else { BI_RGB };
    out.extend_from_slice(&compression.to_le_bytes());
    out.extend_from_slice(&(h.image_size as u32).to_le_bytes());
    // 解像度は指定しない
    out.extend_from_slice(&[0; 8]);
    let colors: u32 = if h.bits == 8 { 256 } else { 0 };
    out.extend_from_slice(&colors.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    if h.header_size >= 108 {
        // V4: マスク、色空間、端点と γ (使わない)
        let masks = if h.bits == 32 { BGRA_MASKS } else { [0; 4] };
        for m in masks {
            out.extend_from_slice(&m.to_le_bytes());
        }
        let cs_type = if h.icc_len.is_some() {
            PROFILE_EMBEDDED
        } else {
            LCS_SRGB
        };
        out.extend_from_slice(&cs_type.to_le_bytes());
        out.extend_from_slice(&[0; 48]);
    }
    if h.header_size == 124 {
        // V5: プロファイルは画素のデータの後ろに置き、位置は V5 ヘッダの先頭から数える
        out.extend_from_slice(&LCS_GM_IMAGES.to_le_bytes());
        let profile_offset = h.data_offset + h.image_size - FILE_HEADER as u64;
        out.extend_from_slice(&(profile_offset as u32).to_le_bytes());
        out.extend_from_slice(&(h.icc_len.unwrap_or(0) as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    if h.bits == 8 {
        for i in 0..=255u8 {
            out.extend_from_slice(&[i, i, i, 0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use miwake_core::ErrorKind;

    use super::*;

    fn rgb_header(width: i32, height: i32, bits: u16) -> Vec<u8> {
        let mut bytes = vec![0; 54];
        bytes[..2].copy_from_slice(b"BM");
        bytes[10..14].copy_from_slice(&54u32.to_le_bytes());
        bytes[14..18].copy_from_slice(&40u32.to_le_bytes());
        bytes[18..22].copy_from_slice(&width.to_le_bytes());
        bytes[22..26].copy_from_slice(&height.to_le_bytes());
        bytes[26..28].copy_from_slice(&1u16.to_le_bytes());
        bytes[28..30].copy_from_slice(&bits.to_le_bytes());
        bytes
    }

    #[test]
    fn regular_rgb_probe_reads_only_the_header() {
        // 読める範囲はヘッダだけ。画素を読もうとすると EOF になる。
        for (w, h) in [(4, 1), (1920, 1080), (7680, 4320)] {
            let mut reader = Cursor::new(rgb_header(w, h, 24));
            let len = 54 + (w * h * 3) as usize;
            let info = crate::probe_regular(&mut reader, len).unwrap();
            assert_eq!((info.width, info.height), (w as u32, h as u32));
            assert_eq!(reader.position(), 54);
        }
    }

    #[test]
    fn regular_bgrx_probe_stops_at_alpha_or_pixel_end() {
        let mut bytes = rgb_header(8192, -1, 32);
        let end = bytes.len() + 8192 * 4;
        bytes.resize(end, 0);
        bytes.extend_from_slice(&[255; 4]);
        for (alpha, expected) in [
            (None, Layout::Rgb),
            (Some(end - 1), Layout::Rgba),
            (Some(57), Layout::Rgba),
        ] {
            if let Some(i) = alpha {
                bytes[i] = 1;
            }
            let mut reader = Cursor::new(&bytes);
            let info = crate::probe_regular(&mut reader, bytes.len()).unwrap();
            assert_eq!(info.layout, expected);
            assert_eq!(info.layout, probe(&bytes).unwrap().layout);
            if alpha == Some(57) {
                assert!(reader.position() < end as u64);
            } else {
                assert_eq!(reader.position(), end as u64);
            }
        }
    }

    /// decode と probe が同じ診断で失敗することを確かめ、その種類と文を返す。
    fn first_error(b: &[u8]) -> (ErrorKind, String) {
        let d = decode(b, &DecodeOptions::default()).expect_err("decode should fail");
        let p = probe(b).expect_err("probe should fail");
        assert_eq!((d.kind(), d.to_string()), (p.kind(), p.to_string()));
        (d.kind(), d.to_string())
    }

    #[test]
    fn signature_size_and_truncation_are_told_apart() {
        // 署名、画素の位置 (10 バイト目、0)、DIB の大きさ (14 バイト目) を並べ、`len` バイトに
        // 切り詰めるか 0 で伸ばす
        let file = |signature: &[u8; 2], size: u32, len: usize| {
            let mut v = signature.to_vec();
            v.resize(FILE_HEADER, 0);
            v.extend_from_slice(&size.to_le_bytes());
            v.resize(len, 0);
            v
        };
        let not_bmp = (ErrorKind::Decode, "not a BMP file".to_string());
        let truncated = (ErrorKind::Decode, "BMP header is truncated".to_string());
        // BM でなければ、短さや大きさより先にそれを報告する
        assert_eq!(first_error(b""), not_bmp);
        assert_eq!(first_error(&file(b"MB", 41, 18)), not_bmp);
        // 画素の位置か DIB の大きさの欄が欠けている
        assert_eq!(first_error(b"BM"), truncated);
        assert_eq!(first_error(&file(b"BM", 40, 17)), truncated);
        // 未知の大きさは、DIB ヘッダが欠けていても大きさを報告する
        for size in [0, 16, 41, 128] {
            assert_eq!(
                first_error(&file(b"BM", size, 18)),
                (
                    ErrorKind::UnsupportedFormat,
                    format!("unsupported BMP header size {size}")
                )
            );
        }
        // 既知の大きさで、DIB ヘッダが欠けている
        for size in [12, 40, 52, 56, 64, 108, 124] {
            let len = FILE_HEADER + size as usize - 1;
            assert_eq!(first_error(&file(b"BM", size, len)), truncated, "{size}");
        }
        // 形式の判定が BMP とするのは、BM で既知の大きさを読めるものだけ
        assert_eq!(
            FileFormat::detect(&file(b"BM", 40, 18)),
            Some(FileFormat::Bmp)
        );
        for bytes in [
            file(b"BM", 40, 17),
            file(b"BM", 41, 18),
            file(b"MB", 40, 18),
        ] {
            assert_eq!(FileFormat::detect(&bytes), None, "{bytes:?}");
        }
    }
}
