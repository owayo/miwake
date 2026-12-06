//! BMP (自前の実装)。
//!
//! 読み: BITMAPCOREHEADER / BITMAPINFOHEADER / V2 / V3 / OS/2 2.x / V4 / V5。1/4/8 ビットのパレット、
//! 16 ビット (555 と BI_BITFIELDS)、24 ビット、32 ビット (BI_RGB と BI_BITFIELDS)、RLE8、RLE4。
//! 書き: Gray は 8 ビットのグレーのパレット、Rgb は 24 ビット、アルファつきは 32 ビットの
//! BITMAPV4HEADER + BI_BITFIELDS。ICC プロファイルがあるときだけ BITMAPV5HEADER で埋め込む。

use std::sync::Arc;

use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, SampleType};

use crate::{DecodeOptions, EncodeOptions, FileFormat, ImageInfo, check_limits, convert};

/// ファイルヘッダ (BITMAPFILEHEADER) の大きさ。DIB ヘッダはこの後ろから始まる。
const FILE_HEADER: usize = 14;

/// 読める DIB ヘッダの大きさ。
pub(crate) const HEADER_SIZES: [u32; 7] = [12, 40, 52, 56, 64, 108, 124];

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

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    let s = b.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn i32_at(b: &[u8], at: usize) -> Option<i32> {
    u32_at(b, at).map(|v| v as i32)
}

/// 1 行のバイト数 (4 バイト境界まで詰め物を含む)。
fn row_stride(width: u32, bits: u16) -> u64 {
    (width as u64 * bits as u64).div_ceil(32) * 4
}

/// ヘッダとパレットを読む。
fn parse_header(b: &[u8]) -> Result<Header> {
    let truncated = || Error::decode("BMP header is truncated");
    if !b.starts_with(b"BM") {
        return Err(Error::decode("not a BMP file"));
    }
    let data_offset = u32_at(b, 10).ok_or_else(truncated)? as usize;
    let size = u32_at(b, FILE_HEADER).ok_or_else(truncated)?;
    if !HEADER_SIZES.contains(&size) {
        return Err(Error::unsupported(format!(
            "unsupported BMP header size {size}"
        )));
    }
    let header_end = FILE_HEADER + size as usize;
    let dib = b.get(FILE_HEADER..header_end).ok_or_else(truncated)?;
    let core = size == 12;
    let (width, height, top_down, bits, compression) = if core {
        // BITMAPCOREHEADER: 幅と高さは符号なし 16 ビット、常に下の行から
        (
            u16_at(dib, 4).ok_or_else(truncated)? as u32,
            u16_at(dib, 6).ok_or_else(truncated)? as u32,
            false,
            u16_at(dib, 10).ok_or_else(truncated)?,
            BI_RGB,
        )
    } else {
        let width = i32_at(dib, 4).ok_or_else(truncated)?;
        let height = i32_at(dib, 8).ok_or_else(truncated)?;
        if width < 0 {
            return Err(Error::decode(format!("BMP width {width} is negative")));
        }
        (
            width as u32,
            height.unsigned_abs(),
            height < 0,
            u16_at(dib, 14).ok_or_else(truncated)?,
            u32_at(dib, 16).ok_or_else(truncated)?,
        )
    };
    if width == 0 || height == 0 {
        return Err(Error::decode(format!(
            "BMP has no pixels ({width}x{height})"
        )));
    }
    // OS/2 2.x の 3 と 4 は Windows と意味が違う (ハフマン符号と RLE24)
    if size == 64 && compression >= BI_BITFIELDS {
        return Err(Error::unsupported(format!(
            "unsupported OS/2 BMP compression {compression}"
        )));
    }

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
            let masks = if size >= 52 {
                let alpha = if size >= 56 { u32_at(dib, 52) } else { Some(0) };
                [u32_at(dib, 40), u32_at(dib, 44), u32_at(dib, 48), alpha]
            } else {
                let n = if compression == BI_ALPHABITFIELDS {
                    4
                } else {
                    3
                };
                masks_after = n * 4;
                let at = |i: usize| {
                    if i < n {
                        u32_at(b, header_end + i * 4)
                    } else {
                        Some(0)
                    }
                };
                [at(0), at(1), at(2), at(3)]
            };
            let [Some(r), Some(g), Some(bl), Some(a)] = masks else {
                return Err(truncated());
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
        let entry = if core { 3 } else { 4 };
        let max = 1usize << bits;
        let declared = if core {
            max
        } else {
            match u32_at(dib, 32).ok_or_else(truncated)? as usize {
                0 => max,
                n => n.min(max),
            }
        };
        // パレットは画素のデータより前にある
        let end = data_offset.min(b.len());
        let count = declared.min(end.saturating_sub(palette_start) / entry);
        if count == 0 {
            return Err(Error::decode("BMP palette is missing"));
        }
        (0..count)
            .map(|i| {
                let p = palette_start + i * entry;
                [b[p + 2], b[p + 1], b[p]]
            })
            .collect()
    } else {
        Vec::new()
    };

    // V5 の埋め込みの ICC プロファイル。位置は V5 ヘッダの先頭から数える。範囲外なら無視する
    let icc = if size == 124 && u32_at(dib, 56) == Some(PROFILE_EMBEDDED) {
        let offset = u32_at(dib, 112).unwrap_or(0) as usize;
        let len = u32_at(dib, 116).unwrap_or(0) as usize;
        let start = FILE_HEADER.saturating_add(offset);
        let end = start.saturating_add(len);
        (len > 0 && end <= b.len()).then_some((start, end))
    } else {
        None
    };

    Ok(Header {
        width,
        height,
        top_down,
        bits,
        encoding,
        palette,
        data_offset,
        icc,
    })
}

/// 読み込んだときのチャネルの並び。`data` は画素のデータ (BI_RGB の 32 ビットはアルファを走査する)。
fn pixel_layout(h: &Header, data: &[u8]) -> Layout {
    match h.encoding {
        Encoding::Plain(Plain::Bgrx32) => {
            if bgrx_has_alpha(h, data) {
                Layout::Rgba
            } else {
                Layout::Rgb
            }
        }
        Encoding::Plain(Plain::Bgra32 { alpha: true }) => Layout::Rgba,
        Encoding::Plain(Plain::Masks(m)) if m[3] != 0 => Layout::Rgba,
        _ => Layout::Rgb,
    }
}

/// BI_RGB の 32 ビットで、4 バイト目に 0 でない値があるかどうか。データにある行だけを見る。
fn bgrx_has_alpha(h: &Header, data: &[u8]) -> bool {
    let stride = row_stride(h.width, 32);
    let row_len = h.width as u64 * 4;
    let mut start = 0u64;
    for _ in 0..h.height {
        if start >= data.len() as u64 {
            break;
        }
        let end = (start + row_len).min(data.len() as u64);
        let row = &data[start as usize..end as usize];
        if row.as_chunks::<4>().0.iter().any(|p| p[3] != 0) {
            return true;
        }
        start += stride;
    }
    false
}

/// ヘッダを読む。BI_RGB の 32 ビットは、並びを決めるために画素の 4 バイト目も走査する。
pub(crate) fn probe(b: &[u8]) -> Result<ImageInfo> {
    let h = parse_header(b)?;
    let data = b.get(h.data_offset..).unwrap_or(&[]);
    Ok(ImageInfo {
        width: h.width,
        height: h.height,
        format: FileFormat::Bmp,
        sample: SampleType::U8,
        layout: pixel_layout(&h, data),
        orientation: 1,
        has_icc: h.icc.is_some(),
    })
}

/// 読み込む。
pub(crate) fn decode(b: &[u8], opts: &DecodeOptions) -> Result<(Image, u8)> {
    let h = parse_header(b)?;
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
    let lut = if plain == Plain::Indexed {
        palette_lut(&h.palette)
    } else {
        [[0; 3]; 256]
    };
    let channels = match plain {
        Plain::Masks(m) => m.map(Channel::new),
        _ => [Channel::new(0); 4],
    };
    let rows = h.height as usize;
    for r in 0..rows {
        let src = &data[r * stride..r * stride + row_len];
        let y = if h.top_down { r } else { rows - 1 - r };
        let dst = buf.row_mut(y as u32);
        match plain {
            Plain::Indexed => {
                let bits = h.bits as usize;
                let per_byte = 8 / bits;
                let mask = (1u16 << bits) as usize - 1;
                for (x, d) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let byte = src[x / per_byte] as usize;
                    let shift = 8 - bits * (x % per_byte + 1);
                    *d = lut[(byte >> shift) & mask];
                }
            }
            Plain::Bgr24 => {
                let src = src.as_chunks::<3>().0;
                for (d, &[b, g, r]) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src) {
                    *d = [r, g, b];
                }
            }
            Plain::Bgrx32 | Plain::Bgra32 { .. } => {
                let src = src.as_chunks::<4>().0;
                if layout == Layout::Rgba {
                    for (d, &[b, g, r, a]) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                        *d = [r, g, b, a];
                    }
                } else {
                    for (d, &[b, g, r, _]) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src) {
                        *d = [r, g, b];
                    }
                }
            }
            Plain::Masks(_) => {
                let n = layout.channels();
                let bytes = h.bits as usize / 8;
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
        }
    }
    Ok(buf.into_image())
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
    if img.sample_type() != SampleType::U8 {
        return Err(Error::unsupported(format!(
            "BMP can only store u8 samples (got {}); convert with depth() first",
            img.sample_type().name()
        )));
    }
    let (width, height) = (img.width(), img.height());
    if width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(Error::encode(format!(
            "BMP is limited to {}x{} pixels (got {width}x{height})",
            i32::MAX,
            i32::MAX
        )));
    }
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
    let icc_len = icc.map_or(0, |p| p.len() as u64);
    let file_size = data_offset + image_size + icc_len;
    if file_size > u32::MAX as u64 {
        return Err(Error::encode(format!(
            "BMP file of {file_size} bytes would exceed 4 GiB"
        )));
    }

    let mut out = Vec::with_capacity(file_size as usize);
    // BITMAPFILEHEADER
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&(data_offset as u32).to_le_bytes());
    // BITMAPINFOHEADER の部分。高さを正にして下の行から並べる
    out.extend_from_slice(&header_size.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    let compression = if bits == 32 { BI_BITFIELDS } else { BI_RGB };
    out.extend_from_slice(&compression.to_le_bytes());
    out.extend_from_slice(&(image_size as u32).to_le_bytes());
    // 解像度は指定しない
    out.extend_from_slice(&[0; 8]);
    let colors: u32 = if bits == 8 { 256 } else { 0 };
    out.extend_from_slice(&colors.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    if header_size >= 108 {
        // V4: マスク、色空間、端点と γ (使わない)
        let masks = if bits == 32 { BGRA_MASKS } else { [0; 4] };
        for m in masks {
            out.extend_from_slice(&m.to_le_bytes());
        }
        let cs_type = if icc.is_some() {
            PROFILE_EMBEDDED
        } else {
            LCS_SRGB
        };
        out.extend_from_slice(&cs_type.to_le_bytes());
        out.extend_from_slice(&[0; 48]);
    }
    if header_size == 124 {
        // V5: プロファイルは画素のデータの後ろに置き、位置は V5 ヘッダの先頭から数える
        out.extend_from_slice(&LCS_GM_IMAGES.to_le_bytes());
        let profile_offset = data_offset + image_size - FILE_HEADER as u64;
        out.extend_from_slice(&(profile_offset as u32).to_le_bytes());
        out.extend_from_slice(&(icc_len as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    if bits == 8 {
        for i in 0..=255u8 {
            out.extend_from_slice(&[i, i, i, 0]);
        }
    }
    debug_assert_eq!(out.len() as u64, data_offset);

    let alpha = convert::premultiplied_alpha(img);
    let row_len = width as usize * order.len();
    let mut row = vec![0u8; stride as usize];
    for y in (0..height).rev() {
        convert::map_row(
            img.row(y),
            img.channels(),
            &order,
            alpha,
            &mut row[..row_len],
        );
        out.extend_from_slice(&row);
    }
    if let Some(icc) = icc {
        out.extend_from_slice(icc);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use miwake_core::ErrorKind;

    use super::*;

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
