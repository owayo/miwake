//! WebP (image-webp)。

use std::io::{Cursor, ErrorKind};
use std::sync::Arc;

use image_webp::{ColorType, DecodingError, WebPDecoder, WebPEncoder};
use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, SampleType};

use crate::{DecodeOptions, EncodeOptions, FileFormat, ImageInfo, check_limits, convert, exif};

/// 書き出せる幅と高さの最大 (VP8L は 14 ビット)。
const MAX_SIDE: u32 = 16384;

/// image-webp の復号器を作る。メタデータの読み込みは入力の長さまでに抑える。
fn open(bytes: &[u8]) -> Result<WebPDecoder<Cursor<&[u8]>>> {
    let mut d = WebPDecoder::new(Cursor::new(bytes)).map_err(decode_error)?;
    // 既定は無制限で、ICCP や EXIF のチャンクの名乗る長さをそのまま確保してしまう
    d.set_memory_limit(bytes.len());
    Ok(d)
}

/// ヘッダを読む。
pub(crate) fn probe(bytes: &[u8]) -> Result<ImageInfo> {
    let mut d = open(bytes)?;
    let (width, height) = d.dimensions();
    Ok(ImageInfo {
        width,
        height,
        format: FileFormat::WebP,
        sample: SampleType::U8,
        layout: if d.has_alpha() {
            Layout::Rgba
        } else {
            Layout::Rgb
        },
        orientation: read_orientation(&mut d),
        has_icc: matches!(d.icc_profile(), Ok(Some(_))),
    })
}

/// 読み込む。アニメーションは最初のフレームを返す。
pub(crate) fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<(Image, u8)> {
    let canvas = check_structure(bytes)?;
    let mut d = open(bytes)?;
    let (width, height) = d.dimensions();
    if (width, height) != canvas {
        return Err(Error::decode("WebP dimensions are inconsistent"));
    }
    check_limits(width, height, opts)?;
    // image-webp はアニメーションのキャンバス (幅 × 高さ × 4 バイト) を u32 で数える
    if d.is_animated() && width as u64 * height as u64 * 4 > u32::MAX as u64 {
        return Err(Error::LimitExceeded(format!(
            "animated WebP canvas of {width}x{height} is too large for the decoder"
        )));
    }
    let layout = if d.has_alpha() {
        Layout::Rgba
    } else {
        Layout::Rgb
    };
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::U8, layout))?;
    if d.output_buffer_size() != Some(buf.data().len()) {
        return Err(Error::internal("WebP output buffer size mismatch"));
    }
    d.read_image(buf.data_mut()).map_err(decode_error)?;
    let icc = d.icc_profile().ok().flatten().map(Arc::from);
    let orientation = read_orientation(&mut d);
    Ok((buf.into_image().with_icc_profile(icc), orientation))
}

/// EXIF のチャンクから Orientation を読む。無いときや読めないときは 1。
fn read_orientation(d: &mut WebPDecoder<Cursor<&[u8]>>) -> u8 {
    match d.exif_metadata() {
        Ok(Some(e)) => exif::orientation(&e),
        _ => 1,
    }
}

/// RIFF のチャンクの並びを確かめ、キャンバスの大きさを返す。
///
/// image-webp は、VP8 のビットストリームが名乗る大きさでバッファを確保してから
/// キャンバスとの不一致を調べるので、復号の前に内側のヘッダの大きさを照らし合わせる。
/// RIFF の長さがファイルより長ければ、途中で切れたものとする。
fn check_structure(bytes: &[u8]) -> Result<(u32, u32)> {
    let riff_size = u32_le(bytes, 4).ok_or_else(|| Error::decode("WebP is truncated"))? as u64;
    if riff_size + 8 > bytes.len() as u64 {
        return Err(Error::decode("WebP is truncated"));
    }
    if riff_size < 4 {
        return Err(Error::decode("WebP RIFF header is too short"));
    }
    let chunks = read_chunks(&bytes[12..8 + riff_size as usize])?;
    let Some(&(first, data)) = chunks.first() else {
        return Err(Error::decode("WebP has no chunks"));
    };
    match &first {
        b"VP8 " => vp8_size(data),
        b"VP8L" => vp8l_size(data),
        b"VP8X" => {
            if data.len() < 10 {
                return Err(Error::decode("WebP VP8X chunk is too short"));
            }
            let flags = data[0];
            let width = u24_le(&data[4..7]) + 1;
            let height = u24_le(&data[7..10]) + 1;
            if flags & 0x02 != 0 {
                check_first_frame(&chunks, width, height)?;
            } else {
                let Some(&(id, image)) = chunks[1..]
                    .iter()
                    .find(|(id, _)| id == b"VP8 " || id == b"VP8L")
                else {
                    return Err(Error::decode("WebP has no image data"));
                };
                let size = if &id == b"VP8 " {
                    vp8_size(image)?
                } else {
                    vp8l_size(image)?
                };
                if size != (width, height) {
                    return Err(Error::decode(format!(
                        "WebP image data is {}x{}, but the canvas is {width}x{height}",
                        size.0, size.1
                    )));
                }
            }
            Ok((width, height))
        }
        other => Err(Error::decode(format!(
            "unknown WebP chunk {:?}",
            String::from_utf8_lossy(other)
        ))),
    }
}

/// アニメーションの最初のフレーム (ANMF) が、キャンバスに収まり、中の画像と同じ大きさであることを確かめる。
fn check_first_frame(chunks: &[([u8; 4], &[u8])], width: u32, height: u32) -> Result<()> {
    let Some(&(_, frame)) = chunks.iter().find(|(id, _)| id == b"ANMF") else {
        return Err(Error::decode("animated WebP has no frames"));
    };
    if frame.len() < 16 {
        return Err(Error::decode("WebP ANMF chunk is too short"));
    }
    let x = u24_le(&frame[0..3]) * 2;
    let y = u24_le(&frame[3..6]) * 2;
    let fw = u24_le(&frame[6..9]) + 1;
    let fh = u24_le(&frame[9..12]) + 1;
    if x as u64 + fw as u64 > width as u64 || y as u64 + fh as u64 > height as u64 {
        return Err(Error::decode("WebP frame lies outside the canvas"));
    }
    let inner = read_chunks(&frame[16..])?;
    let chunk = |i: usize| inner.get(i).map(|(id, data)| (id, *data));
    let size = match chunk(0) {
        Some((b"VP8 ", data)) => vp8_size(data)?,
        Some((b"VP8L", data)) => vp8l_size(data)?,
        Some((b"ALPH", _)) => match chunk(1) {
            Some((b"VP8 ", data)) => vp8_size(data)?,
            _ => return Err(Error::decode("WebP ALPH chunk is not followed by VP8")),
        },
        _ => return Err(Error::decode("WebP frame has no image data")),
    };
    if size != (fw, fh) {
        return Err(Error::decode(format!(
            "WebP frame data is {}x{}, but the frame is {fw}x{fh}",
            size.0, size.1
        )));
    }
    Ok(())
}

/// チャンクを並べる。奇数長のチャンクの後ろの詰め物は、末尾に限って無くてもよい。
fn read_chunks(mut data: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let mut chunks = Vec::new();
    while !data.is_empty() {
        let (Some(id), Some(size)) = (data.get(0..4), u32_le(data, 4)) else {
            return Err(Error::decode("WebP chunk header is truncated"));
        };
        let id: [u8; 4] = [id[0], id[1], id[2], id[3]];
        let size = size as usize;
        let rest = &data[8..];
        let Some(body) = rest.get(..size) else {
            return Err(Error::decode(format!(
                "WebP chunk {:?} runs past the end of its container",
                String::from_utf8_lossy(&id)
            )));
        };
        chunks.push((id, body));
        let padded = size + (size & 1);
        data = rest.get(padded..).unwrap_or(&[]);
    }
    Ok(chunks)
}

/// VP8 (非可逆) のフレームヘッダの大きさ。
fn vp8_size(data: &[u8]) -> Result<(u32, u32)> {
    if data.len() < 10 {
        return Err(Error::decode("WebP VP8 chunk is too short"));
    }
    if data[0] & 1 != 0 {
        return Err(Error::decode("WebP VP8 data is not a key frame"));
    }
    if data[3..6] != [0x9D, 0x01, 0x2A] {
        return Err(Error::decode("WebP VP8 start code is invalid"));
    }
    let width = u16::from_le_bytes([data[6], data[7]]) & 0x3FFF;
    let height = u16::from_le_bytes([data[8], data[9]]) & 0x3FFF;
    Ok((width as u32, height as u32))
}

/// VP8L (可逆) のヘッダの大きさ。
fn vp8l_size(data: &[u8]) -> Result<(u32, u32)> {
    if data.len() < 5 || data[0] != 0x2F {
        return Err(Error::decode("WebP VP8L header is invalid"));
    }
    let bits = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
    Ok(((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1))
}

/// リトルエンディアンの u32。
fn u32_le(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// リトルエンディアンの 24 ビット。
fn u24_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], 0])
}

/// 書き出す。可逆 (VP8L) だけ。
pub(crate) fn encode(img: &Image, _opts: &EncodeOptions) -> Result<Vec<u8>> {
    if img.sample_type() != SampleType::U8 {
        return Err(Error::unsupported(format!(
            "WebP can only store u8 samples (got {}); convert with depth() first",
            img.sample_type().name()
        )));
    }
    let (width, height) = (img.width(), img.height());
    if width > MAX_SIDE || height > MAX_SIDE {
        return Err(Error::encode(format!(
            "WebP is limited to {MAX_SIDE}x{MAX_SIDE} pixels (got {width}x{height})"
        )));
    }
    let layout = img.layout();
    let color = match layout {
        Layout::Gray => ColorType::L8,
        Layout::GrayA => ColorType::La8,
        Layout::Rgb | Layout::Bgr => ColorType::Rgb8,
        Layout::Rgba | Layout::Bgra => ColorType::Rgba8,
    };
    let data = convert::packed_u8(img, convert::canonical_order(layout));
    let mut out = Vec::new();
    let mut encoder = WebPEncoder::new(&mut out);
    if let Some(icc) = img.icc_profile() {
        encoder.set_icc_profile(icc.to_vec());
    }
    encoder
        .encode(&data, width, height, color)
        .map_err(|e| Error::encode(format!("WebP: {e}")))?;
    Ok(out)
}

/// image-webp のエラーを変換する。
fn decode_error(e: DecodingError) -> Error {
    match e {
        DecodingError::IoError(e) if e.kind() == ErrorKind::UnexpectedEof => {
            Error::decode("WebP is truncated")
        }
        DecodingError::UnsupportedFeature(f) => {
            Error::unsupported(format!("unsupported WebP feature: {f}"))
        }
        other => Error::decode(format!("invalid WebP: {other}")),
    }
}
