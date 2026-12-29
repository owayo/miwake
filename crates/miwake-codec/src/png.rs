//! PNG (png クレート)。

use std::io::{Cursor, ErrorKind, Write};
use std::sync::Arc;

use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, SampleType};
use png::{
    BitDepth, ColorType, Compression, Decoder, DecodingError, DeflateCompression, Encoder,
    EncodingError, Filter, Info, Limits, Reader, Transformations,
};

use crate::{DecodeOptions, EncodeOptions, FileFormat, ImageInfo, check_limits, convert, exif};

/// 画素以外 (iCCP、eXIf などのチャンク) に使ってよいメモリ。png クレートの既定と同じ。
const METADATA_BYTES: usize = 64 << 20;

/// ヘッダを読み、出力の形式を決めたリーダー。
struct Opened<'a> {
    reader: Reader<Cursor<&'a [u8]>>,
    width: u32,
    height: u32,
    sample: SampleType,
    layout: Layout,
}

/// ヘッダから最初の IDAT の手前までを読む。`opts` があれば画素数の上限を確かめる。
fn open<'a>(bytes: &'a [u8], opts: Option<&DecodeOptions>) -> Result<Opened<'a>> {
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(bytes),
        Limits {
            bytes: METADATA_BYTES,
        },
    );
    decoder.set_ignore_text_chunk(true);
    let (width, height) = {
        let info = decoder.read_header_info().map_err(decode_error)?;
        (info.width, info.height)
    };
    if let Some(opts) = opts {
        check_limits(width, height, opts)?;
    }
    // read_info は出力の 1 行分 (最大で 1 画素 8 バイト) を上限から差し引くので、その分を足す
    decoder.set_limits(Limits {
        bytes: METADATA_BYTES.saturating_add((width as usize).saturating_mul(8)),
    });
    // パレットの展開、1/2/4 ビットのグレーの 8 ビットへの引き伸ばし、tRNS のアルファへの展開
    decoder.set_transformations(Transformations::EXPAND);
    let reader = decoder.read_info().map_err(decode_error)?;
    let (color, depth) = reader.output_color_type();
    let layout = match color {
        ColorType::Grayscale => Layout::Gray,
        ColorType::GrayscaleAlpha => Layout::GrayA,
        ColorType::Rgb => Layout::Rgb,
        ColorType::Rgba => Layout::Rgba,
        ColorType::Indexed => return Err(Error::internal("PNG palette was not expanded")),
    };
    let sample = match depth {
        BitDepth::Eight => SampleType::U8,
        BitDepth::Sixteen => SampleType::U16,
        other => {
            return Err(Error::internal(format!(
                "PNG bit depth {other:?} was not expanded"
            )));
        }
    };
    Ok(Opened {
        reader,
        width,
        height,
        sample,
        layout,
    })
}

/// ヘッダを読む。
pub(crate) fn probe(bytes: &[u8]) -> Result<ImageInfo> {
    let o = open(bytes, None)?;
    Ok(ImageInfo {
        width: o.width,
        height: o.height,
        format: FileFormat::Png,
        sample: o.sample,
        layout: o.layout,
        orientation: orientation(bytes),
        has_icc: o.reader.info().icc_profile.is_some(),
    })
}

/// 読み込む。APNG は既定の画像 (IDAT) だけを読む。
pub(crate) fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<(Image, u8)> {
    let Opened {
        mut reader,
        width,
        height,
        sample,
        layout,
    } = open(bytes, Some(opts))?;
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(sample, layout))?;
    if reader.output_buffer_size() != Some(buf.data().len()) {
        return Err(Error::internal("PNG output buffer size mismatch"));
    }
    let out = reader.next_frame(buf.data_mut()).map_err(decode_error)?;
    if (out.width, out.height) != (width, height) {
        return Err(Error::decode(format!(
            "PNG first frame is {}x{}, not {width}x{height}",
            out.width, out.height
        )));
    }
    // 残りのチャンクを IEND まで確かめる (途中で切れたファイルはここでエラーになる)
    reader.finish().map_err(decode_error)?;
    if sample == SampleType::U16 {
        // PNG はビッグエンディアン
        for px in buf.data_mut().as_chunks_mut::<2>().0 {
            *px = u16::from_be_bytes(*px).to_ne_bytes();
        }
    }
    let icc = reader.info().icc_profile.as_deref().map(Arc::from);
    Ok((buf.into_image().with_icc_profile(icc), orientation(bytes)))
}

/// チャンクをたどり、eXIf の Orientation を読む。IDAT の後ろにあってもよい。無ければ 1。
fn orientation(bytes: &[u8]) -> u8 {
    let mut pos = 8usize;
    while let Some(header) = bytes.get(pos..pos + 8) {
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let start = pos + 8;
        let Some(data) = start.checked_add(len).and_then(|end| bytes.get(start..end)) else {
            break;
        };
        match &header[4..8] {
            b"eXIf" => return exif::orientation(data),
            b"IEND" => break,
            _ => {}
        }
        // データと CRC の後ろ
        pos = start + len + 4;
    }
    1
}

/// 書き出す。
pub(crate) fn encode(img: &Image, opts: &EncodeOptions) -> Result<Vec<u8>> {
    let depth = match img.sample_type() {
        SampleType::U8 => BitDepth::Eight,
        SampleType::U16 => BitDepth::Sixteen,
        SampleType::F32 => {
            return Err(Error::unsupported(
                "PNG cannot store f32 samples; convert to u8 or u16 with depth() first",
            ));
        }
    };
    if let Some(level) = opts.compression
        && level > 9
    {
        return Err(Error::invalid(format!(
            "PNG compression must be 0 to 9 (got {level})"
        )));
    }
    let layout = img.layout();
    let color = match layout {
        Layout::Gray => ColorType::Grayscale,
        Layout::GrayA => ColorType::GrayscaleAlpha,
        Layout::Rgb | Layout::Bgr => ColorType::Rgb,
        Layout::Rgba | Layout::Bgra => ColorType::Rgba,
    };
    let order = convert::canonical_order(layout);
    let data = match depth {
        BitDepth::Sixteen => convert::PackedPixels::Converted(convert::packed_u16_be(img, order)),
        _ => convert::packed_u8(img, order),
    };

    let mut info = Info::with_size(img.width(), img.height());
    info.color_type = color;
    info.bit_depth = depth;

    let mut out = Vec::new();
    let mut encoder = Encoder::with_info(&mut out, info).map_err(encode_error)?;
    set_compression(&mut encoder, opts.compression);
    let mut writer = encoder.write_header().map_err(encode_error)?;
    if let Some(profile) = img.icc_profile() {
        // png は画素の圧縮段階にかかわらず iCCP にも flate2 を使う。
        // 段階 0〜2 の出力を変えないよう、プロファイルは従来どおり miniz_oxide で圧縮する。
        let mut data = miniz_oxide::deflate::compress_to_vec_zlib(profile, 6);
        // png が使うプロファイル名「_」、終端の NUL、圧縮方式 0。
        data.splice(..0, *b"_\0\0");
        writer
            .write_chunk(png::chunk::iCCP, &data)
            .map_err(encode_error)?;
    }
    writer
        .write_image_data(data.as_bytes())
        .map_err(encode_error)?;
    writer.finish().map_err(encode_error)?;
    Ok(out)
}

/// 0〜9 の圧縮の強さを png クレートの設定にする。0〜2 は fdeflate の速い経路、3〜9 は zlib の段階。
fn set_compression<W: Write>(encoder: &mut Encoder<'_, W>, level: Option<u8>) {
    match level {
        None => {}
        Some(0) => encoder.set_compression(Compression::NoCompression),
        Some(1) => encoder.set_compression(Compression::Fastest),
        Some(2) => encoder.set_compression(Compression::Fast),
        Some(n) => {
            encoder.set_deflate_compression(DeflateCompression::Level(n.min(9)));
            encoder.set_filter(Filter::Adaptive);
        }
    }
}

/// png クレートの読み込みのエラーを変換する。
fn decode_error(e: DecodingError) -> Error {
    match e {
        DecodingError::IoError(e) if e.kind() == ErrorKind::UnexpectedEof => {
            Error::decode("PNG is truncated")
        }
        DecodingError::LimitsExceeded => {
            Error::LimitExceeded("PNG exceeds the decoder memory limit".into())
        }
        DecodingError::Parameter(e) => Error::internal(format!("PNG decoder: {e}")),
        other => Error::decode(format!("invalid PNG: {other}")),
    }
}

/// png クレートの書き出しのエラーを変換する。
fn encode_error(e: EncodingError) -> Error {
    Error::encode(format!("PNG: {e}"))
}
