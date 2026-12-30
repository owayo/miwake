//! JPEG (zune-jpeg で読み、jpeg-encoder のヘッダと表で書く)。

mod dct;
mod scan;

#[cfg(test)]
mod encode_tests;

use std::sync::Arc;

use jpeg_encoder::{Encoder, EncodingError, ImageBuffer, JpegColorType, rgb_to_ycbcr};
use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, SampleType};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;

use crate::{DecodeOptions, EncodeOptions, FileFormat, ImageInfo, check_limits, exif};

/// JPEG の幅と高さの最大。
const MAX_SIDE: usize = u16::MAX as usize;

/// 書き出しの品質の既定。
const DEFAULT_QUALITY: u8 = 90;

/// zune-jpeg の復号器を作る。壊れたデータはエラーにする (strict)。
fn decoder(
    bytes: &[u8],
    out: ColorSpace,
    max_width: usize,
    max_height: usize,
) -> JpegDecoder<ZCursor<&[u8]>> {
    let options = DecoderOptions::default()
        .set_max_width(max_width)
        .set_max_height(max_height)
        .set_strict_mode(true)
        .jpeg_set_out_colorspace(out);
    JpegDecoder::new_with_options(ZCursor::new(bytes), options)
}

/// ヘッダ (最初の SOS まで) から読んだ情報。
struct Head {
    width: u32,
    height: u32,
    input: ColorSpace,
    icc: Option<Vec<u8>>,
    orientation: u8,
}

/// ヘッダを読む。大きさの上限は JPEG の最大 (65535) にしておき、miwake の上限は呼び出し側で確かめる。
fn read_head(bytes: &[u8]) -> Result<Head> {
    check_frame_type(bytes)?;
    let mut d = decoder(bytes, ColorSpace::RGB, MAX_SIDE, MAX_SIDE);
    d.decode_headers().map_err(decode_error)?;
    let info = d
        .info()
        .ok_or_else(|| Error::decode("JPEG has no frame header"))?;
    let input = d
        .input_colorspace()
        .ok_or_else(|| Error::decode("JPEG has no frame header"))?;
    Ok(Head {
        width: u32::from(info.width),
        height: u32::from(info.height),
        input,
        icc: d.icc_profile(),
        orientation: d.exif().map_or(1, |e| exif::orientation(e)),
    })
}

/// 最初のフレームヘッダ (SOFn) の符号化の方式と精度を確かめる。
///
/// zune-jpeg が読めるのは 8 ビットのハフマン符号 (SOF0〜SOF2) だけ。算術符号・可逆・階層や
/// 12 ビットの JPEG は、壊れたファイルではないので [`Error::UnsupportedFormat`] にする
/// (zune-jpeg はこれらを形式の誤りとして返す)。SOFn より先に SOS・EOI・長さの壊れたセグメント・
/// ファイルの終わりが来たら、そこで止めて何もしない (壊れたファイルの診断は zune-jpeg に任せる)。
// ヘッダを読む前に 1 回呼ぶだけなので展開しない。read_head に展開すると probe が数 % 遅くなる
#[inline(never)]
fn check_frame_type(bytes: &[u8]) -> Result<()> {
    // SOI の後ろから
    let mut pos = 2;
    while let Some(marker) = next_marker(bytes, &mut pos) {
        if is_standalone(marker) {
            continue;
        }
        match marker {
            // SOS や EOI より後ろにフレームヘッダは来ない
            0xD9 | 0xDA => break,
            // SOFn (DHT・JPG・DAC を除く)
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                if marker > 0xC2 {
                    return Err(Error::unsupported(format!(
                        "JPEG coding process SOF{} (arithmetic, lossless or hierarchical) is not supported",
                        marker - 0xC0
                    )));
                }
                // 長さ (2 バイト) の後ろが精度
                if let Some(&precision) = bytes.get(pos + 2)
                    && precision != 8
                {
                    return Err(Error::unsupported(format!(
                        "{precision}-bit JPEG is not supported (only 8-bit)"
                    )));
                }
                break;
            }
            _ => {}
        }
        let Some(len) = segment_len(bytes, pos) else {
            break;
        };
        pos += len;
    }
    Ok(())
}

/// 復号の段取り。
struct Plan {
    /// zune-jpeg に出させる色空間。
    output: ColorSpace,
    /// 返す画像の並び。
    layout: Layout,
    /// RGB で復号してから輝度にするかどうか (RGB・CMYK・YCCK をグレーで読むとき)。
    to_gray: bool,
    /// ICC プロファイルを残すかどうか。色を変換したとき (CMYK から RGB、色からグレー) は、
    /// 元のプロファイルが画素を表さなくなるので捨てる。
    keep_icc: bool,
}

/// 入力の色空間と `gray` の指定から段取りを決める。
fn plan(input: ColorSpace, gray: bool) -> Result<Plan> {
    let layout = if gray { Layout::Gray } else { Layout::Rgb };
    match input {
        ColorSpace::Luma => Ok(Plan {
            output: ColorSpace::Luma,
            layout: Layout::Gray,
            to_gray: false,
            keep_icc: true,
        }),
        // 輝度だけを復号する (色差は捨てる)
        ColorSpace::YCbCr if gray => Ok(Plan {
            output: ColorSpace::Luma,
            layout: Layout::Gray,
            to_gray: false,
            keep_icc: false,
        }),
        ColorSpace::YCbCr | ColorSpace::RGB => Ok(Plan {
            output: ColorSpace::RGB,
            layout,
            to_gray: gray,
            keep_icc: !gray,
        }),
        ColorSpace::CMYK | ColorSpace::YCCK => Ok(Plan {
            output: ColorSpace::RGB,
            layout,
            to_gray: gray,
            keep_icc: false,
        }),
        other => Err(Error::unsupported(format!(
            "JPEG color space {other:?} is not supported"
        ))),
    }
}

/// ヘッダを読む。
pub(crate) fn probe(bytes: &[u8]) -> Result<ImageInfo> {
    let head = read_head(bytes)?;
    let plan = plan(head.input, false)?;
    Ok(ImageInfo {
        width: head.width,
        height: head.height,
        format: FileFormat::Jpeg,
        sample: SampleType::U8,
        layout: plan.layout,
        orientation: head.orientation,
        has_icc: plan.keep_icc && head.icc.is_some(),
    })
}

/// 読み込む。
pub(crate) fn decode(bytes: &[u8], opts: &DecodeOptions) -> Result<(Image, u8)> {
    let head = read_head(bytes)?;
    let (width, height) = (head.width, head.height);
    check_limits(width, height, opts)?;
    if !has_eoi(bytes) {
        return Err(Error::decode("JPEG is truncated (no EOI marker)"));
    }
    let plan = plan(head.input, opts.gray)?;
    // 2 度目は大きさの上限をこの画像の大きさにする
    let mut d = decoder(bytes, plan.output, width as usize, height as usize);
    d.decode_headers().map_err(decode_error)?;
    let size = d
        .output_buffer_size()
        .ok_or_else(|| Error::decode("JPEG has no frame header"))?;
    let image = if plan.to_gray {
        let mut rgb = vec![0u8; size];
        d.decode_into(&mut rgb).map_err(decode_error)?;
        let mut buf = ImageBuf::new(
            width,
            height,
            PixelFormat::new(SampleType::U8, Layout::Gray),
        )?;
        if buf.data().len() * 3 != size {
            return Err(Error::internal("JPEG output buffer size mismatch"));
        }
        for (g, &[r, gr, b]) in buf.data_mut().iter_mut().zip(rgb.as_chunks::<3>().0) {
            *g = luma(r, gr, b);
        }
        buf.into_image()
    } else {
        let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::U8, plan.layout))?;
        if buf.data().len() != size {
            return Err(Error::internal("JPEG output buffer size mismatch"));
        }
        d.decode_into(buf.data_mut()).map_err(decode_error)?;
        buf.into_image()
    };
    let icc = if plan.keep_icc {
        head.icc.map(Arc::from)
    } else {
        None
    };
    Ok((image.with_icc_profile(icc), head.orientation))
}

/// BT.601 の輝度 (JPEG の Y と同じ係数)。
fn luma(r: u8, g: u8, b: u8) -> u8 {
    ((19595 * r as u32 + 38470 * g as u32 + 7471 * b as u32 + 32768) >> 16) as u8
}

/// マーカーをたどり、EOI (FFD9) まであるかを確かめる。
///
/// セグメントは長さで飛ばし (EXIF のサムネイルの中の EOI を拾わないため)、
/// SOS の後ろの符号化されたデータは、FF00 と RSTn 以外のマーカーまで読み進める。
/// 長さが欠けているか 2 未満、またはファイルの外まで続くセグメントがあれば、EOI は無いとする。
fn has_eoi(bytes: &[u8]) -> bool {
    // SOI の後ろから
    let mut pos = 2;
    while let Some(marker) = next_marker(bytes, &mut pos) {
        if marker == 0xD9 {
            return true;
        }
        if is_standalone(marker) {
            continue;
        }
        let Some(len) = segment_len(bytes, pos) else {
            return false;
        };
        if pos + len > bytes.len() {
            return false;
        }
        pos += len;
        if marker == 0xDA {
            let Some(next) = skip_scan_data(bytes, pos) else {
                return false;
            };
            pos = next;
        }
    }
    false
}

/// `pos` から余分なバイトと詰め物の FF を飛ばして次のマーカーを返し、`pos` をその次に進める。
/// ファイルの終わりまでにマーカーが無ければ `None` (`pos` は動かさない)。
fn next_marker(bytes: &[u8], pos: &mut usize) -> Option<u8> {
    let mut i = *pos;
    // セグメントの間の余分なバイト
    while *bytes.get(i)? != 0xFF {
        i += 1;
    }
    // 詰め物の FF の後ろの、FF でないバイトがマーカー
    loop {
        i += 1;
        let marker = *bytes.get(i)?;
        if marker != 0xFF {
            *pos = i + 1;
            return Some(marker);
        }
    }
}

/// 長さを持たないマーカー (FF00、TEM、RSTn、SOI) かどうか。
const fn is_standalone(marker: u8) -> bool {
    matches!(marker, 0x00 | 0x01 | 0xD0..=0xD8)
}

/// `pos` から始まるセグメントの長さ (長さの 2 バイトを含む)。欠けているか 2 未満なら `None`。
/// 長さがファイルの中に収まるかは見ない。
fn segment_len(bytes: &[u8], pos: usize) -> Option<usize> {
    let len = bytes.get(pos..pos + 2)?;
    let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
    (len >= 2).then_some(len)
}

/// SOS のセグメントの後ろ `pos` から符号化されたデータを飛ばし、次のマーカーの直前の FF の
/// 位置を返す。FF00 と RSTn はデータの続きとする。ファイルの終わりまでに無ければ `None`。
fn skip_scan_data(bytes: &[u8], mut pos: usize) -> Option<usize> {
    loop {
        let ff = pos + bytes.get(pos..)?.iter().position(|&b| b == 0xFF)?;
        // 詰め物の FF を飛ばす
        let mut next = ff + 1;
        while bytes.get(next) == Some(&0xFF) {
            next += 1;
        }
        match *bytes.get(next)? {
            0x00 | 0xD0..=0xD7 => pos = next + 1,
            _ => return Some(next - 1),
        }
    }
}

/// 書き出す。
pub(crate) fn encode(img: &Image, opts: &EncodeOptions) -> Result<Vec<u8>> {
    crate::convert::require_u8(img, "JPEG")?;
    let quality = opts.quality.unwrap_or(DEFAULT_QUALITY);
    if !(1..=100).contains(&quality) {
        return Err(Error::invalid(format!(
            "JPEG quality must be 1 to 100 (got {quality})"
        )));
    }
    crate::convert::check_max_side(img, "JPEG", MAX_SIDE as u32)?;
    // 乗算済みの画像では、色を戻す Rows を通す。
    if crate::convert::premultiplied_alpha(img).is_none()
        && let Some(bytes) = scan::encode(img, quality, miwake_core::simd::level())?
    {
        return Ok(bytes);
    }
    encode_rows(img, quality)
}

fn encode_rows(img: &Image, quality: u8) -> Result<Vec<u8>> {
    // encode で 65535 以下と確かめたので u16 に収まる
    let rows = Rows {
        img,
        rgb: img.layout().rgb_indices(),
        alpha: crate::convert::premultiplied_alpha(img),
        width: img.width() as u16,
        height: img.height() as u16,
    };
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, quality);
    // 品質 90 未満では色差を縦横半分に間引く。既定は間引く位置の 1 画素だけを残すので、平均に替える
    encoder.set_chroma_subsampling_method(jpeg_encoder::ChromaSubsamplingMethod::Average);
    if let Some(icc) = img.icc_profile() {
        encoder.add_icc_profile(icc).map_err(encode_error)?;
    }
    encoder.encode_image(rows).map_err(encode_error)?;
    Ok(out)
}

/// jpeg-encoder に 1 行ずつ渡すための包み。アルファは捨てる (乗算済みなら戻してから捨てる)。
struct Rows<'a> {
    img: &'a Image,
    /// R、G、B の位置。グレーでは `None`。
    rgb: Option<[usize; 3]>,
    /// 乗算済みを戻すときのアルファの位置。
    alpha: Option<usize>,
    width: u16,
    height: u16,
}

impl Rows<'_> {
    /// 乗算済みなら非乗算に戻した値。
    fn value(&self, px: &[u8], i: usize) -> u8 {
        match self.alpha {
            Some(a) => crate::convert::Sample::unpremultiply(px[i], px[a]),
            None => px[i],
        }
    }
}

impl ImageBuffer for Rows<'_> {
    fn get_jpeg_color_type(&self) -> JpegColorType {
        if self.rgb.is_some() {
            JpegColorType::Ycbcr
        } else {
            JpegColorType::Luma
        }
    }

    fn width(&self) -> u16 {
        self.width
    }

    fn height(&self) -> u16 {
        self.height
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let row = self.img.row(u32::from(y));
        let channels = self.img.channels();
        match self.rgb {
            None => {
                for px in row.chunks_exact(channels) {
                    buffers[0].push(self.value(px, 0));
                }
            }
            Some([r, g, b]) => {
                for px in row.chunks_exact(channels) {
                    let (yy, cb, cr) =
                        rgb_to_ycbcr(self.value(px, r), self.value(px, g), self.value(px, b));
                    buffers[0].push(yy);
                    buffers[1].push(cb);
                    buffers[2].push(cr);
                }
            }
        }
    }
}

/// zune-jpeg のエラーを変換する。
fn decode_error(e: DecodeErrors) -> Error {
    match e {
        DecodeErrors::Unsupported(_) => Error::unsupported(format!("unsupported JPEG: {e}")),
        DecodeErrors::TooSmallOutput(..) => Error::internal(format!("JPEG decoder: {e}")),
        _ => Error::decode(format!("invalid JPEG: {e}")),
    }
}

/// jpeg-encoder のエラーを変換する。
fn encode_error(e: EncodingError) -> Error {
    Error::encode(format!("JPEG: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eoi_walk_skips_segments_and_scan_data() {
        // APP1 の中の FFD9 は EOI ではない
        let mut v = vec![0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD9, 0x00, 0x00];
        assert!(!has_eoi(&v));
        // SOS と、FF00・RST を含む符号化されたデータ
        v.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x02, 0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD3, 0x56,
        ]);
        assert!(!has_eoi(&v));
        v.extend_from_slice(&[0xFF, 0xFF, 0xD9]);
        assert!(has_eoi(&v));
        for n in 0..v.len() {
            assert!(!has_eoi(&v[..n]));
        }
    }

    #[test]
    fn eoi_walk_handles_restarts_fill_and_broken_lengths() {
        // SOI、中身の無い SOS、符号化されたデータ `scan`、`tail` の順に並べる
        let file = |scan: &[u8], tail: &[u8]| {
            [&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x02][..], scan, tail].concat()
        };
        let eoi = [0xFF, 0xD9];
        // FF00 と RST0〜7 は、詰め物の FF が前にあっても符号化されたデータの続き
        for marker in [0x00, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7] {
            for scan in [
                &[0x12, 0xFF, marker, 0x34][..],
                &[0x12, 0xFF, 0xFF, marker, 0x34],
            ] {
                let v = file(scan, &eoi);
                assert!(has_eoi(&v), "{v:02X?}");
                for n in 0..v.len() {
                    assert!(!has_eoi(&v[..n]), "{:02X?}", &v[..n]);
                }
            }
        }
        // TEM と SOI は符号化されたデータを終えるが、長さを持たないので次の EOI に届く
        for marker in [0x01, 0xD8] {
            assert!(has_eoi(&file(&[0x12, 0xFF, marker, 0x34], &eoi)));
        }
        // 2 つ目の SOS の後ろの符号化されたデータも飛ばす
        let second = [0xFF, 0xDA, 0x00, 0x02, 0xFF, 0x00, 0xFF, 0xD9];
        assert!(has_eoi(&file(&[0x12, 0xFF, 0x00], &second)));
        // 走査の後ろのセグメントは長さで飛ばし、中の FFD9 は EOI としない
        let com = [0xFF, 0xFE, 0x00, 0x04, 0xFF, 0xD9];
        assert!(has_eoi(&file(&[0x12], &[&com[..], &eoi].concat())));
        // FFD9 が COM の中にしか無ければ EOI は無い。長さが 2 未満、ファイルの外まで、
        // 欠けているセグメントがあれば、その先は見ない
        for tail in [
            &com[..],
            &[0xFF, 0xFE, 0x00, 0x00, 0xFF, 0xD9],
            &[0xFF, 0xFE, 0x00, 0x01, 0xFF, 0xD9],
            &[0xFF, 0xFE, 0x00, 0x05, 0xFF, 0xD9],
            &[0xFF, 0xFE, 0x00],
        ] {
            assert!(!has_eoi(&file(&[0x12], tail)), "{tail:02X?}");
        }
        // SOS 自体の長さも同じ
        assert!(!has_eoi(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x01, 0xFF, 0xD9]));
        assert!(!has_eoi(&[0xFF, 0xD8, 0xFF, 0xDA, 0x00, 0x05, 0xFF, 0xD9]));
        // セグメントの間の余分なバイトと、EOI の前の詰め物の FF は飛ばす
        assert!(has_eoi(&[0xFF, 0xD8, 0x12, 0x34, 0xFF, 0xFF, 0xD9]));
    }

    #[test]
    fn frame_walk_stops_at_sos_eoi_and_broken_lengths() {
        // SOI、`head`、SOF3 (可逆。非対応) の順に並べ、SOF3 まで歩くかを見る
        let walk = |head: &[u8]| {
            let sof3 = [
                0xFF, 0xC3, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00,
            ];
            check_frame_type(&[&[0xFF, 0xD8][..], head, &sof3].concat())
        };
        let lossless =
            "JPEG coding process SOF3 (arithmetic, lossless or hierarchical) is not supported";
        // 長さを持たないマーカー、詰め物の FF、セグメントの間の余分なバイト、長さで飛ばす
        // セグメント (中の SOS と EOI、SOF と番号の並ぶ DHT・JPG・DAC) の先の SOF3 に届く
        for head in [
            &[][..],
            &[0xFF, 0x00],
            &[0xFF, 0x01],
            &[0xFF, 0xD0],
            &[0xFF, 0xD7],
            &[0xFF, 0xD8],
            &[0xFF, 0xFF, 0xFF],
            &[0x12, 0x34],
            &[0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xDA, 0xFF, 0xD9],
            &[0xFF, 0xC4, 0x00, 0x02],
            &[0xFF, 0xC8, 0x00, 0x02],
            &[0xFF, 0xCC, 0x00, 0x02],
        ] {
            let err = walk(head).unwrap_err();
            assert_eq!(
                (err.kind(), err.to_string().as_str()),
                (miwake_core::ErrorKind::UnsupportedFormat, lossless),
                "{head:02X?}"
            );
        }
        // SOS か EOI で止まる。長さが 2 未満なら止まり、復号器に任せる
        for head in [
            &[0xFF, 0xDA, 0x00, 0x02][..],
            &[0xFF, 0xD9],
            &[0xFF, 0xE1, 0x00, 0x00],
            &[0xFF, 0xE1, 0x00, 0x01],
        ] {
            assert!(walk(head).is_ok(), "{head:02X?}");
        }
        // マーカーの手前、長さの途中、精度の手前でファイルが終わる
        for bytes in [
            &[0xFF, 0xD8, 0xFF][..],
            &[0xFF, 0xD8, 0xFF, 0xE1, 0x00],
            &[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11],
        ] {
            assert!(check_frame_type(bytes).is_ok(), "{bytes:02X?}");
        }
        // 精度は SOF0〜SOF2 だけで見る。方式の判定が先
        let sof = |marker: u8, precision: u8| {
            check_frame_type(&[0xFF, 0xD8, 0xFF, marker, 0x00, 0x11, precision])
        };
        assert!(sof(0xC2, 8).is_ok());
        assert_eq!(
            sof(0xC1, 12).unwrap_err().to_string(),
            "12-bit JPEG is not supported (only 8-bit)"
        );
        assert_eq!(sof(0xC3, 12).unwrap_err().to_string(), lossless);
    }

    #[test]
    fn marker_helpers_report_positions() {
        // 余分なバイトと詰め物の FF の先のマーカーを返し、その次へ進む
        let bytes = [
            0xFF, 0xD8, 0x12, 0xFF, 0xFF, 0xE1, 0x00, 0x04, 0xAB, 0xCD, 0xFF,
        ];
        let mut pos = 2;
        assert_eq!(next_marker(&bytes, &mut pos), Some(0xE1));
        assert_eq!(pos, 6);
        assert_eq!(segment_len(&bytes, pos), Some(4));
        pos += 4;
        // 最後の FF の後ろにマーカーが無ければ None で、位置は動かない
        assert_eq!(next_marker(&bytes, &mut pos), None);
        assert_eq!(pos, 10);
        // 長さが欠けているか 2 未満なら None
        assert_eq!(segment_len(&[0x00, 0x02], 0), Some(2));
        assert_eq!(segment_len(&[0x00, 0x01], 0), None);
        assert_eq!(segment_len(&[0x00], 0), None);
        // FF00 と RSTn を越え、次のマーカーの直前の FF の位置を返す
        let scan = [
            0x12, 0xFF, 0x00, 0x34, 0xFF, 0xFF, 0xD3, 0x56, 0xFF, 0xFF, 0xD9,
        ];
        assert_eq!(skip_scan_data(&scan, 0), Some(9));
        assert_eq!(skip_scan_data(&scan[..10], 0), None);
        assert_eq!(skip_scan_data(&scan[..8], 0), None);
    }

    #[test]
    fn luma_matches_ycbcr() {
        for &(r, g, b) in &[(0, 0, 0), (255, 255, 255), (255, 0, 0), (12, 200, 99)] {
            assert_eq!(luma(r, g, b), rgb_to_ycbcr(r, g, b).0);
        }
    }
}
