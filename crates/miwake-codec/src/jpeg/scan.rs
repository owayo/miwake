//! ベースライン JPEG の走査データ。表とヘッダは jpeg-encoder に任せる。

use jpeg_encoder::{ColorType, Encoder, rgb_to_ycbcr};
use miwake_core::{Image, Layout, Result, simd::SimdLevel};

use super::{
    dct::{self, Block, Quantizer, ZIGZAG},
    encode_error, next_marker, segment_len,
};

#[derive(Clone, Copy, Default)]
struct Code {
    bits: u16,
    len: u8,
}

type Codes = [Code; 256];

/// DHT に記録された長さごとの個数と記号列から正準ハフマン符号を作る。
fn huffman(data: &[u8]) -> Option<Codes> {
    let (counts, symbols) = data.split_at_checked(16)?;
    let mut symbols = symbols.iter();
    let mut codes = [Code::default(); 256];
    let mut bits = 0;
    for (i, &count) in counts.iter().enumerate() {
        bits <<= 1;
        for _ in 0..count {
            let index = usize::from(*symbols.next()?);
            codes[index] = Code {
                bits,
                len: i as u8 + 1,
            };
            bits = bits.checked_add(1)?;
        }
    }
    symbols.next().is_none().then_some(codes)
}

struct Tables {
    quantizer: Quantizer,
    dc: Codes,
    ac: Codes,
}

/// 自分で作った 8×8 の JPEG だけを対象にする。形式が変わっていたら Rows に戻す。
fn header(bytes: &mut Vec<u8>, img: &Image) -> Option<(Tables, Option<Tables>, usize)> {
    let mut pos = 2;
    let mut size = None;
    let mut quant = [None, None];
    let mut dc = [None, None];
    let mut ac = [None, None];
    let gray = img.layout().is_gray();
    loop {
        let marker = next_marker(bytes, &mut pos)?;
        let end = pos + segment_len(bytes, pos)?;
        let data = bytes.get_mut(pos + 2..end)?;
        match marker {
            0xe0..=0xef => {} // ICC の中のマーカーを読まない
            0xc0 => {
                size = Some(match data.get(5..)? {
                    [1, 0, 0x11, 0] if gray => 8,
                    [3, 0, sampling, 0, 1, 0x11, 1, 2, 0x11, 1] if !gray => match sampling {
                        0x11 => 8,
                        0x22 => 16,
                        _ => return None,
                    },
                    _ => return None,
                });
                data[1..3].copy_from_slice(&(img.height() as u16).to_be_bytes());
                data[3..5].copy_from_slice(&(img.width() as u16).to_be_bytes());
            }
            0xdb => {
                let (&id, values) = data.split_first()?;
                *quant.get_mut(usize::from(id))? = Some(Quantizer::new(values.try_into().ok()?)?);
            }
            0xc4 => {
                let (&id, values) = data.split_first()?;
                let tables = match id >> 4 {
                    0 => &mut dc,
                    1 => &mut ac,
                    _ => return None,
                };
                *tables.get_mut(usize::from(id & 15))? = Some(huffman(values)?);
            }
            0xda => {
                let expected: &[u8] = if gray {
                    &[1, 0, 0, 0, 63, 0]
                } else {
                    &[3, 0, 0, 1, 0x11, 2, 0x11, 0, 63, 0]
                };
                if data != expected {
                    return None;
                }
                bytes.truncate(end);
                let mut tables = |i: usize| {
                    Some(Tables {
                        quantizer: quant[i].take()?,
                        dc: dc[i].take()?,
                        ac: ac[i].take()?,
                    })
                };
                let y = tables(0)?;
                let chroma = if gray { None } else { Some(tables(1)?) };
                return Some((y, chroma, size?));
            }
            _ => return None,
        }
        pos = end;
    }
}

struct Writer {
    bytes: Vec<u8>,
    buffer: u64,
    pending: u32,
}

impl Writer {
    fn byte(&mut self, value: u8) {
        self.bytes.push(value);
        if value == 0xff {
            self.bytes.push(0);
        }
    }

    #[inline(always)]
    fn push(&mut self, bits: u32, len: u32) {
        // 残り最大 31 ビットに符号と付加ビットを合わせて最大 27 ビット足す。
        self.buffer = (self.buffer << len) | u64::from(bits);
        self.pending += len;
        if self.pending >= 32 {
            self.pending -= 32;
            let word = (self.buffer >> self.pending) as u32;
            // 各バイトを反転して 0 があるか調べる。0xff を含むときだけ 1 バイトずつ書く。
            if (!word).wrapping_sub(0x0101_0101) & word & 0x8080_8080 == 0 {
                self.bytes.extend_from_slice(&word.to_be_bytes());
            } else {
                for b in word.to_be_bytes() {
                    self.byte(b);
                }
            }
        }
    }

    #[inline]
    fn symbol(&mut self, code: Code) {
        self.push(u32::from(code.bits), u32::from(code.len));
    }

    #[inline]
    fn coefficient(&mut self, codes: &Codes, zeros: u32, v: i32) {
        // 0 でも先頭の 1 が見つかるように最下位に 1 を足す。負数は絶対値のビット反転。
        let n = 31 - (v.unsigned_abs() * 2 + 1).leading_zeros();
        let magnitude = ((v + (v >> 31)) as u32) & ((1 << n) - 1);
        let symbol = ((zeros << 4) | n) as u8;
        let code = codes[usize::from(symbol)];
        self.push(
            (u32::from(code.bits) << n) | magnitude,
            u32::from(code.len) + n,
        );
    }

    fn block(&mut self, block: Block, prev: &mut i16, tables: &Tables) {
        let dc = block.values[0];
        self.coefficient(&tables.dc, 0, i32::from(dc - *prev));
        *prev = dc;
        let mut last = 0;
        let mut mask = block.ac;
        while mask != 0 {
            let k = mask.trailing_zeros();
            let mut zeros = k - last - 1;
            while zeros >= 16 {
                self.symbol(tables.ac[0xf0]);
                zeros -= 16;
            }
            self.coefficient(
                &tables.ac,
                zeros,
                i32::from(block.values[ZIGZAG[k as usize]]),
            );
            mask &= mask - 1;
            last = k;
        }
        if last < 63 {
            self.symbol(tables.ac[0]);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        // バイト境界まで 1 を詰め、端数を捨てる。
        self.push(127, 7);
        while self.pending >= 8 {
            self.pending -= 8;
            self.byte((self.buffer >> self.pending) as u8);
        }
        self.bytes.extend_from_slice(&[0xff, 0xd9]);
        self.bytes
    }
}

/// 色変換は係数と丸めも含めて jpeg-encoder の関数を使う。
/// 出力先を先に確保し、画素の並びごとにループをベクトル化できるようにする。
#[inline(always)]
fn color<const N: usize, const R: usize, const B: usize>(
    src: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
) {
    let pixels = src.as_chunks::<N>().0;
    let n = pixels.len();
    let (y, cb, cr) = (&mut y[..n], &mut cb[..n], &mut cr[..n]);
    for i in 0..n {
        let p = pixels[i];
        (y[i], cb[i], cr[i]) = rgb_to_ycbcr(p[R], p[1], p[B]);
    }
}

#[inline(always)]
fn fill(layout: Layout, src: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    match layout {
        Layout::Gray => y[..src.len()].copy_from_slice(src),
        Layout::GrayA => {
            for (dst, px) in y.iter_mut().zip(src.as_chunks::<2>().0) {
                *dst = px[0];
            }
        }
        Layout::Rgb => color::<3, 0, 2>(src, y, cb, cr),
        Layout::Rgba => color::<4, 0, 2>(src, y, cb, cr),
        Layout::Bgr => color::<3, 2, 0>(src, y, cb, cr),
        Layout::Bgra => color::<4, 2, 0>(src, y, cb, cr),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fill_avx2(layout: Layout, src: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    fill(layout, src, y, cb, cr);
}

/// 2×2 の平均。ちょうど半分は偶数列で切り捨て、奇数列で切り上げる。
fn subsample(src: &[u8], dst: &mut [u8], stride: usize) {
    for (pair, row) in src
        .chunks_exact(stride * 2)
        .zip(dst.chunks_exact_mut(stride / 2))
    {
        let (a, b) = pair.split_at(stride);
        for (i, (pixel, (&[p, q], &[r, s]))) in row
            .iter_mut()
            .zip(a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0))
            .enumerate()
        {
            let sum = u16::from(p) + u16::from(q) + u16::from(r) + u16::from(s);
            *pixel = ((sum + 1 + (i as u16 & 1)) >> 2) as u8;
        }
    }
}

pub(super) fn encode(img: &Image, quality: u8, level: SimdLevel) -> Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, quality);
    if let Some(icc) = img.icc_profile() {
        encoder.add_icc_profile(icc).map_err(encode_error)?;
    }
    let kind = if img.layout().is_gray() {
        ColorType::Luma
    } else {
        ColorType::Rgb
    };
    encoder
        .encode(&[128; 8 * 8 * 3], 8, 8, kind)
        .map_err(encode_error)?;
    let Some((luma, chroma, size)) = header(&mut bytes, img) else {
        return Ok(None);
    };
    let mut writer = Writer {
        bytes,
        pending: 0,
        buffer: 0,
    };
    let mut prev = [0; 3];
    let width = img.width() as usize;
    let stride = width.next_multiple_of(size);
    let len = stride * size;
    let mut y = vec![0; len];
    let chroma_len = if chroma.is_some() { len } else { 0 };
    let mut cb = vec![0; chroma_len];
    let mut cr = vec![0; chroma_len];
    let mut cb_half = vec![0; if size == 16 { len / 4 } else { 0 }];
    let mut cr_half = vec![0; cb_half.len()];

    #[cfg(target_arch = "x86_64")]
    let avx2 = matches!(level, SimdLevel::Avx2 | SimdLevel::Avx512)
        && miwake_core::simd::detected() >= SimdLevel::Avx2;
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;

    for top in (0..img.height()).step_by(size) {
        for i in 0..size {
            // 足りない行と列は最後の画素を繰り返してから間引く。
            let src = img.row((top + i as u32).min(img.height() - 1));
            let row = i * stride..(i + 1) * stride;
            let color_row = if chroma.is_some() { row.clone() } else { 0..0 };
            let (a, b, c) = (&mut y[row], &mut cb[color_row.clone()], &mut cr[color_row]);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: この CPU で AVX2 が使えることを上で確認した。
                unsafe {
                    fill_avx2(img.layout(), src, a, b, c);
                }
            } else {
                fill(img.layout(), src, a, b, c);
            }
            #[cfg(not(target_arch = "x86_64"))]
            fill(img.layout(), src, a, b, c);
            if stride > width {
                for plane in [a, b, c] {
                    if !plane.is_empty() {
                        let edge = plane[width - 1];
                        plane[width..].fill(edge);
                    }
                }
            }
        }
        let (blue, red, step) = if size == 16 {
            subsample(&cb, &mut cb_half, stride);
            subsample(&cr, &mut cr_half, stride);
            (&cb_half, &cr_half, stride / 2)
        } else {
            (&cb, &cr, stride)
        };
        let mut write = |plane: &[u8], pitch, channel: usize, tables: &Tables| {
            #[cfg(target_arch = "x86_64")]
            let block = if avx2 {
                // SAFETY: この CPU で AVX2 が使えることを上で確認した。
                unsafe { dct::avx2::block(plane, pitch, &tables.quantizer) }
            } else {
                dct::scalar(plane, pitch, &tables.quantizer)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let block = dct::scalar(plane, pitch, &tables.quantizer);
            writer.block(block, &mut prev[channel], tables);
        };
        for col in 0..stride / size {
            let x = col * size;
            write(&y[x..], stride, 0, &luma);
            if size == 16 {
                write(&y[x + 8..], stride, 0, &luma);
                write(&y[x + 8 * stride..], stride, 0, &luma);
                write(&y[x + 8 * stride + 8..], stride, 0, &luma);
            }
            if let Some(tables) = &chroma {
                write(&blue[col * 8..], step, 1, tables);
                write(&red[col * 8..], step, 2, tables);
            }
        }
    }
    Ok(Some(writer.finish()))
}
