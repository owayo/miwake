//! 試験で共用する、ファイルの組立の道具 (PNG のチャンク、BMP、RIFF)。
//!
//! どれも渡したバイトをそのまま並べ、長さと CRC などの計算で決まる欄だけを埋める。
//! 試験が意図して欠かしたバイトや矛盾した値は補わない。

// 試験のバイナリごとに使う道具が違うので、使わない道具があっても警告しない
#![allow(dead_code)]

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &d in data {
        a = (a + d as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// 圧縮しない (stored) ブロックだけの zlib。
pub fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    if data.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    let mut blocks = data.chunks(65535).peekable();
    while let Some(block) = blocks.next() {
        out.push(blocks.peek().is_none() as u8);
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// PNG のチャンク (長さ、種類、中身、CRC)。
pub fn png_chunk(ty: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(ty);
    out.extend_from_slice(data);
    let mut crc_input = ty.to_vec();
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

/// IHDR のチャンク (圧縮とフィルタの方式は 0)。
pub fn ihdr(w: u32, h: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
    let mut d = w.to_be_bytes().to_vec();
    d.extend_from_slice(&h.to_be_bytes());
    d.extend_from_slice(&[depth, color, 0, 0, interlace]);
    png_chunk(b"IHDR", &d)
}

/// PNG の署名の後ろにチャンクを並べる。
pub fn png_file(chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for c in chunks {
        out.extend_from_slice(c);
    }
    out
}

/// 大きさ `size` の DIB ヘッダ。BITMAPCOREHEADER (12) は幅と高さが 16 ビットで、圧縮の欄が無い。
/// ほかは BITMAPINFOHEADER の並びで、幅、高さ、面の数 (1)、ビット数、圧縮のほかの欄は 0。
pub fn dib_header(size: u32, width: i32, height: i32, bits: u16, compression: u32) -> Vec<u8> {
    let mut d = size.to_le_bytes().to_vec();
    if size == 12 {
        d.extend_from_slice(&(width as u16).to_le_bytes());
        d.extend_from_slice(&(height as u16).to_le_bytes());
    } else {
        d.extend_from_slice(&width.to_le_bytes());
        d.extend_from_slice(&height.to_le_bytes());
    }
    d.extend_from_slice(&1u16.to_le_bytes());
    d.extend_from_slice(&bits.to_le_bytes());
    if size != 12 {
        d.extend_from_slice(&compression.to_le_bytes());
    }
    d.resize(size as usize, 0);
    d
}

/// BITMAPFILEHEADER の後ろに、DIB ヘッダ `dib`、`extra` (マスクとパレット)、画素 `data` を
/// そのまま並べる (欠けたバイトは補わない)。画素の位置 (bfOffBits) は `extra` の直後。
pub fn bmp_file(dib: &[u8], extra: &[u8], data: &[u8]) -> Vec<u8> {
    let offset = 14 + dib.len() + extra.len();
    let mut v = b"BM".to_vec();
    v.extend_from_slice(&((offset + data.len()) as u32).to_le_bytes());
    v.extend_from_slice(&[0; 4]);
    v.extend_from_slice(&(offset as u32).to_le_bytes());
    v.extend_from_slice(dib);
    v.extend_from_slice(extra);
    v.extend_from_slice(data);
    v
}

/// RIFF のチャンク (リトルエンディアン、奇数長は詰める)。
pub fn riff_chunk(id: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
    out
}

/// RIFF の WEBP の容器に、チャンクを並べた `body` を入れる。
pub fn riff_webp(body: &[u8]) -> Vec<u8> {
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(body);
    out
}
