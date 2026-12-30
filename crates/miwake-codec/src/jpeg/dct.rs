//! 8×8 の順 DCT と量子化。走査データは jpeg-encoder 0.7.1 のスカラ版に合わせる。

// JPEG のジグザグ順 → 行優先の位置。量子化の表と AC の出力で共用する。
pub(super) const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub(super) struct Quantizer {
    scale: [i16; 64],
    bias: [i16; 64],
}

impl Quantizer {
    pub(super) fn new(table: &[u8; 64]) -> Option<Self> {
        let mut q = Self {
            scale: [0; 64],
            bias: [0; 64],
        };
        for (&index, &step) in ZIGZAG.iter().zip(table) {
            // DCT の出力は 8 倍。逆数を小数部 15 ビットで最近接 (半端は切り捨て) に丸め、
            // 逆数が真値より小さい場合だけ、除算前の丸めの加数を 1 増やす。
            let divisor = i32::from(step) * 8;
            let reciprocal = (32767 + divisor / 2).checked_div(divisor)?;
            let bias = divisor / 2 + i32::from(reciprocal * divisor < 32768);
            // AVX2 では積の上位 16 ビットを使うので、ここで 2 倍しておく。
            q.scale[index] = (2 * reciprocal) as i16;
            q.bias[index] = bias as i16;
        }
        Some(q)
    }
}

pub(super) struct Block {
    pub values: [i16; 64],
    /// ジグザグ順で 0 でない AC 係数の位置。ビット 0 (DC) は常に 0。
    pub ac: u64,
}

// Loeffler, Ligtenberg, Moschytz (ICASSP 1989) の整数 DCT を対称な位置の和と差に
// 対する行列で表す。回転ごとに小数部 13 ビットに丸めた後の係数を合成した値で、
// cos から直接丸めた行列とは数単位異なる。偶数次はさらに 2 組の和と差に分ける。
// 横方向で 2 ビット余分に残し、縦方向の変換後に戻す。
const EVEN: [[i16; 2]; 4] = [[8192, 8192], [10703, 4433], [8192, -8192], [4433, -10704]];
const ODD: [[i16; 4]; 4] = [
    [11363, 9633, 6437, 2260],
    [9633, -2259, -11362, -6436],
    [6437, -11362, 2261, 9633],
    [2260, -6436, 9633, -11363],
];

#[inline]
fn transform<const SHIFT: u32>(x: [i32; 8]) -> [i32; 8] {
    let sums: [i32; 4] = std::array::from_fn(|i| x[i] + x[7 - i]);
    let diff: [i32; 4] = std::array::from_fn(|i| x[i] - x[7 - i]);
    let mut out = [0; 8];
    let round = |n: i32| (n + (1 << (SHIFT - 1))) >> SHIFT;
    for k in 0..4 {
        let sign = if k % 2 == 0 { 1 } else { -1 };
        let [a, b] = EVEN[k].map(i32::from);
        out[k * 2] = round((sums[0] + sign * sums[3]) * a + (sums[1] + sign * sums[2]) * b);
        out[k * 2 + 1] = round((0..4).map(|j| diff[j] * i32::from(ODD[k][j])).sum());
    }
    out
}

pub(super) fn scalar(data: &[u8], stride: usize, q: &Quantizer) -> Block {
    let rows: [[i32; 8]; 8] = std::array::from_fn(|y| {
        transform::<11>(std::array::from_fn(|x| {
            i32::from(data[y * stride + x]) - 128
        }))
    });
    let mut values = [0; 64];
    for x in 0..8 {
        let col = transform::<15>(std::array::from_fn(|y| rows[y][x]));
        for (y, v) in col.into_iter().enumerate() {
            let i = y * 8 + x;
            let magnitude = ((v.abs() + i32::from(q.bias[i])) * i32::from(q.scale[i])) >> 16;
            values[i] = (magnitude * v.signum()) as i16;
        }
    }
    let mut ac = 0;
    for k in 1..64 {
        ac |= u64::from(values[ZIGZAG[k]] != 0) << k;
    }
    Block { values, ac }
}

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2;
