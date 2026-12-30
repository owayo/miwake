//! 4 列ずつ同じ係数で複素 FFT をかける。順変換は周波数間引き、逆変換は時間間引き。
//! 桁を逆順にしたまま積和を取るので並べ替えずに済む。逆変換の倍率は呼び出し側で補う。

use crate::kernels::Kernels;

pub(super) const LANES: usize = 4;

#[derive(Default, Clone, Copy)]
#[repr(align(64))]
pub(super) struct Block {
    pub re: [f64; LANES],
    pub im: [f64; LANES],
}

/// 角度を π/4 以内にしてから 17 次と 16 次の多項式で sin, cos を求める。
/// sin_cos の精度は環境に依存する。ここでは打ち切り誤差は 3e-18 未満で、
/// 係数・角度の丸めと Horner 法の演算を含めて各成分の誤差を 16 ε 以内に抑える。
fn root(k: usize, n: usize) -> (f64, f64) {
    let quarter = n / 4;
    let quadrant = (k + quarter / 2) / quarter;
    let x = (k as f64 - (quadrant * quarter) as f64) / n as f64 * std::f64::consts::TAU;
    let z = -x * x;
    let (mut s, mut c) = (1.0, 1.0);
    for j in (1..=8).rev() {
        let m = (2 * j) as f64;
        s = 1.0 + s * z / (m * (m + 1.0));
        c = 1.0 + c * z / (m * (m - 1.0));
    }
    let s = s * x;
    match quadrant % 4 {
        0 => (c, -s),
        1 => (-s, -c),
        2 => (-c, s),
        _ => (s, c),
    }
}

type Roots = [(f64, f64); 3];
pub(super) struct Transform {
    /// 基数 4 の各段。長さが 2 の累乗で 4 の累乗でないときは、基数 2 の段も使う。
    stages: Vec<Vec<Roots>>,
    radix2: bool,
}

impl Transform {
    pub fn new(mut n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let mut stages = Vec::new();
        while n >= 4 {
            stages.push(
                (0..n / 4)
                    .map(|k| [root(k, n), root(2 * k, n), root(3 * k, n)])
                    .collect(),
            );
            n /= 4;
        }
        Self {
            stages,
            radix2: n == 2,
        }
    }

    pub fn apply<const INVERSE: bool>(&self, line: &mut [Block], kernels: &Kernels) {
        kernels.vectorize(|| {
            if INVERSE {
                if self.radix2 {
                    pairs(line);
                }
                for stage in self.stages.iter().rev() {
                    butterfly::<true>(line, stage);
                }
            } else {
                for stage in &self.stages {
                    butterfly::<false>(line, stage);
                }
                if self.radix2 {
                    pairs(line);
                }
            }
        });
    }
}

#[inline(always)]
fn pairs(line: &mut [Block]) {
    for [a, b] in line.as_chunks_mut::<2>().0 {
        for j in 0..LANES {
            (a.re[j], b.re[j]) = (a.re[j] + b.re[j], a.re[j] - b.re[j]);
            (a.im[j], b.im[j]) = (a.im[j] + b.im[j], a.im[j] - b.im[j]);
        }
    }
}

#[inline(always)]
fn rotate((x, y): (f64, f64), (c, s): (f64, f64)) -> (f64, f64) {
    (x * c - y * s, x * s + y * c)
}

#[inline(always)]
fn butterfly<const INVERSE: bool>(line: &mut [Block], roots: &[Roots]) {
    let n = roots.len();
    for group in line.chunks_exact_mut(4 * n) {
        let (a, rest) = group.split_at_mut(n);
        let (b, rest) = rest.split_at_mut(n);
        let (c, d) = rest.split_at_mut(n);
        for k in 0..n {
            let (a, b, c, d) = (&mut a[k], &mut b[k], &mut c[k], &mut d[k]);
            let [w1, w2, w3] = roots[k];
            for j in 0..LANES {
                let (ar, ai) = (a.re[j], a.im[j]);
                let mut u = (b.re[j], b.im[j]);
                let mut v = (c.re[j], c.im[j]);
                let mut w = (d.re[j], d.im[j]);
                if INVERSE {
                    u = rotate(u, (w1.0, -w1.1));
                    v = rotate(v, (w2.0, -w2.1));
                    w = rotate(w, (w3.0, -w3.1));
                }
                let (r0, i0) = (ar + v.0, ai + v.1);
                let (r1, i1) = (u.0 + w.0, u.1 + w.1);
                let (r2, i2) = (ar - v.0, ai - v.1);
                let (r3, i3) = if INVERSE {
                    (w.1 - u.1, u.0 - w.0)
                } else {
                    (u.1 - w.1, w.0 - u.0)
                };
                (a.re[j], a.im[j]) = (r0 + r1, i0 + i1);
                u = (r2 + r3, i2 + i3);
                v = (r0 - r1, i0 - i1);
                w = (r2 - r3, i2 - i3);
                if !INVERSE {
                    u = rotate(u, w1);
                    v = rotate(v, w2);
                    w = rotate(w, w3);
                }
                (b.re[j], b.im[j]) = u;
                (c.re[j], c.im[j]) = v;
                (d.re[j], d.im[j]) = w;
            }
        }
    }
}

/// 行方向と列方向の変換の間で 4×4 の部分を転置する。
#[inline(always)]
pub(super) fn transpose(src: &[Block; LANES], dst: &mut [Block; LANES]) {
    for j in 0..LANES {
        for i in 0..LANES {
            dst[i].re[j] = src[j].re[i];
            dst[i].im[j] = src[j].im[i];
        }
    }
}
