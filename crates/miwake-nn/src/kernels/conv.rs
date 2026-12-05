//! 2 次元の畳み込み (NCHW)。
//!
//! 通常の畳み込み (groups = 1) は、重み `[M, C·kh·kw]` と、入力を im2col で並べた行列 `[C·kh·kw, oh·ow]`
//! の積にする (1×1、ストライド 1、埋め草なしなら入力そのものが行列)。im2col の行列は作らず、積の中で
//! 入力から直接読む。各出力は、バイアスから始めて `(c, ky, kx)` の順に積を足す。埋め草の位置は
//! 0 を掛けた積として足す。
//!
//! depthwise (groups = C = M) は、各出力をバイアスから始めて `(ky, kx)` の順に、入力の中にある位置の
//! 積だけを足す。埋め草の位置を飛ばしても、0 を掛けた積を足しても、違うのは厳密な 0 の符号だけ。

use miwake_core::{Execution, Result, parallel};

use super::Kernel;
use super::gemm::{self, Gemm, Im2col, Matrix, Rhs, relu};
use crate::graph::{Activation, Conv2d};

/// 畳み込みの引数。形は `[N, C, H, W]`、重みは `[M, C / groups, kh, kw]`。
pub(crate) struct ConvArgs<'a> {
    pub x: &'a [f32],
    pub x_shape: [usize; 4],
    pub weight: Matrix<'a>,
    pub w_shape: [usize; 4],
    pub bias: Option<&'a [f32]>,
    pub params: &'a Conv2d,
    pub out_shape: [usize; 4],
}

pub(crate) fn conv2d(
    args: &ConvArgs<'_>,
    out: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    if args.params.groups > 1 {
        return depthwise(args, out, execution, kernel);
    }
    let [n, c, h, w] = args.x_shape;
    let [m, _, kh, kw] = args.w_shape;
    let [_, _, oh, ow] = args.out_shape;
    let p = args.params;
    let pointwise = kh == 1 && kw == 1 && p.stride == [1, 1] && p.pad == [0; 4];
    let spatial = oh * ow;
    for b in 0..n {
        let x = &args.x[b * c * h * w..(b + 1) * c * h * w];
        let rhs = if pointwise {
            Rhs::Dense(x)
        } else {
            Rhs::Im2col(Im2col {
                x,
                h,
                w,
                kh,
                kw,
                stride: p.stride,
                pad: [p.pad[0], p.pad[1]],
                ow,
            })
        };
        let g = Gemm {
            m,
            n: spatial,
            k: c * kh * kw,
            a: args.weight,
            b: rhs,
            bias: args.bias,
            relu: p.activation == Activation::Relu,
        };
        gemm::gemm(
            &g,
            &mut out[b * m * spatial..(b + 1) * m * spatial],
            execution,
            kernel,
            kernel.parallelism(execution),
        )?;
    }
    Ok(())
}

/// depthwise の 1 枚 (1 チャネル) の計算に要るもの。
struct Plane<'a> {
    src: &'a [f32],
    h: usize,
    w: usize,
    k: &'a [f32],
    kh: usize,
    kw: usize,
    bias: f32,
    p: &'a Conv2d,
    oh: usize,
    ow: usize,
}

impl Plane<'_> {
    #[inline(always)]
    fn finish(&self, v: f32) -> f32 {
        if self.p.activation == Activation::Relu {
            relu(v)
        } else {
            v
        }
    }

    /// 1 つの出力を定義どおりに計算する。
    #[inline(always)]
    fn point(&self, oy: usize, ox: usize) -> f32 {
        let mut s = self.bias;
        for ky in 0..self.kh {
            let iy = (oy * self.p.stride[0] + ky).wrapping_sub(self.p.pad[0]);
            if iy >= self.h {
                continue;
            }
            for kx in 0..self.kw {
                let ix = (ox * self.p.stride[1] + kx).wrapping_sub(self.p.pad[1]);
                if ix < self.w {
                    s += self.src[iy * self.w + ix] * self.k[ky * self.kw + kx];
                }
            }
        }
        self.finish(s)
    }

    fn reference(&self, dst: &mut [f32]) {
        for oy in 0..self.oh {
            for ox in 0..self.ow {
                dst[oy * self.ow + ox] = self.point(oy, ox);
            }
        }
    }

    /// 横の内側 (すべての kx が入力の中にある列) を 8 列ずつまとめて計算する。端は `point`。
    #[inline(always)]
    fn fast(&self, dst: &mut [f32]) {
        let (sy, sx) = (self.p.stride[0], self.p.stride[1]);
        let (top, left) = (self.p.pad[0], self.p.pad[1]);
        // ox·sx >= left かつ ox·sx + kw - 1 - left < w となる ox の範囲 [lo, hi)
        let lo = left.div_ceil(sx).min(self.ow);
        let hi = if self.w + left >= self.kw {
            ((self.w + left - self.kw) / sx + 1).min(self.ow)
        } else {
            0
        }
        .max(lo);
        for oy in 0..self.oh {
            let row = &mut dst[oy * self.ow..(oy + 1) * self.ow];
            for (ox, v) in row.iter_mut().enumerate().take(lo) {
                *v = self.point(oy, ox);
            }
            let mut ox = lo;
            while ox + 8 <= hi {
                let mut acc = [self.bias; 8];
                for ky in 0..self.kh {
                    let iy = (oy * sy + ky).wrapping_sub(top);
                    if iy >= self.h {
                        continue;
                    }
                    let line = &self.src[iy * self.w..(iy + 1) * self.w];
                    for kx in 0..self.kw {
                        let wv = self.k[ky * self.kw + kx];
                        let base = ox * sx + kx - left;
                        if sx == 1 {
                            let xs: &[f32; 8] =
                                line[base..base + 8].try_into().expect("eight inputs");
                            for (a, &xv) in acc.iter_mut().zip(xs) {
                                *a += xv * wv;
                            }
                        } else {
                            for (t, a) in acc.iter_mut().enumerate() {
                                *a += line[base + t * sx] * wv;
                            }
                        }
                    }
                }
                for (o, &a) in row[ox..ox + 8].iter_mut().zip(&acc) {
                    *o = self.finish(a);
                }
                ox += 8;
            }
            for (x, v) in row.iter_mut().enumerate().skip(ox) {
                *v = self.point(oy, x);
            }
        }
    }
}

fn depthwise(
    args: &ConvArgs<'_>,
    out: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    let [_, c, h, w] = args.x_shape;
    let [_, _, kh, kw] = args.w_shape;
    let [_, _, oh, ow] = args.out_shape;
    let size = oh * ow;
    if size == 0 {
        return Ok(());
    }
    let task = |idx: usize, dst: &mut [f32]| -> Result<()> {
        execution.check()?;
        let ch = idx % c;
        let weights = args.weight.row(ch * kh * kw..(ch + 1) * kh * kw);
        let plane = Plane {
            src: &args.x[idx * h * w..(idx + 1) * h * w],
            h,
            w,
            k: &weights,
            kh,
            kw,
            bias: args.bias.map_or(0.0, |b| b[ch]),
            p: args.params,
            oh,
            ow,
        };
        match kernel {
            Kernel::Reference => plane.reference(dst),
            Kernel::Fast { avx2 } => fast_plane(&plane, dst, avx2),
        }
        Ok(())
    };
    parallel::try_for_each_chunk_mut(kernel.parallelism(execution), out, size, task)
}

fn fast_plane(plane: &Plane<'_>, dst: &mut [f32], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: avx2 は Kernel::fast が CPU の対応を確かめたときだけ真になる。
        unsafe { fast_plane_avx2(plane, dst) };
        return;
    }
    let _ = avx2;
    plane.fast(dst);
}

/// 同じ計算を AVX2 の命令でコンパイルしたもの (8 列の束がそのまま 1 本のベクトルになる)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fast_plane_avx2(plane: &Plane<'_>, dst: &mut [f32]) {
    plane.fast(dst);
}

#[cfg(test)]
mod tests {
    use miwake_core::Parallelism;

    use super::*;

    fn lcg(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect()
    }

    fn out_dim(size: usize, a: usize, b: usize, k: usize, s: usize) -> usize {
        (size + a + b - k) / s + 1
    }

    fn run(args: &ConvArgs<'_>, kernel: Kernel, parallelism: Parallelism) -> Vec<f32> {
        let execution = Execution {
            parallelism,
            ..Execution::default()
        };
        let mut out = vec![f32::NAN; args.out_shape.iter().product()];
        conv2d(args, &mut out, &execution, kernel).unwrap();
        out
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// 定義どおりの畳み込み (f64 で計算し、比較の目安にする)。
    fn naive(args: &ConvArgs<'_>) -> Vec<f64> {
        let [n, c, h, w] = args.x_shape;
        let [m, cg, kh, kw] = args.w_shape;
        let [_, _, oh, ow] = args.out_shape;
        let p = args.params;
        let mut out = vec![0.0; n * m * oh * ow];
        for b in 0..n {
            for o in 0..m {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut s = args.bias.map_or(0.0, |v| v[o] as f64);
                        for ci in 0..cg {
                            let ic = if p.groups == 1 { ci } else { o };
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let iy = (oy * p.stride[0] + ky) as isize - p.pad[0] as isize;
                                    let ix = (ox * p.stride[1] + kx) as isize - p.pad[1] as isize;
                                    if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                                        continue;
                                    }
                                    let xv =
                                        args.x[((b * c + ic) * h + iy as usize) * w + ix as usize];
                                    let wi = ((o * cg + ci) * kh + ky) * kw + kx;
                                    let wv = args.weight.row(wi..wi + 1)[0];
                                    s += xv as f64 * wv as f64;
                                }
                            }
                        }
                        if p.activation == Activation::Relu {
                            s = s.max(0.0);
                        }
                        out[((b * m + o) * oh + oy) * ow + ox] = s;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn convolutions_match_the_definition_on_every_path() {
        // (C, H, W, M, kh, kw, stride, pad [上, 左, 下, 右], groups)
        let cases = [
            (3, 9, 21, 5, 3, 3, [2, 2], [1, 1, 1, 1], 1),
            (3, 6, 37, 5, 3, 3, [2, 1], [1, 1, 1, 1], 1),
            (4, 6, 19, 6, 1, 1, [1, 1], [0, 0, 0, 0], 1),
            (2, 5, 17, 3, 2, 2, [1, 1], [0, 0, 1, 1], 1),
            (3, 4, 11, 2, 1, 2, [1, 1], [0, 1, 0, 1], 1),
            (6, 7, 37, 6, 3, 3, [1, 1], [1, 1, 1, 1], 6),
            (5, 8, 29, 5, 5, 5, [1, 1], [2, 2, 2, 2], 5),
            (4, 9, 33, 4, 3, 3, [2, 1], [1, 1, 1, 1], 4),
            (3, 6, 41, 3, 3, 3, [1, 2], [1, 1, 1, 1], 3),
        ];
        for (i, &(c, h, w, m, kh, kw, stride, pad, groups)) in cases.iter().enumerate() {
            let x = lcg(10 + i as u32, 2 * c * h * w);
            let weight = lcg(20 + i as u32, m * (c / groups) * kh * kw);
            let bias = lcg(30 + i as u32, m);
            for activation in [Activation::None, Activation::Relu] {
                let params = Conv2d {
                    stride,
                    pad,
                    groups,
                    activation,
                };
                let oh = out_dim(h, pad[0], pad[2], kh, stride[0]);
                let ow = out_dim(w, pad[1], pad[3], kw, stride[1]);
                let args = ConvArgs {
                    x: &x,
                    x_shape: [2, c, h, w],
                    weight: Matrix::Float(&weight),
                    w_shape: [m, c / groups, kh, kw],
                    bias: Some(&bias),
                    params: &params,
                    out_shape: [2, m, oh, ow],
                };
                let want = run(&args, Kernel::Reference, Parallelism::Auto);
                for (got, exact) in naive(&args).iter().zip(&want) {
                    assert!((got - *exact as f64).abs() < 1e-4, "case {i}");
                }
                for kernel in [Kernel::Fast { avx2: false }, Kernel::fast()] {
                    for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                        assert!(
                            same(&run(&args, kernel, parallelism), &want),
                            "case {i} {kernel:?} {parallelism:?}"
                        );
                    }
                }
            }
        }
    }
}
