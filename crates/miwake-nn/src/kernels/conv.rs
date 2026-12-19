//! 2 次元の畳み込み (NCHW)。
//!
//! 通常の畳み込み (groups = 1) は、重み `[M, C·kh·kw]` と、入力を im2col で並べた行列 `[C·kh·kw, oh·ow]`
//! の積にする (1×1、ストライド 1、埋め草なしなら入力そのものが行列)。im2col の行列は作らず、積の中で
//! 入力から直接読む。各出力は、バイアスから始めて `(c, ky, kx)` の順に積を足す。埋め草の位置は
//! 0 を掛けた積として足す。
//!
//! depthwise (groups = C = M) は、各出力をバイアスから始めて `(ky, kx)` の順に、入力の中にある位置の
//! 積だけを足す。埋め草の位置を飛ばしても、0 を掛けた積を足しても、違うのは厳密な 0 の符号だけ。

use std::borrow::Cow;

use miwake_core::{Execution, Result, parallel};

use super::gemm::{self, Gemm, Im2col, Matrix, Rhs, RhsKind, relu};
use super::{Kernel, widen};
use crate::op::{Activation, Conv2d};

/// 畳み込みの引数。形は `[N, C, H, W]`、重みは `[M, C / groups, kh, kw]`。
///
/// `shared` ([`conv2d`]) は、行列の積の帯を共有する領域 ([`shared_len`] 要素以上。中身は決まって
/// いなくてよい)。足りなければ、その場で確保する。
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
    shared: &mut [f32],
) -> Result<()> {
    if args.params.groups > 1 {
        return depthwise(args, out, execution, kernel);
    }
    let [n, c, h, w] = args.x_shape;
    let [m, _, kh, kw] = args.w_shape;
    let [_, _, oh, ow] = args.out_shape;
    let p = args.params;
    let pointwise = pointwise([kh, kw], p);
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
            shared,
        )?;
    }
    Ok(())
}

/// 入力をそのまま行列の積の右辺として読める畳み込みか (1×1 の窓で、間引きも埋め草も無い)。
fn pointwise(kernel: [usize; 2], p: &Conv2d) -> bool {
    kernel == [1, 1] && p.stride == [1, 1] && p.pad == [0; 4]
}

/// 畳み込みが、行列の積の帯を共有するために要る領域の要素数 ([`conv2d`] の `shared`)。形は、入力、
/// 重み、出力。depthwise (`groups > 1`) と、帯を共有しない大きさの畳み込みは 0。
pub(crate) fn shared_len(
    x_shape: [usize; 4],
    w_shape: [usize; 4],
    out_shape: [usize; 4],
    p: &Conv2d,
) -> usize {
    if p.groups > 1 {
        return 0;
    }
    let [_, c, _, _] = x_shape;
    let [m, _, kh, kw] = w_shape;
    let [_, _, oh, ow] = out_shape;
    let kind = match pointwise([kh, kw], p) {
        true => RhsKind::Dense,
        false => RhsKind::Im2col,
    };
    gemm::shared_len(m, c * kh * kw, oh * ow, kind)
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

    /// 横の両端に 1 列ずつ埋め草がある 3×3 の畳み込み。左右の端は有効な 2 列だけを使う。
    /// 縦の範囲は 1 行ごとに決め、端も内側も同じ行と重みを同じ順に読む。
    #[inline(always)]
    fn three_by_three(&self, dst: &mut [f32]) {
        let weights = self.k.as_chunks::<3>().0;
        let w = self.w;
        for (oy, row) in dst.chunks_exact_mut(w).enumerate() {
            let y = oy * self.p.stride[0];
            let skip = self.p.pad[0].saturating_sub(y).min(3);
            let first = y.saturating_sub(self.p.pad[0]).min(self.h);
            let n = (3 - skip).min(self.h - first);
            let lines = &self.src[first * w..(first + n) * w];
            let taps = &weights[skip..skip + n];
            let (mut left, mut right) = (self.bias, self.bias);
            for (line, &[a, b, c]) in lines.chunks_exact(w).zip(taps) {
                left += line[0] * b;
                left += line[1] * c;
                right += line[w - 2] * a;
                right += line[w - 1] * b;
            }
            row[0] = self.finish(left);
            row[w - 1] = self.finish(right);
            let mut x = 1;
            while x + 32 < w {
                self.three_block::<32>(lines, taps, x, row);
                x += 32;
            }
            if x + 16 < w {
                self.three_block::<16>(lines, taps, x, row);
                x += 16;
            }
            if x + 8 < w {
                self.three_block::<8>(lines, taps, x, row);
                x += 8;
            }
            if x < w - 1 {
                self.three_block::<8>(lines, taps, w - 9, row);
            }
        }
    }

    #[inline(always)]
    fn three_block<const N: usize>(
        &self,
        lines: &[f32],
        taps: &[[f32; 3]],
        x: usize,
        row: &mut [f32],
    ) {
        let mut sums = [self.bias; N];
        for (line, weights) in lines.chunks_exact(self.w).zip(taps) {
            let window = &line[x - 1..x + N + 1];
            for (kx, &weight) in weights.iter().enumerate() {
                for i in 0..N {
                    sums[i] += window[kx + i] * weight;
                }
            }
        }
        row[x..x + N].copy_from_slice(&sums.map(|s| self.finish(s)));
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

    /// 横の内側の列の範囲 `[lo, hi)`。この範囲の出力は、すべての kx が入力の中にある
    /// (`ox·sx >= left` かつ `ox·sx + kw - 1 - left < w`)。
    fn interior(&self) -> (usize, usize) {
        let sx = self.p.stride[1];
        let left = self.p.pad[1];
        let lo = left.div_ceil(sx).min(self.ow);
        let hi = if self.w + left >= self.kw {
            ((self.w + left - self.kw) / sx + 1).min(self.ow)
        } else {
            0
        }
        .max(lo);
        (lo, hi)
    }

    /// 行 `oy` の、列 `ox` から 8 列の出力。8 列とも横の内側にあること。
    #[inline(always)]
    fn eight(&self, oy: usize, ox: usize) -> [f32; 8] {
        let (sy, sx) = (self.p.stride[0], self.p.stride[1]);
        let (top, left) = (self.p.pad[0], self.p.pad[1]);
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
                    let xs: &[f32; 8] = line[base..base + 8].try_into().expect("eight inputs");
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
        acc.map(|a| self.finish(a))
    }

    /// 行 `oy` の横の内側 `[lo, hi)` を 8 列ずつ計算して `row` に書き、計算を終えた列の次の位置を
    /// 返す。8 列に満たない端数は、最後の 8 列をもう一度計算して埋める (重なる列には同じ値を書く)。
    /// 内側が 8 列に満たなければ何も計算せずに `lo` を返す。
    #[inline(always)]
    fn span(&self, oy: usize, lo: usize, hi: usize, row: &mut [f32]) -> usize {
        if hi - lo < 8 {
            return lo;
        }
        let mut ox = lo;
        while ox + 8 <= hi {
            row[ox..ox + 8].copy_from_slice(&self.eight(oy, ox));
            ox += 8;
        }
        if ox < hi {
            row[hi - 8..hi].copy_from_slice(&self.eight(oy, hi - 8));
        }
        hi
    }

    /// 横の内側 (すべての kx が入力の中にある列) をまとめて計算する。端は `point`。
    /// `span(行, lo, hi, 出力の行)` は内側を計算して、計算を終えた列の次の位置を返す。
    #[inline(always)]
    fn fast(
        &self,
        dst: &mut [f32],
        span: impl Fn(&Self, usize, usize, usize, &mut [f32]) -> usize,
    ) {
        if self.kh == 3
            && self.kw == 3
            && self.w >= 10
            && self.ow == self.w
            && self.p.stride[1] == 1
            && self.p.pad[1] == 1
        {
            self.three_by_three(dst);
            return;
        }
        let (lo, hi) = self.interior();
        for oy in 0..self.oh {
            let row = &mut dst[oy * self.ow..(oy + 1) * self.ow];
            for (ox, v) in row.iter_mut().enumerate().take(lo) {
                *v = self.point(oy, ox);
            }
            let done = span(self, oy, lo, hi, row);
            for (ox, v) in row.iter_mut().enumerate().skip(done) {
                *v = self.point(oy, ox);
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
    // f16 の重みは、ここで 1 度だけ広げる (面ごとに広げ直さない)
    let weights: Cow<'_, [f32]> = match args.weight {
        Matrix::Float(values) => Cow::Borrowed(values),
        Matrix::Half(values) => Cow::Owned(widen::to_vec(values, kernel)),
    };
    let task = |idx: usize, dst: &mut [f32]| -> Result<()> {
        execution.check()?;
        let ch = idx % c;
        let plane = Plane {
            src: &args.x[idx * h * w..(idx + 1) * h * w],
            h,
            w,
            k: &weights[ch * kh * kw..(ch + 1) * kh * kw],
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
        unsafe { x86::plane(plane, dst) };
        return;
    }
    let _ = avx2;
    plane.fast(dst, Plane::span);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{Activation, Plane};

    /// AVX2 の命令でコンパイルした 1 枚の計算。横のストライドが 1 なら、内側を 64 列ずつ
    /// (8 本のベクトル) 計算する。ほかは 8 列ずつの計算をそのままコンパイルする。
    ///
    /// # Safety
    ///
    /// CPU が AVX2 を持つこと。
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn plane(plane: &Plane<'_>, dst: &mut [f32]) {
        if plane.p.stride[1] == 1 {
            // SAFETY: AVX2 は呼び出し側が確かめた。span の前提は fast が渡す内側の範囲で成り立つ。
            plane.fast(dst, |p, oy, lo, hi, row| unsafe {
                span(p, oy, lo, hi, row)
            });
        } else {
            plane.fast(dst, Plane::span);
        }
    }

    /// 行 `oy` の横の内側 `[lo, hi)` を、64 列ずつ、残りを 32・16・8 列ずつ計算する
    /// ([`Plane::span`] と同じ値を書く)。1 つの出力は、バイアスから始めて `(ky, kx)` の順に積を 1 つずつ足す (積と和は
    /// 別々に丸める)。64 列ずつにするのは、足し算の鎖を 8 本並べて進めるため。
    ///
    /// # Safety
    ///
    /// CPU が AVX2 を持つこと。横のストライドが 1 で、`[lo, hi)` が [`Plane::interior`] の範囲に
    /// 入ること。
    #[target_feature(enable = "avx2")]
    unsafe fn span(p: &Plane<'_>, oy: usize, lo: usize, hi: usize, row: &mut [f32]) -> usize {
        let left = p.p.pad[1];
        // 読む範囲: 列 ox - left + kx (lo <= ox < hi、kx < kw) が入力の行の中にあること
        assert!(p.p.stride[1] == 1 && lo <= hi && hi <= row.len());
        assert!(lo == hi || (lo >= left && hi + p.kw <= p.w + left + 1));
        assert!(p.src.len() >= p.h * p.w && p.k.len() >= p.kh * p.kw);
        if hi - lo < 8 {
            return lo;
        }
        let out = row.as_mut_ptr();
        let mut ox = lo;
        // SAFETY: どの block も、[lo, hi) の中の列だけを読み書きする。
        unsafe {
            while ox + 64 <= hi {
                block::<8>(p, oy, ox, out.add(ox));
                ox += 64;
            }
            if ox + 32 <= hi {
                block::<4>(p, oy, ox, out.add(ox));
                ox += 32;
            }
            if ox + 16 <= hi {
                block::<2>(p, oy, ox, out.add(ox));
                ox += 16;
            }
            while ox + 8 <= hi {
                block::<1>(p, oy, ox, out.add(ox));
                ox += 8;
            }
            if ox < hi {
                block::<1>(p, oy, hi - 8, out.add(hi - 8));
            }
        }
        hi
    }

    /// 行 `oy` の列 `ox` から `8·V` 列の出力を `out` に書く。
    ///
    /// # Safety
    ///
    /// CPU が AVX2 を持つこと。`ox` から `8·V` 列が横の内側にあり ([`span`] の前提)、`out` から
    /// `8·V` 要素を書けること。
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn block<const V: usize>(p: &Plane<'_>, oy: usize, ox: usize, out: *mut f32) {
        let (sy, top, left) = (p.p.stride[0], p.p.pad[0], p.p.pad[1]);
        let mut acc = [_mm256_set1_ps(p.bias); V];
        for ky in 0..p.kh {
            let iy = (oy * sy + ky).wrapping_sub(top);
            if iy >= p.h {
                continue;
            }
            // SAFETY: iy < h。列 ox - left + kx + 8·V - 1 は入力の行の中 (span の前提)。重みは kh·kw 個。
            unsafe {
                let line = p.src.as_ptr().add(iy * p.w + ox - left);
                for kx in 0..p.kw {
                    let weight = _mm256_set1_ps(*p.k.get_unchecked(ky * p.kw + kx));
                    for (v, a) in acc.iter_mut().enumerate() {
                        let x = _mm256_loadu_ps(line.add(kx + 8 * v));
                        *a = _mm256_add_ps(*a, _mm256_mul_ps(x, weight));
                    }
                }
            }
        }
        let relu = p.p.activation == Activation::Relu;
        let zero = _mm256_setzero_ps();
        for (v, &a) in acc.iter().enumerate() {
            // `x > 0` なら `x`、それ以外 (`-0`、NaN を含む) は `+0` (maxps は比較が偽なら第 2 引数)
            let value = if relu { _mm256_max_ps(a, zero) } else { a };
            // SAFETY: out から 8·V 要素を書ける。
            unsafe { _mm256_storeu_ps(out.add(8 * v), value) };
        }
    }
}
#[cfg(test)]
mod tests {
    use miwake_core::Parallelism;

    use super::*;
    use crate::kernels::testutil::{fast_kernels, lcg, same_bits};

    fn out_dim(size: usize, a: usize, b: usize, k: usize, s: usize) -> usize {
        (size + a + b - k) / s + 1
    }

    fn run(args: &ConvArgs<'_>, kernel: Kernel, parallelism: Parallelism) -> Vec<f32> {
        let execution = Execution {
            parallelism,
            ..Execution::default()
        };
        let mut out = vec![f32::NAN; args.out_shape.iter().product()];
        // 帯を共有する領域は、汚したまま渡す (結果は中身によらない)
        let len = shared_len(args.x_shape, args.w_shape, args.out_shape, args.params);
        let mut shared = vec![f32::NAN; len];
        conv2d(args, &mut out, &execution, kernel, &mut shared).unwrap();
        out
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
            // 3×3 の内側が 8 列ちょうど、または最後の 8 列を重ねる場合。縦は埋め草だけの行も含む。
            (3, 1, 10, 3, 3, 3, [1, 1], [4, 1, 3, 1], 3),
            (3, 3, 11, 3, 3, 3, [1, 1], [1, 1, 1, 1], 3),
            (3, 7, 26, 3, 3, 3, [2, 1], [0, 1, 2, 1], 3),
            (3, 6, 80, 3, 3, 3, [1, 1], [1, 1, 1, 1], 3),
            (5, 8, 29, 5, 5, 5, [1, 1], [2, 2, 2, 2], 5),
            (4, 9, 33, 4, 3, 3, [2, 1], [1, 1, 1, 1], 4),
            (3, 6, 41, 3, 3, 3, [1, 2], [1, 1, 1, 1], 3),
            // ストライド 2 の帯の右端が入力の端に一致する場合と、行をまたぐ場合。
            (2, 5, 63, 4, 3, 3, [2, 2], [1, 2, 1, 0], 1),
            (2, 7, 99, 5, 3, 3, [2, 2], [1, 1, 1, 1], 1),
            // 1 本の帯が何行もまたがり、窓の端と末尾の列に埋め草が入る場合。
            (17, 5, 7, 4, 3, 3, [1, 2], [1, 1, 1, 1], 1),
            (7, 5, 4, 4, 2, 2, [1, 3], [0, 0, 1, 2], 1),
            // depthwise の横の内側が 64 列の束・8 列の束・重ねた最後の 8 列に分かれる幅
            (3, 5, 150, 3, 3, 3, [1, 1], [1, 1, 1, 1], 3),
            (2, 9, 80, 2, 7, 7, [1, 1], [3, 3, 3, 3], 2),
            (2, 2, 70, 2, 1, 7, [1, 1], [0, 3, 0, 3], 2),
            (2, 9, 131, 2, 3, 3, [2, 1], [1, 1, 1, 1], 2),
            // 内側がちょうど 64 列・72 列、8 列に満たない幅、内側が無い幅
            (2, 3, 66, 2, 3, 3, [1, 1], [1, 1, 1, 1], 2),
            (2, 3, 74, 2, 3, 3, [1, 1], [1, 1, 1, 1], 2),
            (2, 4, 6, 2, 3, 3, [1, 1], [1, 1, 1, 1], 2),
            (2, 4, 2, 2, 5, 5, [1, 1], [2, 2, 2, 2], 2),
            // 埋め草が片側だけ・核より広い入力の端
            (2, 4, 90, 2, 3, 5, [1, 1], [0, 4, 2, 0], 2),
            // 出力のチャネルが多く、行もタスクに分ける (帯を共有する) 畳み込み
            (3, 5, 37, 131, 1, 1, [1, 1], [0, 0, 0, 0], 1),
            (2, 4, 19, 150, 3, 3, [1, 1], [1, 1, 1, 1], 1),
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
                for kernel in fast_kernels() {
                    for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                        assert!(
                            same_bits(&run(&args, kernel, parallelism), &want),
                            "case {i} {kernel:?} {parallelism:?}"
                        );
                    }
                }
            }
        }
    }
}
