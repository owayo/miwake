//! 値を並べ替えるだけの演算 (転置・連結・切り出し)。計算はしないので、ビット列はそのまま移る。

use miwake_core::{Parallelism, parallel};

use super::{for_rows, row_offset, strides};

/// NCHW の空間軸を整数倍に拡大する。各出力行は 1 つの入力行だけを読む。
pub(crate) fn resize_nearest2d(
    x: &[f32],
    shape: [usize; 4],
    scale: [usize; 2],
    out: &mut [f32],
    parallelism: Parallelism,
) {
    let [_, _, height, width] = shape;
    let [sy, sx] = scale;
    if out.is_empty() {
        return;
    }
    let out_height = height * sy;
    for_rows(out, width * sx, parallelism, |row, dst| {
        let source_row = row / out_height * height + row % out_height / sy;
        let start = source_row * width;
        let src = &x[start..start + width];
        // よく使う倍率は、幅を定数にして 1 要素を並べて書く
        match sx {
            1 => dst.copy_from_slice(src),
            2 => repeat::<2>(src, dst),
            4 => repeat::<4>(src, dst),
            8 => repeat::<8>(src, dst),
            _ => {
                for (&value, band) in src.iter().zip(dst.chunks_exact_mut(sx)) {
                    band.fill(value);
                }
            }
        }
    });
}

/// `src` の各要素を `N` 個ずつ並べて `dst` に書く。
#[inline(always)]
fn repeat<const N: usize>(src: &[f32], dst: &mut [f32]) {
    for (&value, band) in src.iter().zip(dst.as_chunks_mut::<N>().0) {
        *band = [value; N];
    }
}

/// 軸の並べ替え。出力の軸 `i` は入力の軸 `perm[i]`。
///
/// 出力の最後の 2 つの軸 (`n_a × n_b`) を 1 つの区画として写す。区画の中で入力が連続して並ぶ向き
/// (最後の軸が入力でも連続か、最後から 2 つ目の軸が連続か) を見て、連続した列をまとめて読む。
pub(crate) fn transpose(
    x: &[f32],
    shape: &[usize],
    perm: &[usize],
    out: &mut [f32],
    out_shape: &[usize],
    parallelism: Parallelism,
) {
    let rank = out_shape.len();
    if rank == 0 {
        out.copy_from_slice(x);
        return;
    }
    let in_strides = strides(shape);
    let st: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    if rank == 1 {
        // 軸が 1 つなら並べ替えは無い
        out.copy_from_slice(x);
        return;
    }
    let (n_a, n_b) = (out_shape[rank - 2], out_shape[rank - 1]);
    let (s_a, s_b) = (st[rank - 2], st[rank - 1]);
    // 区画の番号 (最後の 2 つの軸を除いた添字) から入力の位置を求めるための、前の軸の形と歩幅
    let (outer_shape, outer_strides) = (&out_shape[..rank - 1], &st[..rank - 1]);
    for_rows(out, n_a * n_b, parallelism, |r, block| {
        let base = row_offset(r, outer_shape, outer_strides);
        if s_b == 1 {
            // 最後の軸は入力でも連続: 行ごとに写す
            for (a, row) in block.chunks_exact_mut(n_b).enumerate() {
                let start = base + a * s_a;
                row.copy_from_slice(&x[start..start + n_b]);
            }
        } else if s_a == 1 {
            // 最後から 2 つ目の軸が入力で連続: 入力の連続した列 n_b 本を、1 要素ずつ交互に並べる
            match n_b {
                2 => {
                    let first = &x[base..base + n_a];
                    let second = &x[base + s_b..base + s_b + n_a];
                    let pairs = block.as_chunks_mut::<2>().0;
                    for ((pair, &p), &q) in pairs.iter_mut().zip(first).zip(second) {
                        *pair = [p, q];
                    }
                }
                _ => {
                    for b in 0..n_b {
                        let line = &x[base + b * s_b..base + b * s_b + n_a];
                        for (o, &v) in block[b..].iter_mut().step_by(n_b).zip(line) {
                            *o = v;
                        }
                    }
                }
            }
        } else {
            for (a, row) in block.chunks_exact_mut(n_b).enumerate() {
                let start = base + a * s_a;
                for (t, o) in row.iter_mut().enumerate() {
                    *o = x[start + t * s_b];
                }
            }
        }
    });
}
/// `axis` で連結して `out` に書く (全要素を書く)。大きい塊は、区切って並列に写す。
pub(crate) fn concat(
    parts: &[(&[f32], &[usize])],
    axis: usize,
    out: &mut [f32],
    out_shape: &[usize],
    parallelism: Parallelism,
) {
    /// 並列に写すときの 1 つの区切りの要素数。
    const TASK: usize = 1 << 16;
    let inner: usize = out_shape[axis + 1..].iter().product();
    // 外側の添字 1 つぶんの出力の長さ
    let block = out_shape[axis] * inner;
    if block == 0 {
        return;
    }
    for (o, dst) in out.chunks_exact_mut(block).enumerate() {
        let mut at = 0;
        for &(data, shape) in parts {
            let len = shape[axis] * inner;
            let src = &data[o * len..(o + 1) * len];
            parallel::for_each_chunk_mut(
                parallelism.when(len > TASK),
                &mut dst[at..at + len],
                TASK,
                |t, chunk| chunk.copy_from_slice(&src[t * TASK..t * TASK + chunk.len()]),
            );
            at += len;
        }
    }
}

/// `axis` の `start, start + step, ...` を切り出す (個数は出力の形)。
pub(crate) fn slice(
    x: &[f32],
    shape: &[usize],
    axis: usize,
    start: usize,
    step: usize,
    out: &mut [f32],
    out_shape: &[usize],
) {
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let (n_in, n_out) = (shape[axis], out_shape[axis]);
    for o in 0..outer {
        for t in 0..n_out {
            let src = (o * n_in + start + t * step) * inner;
            let dst = (o * n_out + t) * inner;
            out[dst..dst + inner].copy_from_slice(&x[src..src + inner]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 定義どおりの並べ替え (出力の添字ごとに入力の位置を求める)。
    fn transpose_naive(x: &[f32], shape: &[usize], perm: &[usize]) -> (Vec<f32>, Vec<usize>) {
        let out_shape: Vec<usize> = perm.iter().map(|&p| shape[p]).collect();
        let in_strides = strides(shape);
        let total: usize = out_shape.iter().product();
        let mut out = vec![0.0; total];
        for (flat, o) in out.iter_mut().enumerate() {
            let mut rest = flat;
            let mut pos = 0;
            for d in (0..out_shape.len()).rev() {
                pos += rest % out_shape[d] * in_strides[perm[d]];
                rest /= out_shape[d];
            }
            *o = x[pos];
        }
        (out, out_shape)
    }

    /// どの並べ替えでも、区画ごとの写し方 (行ごと・交互・歩幅つき) が定義と同じ値を並べる。
    #[test]
    fn every_permutation_matches_the_definition() {
        let cases: [(&[usize], &[usize]); 12] = [
            (&[5], &[0]),
            (&[3, 4], &[0, 1]),
            (&[3, 4], &[1, 0]),
            (&[2, 3, 4], &[2, 0, 1]),
            (&[2, 3, 4], &[0, 2, 1]),
            (&[2, 3, 4], &[1, 0, 2]),
            // 注意機構の頭の並べ替え
            (&[1, 7, 3, 2, 5], &[2, 0, 3, 1, 4]),
            (&[1, 2, 7, 5], &[0, 1, 3, 2]),
            (&[1, 2, 7, 5], &[0, 2, 1, 3]),
            // 2 倍のピクセルシャッフル (2 本の連続した列を交互に並べる) と、3 倍
            (&[1, 3, 2, 2, 5, 9], &[0, 1, 4, 2, 5, 3]),
            (&[2, 2, 3, 3, 4, 6], &[0, 1, 4, 2, 5, 3]),
            // 大きさ 1 の軸と、並列に分ける大きさ
            (&[1, 40, 1, 500], &[0, 3, 1, 2]),
        ];
        for (shape, perm) in cases {
            let total: usize = shape.iter().product();
            let x: Vec<f32> = (0..total).map(|v| v as f32 * 0.5 - 7.0).collect();
            let (want, out_shape) = transpose_naive(&x, shape, perm);
            for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                let mut got = vec![f32::NAN; total];
                transpose(&x, shape, perm, &mut got, &out_shape, parallelism);
                assert_eq!(got, want, "{shape:?} {perm:?} {parallelism:?}");
            }
        }
    }

    /// 連結は、軸・入力の数・並列か直列かによらず、入力を順に並べる。並列に区切る大きさを超える
    /// 塊と、長さ 0 の入力も同じ。
    #[test]
    fn concatenation_copies_every_part_in_order() {
        // (入力の形の並び, 軸)
        let cases: [(&[&[usize]], usize); 5] = [
            (&[&[2, 3], &[2, 1], &[2, 4]], 1),
            (&[&[1, 2, 5], &[3, 2, 5]], 0),
            (&[&[2, 2, 3], &[2, 2, 0], &[2, 2, 1]], 2),
            (&[&[1, 2, 300, 150], &[1, 1, 300, 150]], 1),
            (&[&[70_000], &[3]], 0),
        ];
        for (shapes, axis) in cases {
            let parts: Vec<Vec<f32>> = shapes
                .iter()
                .enumerate()
                .map(|(p, s)| {
                    let n: usize = s.iter().product();
                    (0..n).map(|i| (p * 1_000_000 + i) as f32).collect()
                })
                .collect();
            let mut out_shape = shapes[0].to_vec();
            out_shape[axis] = shapes.iter().map(|s| s[axis]).sum();
            let total: usize = out_shape.iter().product();
            // 定義: 出力の添字が、軸の上でどの入力の範囲に入るかを見る
            let inner: usize = out_shape[axis + 1..].iter().product();
            let want: Vec<f32> = (0..total)
                .map(|flat| {
                    let (o, rest) = (
                        flat / (out_shape[axis] * inner),
                        flat % (out_shape[axis] * inner),
                    );
                    let mut a = rest / inner;
                    for (data, shape) in parts.iter().zip(shapes) {
                        if a < shape[axis] {
                            return data[(o * shape[axis] + a) * inner + rest % inner];
                        }
                        a -= shape[axis];
                    }
                    unreachable!("the index is inside one of the parts")
                })
                .collect();
            let args: Vec<(&[f32], &[usize])> = parts
                .iter()
                .map(Vec::as_slice)
                .zip(shapes.iter().copied())
                .collect();
            for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                let mut got = vec![f32::NAN; total];
                concat(&args, axis, &mut got, &out_shape, parallelism);
                assert_eq!(got, want, "{shapes:?} axis {axis} {parallelism:?}");
            }
        }
    }

    #[test]
    fn nearest_resize_repeats_each_pixel() {
        for (scale, shape) in [
            ([1, 1], [1, 2, 3, 5]),
            ([2, 2], [1, 2, 3, 5]),
            ([4, 4], [2, 1, 2, 7]),
            ([8, 8], [1, 1, 3, 4]),
            ([3, 5], [1, 2, 2, 3]),
            ([2, 1], [1, 1, 3, 4]),
        ] {
            let [n, c, h, w] = shape;
            let [sy, sx] = scale;
            let x: Vec<f32> = (0..n * c * h * w).map(|v| v as f32).collect();
            for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                let mut out = vec![f32::NAN; x.len() * sy * sx];
                resize_nearest2d(&x, shape, scale, &mut out, parallelism);
                for (i, &v) in out.iter().enumerate() {
                    let (ox, oy, plane) =
                        (i % (w * sx), i / (w * sx) % (h * sy), i / (w * sx * h * sy));
                    assert_eq!(
                        v,
                        x[(plane * h + oy / sy) * w + ox / sx],
                        "{scale:?} {shape:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn transpose_concat_and_slice() {
        let x: Vec<f32> = (0..24).map(|v| v as f32).collect();
        // [2, 3, 4] → perm [2, 0, 1] → [4, 2, 3]
        let mut t = vec![0.0; 24];
        transpose(
            &x,
            &[2, 3, 4],
            &[2, 0, 1],
            &mut t,
            &[4, 2, 3],
            Parallelism::Serial,
        );
        for i in 0..4 {
            for j in 0..2 {
                for k in 0..3 {
                    assert_eq!(t[(i * 2 + j) * 3 + k], x[(j * 3 + k) * 4 + i]);
                }
            }
        }
        // [2, 1, 2] と [2, 2, 2] を軸 1 で → [2, 3, 2]
        let a = [0.0f32, 1.0, 2.0, 3.0];
        let b = [10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0];
        let mut c = [f32::NAN; 12];
        concat(
            &[(&a, &[2, 1, 2]), (&b, &[2, 2, 2])],
            1,
            &mut c,
            &[2, 3, 2],
            Parallelism::Serial,
        );
        assert_eq!(c, [0., 1., 10., 11., 12., 13., 2., 3., 14., 15., 16., 17.]);
        // [2, 3, 4] の軸 2 を 1, 3 で → [2, 3, 2]
        let mut s = vec![0.0; 12];
        slice(&x, &[2, 3, 4], 2, 1, 2, &mut s, &[2, 3, 2]);
        assert_eq!(s, [1., 3., 5., 7., 9., 11., 13., 15., 17., 19., 21., 23.]);
    }
}
