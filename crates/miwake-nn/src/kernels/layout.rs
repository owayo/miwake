//! 値を並べ替えるだけの演算 (転置・連結・切り出し)。計算はしないので、ビット列はそのまま移る。

use miwake_core::Parallelism;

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
        for (&value, band) in x[start..start + width].iter().zip(dst.chunks_exact_mut(sx)) {
            band.fill(value);
        }
    });
}

/// 軸の並べ替え。出力の軸 `i` は入力の軸 `perm[i]`。
pub(crate) fn transpose(
    x: &[f32],
    shape: &[usize],
    perm: &[usize],
    out: &mut [f32],
    out_shape: &[usize],
    parallelism: Parallelism,
) {
    let Some(&inner) = out_shape.last() else {
        out.copy_from_slice(x);
        return;
    };
    let in_strides = strides(shape);
    let st: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    let step = st[st.len() - 1];
    for_rows(out, inner, parallelism, |r, row| {
        let base = row_offset(r, out_shape, &st);
        for (t, o) in row.iter_mut().enumerate() {
            *o = x[base + t * step];
        }
    });
}

/// `axis` で連結する。
pub(crate) fn concat(
    parts: &[(&[f32], &[usize])],
    axis: usize,
    out: &mut [f32],
    out_shape: &[usize],
) {
    let outer: usize = out_shape[..axis].iter().product();
    let inner: usize = out_shape[axis + 1..].iter().product();
    let row = out_shape[axis] * inner;
    let mut at = 0;
    for &(data, shape) in parts {
        let len = shape[axis] * inner;
        for o in 0..outer {
            out[o * row + at..o * row + at + len].copy_from_slice(&data[o * len..(o + 1) * len]);
        }
        at += len;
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
        let mut c = vec![0.0; 12];
        concat(&[(&a, &[2, 1, 2]), (&b, &[2, 2, 2])], 1, &mut c, &[2, 3, 2]);
        assert_eq!(c, [0., 1., 10., 11., 12., 13., 2., 3., 14., 15., 16., 17.]);
        // [2, 3, 4] の軸 2 を 1, 3 で → [2, 3, 2]
        let mut s = vec![0.0; 12];
        slice(&x, &[2, 3, 4], 2, 1, 2, &mut s, &[2, 3, 2]);
        assert_eq!(s, [1., 3., 5., 7., 9., 11., 13., 15., 17., 19., 21., 23.]);
    }
}
