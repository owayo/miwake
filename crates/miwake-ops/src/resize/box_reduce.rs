//! 整数画像を箱で縮小する。入力の矩形の和を取り、最後に 1 回だけ丸める。
//!
//! 各辺が 128 以下の 2 のべきなら、重みは 14 ビットの固定小数で正確に表せ、
//! 横の結果を 7 ビットの小数に直しても端数を落とさない。従って畳み込みと
//! 同じ結果を、重みの表や入力の行をまたぐ窓の管理なしで求められる。

use super::{
    Alpha, EXTRA_BITS, Filter, Image, ImageBuf, IntSample, SampleType, Target, WEIGHT_BITS,
    is_large_job, pixel, vertical_band_rows,
};

/// 出力の 1 画素にまとめる入力の範囲。
pub(super) struct Block {
    width: usize,
    height: u32,
}

impl Block {
    pub(super) fn new(src: &Image, t: Target, filter: Filter, linear: bool) -> Option<Self> {
        if filter != Filter::Box || linear || t != Target::full(t.out_w, t.out_h) {
            return None;
        }
        // 最大 128² 画素。u16 の和も、u8 の色とアルファの積の和も、丸め込みで
        // u32 に収まる。u16 の色にアルファを掛けるときは畳み込みに任せる。
        match src.sample_type() {
            SampleType::F32 => return None,
            SampleType::U16 if matches!(Alpha::of(src), Alpha::Straight(_)) => return None,
            _ => {}
        }
        let side = |input: u32, output: u32| {
            let n = input / output;
            (input.is_multiple_of(output) && n.is_power_of_two() && n <= 128).then_some(n)
        };
        const { assert!(WEIGHT_BITS == 2 * EXTRA_BITS && EXTRA_BITS >= 7) }
        Some(Self {
            width: side(src.width(), t.out_w)? as usize,
            height: side(src.height(), t.out_h)?,
        })
    }

    pub(super) fn reduce(&self, src: &Image, buf: &mut ImageBuf) {
        match src.sample_type() {
            SampleType::U8 => self.run::<u8>(src, buf),
            SampleType::U16 => self.run::<u16>(src, buf),
            SampleType::F32 => unreachable!(),
        }
    }

    fn run<T: IntSample>(&self, src: &Image, buf: &mut ImageBuf) {
        match src.channels() {
            1 => self.rows::<T, 1>(src, buf),
            2 => self.rows::<T, 2>(src, buf),
            3 => self.rows::<T, 3>(src, buf),
            _ => self.rows::<T, 4>(src, buf),
        }
    }

    fn rows<T: IntSample, const N: usize>(&self, src: &Image, buf: &mut ImageBuf) {
        let parallel = is_large_job(src, buf);
        let rows = vertical_band_rows(buf.height(), src.height(), parallel);
        let stride = buf.stride();
        let width = buf.width() as usize;
        let row = |y| pixel::cast::<T>(src.row(y)).as_chunks::<N>().0;
        let shift = self.width.trailing_zeros() + self.height.trailing_zeros();
        pixel::for_each_band(buf, rows, parallel, |y0, band| {
            // 束を処理する関数の中で N を使い、グレーと RGB のアルファ処理を省く。
            let alpha = match N {
                1 | 3 => Alpha::None,
                _ => Alpha::of(src),
            };
            let outs = (y0..).zip(band.chunks_exact_mut(stride));
            if self.width == 2 && self.height == 2 {
                // よく使う半分への縮小。2 行から直接 4 画素を読むと作業行も要らない。
                for (y, out) in outs {
                    let top = row(2 * y).as_chunks::<2>().0;
                    let bottom = row(2 * y + 1).as_chunks::<2>().0;
                    let out = pixel::cast_mut::<T>(out).as_chunks_mut::<N>().0;
                    for ((o, a), b) in out.iter_mut().zip(top).zip(bottom) {
                        let mut sum = [0; N];
                        add(&mut sum, a, alpha);
                        add(&mut sum, b, alpha);
                        *o = finish(sum, 2, alpha);
                    }
                }
                return;
            }
            let mut sums = vec![[0; N]; width];
            for (y, out) in outs {
                sums.fill([0; N]);
                for sy in y * self.height..(y + 1) * self.height {
                    let input = row(sy);
                    // 1/4 も幅を定数にして、連続する 4 画素の和をまとめて計算する。
                    if self.width == 4 {
                        for (sum, group) in sums.iter_mut().zip(input.as_chunks::<4>().0) {
                            add(sum, group, alpha);
                        }
                    } else {
                        for (sum, group) in sums.iter_mut().zip(input.chunks_exact(self.width)) {
                            add(sum, group, alpha);
                        }
                    }
                }
                let out = pixel::cast_mut::<T>(out).as_chunks_mut::<N>().0;
                for (o, &sum) in out.iter_mut().zip(&sums) {
                    *o = finish(sum, shift, alpha);
                }
            }
        });
    }
}

#[inline]
fn add<T: IntSample, const N: usize>(sum: &mut [u32; N], group: &[[T; N]], alpha: Alpha) {
    for p in group {
        for c in 0..N {
            let v = p[c].get();
            sum[c] += match alpha {
                Alpha::Straight(i) if c != i => v * p[i].get(),
                _ => v,
            };
        }
    }
}

#[inline]
fn finish<T: IntSample, const N: usize>(sum: [u32; N], shift: u32, alpha: Alpha) -> [T; N] {
    let mean = |s: u32| {
        let rounded = s + (1 << shift) / 2;
        // 色とアルファの積はここに渡らない。u8 の 256 画素までの和は
        // 丸めても u16 に収まるので、まとめてシフトできる要素数が倍になる。
        if T::MAX == 255 && shift <= 8 {
            (rounded as u16 >> shift) as u32
        } else {
            rounded >> shift
        }
    };
    std::array::from_fn(|c| {
        T::from_u32(match alpha {
            Alpha::Straight(i) if c != i => {
                // 丸めたアルファが 0 なら色も 0。それ以外は丸める前の和で割る。
                if mean(sum[i]) == 0 {
                    0
                } else {
                    (sum[c] + sum[i] / 2) / sum[i]
                }
            }
            Alpha::Premultiplied(i) => mean(sum[c]).min(mean(sum[i])),
            _ => mean(sum[c]),
        })
    })
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat};

    use super::*;
    use crate::resize::{
        Axes, Fit, ResizeOptions, Weights, resample_int, resize_exact, target_for,
    };
    use crate::testutil;

    fn check(src: &Image, w: u32, h: u32) {
        assert!(Block::new(src, Target::full(w, h), Filter::Box, false).is_some());
        // 比較用に通常の固定小数の畳み込みを直接呼ぶ。
        let axis = |input: u32, output: u32| {
            (input != output)
                .then(|| Weights::new(input, output.into(), 0, output, Filter::Box).unwrap())
        };
        let horizontal = axis(src.width(), w);
        let vertical = axis(src.height(), h);
        let axes = Axes {
            h: horizontal.as_ref(),
            v: vertical.as_ref(),
        };
        let mut expected = ImageBuf::new(w, h, src.format()).unwrap();
        match src.sample_type() {
            SampleType::U8 => resample_int::<u8>(src, &axes, &mut expected),
            SampleType::U16 => resample_int::<u16>(src, &axes, &mut expected),
            SampleType::F32 => unreachable!(),
        }
        let out = resize_exact(src, w, h, Filter::Box).unwrap();
        assert!(
            out.same_pixels(&expected.into_image()),
            "{:?} {}x{} -> {w}x{h}",
            src.format(),
            src.width(),
            src.height()
        );
    }

    #[test]
    fn exact_blocks_match_convolution() {
        for (x, y) in [(2, 2), (4, 4), (8, 16), (128, 1), (1, 128), (128, 128)] {
            for layout in Layout::ALL {
                for sample in [SampleType::U8, SampleType::U16] {
                    let format = PixelFormat::new(sample, layout);
                    let src = testutil::noise_with_edges(3 * x, 5 * y, format, 71);
                    if sample == SampleType::U8 || !layout.has_alpha() {
                        check(&src, 3, 5);
                        check(&testutil::strided(&src), 3, 5);
                    }
                    if layout.has_alpha() {
                        // 色がアルファを超える入力も含め、丸めた後の上限を確認する。
                        check(&testutil::strided(&src.with_premultiplied(true)), 3, 5);
                    }
                }
            }
        }
    }

    #[test]
    fn straight_alpha_rounds_only_at_the_end() {
        // 4 画素のアルファの和が 0、1、2 の順。最後の色は 2 色の平均がちょうど半分。
        let img = testutil::from_fn::<u8>(6, 2, Layout::Rgba, |x, y, c| match (x, y) {
            (2 | 4, 0) => [220, 3, 0, 1][c],
            (5, 1) => [221, 6, 255, 1][c],
            _ => [100, 100, 100, 0][c],
        });
        check(&img, 3, 1);
        let out = resize_exact(&img, 3, 1, Filter::Box).unwrap();
        assert_eq!(
            testutil::bytes(&out),
            [0, 0, 0, 0, 0, 0, 0, 0, 221, 5, 128, 1]
        );
        let full = testutil::from_fn::<u8>(128, 128, Layout::Rgba, |_, _, _| 255);
        check(&full, 8, 8);
        check(&full, 8, 4);
        check(&full, 1, 1);
    }

    #[test]
    fn strided_blocks_cross_band_boundaries() {
        let src = testutil::strided(&testutil::noise_u8(516, 524, Layout::Bgra, 13));
        testutil::with_threads(4, || {
            check(&src, 258, 262);
            check(&src, 129, 131);
        });
    }

    #[test]
    fn other_scales_and_formats_keep_convolution() {
        let src = testutil::noise_u8(768, 16, Layout::Gray, 1);
        let t = Target::full(384, 8);
        for (w, h) in [(380, 8), (384, 7), (256, 8), (3, 8), (1536, 8)] {
            assert!(Block::new(&src, Target::full(w, h), Filter::Box, false).is_none());
        }
        let opts = ResizeOptions::size(192, 8).unwrap().with_fit(Fit::Cover);
        let crop = target_for(&src, &opts).unwrap();
        assert!(Block::new(&src, crop, Filter::Box, false).is_none());
        assert!(Block::new(&src, t, Filter::Bilinear, false).is_none());
        assert!(Block::new(&src, t, Filter::Box, true).is_none());
        for sample in [SampleType::U16, SampleType::F32] {
            let src = testutil::noise(768, 16, PixelFormat::new(sample, Layout::Rgba), 3);
            assert!(Block::new(&src, t, Filter::Box, false).is_none());
        }
    }
}
