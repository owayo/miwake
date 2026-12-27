//! 矩形内の平均色、近い色名、条件を満たす画素数を求める。

use miwake_core::{
    Error, ErrorKind, Image, Layout, Parallelism, Rect, Result, Sample, SampleType, parallel,
};
use rayon::prelude::*;

use crate::color::{depth, f32_to_u8, over_alpha, over_alpha_f32, u16_to_u8, unpremultiply};
use crate::pixel;

const PALETTE: [(&str, [u8; 3]); 19] = [
    ("white", [255, 255, 255]),
    ("olive", [128, 128, 0]),
    ("yellow", [255, 255, 0]),
    ("fuchsia", [255, 0, 255]),
    ("silver", [192, 192, 192]),
    ("aqua", [0, 255, 255]),
    ("lime", [0, 255, 0]),
    ("red", [255, 0, 0]),
    ("gray", [128, 128, 128]),
    ("blue", [0, 0, 255]),
    ("green", [0, 128, 0]),
    ("purple", [128, 0, 128]),
    ("black", [0, 0, 0]),
    ("navy", [0, 0, 128]),
    ("teal", [0, 128, 128]),
    ("maroon", [128, 0, 0]),
    ("orange", [255, 165, 0]),
    ("lightcoral", [240, 128, 128]),
    ("limegreen", [50, 205, 50]),
];

fn clipped_axis(start: i32, length: i32, bound: u32) -> Option<(u32, u32)> {
    let from = i64::from(start).max(0);
    let to = (i64::from(start) + i64::from(length)).min(i64::from(bound));
    (from < to).then(|| (from as u32, (to - from) as u32))
}

fn check_levels(levels: u32) -> Result<()> {
    if !(2..=256).contains(&levels) {
        return Err(Error::invalid("levels must be between 2 and 256"));
    }
    Ok(())
}

fn quantize(value: u8, levels: u32) -> u8 {
    if levels == 256 {
        return value;
    }
    let steps = levels - 1;
    let index = (u32::from(value) * steps + 127) / 255;
    ((index * 255 + steps / 2) / steps) as u8
}

/// 画像と重なる部分のビューを返す。
fn clipped_region(
    img: &Image,
    (x, y, width, height): (i32, i32, i32, i32),
) -> Result<Option<Image>> {
    let (Some((x, w)), Some((y, h))) = (
        clipped_axis(x, width, img.width()),
        clipped_axis(y, height, img.height()),
    ) else {
        return Ok(None);
    };
    img.crop(Rect::new(x, y, w, h)).map(Some)
}

fn sample(
    img: &Image,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    levels: u32,
) -> Result<Option<[u8; 3]>> {
    check_levels(levels)?;
    let Some(region) = clipped_region(img, (x, y, width, height))? else {
        return Ok(None);
    };
    let rgb = depth(&unpremultiply(&region)?, SampleType::U8)?;
    let (w, h) = (rgb.width(), rgb.height());
    let [r, g, b] = rgb.layout().rgb_indices().unwrap_or([0; 3]);
    let mut sums = [0u128; 3];
    for y in 0..h {
        let mut row = [0u64; 3];
        for p in rgb.row(y).chunks_exact(rgb.channels()) {
            row[0] += u64::from(p[r]);
            row[1] += u64::from(p[g]);
            row[2] += u64::from(p[b]);
        }
        for (sum, v) in sums.iter_mut().zip(row) {
            *sum += u128::from(v);
        }
    }
    let count = u128::from(w) * u128::from(h);
    Ok(Some(sums.map(|sum| quantize((sum / count) as u8, levels))))
}

/// 指定した矩形の平均色を大文字の `#RRGGBB` で返す。画像と交わらなければ空文字を返す。
pub fn color_at(
    img: &Image,
    x: i32,
    y: i32,
    (width, height): (i32, i32),
    levels: u32,
) -> Result<String> {
    Ok(sample(img, x, y, width, height, levels)?
        .map_or_else(String::new, |[r, g, b]| format!("#{r:02X}{g:02X}{b:02X}")))
}

/// 矩形内で RGB の全成分が下限以上かつ上限以下の画素数を返す。
/// 座標と非乗算の 8 bit RGB への変換は [`color_at`] と同じ。画像外は数えない。
pub fn count_color(
    img: &Image,
    rect: (i32, i32, i32, i32),
    lower: [u8; 3],
    upper: [u8; 3],
) -> Result<u64> {
    if (0..3).any(|c| lower[c] > upper[c]) {
        return Err(Error::invalid(
            "lower must not exceed upper in any RGB channel",
        ));
    }
    let Some(region) = clipped_region(img, rect)? else {
        return Ok(0);
    };
    // 元の深度で非乗算に戻してから 8 bit に丸める。必要な変換は領域ごとに選ぶ。
    let alpha = region
        .layout()
        .alpha_index()
        .filter(|_| region.format().premultiplied);
    Ok(match (region.sample_type(), alpha) {
        (SampleType::U8, None) => count_samples(&region, lower, upper, |p: &[u8], c| p[c]),
        (SampleType::U16, None) => count_samples(&region, lower, upper, |p, c| u16_to_u8(p[c])),
        (SampleType::F32, None) => count_samples(&region, lower, upper, |p, c| f32_to_u8(p[c])),
        (SampleType::U8, Some(a)) => {
            count_samples(&region, lower, upper, |p, c| over_alpha(p[c], p[a]))
        }
        (SampleType::U16, Some(a)) => count_samples(&region, lower, upper, |p, c| {
            u16_to_u8(over_alpha(p[c], p[a]))
        }),
        (SampleType::F32, Some(a)) => count_samples(&region, lower, upper, |p, c| {
            f32_to_u8(over_alpha_f32(p[c], p[a]))
        }),
    })
}

fn count_samples<T: Sample>(
    img: &Image,
    mut lower: [u8; 3],
    mut upper: [u8; 3],
    sample: impl Fn(&[T], usize) -> u8 + Sync,
) -> u64 {
    // 色の範囲をメモリ上の順にそろえる。グレーは 3 成分の範囲の共通部分で 1 回だけ判定する。
    if matches!(img.layout(), Layout::Bgr | Layout::Bgra) {
        lower.reverse();
        upper.reverse();
    }
    let gray = lower[0].max(lower[1]).max(lower[2])..=upper[0].min(upper[1]).min(upper[2]);
    let matches_gray = |p: &[T]| gray.contains(&sample(p, 0));
    // u8 をそのまま比べるときは 3 色とも分岐せずに判定する。
    // 除算や深度の変換が必要なら、範囲外と分かった後のチャネルは読まない。
    let direct = img.sample_type() == SampleType::U8 && !img.format().premultiplied;
    let matches_color = |p: &[T]| {
        let inside = |c: usize| sample(p, c).wrapping_sub(lower[c]) <= upper[c] - lower[c];
        if direct {
            inside(0) & inside(1) & inside(2)
        } else {
            inside(0) && inside(1) && inside(2)
        }
    };
    let count_row = |y| {
        let row: &[T] = pixel::cast(img.row(y));
        let count = match img.channels() {
            1 => row
                .as_chunks::<1>()
                .0
                .iter()
                .filter(|p| matches_gray(*p))
                .count(),
            2 => row
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|p| matches_gray(*p))
                .count(),
            3 => row
                .as_chunks::<3>()
                .0
                .iter()
                .filter(|p| matches_color(*p))
                .count(),
            4 => row
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| matches_color(*p))
                .count(),
            _ => unreachable!("an image has one to four channels"),
        };
        count as u64
    };
    let rows = 0..img.height();
    if img.height() > 1
        && pixel::is_large(img.pixel_count())
        && parallel::thread_count_hint(Parallelism::Auto) > 1
    {
        parallel::install(|| {
            rows.into_par_iter()
                .with_min_len(pixel::default_band_rows(img.width()))
                .map(&count_row)
                .sum()
        })
    } else {
        rows.map(count_row).sum()
    }
}

fn nearest<S: AsRef<str>>(rgb: [u8; 3], palette: &[(S, [u8; 3])]) -> &str {
    palette
        .iter()
        .min_by_key(|(_, color)| {
            rgb.iter()
                .zip(color)
                .map(|(&v, &c)| (i32::from(v) - i32::from(c)).pow(2))
                .sum::<i32>()
        })
        .map_or("", |(name, _)| name.as_ref())
}

fn check_palette(palette: Option<&[(String, [u8; 3])]>) -> Result<()> {
    if let Some(colors) = palette
        && (colors.is_empty() || colors.iter().any(|(name, _)| name.is_empty()))
    {
        return Err(Error::invalid(
            "palette must contain colors with nonempty names",
        ));
    }
    Ok(())
}

fn label(rgb: [u8; 3], palette: Option<&[(String, [u8; 3])]>) -> &str {
    match palette {
        Some(colors) => nearest(rgb, colors),
        None => nearest(rgb, &PALETTE),
    }
}

/// 平均色との RGB 距離が最小の色名を返す。同距離ならパレットで先にある色を採る。
pub fn color_name_at(
    img: &Image,
    x: i32,
    y: i32,
    (width, height): (i32, i32),
    levels: u32,
    palette: Option<&[(String, [u8; 3])]>,
    quiet: bool,
) -> Result<String> {
    check_palette(palette)?;
    let rgb = match sample(img, x, y, width, height, levels) {
        Ok(Some(rgb)) => rgb,
        Ok(None) => return Ok(String::new()),
        Err(err) if quiet && err.kind() != ErrorKind::InvalidArgument => return Ok(String::new()),
        Err(err) => return Err(err),
    };
    Ok(label(rgb, palette).to_owned())
}

/// 指定位置から右へ、色名の一致条件が連続して成立する画素数を返す。
/// 範囲外の画素は単点の色判定と同じく空の色名を持つ。
pub fn color_run_length(
    img: &Image,
    (x, y): (i32, i32),
    length: u32,
    color: &str,
    invert: bool,
    levels: u32,
    palette: Option<&[(String, [u8; 3])]>,
) -> Result<u32> {
    check_levels(levels)?;
    check_palette(palette)?;
    let outside_matches = color.is_empty() != invert;
    let start = i64::from(x);
    let end = start + i64::from(length);
    let left = start.max(0);
    let right = end.min(i64::from(img.width()));
    if y < 0 || y as u32 >= img.height() || left >= right {
        return Ok(if outside_matches { length } else { 0 });
    }
    let leading = (left - start) as u32;
    if leading != 0 && !outside_matches {
        return Ok(0);
    }
    let visible = (right - left) as u32;
    let row = img.crop(Rect::new(left as u32, y as u32, visible, 1))?;
    let row = depth(&unpremultiply(&row)?, SampleType::U8)?;
    let channels = row.layout().rgb_indices().unwrap_or([0; 3]);
    let mut previous = None;
    for (offset, pixel) in row.row(0).chunks_exact(row.channels()).enumerate() {
        let rgb = channels.map(|c| quantize(pixel[c], levels));
        if previous != Some(rgb) {
            if (label(rgb, palette) == color) == invert {
                return Ok(leading + offset as u32);
            }
            previous = Some(rgb);
        }
    }
    Ok(if outside_matches {
        length
    } else {
        leading + visible
    })
}
// このクレートを直接使う利用者のために残す、以前の名前。
#[doc(hidden)]
pub use color_at as get_pixel_color;
#[doc(hidden)]
pub use color_name_at as get_pixel_color_label;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    #[test]
    fn count_matches_converted_region_in_every_format() {
        for img in testutil::every_kind_of_image(19, 13, 42) {
            // 左端と下端をはみ出す矩形。切り出した行の前後にも画素がある。
            let img = testutil::strided(&img);
            let view = img.crop(Rect::new(0, 2, 16, 11)).unwrap();
            let rgb = depth(&unpremultiply(&view).unwrap(), SampleType::U8).unwrap();
            let indices = rgb.layout().rgb_indices().unwrap_or([0; 3]);
            for (lower, upper) in [
                ([0; 3], [0; 3]),
                ([255; 3], [255; 3]),
                ([0; 3], [255; 3]),
                ([32, 50, 64], [240, 235, 220]),
                ([0, 128, 0], [127, 255, 255]),
            ] {
                let expected = (0..rgb.height())
                    .flat_map(|y| rgb.row(y).chunks_exact(rgb.channels()))
                    .filter(|p| (0..3).all(|c| (lower[c]..=upper[c]).contains(&p[indices[c]])))
                    .count() as u64;
                assert_eq!(
                    count_color(&img, (-2, 2, 18, 15), lower, upper).unwrap(),
                    expected,
                    "{:?}, {lower:?}..={upper:?}",
                    img.format()
                );
            }
        }
    }

    #[test]
    fn count_rounds_after_removing_alpha_at_the_original_depth() {
        let img = testutil::from_fn::<u16>(3, 1, Layout::Bgra, |x, _, c| {
            [[128, 129, 386, 65535], [0, 1, 2, 2], [9, 8, 7, 0]][x as usize][c]
        })
        .with_premultiplied(true);
        for rgb in [[2, 1, 0], [255, 128, 0], [0; 3]] {
            assert_eq!(count_color(&img, (0, 0, 3, 1), rgb, rgb).unwrap(), 1);
        }
        let img = testutil::from_fn::<f32>(4, 1, Layout::GrayA, |x, _, c| {
            [[0.0005, 0.001], [1.0, -1.0], [0.3, f32::NAN], [1.0, 0.0]][x as usize][c]
        })
        .with_premultiplied(true);
        assert_eq!(
            count_color(&img, (0, 0, 4, 1), [128; 3], [128; 3]).unwrap(),
            1
        );
        assert_eq!(count_color(&img, (0, 0, 4, 1), [0; 3], [0; 3]).unwrap(), 3);
    }

    #[test]
    fn count_is_independent_of_threads() {
        let img = testutil::noise_u16(605, 505, Layout::Rgba, 7).with_premultiplied(true);
        let count = || count_color(&img, (1, 2, 600, 500), [10, 40, 30], [250, 230, 255]).unwrap();
        assert_eq!(
            testutil::with_threads(1, count),
            testutil::with_threads(2, count)
        );
    }
}
