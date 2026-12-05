//! 矩形内の平均色と、RGB 空間で最も近い色名を求める。

use miwake_core::{Error, ErrorKind, Image, Rect, Result, SampleType};

use crate::color::{depth, unpremultiply};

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

fn sample(
    img: &Image,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    levels: u32,
) -> Result<Option<[u8; 3]>> {
    check_levels(levels)?;
    let (Some((x, w)), Some((y, h))) = (
        clipped_axis(x, width, img.width()),
        clipped_axis(y, height, img.height()),
    ) else {
        return Ok(None);
    };
    let region = img.crop(Rect::new(x, y, w, h))?;
    let rgb = depth(&unpremultiply(&region)?, SampleType::U8)?;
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
// Compatible spellings for clients using the low-level operations crate.
#[doc(hidden)]
pub use color_at as get_pixel_color;
#[doc(hidden)]
pub use color_name_at as get_pixel_color_label;
