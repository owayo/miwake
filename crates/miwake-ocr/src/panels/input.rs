//! ラベルの入力面。ページのグレーではインクが分かれないラベルを、面の明るさを基準に作り直す。
//!
//! どちらの入力面も、明るい地に暗い文字。`xs` と `ys` は、面 (帯の大きさ) の中のラベルの列と行。

use std::ops::Range;

use miwake_core::Result;
use miwake_ops::resize::{Filter, resize_exact};

use crate::plane::Plane;

/// 面との差をそのまま反転した入力面。線のにじみを元のまま残す。
///
/// しきい値で決めた枠の外の 1 画素も入れる (弱いセリフや斜めの線の端が残る)。その外の左右に高さの
/// 1/3 (切り上げ)、上下に高さの 1/8 (1 以上) の、地 `bg` を反転した明るさを足す。
pub(super) fn native_contrast_input(
    contrast: &Plane,
    xs: Range<usize>,
    ys: Range<usize>,
    bg: u8,
) -> Plane {
    let padx = ys.len().div_ceil(3);
    let pady = (ys.len() / 8).max(1);
    let xs = xs.start.saturating_sub(1)..(xs.end + 1).min(contrast.width);
    let ys = ys.start.saturating_sub(1)..(ys.end + 1).min(contrast.height);
    let width = xs.len() + 2 * padx;
    let height = ys.len() + 2 * pady;
    let mut pixels = vec![255 - bg; width * height];
    for (row, y) in pixels.chunks_exact_mut(width).skip(pady).zip(ys) {
        for (out, &v) in row[padx..].iter_mut().zip(&contrast.row(y)[xs.clone()]) {
            *out = 255 - v;
        }
    }
    Plane::from_vec(width, height, pixels)
}

/// 地 `background` を白、範囲の中の最も明るい画素を黒に伸ばした入力面。
///
/// 左右に高さの 1/3 (切り上げ) の白を足す。余白をページから取ると、上下 2 段のラベルの隣の段が
/// 入ることがあるので、入力面の側で足す。高さ 12 以下のラベルは、縁の薄い画素を残すために上下の
/// 1 行ずつを面から取り、その外に 1 行ずつの白を足して、3 倍に拡大する。
pub(super) fn label_input(
    light: &Plane,
    xs: Range<usize>,
    ys: Range<usize>,
    background: u8,
) -> Result<Plane> {
    let small = ys.len() <= 12;
    let margin = usize::from(small);
    let padx = ys.len().div_ceil(3);
    let width = xs.len() + 2 * padx;
    let rows = ys.start - margin..ys.end + margin;
    let height = rows.len() + 2 * margin;
    let mut pixels = vec![255; width * height];
    let peak = rows
        .clone()
        .flat_map(|y| &light.row(y)[xs.clone()])
        .copied()
        .max()
        .unwrap_or(255);
    for (out, y) in pixels.chunks_exact_mut(width).skip(margin).zip(rows) {
        for (out, &v) in out[padx..].iter_mut().zip(&light.row(y)[xs.clone()]) {
            *out = 255
                - (u16::from(v.saturating_sub(background)) * 255 / u16::from(peak - background))
                    as u8;
        }
    }
    let input = Plane::from_vec(width, height, pixels);
    if !small {
        return Ok(input);
    }
    enlarge(input)
}

/// 小さいボタンのラベル。ボタンの外の暗い地を入れないよう、字のまわり 1 画素までを
/// 元の濃淡で写す。左右に字の高さの 2/3、上下に 1/5 の余白をボタンの地で補う。
/// 上下の端に近い横画が、別の字の画として読まれるのを防ぐ。
pub(super) fn button_input(
    gray: &Plane,
    xs: Range<usize>,
    ys: Range<usize>,
    background: u8,
) -> Result<Plane> {
    let padx = (2 * ys.len() + 1) / 3;
    let pady = ((ys.len() + 2) / 5).max(1);
    let width = xs.len() + 2 * padx;
    let height = ys.len() + 2 * pady;
    let mut pixels = vec![background; width * height];
    for (row, y) in pixels
        .chunks_exact_mut(width)
        .skip(pady - 1)
        .zip(ys.start - 1..=ys.end)
    {
        row[padx - 1..=width - padx].copy_from_slice(&gray.row(y)[xs.start - 1..=xs.end]);
    }
    enlarge(Plane::from_vec(width, height, pixels))
}

fn enlarge(input: Plane) -> Result<Plane> {
    let (width, height) = (input.width, input.height);
    // 3 次の補間なら、拡大しても字の中の小さな空きや濁点がつぶれない
    let enlarged = resize_exact(
        &input.to_image()?,
        width as u32 * 3,
        height as u32 * 3,
        Filter::Bicubic,
    )?;
    Ok(Plane::from_vec(
        enlarged.width() as usize,
        enlarged.height() as usize,
        enlarged.to_packed_vec(),
    ))
}
