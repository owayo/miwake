//! 縦組みの升目の右上にある句読点と、横長に回ったかぎかっこを認識用の字形に戻す。
use miwake_core::Rect;

use crate::layout::ruby::ink_bounds;
use crate::plane::Plane;

#[derive(Clone, Copy)]
enum Mark {
    Dot,
    Bracket,
}

/// 行ごとのインク量を升目の周期で畳む。複数の字で繰り返す余白が最も揃う周期と位相を採る。
fn grid(rows: &[usize], width: usize) -> Option<(usize, usize)> {
    let first = rows.iter().position(|&v| v > 0)?;
    let last = rows.iter().rposition(|&v| v > 0)?;
    if last - first < 2 * width {
        return None;
    }
    let mut best = None;
    let mut score = 0.0;
    for pitch in (width * 4 / 5).max(8)..=width * 7 / 5 {
        let mut sums = vec![0.0; pitch];
        let mut counts = vec![0; pitch];
        for (y, &n) in rows.iter().enumerate().take(last + 1).skip(first) {
            sums[y % pitch] += n.min(width / 2) as f64;
            counts[y % pitch] += 1;
        }
        for (v, n) in sums.iter_mut().zip(counts) {
            *v /= f64::from(n.max(1));
        }
        let mean = sums.iter().sum::<f64>() / pitch as f64;
        if mean == 0.0 {
            continue;
        }
        let variance = sums.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / pitch as f64;
        let quality = variance / (mean * mean);
        if quality <= score {
            continue;
        }
        let valley =
            |i: usize| sums[(i + pitch - 1) % pitch] + 2.0 * sums[i] + sums[(i + 1) % pitch];
        let phase = (0..pitch).min_by(|&a, &b| valley(a).total_cmp(&valley(b)))?;
        if valley(phase) <= 1.8 * mean {
            score = quality;
            best = Some((pitch, phase));
        }
    }
    best
}

fn classify(binary: &Plane, ink: Rect, frame: Rect, pitch: usize) -> Option<Mark> {
    let em = pitch as f64;
    let (w, h) = (f64::from(ink.width), f64::from(ink.height));
    let (cx, cy) = ink.center();
    if (0.07 * em..=0.46 * em).contains(&w)
        && (0.10 * em..=0.47 * em).contains(&h)
        && cx - f64::from(frame.x) >= 0.59 * f64::from(frame.width)
        && cy - f64::from(frame.y) <= 0.48 * em
    {
        return Some(Mark::Dot);
    }
    if w < 0.42 * em || h < 0.14 * em || h > 0.52 * em || w < 1.55 * h {
        return None;
    }
    // 右上または左下で交わる横棒と縦棒が、ともに輪郭の端まで連続する場合だけ回す。
    let xs = ink.x as usize..ink.right() as usize;
    let ys = ink.y as usize..ink.bottom() as usize;
    let bar = ys.clone().max_by_key(|&y| {
        binary.row(y)[xs.clone()]
            .iter()
            .filter(|&&v| v == 0)
            .count()
    })?;
    let leg = xs
        .clone()
        .max_by_key(|&x| ys.clone().filter(|&y| binary.at(x, y) == 0).count())?;
    let row_ink = binary.row(bar)[xs.clone()]
        .iter()
        .filter(|&&v| v == 0)
        .count();
    let col_ink = ys.clone().filter(|&y| binary.at(leg, y) == 0).count();
    let (x, y) = ((leg - xs.start) as f64 / w, (bar - ys.start) as f64 / h);
    (row_ink as f64 >= 0.77 * w
        && col_ink as f64 >= 0.78 * h
        && ((x >= 0.68 && y <= 0.35) || (x <= 0.32 && y >= 0.55)))
        .then_some(Mark::Bracket)
}

/// 元画像と出力の座標を分け、候補の外の余白と、ほかの字をそのまま残す。
fn rewrite_cell(
    gray: &Plane,
    output: &mut Plane,
    line: Rect,
    frame: Rect,
    pitch: usize,
    mark: Mark,
) {
    let (x, y) = (frame.x as usize, frame.y as usize);
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (left, top) = ((frame.x - line.x) as usize, (frame.y - line.y) as usize);
    let histogram = gray.histogram(x..x + w, y..y + h);
    let background = histogram
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .expect("256 gray levels")
        .0 as u8;
    let stride = output.width;
    for row in output.data[top * stride..(top + h) * stride].chunks_exact_mut(stride) {
        row[left..left + w].fill(background);
    }
    let shift = (pitch as f64 * 0.55).round() as isize;
    let center_x = (w as f64 - 1.0) / 2.0;
    let center_y = (pitch as f64 - 1.0) / 2.0;
    for sy in 0..h {
        for sx in 0..w {
            let (dx, dy) = match mark {
                Mark::Dot => (sx as isize - shift, sy as isize + shift),
                Mark::Bracket => (
                    (center_x + sy as f64 - center_y).round() as isize,
                    (top as f64 + center_y - sx as f64 + center_x).round() as isize - top as isize,
                ),
            };
            if (0..w as isize).contains(&dx) && (0..h as isize).contains(&dy) {
                output.data[(top + dy as usize) * stride + left + dx as usize] =
                    gray.at(x + sx, y + sy);
            }
        }
    }
}

pub(crate) fn normalize(gray: &Plane, binary: &Plane, rect: Rect) -> Option<Plane> {
    let column = ink_bounds(binary, rect);
    let output_width = rect.width as usize;
    let left = rect.x as usize;
    let (x, y, w, h) = (
        column.x as usize,
        rect.y as usize,
        column.width as usize,
        rect.height as usize,
    );
    // 1 字の高さを決めるには文字間が複数必要。非常に太い図や塗り面を字の列とみなさない。
    if !(8..=192).contains(&w) || h < 3 * w {
        return None;
    }
    let rows: Vec<_> = (y..y + h)
        .map(|cy| binary.row(cy)[x..x + w].iter().filter(|&&p| p == 0).count())
        .collect();
    let (pitch, phase) = grid(&rows, w)?;
    // 推定した境界のすぐそばに空行があるなら、字の画をまたがないようにそこへ寄せる。
    let cut = |center: usize| {
        let radius = (pitch / 9).max(1);
        (center.saturating_sub(radius)..=(center + radius).min(h))
            .min_by_key(|&cy| (rows.get(cy).copied().unwrap_or(0), cy.abs_diff(center)))
            .unwrap_or(h)
    };
    let mut out: Option<Plane> = None;
    let mut top = 0;
    for start in (phase..h).step_by(pitch).chain(std::iter::once(h)) {
        let end = if start == h { h } else { cut(start) };
        if end <= top {
            continue;
        }
        let frame = Rect::new(column.x, (y + top) as u32, column.width, (end - top) as u32);
        let ink = ink_bounds(binary, frame);
        if !ink.is_empty()
            && let Some(mark) = classify(binary, ink, frame, pitch)
        {
            let plane = out.get_or_insert_with(|| {
                Plane::from_vec(
                    output_width,
                    h,
                    (y..y + h)
                        .flat_map(|cy| gray.row(cy)[left..left + output_width].iter().copied())
                        .collect(),
                )
            });
            rewrite_cell(gray, plane, rect, frame, pitch, mark);
        }
        top = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(stacked: bool) -> Plane {
        let (w, h) = (20, 120);
        let mut p = Plane::from_vec(w, h, vec![245; w * h]);
        for cell in 0..6 {
            let (xs, ys) = if cell == 3 {
                if stacked {
                    (2..6, 13..17)
                } else {
                    (14..18, 2..6)
                }
            } else {
                (1..19, 1..18)
            };
            for y in ys {
                p.data[(cell * 20 + y) * w + xs.start..(cell * 20 + y) * w + xs.end].fill(15);
            }
        }
        p
    }

    #[test]
    fn a_vertical_dot_moves_to_the_horizontal_position_only_on_the_model_input() {
        let image = column(false);
        let binary = image.map(|v| if v < 128 { 0 } else { 255 });
        let changed = normalize(&image, &binary, image.bounds()).unwrap();
        assert_eq!(changed.at(15, 63), 245);
        assert_eq!(image.at(15, 63), 15);
        assert_eq!(changed.at(4, 74), 15);
        assert_eq!(&changed.data[..20 * 60], &image.data[..20 * 60]);
        let stacked = column(true);
        assert!(
            normalize(
                &stacked,
                &stacked.map(|v| if v < 128 { 0 } else { 255 }),
                stacked.bounds()
            )
            .is_none()
        );
    }

    #[test]
    fn horizontal_strokes_without_a_corner_are_not_brackets() {
        let mut p = Plane::from_vec(24, 24, vec![255; 24 * 24]);
        p.data[16 * 24 + 3..16 * 24 + 22].fill(0);
        assert!(classify(&p, ink_bounds(&p, p.bounds()), p.bounds(), 24).is_none());
        for y in 16..23 {
            p.data[y * 24 + 21] = 0;
        }
        assert!(matches!(
            classify(&p, ink_bounds(&p, p.bounds()), p.bounds(), 24),
            Some(Mark::Bracket)
        ));
    }
}
