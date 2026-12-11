//! 単独の検出枠に入った行末の字を、縦書きの句読点として読む根拠を元画像から取る。
use miwake_core::Rect;

use crate::plane::Plane;

/// 小さい英数字、度記号や中点も、列と一緒に認識すると句読点になる。地との中間調を
/// 持つ輪郭から、和文の句点、払う向きの分かる読点、小さな黒点を識別すると読みを返す。
pub(super) fn reading(gray: &Plane, column: Rect, ink: Rect) -> Option<char> {
    let (w, h) = (ink.width as usize, ink.height as usize);
    if w < 3 || h < 3 {
        return None;
    }
    let (x, y) = (ink.x as usize, ink.y as usize);
    let outer_x = [x.saturating_sub(1), (x + w).min(gray.width - 1)];
    let outer_y = [y.saturating_sub(1), (y + h).min(gray.height - 1)];
    let [x0, x1] = outer_x;
    let [y0, y1] = outer_y;
    let mut corners = [
        gray.at(x0, y0),
        gray.at(x1, y0),
        gray.at(x0, y1),
        gray.at(x1, y1),
    ];
    corners.sort_unstable();
    let ground = corners[1];
    let mut contrast = Vec::with_capacity(w * h);
    for row in y..y + h {
        contrast.extend(gray.row(row)[x..x + w].iter().map(|&v| v.abs_diff(ground)));
    }
    let peak = u16::from(*contrast.iter().max()?);
    let has_tone = |from, to| {
        contrast.iter().any(|&v| {
            let value = 4 * u16::from(v);
            value >= from * peak && value < to * peak
        })
    };
    if peak == 0 || !has_tone(1, 2) || !has_tone(2, 3) {
        return None;
    }
    let filled: Vec<_> = contrast.iter().map(|&v| 2 * u16::from(v) >= peak).collect();
    if w >= h && 3 * w <= 4 * h && 4 * w >= column.width as usize && enclosed_center(&filled, w, h)
    {
        return Some('｡');
    }
    // 中心まで塗られた小さな点は、ピリオドか中点かを形だけで選べない。
    // 単独の読みでも同じ点になる場合に限って使う。
    if w.abs_diff(h) <= 1
        && 4 * w <= column.width as usize
        && filled[(h / 2) * w + w / 2]
        && 4 * filled.iter().filter(|&&v| v).count() >= 3 * w * h
    {
        return Some('.');
    }
    if h <= w {
        return None;
    }
    // 払いの上半分と下半分の重心が横に 1 画素以上離れる。和文読点は右下、
    // 欧文のコンマは左下に払う。縦棒・点・左右対称の印にはこの差がない。
    let center = |rows: std::ops::Range<usize>| {
        let (mut n, mut sum) = (0_usize, 0_usize);
        for row in rows {
            for (x, &v) in filled[row * w..(row + 1) * w].iter().enumerate() {
                if v {
                    n += 1;
                    sum += x;
                }
            }
        }
        (n > 0).then(|| sum as f64 / n as f64)
    };
    let movement = center(h.div_ceil(2)..h)? - center(0..h / 2)?;
    if movement >= 1.0 {
        Some('､')
    } else if movement <= -1.0 {
        Some(',')
    } else {
        None
    }
}

/// 中央の地が 4 近傍で輪の外へつながらない。塗りつぶした印や、中心の抜けた
/// 「C」のように輪の切れたものは句点に含めない。
fn enclosed_center(filled: &[bool], w: usize, h: usize) -> bool {
    let center = (h / 2) * w + w / 2;
    if filled[center] {
        return false;
    }
    // 中心を横切る行と列で、輪の壁を地との中間点以上の隣り合う 2 画素に解像できること。
    // 1 画素しかない線は、同じ升目でモデルが句点と読む度記号や白丸と区別しにくい。
    let wall = |start: usize, step, count: usize| {
        (0..count.saturating_sub(1)).any(|i| {
            let p = start + i * step;
            filled[p] && filled[p + step]
        })
    };
    let (cx, cy) = (w / 2, h / 2);
    if !(wall(cy * w, 1, cx)
        && wall(center + 1, 1, w - cx - 1)
        && wall(cx, w, cy)
        && wall(center + w, w, h - cy - 1))
    {
        return false;
    }
    let mut seen = filled.to_vec();
    let mut todo = vec![center];
    seen[center] = true;
    while let Some(i) = todo.pop() {
        let (x, y) = (i % w, i / w);
        if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
            return false;
        }
        for j in [i - 1, i + 1, i - w, i + w] {
            if !seen[j] {
                seen[j] = true;
                todo.push(j);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    fn classify(rows: &[&[u8]], column: u32, smooth: bool, reversed: bool) -> Option<char> {
        let (w, h) = (rows[0].len(), rows.len());
        let image = plane(w + 4, h + 4, |x, y| {
            let byte = y
                .checked_sub(2)
                .and_then(|k| rows.get(k))
                .and_then(|r| x.checked_sub(2).and_then(|k| r.get(k)))
                .copied();
            let v = match byte {
                Some(b'#') => 240,
                Some(b'+') if smooth => 144,
                Some(b'-') if smooth => 80,
                Some(b'+') => 240,
                _ => 8,
            };
            if reversed { 255 - v } else { v }
        });
        reading(
            &image,
            Rect::new(0, 0, column, 100),
            Rect::new(2, 2, w as u32, h as u32),
        )
    }

    #[test]
    fn a_closed_graded_ring_can_support_a_japanese_full_stop() {
        let ring = [
            b"..-#+..".as_slice(),
            b".+###-.",
            b"-#...#-",
            b"##...##",
            b"+#...#+",
            b".-###+.",
            b"..+#-..",
        ];
        let open = [
            b"..-#+..".as_slice(),
            b".+###-.",
            b"-#...#-",
            b"##.....",
            b"+#...#+",
            b".-###+.",
            b"..+#-..",
        ];
        let thin = [
            b"..-#+..".as_slice(),
            b".+#.#+.",
            b"-#...#-",
            b"#.....#",
            b"+#...#+",
            b".-###+.",
            b"..+#-..",
        ];
        for reversed in [false, true] {
            assert_eq!(classify(&ring, 24, true, reversed), Some('｡'));
            assert_eq!(classify(&thin, 24, true, reversed), None);
            assert_eq!(classify(&ring, 36, true, reversed), None);
            assert_eq!(classify(&ring, 24, false, reversed), None);
            assert_eq!(classify(&open, 24, true, reversed), None);
        }
    }

    #[test]
    fn distinguish_graded_comma_tails_from_solid_dots() {
        let ja = [
            b"#+-..".as_slice(),
            b"-#+..",
            b".-#+.",
            b"..+##",
            b"...+#",
            b"....#",
        ];
        let en = [
            b"..-+#".as_slice(),
            b"..+#-",
            b".+#-.",
            b"##+..",
            b"#+...",
            b"#....",
        ];
        let dot = [b"-#+".as_slice(), b"###", b"+#-"];
        assert_eq!(classify(&ja, 24, true, false), Some('､'));
        assert_eq!(classify(&en, 24, true, true), Some(','));
        assert_eq!(classify(&dot, 24, true, false), Some('.'));
    }
}
