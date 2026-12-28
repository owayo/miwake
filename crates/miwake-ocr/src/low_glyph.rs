//! 横書きの見出しで、両隣より下に出た小さい字を本文の下端にそろえて再読する。
//! 元の読みと照合するまで、離れた塊が仮名か、記号や飾りかは決めない。

use miwake_core::{Image, Layout, Rect};
use miwake_ops::components::{Connectivity, Labels, connected_components};

use crate::binarize::otsu_threshold;
use crate::kana;
use crate::plane::{Plane, value_at_rank};

/// 元の仮名の直後に同じ種類の小書き仮名が 1 字だけ増えたか。行の両端の増減は認めない。
pub(super) fn addition(new: &str, old: &str) -> Option<char> {
    let mut rest = old.chars();
    let mut prev = None;
    for (offset, c) in new.char_indices() {
        if rest.as_str().is_empty() {
            return None;
        }
        if !rest.as_str().starts_with(c) {
            kana::large_form(c)?;
            return (kana::script(prev?) == kana::script(c)
                && rest.as_str() == &new[offset + c.len_utf8()..])
                .then_some(c);
        }
        prev = rest.next();
    }
    None
}

/// 1 行として指定された画像の中で、下半分に孤立した塊が 1 つだけあり、
/// 両側に本文の画があるときだけ別の入力面を作る。座標はすべて行内のもの。
pub(super) fn aligned(gray: &Plane, area: Rect) -> Option<Plane> {
    let (w, h) = (area.width, area.height);
    // 小さな行では画と点を分けにくい。長い行や大きな画像に対する連結成分の作業量も制限する。
    if !(48..=256).contains(&h) || !(2 * h..=12 * h).contains(&w) {
        return None;
    }
    let row = |y: u32| &gray.row((area.y + y) as usize)[area.x as usize..area.right() as usize];
    let hist = gray.histogram(
        area.x as usize..area.right() as usize,
        area.y as usize..area.bottom() as usize,
    );
    let n = (w * h) as usize;
    let threshold = otsu_threshold(&hist, n);
    let dark: usize = hist[..=threshold as usize].iter().sum();
    let light_ink = dark > n / 2;
    // 文字と地が明確に分かれること。少ない側を文字、多い側の中央値を地とみなす。
    let low = value_at_rank(&hist, dark.div_ceil(2))?;
    let high = value_at_rank(&hist, dark + (n - dark).div_ceil(2))?;
    if high - low < 80 {
        return None;
    }
    let paper = if light_ink { low } else { high };
    let mask = Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| {
        u8::from((row(y)[x as usize] > threshold) == light_ink)
    })
    .ok()?;
    let labels = connected_components(&mask, Connectivity::Eight).ok()?;
    let parts = labels
        .components()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.pixels > u64::from(h * h / 80));
    let mut lower = parts.clone().filter(|(_, c)| c.bounds.y >= h / 2);
    let (i, part) = lower.next()?;
    let b = part.bounds;
    if lower.next().is_some()
        || b.height * 5 < h
        || b.height * 5 > 2 * h
        || !(4 * b.height..=6 * b.height).contains(&(5 * b.width))
        || part.pixels * 4 <= u64::from(b.width * b.height)
    {
        return None;
    }
    // 塊の真上にも画があれば、上下に分かれた字を動かすおそれがある。
    let id = i as u32 + 1;
    let cut = b.x + b.width / 2;
    if (0..h).any(|y| {
        let k = labels.label(cut, y);
        k != 0 && k != id
    }) {
        return None;
    }
    let body = parts
        .map(|(_, c)| c.bounds)
        .filter(|r| r.y < h / 2 && r.height >= h / 4);
    let left = body
        .clone()
        .filter(|r| r.right() <= u64::from(cut))
        .max_by_key(Rect::right)?;
    let right = body.filter(|r| r.x >= cut).min_by_key(|r| r.x)?;
    let end = left.right() as u32;
    if b.x > end + h / 3
        || u64::from(right.x) > b.right() + u64::from(h / 3)
        || left.bottom().min(right.bottom()) < u64::from(h / 2)
    {
        return None;
    }
    let drop = b.bottom().checked_sub(left.bottom().max(right.bottom()))?;
    if !(u64::from(h / 12)..=u64::from(h / 3)).contains(&drop) {
        return None;
    }
    // 移動先は両隣の下端の平均。間が狭いときは、左右に余白を足して画の重なりを防ぐ。
    let extra = (b.width + h / 12).saturating_sub(right.x - end);
    let x = (end + right.x + extra - b.width) / 2;
    let y = ((left.bottom() + right.bottom()) / 2) as u32 - b.height;
    move_part(&labels, id, (x, y), extra, paper, row)
}

fn move_part<'a>(
    labels: &Labels,
    id: u32,
    (x, y): (u32, u32),
    extra: u32,
    paper: u8,
    row: impl Fn(u32) -> &'a [u8],
) -> Option<Plane> {
    let b = labels.components()[id as usize - 1].bounds;
    let cut = b.x + b.width / 2;
    let width = labels.width() + extra;
    let mut data = vec![paper; (width * labels.height()) as usize];
    for j in 0..labels.height() {
        for (i, &v) in row(j).iter().enumerate() {
            let i = i as u32;
            if labels.label(i, j) != id {
                let col = if i < cut { i } else { i + extra };
                data[(j * width + col) as usize] = v;
            }
        }
    }
    for j in 0..b.height {
        for i in 0..b.width {
            if labels.label(b.x + i, b.y + j) == id {
                // 小さな別の画が移動先に残っていたら重ねない。
                let col = x + i;
                let old = if col < cut {
                    Some(col)
                } else if col >= cut + extra {
                    Some(col - extra)
                } else {
                    None
                };
                if let Some(old) = old {
                    let k = labels.label(old, y + j);
                    if k != 0 && k != id {
                        return None;
                    }
                }
                data[((y + j) * width + col) as usize] = row(b.y + j)[(b.x + i) as usize];
            }
        }
    }
    Some(Plane::from_vec(
        width as usize,
        labels.height() as usize,
        data,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{on_page, paint, plane};

    #[test]
    fn only_one_small_kana_inside_the_same_script_is_accepted() {
        assert_eq!(addition("キャラ紹介", "キラ紹介"), Some('ャ'));
        assert_eq!(addition("きゃくせき", "きくせき"), Some('ゃ'));
        for new in [
            "キラ",
            "ャキラ",
            "キラャ",
            "キヤラ",
            "キゃラ",
            "キ。ラ",
            "キャャラ",
            "キャリ",
        ] {
            assert_eq!(addition(new, "キラ"), None, "{new}");
        }
        assert_eq!(addition("1ャラ", "1ラ"), None);
    }

    fn heading() -> Plane {
        let mut p = plane(180, 72, |_, _| 240);
        paint(&mut p, 10..60, 12..50, 20);
        paint(&mut p, 84..135, 12..50, 20);
        paint(&mut p, 61..82, 51..70, 20);
        p
    }

    #[test]
    fn alignment_keeps_both_neighbors_and_works_inside_an_offset_region() {
        let p = heading();
        for (panel, ink, paper) in [(p.clone(), 20, 240), (p.map(|v| 255 - v), 235, 15)] {
            let page = on_page(&panel, (240, 100), ink, (13, 10));
            let got = aligned(&page, Rect::new(13, 10, 180, 72)).unwrap();
            assert_eq!((got.width, got.height), (183, 72));
            assert_eq!(got.row(49)[73], ink);
            assert_eq!(got.row(50)[73], paper);
            assert_eq!(got.row(60)[73], paper);
            assert_eq!(got.row(35)[59], ink);
            assert_eq!(got.row(35)[87], ink);
            assert_eq!(
                got.data.iter().filter(|&&v| v == ink).count(),
                panel.data.iter().filter(|&&v| v == ink).count()
            );
        }
    }

    #[test]
    fn ambiguous_marks_and_inline_glyphs_are_left_in_place() {
        let p = heading();
        let rect = p.bounds();
        assert!(aligned(&p.map(|v| v / 4), rect).is_none());
        for (xs, ys) in [(70..72, 5..10), (145..166, 50..70), (63..65, 45..46)] {
            let mut other = p.clone();
            paint(&mut other, xs, ys, 20);
            assert!(aligned(&other, rect).is_none());
        }
        let mut inline = p;
        paint(&mut inline, 61..82, 51..70, 240);
        paint(&mut inline, 61..82, 31..50, 20);
        assert!(aligned(&inline, rect).is_none());
    }
}
