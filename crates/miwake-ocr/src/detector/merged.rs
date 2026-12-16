//! 検出が本文と同じ枠にまとめたルビ (16 px の本文に付いた 8 px のルビなど) と、ルビで本文の枠を
//! 切ること。
//!
//! 枠の中の、行自身のインクのルビの側の帯 ([`ruby::measure`]) から、ルビの字を取り出し
//! ([`ruby::glyphs`])、その行のルビにして、本文の枠から切る。帯は、独立したルビの枠と違って、検出が
//! そこを文字と見た根拠を持たない。取り違えても画を落とさないよう、帯を採った結果、どの枠からも、
//! ほかのどこにも返らない画を切ることになるなら、その帯は採らない (基点と同じく、行に残す)。

use std::cell::OnceCell;
use std::iter::once;

use miwake_core::{Image, Rect};

use super::tail::Tint;
use super::without_ruby;
use crate::Direction;
use crate::frame_ink::Local;
use crate::geometry::border;
use crate::plane::{Plane, ink_bounds};
use crate::ruby::{self, Measured};

/// 検出の枠を、ルビで切った結果。
pub(super) struct Cut {
    /// 枠ごとの、切った後の矩形。ルビの子の枠は、使わない。
    pub rects: Vec<Rect>,
    /// 枠ごとの、帯から取り出したルビのインクの外接矩形 (その枠の行のルビ)。
    pub rubies: Vec<Option<Rect>>,
}

/// 検出の枠 `bounds` (向き `dirs`、[`ruby::measure`] で測った `measured`、ルビの子の枠の親 `owners`)
/// を、ルビのかかる端で切る。`gray`・`colors` は、ページのグレーと色 (8 bit の BGR。色の無いページは
/// `None`)。`planes` は、枠ごとの字のインクの面 (0 がインク。ページの二値の画像か、ページと明暗が
/// 逆の面にある行の枠では、枠の中の明暗で分け直したインク。[`super::polarity`])。枠ごとの処理
/// (帯のルビ、落とす画の確かめ) は、その枠の面で見る。
///
/// - 親が決まったルビの枠のインクは、どの本文の枠にも残さない (上の行のルビの下端や、次の行の
///   ルビの上端が、広げた枠にかかる)。基点と同じく、いつも切る。
/// - 帯のルビ ([`ruby::glyphs`]) は、ほかの枠の行のものを除いて取り出す。除くのは、同じ向きで本文の
///   並ぶ (横書きは上下の範囲が重なる) ほかの枠の、本文の長手の範囲にかかる連なり (その行のルビや
///   アクセント)、ほかの枠の行自身のインクにかかる連なり、ルビの子の枠が返す矩形にかかる連なり
///   (同じルビを 2 度返さない)。
/// - ほかの枠の本文も、帯のルビの親の条件に合うもの (同じ本文に重なる 2 つの枠) と、ほかの枠の帯の
///   ルビと同じインクを取り合うものは、採らない。
/// - 返す帯のルビの矩形は、そのインクにつながる薄い画まで広げる ([`widened`]。1 度だけ)。枠を切る
///   位置は、広げる前のルビ (二値のインクの外接矩形) の端のまま。
/// - 枠は、自分の帯のルビの終わりまで、枠の幅いっぱいに切る。子の枠のルビだけで切った枠と比べて、
///   余分に切る範囲に、ほかに返す矩形 (帯のルビ、子の枠、ほかの行の切った後の枠) に入らない画が
///   あれば、その帯を採らない ([`drops_marks`])。帯を取り下げると、ほかの枠の切り方と、返す矩形が
///   変わるので、取り下げる帯が無くなるまで繰り返す。採る帯は減るだけで、広げ直さないので、繰り返しは
///   採る帯の数より多くはならない。
/// - ほかの枠の帯のルビがかかる枠も、その終わりまで切る。余分に切る範囲に、返すルビにも、ほかの枠の
///   行自身のインクにも入らない画があれば、その枠では、その帯で切らない (隣の枠のルビの端が 1 列
///   かかる枠の、本文の上に離れた画)。
pub(super) fn cut(
    bounds: &[Rect],
    dirs: &[Direction],
    measured: &[Measured],
    owners: &[Option<usize>],
    gray: &Plane,
    colors: Option<&Image>,
    planes: &[&Plane],
) -> Cut {
    let n = bounds.len();
    let ink: Vec<Rect> = measured.iter().map(|m| m.own).collect();
    let child = |j: usize| owners[j].is_some();
    // 枠 k の面で、矩形 a と b が、同じインクの画素を持つか
    let share_ink = |k: usize, a: &Rect, b: &Rect| {
        let shared = a.intersection(b);
        shared.is_some_and(|r| !ink_bounds(planes[k], r).is_empty())
    };
    let found: Vec<Option<Rect>> = (0..n)
        .map(|i| {
            let band = measured[i].band.filter(|_| !child(i))?;
            let direction = dirs[i];
            // 同じ向きで、本文が並ぶほかの行の、本文の長手の範囲
            let rows = ruby::across(ink[i], direction);
            let beside: Vec<_> = (0..n)
                .filter(|&k| k != i && !child(k) && dirs[k] == direction && !ink[k].is_empty())
                .filter(|&k| ruby::overlaps(&ruby::across(ink[k], direction), &rows))
                .map(|k| ruby::along(ink[k], direction))
                .collect();
            let taken = |run: Rect| {
                let span = ruby::along(run, direction);
                let over = beside.iter().any(|other| ruby::overlaps(&span, other));
                let held = (0..n).filter(|&j| j != i).any(|j| {
                    share_ink(i, &run, &ink[j]) || (child(j) && share_ink(i, &run, &bounds[j]))
                });
                over || held
            };
            ruby::glyphs(planes[i], band, ink[i], direction, taken)
        })
        .collect();
    let rubies: Vec<Option<Rect>> = (0..n)
        .map(|i| {
            found[i].filter(|piece| {
                (0..n).filter(|&j| j != i).all(|j| {
                    let rival = dirs[j] == dirs[i] && ruby::can_attach(*piece, ink[j], dirs[i]);
                    let contested = found[j].is_some_and(|other| share_ink(i, piece, &other));
                    !rival && !contested
                })
            })
        })
        .collect();
    // 子の枠のルビのインクだけで切った枠 (基点の枠)
    let children: Vec<usize> = (0..n).filter(|&j| child(j)).collect();
    let base: Vec<Rect> = (0..n)
        .map(|i| {
            let ruby = children
                .iter()
                .filter(|&&j| dirs[j] == dirs[i] && !ink[j].is_empty())
                .map(|&j| ink[j]);
            without_ruby(bounds[i], ink[i], dirs[i], ruby)
        })
        .collect();
    // 枠 k の本文の太さと、地。地は、枠のまわりに本文の太さの 2 倍まで広げた窓で見る (枠の端で切れた
    // 字の、枠の外の部分と、ルビを広げる範囲を含める)
    let size = |k: usize| {
        let rows = ruby::across(ink[k], dirs[k]);
        (rows.end - rows.start) as u32
    };
    let grounds: Vec<OnceCell<Ground>> = (0..n).map(|_| OnceCell::new()).collect();
    let ground = |k: usize| {
        let margin = 2 * size(k) + 2;
        grounds[k].get_or_init(|| Ground::new(gray, colors, planes[k], bounds[k], ink[k], margin))
    };
    // 返す帯のルビは、そのインクにつながる地でない画まで広げる ([`widened`])。枠を切る位置は、広げる
    // 前のルビ (二値のインクの外接矩形) の端のまま (ルビの本文の側の縁のにじみで、本文の枠を詰めない)。
    // 広げるのは、ここで 1 度だけ。下の繰り返しでは、帯を取り下げるだけなので、繰り返しは、帯の数と
    // 同じ回数のうちに止まる
    let walls: Vec<Rect> = (0..n)
        .filter(|&m| !ink[m].is_empty())
        .map(|m| ink[m])
        .chain(children.iter().map(|&j| bounds[j]))
        .collect();
    let mut bands = rubies;
    let mut rubies: Vec<Option<Rect>> = (0..n)
        .map(|i| {
            let others = (0..n).filter(|&m| m != i).filter_map(|m| bands[m]);
            let walls: Vec<_> = walls.iter().copied().chain(others).collect();
            let wide = |r| widened(planes[i], ground(i), r, ink[i], dirs[i], &walls);
            bands[i].map(wide)
        })
        .collect();
    // 枠 k を矩形 from から to に切ると、矩形 explained のどれにも入らない画を落とすか
    let drops = |k: usize, from: Rect, to: Rect, explained: &[Rect]| {
        drops_marks(planes[k], ground(k), size(k) as usize, from, to, explained)
    };
    loop {
        // 子の枠のルビと、自分の帯のルビで切った枠
        let own: Vec<Rect> = (0..n)
            .map(|i| without_ruby(base[i], ink[i], dirs[i], bands[i].into_iter()))
            .collect();
        // 返すルビ (帯のルビと、子の枠)
        let returned: Vec<Rect> = rubies
            .iter()
            .flatten()
            .copied()
            .chain(children.iter().map(|&j| bounds[j]))
            .collect();
        // ほかの枠の帯のルビで切る。説明は、返すルビと、ほかの枠の行自身のインク (切られない)
        let rects: Vec<Rect> = (0..n)
            .map(|k| {
                let mut rect = own[k];
                if child(k) {
                    return rect;
                }
                for b in (0..n).filter(|&b| b != k && dirs[b] == dirs[k]) {
                    let Some(piece) = bands[b] else { continue };
                    let narrow = without_ruby(rect, ink[k], dirs[k], once(piece));
                    if narrow == rect {
                        continue;
                    }
                    let others = (0..n).filter(|&m| m != k && !ink[m].is_empty());
                    let explained: Vec<_> = returned
                        .iter()
                        .copied()
                        .chain(others.map(|m| ink[m]))
                        .collect();
                    if !drops(k, rect, narrow, &explained) {
                        rect = narrow;
                    }
                }
                rect
            })
            .collect();
        // 自分の帯のルビで余分に切る範囲 (子の枠のルビだけで切った枠から) を確かめる。説明は、返す
        // ルビと、ほかの行の切った後の枠
        let dropped: Vec<usize> = (0..n)
            .filter(|&i| rubies[i].is_some())
            .filter(|&i| {
                let lines = (0..n).filter(|&m| m != i && !child(m)).map(|m| rects[m]);
                let explained: Vec<_> = returned.iter().copied().chain(lines).collect();
                drops(i, base[i], own[i], &explained)
            })
            .collect();
        if dropped.is_empty() {
            return Cut { rects, rubies };
        }
        for i in dropped {
            (bands[i], rubies[i]) = (None, None);
        }
    }
}

/// 枠のまわりの、地でない画素の見分け。グレーの面の、枠の中の明暗 ([`Local`]) と、地の色と本文の
/// インクの色 ([`Tint`])。
struct Ground<'a> {
    /// 見分ける窓 (ページの座標)。
    window: Rect,
    /// 枠の中の明暗で分けた、窓の画素。枠の画素が 1 つの明るさだけなら `None`。
    local: Option<Local>,
    /// 枠の地の色と本文のインクの色。色の無いページと、色が決まらない枠は `None`。
    tint: Option<Tint<'a>>,
    /// 色のあるページで、地の色と本文のインクの色が決まらない ([`Tint::new`] が `None`。地か本文の
    /// インクの画素が無い、地の色がまとまらない、色を変えた字が混じる行など) か。色を確かめられない
    /// ので、この枠は切らない (行末の字の延長と同じ)。
    unchecked: bool,
}

impl<'a> Ground<'a> {
    /// ページのグレー `gray` と色 `colors` の、枠 `frame` の地。窓は、枠のまわりに `margin` 画素ずつ
    /// 広げた範囲 (ページの中)。地の色は、枠の縁の画素のうち、明暗で地と決めたもの (行末の字の延長と
    /// 同じ) から、本文のインクの色は、行自身のインクの範囲 `own` の、枠の字のインクの面 `binary`
    /// (0 がインク。[`cut`] の `planes`) のインクから決める。
    fn new(
        gray: &Plane,
        colors: Option<&'a Image>,
        binary: &Plane,
        frame: Rect,
        own: Rect,
        margin: u32,
    ) -> Ground<'a> {
        let page = gray.bounds();
        let frame = frame.intersection(&page);
        let window = frame
            .and_then(|f| grown(f, margin).intersection(&page))
            .unwrap_or_default();
        let local = frame.and_then(|f| Local::new(gray, f, window));
        let checked = frame.zip(colors).map(|(f, image)| {
            let ground =
                |&(x, y): &(usize, usize)| !local.as_ref().is_some_and(|l| l.marked_at(x, y));
            let paper: Vec<_> = border(f).filter(ground).collect();
            let body = own.intersection(&page).unwrap_or_default();
            let rows = body.y as usize..body.bottom() as usize;
            let columns = body.x as usize..body.right() as usize;
            let pixels = rows.flat_map(|y| columns.clone().map(move |x| (x, y)));
            let inked: Vec<_> = pixels.filter(|&(x, y)| binary.at(x, y) == 0).collect();
            Tint::new(image, &paper, &inked)
        });
        Ground {
            window,
            local,
            unchecked: matches!(checked, Some(None)),
            tint: checked.flatten(),
        }
    }

    /// ページの座標の画素 `(x, y)` が、二値の画像のほかで地でないか。枠の中の明暗で地でない画素
    /// (インク、インクの縁のにじみ、インクより薄い字) と、色が地の色とも本文のインクの色ともその間の
    /// 色とも違う画素 (グレーでは地に見える色の字、本文と同じ明るさの別の色の画)。窓の外は地とみなす。
    fn marked(&self, x: u32, y: u32) -> bool {
        if !holds(&self.window, x, y) {
            return false;
        }
        let (x, y) = (x as usize, y as usize);
        let dark = self.local.as_ref().is_some_and(|l| l.marked_at(x, y));
        dark || self.tint.as_ref().is_some_and(|t| t.differs(x, y))
    }
}

/// 画素 `(x, y)` が、矩形 `r` の中にあるか。
fn holds(r: &Rect, x: u32, y: u32) -> bool {
    r.contains(&Rect::new(x, y, 1, 1))
}

/// 枠を矩形 `from` から `to` (`from` の中) に切ると、説明のつかない画を落とすか。`size` は、枠の
/// 本文の太さ、`binary` は枠の字のインクの面 (0 がインク。[`cut`] の `planes`)。
///
/// 落とす範囲の画が、ほかに返す矩形 `explained` のどれかの中にあれば、説明がつく。色のあるページで、
/// 枠の地の色と本文のインクの色が決まらないときは、色を確かめられないので、落とすとみなす (切らない)。
/// - 字のインクの面のインク (ページの二値のインクか、分け直したインク) は、1 画素でも説明が要る。
/// - 二値の画像で地になる、地でない画素 (枠の地 `ground` から、明暗か色が離れた画素。薄い字、地と
///   同じ明るさの色の字、字の縁のにじみや薄い画) は、矩形の縁のにじみ (太さの 1/16、1 画素以上) の
///   中も説明がつく。二値のインクにつながっていても、縁の外にあれば説明がつかない (帯のルビの字の
///   薄い端は、ルビの矩形を広げて入れる。[`widened`])。説明のつかない画素の数が、行末の字と数える
///   数の下限 (太さの 1/16 (2 以上) の 2 乗) に満たなければ、地のむらと雑音とみなす。
fn drops_marks(
    binary: &Plane,
    ground: &Ground,
    size: usize,
    from: Rect,
    to: Rect,
    explained: &[Rect],
) -> bool {
    let halo = (size / 16).max(1) as u32;
    let smallest = (size / 16).max(2);
    let speck = smallest * smallest;
    let page = binary.bounds();
    let Some(from) = from.intersection(&page) else {
        return false;
    };
    // 残す矩形が、ページの外だけにあれば、ページの中は全部落とす
    let to = to
        .intersection(&from)
        .unwrap_or(Rect::new(from.x, from.y, 0, 0));
    if to == from {
        return false;
    }
    if ground.unchecked {
        return true;
    }
    let near: Vec<(Rect, Rect)> = explained
        .iter()
        .map(|&r| (r, grown(r, halo)))
        .filter(|(_, wide)| wide.intersection(&from).is_some())
        .collect();
    let mut faint = 0;
    for strip in strips(from, to) {
        for y in strip.y..strip.bottom() as u32 {
            for x in strip.x..strip.right() as u32 {
                if binary.at(x as usize, y as usize) == 0 {
                    if !near.iter().any(|(r, _)| holds(r, x, y)) {
                        return true;
                    }
                } else if ground.marked(x, y) && !near.iter().any(|(_, wide)| holds(wide, x, y)) {
                    faint += 1;
                    if faint >= speck {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// 帯のルビ `ruby` (行自身のインク `own` の、向き `direction` のルビ) を、そのインクに、地でない画素
/// (枠の字のインクの面 `binary` のインクと、`ground` が地でないと見る画素) を斜めを含めて伝って
/// つながる画まで広げた矩形。
///
/// ルビの字の縁のにじみと、二値の画像では地になる薄い画を、返すルビに入れる (切って落とす画に
/// しない)。広げるのは、ルビの太さの半分 (切り上げ) まで。それを越えて続く画 (地のむら、
/// グラデーション、ほかの画) につながるときは広げない (広げないと、[`drops_marks`] が説明のつかない
/// 画として数え、帯を取り下げる)。本文の側 (横書きは行自身のインクの上端から下、縦書きは右端から
/// 左) と、壁 `walls` (どの枠の行自身のインクも、子の枠、ほかの枠の帯のルビ) の中へは、たどらない。
/// 枠の外へはみ出したルビの字は、二値のインクを [`ruby::glyphs`] が丸ごと連なりにする。
fn widened(
    binary: &Plane,
    ground: &Ground,
    ruby: Rect,
    own: Rect,
    direction: Direction,
    walls: &[Rect],
) -> Rect {
    let rows = ruby::across(ruby, direction);
    let reach = ((rows.end - rows.start) as u32).div_ceil(2);
    let page = binary.bounds();
    let side = match direction {
        Direction::Horizontal => Rect::new(0, 0, page.width, own.y),
        Direction::Vertical => {
            let left = own.right().min(page.right()) as u32;
            Rect::new(left, 0, page.width - left, page.height)
        }
    };
    // 広げてよい範囲と、その 1 画素外 (そこまで続けば、広げない)
    let Some(outer) = grown(ruby, reach + 1)
        .intersection(&page)
        .and_then(|r| r.intersection(&side))
    else {
        return ruby;
    };
    let inner = grown(ruby, reach);
    let width = outer.width as usize;
    let at = |x: u32, y: u32| (y - outer.y) as usize * width + (x - outer.x) as usize;
    let open = |x: u32, y: u32| {
        let stands = binary.at(x as usize, y as usize) == 0 || ground.marked(x, y);
        stands && !walls.iter().any(|w| holds(w, x, y))
    };
    let mut seen = vec![false; outer.area() as usize];
    let mut stack = Vec::new();
    let seeds = ruby.intersection(&outer).unwrap_or_default();
    for y in seeds.y..seeds.bottom() as u32 {
        for x in seeds.x..seeds.right() as u32 {
            if binary.at(x as usize, y as usize) == 0 {
                seen[at(x, y)] = true;
                stack.push((x, y));
            }
        }
    }
    let (mut left, mut top, mut right, mut bottom) = (ruby.x, ruby.y, ruby.right(), ruby.bottom());
    while let Some((x, y)) = stack.pop() {
        if !holds(&inner, x, y) {
            return ruby;
        }
        (left, top) = (left.min(x), top.min(y));
        (right, bottom) = (right.max(u64::from(x) + 1), bottom.max(u64::from(y) + 1));
        for ny in y.saturating_sub(1)..=y + 1 {
            for nx in x.saturating_sub(1)..=x + 1 {
                if holds(&outer, nx, ny) && !seen[at(nx, ny)] && open(nx, ny) {
                    seen[at(nx, ny)] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }
    Rect::new(
        left,
        top,
        (right - u64::from(left)) as u32,
        (bottom - u64::from(top)) as u32,
    )
}

/// 矩形 `r` を、まわりに `by` 画素ずつ広げた矩形。
fn grown(r: Rect, by: u32) -> Rect {
    let (x, y) = (r.x.saturating_sub(by), r.y.saturating_sub(by));
    let right = r.right() + u64::from(by);
    let bottom = r.bottom() + u64::from(by);
    Rect::new(
        x,
        y,
        (right - u64::from(x)) as u32,
        (bottom - u64::from(y)) as u32,
    )
}

/// 矩形 `from` のうち、矩形 `to` (`from` の中。空でもよい) の外の部分を、上・下・左・右の 4 つの
/// 矩形に分けたもの (空のものもある)。
fn strips(from: Rect, to: Rect) -> [Rect; 4] {
    let (top, bottom) = (to.y, to.bottom() as u32);
    let (left, right) = (to.x, to.right() as u32);
    let (from_right, from_bottom) = (from.right() as u32, from.bottom() as u32);
    [
        Rect::new(from.x, from.y, from.width, top - from.y),
        Rect::new(from.x, bottom, from.width, from_bottom - bottom),
        Rect::new(from.x, top, left - from.x, to.height),
        Rect::new(right, top, from_right - right, to.height),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use miwake_core::Layout;

    #[test]
    fn a_frame_whose_colors_cannot_be_told_is_not_cut() {
        // 白いページの枠 (x 0..20、y 0..10)。色のあるページで、本文のインクの画素が無いと、地の色と
        // 本文のインクの色が決まらない。落とす範囲 (y 0..5) があれば、色を確かめられないので、
        // 落とすとみなす (切らない)
        let page = Plane::from_vec(20, 10, vec![255; 200]);
        let image = Image::from_fn_u8(20, 10, Layout::Bgr, |_, _, _| 255).unwrap();
        let (frame, kept) = (Rect::new(0, 0, 20, 10), Rect::new(0, 5, 20, 5));
        let colored = Ground::new(&page, Some(&image), &page, frame, Rect::default(), 1);
        assert!(colored.unchecked);
        assert!(drops_marks(&page, &colored, 10, frame, kept, &[]));
        // 落とす範囲が無ければ、落とさない
        assert!(!drops_marks(&page, &colored, 10, frame, frame, &[]));
        // 色の無いページは、グレーと二値の画像で確かめる
        let plain = Ground::new(&page, None, &page, frame, Rect::default(), 1);
        assert!(!plain.unchecked);
        assert!(!drops_marks(&page, &plain, 10, frame, kept, &[]));
        // 本文のインクの画素があれば、色が決まる
        let mut inked = page.clone();
        inked.data[7 * 20 + 4..7 * 20 + 16].fill(0);
        let own = Rect::new(4, 7, 12, 1);
        let image = Image::from_fn_u8(20, 10, Layout::Bgr, |x, y, _| {
            inked.at(x as usize, y as usize)
        })
        .unwrap();
        let checked = Ground::new(&inked, Some(&image), &inked, frame, own, 1);
        assert!(!checked.unchecked);
        assert!(!drops_marks(&inked, &checked, 10, frame, kept, &[]));
    }
}
