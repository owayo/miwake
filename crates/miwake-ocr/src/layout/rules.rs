//! 本文の行と別に検出された罫線・下線・枠の辺や、背景だけの切り出しを見分ける。

use std::ops::Range;

use miwake_core::Rect;

use super::{LineShape, Lines};
use crate::plane::Plane;
use crate::profile::runs;
use crate::result::Direction;
use crate::ruby::can_attach;

/// 切り出した横長の画像では、なだらかな明暗の変化だけでも二値化で行ができる。
/// 行の余白を決めた後に元の濃淡を確かめる。呼び出し側が指定した行には適用しない。
pub(crate) fn discard_crop_background(gray: &Plane, lines: &mut Lines) {
    if gray.height > 64 || gray.width < 2 * gray.height || lines.candidates.is_empty() {
        return;
    }
    if smooth_gradient(gray) {
        lines.retain(|_| false);
        return;
    }
    // 上下の端に残った罫線やその影。本文も一緒に写り、罫線が画像の大半を横切る
    // ときだけ除く。単独の「一」「ー」や本文から離れた短い横画は残す。
    if lines.candidates.len() < 2 {
        return;
    }
    let height = gray.height as u32;
    let width = gray.width as u32;
    // 上下の端に触れ、本文の余白にかかるごく小さい隅の断片。
    // 独立した点や短い横棒、同じ高さの文字列は残す。
    if let [first, last] = lines.candidates.as_slice()
        && first.direction == Direction::Horizontal
        && last.direction == Direction::Horizontal
    {
        let (mut mark, mut body) = (first.rect, last.rect);
        if mark.height > body.height {
            std::mem::swap(&mut mark, &mut body);
        }
        let corner = mark.height <= height / 8
            && mark.width <= height / 4
            && (mark.x == 0 || mark.right() == u64::from(width))
            && (mark.y == 0 || mark.bottom() == u64::from(height));
        let touches = u64::from(mark.y) <= body.bottom()
            && mark.bottom() >= u64::from(body.y)
            && u64::from(mark.x) < body.right()
            && mark.right() > u64::from(body.x);
        if body.height >= height.div_ceil(2)
            && body.width >= 2 * height
            && ((touches && (corner || tab_tip(gray, mark)))
                || (corner && tapered_corner(gray, mark)))
        {
            lines.retain(|c| c.rect != mark);
            return;
        }
    }
    if width < 3 * height
        || !lines.candidates.iter().any(|c| {
            c.direction == Direction::Horizontal
                && c.rect.height >= height.div_ceil(2)
                && c.rect.width >= width.div_ceil(2)
        })
    {
        return;
    }
    lines.retain(|c| {
        let b = c.rect;
        c.direction != Direction::Horizontal
            || b.height > height / 8
            || (width < 5 * height
                && (b.width != width || (b.y != 0 && b.bottom() != u64::from(height))))
            || b.width < width - width / 4
            || (b.y > height / 8 && b.bottom() < u64::from(height - height / 8))
            || !smooth_strip(gray, b)
    });
}

/// 本文から離れた隅の塗りは、画像の端から内側へ細くなる場合だけ除く。
fn tapered_corner(gray: &Plane, b: Rect) -> bool {
    let (w, h) = (gray.width, gray.height);
    if b.height < 2 || b.width < 3 {
        return false;
    }
    let mut previous = b.width as usize;
    for dy in 0..b.height as usize {
        let row = gray.row(if b.y == 0 { dy } else { h - 1 - dy });
        let at = |x: usize| row[if b.x == 0 { x } else { w - 1 - x }];
        let ink = |x| at(x).abs_diff(at(b.width as usize)) >= 32;
        let n = (0..b.width as usize).take_while(|&x| ink(x)).count();
        if n == 0 || n > previous || (dy == 0 && n < 3) || (n..b.width as usize).any(ink) {
            return false;
        }
        previous = n;
    }
    previous <= 2
}

/// 下辺の中央に接する選択マークの先端。地と異なる連続した帯が
/// 各行で左右に広がる場合だけを対象にする。点や横棒は残す。
fn tab_tip(gray: &Plane, b: Rect) -> bool {
    let (w, h) = (gray.width, gray.height);
    if b.bottom() != h as u64
        || b.height < 2
        || b.height as usize > h / 5
        || (u64::from(b.x) + b.right()).abs_diff(w as u64) > 3
        || b.width < 2 * b.height
        || b.width > 3 * b.height
    {
        return false;
    }
    let mut previous = w / 2..w / 2;
    for y in b.y as usize..h {
        let row = gray.row(y);
        let ground = row[w / 4];
        if ground.abs_diff(row[w - w / 4]) > 4 {
            return false;
        }
        let mut spans = runs(0..w, 0, |x| row[x].abs_diff(ground) >= 32);
        let Some(span) = spans.next() else {
            return false;
        };
        let widens = if previous.is_empty() {
            span.contains(&(w / 2)) && (2..=4).contains(&span.len())
        } else {
            span.start < previous.start
                && span.end > previous.end
                && previous.start - span.start <= 2
                && span.end - previous.end <= 3
        };
        if spans.next().is_some() || !widens {
            return false;
        }
        previous = span;
    }
    true
}

/// 全体の濃淡差に比べて隣り合う画素の差が小さいか。淡い文字でも境界があれば残す。
fn smooth_gradient(gray: &Plane) -> bool {
    let (mut low, mut high, mut step) = (u8::MAX, u8::MIN, 0u8);
    for y in 0..gray.height {
        let row = gray.row(y);
        let above = gray.row(y.saturating_sub(1));
        for (x, &value) in row.iter().enumerate() {
            low = low.min(value);
            high = high.max(value);
            step = step
                .max(value.abs_diff(row[x.saturating_sub(1)]))
                .max(value.abs_diff(above[x]));
            if step > 6 {
                return false;
            }
        }
    }
    if step <= 3 {
        return high - low >= step * 8;
    }
    // 地が十分に変化していて、従来の上限 (3 階調) の 2 倍までの差だけなら、
    // 細かな揺れか、淡い画の境界かを区別する。
    high - low >= 3 * 8 && only_fine_ripples(gray)
}

/// 縦か横に並ぶ 3 組の隣接画素を比べる。3 階調を超える差は、その並びの中で
/// 明暗の向きが反転するときだけ地の揺れとみなす。向きが揃う画や、周囲が平らな点は残す。
fn only_fine_ripples(gray: &Plane) -> bool {
    if gray.width < 3 || gray.height < 3 {
        return false;
    }
    let edge = |a: usize, b: usize, stride: usize| {
        let delta = |i: usize| i16::from(gray.data[a + i]) - i16::from(gray.data[b + i]);
        let (x, y, z) = (delta(0), delta(stride), delta(2 * stride));
        let low = x.min(y).min(z);
        let high = x.max(y).max(z);
        (high > 3 && low >= 0) || (low < -3 && high <= 0)
    };
    for y in 0..gray.height - 1 {
        for x in 0..gray.width - 1 {
            let i = y * gray.width + x;
            if (y + 2 < gray.height && edge(i, i + 1, gray.width))
                || (x + 2 < gray.width && edge(i, i + gray.width, 1))
            {
                return false;
            }
        }
    }
    true
}

/// 端へ向かって薄くなる罫線は、走査線ごとに明るさがほぼ一往復する。
/// 急な境界や繰り返す濃淡がある帯（文字や点列）は残す。
fn smooth_strip(gray: &Plane, rect: Rect) -> bool {
    (rect.y as usize..rect.bottom() as usize).all(|y| {
        let row = &gray.row(y)[rect.x as usize..rect.right() as usize];
        let (mut low, mut high, mut variation) = (row[0], row[0], 0usize);
        for (x, pair) in row.windows(2).enumerate() {
            let step = pair[0].abs_diff(pair[1]);
            // 枠の端のぼかしは中央より急でも、帯全体の濃淡の往復は制限する。
            let margin = row.len() / 6;
            let limit = if x < margin || x + margin + 2 >= row.len() {
                32
            } else {
                24
            };
            if step > limit {
                return false;
            }
            variation += usize::from(step);
            low = low.min(pair[1]);
            high = high.max(pair[1]);
        }
        high - low <= 2 || variation <= 2 * usize::from(high - low) + row.len() / 2
    })
}

/// 本文が短いか無い場合も、画像の端から端まで単色で埋まった長い線は認識しない。
/// 配布モデルの入力の縦横比の上限 (2048 / 48) は、隙間なく続くダッシュも超える。
/// 32 px の「――」が 64 × 1 画素になる書体があるので、太さの 64 倍までは残す。
pub(super) fn mark_full_length(
    binary: &Plane,
    gray: &Plane,
    bounds: &[Rect],
    direction: Direction,
    shapes: &mut [LineShape],
) {
    let (page, _) = axes(binary.bounds(), direction);
    for (&rect, shape) in bounds.iter().zip(shapes) {
        let (along, across) = axes(rect, direction);
        if along != page || across.is_empty() || along.len() <= across.len().saturating_mul(64) {
            continue;
        }
        let xs = rect.x as usize..rect.right() as usize;
        let mut ys = rect.y as usize..rect.bottom() as usize;
        let shade = gray.at(xs.start, ys.start);
        if ys.all(|y| {
            binary.row(y)[xs.clone()].iter().all(|&v| v == 0)
                && gray.row(y)[xs.clone()].iter().all(|&v| v == shade)
        }) {
            *shape = LineShape::Rule;
        }
    }
}

/// 同じページの字の行と太さを比べ、何文字分も途切れずに続く線だけを除く。
pub(super) fn mark(
    plane: &Plane,
    gray: &Plane,
    bounds: &[Rect],
    direction: Direction,
    shapes: &mut [LineShape],
) {
    if bounds.len() < 2 {
        return;
    }
    let mut bars = Vec::new();
    let mut text = Vec::new();
    for (i, (&rect, &shape)) in bounds.iter().zip(shapes.iter()).enumerate() {
        let (along, across) = axes(rect, direction);
        if along.len() > across.len().saturating_mul(5) && is_bar(plane, gray, rect, direction) {
            bars.push(i);
        } else if shape == LineShape::Text && is_text_run(plane, rect, direction) {
            text.push(rect);
        }
    }
    if bars.is_empty() {
        return;
    }
    // ルビになり得る行を字高の見本にしない。大小の字があれば、大きい字の横画を優先して残す。
    text.retain(|&line| {
        !bounds
            .iter()
            .any(|&parent| can_attach(line, parent, direction))
    });
    let Some(size) = text.iter().map(|&rect| axes(rect, direction).1.len()).max() else {
        return;
    };
    for i in bars {
        let (along, across) = axes(bounds[i], direction);
        if across.len() <= size
            && along.len() > size.saturating_mul(5)
            && text.iter().any(|&line| {
                let (word, band) = axes(line, direction);
                let gap = band
                    .start
                    .saturating_sub(across.end)
                    .max(across.start.saturating_sub(band.end));
                let overlap = along
                    .end
                    .min(word.end)
                    .saturating_sub(along.start.max(word.start));
                // 罫線とみなすのは、その近くに同じ範囲を占める本文がある場合。遠い場所にある大きな
                // 「一」や小さいラベルのそばにある単独の棒を、字高の比だけで除かない。
                gap <= band.len().saturating_mul(2)
                    && overlap.saturating_mul(2) >= along.len().max(word.len())
            })
        {
            shapes[i] = LineShape::Rule;
        }
    }
}

/// 行に沿う範囲と、それを横切る範囲。
fn axes(rect: Rect, direction: Direction) -> (Range<usize>, Range<usize>) {
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    match direction {
        Direction::Horizontal => (xs, ys),
        Direction::Vertical => (ys, xs),
    }
}

/// 行 (縦書きは列) のインクの範囲 `rect` が、字の並んだ行か。行の向きの長さが太さの 2 倍を超え、
/// 字間の空白と、太さの向きに分かれた画がある ([`contains_word`])。1 字だけの行、線、点の並びは
/// 当たらない。
pub(super) fn is_text_run(plane: &Plane, rect: Rect, direction: Direction) -> bool {
    let (along, across) = axes(rect, direction);
    along.len() > across.len().saturating_mul(2) && contains_word(plane, rect, direction)
}

/// 字間の空白に加え、そのどちらかに、太さの向きに分かれた画が必要。点列や破線にも隙間はあるが、
/// その高さを本文の字高にすると、独立した「一」や長音符が数文字分の罫線に見える。
fn contains_word(plane: &Plane, rect: Rect, direction: Direction) -> bool {
    let (along, across) = axes(rect, direction);
    let mut gap = false;
    let mut strokes = false;
    for i in along {
        let mut ink = runs(across.clone(), 0, |p| match direction {
            Direction::Horizontal => plane.at(i, p) == 0,
            Direction::Vertical => plane.at(p, i) == 0,
        });
        if ink.next().is_none() {
            gap = true;
        } else if ink.next().is_some() {
            strokes = true;
        }
        if gap && strokes {
            return true;
        }
    }
    false
}

/// 長手の両端を 1 画素ずつ除くと、インクがある走査線は端から端まで塗られ、一続きか。
/// 二値化で面の地と文字がどちらもインクになった場合に備え、元のグレーも走査線ごとに一定かを確かめる。
/// 枠の上辺・下辺には左右の辺の先が残る。中央に字の画が一部でも入れば、下線と一緒に本文に残す。
fn is_bar(plane: &Plane, gray: &Plane, rect: Rect, direction: Direction) -> bool {
    let (along, across) = axes(rect, direction);
    let middle = along.start + 1..along.end - 1;
    let mut band = None;
    for pos in across {
        let at = |p: &Plane, i| match direction {
            Direction::Horizontal => p.at(i, pos),
            Direction::Vertical => p.at(pos, i),
        };
        let first = at(plane, middle.start);
        let shade = at(gray, middle.start);
        if !middle
            .clone()
            .all(|i| at(plane, i) == first && at(gray, i) == shade)
        {
            return false;
        }
        if first == 0 {
            if band.is_some_and(|previous| previous + 1 != pos) {
                return false;
            }
            band = Some(pos);
        }
    }
    band.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binarize::binarize_page;
    use crate::layout::tests::{binary, glyphs, turned};
    use crate::layout::{detect_lines, include_row_margins};
    use crate::testutil::plane;

    fn candidates(mut gray: Plane) -> Vec<Rect> {
        let (_, binary, binarization) = binarize_page(&mut gray);
        let ink = binarization.ink();
        let mut lines = detect_lines(&binary, &gray, ink, true).unwrap();
        include_row_margins(&binary, ink, &mut lines);
        discard_crop_background(&gray, &mut lines);
        let rects: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(rects, lines.layout.lines);
        rects
    }

    #[test]
    fn full_length_rules_leave_only_the_short_body() {
        for text in [false, true] {
            for vertical in [false, true] {
                let crop = |thickness| {
                    let ink = |x, y| {
                        y < thickness
                            || y >= 60 - thickness
                            || text && glyphs((x, y), (20, 18), 5, (22, 2))
                    };
                    if vertical {
                        turned(300, 60, ink)
                    } else {
                        binary(300, 60, ink)
                    }
                };
                let plain = candidates(crop(0));
                assert_eq!(plain.len(), usize::from(text));
                for thickness in [1, 2, 4] {
                    assert_eq!(
                        candidates(crop(thickness)),
                        plain,
                        "{thickness} {vertical} {text}"
                    );
                }
            }
        }
    }

    #[test]
    fn one_pixel_rules_leave_no_lines_to_recognize() {
        let crop = binary(96, 48, |_, y| y % 2 == 0);
        assert!(candidates(crop).is_empty());
        let single = binary(65, 24, |_, y| y == 12);
        assert!(candidates(single).is_empty());
    }

    #[test]
    fn a_gap_or_a_change_of_shade_keeps_a_long_bar() {
        for shade in [255, 12] {
            let crop = plane(300, 60, |x, y| {
                if !(29..31).contains(&y) {
                    255
                } else if x == 150 {
                    shade
                } else {
                    0
                }
            });
            assert_eq!(candidates(crop).len(), 1);
        }
    }

    #[test]
    fn short_bars_and_runs_of_dashes_are_kept() {
        // 左右の余白がない「一」「ー」「―」や「――」、字と並んだダッシュ、余白のある長いダッシュ。
        for width in [19, 20, 24, 48, 64] {
            let dash = binary(width, 24, |_, y| y == 12);
            assert_eq!(candidates(dash).len(), 1, "{width}");
        }
        let inline = binary(300, 60, |x, y| {
            glyphs((x, y), (0, 18), 2, (22, 2)) || x >= 48 && (29..31).contains(&y)
        });
        let line = candidates(inline);
        assert_eq!(line.len(), 1);
        assert_eq!(line[0].width, 300);
        let long = binary(128, 32, |x, y| (16..112).contains(&x) && y == 16);
        assert_eq!(candidates(long).len(), 1);
    }

    #[test]
    fn fine_ripples_on_a_gradient_do_not_define_a_line() {
        use crate::testutil::tiny_engine;
        use crate::{LineRegion, Options};

        let engine = tiny_engine();
        let options = Options::default();
        for inverted in [false, true] {
            let crop = plane(60, 20, |x, y| {
                let wave = (3.0 * ((x + y) as f64 / 4.0).sin()).round() as i32;
                let ripple = ((2 * x + 3 * y) % 5) as i32;
                let value = (156 - (x / 6) as i32 + (y / 2) as i32 - wave - ripple) as u8;
                if inverted { 255 - value } else { value }
            });
            let image = crop.to_image().unwrap();
            let prep = engine.prepare(&image, &options).unwrap();
            assert!(prep.lines.is_empty() && prep.layout.lines.is_empty());
            let region = LineRegion::new(image.bounds());
            let given = engine.prepare_lines(&image, &[region], &options).unwrap();
            assert_eq!(given.layout.lines, [image.bounds()]);
            assert_eq!(given.lines.len(), 1);
        }
    }

    #[test]
    fn faint_edges_and_short_marks_on_a_gradient_survive() {
        // 地の明るさが大きく変わっても、わずか 4 階調の画や点の境界を消さない。
        for (width, height) in [(1, 1), (5, 1), (1, 5), (8, 10)] {
            let crop = plane(100, 20, |x, y| {
                let mark = (40..40 + width).contains(&x) && (5..5 + height).contains(&y);
                100 + (x / 3) as u8 - if mark { 4 } else { 0 }
            });
            assert!(!smooth_gradient(&crop), "{width}x{height}");
        }
        for dash in [false, true] {
            let crop = plane(60, 20, |x, y| {
                let ink = if dash {
                    (22..38).contains(&x) && (9..11).contains(&y)
                } else {
                    (4..16).contains(&y) && (x == 22 || x == 32 || y == 10 && (22..32).contains(&x))
                };
                if ink { 152 } else { 156 }
            });
            assert_eq!(candidates(crop).len(), 1, "dash={dash}");
        }
    }

    #[test]
    fn faint_strokes_and_dots_are_not_smooth_shading() {
        let faint = plane(160, 32, |x, _| if x % 10 < 3 { 30 } else { 33 });
        assert!(!smooth_gradient(&faint));
        assert!(!smooth_strip(&faint, Rect::new(0, 2, 160, 2)));
        let edge = plane(160, 32, |x, _| if x == 50 { 80 } else { 120 });
        assert!(!smooth_strip(&edge, Rect::new(0, 2, 160, 2)));
    }

    #[test]
    fn a_faded_bar_requires_a_nearby_body_and_must_span_the_crop() {
        use crate::LineRegion;
        use crate::layout::given_lines;
        let gray = plane(180, 32, |x, y| {
            if y == 2 || y == 29 {
                (x.min(179 - x).min(16) * 8) as u8
            } else if (7..25).contains(&y) && x % 12 < 8 {
                200
            } else {
                0
            }
        });
        let bar = LineRegion::new(Rect::new(5, 2, 170, 1));
        let body = LineRegion::new(Rect::new(0, 7, 180, 18));
        let short = LineRegion::new(Rect::new(80, 29, 20, 1));
        let mut alone = given_lines(&gray, &[bar]);
        discard_crop_background(&gray, &mut alone);
        assert_eq!(alone.layout.lines, [bar.rect]);
        let mut page = given_lines(&gray, &[bar, body, short]);
        discard_crop_background(&gray, &mut page);
        assert_eq!(page.layout.lines, [body.rect, short.rect]);
        assert_eq!(page.candidates.len(), 2);
    }

    #[test]
    fn a_row_of_dots_does_not_give_the_text_size_for_a_separate_bar() {
        for direction in [Direction::Horizontal, Direction::Vertical] {
            let vertical = direction == Direction::Vertical;
            let bounds = [Rect::new(4, 3, 14, 2), Rect::new(4, 13, 14, 2)];
            let p = plane(100, 100, |x, y| {
                let (x, y) = if vertical { (y, x) } else { (x, y) };
                let mark = (4..18).contains(&x)
                    && ((3..5).contains(&y) && (x - 4) % 6 < 2 || (13..15).contains(&y));
                if mark { 0 } else { 255 }
            });
            let bounds = bounds.map(|r| {
                if vertical {
                    Rect::new(r.y, r.x, r.height, r.width)
                } else {
                    r
                }
            });
            let mut shapes = [LineShape::Text; 2];
            mark(&p, &p, &bounds, direction, &mut shapes);
            assert_eq!(shapes[1], LineShape::Text);
        }
    }

    #[test]
    fn a_ruby_line_does_not_set_the_scale_for_a_dash_above_it() {
        let bounds = [
            Rect::new(12, 8, 24, 2),
            Rect::new(12, 12, 16, 4),
            Rect::new(12, 18, 24, 10),
        ];
        let p = plane(56, 48, |x, y| {
            let dash = (12..36).contains(&x) && (8..10).contains(&y);
            let ruby = (12..28).contains(&x)
                && (x - 12) % 4 < 3
                && (12..16).contains(&y)
                && (y != 13 || (x - 12) % 4 == 0);
            let glyph = (12..36).contains(&x)
                && (18..28).contains(&y)
                && (y == 18 || y == 27 || x == 12 || x == 35);
            if dash || ruby || glyph { 0 } else { 255 }
        });
        assert!(contains_word(&p, bounds[1], Direction::Horizontal));
        assert!(can_attach(bounds[1], bounds[2], Direction::Horizontal));
        let mut shapes = [LineShape::Text; 3];
        mark(&p, &p, &bounds, Direction::Horizontal, &mut shapes);
        assert_eq!(shapes[0], LineShape::Text);
    }

    #[test]
    fn a_stroke_with_shading_does_not_give_the_text_size_for_another_stroke() {
        let binary = plane(64, 64, |x, y| {
            if (20..44).contains(&x) && (21..23).contains(&y)
                || (17..47).contains(&x) && (39..41).contains(&y)
            {
                0
            } else {
                255
            }
        });
        let mut gray = binary.clone();
        gray.data[21 * 64 + 22] = 50;
        let bounds = [Rect::new(20, 21, 24, 2), Rect::new(17, 39, 30, 2)];
        let mut shapes = [LineShape::Text; 2];
        mark(&binary, &gray, &bounds, Direction::Horizontal, &mut shapes);
        assert_eq!(shapes, [LineShape::Text; 2]);
    }

    #[test]
    fn a_rule_requires_text_for_scale_and_unbroken_ink_in_both_directions() {
        // 枠の 1 px の辺だけが付いた線、1 字の「一」、2 つに切れた破線、反転した地に穴のある帯、本文。
        let bounds = [
            Rect::new(6, 66, 96, 5),
            Rect::new(6, 19, 13, 2),
            Rect::new(6, 26, 96, 2),
            Rect::new(6, 36, 96, 7),
            Rect::new(6, 50, 96, 14),
        ];
        for direction in [Direction::Horizontal, Direction::Vertical] {
            let vertical = direction == Direction::Vertical;
            let (width, height) = if vertical { (77, 112) } else { (112, 77) };
            let p = plane(width, height, |x, y| {
                let (x, y) = if vertical { (y, x) } else { (x, y) };
                let ink = (6..102).contains(&x)
                    && ((66..71).contains(&y) && (y == 66 || x == 6 || x == 101)
                        || (19..21).contains(&y) && x < 19
                        || (26..28).contains(&y) && x != 30
                        || (36..43).contains(&y) && !(x == 52 && y == 39)
                        || (50..64).contains(&y)
                            && (x - 6) % 16 < 12
                            && (y != 58 || (x - 6) % 16 < 2));
                if ink { 0 } else { 255 }
            });
            let bounds = bounds.map(|r| {
                if vertical {
                    Rect::new(r.y, r.x, r.height, r.width)
                } else {
                    r
                }
            });
            let mut shapes = [
                LineShape::Text,
                LineShape::Text,
                LineShape::Text,
                LineShape::Surface,
                LineShape::Text,
            ];
            // 棒しかないページは、その長さを 1 字と比べられない。
            mark(&p, &p, &bounds[..2], direction, &mut shapes[..2]);
            assert_eq!(&shapes[..2], &[LineShape::Text, LineShape::Text]);
            // 面の中の文字が二値化で消えて塗りに見えても、グレーに画が残る。
            let mut gray = p.clone();
            let (x, y) = if vertical { (66, 48) } else { (48, 66) };
            gray.data[y * gray.width + x] = 40;
            mark(&p, &gray, &bounds, direction, &mut shapes);
            assert_eq!(shapes[0], LineShape::Text);
            mark(&p, &p, &bounds, direction, &mut shapes);
            assert_eq!(
                shapes,
                [
                    LineShape::Rule,
                    LineShape::Text,
                    LineShape::Text,
                    LineShape::Surface,
                    LineShape::Text
                ]
            );
        }
    }

    #[test]
    fn detached_corner_fragments_must_taper() {
        use crate::LineRegion;
        use crate::layout::given_lines;
        let page = plane(144, 32, |x, y| if x + y < 5 { 20 } else { 200 });
        let body = LineRegion::new(Rect::new(0, 3, 144, 25));
        let triangle = plane(144, 32, |x, y| if x + 5 * y < 6 { 20 } else { 200 });
        assert!(tapered_corner(&triangle, Rect::new(0, 0, 7, 2)));
        assert!(!tapered_corner(&page, Rect::new(0, 0, 7, 2)));
        for (x, y, width, height, keep) in [
            (0, 0, 6, 3, false),
            (138, 0, 6, 3, false),
            (0, 0, 6, 2, true),
            (5, 0, 6, 3, true),
            (0, 0, 12, 3, true),
            (0, 0, 6, 7, true),
        ] {
            let part = LineRegion::new(Rect::new(x, y, width, height));
            let mut lines = given_lines(&page, &[part, body]);
            discard_crop_background(&page, &mut lines);
            assert_eq!(lines.layout.lines.contains(&part.rect), keep);
            assert!(lines.layout.lines.contains(&body.rect));
        }
    }

    #[test]
    fn centered_tip_must_widen_toward_the_bottom() {
        let tip = Rect::new(74, 27, 12, 5);
        let triangle = plane(160, 32, |x, y| {
            if y >= 27 && x.abs_diff(80) <= y - 26 {
                240
            } else {
                104
            }
        });
        assert!(tab_tip(&triangle, tip));
        let dash = plane(160, 32, |x, y| {
            if y >= 27 && x.abs_diff(80) <= 4 {
                240
            } else {
                104
            }
        });
        assert!(!tab_tip(&dash, tip));
        assert!(!tab_tip(&triangle, Rect::new(74, 26, 12, 5)));
    }
}
