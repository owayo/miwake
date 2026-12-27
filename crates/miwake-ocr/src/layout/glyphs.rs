//! 行のインクから字の数を見積もり、1 字の離れた画や小さい記号を扱う。

use std::ops::Range;

use miwake_core::Rect;

use super::GLYPH_FRAME_ASPECT;
use crate::geometry::union;
use crate::plane::{Plane, ink_bounds};
use crate::profile::{extent, has_multiple_text_rows, runs};
use crate::result::Direction;
use crate::ruby::{across, along};

/// 1 字の画をまとめるときに、インクが枠の高さに占める割合の下限。
const GLYPH_INK_COVERAGE: f32 = 0.4;
/// 枠の高さに対してこれ以下の高さのインクは、文字ではなく句読点などの記号。
const TINY_MARK_COVERAGE: f32 = 0.20;

/// ページが 1 字しか入らない枠 (縦横比が 1/[`GLYPH_FRAME_ASPECT`] から [`GLYPH_FRAME_ASPECT`]) か。
/// 高さ 0 のページは枠ではない。
pub(super) fn is_glyph_frame(width: u32, height: u32) -> bool {
    height != 0
        && (1.0 / GLYPH_FRAME_ASPECT..=GLYPH_FRAME_ASPECT).contains(&(width as f32 / height as f32))
}

/// 1 字の、離れた画 (う、こ、き) の行を 1 つにまとめる。
///
/// 文字の行が複数あるページは除く。まとめた高さがページの高さの 4 割以上ある行のうち、
/// 1 字の枠 (縦横比が 1/2〜2) では、上下に独立した字が積まれていない ([`has_stacked_glyph_rows`])
/// 2〜4 行をまとめる。横長のページでは、1〜2 字の上下の部分と分かる行だけをまとめる。
pub(super) fn merge_strokes_of_one_glyph(
    rects: Vec<Rect>,
    width: u32,
    height: u32,
    binary: &Plane,
) -> Vec<Rect> {
    let frame = is_glyph_frame(width, height);
    if !(2..=4).contains(&rects.len())
        || (!frame && width <= height)
        || has_multiple_text_rows(binary, |v| v == 0)
    {
        return rects;
    }
    let Some(bounds) = rects.iter().copied().reduce(union) else {
        return rects;
    };
    if bounds.height as f32 / (height as f32) < GLYPH_INK_COVERAGE {
        return rects;
    }
    let merge = if frame {
        !has_stacked_glyph_rows(binary, &rects)
    } else {
        close_glyph_parts(binary, &rects)
    };
    if merge { vec![bounds] } else { rects }
}

/// 横長のページの行が、同じくらいの高さで上下に分かれた字 (「雪」「意」「雷雲」) の画か。
///
/// 射影の行はページの幅いっぱいなので、インクの範囲で比べる。全体が正方形の升目 1 個分
/// (幅に上下 1/4 のゆとり) に収まること。2 段だけなら、2 字の語まで認める。
fn close_glyph_parts(binary: &Plane, rects: &[Rect]) -> bool {
    let bands: Option<Vec<_>> = rects
        .iter()
        .map(|&r| band_ink(binary, r, Direction::Horizontal))
        .collect();
    let Some(bands) = bands else {
        return false;
    };
    let Some(bounds) = bands.iter().map(|b| b.bounds).reduce(union) else {
        return false;
    };
    let (width, height) = (u64::from(bounds.width), u64::from(bounds.height));
    let cell = 3 * height..=5 * height;
    (cell.contains(&(4 * width)) || (bands.len() == 2 && cell.contains(&(2 * width))))
        && bands
            .windows(2)
            .all(|pair| adjacent_strokes(&pair[0], &pair[1]))
}

/// 上下の帯の高さの比が 3/5 以上、空きが高い方の 1/4 以下で、幅の広い方の 2/3 以上が重なるか。
/// 行間が狭くても、上下ともに字があり片方に 2 字以上並ぶ場合は短い語の 2 行として残す。
fn adjacent_strokes(a: &BandInk, b: &BandInk) -> bool {
    if a.glyphs.min(b.glyphs) >= 1 && a.glyphs.max(b.glyphs) >= 2 {
        return false;
    }
    let (upper, lower) = (a.bounds, b.bounds);
    let taller = u64::from(upper.height.max(lower.height));
    let shorter = u64::from(upper.height.min(lower.height));
    let gap = u64::from(lower.y).saturating_sub(upper.bottom());
    let overlap = upper
        .right()
        .min(lower.right())
        .saturating_sub(u64::from(upper.x.max(lower.x)));
    5 * shorter >= 3 * taller
        && gap > 0
        && 4 * gap <= taller
        && 3 * overlap >= 2 * u64::from(upper.width.max(lower.width))
}

/// ルビを分けた後の行 `after` を、1 字の離れた画としてまとめてよいか。`before` は、ルビの位置と
/// 大きさの行と成分を、ルビだと言えるかを確かめずに、どれもルビとして外したときの行 (この確かめを
/// 入れる前の決まりで読んだ行)。
///
/// 2 つが同じなら (字の一部として行に入れた帯も、取り出すのをやめた成分も無いページ)、よい。違う
/// ページは、`before` の行も 1 字の画としてまとまる ([`merge_strokes_of_one_glyph`]) ときだけ、よい。
/// 帯を入れた行は太くなり、隣の行との高さの比も、まとめた高さがページに占める割合も変わるので、
/// 入れた後の矩形だけで決めると、帯を入れた行と上下に並ぶ別の字の行 (2 段に積んだ語の下の段) まで、
/// 1 行にまとまることがある。帯を入れる前に 1 字の画ではなかったページは、入れた後も 1 字の画では
/// ない (帯を入れた行だけが、1 行にまとまる)。
pub(super) fn merges_as_before(binary: &Plane, before: &[Rect], after: &[Rect]) -> bool {
    let (width, height) = (binary.width as u32, binary.height as u32);
    before == after
        || merge_strokes_of_one_glyph(before.to_vec(), width, height, binary).len() < before.len()
}

/// 行 (縦書きは列) の帯の、実際のインク。
#[derive(Clone, Copy, Debug)]
pub(super) struct BandInk {
    /// インクの外接矩形。
    pub(super) bounds: Rect,
    /// インクの画素の数。
    pub(super) pixels: usize,
    /// 帯の太さと同じくらいの長さと太さを持つ塊 (字) の数。
    pub(super) glyphs: usize,
}

/// 幅 `width`・高さ `height` の外接矩形に `pixels` 画素のインクがある形が、画でできているか
/// (インクが外接矩形の 3/4 以下)。インクの詰まった形は、字ではなく点 (∴ や ： の点)。
pub(super) fn is_stroked(pixels: usize, width: usize, height: usize) -> bool {
    4 * pixels <= 3 * width * height
}

/// 行 (`direction` が縦書きなら列) `rect` の帯の、実際のインクと字の数 (射影の行はページの幅
/// いっぱいなので、行の中のインクを測る)。インクが無ければ `None`。
///
/// 下は横書きの行の言い方で、縦書きの列は、幅と高さ、列と走査線を入れ替えて読む。インクを、インクの
/// 無い列で塊に分け、幅が帯の高さの 0.45〜1.2 倍で、高さが帯の高さの 3/4 以上の、画でできた
/// ([`is_stroked`]) 塊を字と数える。幅の下限は Latin の細い字 (F) と、偏と旁が離れた字の偏を、
/// 上限は 1 字の幅を見込む。字が触れて 1 つになった塊 (小さい字の語) は、細い画 1 本 (帯の高さの
/// 1/12、1 画素以上) 以下のインクの列で分け直し、分けた塊のうち 2 つ以上が字で、字が塊の幅の 85%
/// 以上を占めれば、その字を数える。
pub(super) fn band_ink(binary: &Plane, rect: Rect, direction: Direction) -> Option<BandInk> {
    measure_band(binary, rect, direction, (9, 20))
}

/// 字の幅の下限を高さに対する比で指定して、帯のインクと字の数を測る。
pub(super) fn measure_band(
    binary: &Plane,
    rect: Rect,
    direction: Direction,
    (n, d): (usize, usize),
) -> Option<BandInk> {
    let bounds = ink_bounds(binary, rect);
    if bounds.is_empty() {
        return None;
    }
    // 字の並ぶ向きの位置 `p` (横書きは列)、太さの向きの位置 `q` (横書きは走査線) の画素が、インクか
    let inked = |p: usize, q: usize| match direction {
        Direction::Horizontal => binary.at(p, q) == 0,
        Direction::Vertical => binary.at(q, p) == 0,
    };
    let (span, depth) = (along(bounds, direction), across(bounds, direction));
    let ys = depth.start as usize..depth.end as usize;
    let height = ys.len();
    let left = span.start as usize;
    // インクの外接矩形の左端 (縦書きは上端) から数えた列 (縦書きは走査線) ごとの、インクの画素の数
    let counts: Vec<usize> = (left..span.end as usize)
        .map(|x| ys.clone().filter(|&y| inked(x, y)).count())
        .collect();
    let is_glyph = |cols: &Range<usize>| {
        let width = cols.len();
        let ink_in = |y: usize| cols.clone().any(|i| inked(left + i, y));
        let tall = extent(ys.clone(), ink_in).map_or(0, |r| r.len());
        d * width >= n * height
            && 5 * width <= 6 * height
            && 4 * tall >= 3 * height
            && is_stroked(counts[cols.clone()].iter().sum(), width, tall)
    };
    let thin = (height / 12).max(1);
    let mut glyphs = 0;
    for block in runs(0..counts.len(), 0, |i| counts[i] > 0) {
        if is_glyph(&block) {
            glyphs += 1;
        } else if 5 * block.len() > 6 * height {
            let pieces: Vec<_> = runs(block.clone(), 0, |i| counts[i] > thin)
                .filter(|piece| is_glyph(piece))
                .collect();
            let covered: usize = pieces.iter().map(|piece| piece.len()).sum();
            if pieces.len() >= 2 && 20 * covered >= 17 * block.len() {
                glyphs += pieces.len();
            }
        }
    }
    Some(BandInk {
        bounds,
        pixels: counts.iter().sum(),
        glyphs,
    })
}

/// 行の帯に、上下に独立した字が積まれているか (1 字の離れた画ではない)。
///
/// 上下に隣り合う 2 つの帯 (間の行にインクが無く、空きが高い方の帯の高さの 1/6 以上) が次の
/// どちらかなら、字の行が積まれている。
///
/// - 高さの比が 3/4 以上で、一方の帯に字 ([`band_ink`]) が 2 つ以上、もう一方に 1 つ以上ある
///   (短い語の 2 行)。
/// - 帯が 2 つだけで、どちらの帯のインクも、幅が高さの 2/3〜3/2 (ほぼ正方形。横長の画ではない) の
///   画でできた形 ([`is_stroked`]) で、高さの比が 2/3 以上、2 つの帯をまとめた外接矩形の高さが
///   幅の 2 倍以上ある (1 字ずつの 2 行)。
///
/// 横画を積んだ字 (二、三、こ) の帯は字にならず、小さな画と大きな画 (う、ふ) は高さが合わない。
/// 1 字の部分の間の空きは、ふつう行の間より狭く、間に細い画が残ることもある。ほぼ正方形の部分を
/// 積んだ字 (昌) は、まとめた外接矩形が 1 字の形になる。同じ画素の並びで両方に読める形 (二と、
/// 一 / 一) は、1 字にまとめる。
fn has_stacked_glyph_rows(binary: &Plane, rects: &[Rect]) -> bool {
    let mut bands: Vec<BandInk> = rects
        .iter()
        .filter_map(|&rect| band_ink(binary, rect, Direction::Horizontal))
        .collect();
    bands.sort_by_key(|band| band.bounds.y);
    let two_bands = bands.len() == 2;
    bands.windows(2).any(|pair| {
        let (upper, lower) = (pair[0].bounds, pair[1].bounds);
        let between = upper.bottom() as usize..lower.y as usize;
        let taller = upper.height.max(lower.height);
        let shorter = upper.height.min(lower.height);
        if between.is_empty()
            || 6 * between.len() < taller as usize
            || between.clone().any(|y| binary.row(y).contains(&0))
        {
            return false;
        }
        let (most, least) = (
            pair[0].glyphs.max(pair[1].glyphs),
            pair[0].glyphs.min(pair[1].glyphs),
        );
        let words = 4 * shorter >= 3 * taller && most >= 2 && least >= 1;
        let glyph = |band: &BandInk| {
            let r = band.bounds;
            3 * r.width >= 2 * r.height
                && 2 * r.width <= 3 * r.height
                && is_stroked(band.pixels, r.width as usize, r.height as usize)
        };
        let both = union(upper, lower);
        let one_glyph_each = two_bands
            && glyph(&pair[0])
            && glyph(&pair[1])
            && 3 * shorter >= 2 * taller
            && both.height >= 2 * both.width;
        words || one_glyph_each
    })
}

/// 1 字の枠の中の 1 行が小さな記号 (高さが枠の 2 割以下) なら、行の高さを枠の高さにする。
///
/// 句読点のインクだけを切り出して入力の高さに引き伸ばすと、文字に見えてしまう (`.` が `a`)。
/// 枠を残すと、記号の小ささと位置が残る。
pub(super) fn keep_frame_for_tiny_mark(rects: Vec<Rect>, width: u32, height: u32) -> Vec<Rect> {
    if rects.len() != 1 || !is_glyph_frame(width, height) {
        return rects;
    }
    let r = rects[0];
    if r.height as f32 / height as f32 <= TINY_MARK_COVERAGE {
        vec![Rect::new(r.x, 0, r.width, height)]
    } else {
        rects
    }
}

#[cfg(test)]
mod tests;
