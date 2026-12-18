//! 行の検出。書字方向の判定、横書きの行 (射影、なければ連結成分)、縦書きの列、ルビの分離、1 字の
//! 画の併合、小さな記号の枠、左右の余白の切り詰め、横書きの行の上下の余白。
//!
//! 二値の画像は 0 が前景 (文字)、255 が背景。規則と定数は旧エンジンと同じ。

pub(crate) mod ruled_columns;
mod rules;
pub(crate) mod vertical_panels;

use std::ops::Range;

use miwake_core::{Image, Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

use crate::binarize::Ink;
use crate::diagnostics::{
    EndMark, LayoutInfo, LineMethod, Orientation, OrientationInfo, RubySplit,
};
use crate::geometry::union;
use crate::plane::{Plane, ink_bounds};
use crate::profile::{
    column_counts, extent, fold, glyph_pitches, has_multiple_text_rows, runs, upper_median,
};
use crate::result::{Direction, LineRegion};
use crate::ruby::{can_attach, is_ruby_thickness_in_pixels, parents};

/// 射影の鋭さだけで縦書きを採るページの縦横比 (高さ ÷ 幅) の下限。
const VERTICAL_ASPECT: f32 = 1.5;
/// 1 字しか入らない枠の縦横比の上限 (幅 ÷ 高さと、その逆)。
pub(crate) const GLYPH_FRAME_ASPECT: f32 = 2.0;
/// 1 字の画をまとめるときに、インクが枠の高さに占める割合の下限。
const GLYPH_INK_COVERAGE: f32 = 0.4;
/// 枠の高さに対してこれ以下の高さのインクは、文字ではなく句読点などの記号。
const TINY_MARK_COVERAGE: f32 = 0.20;
/// 1 列を升目に区切って確かめる前に求める、1 字分の高さの行の帯の数。
const GLYPH_BAND_EVIDENCE: usize = 2;
/// 字より小さい周期で畳んだ行のインク量の鋭さが、升目の周期での鋭さのこの割合以上なら、
/// 小さい字の横書きの行が積まれていると見る。
const SMALL_PITCH_SHARPNESS: f64 = 0.6;
/// 升目の境をまたいで上下に続くインクが、列の幅をこの数で割った値を超えると、字の切れ目ではない。
const CELL_BRIDGE_DIVISOR: usize = 4;
/// 明暗が逆の面の帯 ([`is_filled_surface`]) の、インクの範囲に占めるインクの割合の下限 (分子, 分母)。
/// 中に明るい字の行を詰めた面でも 8 割近い。枠で囲んだ行は、上下の枠の走査線が続いても 5 割に届かない。
const SURFACE_INK: (usize, usize) = (3, 5);
/// 面の地の走査線と見る、走査線のインクが、インクの範囲の幅に占める割合の下限 (分子, 分母)。字の行の
/// 上端と下端の走査線は、字の一部しか通らないので、太字の行でも 5 割ほど。字の上端と下端がそろう行
/// (「回」の並び) は届くことがあるが、インクの割合 ([`SURFACE_INK`]) が低い。
const SURFACE_ROW_FILL: (usize, usize) = (4, 5);
/// 面の帯の、上端の側と下端の側のそれぞれに続く、面の地の走査線の数の下限。
const SURFACE_EDGE_ROWS: usize = 3;
/// 1 字の離れた画をまとめないページの、面の帯の高さが、ほかの行の高さに対して持つ比の下限
/// (分子, 分母)。見出しの下の面は、見出しの 2 倍ほどの高さから。大きい字の、太さの揃った横の画
/// (「二」) どうしの差 (1 画素ほど) は、ここに届かない。
const PANEL_OVER_LINES: (u64, u64) = (3, 2);
/// 古典的な検出の横書きの行の枠の、上下それぞれに含める余白の上限の、広げる前の枠の高さに対する
/// 割合 (分子, 分母)。学習した検出の枠が字のまわりに持つ余白 (字の高さの 1〜2 割) に近い値
/// ([`include_row_margins`])。
const ROW_MARGIN: (u64, u64) = (1, 8);
/// 上下に余白を含める行の枠の高さの下限 ([`include_row_margins`])。これより低い枠は、字の行では
/// なく、字のかけら・点・罫の帯とみなして、広げない。
const ROW_MARGIN_MIN_HEIGHT: u32 = 8;
/// 字が 1 つの行とみなす、行のインクの外接矩形の幅の、高さに対する割合の上限 (分子, 分母)。ほぼ
/// 正方形か、それより細い形 ([`has_stacked_glyph_rows`] の字の形と同じ上限)。全角の字が 2 つ並ぶ
/// 行は、ふつうこの上限を超える (16 px の「有償」のインクは 31×15 px で、幅が高さの 2.07 倍)。半角の
/// 2 字までの行は、超えないことが多い。字が 1 つの行には、上下の余白を含めない
/// ([`include_row_margins`])。
const ROW_MARGIN_GLYPH_ASPECT: (u64, u64) = (3, 2);

/// 認識する行の候補。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub rect: Rect,
    pub direction: Direction,
    pub ruby: Vec<Rect>,
    /// ページのグレーではインクが分かれない行の、行ごとに作り直した入力面 (明るい地に暗い文字)。
    pub normalized: Option<Plane>,
    /// 枠の外の字まで延ばした行の、延ばす前の行。縦書きの行は、行末の小さい字 (句読点) まで、
    /// 横書きの行は、行の端の横棒 (「一」「ー」) まで延ばす。延ばした先の字を、読みで確かめるために
    /// 残す (延ばした枠の読みが、延ばす前の枠の読みの、延ばした端に、その字を足したものと認められ
    /// なければ、延ばす前の行を返す。決まりは [`crate::diagnostics::Extension`])。
    pub unextended: Option<Shorter>,
}

/// 延ばす前の行。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shorter {
    pub rect: Rect,
    /// 延ばす前の矩形から作った入力面 ([`Candidate::normalized`] と同じ作り方)。
    pub normalized: Option<Plane>,
    /// 延ばす前の矩形の端が、延ばした先の字を切っていたか (字の一部が、延ばす前の矩形の中にある)。
    /// 横書きの行は、どちらかの側の棒を切っていたか ([`Bars::cut`])。
    pub cut: bool,
    /// 横書きの行の、横棒まで延ばした側。縦書きの行末まで延ばした行は `None`。
    pub bars: Option<Bars>,
}

/// 横書きの行の、端の横棒まで延ばした側。延ばしていない側は `None`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bars {
    /// 行の先頭 (左) の横棒。
    pub leading: Option<Bar>,
    /// 行末 (右) の横棒。
    pub trailing: Option<Bar>,
}

/// 行の枠を延ばした先の横棒が、延ばす前の枠のどこにあったか。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bar {
    /// 延ばす前の枠の外。延ばす前の枠の読みに、棒は出ない。
    Outside,
    /// 延ばす前の枠が切っていた (棒の一部が、延ばす前の枠の中にある)。延ばす前の枠の読みの、その
    /// 側の端に、切れた棒が 1 字 (記号か、横棒の字) として出ることがある。
    Cut,
}

impl Bars {
    /// 延ばす前の枠が、どちらかの側の棒を切っていたか。
    pub(crate) fn cut(&self) -> bool {
        [self.leading, self.trailing].contains(&Some(Bar::Cut))
    }
}

impl Candidate {
    /// 入力面 `input` を持つ、横書きでルビの無いラベル。
    pub(crate) fn label(rect: Rect, input: Plane) -> Candidate {
        Candidate {
            rect,
            direction: Direction::Horizontal,
            ruby: Vec::new(),
            normalized: Some(input),
            unextended: None,
        }
    }
}

/// 行の検出の結果。
pub(crate) struct Lines {
    pub orientation: OrientationInfo,
    pub layout: LayoutInfo,
    pub candidates: Vec<Candidate>,
    /// 行末の句読点だけを囲む枠の行と、その句読点まで延ばした縦書きの列の組 (番号は `candidates`
    /// の添字。列の順)。句読点の行は、読みで確かめて結果から外すことがある ([`EndMark`])。
    /// `candidates` を並べ替えたり減らしたりするときは、番号も合わせる ([`Lines::retain`])。
    pub end_marks: Vec<EndMark>,
}

impl Lines {
    /// 候補のうち `keep` が真のものだけを、順を保って残す。行末の句読点の組 ([`Lines::end_marks`])
    /// は、両端の番号を残した候補の番号に振り直し、片方でも候補が消えた組は外す。
    pub(crate) fn retain(&mut self, keep: impl Fn(&Candidate) -> bool) {
        let kept: Vec<bool> = self.candidates.iter().map(keep).collect();
        // 元の番号ごとの、残した候補の中の番号
        let mut next = 0;
        let position: Vec<Option<usize>> = kept
            .iter()
            .map(|&kept| {
                kept.then(|| {
                    next += 1;
                    next - 1
                })
            })
            .collect();
        let mut flags = kept.iter();
        self.candidates
            .retain(|_| *flags.next().expect("one flag per candidate"));
        let moved = |i: usize| position.get(i).copied().flatten();
        self.end_marks = self
            .end_marks
            .iter()
            .filter_map(|pair| {
                Some(EndMark {
                    column: moved(pair.column)?,
                    mark: moved(pair.mark)?,
                    ..*pair
                })
            })
            .collect();
    }
}

/// 二値画像から本文を検出する。親が一意な独立ルビを本文から外し、指定時に矩形を記録する。
pub(crate) fn detect_lines(
    binary: &Plane,
    gray: &Plane,
    ink: Ink,
    ruby_separation: bool,
) -> Result<Lines> {
    detect_page_lines(binary, gray, ink, ruby_separation, &[])
}

/// 面の中と外を別の極性で二値化したページでは、面の境をはさむ 2 列をルビの親子にしない。
fn detect_page_lines(
    binary: &Plane,
    gray: &Plane,
    ink: Ink,
    ruby_separation: bool,
    panels: &[Rect],
) -> Result<Lines> {
    let (width, height) = (binary.width as u32, binary.height as u32);
    let orientation = detect_orientation(binary, ink);
    let vertical = orientation.used == Orientation::Vertical;

    // 連結成分のマスク。要るときだけ、1 度だけ作る
    let mut mask: Option<Image> = None;

    // 横書きは射影を先に使い、行が見つからないときだけ連結成分を使う (連結成分は、上下に離れた画を
    // 持つ字 (ニ、三) を別の行に分けてしまう)
    let (method, mut detected_rects) = if vertical {
        let mut rects = columns(binary);
        if let [one] = rects.as_slice()
            && u64::from(one.width) * 2 >= u64::from(width)
            && ink == Ink::Strokes
            && let Some(inner) = ruled_columns::columns_in_frame(binary)
        {
            rects = inner;
        }
        (LineMethod::Columns, rects)
    } else {
        let lines = lines_by_projection(binary);
        if lines.is_empty() {
            let ink = mask.insert(ink_mask(binary)?);
            (LineMethod::Components, lines_by_components(ink)?)
        } else {
            (LineMethod::Projection, lines)
        }
    };

    let direction = if vertical {
        Direction::Vertical
    } else {
        Direction::Horizontal
    };
    let mut bounds: Vec<_> = detected_rects
        .iter()
        .map(|&r| ink_bounds(binary, r))
        .collect();
    if vertical && ink == Ink::Strokes {
        for (column, bounds) in detected_rects.iter_mut().zip(&mut bounds) {
            if let Some(interior) = inside_column_frame(binary, *column, *bounds) {
                *column = interior;
                *bounds = ink_bounds(binary, interior);
            }
        }
    }
    // 明暗が逆の面の帯は、字の行ではないので、ルビの親にも子にもしない。線だけの枠で囲まれた行の
    // ルビは、枠の中の字に対してもルビの大きさであること。見分けるのは、ページ全体のしきい値で
    // 二値化したページの、射影の行と列だけ (局所のしきい値の二値の画像 (Ink::Rims) で地がインクに
    // なるのは、面ではなく、明るい字のまわり)
    let projected = matches!(method, LineMethod::Projection | LineMethod::Columns);
    let mut shapes: Vec<_> = bounds
        .iter()
        .map(|&b| {
            if !projected || ink != Ink::Strokes {
                LineShape::Text
            } else if is_filled_surface(binary, b, direction) {
                LineShape::Surface
            } else {
                framed_content(binary, b, direction).map_or(LineShape::Text, LineShape::Framed)
            }
        })
        .collect();
    if projected && ink == Ink::Strokes {
        rules::mark(binary, gray, &bounds, direction, &mut shapes);
    }
    let owners = parents_among_text_lines(&bounds, &shapes, direction, panels);
    let mut annotations = vec![Vec::new(); detected_rects.len()];
    for (i, owner) in owners.iter().enumerate() {
        if let Some(parent) = *owner {
            annotations[parent].push(bounds[i]);
        }
    }
    let mut after_ruby = Vec::new();
    let mut ruby = ruby_separation.then(Vec::new);
    let kept: Vec<usize> = (0..detected_rects.len())
        .filter(|&i| owners[i].is_none() && shapes[i] != LineShape::Rule)
        .collect();
    for &i in &kept {
        let line = detected_rects[i];
        if let Some(splits) = &mut ruby {
            let split = if annotations[i].is_empty() {
                let ink = match &mut mask {
                    Some(ink) => ink,
                    None => mask.insert(ink_mask(binary)?),
                };
                separate_ruby(ink, &line, vertical)?
            } else {
                RubySplit {
                    body: line,
                    ruby: std::mem::take(&mut annotations[i]),
                }
            };
            after_ruby.push(split.body);
            splits.push(split);
        } else {
            after_ruby.push(line);
        }
    }

    // 明暗が逆の面の帯は 1 字の画ではないので、帯が主になるページ ([`has_panel_band`]) の行はまとめない
    let has_rules = shapes.contains(&LineShape::Rule);
    let after_merge = if vertical || has_rules || has_panel_band(&bounds, &shapes, &kept) {
        after_ruby.clone()
    } else {
        merge_strokes_of_one_glyph(after_ruby.clone(), width, height, binary)
    };
    let merged_strokes = after_merge != after_ruby;
    // 線を含むページは 1 字の枠ではない。本文が 1 行だけ残っても、線まで含むページ全体へ広げない。
    let after_tiny_mark = if has_rules {
        after_merge.clone()
    } else {
        keep_frame_for_tiny_mark(after_merge.clone(), width, height)
    };
    let tiny_mark_frame = after_tiny_mark != after_merge;
    // 行の前後の余白 (横書きの経路 (Mixed を含む) は左右、縦書きは上下) を切り詰める
    let lines = trim_line_ends(binary, after_tiny_mark.clone(), vertical);
    let trimmed = after_tiny_mark
        .iter()
        .zip(&lines)
        .map(|(a, b)| a != b)
        .collect();

    // 画をまとめる場合は、寄せた行のルビも 1 行に集める。
    let candidates = lines
        .iter()
        .enumerate()
        .map(|(i, &rect)| Candidate {
            rect,
            direction,
            normalized: None,
            unextended: None,
            ruby: if merged_strokes {
                ruby.iter()
                    .flatten()
                    .flat_map(|s| s.ruby.iter().copied())
                    .collect()
            } else {
                ruby.as_ref()
                    .and_then(|splits| splits.get(i))
                    .map(|s| s.ruby.clone())
                    .unwrap_or_default()
            },
        })
        .collect();

    Ok(Lines {
        orientation,
        layout: LayoutInfo {
            method,
            detected: detected_rects,
            ruby,
            after_ruby,
            merged_strokes,
            after_merge,
            tiny_mark_frame,
            after_tiny_mark,
            trimmed,
            vertical_panels: Vec::new(),
            ruled_columns: None,
            panel_refinement: None,
            lines,
        },
        candidates,
        end_marks: Vec::new(),
    })
}

/// 行 (`bounds` の添字 `lines`) のうちに、明暗が逆の面の帯 (`shapes[i]` が [`LineShape::Surface`]) で、
/// 横長 (幅が高さより大きい) で、ほかのどの行よりも [`PANEL_OVER_LINES`] 倍以上高く、上に別の行がある
/// ものがあるか。
///
/// 見出しと、そのすぐ下の面の帯だけのページは、1 字の枠の形をしていても、1 字の離れた画ではない
/// ([`merge_strokes_of_one_glyph`] でまとめない)。大きい字の太い画も、面の帯と同じ塗りの形になる
/// ことがあるが、縦の画 (「!」) は横長ではなく、横の画 (「二」「三」) は同じ太さの画と並ぶので、
/// ほかの行より際立って高い横長の帯にはならない。字の上の部分が塗りの帯に見える太い字 (角張った
/// 「旦」の「日」) は、帯の上に行が無い。
fn has_panel_band(bounds: &[Rect], shapes: &[LineShape], lines: &[usize]) -> bool {
    let (numerator, denominator) = PANEL_OVER_LINES;
    let taller = |band: Rect, line: Rect| {
        u64::from(band.height) * denominator >= u64::from(line.height) * numerator
    };
    lines.iter().any(|&i| {
        let band = bounds[i];
        shapes[i] == LineShape::Surface
            && band.width > band.height
            && lines.iter().all(|&j| j == i || taller(band, bounds[j]))
            && lines
                .iter()
                .any(|&j| j != i && bounds[j].bottom() <= u64::from(band.y))
    })
}

/// ルビの親子を決めるときの、行の形。
#[derive(Clone, Copy, Debug, PartialEq)]
enum LineShape {
    /// 字の行。
    Text,
    /// 本文から離れた罫線や枠の辺。認識候補から外す。
    Rule,
    /// 明暗が逆の面の帯 ([`is_filled_surface`])。ルビの親にも子にもしない。
    Surface,
    /// 線だけの枠で囲まれた行 ([`framed_content`])。値は、枠の線の内側のインクの範囲。
    Framed(Rect),
}

/// 字の行どうしで、ルビの親子を決める。決まりは [`parents`] と同じ (親になれる行がちょうど 1 つで、
/// その行がほかの行の子でない)。
///
/// - 明暗が逆の面の帯 ([`LineShape::Surface`]) は、親にも子にもしない。帯をはさむ 2 行
///   ([`crosses_between`]) も、親子の候補にしない (帯を外すと、帯の上の行 (縦書きは右の列) が、帯の
///   向こうの行のルビになれることがある)。
/// - 線だけの枠で囲まれた行 ([`LineShape::Framed`]) は、親の候補には今までどおり数え (大きさと位置は
///   枠の行で測る)、親に決まった後で、子の太さが枠の中の字の太さに対してもルビの大きさ
///   ([`is_ruby_thickness_in_pixels`]) であることを確かめる。合わなければ、子は本文に残す。枠の行の
///   太さは、枠の線と中の余白を含むので、それだけでは、中の字と同じ大きさの枠のすぐ上の見出しも、
///   ルビの大きさに見える。候補を数えるときに外すと、親が決まらずに本文に残っていた行が、ほかの行の
///   ルビになることがある。
///
/// 極性をそろえた縦書きの面 (`panels`) の境を越える列は、親の候補を数える前に除く。
/// 添字は `bounds` の添字。
fn parents_among_text_lines(
    bounds: &[Rect],
    shapes: &[LineShape],
    direction: Direction,
    panels: &[Rect],
) -> Vec<Option<usize>> {
    if panels.is_empty() && shapes.iter().all(|&shape| shape == LineShape::Text) {
        return parents(bounds, |_| direction);
    }
    let (bands, text): (Vec<usize>, Vec<usize>) =
        (0..bounds.len()).partition(|&i| matches!(shapes[i], LineShape::Surface | LineShape::Rule));
    let thickness = |r: Rect| match direction {
        Direction::Horizontal => r.height,
        Direction::Vertical => r.width,
    };
    // 子 `child` が親 `parent` のルビになれる形で、2 行の間を帯が横切らないか
    let attaches = |child: usize, parent: usize| {
        let (a, b) = (bounds[child].x, bounds[parent].x);
        can_attach(bounds[child], bounds[parent], direction)
            && !panels.iter().any(|p| {
                (a < p.x) != (b < p.x) || (u64::from(a) < p.right()) != (u64::from(b) < p.right())
            })
            && !bands.iter().any(|&band| {
                crosses_between(bounds[band], bounds[child], bounds[parent], direction)
            })
    };
    // 親 `parent` が枠の行なら、子 `child` が、枠の中の字に対してもルビの大きさか
    let fits_frame = |child: usize, parent: usize| match shapes[parent] {
        LineShape::Framed(content) => {
            is_ruby_thickness_in_pixels(thickness(bounds[child]), thickness(content))
        }
        _ => true,
    };
    let mut owners = vec![None; bounds.len()];
    for &child in &text {
        let mut candidates = text
            .iter()
            .copied()
            .filter(|&parent| parent != child && attaches(child, parent));
        let first = candidates.next();
        owners[child] = first
            .filter(|_| candidates.next().is_none())
            .filter(|&parent| fits_frame(child, parent));
    }
    owners
        .iter()
        .map(|owner| owner.filter(|&parent| owners[parent].is_none()))
        .collect()
}

/// 行 (縦書きは列) のインクの範囲 `bounds` が、線だけの枠で囲まれた行なら、枠の線の内側のインクの範囲。
///
/// 枠は、上下の端の走査線と左右の端の画素の列が、どれも 1 つにつながったインクで、辺の長さの
/// [`SURFACE_ROW_FILL`] 以上を通る範囲。線の太さは、端から続く、その形の走査線 (画素の列) の数。
/// 行の向きに 1 字の枠より長い (長さが太さの [`GLYPH_FRAME_ASPECT`] 倍を超える) ものだけを枠とする。
///
/// - 1 字の中の囲み (「回」「国」) は、行の向きに長くない。
/// - 囲みの字を並べた行 (「回回回」) は、上下の端の走査線が字の間で切れる。
/// - 下線や、上下の罫だけの行は、左右の端の画素の列がつながらない。
/// - 角の丸い枠 (台詞の枠) は、端の走査線と画素の列が丸みの分だけ短く、丸みが辺の長さの 1/10 を
///   超えると届かない。
/// - 枠の中にインクが無ければ、枠の行としない。
fn framed_content(binary: &Plane, bounds: Rect, direction: Direction) -> Option<Rect> {
    let (length, thickness) = match direction {
        Direction::Horizontal => (bounds.width, bounds.height),
        Direction::Vertical => (bounds.height, bounds.width),
    };
    if f64::from(length) <= f64::from(thickness) * f64::from(GLYPH_FRAME_ASPECT) {
        return None;
    }
    let inside = frame_interior(binary, bounds)?;
    let content = ink_bounds(binary, inside);
    (content.width > 0 && content.height > 0).then_some(content)
}

/// 四辺それぞれに長く続くインクがあり、内側に余地がある枠の、線を含まない内側。
fn frame_interior(binary: &Plane, bounds: Rect) -> Option<Rect> {
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    let (fill, whole) = SURFACE_ROW_FILL;
    // 1 つにつながったインクが、`range` の長さの 4/5 以上を通るか
    let spans = |range: Range<usize>, ink: &dyn Fn(usize) -> bool| {
        let longest = runs(range.clone(), 0, ink).map(|run| run.len()).max();
        longest.unwrap_or(0) * whole >= range.len() * fill
    };
    let row_is_line = |y: usize| spans(xs.clone(), &|x| binary.at(x, y) == 0);
    let column_is_line = |x: usize| spans(ys.clone(), &|y| binary.at(x, y) == 0);
    let top = ys.clone().take_while(|&y| row_is_line(y)).count();
    let bottom = ys.clone().rev().take_while(|&y| row_is_line(y)).count();
    let left = xs.clone().take_while(|&x| column_is_line(x)).count();
    let right = xs.clone().rev().take_while(|&x| column_is_line(x)).count();
    if top == 0
        || bottom == 0
        || left == 0
        || right == 0
        || top + bottom >= ys.len()
        || left + right >= xs.len()
    {
        return None;
    }
    Some(Rect::new(
        bounds.x + left as u32,
        bounds.y + top as u32,
        (xs.len() - left - right) as u32,
        (ys.len() - top - bottom) as u32,
    ))
}

/// 帯 `band` が、子の行 `child` と親の行 `parent` の間を横切るか。横書きは子が親の上にあり、帯が子の
/// 下端と親の上端の間で、子と親の両方と左右に重なる。縦書きは子 (ルビの側) が親の右にあり、帯が親の
/// 右端と子の左端の間で、子と親の両方と上下に重なる。
fn crosses_between(band: Rect, child: Rect, parent: Rect, direction: Direction) -> bool {
    match direction {
        Direction::Horizontal => {
            let left = band.x.max(child.x).max(parent.x);
            let right = band.right().min(child.right()).min(parent.right());
            child.bottom() <= u64::from(band.y)
                && band.bottom() <= u64::from(parent.y)
                && u64::from(left) < right
        }
        Direction::Vertical => {
            let top = band.y.max(child.y).max(parent.y);
            let bottom = band.bottom().min(child.bottom()).min(parent.bottom());
            parent.right() <= u64::from(band.x)
                && band.right() <= u64::from(child.x)
                && u64::from(top) < bottom
        }
    }
}

/// 射影の行 (縦書きは列) のインクの範囲 `bounds` が、ページと明暗が逆の面 (明るいページの暗い面、
/// 暗いページの明るい面) の帯か。`direction` は行の向き。
///
/// ページ全体のしきい値の二値の画像では、明暗が逆の面は地の全体がインクになり、射影は面の全体を
/// 1 つの行 (縦書きは列) にする。帯の太さ (横書きは高さ、縦書きは幅) は字の行の太さではないので、
/// ルビの大きさの比 ([`parents`]) が意味を持たない。インクの割合が [`SURFACE_INK`] 以上で、太さの
/// 両端 (横書きは上端と下端、縦書きは左端と右端) の [`SURFACE_EDGE_ROWS`] 本ずつの走査線 (縦書きは
/// 画素の列) が、どれも行の長さの [`SURFACE_ROW_FILL`] 以上インク (面の地) の範囲を、面の帯とする。
///
/// - 字の行は、両端の走査線が字の一部しか通らない。太字の行も、字の間が空く。
/// - 下線を引いた行は、下端の側だけが続く。
/// - 枠で囲んだ行や、上下に罫を引いた行は、両端が続いても、インクの割合が低い。
/// - 面は、両端の側の地と、その間の字の入る中からなる。太さが [`SURFACE_EDGE_ROWS`] の 3 倍に
///   満たない塗り (罫、1 字の離れた点) は、帯にしない。
/// - 縦書きの字の列は、列の幅が字の幅でそろうので、左右の端の画素の列も多くの字が通る。字と字の間
///   には、列の幅のどこにもインクの無い行があるので、どの行にもインクのある面の地と分かれる。
fn is_filled_surface(binary: &Plane, bounds: Rect, direction: Direction) -> bool {
    let vertical = direction == Direction::Vertical;
    // 行の向きの長さと、それを横切る太さ
    let (length, thickness) = if vertical {
        (bounds.height as usize, bounds.width as usize)
    } else {
        (bounds.width as usize, bounds.height as usize)
    };
    if thickness < 3 * SURFACE_EDGE_ROWS {
        return false;
    }
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    if vertical && ys.clone().any(|y| !binary.row(y)[xs.clone()].contains(&0)) {
        return false;
    }
    // 太さの向きの位置 `p` (横書きは走査線 y、縦書きは画素の列 x) にある、範囲の中のインクの数
    let ink_at = |p: usize| {
        if vertical {
            ys.clone().filter(|&y| binary.at(p, y) == 0).count()
        } else {
            binary.row(p)[xs.clone()]
                .iter()
                .filter(|&&v| v == 0)
                .count()
        }
    };
    let across = if vertical { xs.clone() } else { ys.clone() };
    let (fill, whole) = SURFACE_ROW_FILL;
    let mut edges = across
        .clone()
        .take(SURFACE_EDGE_ROWS)
        .chain(across.clone().rev().take(SURFACE_EDGE_ROWS));
    if !edges.all(|p| ink_at(p) * whole >= length * fill) {
        return false;
    }
    let (share, whole) = SURFACE_INK;
    across.map(ink_at).sum::<usize>() * whole >= length * thickness * share
}

/// 連結成分のマスク。二値の画像の前景 (0) を 255、背景を 0 にする。
fn ink_mask(binary: &Plane) -> Result<Image> {
    binary.map(|v| if v == 0 { 255 } else { 0 }).to_image()
}

/// ページが 1 字しか入らない枠 (縦横比が 1/[`GLYPH_FRAME_ASPECT`] から [`GLYPH_FRAME_ASPECT`]) か。
/// 高さ 0 のページは枠ではない。
fn is_glyph_frame(width: u32, height: u32) -> bool {
    height != 0
        && (1.0 / GLYPH_FRAME_ASPECT..=GLYPH_FRAME_ASPECT).contains(&(width as f32 / height as f32))
}

/// ページが縦長 (高さが幅の [`VERTICAL_ASPECT`] 倍以上) か。
fn looks_vertical(width: u32, height: u32) -> bool {
    height as f32 >= width as f32 * VERTICAL_ASPECT
}

/// 射影の鋭さ (分散 ÷ 平均²)。山と谷がはっきりしているほど大きい。
fn profile_sharpness(profile: &[f64]) -> f64 {
    if profile.is_empty() {
        return 0.0;
    }
    let n = profile.len() as f64;
    let mean = profile.iter().sum::<f64>() / n;
    if mean < 1e-9 {
        return 0.0;
    }
    let variance = profile.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    variance / (mean * mean)
}

/// 前景の帯の数と、帯の太さ・帯の間の空白の中央値。外側の余白は含めない。
fn band_spacing(profile: &[f64], minimum: f64) -> Option<(usize, usize, usize)> {
    let bands: Vec<_> = runs(0..profile.len(), 0, |i| profile[i] >= minimum).collect();
    let mut gaps: Vec<_> = bands.windows(2).map(|p| p[1].start - p[0].end).collect();
    let gap = upper_median(&mut gaps)?;
    let mut widths: Vec<_> = bands.iter().map(|b| b.len()).collect();
    Some((bands.len(), upper_median(&mut widths)?, gap))
}

/// 字の間隔が詰まり、列の間に広い余白がある縦組み。縦横に同じ大きさの字が並ぶことを
/// 確かめ、表の横長のセルや、横書きの段組みを列として読まないようにする。
fn has_spaced_columns(rows: &[f64], columns: &[f64], min_bands: usize) -> bool {
    band_spacing(columns, column_ink_minimum(rows.len()) as f64).is_some_and(
        |(_, width, column_gap)| are_spaced_columns(rows, width, column_gap, min_bands),
    )
}

/// 列の帯の太さ `width` と列の間の空白 `column_gap` (どちらも中央値) と、行ごとの前景の数 `rows`
/// から、字の間隔が詰まり、列の間に広い余白があるか ([`has_spaced_columns`] の決まり)。
fn are_spaced_columns(rows: &[f64], width: usize, column_gap: usize, min_bands: usize) -> bool {
    if width < 3 || column_gap * 2 < width {
        return false;
    }
    let Some((bands, height, glyph_gap)) = band_spacing(rows, 1.0) else {
        return false;
    };
    bands >= min_bands
        && height * 2 >= width
        && width * 2 >= height
        && column_gap >= 2 * glyph_gap
        && glyph_gap * 2 <= height
}

/// 縦長でないページで、明暗が逆の面の列を除くと、字の間隔が詰まり、列の間に広い余白がある
/// 縦組み ([`has_spaced_columns`]) になるか。
///
/// 面の列は、ページの高さのほとんどにわたってどの行にもインク (面の地) があるので、行の射影を
/// 1 本の帯にし、字の間の空きを隠す。面の列は、列ごとの射影の帯 ([`column_runs`]) のうち、インクの
/// 範囲 ([`ink_bounds`]) の高さが幅の 2 倍を超え、明暗が逆の面の帯 ([`is_filled_surface`]) である
/// もの。面の列のインクを行の射影から除き、列の帯の太さからも除く。列の間は、実際の空白の幅で
/// 測る (面の列をはさむ 2 つの空白は、面の幅を足さずに、それぞれ 1 つの間として数える)。面の列の
/// ほかに、字の列が 2 本以上あること。
fn has_spaced_columns_beside_panels(binary: &Plane, rows: &[f64], columns: &[f64]) -> bool {
    let (panels, text): (Vec<Rect>, Vec<Rect>) =
        column_runs(binary.width, binary.height, |x| columns[x] as usize)
            .into_iter()
            .map(|run| ink_bounds(binary, run))
            .partition(|&b| {
                u64::from(b.height) > 2 * u64::from(b.width)
                    && is_filled_surface(binary, b, Direction::Vertical)
            });
    if panels.is_empty() || text.len() < 2 {
        return false;
    }
    let xs_of = |p: &Rect| p.x as usize..p.right() as usize;
    let mut rows = rows.to_vec();
    for panel in &panels {
        for (y, row) in rows.iter_mut().enumerate() {
            *row -= binary.row(y)[xs_of(panel)]
                .iter()
                .filter(|&&v| v == 0)
                .count() as f64;
        }
    }
    let in_panel = |x: usize| panels.iter().any(|p| xs_of(p).contains(&x));
    // 列の帯は、面の列も帯のまま数えて、間の空白を測る。帯の太さには、面の列を入れない
    let minimum = column_ink_minimum(binary.height) as f64;
    let bands: Vec<_> = runs(0..columns.len(), 0, |x| columns[x] >= minimum).collect();
    let mut gaps: Vec<_> = bands.windows(2).map(|p| p[1].start - p[0].end).collect();
    let mut widths: Vec<_> = bands
        .iter()
        .filter(|band| !in_panel(band.start))
        .map(|band| band.len())
        .collect();
    match (upper_median(&mut widths), upper_median(&mut gaps)) {
        (Some(width), Some(column_gap)) => are_spaced_columns(&rows, width, column_gap, 3),
        _ => false,
    }
}

/// 薄い枠の左右の辺が列射影の幅に届かず、中央の列に上下の辺だけが入る場合。
/// 本文の左右に延びる二辺と、それを結ぶ縦の辺を確かめてから、枠の内側に認識範囲を収める。
fn inside_column_frame(binary: &Plane, column: Rect, bounds: Rect) -> Option<Rect> {
    if bounds.width != column.width || u64::from(bounds.height) <= 2 * u64::from(bounds.width) {
        return None;
    }
    let xs = column.x as usize..column.right() as usize;
    let top = binary.row(bounds.y as usize);
    if xs.start == 0
        || xs.end == binary.width
        || top[xs.start - 1] != 0
        || top[xs.end] != 0
        || top[xs.clone()].contains(&255)
    {
        return None;
    }
    let bottom = binary.row(bounds.bottom() as usize - 1);
    if bottom[xs.clone()].contains(&255) {
        return None;
    }
    let left = top[..xs.start]
        .iter()
        .rposition(|&v| v != 0)
        .map_or(0, |x| x + 1);
    let right = xs.end + top[xs.end..].iter().take_while(|&&v| v == 0).count();
    if bottom[left..right].contains(&255)
        || (bounds.y as usize..bounds.bottom() as usize)
            .any(|y| binary.at(left, y) != 0 || binary.at(right - 1, y) != 0)
    {
        return None;
    }
    let frame = Rect::new(left as u32, bounds.y, (right - left) as u32, bounds.height);
    let inside = frame_interior(binary, frame)?;
    // 上下で枠とみなした全走査線が左右の辺を結ぶこと。上下端に接した本文の横画を枠の厚みに含めない。
    if (bounds.y..inside.y)
        .chain(inside.bottom() as u32..bounds.bottom() as u32)
        .any(|y| binary.row(y as usize)[left..right].contains(&255))
    {
        return None;
    }
    if inside.x >= column.x || inside.right() <= column.right() {
        return None;
    }
    let result = Rect::new(column.x, inside.y, column.width, inside.height);
    // 枠から少なくとも一行離れた本文だけを対象にする。枠に接した横画は切り落とさない。
    let ys = result.y as usize..result.bottom() as usize;
    let blank = |y: usize| !binary.row(y)[xs.clone()].contains(&0);
    (blank(ys.start) && blank(ys.end - 1)).then_some(result)
}

/// 帯のインクが、縦に長く、隙間なく塗られた長方形なら、その上下の範囲。
fn vertical_rule(
    binary: &Plane,
    xs: Range<usize>,
    ys: Range<usize>,
    columns: &[f64],
) -> Option<Range<usize>> {
    let height = columns[xs.start] as usize;
    if height < 5 * xs.len() || !xs.clone().all(|x| columns[x] as usize == height) {
        return None;
    }
    let span = extent(ys, |y| binary.at(xs.start, y) == 0)?;
    (span.len() == height
        && span
            .clone()
            .all(|y| binary.row(y)[xs.clone()].iter().all(|&v| v == 0)))
    .then_some(span)
}

/// 列に沿う罫や枠を除いた射影で、縦組みの字の間隔を確かめる。短いセルの表を拾わないよう、
/// 残った字の行の帯は 5 本以上必要。行の検出と認識に使う画像には線を残す。
fn has_spaced_columns_beside_rules(binary: &Plane, rows: &[f64], columns: &[f64]) -> bool {
    let mut text_rows = rows.to_vec();
    let mut text_columns = columns.to_vec();
    let mut removed = false;
    let page_ink = extent(0..binary.width, |x| columns[x] > 0.0);
    // 幅 1 px の枠の上下の辺も含めて帯を作る。枠を除いた後で再び帯を分けると、内側の縦罫も見つかる。
    for xs in runs(0..binary.width, 0, |x| columns[x] > 0.0) {
        // 塗りの縦線も四辺のそろった枠も、帯の両端に長く続くインクがある。普通の字の帯はここで除く。
        let (fill, whole) = SURFACE_ROW_FILL;
        let edge = columns[xs.start].min(columns[xs.end - 1]);
        if columns[xs.clone()]
            .iter()
            .any(|&n| n * fill as f64 > edge * whole as f64)
        {
            continue;
        }
        let band = Rect::new(xs.start as u32, 0, xs.len() as u32, binary.height as u32);
        let bounds = ink_bounds(binary, band);
        // 1 字の囲みを枠にしない。複数の列を囲む外枠は、ページのインクの幅いっぱいに達する。
        let may_frame = u64::from(bounds.height) > 2 * u64::from(bounds.width)
            || page_ink.as_ref() == Some(&xs);
        let inside = may_frame.then(|| frame_interior(binary, bounds)).flatten();
        if let Some(inner) = inside {
            for y in bounds.y as usize..bounds.bottom() as usize {
                let keep = if (inner.y as usize..inner.bottom() as usize).contains(&y) {
                    inner.x as usize..inner.right() as usize
                } else {
                    xs.end..xs.end
                };
                for x in (xs.start..keep.start).chain(keep.end..xs.end) {
                    if binary.at(x, y) == 0 {
                        text_rows[y] -= 1.0;
                        text_columns[x] -= 1.0;
                    }
                }
            }
            removed = true;
        }
        let body = inside.unwrap_or(bounds);
        let ys = body.y as usize..body.bottom() as usize;
        let body_columns = body.x as usize..body.right() as usize;
        let bands: Vec<_> = runs(body_columns, 0, |x| text_columns[x] > 0.0).collect();
        for rule in bands {
            if let Some(span) = vertical_rule(binary, rule.clone(), ys.clone(), &text_columns) {
                for row in &mut text_rows[span] {
                    *row -= rule.len() as f64;
                }
                text_columns[rule].fill(0.0);
                removed = true;
            }
        }
    }
    removed && has_spaced_columns(&text_rows, &text_columns, 5)
}

/// 縦長のページに、ほぼ正方形の字が詰めて 1 列に並ぶか ([`is_glyph_column`])。
fn has_single_glyph_column(binary: &Plane, ink: Ink, rows: &[f64], columns: &[f64]) -> bool {
    let minimum = column_ink_minimum(rows.len()) as f64;
    let min_width = minimum_column_width(columns.len(), rows.len());
    let mut bands =
        runs(0..columns.len(), 0, |x| columns[x] >= minimum).filter(|band| band.len() >= min_width);
    let Some(column) = bands.next() else {
        return false;
    };
    if bands.next().is_some() {
        return false;
    }
    is_glyph_column(binary, ink, column, |y| rows[y] > 0.0)
}

/// 列 `xs` に、ほぼ正方形の字が詰めて並ぶか。`has_ink(y)` は、行 `y` に列のインクがあるか。
/// 画が離れた字もあるので、すべての帯が 1 字分の高さになる必要はない。
///
/// 字と字が触れた帯や、1 字が上下に割れた帯は 1 字分の高さにならない。行の帯で決まらないときは、
/// 1 字分の高さの帯が [`GLYPH_BAND_EVIDENCE`] 本以上あれば、列を升目に区切って ([`glyph_cells`])
/// 同じことを確かめる。
fn is_glyph_column(
    binary: &Plane,
    ink: Ink,
    xs: Range<usize>,
    has_ink: impl Fn(usize) -> bool,
) -> bool {
    let Some(span) = extent(0..binary.height, &has_ink) else {
        return false;
    };
    let width = xs.len();
    if span.len() < 3 * width {
        return false;
    }
    let is_glyph = |height: usize| 3 * height >= 2 * width && 2 * height <= 3 * width;
    // 字の高さのものが 3 つ以上あり、インクの範囲の半分以上を覆うか。
    let cover = |heights: &[usize]| {
        let glyphs = heights.iter().filter(|&&height| is_glyph(height));
        glyphs.clone().count() >= 3 && glyphs.sum::<usize>() * 2 >= span.len()
    };
    let bands: Vec<_> = runs(span.clone(), 0, &has_ink)
        .map(|band| band.len())
        .collect();
    if cover(&bands) {
        return true;
    }
    // 縁のインクは字の画ではないので、升目には区切れない。1 字分の高さの帯が足りない列も、
    // 1 行に 1 字が並ぶ証拠が無いので、升目では確かめない。
    if ink != Ink::Strokes
        || bands.iter().filter(|&&height| is_glyph(height)).count() < GLYPH_BAND_EVIDENCE
    {
        return false;
    }
    // 間に空の升目がある並びは、字の間を空けたラベル。
    glyph_cells(binary, xs).is_some_and(|cells| !cells.contains(&0) && cover(&cells))
}

/// 列 `xs` のインクのある範囲を字の升目に区切ったときの、升目ごとのインクの高さ (インクの無い
/// 升目は 0)。字の升目に区切れなければ `None`。
///
/// 升目の周期は、行のインク量を畳んだ平均が最も鋭くなる、字 1 つ分の周期 ([`glyph_pitches`])。
/// 字より小さい周期でも [`SMALL_PITCH_SHARPNESS`] 倍以上鋭ければ、小さい字の横書きの行が積まれている。
/// 升目の境は、近くの、上下に続くインクが最も少ない行の間に置く。そこでも列の幅の
/// 1/[`CELL_BRIDGE_DIVISOR`] より多くの画素が続くなら、字の切れ目ではない (塗り面や図)。
fn glyph_cells(binary: &Plane, xs: Range<usize>) -> Option<Vec<usize>> {
    let ink_in = |y: usize| binary.row(y)[xs.clone()].iter().map(|&v| v == 0);
    let ys = extent(0..binary.height, |y| ink_in(y).any(|ink| ink))?;
    let rows: Vec<_> = ys
        .clone()
        .map(|y| ink_in(y).filter(|&ink| ink).count())
        .collect();
    // 行 y と、その上の行の両方にインクのある列の数。
    let bridges: Vec<_> = std::iter::once(0)
        .chain((ys.start + 1..ys.end).map(|y| {
            ink_in(y - 1)
                .zip(ink_in(y))
                .filter(|&(above, below)| above && below)
                .count()
        }))
        .collect();
    let width = xs.len();
    let limit = width / 2;
    let (pitch, best) = glyph_pitches(width)
        .filter_map(|pitch| Some((pitch, fold(&rows, 0..rows.len(), pitch, limit)?)))
        .max_by(|a, b| {
            let by_pitch = b.0.cmp(&a.0);
            a.1.sharpness.total_cmp(&b.1.sharpness).then(by_pitch)
        })?;
    let repeats_within_a_glyph = (3..=width * 7 / 10)
        .filter_map(|small| fold(&rows, 0..rows.len(), small, limit))
        .any(|small| small.sharpness >= SMALL_PITCH_SHARPNESS * best.sharpness);
    if repeats_within_a_glyph {
        return None;
    }
    let ink_height = |cell: Range<usize>| extent(cell, |y| rows[y] > 0).map_or(0, |ink| ink.len());
    let radius = (pitch / 9).max(1);
    let mut cells = Vec::new();
    let mut top = 0;
    // 端から radius 以内の境は置かない (端の半端な升目は、隣の升目に含める)。
    for center in (best.phase..rows.len())
        .step_by(pitch)
        .filter(|&center| center > radius && center + radius < rows.len())
    {
        let cut = (center - radius..=center + radius)
            .min_by_key(|&y| (bridges[y], rows[y], y.abs_diff(center)))
            .expect("the range around a boundary is not empty");
        if bridges[cut] * CELL_BRIDGE_DIVISOR > width {
            return None;
        }
        cells.push(ink_height(top..cut));
        top = cut;
    }
    cells.push(ink_height(top..rows.len()));
    Some(cells)
}

/// 細いルビの列が本文の列の右に付いた、縦書きの列の組。
struct AnnotatedColumns {
    /// 列のインクの範囲。右の列から並ぶ。
    bounds: Vec<Rect>,
    /// 列ごとの、ルビとして付いた本文の列の添字。本文の列は `None`。
    owners: Vec<Option<usize>>,
}

impl AnnotatedColumns {
    /// 細いルビの列が繰り返し本文の右に付くと、縦の射影には列間の広い余白が残らない。列ごとの
    /// 前景の数 `columns` から [`columns`] と同じ決まりで探した列のうち、親が 1 つに決まる細い列
    /// ([`parents`]) をルビとし、本文の列が 2 本以上あり、どれも高さが幅の 3 倍以上で、ルビが付く
    /// ときの列の組。
    fn find(binary: &Plane, columns: &[f64]) -> Option<AnnotatedColumns> {
        // 横書きのページの多くは列が 4 本に満たないので、インクの範囲を測る前に除く
        let rects = column_runs(binary.width, binary.height, |x| columns[x] as usize);
        if rects.len() < 4 {
            return None;
        }
        // どの本文の列にもルビが付くなら、列の半分以上がルビになれる細い列 (幅が 3 以上で、最も太い
        // 列の幅の 3/5 以下。[`parents`] の条件) になる。同じ幅の帯が多数並ぶ横長の画像などを、列の
        // 数の 2 乗の組を調べる前に除く
        let widest = rects.iter().map(|r| u64::from(r.width)).max().unwrap_or(0);
        let narrow = rects
            .iter()
            .filter(|r| r.width >= 3 && u64::from(r.width) * 5 <= widest * 3)
            .count();
        if narrow * 2 < rects.len() {
            return None;
        }
        let bounds: Vec<_> = rects.into_iter().map(|r| ink_bounds(binary, r)).collect();
        let owners = parents(&bounds, |_| Direction::Vertical);
        let mut bodies = 0;
        for (i, b) in bounds.iter().enumerate() {
            if owners[i].is_some() {
                continue;
            }
            if b.height < 3 * b.width || !owners.contains(&Some(i)) {
                return None;
            }
            bodies += 1;
        }
        (bodies >= 2).then_some(AnnotatedColumns { bounds, owners })
    }

    /// 本文の列がどれも字の列で ([`is_glyph_column`])、右に付いた列の字がルビの大きさで、横書きの
    /// 表の行の値ではないか。
    ///
    /// 横書きの表も、ラベルの列の右に値の列が付いて、同じ形の列の組になる。
    ///
    /// - 2 字以上のラベルの列は、行の帯 (1 字の高さ) が列の幅より低く、字の列にならない。
    /// - 1 字のラベルの列は字の列になる。値が本文と同じ大きさの字なら、高さが列の幅の 3/4
    ///   ほどある。ルビの字は本文の半分ほどの大きさなので、ルビの列のインクの帯 (字) の過半が、
    ///   付いた本文の列の幅の 3/5 (ルビの列の幅の上限と同じ) 以下の高さであることを確かめる。
    ///   帯を 1 つずつ数えるので、仮名が触れて 1 つの帯になった語が少しあっても決まる。
    /// - 値が小さい字でも、表の値は行ごとに 1 つずつ、ラベルと同じベースラインに並ぶ。ルビの列の
    ///   帯を、間が本文の列の幅の 1/4 に満たなければまとめて塊 (読みの語、上下に割れた 1 字) に
    ///   する。高さが本文の列の幅の 3/5 以下の塊の下端の上下、本文の列の幅の 1/8 以内で、本文の
    ///   列のインクが切れるなら行の値と数え、行の値が塊の過半なら表と見る。ルビは、仮名が本文の字の
    ///   半分の送りで続く (塊が高い) か、本文の字の上端か上下の中央に寄る (塊の下端が本文の字の
    ///   途中にある)。
    ///
    /// 値を行の上下の中央にそろえた表は、字ごとに 1 字の読みを中付きにしたルビと、値を行の上端に
    /// そろえた表は、肩付きにしたルビと同じ形になり、見分けない (縦書きとして読む)。
    fn is_ruby_beside_glyph_columns(&self, binary: &Plane, ink: Ink) -> bool {
        // 列 `r` の x の範囲で、行 y にインクがあるか
        let ink_in = |r: Rect| {
            let xs = r.x as usize..r.right() as usize;
            move |y: usize| binary.row(y)[xs.clone()].contains(&0)
        };
        let with_owners = || self.bounds.iter().copied().zip(self.owners.iter().copied());
        let glyph_columns = with_owners()
            .filter(|(_, owner)| owner.is_none())
            .all(|(body, _)| {
                is_glyph_column(
                    binary,
                    ink,
                    body.x as usize..body.right() as usize,
                    ink_in(body),
                )
            });
        if !glyph_columns {
            return false;
        }
        // ルビの列の字 (インクのある行の帯) の数と、そのうち小さい字の数。塊の数と、
        // そのうち行の値の数
        let (mut glyphs, mut small) = (0, 0);
        let (mut clusters, mut row_values) = (0, 0);
        for (ruby, owner) in with_owners() {
            let Some(body) = owner.map(|i| self.bounds[i]) else {
                continue;
            };
            let width = body.width as usize;
            let ys = ruby.y as usize..ruby.bottom() as usize;
            for band in runs(ys.clone(), 0, ink_in(ruby)) {
                glyphs += 1;
                small += usize::from(band.len() * 5 <= width * 3);
            }
            let in_body = ink_in(body);
            // 本文の列のインクが、行 y の手前で切れるか (y は切れ目の下の行。ページの下端も切れ目)
            let ink_ends_at = |y: usize| in_body(y - 1) && (y == binary.height || !in_body(y));
            let reach = width / 8;
            for cluster in runs(ys, (width - 1) / 4, ink_in(ruby)) {
                clusters += 1;
                // 塊の下端の上下 `reach` 画素の中に、本文の列のインクの切れ目があるか。ラベルの下の
                // 画が離れていても、離れた画の下端で切れる
                let end = cluster.end;
                let near = (end.saturating_sub(reach).max(1)..=(end + reach).min(binary.height))
                    .any(ink_ends_at);
                row_values += usize::from(cluster.len() * 5 <= width * 3 && near);
            }
        }
        small * 2 > glyphs && row_values * 2 <= clusters
    }
}

/// 行ごと・列ごとの前景の数と、その鋭さから見た向き。採った向き (`used`) は、射影から見た向きの
/// ままにしてある。
fn projections(binary: &Plane) -> (Vec<f64>, Vec<f64>, OrientationInfo) {
    let (h, w) = (binary.height, binary.width);
    let rows: Vec<f64> = (0..h)
        .map(|y| binary.row(y).iter().filter(|&&v| v == 0).count() as f64)
        .collect();
    let columns: Vec<f64> = column_counts(binary, |v| v == 0)
        .into_iter()
        .map(|c| c as f64)
        .collect();
    let row_sharpness = profile_sharpness(&rows);
    let column_sharpness = profile_sharpness(&columns);
    let ratio = if column_sharpness < 1e-9 {
        f64::INFINITY
    } else {
        row_sharpness / column_sharpness
    };
    let detected = if ratio > 1.5 {
        Orientation::Horizontal
    } else if ratio < 0.67 {
        Orientation::Vertical
    } else {
        Orientation::Mixed
    };
    let info = OrientationInfo {
        row_sharpness,
        column_sharpness,
        detected,
        looks_vertical: looks_vertical(w as u32, h as u32),
        used: detected,
    };
    (rows, columns, info)
}

/// 射影の鋭さから見た向きと、ページの縦横比・列間隔・ルビの列も考慮して採った向き。
///
/// - 縦長のページは、射影の鋭さが縦書きか、字が詰めて 1 列に並ぶか、射影の鋭さがどちらとも言えず
///   細いルビの列が本文の右に付くなら ([`AnnotatedColumns::find`])、縦書きにする。
/// - 縦長でないページは、本文の字の列の右に付いた細い列が、表の値ではなくルビなら、縦書きにする
///   ([`AnnotatedColumns::is_ruby_beside_glyph_columns`])。
/// - どちらのページも、字の間隔が詰まって列の間に広い余白があれば ([`has_spaced_columns`])、
///   縦書きにする。
/// - 縦長でないページは、ページ全体のしきい値で二値化したページ (`Ink::Strokes`) なら、明暗が逆の
///   面の列を除いた射影でも、字の間隔と列の間の余白を確かめる ([`has_spaced_columns_beside_panels`])。
///   列に沿う縦罫や枠があるときは、その線を除いて字の間隔を確かめる ([`has_spaced_columns_beside_rules`])。
///   射影の鋭さとルビの列の組は、除く前の射影で確かめる。
///
/// ほかは、射影の鋭さが縦書きでも横書きにする。
pub(crate) fn detect_orientation(binary: &Plane, ink: Ink) -> OrientationInfo {
    let (rows, columns, mut info) = projections(binary);
    let detected = info.detected;
    let tall = info.looks_vertical;
    // 縦長のページでは、射影の鋭さがどちらとも言えないときだけ、ルビの列の組を探す
    info.used = if (tall
        && (detected == Orientation::Vertical
            || has_single_glyph_column(binary, ink, &rows, &columns)))
        || has_spaced_columns(&rows, &columns, 3)
        || ((!tall || detected == Orientation::Mixed)
            && AnnotatedColumns::find(binary, &columns).is_some_and(|annotated| {
                tall || annotated.is_ruby_beside_glyph_columns(binary, ink)
            }))
        || (!tall
            && ink == Ink::Strokes
            && (has_spaced_columns_beside_panels(binary, &rows, &columns)
                || has_spaced_columns_beside_rules(binary, &rows, &columns)))
    {
        Orientation::Vertical
    } else if detected == Orientation::Vertical {
        Orientation::Horizontal
    } else {
        detected
    };
    info
}

/// 行の向きが射影の外で決まるページ (学習した検出、渡した領域) の、書字方向の記録。
///
/// 射影の値は診断のために測る。採った向きは行の向きから決める。全部が横書きなら横書き、全部が
/// 縦書きなら縦書き、混じるか行が無ければ [`Orientation::Mixed`]。
pub(crate) fn orientation_of(
    binary: &Plane,
    directions: impl IntoIterator<Item = Direction>,
) -> OrientationInfo {
    let (_, _, mut info) = projections(binary);
    let (mut horizontal, mut vertical) = (false, false);
    for direction in directions {
        match direction {
            Direction::Horizontal => horizontal = true,
            Direction::Vertical => vertical = true,
        }
    }
    info.used = match (horizontal, vertical) {
        (true, false) => Orientation::Horizontal,
        (false, true) => Orientation::Vertical,
        _ => Orientation::Mixed,
    };
    info
}

/// 呼ぶ側が渡した領域を、検出せずに、そのまま認識する行にする。順は渡した順で、ルビは分けない。
pub(crate) fn given_lines(binary: &Plane, regions: &[LineRegion]) -> Lines {
    Lines {
        orientation: orientation_of(binary, regions.iter().map(|region| region.direction)),
        layout: LayoutInfo {
            method: LineMethod::Given,
            detected: Vec::new(),
            ruby: None,
            after_ruby: Vec::new(),
            merged_strokes: false,
            after_merge: Vec::new(),
            tiny_mark_frame: false,
            after_tiny_mark: Vec::new(),
            trimmed: Vec::new(),
            vertical_panels: Vec::new(),
            ruled_columns: None,
            panel_refinement: None,
            lines: regions.iter().map(|region| region.rect).collect(),
        },
        candidates: regions
            .iter()
            .map(|region| Candidate {
                rect: region.rect,
                direction: region.direction,
                ruby: Vec::new(),
                normalized: None,
                unextended: None,
            })
            .collect(),
        end_marks: Vec::new(),
    }
}

/// 行を前景のある行と数える画素の数の下限。ページの幅の 1% (1 以上) を `f32` で計算する。
///
/// [`column_ink_minimum`] と [`band_ink_minimum`](crate::profile::band_ink_minimum) は計算の型が違い、
/// とても広いページでは値が 1 違う。
fn row_ink_minimum(width: usize) -> usize {
    (width as f32 * 0.01).max(1.0) as usize
}

/// 列を前景のある列と数える画素の数の下限。ページの高さの 1% (1 以上) を `f64` で計算する。
fn column_ink_minimum(height: usize) -> usize {
    (height as f64 * 0.01).max(1.0) as usize
}

fn minimum_column_width(width: usize, height: usize) -> usize {
    (width.min(height) / 50).max(2)
}

/// 画素が少ない帯を独立した行に加えるとき、横に文字が並ぶ幅があるかを見る。
/// すでに十分な前景のある帯にはこの条件を課さないので、1 字の行も残る。
fn spans_text_width(binary: &Plane, rows: std::ops::Range<usize>) -> bool {
    let height = rows.len();
    // 離れた縦罫線と小さな記号を合わせて、横に長い文字列と数えない。
    runs(0..binary.width, height, |x| {
        rows.clone().any(|y| binary.at(x, y) == 0)
    })
    .any(|span| span.len() > height)
}

/// 横書きの行の芯を探し、その上下に続く細い画も同じ行に含める。
fn lines_by_projection(binary: &Plane) -> Vec<Rect> {
    let (h, w) = (binary.height, binary.width);
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let minimum = row_ink_minimum(w);
    let counts: Vec<_> = (0..h)
        .map(|y| {
            binary
                .row(y)
                .iter()
                .filter(|&&v| v == 0)
                .take(minimum)
                .count()
        })
        .collect();
    // 細い縦罫線が全行を横切る場合、その画素だけの走査線へ行を広げない。
    let floor = counts
        .iter()
        .min()
        .copied()
        .filter(|&n| n < minimum)
        .unwrap_or(0);
    let seed = minimum.min(floor + 3);
    let mut bands: Vec<std::ops::Range<usize>> = Vec::new();
    for core in runs(0..h, 0, |y| counts[y] >= seed) {
        let reach = (core.len() / 3).clamp(2, 8);
        let above = counts[..core.start]
            .iter()
            .rev()
            .take(reach)
            .take_while(|&&n| n > floor)
            .count();
        let below = counts[core.end..]
            .iter()
            .take(reach)
            .take_while(|&&n| n > floor)
            .count();
        let band = core.start - above..core.end + below;
        if let Some(last) = bands.last_mut()
            && band.start <= last.end
        {
            last.end = last.end.max(band.end);
        } else {
            bands.push(band);
        }
    }
    let mut lines: Vec<Rect> = bands
        .into_iter()
        .filter(|rows| {
            rows.len() >= 2
                && (counts[rows.clone()]
                    .windows(2)
                    .any(|pair| pair == [minimum, minimum])
                    || spans_text_width(binary, rows.clone()))
        })
        .map(|rows| Rect::new(0, rows.start as u32, w as u32, rows.len() as u32))
        .collect();
    let mut heights: Vec<u32> = lines.iter().map(|r| r.height).collect();
    if let Some(median) = upper_median(&mut heights) {
        let minimum = (h / 50).max(2).min((median as usize / 2).max(2));
        lines.retain(|r| r.height as usize >= minimum);
    }
    lines
}

/// 連結成分 (8 近傍) を縦の重なりで行にまとめる。`ink` は前景が 0 でないマスク。
///
/// 外接矩形の面積がページの 1/10000 (16 以上) 未満か、半分を超える成分は捨てる。成分を上から順に、
/// 縦の重なりが低い方の高さの半分以上ある最初の行に足し、無ければ新しい行にする。
///
/// 成分の番号は、最も上の行の最も左の画素の順。成分は上から並んでいるので、行も上端の順にでき、
/// 上端が同じ行は見つけた順に並ぶ。
fn lines_by_components(ink: &Image) -> Result<Vec<Rect>> {
    let labels = connected_components(ink, Connectivity::Eight)?;
    debug_assert!(labels.components().is_sorted_by_key(|c| c.bounds.y));
    let total = ink.width() as u64 * ink.height() as u64;
    let min_area = (total / 10000).max(16);
    let max_area = total / 2;
    let components = labels
        .components()
        .iter()
        .map(|c| c.bounds)
        .filter(|b| (min_area..=max_area).contains(&b.area()));
    let mut lines: Vec<Rect> = Vec::new();
    for c in components {
        match lines.iter_mut().find(|line| shares_a_line(line, &c)) {
            Some(line) => *line = union(*line, c),
            None => lines.push(c),
        }
    }
    Ok(lines)
}

/// 2 つの矩形の縦の重なりが、低い方の高さの半分以上か。
fn shares_a_line(a: &Rect, b: &Rect) -> bool {
    let top = a.y.max(b.y);
    let bottom = (a.y + a.height).min(b.y + b.height);
    let lower = a.height.min(b.height);
    bottom > top && lower > 0 && (bottom - top) * 2 >= lower
}

/// 列ごとの射影で縦書きの列を探す。前景が高さの 1% 以上ある列を右から並べる。
/// 細い帯を除く幅の下限はページの短辺を基準にし、列が増えても横幅に比例して大きくしない。
fn columns(binary: &Plane) -> Vec<Rect> {
    let counts = column_counts(binary, |v| v == 0);
    column_runs(binary.width, binary.height, |x| counts[x])
}

/// 幅 `width`・高さ `height` のページの、列 x ごとの前景の数 `count(x)` から、[`columns`] と同じ
/// 決まりで列を探す。
fn column_runs(width: usize, height: usize, count: impl Fn(usize) -> usize) -> Vec<Rect> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let minimum = column_ink_minimum(height);
    let min_width = minimum_column_width(width, height);
    let mut rects: Vec<Rect> = runs(0..width, 0, |x| count(x) >= minimum)
        .filter(|xs| xs.len() >= min_width)
        .map(|xs| Rect::new(xs.start as u32, 0, xs.len() as u32, height as u32))
        .collect();
    rects.sort_by_key(|r| std::cmp::Reverse(r.x));
    rects
}

/// 本文と同じ枠に入ったルビ。本文の帯より完全に外にある成分だけを取り出す。
fn separate_ruby(ink: &Image, line: &Rect, vertical: bool) -> Result<RubySplit> {
    let unchanged = RubySplit {
        body: *line,
        ruby: Vec::new(),
    };
    let Some(area) = line.intersection(&ink.bounds()) else {
        return Ok(unchanged);
    };
    let labels = connected_components(&ink.crop(area)?, Connectivity::Eight)?;
    let size = |b: Rect| if vertical { b.width } else { b.height };
    let boxes = labels.components();
    let Some(largest) = boxes.iter().map(|c| size(c.bounds)).max() else {
        return Ok(unchanged);
    };
    let core = boxes
        .iter()
        .map(|c| c.bounds)
        .filter(|&b| size(b) * 3 >= largest * 2)
        .reduce(union);
    let Some(core) = core else {
        return Ok(unchanged);
    };
    let mut ruby = Vec::new();
    let mut body = None;
    for component in boxes {
        let b = component.bounds;
        let outside = if vertical {
            u64::from(b.x) >= core.right()
        } else {
            b.bottom() <= u64::from(core.y)
        };
        let cross = size(b);
        if outside && cross >= 3 && cross * 5 >= size(core) && cross * 5 <= size(core) * 3 {
            ruby.push(Rect::new(area.x + b.x, area.y + b.y, b.width, b.height));
        } else {
            body = Some(body.map_or(b, |rest| union(rest, b)));
        }
    }
    let Some(b) = body else {
        return Ok(unchanged);
    };
    if ruby.is_empty() {
        return Ok(unchanged);
    }
    let body = Rect::new(area.x + b.x, area.y + b.y, b.width, b.height);
    // 分離したものが本文の帯に残る点・画と交差する場合は元の行を保つ。
    if ruby.iter().any(|r| {
        if vertical {
            u64::from(r.x) < body.right()
        } else {
            r.bottom() > u64::from(body.y)
        }
    }) {
        return Ok(unchanged);
    }
    Ok(RubySplit { body, ruby })
}

/// 1 字の、離れた画 (う、こ、き) の行を 1 つにまとめる。
///
/// 行が 2〜4 個で、文字の行が複数あるページではなく、ページが 1 字の枠 (縦横比が 1/2〜2) で、
/// 行をまとめた高さがページの高さの 4 割以上なら、すべての行の外接矩形を 1 行にする。ただし、
/// 上下に独立した字が積まれていれば ([`has_stacked_glyph_rows`]。短い語を 2 行積んだボタンなど)、
/// 行のまま残す。
fn merge_strokes_of_one_glyph(
    rects: Vec<Rect>,
    width: u32,
    height: u32,
    binary: &Plane,
) -> Vec<Rect> {
    if !(2..=4).contains(&rects.len())
        || !is_glyph_frame(width, height)
        || has_multiple_text_rows(binary, |v| v == 0)
    {
        return rects;
    }
    let Some(bounds) = rects.iter().copied().reduce(union) else {
        return rects;
    };
    if bounds.height as f32 / height as f32 >= GLYPH_INK_COVERAGE
        && !has_stacked_glyph_rows(binary, &rects)
    {
        vec![bounds]
    } else {
        rects
    }
}

/// 行の帯の、実際のインク。
#[derive(Clone, Copy, Debug)]
struct BandInk {
    /// インクの外接矩形。
    bounds: Rect,
    /// インクの画素の数。
    pixels: usize,
    /// 帯の高さと同じくらいの幅と高さを持つ塊 (字) の数。
    glyphs: usize,
}

/// 幅 `width`・高さ `height` の外接矩形に `pixels` 画素のインクがある形が、画でできているか
/// (インクが外接矩形の 3/4 以下)。インクの詰まった形は、字ではなく点 (∴ や ： の点)。
fn is_stroked(pixels: usize, width: usize, height: usize) -> bool {
    4 * pixels <= 3 * width * height
}

/// 行 `rect` の帯の、実際のインクと字の数 (射影の行はページの幅いっぱいなので、行の中のインクを
/// 測る)。インクが無ければ `None`。
///
/// インクを、インクの無い列で塊に分け、幅が帯の高さの 0.45〜1.2 倍で、高さが帯の高さの 3/4 以上の、
/// 画でできた ([`is_stroked`]) 塊を字と数える。幅の下限は Latin の細い字 (F) と、偏と旁が離れた
/// 字の偏を、上限は 1 字の幅を見込む。字が触れて 1 つになった塊 (小さい字の語) は、細い画 1 本
/// (帯の高さの 1/12、1 画素以上) 以下のインクの列で分け直し、分けた塊のうち 2 つ以上が字で、字が
/// 塊の幅の 85% 以上を占めれば、その字を数える。
fn band_ink(binary: &Plane, rect: Rect) -> Option<BandInk> {
    let bounds = ink_bounds(binary, rect);
    if bounds.is_empty() {
        return None;
    }
    let height = bounds.height as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    let left = bounds.x as usize;
    // インクの外接矩形の左端から数えた列ごとの、インクの画素の数
    let counts: Vec<usize> = (left..bounds.right() as usize)
        .map(|x| ys.clone().filter(|&y| binary.at(x, y) == 0).count())
        .collect();
    let is_glyph = |cols: &Range<usize>| {
        let width = cols.len();
        let ink_in = |y: usize| cols.clone().any(|i| binary.at(left + i, y) == 0);
        let tall = extent(ys.clone(), ink_in).map_or(0, |r| r.len());
        20 * width >= 9 * height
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
        .filter_map(|&rect| band_ink(binary, rect))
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
fn keep_frame_for_tiny_mark(rects: Vec<Rect>, width: u32, height: u32) -> Vec<Rect> {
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

/// 行の前後の余白 (横書きは左右、縦書きは上下) を切り詰める。射影の行はページの幅いっぱい、列は
/// ページの高さいっぱいなので、そのまま縮尺すると、短い行が入力の最大の幅に押し込まれる。行の
/// あとに長い余白が続く入力は、行末の句読点も読み落としやすい。
///
/// インクの前後に行の太さ (横書きは高さ、縦書きは幅) の 1/4 (1 以上) を残し、捨てる長さが行の
/// 太さの 2 倍を超えるときだけ切り詰める。1 字の枠 (行が 1 つで、ページの行の向きの長さが、
/// もう一方の長さの 2 倍以下) はそのまま。
fn trim_line_ends(binary: &Plane, mut rects: Vec<Rect>, vertical: bool) -> Vec<Rect> {
    // 矩形の (行の向きの始まり, 行の向きの長さ, 行の太さ)
    let along = |r: &Rect| {
        if vertical {
            (r.y, r.height, r.width)
        } else {
            (r.x, r.width, r.height)
        }
    };
    let (_, length, thickness) = along(&binary.bounds());
    if rects.len() == 1 && f64::from(length) <= f64::from(thickness) * f64::from(GLYPH_FRAME_ASPECT)
    {
        return rects;
    }
    for rect in &mut rects {
        let Some(area) = rect.intersection(&binary.bounds()) else {
            continue;
        };
        let ink = ink_bounds(binary, area);
        if ink.is_empty() {
            continue;
        }
        let (start, length, _) = along(&area);
        let (ink_start, ink_length, _) = along(&ink);
        // 残す余白と、切り詰めるかどうかは、画像に収める前の行の太さで決める
        let (_, _, thickness) = along(rect);
        let pad = (thickness / 4).max(1);
        let first = ink_start.saturating_sub(pad).max(start);
        let last = (ink_start + ink_length)
            .saturating_add(pad)
            .min(start + length);
        if length - (last - first) > thickness.saturating_mul(2) {
            if vertical {
                (rect.y, rect.height) = (first, last - first);
            } else {
                (rect.x, rect.width) = (first, last - first);
            }
        }
    }
    rects
}

/// 古典的な検出の横書きの行の枠に、上下の余白を含める。
///
/// 射影と連結成分の行の枠は、インクのある走査線だけの帯で、字の上下に余白が無い (左右は、
/// [`trim_line_ends`] が切り詰めるときも、行の高さの 1/4 を残す)。学習した検出の枠は、字の
/// まわりに余白を含む。余白の無い枠は、最上段の走査線がそのままモデルの入力の上端になり、
/// 小さい字を形の近い字に読み違えやすい (16 px の「償」を「價」)。
///
/// 自前の入力面を持たない横書きの行 ([`Candidate::normalized`] が `None`) のうち、枠の高さが
/// [`ROW_MARGIN_MIN_HEIGHT`] 以上のものを、上下に同じ数の走査線だけ広げる。
///
/// - 数の上限は、広げる前の枠の高さの [`ROW_MARGIN`] (端数は切り上げ)。
/// - 広げるのは、枠のすぐ外から続く、枠の列の範囲に二値の画像 `binary` のインクが無い走査線だけ。
///   インクのある走査線の手前と、ページの端で止まる。上と下で数えて、少ないほうに合わせる。片側に
///   1 本も無ければ、広げない (下だけに余白のある入力は、余白の無い入力より読み違えが多い。上下が
///   同じ数なら、行の中心も動かない)。
/// - 左右は変えない。地の色で足すこともしない (実画面で測ると、地の色の帯を足した入力は、
///   読み違えが増えた)。
/// - 字が 1 つの行 (インクの外接矩形の幅が、高さの [`ROW_MARGIN_GLYPH_ASPECT`] まで) は、広げない。
///   1 枚に 1 字の画像で測ると、余白を含めた枠は、仮名と漢字の読み違えが増えた (英数字と記号は
///   減ったが、合計は増える)。インクの無い枠も、ここで戻る。
/// - ページと明暗が逆の面の帯 ([`is_filled_surface`]。`ink` が字の画のページだけ) は、広げない。
///   帯の上下の端は面の地で、字のインクではない (中の字は、面の中に余白を持つ)。広げると、面の
///   上下に、ページの地の帯が付く。
///
/// 行ごとに、広げる前の枠と二値の画像だけから決める (ほかの行の広げた枠は見ない)。上下に並ぶ
/// 2 行の間が狭いときは、どちらの枠も、間のインクの無い走査線を含む (枠が重なるのは、インクの無い
/// 走査線だけ)。候補の数と順、ルビ、色面から取り出したラベル、縦書きの行は変えない。
/// [`LayoutInfo::lines`] も、広げた後の矩形にする。検出の各段の記録は変えない (広げる前の矩形は、
/// 左右を切り詰めた後のもので、色面のあるページの
/// [`PanelRefinement::before`](crate::diagnostics::PanelRefinement::before) のほかには残らない)。
pub(crate) fn include_row_margins(binary: &Plane, ink: Ink, lines: &mut Lines) {
    debug_assert_eq!(lines.layout.lines.len(), lines.candidates.len());
    for (candidate, line) in lines.candidates.iter_mut().zip(&mut lines.layout.lines) {
        if candidate.direction == Direction::Horizontal && candidate.normalized.is_none() {
            candidate.rect = with_row_margins(binary, ink, candidate.rect);
            *line = candidate.rect;
        }
    }
}

/// 行の枠 `rect` を、[`include_row_margins`] の決まりで上下に広げた矩形。広げないときは `rect`。
fn with_row_margins(binary: &Plane, ink: Ink, rect: Rect) -> Rect {
    if rect.height < ROW_MARGIN_MIN_HEIGHT || !binary.bounds().contains(&rect) {
        return rect;
    }
    let inked = ink_bounds(binary, rect);
    let (wide, tall) = ROW_MARGIN_GLYPH_ASPECT;
    if tall * u64::from(inked.width) <= wide * u64::from(inked.height) {
        return rect;
    }
    if ink == Ink::Strokes && is_filled_surface(binary, inked, Direction::Horizontal) {
        return rect;
    }
    let (numerator, denominator) = ROW_MARGIN;
    let most = (u64::from(rect.height) * numerator).div_ceil(denominator) as usize;
    let xs = rect.x as usize..rect.right() as usize;
    let blank = |y: usize| !binary.row(y)[xs.clone()].contains(&0);
    let (top, bottom) = (rect.y as usize, rect.bottom() as usize);
    let above = (1..=most.min(top)).take_while(|&k| blank(top - k)).count();
    let below = (bottom..binary.height.min(bottom + most))
        .take_while(|&y| blank(y))
        .count();
    let margin = above.min(below) as u32;
    Rect::new(
        rect.x,
        rect.y - margin,
        rect.width,
        rect.height + 2 * margin,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    /// 255 の地に、`ink(x, y)` が真の画素を 0 にした二値の画像。
    fn binary(w: usize, h: usize, ink: impl Fn(usize, usize) -> bool) -> Plane {
        plane(w, h, |x, y| if ink(x, y) { 0 } else { 255 })
    }

    // 二値のページから直接作る試験では、グレーの原画像も同じ。
    fn detect_lines(binary: &Plane, ink: Ink, ruby_separation: bool) -> Result<Lines> {
        super::detect_lines(binary, binary, ink, ruby_separation)
    }

    fn mask(p: &Plane) -> Image {
        ink_mask(p).unwrap()
    }

    fn spans(rects: &[Rect]) -> Vec<(u32, u32, u32, u32)> {
        rects
            .iter()
            .map(|r| (r.x, r.y, r.width, r.height))
            .collect()
    }

    #[test]
    fn dropping_lines_renumbers_the_end_marks_and_removes_the_broken_ones() {
        // x 0・20・40・60・80 の 5 行。組は (0, 1)、(2, 4)、(3, 4)
        let regions: Vec<_> = (0..5)
            .map(|k| LineRegion::new(Rect::new(20 * k, 0, 10, 10)))
            .collect();
        let blank = binary(100, 20, |_, _| false);
        let ink = Rect::new(1, 2, 3, 4);
        let pair = |column, mark| EndMark {
            column,
            mark,
            ink,
            reading: None,
        };
        let mut lines = given_lines(&blank, &regions);
        lines.end_marks = vec![pair(0, 1), pair(2, 4), pair(3, 4)];
        // 何も落とさなければ、組はそのまま
        lines.retain(|_| true);
        assert_eq!(lines.end_marks, [pair(0, 1), pair(2, 4), pair(3, 4)]);
        // x 20 と 60 の行を落とす。句読点の行が消えた (0, 1) と、列が消えた (3, 4) は外れ、(2, 4) は
        // 残した行の番号 (1, 2) になる。行の順は変わらない
        lines.retain(|c| ![20, 60].contains(&c.rect.x));
        let xs: Vec<_> = lines.candidates.iter().map(|c| c.rect.x).collect();
        assert_eq!(xs, [0, 40, 80]);
        assert_eq!(lines.end_marks, [pair(1, 2)]);
        // 全部を落とすと、組も無い
        lines.retain(|_| false);
        assert!(lines.candidates.is_empty() && lines.end_marks.is_empty());
    }

    #[test]
    fn orientation_follows_the_sharper_projection() {
        let bars = binary(200, 100, |x, y| {
            ((20..30).contains(&y) || (60..70).contains(&y)) && (10..190).contains(&x)
        });
        assert_eq!(
            detect_orientation(&bars, Ink::Strokes).detected,
            Orientation::Horizontal
        );
        let columns = binary(200, 200, |x, y| {
            (10..190).contains(&y)
                && ((20..35).contains(&x) || (80..95).contains(&x) || (140..155).contains(&x))
        });
        assert_eq!(
            detect_orientation(&columns, Ink::Strokes).detected,
            Orientation::Vertical
        );
        let blank = binary(100, 100, |_, _| false);
        let empty = detect_orientation(&blank, Ink::Strokes);
        assert_eq!((empty.row_sharpness, empty.column_sharpness), (0.0, 0.0));
        assert_eq!(empty.used, Orientation::Horizontal);
        assert!(looks_vertical(100, 150));
        assert!(!looks_vertical(100, 149));
    }

    #[test]
    fn wide_vertical_pages_keep_every_column_in_reading_order() {
        for columns in [2, 3, 5, 8, 32] {
            let page = binary(16 + columns * 24, 120, |x, y| {
                (8..8 + columns * 24).contains(&x)
                    && (x - 8) % 24 < 11
                    && (10..106).contains(&y)
                    && (y - 10) % 12 < 10
            });
            let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
            assert_eq!(lines.orientation.used, Orientation::Vertical);
            assert!(lines.layout.panel_refinement.is_none());
            assert_eq!(lines.candidates.len(), columns);
            for (i, line) in lines.candidates.iter().enumerate() {
                assert_eq!(line.direction, Direction::Vertical);
                assert_eq!(line.rect.x as usize, 8 + (columns - 1 - i) * 24);
            }
            // 同じ字を横に詰め、行間を広く取ったページ。
            let horizontal = binary(page.height, page.width, |x, y| page.at(y, x) == 0);
            assert_eq!(
                detect_lines(&horizontal, Ink::Strokes, false)
                    .unwrap()
                    .candidates
                    .len(),
                columns
            );
            assert_ne!(
                detect_orientation(&horizontal, Ink::Strokes).used,
                Orientation::Vertical
            );
        }
    }

    #[test]
    fn square_glyphs_in_a_single_column_can_outweigh_the_projections() {
        let page = binary(20, 156, |x, y| {
            (2..18).contains(&x) && (8..148).contains(&y) && (y - 8) % 20 < 15
        });
        let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_ne!(lines.orientation.detected, Orientation::Vertical);
        assert_eq!(lines.orientation.used, Orientation::Vertical);
        assert_eq!(spans(&lines.layout.lines), [(2, 0, 16, 156)]);

        // 同じ幅の帯でも、薄い横書きの行や、間が大きく空いたラベルはまとめない。
        for (height, pitch) in [(4, 20), (15, 44)] {
            let p = binary(20, 200, |x, y| (2..18).contains(&x) && y % pitch < height);
            assert_ne!(
                detect_orientation(&p, Ink::Strokes).used,
                Orientation::Vertical
            );
        }
    }

    /// `#` をインクにした二値のページ。
    fn drawn(art: &str) -> Plane {
        let rows: Vec<_> = art.lines().map(str::as_bytes).collect();
        binary(rows[0].len(), rows.len(), |x, y| rows[y][x] == b'#')
    }

    /// 幅 16 の列を x 8 から置いた、幅 32 のページ。`bands` は列のインクのある行の範囲。
    fn column_page(height: usize, bands: &[Range<usize>]) -> Plane {
        binary(32, height, |x, y| {
            (8..24).contains(&x) && bands.iter().any(|band| band.contains(&y))
        })
    }

    fn is_single_glyph_column(page: &Plane, ink: Ink) -> bool {
        let rows: Vec<f64> = (0..page.height)
            .map(|y| page.row(y).iter().filter(|&&v| v == 0).count() as f64)
            .collect();
        let columns: Vec<f64> = column_counts(page, |v| v == 0)
            .into_iter()
            .map(|n| n as f64)
            .collect();
        has_single_glyph_column(page, ink, &rows, &columns)
    }

    #[test]
    fn touching_and_broken_glyphs_still_make_a_single_column() {
        // 明るい地に BIZ UDGothic 16 px で組んだ縦の 1 列を二値化したもの。字と字が触れた行の帯は
        // 2〜3 字分の高さになり、「覧」「認」は 1 行の空きで 2 つに割れ、「一」は 1 行しかない。
        for (art, glyphs) in [
            // 通知の一覧を表示する
            (include_str!("../tests/data/vertical-column-1.txt"), 10),
            // 一時停止中の申請
            (include_str!("../tests/data/vertical-column-2.txt"), 8),
            // 承認済みの一覧
            (include_str!("../tests/data/vertical-column-3.txt"), 7),
        ] {
            let page = drawn(art);
            assert_eq!((page.width, page.height), (32, 16 * glyphs + 16));
            let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
            assert_ne!(lines.orientation.detected, Orientation::Vertical);
            assert_eq!(lines.orientation.used, Orientation::Vertical);
            assert_eq!(lines.candidates.len(), 1, "{glyphs} glyphs");
            assert_eq!(lines.candidates[0].direction, Direction::Vertical);
            // 文字のまわりの縁がインクのページは、升目に区切らない。
            assert!(!is_single_glyph_column(&page, Ink::Rims));
        }
    }

    #[test]
    fn a_column_is_cut_into_glyph_cells_only_at_breaks_between_glyphs() {
        // 字の高さの帯は 4 本で、インクの範囲の半分に届かない (「認」と「覧」が割れ、「一」は 1 行)。
        let broken = [
            1..15,
            17..24,
            25..31,
            32..47,
            50..63,
            66..78,
            87..88,
            97..102,
            103..111,
        ];
        assert!(is_single_glyph_column(
            &column_page(120, &broken),
            Ink::Strokes
        ));
        assert!(!is_single_glyph_column(
            &column_page(120, &broken),
            Ink::Rims
        ));
        // 「一」が先頭や末尾に来ても、端の半端な升目は空の升目に数えない (字の高さの帯は 2 本)。
        for bands in [
            [7..8, 17..31, 33..37, 38..47, 49..59, 60..63, 65..79],
            [1..15, 17..21, 22..31, 33..43, 44..47, 49..63, 71..72],
        ] {
            assert!(
                is_single_glyph_column(&column_page(88, &bands), Ink::Strokes),
                "{bands:?}"
            );
        }

        // 字の高さの帯が 2 本あっても、塗り面は升目に切らない (切る位置の上下でインクが続く)。
        let figure = column_page(112, &[8..23, 24..39, 40..104]);
        assert!(!is_single_glyph_column(&figure, Ink::Strokes));
        // 高さ 16 の升目を 8 行目から順に詰めた列。升目は、空 (`None`) か、高さ 15 の字。
        // `Some(gap)` の字は、升目の上から `gap` 行目が空いて 2 つに割れている (0 は割れていない字)。
        let column = |cells: &[Option<usize>]| {
            let mut bands = Vec::new();
            for (k, cell) in cells.iter().enumerate() {
                let top = 8 + 16 * k;
                match *cell {
                    None => {}
                    Some(0) => bands.push(top..top + 15),
                    Some(gap) => bands.extend([top..top + gap, top + gap + 1..top + 15]),
                }
            }
            column_page(16 * cells.len() + 16, &bands)
        };
        let whole = Some(0);
        // 割れた字が続く列も、升目に区切ると字の高さになる (字の高さの帯は 3 本)。
        let packed = [
            whole,
            whole,
            Some(6),
            Some(9),
            Some(7),
            Some(4),
            Some(10),
            whole,
        ];
        assert!(is_single_glyph_column(&column(&packed), Ink::Strokes));
        // 途中の升目が空なら、字の間を空けたラベルの並び。
        let mut spaced = packed;
        spaced[5] = None;
        assert!(!is_single_glyph_column(&column(&spaced), Ink::Strokes));
        // 字の高さの帯が 1 本だけの列は、升目で確かめない。
        assert!(!is_single_glyph_column(
            &column(&packed[1..7]),
            Ink::Strokes
        ));
    }

    #[test]
    fn rows_of_small_glyphs_are_not_cut_into_glyph_cells() {
        // 幅 32 に小さい字が 4 つ並んだ高さ 7 の行を、8 行ごとに 16 行積む。字の位置は行ごとにずれ、
        // 列の間の空きはそろわない。`joined` の行は、下の行と画でつながる。
        let page = |joined: &[usize]| {
            binary(32, 136, |x, y| {
                let (line, row) = ((y.max(4) - 4) / 8, (y.max(4) - 4) % 8);
                (4..132).contains(&y)
                    && if row < 7 {
                        (x + 3 * line) % 8 < 6
                    } else {
                        joined.contains(&line) && x % 8 == 2
                    }
            })
        };
        // 3 行分の帯 (高さ 23) が 2 本あり、4 行分の升目にも区切れる。しかし行は、字より小さい周期で
        // 繰り返している。
        let stacked = page(&[0, 1, 4, 5]);
        assert!(!is_single_glyph_column(&stacked, Ink::Strokes));
        assert_eq!(
            detect_orientation(&stacked, Ink::Strokes).used,
            Orientation::Horizontal
        );
    }

    /// 縦書きの `count` 列のページ (高さ 192)。列は右から 32 画素ごとに置く。本文は 14 × 14 の字を
    /// 16 画素ごとに 10 字 (y 17 から)、ルビは本文の 2 画素右に 7 × 7 の字を置く。`ruby` は、ルビの
    /// 字の上端の、本文の 1 字目の升目の上端 (y 16) からの位置。
    fn ruby_columns(count: usize, ruby: &[usize]) -> Plane {
        let width = 32 * count + 16;
        binary(width, 192, |x, y| {
            (0..count).any(|k| {
                let left = width - 32 - 32 * k;
                let body = (left + 1..left + 15).contains(&x)
                    && (16..176).contains(&y)
                    && (y - 16) % 16 >= 1
                    && (y - 16) % 16 < 15;
                let annotation = (left + 17..left + 24).contains(&x)
                    && ruby.iter().any(|&top| (17 + top..24 + top).contains(&y));
                body || annotation
            })
        })
    }

    #[test]
    fn ruby_beside_glyph_columns_makes_a_page_vertical_at_any_aspect() {
        let words: Vec<_> = [0, 1, 2, 4, 5, 8, 9, 10, 14, 15]
            .iter()
            .map(|half| 8 * half)
            .collect();
        for (ruby, what) in [
            // 3・2・3・2 字の 4 語を、本文の字の半分の送りで並べる
            (words, "words"),
            // 字ごとに 1 字の読みを、字の上端 (肩付き) か上下の中央 (中付き) に置く
            ((0..10).map(|k| 16 * k).collect(), "one kana at the top"),
            (
                (0..10).map(|k| 16 * k + 4).collect(),
                "one kana at the middle",
            ),
        ] {
            // 高さが幅の 1.33 倍と 0.71 倍のページ。ルビが列の間を埋めるので、列の間の余白は狭い。
            for count in [4, 8] {
                let page = ruby_columns(count, &ruby);
                let orientation = detect_orientation(&page, Ink::Strokes);
                assert!(!orientation.looks_vertical);
                assert_eq!(
                    orientation.used,
                    Orientation::Vertical,
                    "{what}, {count} columns"
                );
                let lines = detect_lines(&page, Ink::Strokes, true).unwrap();
                assert_eq!(lines.layout.method, LineMethod::Columns);
                assert_eq!(lines.candidates.len(), count);
                let (first, last) = (ruby[0] as u32, ruby[ruby.len() - 1] as u32);
                for (k, line) in lines.candidates.iter().enumerate() {
                    let left = page.width as u32 - 32 - 32 * k as u32;
                    assert_eq!(line.direction, Direction::Vertical);
                    assert_eq!(line.rect.x, left + 1);
                    let ruby = Rect::new(left + 17, 17 + first, 7, last - first + 7);
                    assert_eq!(line.ruby, [ruby]);
                }
            }
        }
    }

    /// 縦書きの列 (16 × 16 の「口」の字を 18 画素ごとに `count` 字、上端 `top`、左端 `left`) の、字の画素か。
    /// 字ごとに、左端と右端を 0〜2 画素ずらす。
    fn glyph_column((x, y): (usize, usize), (left, top): (usize, usize), count: usize) -> bool {
        glyphs((y, x), (top, left), count, (16, 2))
    }

    #[test]
    fn caps_of_a_thin_box_stay_out_of_the_column_but_text_bars_stay_inside() {
        for (closed, touching) in [(true, false), (false, false), (true, true)] {
            let img = binary(85, 160, |x, y| {
                let frame = (12..62).contains(&x) && (y == 8 || y == 148)
                    || (x == 12 || x == 61) && (8..149).contains(&y) && (closed || y != 30);
                let text = (26..46).contains(&x) && [21, 59, 95, 136].contains(&y);
                frame || text || (touching && y == 9 && (15..59).contains(&x))
            });
            let col = Rect::new(26, 0, 20, 160);
            let clipped = inside_column_frame(&img, col, ink_bounds(&img, col));
            if closed && !touching {
                let inner = clipped.unwrap();
                assert_eq!(inner.y, 9);
                assert_eq!(inner.bottom(), 148);
                assert_eq!(ink_bounds(&img, inner), Rect::new(26, 21, 20, 116));
            } else {
                assert!(clipped.is_none());
            }
        }
    }

    fn ruled_dark_page(badge: Option<Rect>) -> Plane {
        plane(200, 160, |x, y| {
            if let Some(r) = badge
                && r.x as usize <= x
                && x < r.right() as usize
                && r.y as usize <= y
                && y < r.bottom() as usize
            {
                return if x == r.x as usize + 3 && (r.y as usize + 2..r.y as usize + 7).contains(&y)
                {
                    32
                } else {
                    236
                };
            }
            // この升目は本文一字の代わりに独立したラベルが載る。
            if badge.is_some() && (89..109).contains(&x) && (51..69).contains(&y) {
                return 32;
            }
            let text = [40, 90, 140]
                .iter()
                .any(|&left| glyph_column((x, y), (left, 16), 7));
            let rule = [30, 80, 130]
                .iter()
                .any(|&left| (left..left + 7).contains(&x))
                && (10..148).contains(&y);
            if text || rule { 236 } else { 32 }
        })
    }

    #[test]
    fn dark_ruled_columns_have_local_inputs_and_keep_the_page_polarity() {
        let page = ruled_dark_page(None);
        let input = page.to_image().unwrap();
        let engine = crate::testutil::tiny_engine();
        for ruby_separation in [false, true] {
            let prep = engine
                .prepare(
                    &input,
                    &crate::Options {
                        ruby_separation,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(!prep.inversion.inverted && prep.inverted_gray.is_none());
            assert_eq!(prep.orientation.used, Orientation::Vertical);
            assert_eq!(prep.layout.ruled_columns.as_ref().unwrap().rules.len(), 3);
            assert_eq!(prep.lines.len(), 3);
            assert!(
                prep.lines
                    .iter()
                    .all(|l| l.direction == Direction::Vertical)
            );
            assert!(prep.lines.windows(2).all(|p| p[0].rect.x > p[1].rect.x));
        }
    }

    #[test]
    fn a_frame_and_its_dividers_leave_the_same_text_columns_as_the_unruled_page() {
        let text = |x, y| {
            [36, 82, 128]
                .iter()
                .any(|&left| glyph_column((x, y), (left, 16), 7))
        };
        let unruled = binary(190, 162, text);
        for ruby in [false, true] {
            let clean = detect_lines(&unruled, Ink::Strokes, ruby).unwrap();
            assert_eq!(clean.candidates.len(), 3);
            for grid in [false, true] {
                let ruled = binary(190, 162, |x, y| {
                    let frame = (16..168).contains(&x)
                        && ((6..9).contains(&y) || (149..152).contains(&y))
                        || (6..152).contains(&y)
                            && ((16..19).contains(&x) || (165..168).contains(&x));
                    let divider = grid && (9..149).contains(&y) && (65..68).contains(&x);
                    text(x, y) || frame || divider
                });
                assert_eq!(columns(&ruled).len(), 1);
                let got = detect_lines(&ruled, Ink::Strokes, ruby).unwrap();
                assert_eq!(got.orientation.used, Orientation::Vertical);
                let spans = |page: &Plane, lines: &Lines| {
                    lines
                        .candidates
                        .iter()
                        .map(|line| (ink_bounds(page, line.rect), line.direction, &line.ruby))
                        .map(|(bounds, dir, ruby)| (bounds, dir, ruby.clone()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(spans(&ruled, &got), spans(&unruled, &clean));

                let mut touching = ruled.clone();
                touching.data[9 * 190 + 38..9 * 190 + 50].fill(0);
                assert!(ruled_columns::columns_in_frame(&touching).is_none());
            }
        }
    }

    #[test]
    fn regularly_spaced_solid_squares_inside_a_frame_are_not_text_columns() {
        let page = binary(190, 162, |x, y| {
            let frame = (16..168).contains(&x) && (y == 6 || y == 151)
                || (6..152).contains(&y) && (x == 16 || x == 167);
            let square = [36, 82, 128]
                .iter()
                .any(|&left| (left..left + 16).contains(&x))
                && (16..141).contains(&y)
                && (y - 16) % 18 < 16;
            frame || square
        });
        assert!(ruled_columns::columns_in_frame(&page).is_none());
    }

    #[test]
    fn a_dark_grid_with_a_solid_frame_recovers_its_columns() {
        let gray = ruled_dark_page(None);
        let framed = plane(200, 160, |x, y| {
            let in_outer = (20..174).contains(&x) && (4..154).contains(&y);
            let in_inner = (26..168).contains(&x) && (10..148).contains(&y);
            if in_outer && !in_inner {
                236
            } else {
                gray.at(x, y)
            }
        });
        let engine = crate::testutil::tiny_engine();
        let prep = engine
            .prepare(&framed.to_image().unwrap(), &Default::default())
            .unwrap();
        assert!(!prep.inversion.inverted);
        assert_eq!(prep.orientation.used, Orientation::Vertical);
        assert_eq!(prep.layout.ruled_columns.unwrap().rules.len(), 7);
        assert_eq!(prep.lines.len(), 3);
    }

    #[test]
    fn a_small_badge_retains_its_original_input_in_the_ruled_columns() {
        let badge = Rect::new(95, 52, 7, 9);
        let gray = ruled_dark_page(Some(badge));
        let (inversion, binary, how) = crate::binarize::binarize_page(&mut gray.clone());
        let label = Candidate::label(
            badge,
            plane(11, 13, |x, y| if x == 4 && y > 2 { 0 } else { 255 }),
        );
        for ruby in [false, true] {
            let mut initial = super::detect_lines(&binary, &gray, how.ink(), ruby).unwrap();
            initial.candidates = vec![label.clone()];
            ruled_columns::recover(&gray, inversion.threshold, ruby, &mut initial).unwrap();
            assert_eq!(initial.orientation.used, Orientation::Mixed);
            assert_eq!(
                initial.layout.ruled_columns.as_ref().unwrap().labels,
                [badge]
            );
            assert!(initial.candidates.contains(&label));
            assert_eq!(
                initial.layout.lines,
                initial
                    .candidates
                    .iter()
                    .map(|c| c.rect)
                    .collect::<Vec<_>>()
            );
            let mut overlaps = super::detect_lines(&binary, &gray, how.ink(), ruby).unwrap();
            let second = Candidate::label(Rect::new(100, 56, 7, 9), plane(7, 9, |_, _| 63));
            overlaps.candidates = vec![label.clone(), second.clone()];
            ruled_columns::recover(&gray, inversion.threshold, ruby, &mut overlaps).unwrap();
            assert_eq!(overlaps.candidates, [label.clone(), second]);
        }
    }

    /// 縦長でない縦書きのページ (幅 240・高さ 200)。右から、ページの列 2 本 (x 200・168)、見出しの列
    /// (x 136、3 字)、8 画素あけて明暗が逆の面 (x 88..128、y 8..192。中に縦書きの 1 列の字の抜け)。
    fn vertical_page_with_a_panel(x: usize, y: usize) -> bool {
        let panel =
            (88..128).contains(&x) && (8..192).contains(&y) && !glyph_column((x, y), (100, 16), 9);
        glyph_column((x, y), (200, 16), 9)
            || glyph_column((x, y), (168, 16), 7)
            || glyph_column((x, y), (136, 16), 3)
            || panel
    }

    #[test]
    fn rules_beside_vertical_columns_do_not_hide_the_glyph_spacing() {
        for border in [false, true] {
            let page = binary(200, 160, |x, y| {
                let text = [40, 90, 140]
                    .iter()
                    .any(|&left| glyph_column((x, y), (left, 16), 7));
                let divider = (70..72).contains(&x) && (8..152).contains(&y);
                let frame = (24..170).contains(&x)
                    && (6..154).contains(&y)
                    && (!(26..168).contains(&x) || !(8..152).contains(&y));
                text || divider || (border && frame)
            });
            let orientation = detect_orientation(&page, Ink::Strokes);
            assert!(!orientation.looks_vertical);
            assert_eq!(orientation.used, Orientation::Vertical);
            assert_eq!(
                detect_lines(&page, Ink::Strokes, false)
                    .unwrap()
                    .layout
                    .method,
                LineMethod::Columns
            );
            assert_ne!(
                detect_orientation(&page, Ink::Rims).used,
                Orientation::Vertical
            );
        }
    }

    #[test]
    fn four_rows_of_single_character_table_cells_beside_a_rule_stay_horizontal() {
        let page = binary(200, 160, |x, y| {
            [40, 90, 140]
                .iter()
                .any(|&left| glyph_column((x, y), (left, 16), 4))
                || ((70..72).contains(&x) && (8..96).contains(&y))
        });
        assert_ne!(
            detect_orientation(&page, Ink::Strokes).used,
            Orientation::Vertical
        );
    }

    #[test]
    fn a_panel_column_does_not_make_a_vertical_page_horizontal() {
        // 面の列は、どの行にもインク (面の地) があるので、行の射影を 1 本の帯にし、字の間の空きを
        // 隠す。面の列を除いた射影では、字の列が詰めて並び、列の間に広い余白があるので、縦書き
        let page = binary(240, 200, vertical_page_with_a_panel);
        let orientation = detect_orientation(&page, Ink::Strokes);
        assert!(!orientation.looks_vertical);
        assert_eq!(orientation.used, Orientation::Vertical);
        let lines = detect_lines(&page, Ink::Strokes, true).unwrap();
        assert_eq!(lines.layout.method, LineMethod::Columns);
        let lefts: Vec<u32> = lines.candidates.iter().map(|c| c.rect.x).collect();
        assert_eq!(lefts, [200, 168, 136, 88]);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        // 局所のしきい値の二値の画像 (Ink::Rims) では、面の帯を見分けないので、今までどおり
        assert_ne!(
            detect_orientation(&page, Ink::Rims).used,
            Orientation::Vertical
        );
    }

    #[test]
    fn horizontal_pages_beside_filled_bands_stay_horizontal() {
        // 横書きのメニュー (16 × 16 の字の 5 行) の左に、幅 32 の塗りの帯 (ページの高さ)
        let menu = binary(240, 180, |x, y| {
            let item = (0..5).any(|k| glyphs((x, y), (56, 16 + 32 * k), 3 + k % 3, (16, 2)));
            item || (0..32).contains(&x)
        });
        // 1 字のセルを 4 段 (18 画素ごと) に詰めた 2 列の表。中央の太い罫 (幅 16) の左右 2 画素に
        // セルがある。罫を除いても、列の間は 2 画素の空白で、罫の幅を足した広い間にはならない
        let table = binary(120, 116, |x, y| {
            let rule = (52..68).contains(&x) && (8..108).contains(&y);
            rule || glyph_column((x, y), (34, 18), 4) || glyph_column((x, y), (70, 18), 4)
        });
        // 横書きの 1 行の右に、幅 32 の塗りの帯
        let line = binary(320, 48, |x, y| {
            glyphs((x, y), (16, 16), 12, (16, 2)) || (288..320).contains(&x)
        });
        // 横書きの 6 行と、右端の幅 12 のスクロールバー (塗りの溝)
        let scroll = binary(320, 220, |x, y| {
            (0..6).any(|k| glyphs((x, y), (16, 16 + 32 * k), 14, (16, 2)))
                || (308..320).contains(&x)
        });
        for (page, what) in [
            (menu, "menu"),
            (table, "table"),
            (line, "line"),
            (scroll, "scroll"),
        ] {
            let orientation = detect_orientation(&page, Ink::Strokes);
            assert!(!orientation.looks_vertical, "{what}");
            assert_ne!(orientation.used, Orientation::Vertical, "{what}");
        }
    }

    /// 横書きの表。`groups` 組のラベルの列と値の列を 16 画素あけて横に並べ、`rows` 行を
    /// `pitch` 画素ごとに置く。ラベルは 16 画素の升目 `label` 字の幅 (左右に 1 画素あける。行ごとに
    /// 字の形が違うので、列の射影では字の間が埋まる) で、行の画素目 `row` のうち `label_rows(row)`
    /// が真の行に置く。値は幅 `value` の字で、行の `value_rows` 画素目に、ラベルの 2 画素右に置く。
    fn label_table(
        groups: usize,
        rows: usize,
        pitch: usize,
        (label, label_rows): (usize, fn(usize) -> bool),
        (value, value_rows): (usize, Range<usize>),
    ) -> Plane {
        let group = 16 * label + 1 + value;
        let width = 16 + groups * group + (groups - 1) * 16 + 16;
        binary(width, 16 + rows * pitch + 16, |x, y| {
            if !(16..16 + rows * pitch).contains(&y) {
                return false;
            }
            let row = (y - 16) % pitch;
            (0..groups).any(|g| {
                let left = 16 + g * (group + 16);
                let glyphs = (left + 1..left + 16 * label - 1).contains(&x) && label_rows(row);
                let number =
                    (left + 16 * label + 1..left + group).contains(&x) && value_rows.contains(&row);
                glyphs || number
            })
        })
    }

    /// 行の 1〜14 画素目を占めるラベル。
    fn glyph(row: usize) -> bool {
        (1..15).contains(&row)
    }

    #[test]
    fn tables_of_labels_and_values_stay_horizontal_on_pages_that_are_not_tall() {
        for (page, what) in [
            // 2 字のラベルの列は、行の帯 (1 字の高さ) が列の幅より低く、字の列にならない
            (
                label_table(2, 6, 24, (2, glyph), (7, 5..15)),
                "two-glyph labels",
            ),
            // 1 字のラベルの列は字の列になるが、値は本文と同じ大きさの字 (高さが列の幅の 3/4 ほど)
            (
                label_table(3, 7, 20, (1, glyph), (8, 4..15)),
                "one-glyph labels",
            ),
            // 値が小さい字 (高さが列の幅の 3/5 以下) でも、行ごとに 1 つずつ、ラベルと下端がそろう
            (
                label_table(3, 7, 20, (1, glyph), (8, 7..15)),
                "small values",
            ),
            // ラベルの下の画が離れていて (行の 0〜11 画素目と 16 画素目)、値の下端 (15 画素目) より
            // 1 画素下で終わる。値の下端の行で本文の列が空いていても、行の値と数える
            (
                label_table(3, 7, 20, (1, |row| row < 12 || row == 16), (8, 8..16)),
                "a label with a detached stroke below the value",
            ),
        ] {
            // 値の列は、ラベルの列の右に付いた細い列 (ルビの列の形) になる
            let (_, columns, _) = projections(&page);
            let annotated = AnnotatedColumns::find(&page, &columns).expect(what);
            assert!(
                !annotated.is_ruby_beside_glyph_columns(&page, Ink::Strokes),
                "{what}"
            );
            let orientation = detect_orientation(&page, Ink::Strokes);
            assert!(!orientation.looks_vertical, "{what}");
            assert_ne!(orientation.used, Orientation::Vertical, "{what}");
        }
    }

    #[test]
    fn tall_pages_take_the_ruby_columns_only_when_the_projections_are_mixed() {
        // 値を行の上端に置いた表 (肩付きのルビと同じ形) を、下に余白を足して縦長にしたページ。
        // 縦長でないページなら、ルビの付いた列と見分けない形。縦長のページは、射影の鋭さが横書き
        // なら、今までどおり、細い列が本文の右に付いていても横書きにする。
        let table = label_table(3, 7, 20, (1, glyph), (8, 1..9));
        let page = binary(table.width, 320, |x, y| {
            y < table.height && table.at(x, y) == 0
        });
        let (_, columns, info) = projections(&page);
        assert!(info.looks_vertical);
        assert_eq!(info.detected, Orientation::Horizontal);
        let annotated = AnnotatedColumns::find(&page, &columns).unwrap();
        assert!(annotated.is_ruby_beside_glyph_columns(&page, Ink::Strokes));
        assert_eq!(
            detect_orientation(&page, Ink::Strokes).used,
            Orientation::Horizontal
        );
    }

    #[test]
    fn the_three_one_percent_rules_differ_only_on_very_wide_pages() {
        // 行の射影は f32、列の射影は f64、文字の行が複数あるかの判定は整数で 1% を計算する
        let rows = row_ink_minimum;
        let columns = column_ink_minimum;
        let bands = crate::profile::band_ink_minimum;
        for (size, minimum) in [
            (0, 1),
            (1, 1),
            (199, 1),
            (200, 2),
            (1920, 19),
            (16_777_298, 167_772),
        ] {
            assert_eq!(
                (rows(size), columns(size), bands(size)),
                (minimum, minimum, minimum),
                "{size}"
            );
        }
        // f32 は 16,777,299 を 16,777,300 に丸めてから掛けるので、1 多い
        let size = 16_777_299;
        assert_eq!(
            (rows(size), columns(size), bands(size)),
            (167_773, 167_772, 167_772)
        );
    }

    #[test]
    fn projection_finds_rows_and_drops_specks() {
        for height in [800, 1600] {
            let p = binary(1200, height, |x, y| {
                // 高さ 8 の行が 48 本
                ((8..8 + 48 * 16).contains(&y)
                    && (y - 8) % 16 < 8
                    && (12..252).contains(&x)
                    && x % 12 < 6)
                    // 1・2 画素の点は行にしない
                    || (y == height - 1 && x == 24)
                    || ((height - 4..height - 2).contains(&y) && (12..36).contains(&x))
            });
            let lines = lines_by_projection(&p);
            assert_eq!(lines.len(), 48, "height {height}");
            for (i, line) in lines.iter().enumerate() {
                assert_eq!((line.y, line.height), (8 + i as u32 * 16, 8));
            }
        }
        // 1 画素の高さの行は捨て、下端まで続く行も閉じる
        let p = binary(200, 8, |x, y| {
            (y < 2 && x == 0) || ((y == 3 || y >= 6) && x < 2)
        });
        assert_eq!(spans(&lines_by_projection(&p)), [(0, 6, 200, 2)]);
    }

    #[test]
    fn short_rows_include_thin_strokes_on_wide_pages() {
        for width in [320, 1280, 2560] {
            let page = binary(width, 120, |x, y| {
                // 2 字の本文に、1 画素しかない上端と下端を付ける。
                ((20..32).contains(&y) || (70..82).contains(&y))
                    && ((40..46).contains(&x) || (57..63).contains(&x))
                    || [18, 19, 32, 33, 68, 69, 82, 83].contains(&y) && x == 42
                    || y == 50  // 水平罫線
                    || (x == 300 && y == 105)
            });
            assert_eq!(
                spans(&lines_by_projection(&page)),
                [(0, 18, width as u32, 16), (0, 68, width as u32, 16)]
            );
        }
        // 全高の縦罫線と離れた小さな図形を、一つの横長の行として拾わない。
        let ruled = binary(1280, 80, |x, y| {
            (400..403).contains(&x)
                || ((90..96).contains(&x) && (50..58).contains(&y))
                || ((30..40).contains(&x) || (45..55).contains(&x)) && (11..21).contains(&y)
        });
        assert_eq!(spans(&lines_by_projection(&ruled)), [(0, 11, 1280, 10)]);
    }

    #[test]
    fn components_group_by_vertical_overlap() {
        let p = binary(400, 200, |x, y| {
            ((20..40).contains(&y) && [50..70, 80..100, 110..130].iter().any(|r| r.contains(&x)))
                || ((120..140).contains(&y) && [50..70, 80..100].iter().any(|r| r.contains(&x)))
                // 小さな点は捨てる
                || (x, y) == (10, 10)
        });
        assert_eq!(
            spans(&lines_by_components(&mask(&p)).unwrap()),
            [(50, 20, 80, 20), (50, 120, 50, 20)]
        );
        let blank = binary(100, 100, |_, _| false);
        assert!(lines_by_components(&mask(&blank)).unwrap().is_empty());
    }

    #[test]
    fn columns_are_ordered_from_the_right() {
        let p = binary(100, 100, |x, _| {
            (10..15).contains(&x) || (50..55).contains(&x)
        });
        assert_eq!(spans(&columns(&p)), [(50, 0, 5, 100), (10, 0, 5, 100)]);
        // 幅 1 の列は捨てる
        let p = binary(100, 100, |x, _| x == 99);
        assert!(columns(&p).is_empty());
    }

    #[test]
    fn small_components_above_the_body_are_ruby() {
        let p = binary(200, 50, |x, y| {
            ((5..15).contains(&y) && ((20..30).contains(&x) || (40..50).contains(&x)))
                || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
        });
        let split = separate_ruby(&mask(&p), &Rect::new(0, 0, 200, 50), false).unwrap();
        assert_eq!(spans(&split.ruby), [(20, 5, 10, 10), (40, 5, 10, 10)]);
        assert_eq!(split.body, Rect::new(10, 20, 70, 25));
        // 縦書きでは右の小さな成分
        let p = binary(80, 200, |x, y| {
            ((10..35).contains(&y) || (50..75).contains(&y)) && (5..35).contains(&x)
                || ((15..25).contains(&y) || (55..65).contains(&y)) && (50..60).contains(&x)
        });
        let split = separate_ruby(&mask(&p), &Rect::new(0, 0, 80, 200), true).unwrap();
        assert_eq!(spans(&split.ruby), [(50, 15, 10, 10), (50, 55, 10, 10)]);
        // 同じ大きさの成分だけならルビは無い。範囲外の行はそのまま
        let p = binary(200, 50, |x, y| (15..35).contains(&y) && x % 40 < 20);
        assert!(
            separate_ruby(&mask(&p), &Rect::new(0, 0, 200, 50), false)
                .unwrap()
                .ruby
                .is_empty()
        );
        let outside = Rect::new(u32::MAX, u32::MAX, 2, 2);
        assert_eq!(
            separate_ruby(&mask(&p), &outside, false).unwrap().body,
            outside
        );
    }

    #[test]
    fn strokes_of_one_glyph_are_merged_only_in_a_glyph_frame() {
        let p = binary(40, 40, |x, y| (5..10).contains(&y) && (10..30).contains(&x));
        let rects = vec![Rect::new(0, 5, 40, 5), Rect::new(0, 15, 40, 20)];
        assert_eq!(
            merge_strokes_of_one_glyph(rects.clone(), 40, 40, &p),
            [Rect::new(0, 5, 40, 30)]
        );
        // 横長のページや、低すぎるインクはまとめない
        assert_eq!(
            merge_strokes_of_one_glyph(rects.clone(), 100, 40, &p),
            rects
        );
        let low = vec![Rect::new(0, 5, 40, 3), Rect::new(0, 10, 40, 3)];
        assert_eq!(merge_strokes_of_one_glyph(low.clone(), 40, 40, &p), low);
    }

    /// 升目 `(left, top, width, height)` に描いた田の形の字 (画の太さ 1) の画素か。
    fn field(x: usize, y: usize, (left, top, width, height): (usize, usize, usize, usize)) -> bool {
        let (dx, dy) = (x.wrapping_sub(left), y.wrapping_sub(top));
        let stroke = |d: usize, side: usize| d == 0 || d == side - 1 || d == side / 2;
        dx < width && dy < height && (stroke(dx, width) || stroke(dy, height))
    }

    /// 升目 `cells` に田の形の字を描いた、幅 `w`・高さ `h` の二値の画像。
    fn fields(w: usize, h: usize, cells: &[(usize, usize, usize, usize)]) -> Plane {
        binary(w, h, |x, y| cells.iter().any(|&cell| field(x, y, cell)))
    }

    #[test]
    fn two_rows_of_words_in_a_glyph_frame_stay_two_lines() {
        // 2 字の語と 3 字の語の 2 行 (字は 14 画素、行の送りは 24 画素)。下の行の 1 字目は、左右に
        // 離れた偏 (幅 5) と旁 (幅 7) からなる。上の行は塊が 2 つなので、文字の行が複数ある
        // ページにならない
        let p = fields(
            64,
            56,
            &[
                (8, 8, 14, 14),
                (24, 8, 14, 14),
                (8, 32, 5, 14),
                (15, 32, 7, 14),
                (24, 32, 14, 14),
                (40, 32, 14, 14),
            ],
        );
        assert!(!has_multiple_text_rows(&p, |v| v == 0));
        let rows = vec![Rect::new(0, 8, 64, 14), Rect::new(0, 32, 64, 14)];
        assert_eq!(lines_by_projection(&p), rows);
        assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 64, 56, &p), rows);
        let lines = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert_eq!(lines.layout.after_merge, rows);
        assert!(!lines.layout.merged_strokes);
        assert_eq!(lines.candidates.len(), 2);
    }

    #[test]
    fn one_glyph_on_each_of_two_rows_stays_two_lines() {
        // 1 字ずつの 2 行 (上 / 下)。どちらの帯も正方形の字で、上下に画が広がる
        let p = fields(32, 56, &[(9, 8, 14, 14), (9, 32, 14, 14)]);
        let rows = vec![Rect::new(0, 8, 32, 14), Rect::new(0, 32, 32, 14)];
        assert_eq!(lines_by_projection(&p), rows);
        assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 32, 56, &p), rows);
    }

    #[test]
    fn glyphs_touching_at_a_thin_stroke_are_counted_one_by_one() {
        // 下の行の 3 字は、下端の 1 画素の横画で 1 つの塊につながる (小さい字の語)
        let words = fields(
            64,
            56,
            &[
                (8, 8, 14, 14),
                (24, 8, 14, 14),
                (8, 32, 14, 14),
                (24, 32, 14, 14),
                (40, 32, 14, 14),
            ],
        );
        let p = binary(64, 56, |x, y| {
            words.at(x, y) == 0 || (y == 45 && (8..54).contains(&x))
        });
        let rows = vec![Rect::new(0, 8, 64, 14), Rect::new(0, 32, 64, 14)];
        assert_eq!(band_ink(&p, rows[0]).map(|band| band.glyphs), Some(2));
        assert_eq!(band_ink(&p, rows[1]).map(|band| band.glyphs), Some(3));
        assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 64, 56, &p), rows);
    }

    #[test]
    fn dots_and_close_parts_of_one_glyph_are_still_merged() {
        let merged = |p: &Plane| {
            let rows = lines_by_projection(p);
            assert_eq!(rows.len(), 2);
            merge_strokes_of_one_glyph(rows, 40, 40, p).len() == 1
        };
        let dot = |x: usize, y: usize, left: usize, top: usize| {
            (left..left + 4).contains(&x) && (top..top + 4).contains(&y)
        };
        // ∴ と ：。インクの詰まった点は字ではない
        assert!(merged(&binary(40, 40, |x, y| {
            dot(x, y, 18, 10) || dot(x, y, 10, 26) || dot(x, y, 26, 26)
        })));
        assert!(merged(&binary(40, 40, |x, y| {
            dot(x, y, 18, 8) || dot(x, y, 18, 28)
        })));
        // 偏と旁の切れ目が同じ行にそろい、2 字 × 2 行に見える字。帯の間の空き (1 画素) が、
        // 帯の高さの 1/6 に足りない
        let close = [
            (6, 6, 13, 13),
            (21, 6, 13, 13),
            (6, 20, 13, 13),
            (21, 20, 13, 13),
        ];
        assert!(merged(&fields(40, 40, &close)));
        // 帯の間が空いていても、その行に細い画が残るなら、1 字の部分 (細い画が無ければ、2 字 ×
        // 2 行として分ける)
        let apart = [
            (6, 6, 13, 13),
            (21, 6, 13, 13),
            (6, 23, 13, 13),
            (21, 23, 13, 13),
        ];
        let open = fields(40, 40, &apart);
        assert!(!merged(&open));
        assert!(merged(&binary(40, 40, |x, y| {
            open.at(x, y) == 0 || (y == 21 && (10..30).contains(&x))
        })));
    }

    #[test]
    fn stacked_strokes_of_one_glyph_are_still_merged() {
        let merged = |ink: &dyn Fn(usize, usize) -> bool| {
            let p = binary(40, 40, ink);
            let rows = lines_by_projection(&p);
            assert!((2..=4).contains(&rows.len()), "{rows:?}");
            merge_strokes_of_one_glyph(rows, 40, 40, &p).len() == 1
        };
        let bar = |x: usize, y: usize, xs: Range<usize>, ys: Range<usize>| {
            xs.contains(&x) && ys.contains(&y)
        };
        // 二: 短い横画と長い横画
        assert!(merged(
            &|x, y| bar(x, y, 14..26, 10..12) || bar(x, y, 8..32, 28..30)
        ));
        // 三: 横画が 3 本
        assert!(merged(&|x, y| {
            bar(x, y, 13..27, 9..11) || bar(x, y, 11..29, 19..21) || bar(x, y, 8..32, 29..31)
        }));
        // こ: はねの付いた 2 本の横画
        assert!(merged(&|x, y| {
            bar(x, y, 12..28, 10..12)
                || bar(x, y, 26..28, 12..14)
                || bar(x, y, 10..30, 28..30)
                || bar(x, y, 10..12, 26..28)
        }));
        // う: 上の短い画と、下の、ほぼ正方形の曲がった画
        assert!(merged(&|x, y| {
            bar(x, y, 16..24, 6..8)
                || bar(x, y, 10..28, 12..14)
                || bar(x, y, 26..28, 12..26)
                || bar(x, y, 14..28, 24..26)
                || bar(x, y, 14..16, 26..32)
        }));
        // き: 2 本の横画を縦の画が貫く上の部分と、下の曲がった画
        assert!(merged(&|x, y| {
            bar(x, y, 8..30, 6..8)
                || bar(x, y, 10..28, 11..13)
                || bar(x, y, 17..19, 4..20)
                || bar(x, y, 12..26, 26..28)
                || bar(x, y, 12..14, 24..26)
        }));
    }

    #[test]
    fn a_tiny_mark_keeps_the_frame_height() {
        let dot = vec![Rect::new(10, 30, 4, 4)];
        assert_eq!(
            keep_frame_for_tiny_mark(dot.clone(), 40, 40),
            [Rect::new(10, 0, 4, 40)]
        );
        assert_eq!(keep_frame_for_tiny_mark(dot.clone(), 100, 40), dot);
        let tall = vec![Rect::new(10, 5, 4, 30)];
        assert_eq!(keep_frame_for_tiny_mark(tall.clone(), 40, 40), tall);
    }

    #[test]
    fn horizontal_margins_are_trimmed_with_context() {
        let p = binary(1200, 32, |x, y| {
            (8..20).contains(&y) && (12..100).contains(&x) && x % 20 < 9
        });
        let trimmed = trim_line_ends(&p, vec![Rect::new(0, 8, 1200, 12)], false);
        // インク 20..89 の左右に 3 画素
        assert_eq!(trimmed, [Rect::new(17, 8, 75, 12)]);
        // 1 字の枠と、小さな記号の枠はそのまま
        let mut p = binary(80, 80, |_, _| false);
        p.data[65 * 80 + 40] = 0;
        for rect in [Rect::new(0, 60, 80, 8), Rect::new(0, 0, 80, 80)] {
            assert_eq!(trim_line_ends(&p, vec![rect], false), [rect]);
        }
    }

    #[test]
    fn vertical_margins_are_trimmed_with_context() {
        // 縦書きの列は、上下を切り詰める (横書きの行の左右と同じ決まり)
        let p = binary(32, 1200, |x, y| {
            (8..20).contains(&x) && (12..100).contains(&y) && y % 20 < 9
        });
        let trimmed = trim_line_ends(&p, vec![Rect::new(8, 0, 12, 1200)], true);
        // インク 20..89 の上下に 3 画素
        assert_eq!(trimmed, [Rect::new(8, 17, 12, 75)]);
        // 捨てる高さが列の幅の 2 倍 (24) 以下なら、そのまま
        let short = Rect::new(8, 10, 12, 99);
        assert_eq!(trim_line_ends(&p, vec![short], true), [short]);
        let longer = Rect::new(8, 10, 12, 100);
        assert_eq!(
            trim_line_ends(&p, vec![longer], true),
            [Rect::new(8, 17, 12, 75)]
        );
        // 1 字の枠と、インクの無い列はそのまま
        let mut p = binary(80, 80, |_, _| false);
        p.data[40 * 80 + 65] = 0;
        for rect in [Rect::new(60, 0, 8, 80), Rect::new(0, 0, 80, 80)] {
            assert_eq!(trim_line_ends(&p, vec![rect], true), [rect]);
        }
        let blank = binary(32, 1200, |_, _| false);
        let column = Rect::new(8, 0, 12, 1200);
        assert_eq!(trim_line_ends(&blank, vec![column], true), [column]);
    }

    /// 幅 200 のページの、走査線 `rows` に並ぶ字 (幅 12、間 8。x 40 から 6 つ) のインクか。
    fn word(x: usize, y: usize, rows: Range<usize>) -> bool {
        rows.contains(&y) && (40..160).contains(&x) && (x - 40) % 20 < 12
    }

    #[test]
    fn a_projected_line_takes_blank_rows_above_and_below() {
        // 高さ 16 の行 (y 24..40)。射影の行は、インクのある走査線だけの帯で、左右は高さの 1/4 を残す
        let page = binary(200, 64, |x, y| word(x, y, 24..40));
        let mut lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_eq!(spans(&lines.layout.lines), [(36, 24, 120, 16)]);
        include_row_margins(&page, Ink::Strokes, &mut lines);
        // 上下に、高さの 1/8 (2 行) ずつ広がる。左右と、その前の段の記録は変わらない
        assert_eq!(spans(&lines.layout.lines), [(36, 22, 120, 20)]);
        assert_eq!(lines.candidates[0].rect, lines.layout.lines[0]);
        assert_eq!(spans(&lines.layout.after_tiny_mark), [(0, 24, 200, 16)]);
        assert_eq!(lines.layout.trimmed, [true]);
        assert_eq!(lines.candidates.len(), 1);
        // 自前の入力面を持つ行と、縦書きの行は変えない (候補を作るために、領域を渡したときの行を
        // 使う。エンジンは、渡した領域の行には呼ばない)
        let rect = Rect::new(36, 24, 120, 16);
        let regions = [
            LineRegion::new(rect),
            LineRegion::new(rect),
            LineRegion::new(rect).direction(Direction::Vertical),
        ];
        let mut lines = given_lines(&page, &regions);
        lines.candidates[1].normalized = Some(Plane::from_vec(1, 1, vec![255]));
        include_row_margins(&page, Ink::Strokes, &mut lines);
        let expected = [(36, 22, 120, 20), (36, 24, 120, 16), (36, 24, 120, 16)];
        assert_eq!(spans(&lines.layout.lines), expected);
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), expected);
    }

    #[test]
    fn row_margins_are_an_eighth_of_the_height_from_eight_rows_up() {
        // 幅 120 のページの y 20 から、高さ `height` の縦線の並び (幅 100)。上下に 20 行ずつの地が
        // ある。余白は高さの 1/8 の切り上げで、高さが 8 に満たない帯 (字のかけら、点、罫) は広げない
        for (height, margin) in [
            (2, 0),
            (7, 0),
            (8, 1),
            (9, 2),
            (16, 2),
            (17, 3),
            (24, 3),
            (25, 4),
            (40, 5),
        ] {
            let page = binary(120, 40 + height as usize, |x, y| {
                (20..20 + height as usize).contains(&y) && (8..108).contains(&x) && x % 4 < 2
            });
            assert_eq!(
                with_row_margins(&page, Ink::Strokes, Rect::new(8, 20, 100, height)),
                Rect::new(8, 20 - margin, 100, height + 2 * margin),
                "{height}"
            );
        }
    }

    #[test]
    fn row_margins_are_equal_on_both_sides_and_stop_at_ink_and_at_the_page() {
        // 高さ 16 の行 (y 20..36、x 8..56)
        let line = |x: usize, y: usize| (20..36).contains(&y) && (8..56).contains(&x) && x % 4 < 2;
        let rect = Rect::new(8, 20, 48, 16);
        let grown = |page: &Plane| with_row_margins(page, Ink::Strokes, rect);
        assert_eq!(grown(&binary(64, 56, line)), Rect::new(8, 18, 48, 20));
        // 枠の 2 行上 (y 18) か 2 行下 (y 37) にインクがあると、そちらは 1 行だけ。反対の側も 1 行に
        // 合わせる
        for y0 in [18, 37] {
            let near = binary(64, 56, |x, y| line(x, y) || (y == y0 && x == 20));
            assert_eq!(grown(&near), Rect::new(8, 19, 48, 18), "{y0}");
        }
        // すぐ上 (y 19) か、すぐ下 (y 36) にインクがあると、広げない
        for y0 in [19, 36] {
            let touching = binary(64, 56, |x, y| line(x, y) || (y == y0 && x == 20));
            assert_eq!(grown(&touching), rect, "{y0}");
        }
        // 枠の列の範囲の外のインクは、数えない
        let aside = binary(64, 56, |x, y| {
            line(x, y) || ((19..=36).contains(&y) && !(8..56).contains(&x))
        });
        assert_eq!(grown(&aside), Rect::new(8, 18, 48, 20));
        // ページの端。上に 1 行しか無ければ 1 行ずつ、1 行も無ければ広げない (下の端も同じ)
        let near_top = binary(64, 56, |x, y| line(x, y + 19));
        assert_eq!(
            with_row_margins(&near_top, Ink::Strokes, Rect::new(8, 1, 48, 16)),
            Rect::new(8, 0, 48, 18)
        );
        let at_top = binary(64, 56, |x, y| line(x, y + 20));
        let top = Rect::new(8, 0, 48, 16);
        assert_eq!(with_row_margins(&at_top, Ink::Strokes, top), top);
        assert_eq!(grown(&binary(64, 37, line)), Rect::new(8, 19, 48, 18));
        assert_eq!(grown(&binary(64, 36, line)), rect);
        // ページからはみ出す矩形は、そのまま
        let outside = Rect::new(8, 20, 64, 16);
        assert_eq!(
            with_row_margins(&binary(64, 56, line), Ink::Strokes, outside),
            outside
        );
    }

    #[test]
    fn a_row_of_one_glyph_keeps_its_rect() {
        // 高さ 16 の行。インクの幅が高さの 3/2 倍 (24) までは、字が 1 つの行とみなして広げない
        // (細い字も同じ)。それより 1 画素でも広ければ、広げる
        for (width, grows) in [(4, false), (16, false), (24, false), (25, true), (32, true)] {
            let page = binary(64, 56, |x, y| {
                (20..36).contains(&y)
                    && (8..8 + width).contains(&x)
                    && (x % 4 < 2 || x == 7 + width)
            });
            let rect = Rect::new(8, 20, width as u32, 16);
            let expected = if grows {
                Rect::new(8, 18, width as u32, 20)
            } else {
                rect
            };
            assert_eq!(
                with_row_margins(&page, Ink::Strokes, rect),
                expected,
                "{width}"
            );
            // 枠が広くても、インクの幅で決める (1 字の画像の行は、ページの幅の枠になる)
            let whole = Rect::new(0, 20, 64, 16);
            let expected = if grows {
                Rect::new(0, 18, 64, 20)
            } else {
                whole
            };
            assert_eq!(
                with_row_margins(&page, Ink::Strokes, whole),
                expected,
                "{width}"
            );
        }
        // インクの無い枠も、そのまま (インクの外接矩形が空で、幅が高さの 3/2 倍までに当たる)
        let blank = binary(64, 56, |_, _| false);
        let rect = Rect::new(8, 20, 48, 16);
        assert_eq!(with_row_margins(&blank, Ink::Strokes, rect), rect);
    }

    #[test]
    fn a_filled_band_keeps_its_rect() {
        // 明暗が逆の面の帯 (y 20..60 の塗り。中に字の抜け)。帯の上下の端は面の地なので、広げない
        let band = binary(120, 80, |x, y| {
            let hole = (32..48).contains(&y) && (30..90).contains(&x) && x % 20 < 12;
            (20..60).contains(&y) && (10..110).contains(&x) && !hole
        });
        let rect = Rect::new(10, 20, 100, 40);
        assert!(is_filled_surface(&band, rect, Direction::Horizontal));
        assert_eq!(with_row_margins(&band, Ink::Strokes, rect), rect);
        // 局所のしきい値の二値の画像 (インクは字のまわりの縁) では、面の帯と見ない
        assert_eq!(
            with_row_margins(&band, Ink::Rims, rect),
            Rect::new(10, 15, 100, 50)
        );
    }

    #[test]
    fn lines_with_a_narrow_gap_share_its_blank_rows() {
        // 高さ 16 の 2 行 (y 10..26 と 27..43) の間は 1 行。どちらの枠も、その 1 行を含み、反対の
        // 側も 1 行だけ広がる。行ごとに、広げる前の枠から決めるので、順には依らない
        let page = binary(200, 64, |x, y| word(x, y, 10..26) || word(x, y, 27..43));
        let mut lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_eq!(
            spans(&lines.layout.lines),
            [(36, 10, 120, 16), (36, 27, 120, 16)]
        );
        include_row_margins(&page, Ink::Strokes, &mut lines);
        assert_eq!(
            spans(&lines.layout.lines),
            [(36, 9, 120, 18), (36, 26, 120, 18)]
        );
        lines.candidates.reverse();
        lines.layout.lines.reverse();
        let mut again = detect_lines(&page, Ink::Strokes, false).unwrap();
        again.candidates.reverse();
        again.layout.lines.reverse();
        include_row_margins(&page, Ink::Strokes, &mut again);
        assert_eq!(again.layout.lines, lines.layout.lines);
    }

    #[test]
    fn ruby_of_the_detected_line_goes_to_the_same_index() {
        // 2 行の本文と、そのすぐ上のルビ (射影では本文と同じ行になる)
        let p = binary(400, 120, |x, y| {
            ((10..18).contains(&y) && (28..34).contains(&x))
                || ((18..40).contains(&y) && x % 40 < 25 && x < 300)
                || ((70..78).contains(&y) && (28..34).contains(&x))
                || ((78..100).contains(&y) && x % 40 < 25 && x < 300)
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(lines.orientation.used, Orientation::Horizontal);
        assert_eq!(lines.layout.method, LineMethod::Projection);
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 10, 400, 30), (0, 70, 400, 30)]
        );
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(0, 18, 300, 22), (0, 78, 300, 22)]);
        assert_eq!(lines.candidates[0].ruby, [Rect::new(28, 10, 6, 8)]);
        assert_eq!(lines.candidates[1].ruby, [Rect::new(28, 70, 6, 8)]);
        assert!(
            lines
                .candidates
                .iter()
                .all(|c| c.direction == Direction::Horizontal)
        );

        let without = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert!(without.layout.ruby.is_none());
        assert!(without.candidates.iter().all(|c| c.ruby.is_empty()));
        // 右の余白は行の高さの 1/4 を残して切り詰める
        assert_eq!(without.candidates[0].rect, Rect::new(0, 10, 307, 30));
    }

    #[test]
    fn detached_ruby_belongs_to_the_body_and_ordinary_strokes_stay_inside() {
        let p = binary(200, 100, |x, y| {
            ((10..16).contains(&y) && (50..82).contains(&x))
                || ((20..38).contains(&y) && (25..145).contains(&x) && x % 25 < 17)
                || ((21..25).contains(&y) && (69..73).contains(&x))
        });
        let on = detect_lines(&p, Ink::Strokes, true).unwrap();
        let off = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert_eq!(on.candidates.len(), 1);
        assert_eq!(off.candidates.len(), 1);
        assert_eq!(on.candidates[0].rect, off.candidates[0].rect);
        assert_eq!(on.candidates[0].ruby, [Rect::new(50, 10, 32, 6)]);
        assert!(off.candidates[0].ruby.is_empty());

        let plain = binary(200, 60, |x, y| {
            ((20..38).contains(&y) && x < 120 && x % 25 < 17)
                || ((21..25).contains(&y) && (69..73).contains(&x))
        });
        let on = detect_lines(&plain, Ink::Strokes, true).unwrap();
        let off = detect_lines(&plain, Ink::Strokes, false).unwrap();
        assert_eq!(on.candidates, off.candidates);
    }

    #[test]
    fn a_page_without_lines_still_records_the_ruby_separation() {
        let blank = binary(100, 100, |_, _| false);
        let lines = detect_lines(&blank, Ink::Strokes, true).unwrap();
        assert_eq!(lines.layout.method, LineMethod::Components);
        assert!(lines.layout.detected.is_empty());
        assert_eq!(lines.layout.ruby, Some(Vec::new()));
        assert!(lines.candidates.is_empty());
        assert!(
            detect_lines(&blank, Ink::Strokes, false)
                .unwrap()
                .layout
                .ruby
                .is_none()
        );
    }

    #[test]
    fn a_glyph_frame_is_at_most_twice_as_long_as_it_is_wide() {
        assert!(is_glyph_frame(40, 40));
        assert!(is_glyph_frame(80, 40) && is_glyph_frame(40, 80));
        assert!(!is_glyph_frame(81, 40) && !is_glyph_frame(40, 81));
        // 高さや幅の無いページは枠ではない
        assert!(!is_glyph_frame(40, 0) && !is_glyph_frame(0, 40) && !is_glyph_frame(0, 0));
    }

    /// 大きさ `size` の字を `left` から `count` 字 (送りは `size + 2`) 並べた、上端 `top` の行の、字の
    /// 画素か。字は画の太さ `stroke` の「口」の形で、上端と下端を字ごとに 0〜2 画素ずらす (行の上端と
    /// 下端の走査線は、字の一部しか通らない)。
    fn glyphs(
        (x, y): (usize, usize),
        (left, top): (usize, usize),
        count: usize,
        (size, stroke): (usize, usize),
    ) -> bool {
        let pitch = size + 2;
        if !(left..left + count * pitch).contains(&x) {
            return false;
        }
        let (k, column) = ((x - left) / pitch, (x - left) % pitch);
        let (from, to) = (top + k % 3, top + size - (k + 1) % 3);
        column < size
            && (from..to).contains(&y)
            && (column < stroke || column >= size - stroke || y < from + stroke || y >= to - stroke)
    }

    /// ページの 2 行 (y 10・42)、見出し (y 74..90、x 20..144)、そのすぐ下 (8 画素あけた y 98 から) の
    /// 高さ `height` の面のインクか。面は、ページと明暗が逆 (二値の画像では地がインク) で、中の 1 行の
    /// 字がインクの抜けになる。
    fn heading_above_a_panel(x: usize, y: usize, height: usize) -> bool {
        let page = glyphs((x, y), (20, 10), 12, (16, 2))
            || glyphs((x, y), (20, 42), 9, (16, 2))
            || glyphs((x, y), (20, 74), 7, (16, 2));
        let panel = (16..384).contains(&x)
            && (98..98 + height).contains(&y)
            && !glyphs((x, y), (40, 98 + (height - 16) / 2), 12, (16, 2));
        page || panel
    }

    #[test]
    fn a_line_just_above_a_panel_of_reverse_brightness_is_not_its_ruby() {
        // 面は、射影では 1 行 (帯) になり、見出しは帯に対してルビの大きさと位置の条件に合う。帯は字の
        // 行ではないので、見出しは帯のルビにならず、ルビを分けるかによらず行に残る
        for height in [63, 64] {
            let page = binary(400, 98 + height + 16, |x, y| {
                heading_above_a_panel(x, y, height)
            });
            let band = (0, 98, 400, height as u32);
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.method, LineMethod::Projection);
                let detected = [(0, 10, 400, 16), (0, 42, 400, 16), (0, 74, 400, 16), band];
                assert_eq!(spans(&lines.layout.detected), detected);
                assert_eq!(
                    spans(&lines.layout.after_ruby),
                    detected,
                    "{height}, {ruby}"
                );
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(
                    spans(&rects),
                    [
                        (16, 10, 222, 16),
                        (16, 42, 168, 16),
                        (16, 74, 132, 16),
                        band
                    ]
                );
                assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
                if let Some(splits) = &lines.layout.ruby {
                    assert_eq!(splits.len(), 4);
                    assert!(splits.iter().all(|split| split.ruby.is_empty()));
                }
            }
        }
    }

    #[test]
    fn a_line_just_above_a_panel_is_kept_when_the_panel_is_read_label_by_label() {
        use crate::Options;
        use crate::diagnostics::LineOrigin::{Kept, PanelLabel};
        use miwake_core::Layout;

        // 高さ 64 の帯は、面の中のラベルに分け直す (63 の帯は分け直さない)。見出しは、どちらでも帯の
        // 前に、そのまま残る
        let engine = crate::testutil::tiny_engine();
        for height in [63, 64] {
            let image = Image::from_fn_u8(400, 98 + height + 16, Layout::Gray, |x, y, _| {
                if heading_above_a_panel(x as usize, y as usize, height as usize) {
                    30
                } else {
                    235
                }
            })
            .unwrap();
            for ruby_separation in [false, true] {
                let options = Options {
                    ruby_separation,
                    ..Options::default()
                };
                let prep = engine.prepare(&image, &options).unwrap();
                // 見出しの行 (y 74..90) の矩形は、上下に 2 行ずつの余白を含む
                assert_eq!(prep.layout.lines[2], Rect::new(16, 72, 132, 20));
                assert!(prep.lines.iter().all(|line| line.ruby.is_empty()));
                let refinement = prep.layout.panel_refinement.as_ref();
                assert_eq!(refinement.is_some(), height == 64, "{height}");
                if let Some(refinement) = refinement {
                    let (kept, labels) = refinement.origins.split_at(3);
                    assert_eq!(kept, [Kept(0), Kept(1), Kept(2)]);
                    // 分け直す前の記録は、余白を含める前の矩形のまま
                    assert_eq!(refinement.before[2], Rect::new(16, 74, 132, 16));
                    assert!(!labels.is_empty());
                    assert!(labels.iter().all(|&origin| origin == PanelLabel(3)));
                } else {
                    assert_eq!(prep.layout.lines.len(), 4);
                }
            }
        }
    }

    #[test]
    fn ruby_stays_with_bold_underlined_and_boxed_lines() {
        // 3 行の本文の上に、2 画素あけてルビ (高さ 7)。本文は、太字 (画の太さ 5) の行、下端に 3 画素の
        // 下線を付けた行、3 画素の枠で囲んだ行。太字の行はインクの割合が高いが、上端と下端の走査線は
        // 字の一部しか通らない。下線の行は、下端の側だけ、幅の全体がインクの走査線が続く。枠の行は
        // 上下とも続くが、インクの割合が低い。どれも面の帯ではないので、ルビは本文に付く
        let p = binary(400, 170, |x, y| {
            let ruby =
                |top| glyphs((x, y), (56, top), 4, (7, 1)) || glyphs((x, y), (164, top), 3, (7, 1));
            let bold = ruby(10) || glyphs((x, y), (20, 19), 14, (16, 5));
            let underlined = ruby(60)
                || glyphs((x, y), (20, 69), 14, (16, 2))
                || ((85..88).contains(&y) && (20..270).contains(&x));
            let frame = (119..144).contains(&y)
                && (14..292).contains(&x)
                && !((122..141).contains(&y) && (17..289).contains(&x));
            let boxed = ruby(110) || frame || glyphs((x, y), (20, 124), 14, (16, 2));
            bold || underlined || boxed
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(lines.layout.method, LineMethod::Projection);
        assert_eq!(lines.layout.detected.len(), 6);
        let bodies: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(
            spans(&bodies),
            [(16, 19, 258, 16), (16, 69, 258, 19), (8, 119, 290, 25)]
        );
        for (line, top) in lines.candidates.iter().zip([10, 60, 110]) {
            assert_eq!(line.ruby, [Rect::new(56, top, 133, 7)]);
        }
        let without = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert_eq!(without.candidates.len(), 3);
    }

    #[test]
    fn ruby_of_a_heading_above_a_panel_goes_to_the_heading() {
        // 見出し (y 69..85) の上に 2 画素あけてルビ (y 60..67)、見出しのすぐ下に明暗が逆の面 (高さ 48)
        let p = binary(400, 157, |x, y| {
            let panel = (16..384).contains(&x)
                && (93..141).contains(&y)
                && !glyphs((x, y), (40, 109), 12, (16, 2));
            glyphs((x, y), (24, 60), 3, (7, 1)) || glyphs((x, y), (20, 69), 7, (16, 2)) || panel
        });
        let on = detect_lines(&p, Ink::Strokes, true).unwrap();
        let rects: Vec<Rect> = on.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(16, 69, 132, 16), (0, 93, 400, 48)]);
        assert_eq!(on.candidates[0].ruby, [Rect::new(24, 60, 25, 7)]);
        assert!(on.candidates[1].ruby.is_empty());
        let off = detect_lines(&p, Ink::Strokes, false).unwrap();
        let rects: Vec<Rect> = off.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(16, 69, 132, 16), (0, 93, 400, 48)]);
    }

    #[test]
    fn a_line_above_a_panel_is_not_the_ruby_of_the_line_below_the_panel() {
        // 上から、高さ 10 の短い見出し、160 × 18 の帯 (明暗が逆の面)、高さ 47 の題を、中央にそろえて
        // 2 画素ずつあけて積んだページ。見出しは、大きさと位置では帯と題のどちらのルビにもなれ、親が
        // 決まらないので行に残る。帯を親子の候補から外しても、帯をはさむ題のルビにはしない
        let p = binary(300, 100, |x, y| {
            let band = (70..230).contains(&x)
                && (20..38).contains(&y)
                && !glyphs((x, y), (90, 24), 10, (10, 1));
            glyphs((x, y), (127, 8), 4, (10, 1)) || band || glyphs((x, y), (101, 40), 2, (48, 6))
        });
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Projection);
            let detected = [(0, 8, 300, 10), (0, 20, 300, 18), (0, 40, 300, 47)];
            assert_eq!(spans(&lines.layout.detected), detected);
            assert_eq!(spans(&lines.layout.after_ruby), detected, "{ruby}");
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }

    /// 横書きのページ `page` (幅 `width`・高さ `height`) を、行の上が右になるように回した縦書きの
    /// ページ (幅 `height`・高さ `width`)。横書きの行は右から並ぶ列に、行の上のルビは列の右のルビになる。
    fn turned(width: usize, height: usize, page: impl Fn(usize, usize) -> bool) -> Plane {
        binary(height, width, |x, y| page(y, height - 1 - x))
    }

    /// 高さ `height` の横書きのページの矩形 `(x, y, 幅, 高さ)` の、[`turned`] で回したページでの位置。
    fn turned_span(height: u32, (x, y, w, h): (u32, u32, u32, u32)) -> (u32, u32, u32, u32) {
        (height - y - h, x, h, w)
    }

    #[test]
    fn a_column_just_right_of_a_panel_of_reverse_brightness_is_not_its_ruby() {
        // 見出しの行と面を、縦書きに回したページ。面は、射影では 1 列 (帯) になり、すぐ右の見出しの列は、
        // 帯に対してルビの大きさと位置の条件に合う。帯は字の列ではないので、見出しの列は帯のルビに
        // ならず、ルビを分けるかによらず列に残る
        for width in [32, 64] {
            let height = 98 + width + 16;
            let page = turned(400, height, |x, y| heading_above_a_panel(x, y, width));
            let rows = [(0, 10, 400, 16), (0, 42, 400, 16), (0, 74, 400, 16)];
            let detected: Vec<_> = rows
                .into_iter()
                .chain([(0, 98, 400, width as u32)])
                .map(|r| turned_span(height as u32, r))
                .collect();
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.method, LineMethod::Columns);
                assert_eq!(spans(&lines.layout.detected), detected);
                assert_eq!(spans(&lines.layout.after_ruby), detected, "{width}, {ruby}");
                assert_eq!(lines.candidates.len(), 4);
                assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn ruby_of_a_column_just_right_of_a_panel_goes_to_the_column() {
        // 見出しの列 (幅 16) の右に 2 画素あけてルビの列 (幅 7)、見出しの列のすぐ左に明暗が逆の面
        // (幅 48)。ルビは見出しの列に付き、面の列には付かない
        let p = turned(400, 157, |x, y| {
            let panel = (16..384).contains(&x)
                && (93..141).contains(&y)
                && !glyphs((x, y), (40, 109), 12, (16, 2));
            glyphs((x, y), (24, 60), 3, (7, 1)) || glyphs((x, y), (20, 69), 7, (16, 2)) || panel
        });
        let on = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(on.layout.method, LineMethod::Columns);
        assert_eq!(on.candidates.len(), 2);
        assert_eq!(
            spans(&on.candidates[0].ruby),
            [turned_span(157, (24, 60, 25, 7))]
        );
        assert!(on.candidates[1].ruby.is_empty());
        let off = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert_eq!(off.candidates.len(), 2);
    }

    #[test]
    fn a_column_right_of_a_panel_is_not_the_ruby_of_the_column_left_of_the_panel() {
        // 右から、ページの 2 列 (幅 16)、幅 10 の短い見出しの列、18 × 160 の帯 (明暗が逆の面)、幅 47 の
        // 題の列を並べたページ。見出しから題までは、上下の中央にそろえて 2 画素ずつあける。見出しの列は、
        // 大きさと位置では帯と題のどちらのルビにもなれ、親が決まらないので列に残る。帯を親子の候補から
        // 外しても、帯をはさむ題のルビにはしない
        let p = turned(300, 150, |x, y| {
            let page =
                glyphs((x, y), (40, 4), 12, (16, 2)) || glyphs((x, y), (40, 28), 12, (16, 2));
            let band = (70..230).contains(&x)
                && (70..88).contains(&y)
                && !glyphs((x, y), (90, 74), 10, (10, 1));
            let heading = glyphs((x, y), (127, 58), 4, (10, 1));
            page || heading || band || glyphs((x, y), (101, 90), 2, (48, 6))
        });
        let rows = [(0, 4, 300, 16), (0, 28, 300, 16), (0, 58, 300, 10)];
        let detected: Vec<_> = rows
            .into_iter()
            .chain([(0, 70, 300, 18), (0, 90, 300, 47)])
            .map(|r| turned_span(150, r))
            .collect();
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Columns);
            assert_eq!(spans(&lines.layout.detected), detected);
            assert_eq!(spans(&lines.layout.after_ruby), detected, "{ruby}");
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn ruby_stays_with_bold_side_lined_and_boxed_columns() {
        // 太字 (画の太さ 5) の列、左に 3 画素の傍線を引いた列、3 画素の枠で囲んだ列の、右に 2 画素
        // あけてルビの列 (幅 7)。太字の列は字と字の間が空き、傍線の列は左の側だけ続き、枠の列は
        // インクの割合が低い。どれも面の帯ではないので、ルビは本文の列に付く
        let p = turned(400, 170, |x, y| {
            let ruby =
                |top| glyphs((x, y), (56, top), 4, (7, 1)) || glyphs((x, y), (164, top), 3, (7, 1));
            let bold = ruby(10) || glyphs((x, y), (20, 19), 14, (16, 5));
            let side_lined = ruby(60)
                || glyphs((x, y), (20, 69), 14, (16, 2))
                || ((85..88).contains(&y) && (20..270).contains(&x));
            let frame = (119..144).contains(&y)
                && (14..292).contains(&x)
                && !((122..141).contains(&y) && (17..289).contains(&x));
            let boxed = ruby(110) || frame || glyphs((x, y), (20, 124), 14, (16, 2));
            bold || side_lined || boxed
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(lines.layout.method, LineMethod::Columns);
        assert_eq!(lines.layout.detected.len(), 6);
        assert_eq!(lines.candidates.len(), 3);
        for (line, top) in lines.candidates.iter().zip([10, 60, 110]) {
            assert_eq!(spans(&line.ruby), [turned_span(170, (56, top, 133, 7))]);
        }
        let without = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert_eq!(without.candidates.len(), 3);
    }

    #[test]
    fn a_column_of_filled_glyphs_is_not_a_panel_band() {
        // 縦書きの列の左右の端の画素の列は、字の幅がそろうと、多くの字が通る。塗りの字 (14 × 14 を
        // 16 画素ごと) の列は、端の画素の列が長さの 7/8 を通り、インクの割合も 3/5 を超えるが、字と字の
        // 間にインクの無い行があるので、面の帯ではない。途切れない塗りは帯
        let filled = binary(30, 200, |x, y| {
            (8..22).contains(&x) && (20..180).contains(&y) && (y - 20) % 16 < 14
        });
        let bounds = ink_bounds(&filled, filled.bounds());
        assert!(!is_filled_surface(&filled, bounds, Direction::Vertical));
        let panel = binary(30, 200, |x, y| {
            (8..22).contains(&x)
                && (20..180).contains(&y)
                && !((11..19).contains(&x) && (y - 20) % 16 < 8)
        });
        let bounds = ink_bounds(&panel, panel.bounds());
        assert!(is_filled_surface(&panel, bounds, Direction::Vertical));
    }

    /// ページの 2 行 (y 10・42)、見出し (y 74..90、x 20..144)、そのすぐ下 (8 画素あけた y 98 から) の
    /// 高さ `height`・線の太さ `line` の枠 (x 16..384) のインクか。枠の中は地で、中の 1 行の字が上下の
    /// 中央にある。
    fn heading_above_a_frame(x: usize, y: usize, height: usize, line: usize) -> bool {
        let page = glyphs((x, y), (20, 10), 12, (16, 2))
            || glyphs((x, y), (20, 42), 9, (16, 2))
            || glyphs((x, y), (20, 74), 7, (16, 2));
        let inside =
            (16 + line..384 - line).contains(&x) && (98 + line..98 + height - line).contains(&y);
        let frame = (16..384).contains(&x) && (98..98 + height).contains(&y) && !inside;
        page || frame || glyphs((x, y), (40, 98 + (height - 16) / 2), 12, (16, 2))
    }

    #[test]
    fn a_line_just_above_a_frame_is_not_its_ruby() {
        // 枠の線が 2 画素以上なら、射影は枠の全体を 1 行にし、見出しは、その行の高さ (枠の高さ) に
        // 対して、ルビの大きさと位置の条件に合う。見出しは枠の中の字と同じ大きさで、ルビの大きさ
        // ではないので、枠の行のルビにならず、ルビを分けるかによらず行に残る
        for (height, line) in [(32, 2), (32, 3), (48, 2), (63, 3)] {
            let page = binary(400, 98 + height + 16, |x, y| {
                heading_above_a_frame(x, y, height, line)
            });
            let detected = [
                (0, 10, 400, 16),
                (0, 42, 400, 16),
                (0, 74, 400, 16),
                (0, 98, 400, height as u32),
            ];
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.method, LineMethod::Projection);
                assert_eq!(spans(&lines.layout.detected), detected, "{height}, {line}");
                assert_eq!(
                    spans(&lines.layout.after_ruby),
                    detected,
                    "{height}, {line}, {ruby}"
                );
                assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn a_line_just_above_a_frame_is_kept_when_the_frame_is_read_label_by_label() {
        use crate::Options;
        use crate::diagnostics::LineOrigin::{Kept, PanelLabel};
        use miwake_core::Layout;

        // 高さ 64 の枠の行は、枠の中のラベルに分け直す。見出しは、枠の行の前に、そのまま残る
        let engine = crate::testutil::tiny_engine();
        let image = Image::from_fn_u8(400, 98 + 64 + 16, Layout::Gray, |x, y, _| {
            if heading_above_a_frame(x as usize, y as usize, 64, 3) {
                30
            } else {
                235
            }
        })
        .unwrap();
        for ruby_separation in [false, true] {
            let options = Options {
                ruby_separation,
                ..Options::default()
            };
            let prep = engine.prepare(&image, &options).unwrap();
            // 見出しの行 (y 74..90) の矩形は、上下に 2 行ずつの余白を含む
            assert_eq!(prep.layout.lines[2], Rect::new(16, 72, 132, 20));
            assert!(prep.lines.iter().all(|line| line.ruby.is_empty()));
            let refinement = prep.layout.panel_refinement.as_ref().unwrap();
            let (kept, labels) = refinement.origins.split_at(3);
            assert_eq!(kept, [Kept(0), Kept(1), Kept(2)]);
            assert!(!labels.is_empty());
            assert!(labels.iter().all(|&origin| origin == PanelLabel(3)));
        }
    }

    #[test]
    fn a_column_just_right_of_a_frame_is_not_its_ruby() {
        // 見出しの行と枠を、縦書きに回したページ。すぐ右の見出しの列は、枠の中の字と同じ大きさなので、
        // 枠の列のルビにならない
        for (width, line) in [(32, 2), (48, 3)] {
            let height = 98 + width + 16;
            let page = turned(400, height, |x, y| heading_above_a_frame(x, y, width, line));
            let rows = [(0, 10, 400, 16), (0, 42, 400, 16), (0, 74, 400, 16)];
            let detected: Vec<_> = rows
                .into_iter()
                .chain([(0, 98, 400, width as u32)])
                .map(|r| turned_span(height as u32, r))
                .collect();
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.method, LineMethod::Columns);
                assert_eq!(spans(&lines.layout.detected), detected, "{width}, {line}");
                assert_eq!(
                    spans(&lines.layout.after_ruby),
                    detected,
                    "{width}, {line}, {ruby}"
                );
                assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn ruby_just_outside_a_frame_stays_with_the_framed_line() {
        // 本文の 1 行 (高さ 16) を、線の太さ `line`・中の余白 `pad` の枠で囲み、枠の 2 画素上にルビ
        // (高さ 7)。ルビは枠の中の字に対してもルビの大きさなので、枠の行に付くかは今までどおり枠の
        // 行の高さで決まる (余白 8 の枠は高さ 38 で、ルビは 1/5 に届かず付かない)
        for (line, pad, attached) in [(2, 2, true), (3, 3, true), (3, 6, true), (3, 8, false)] {
            let top = 20;
            let body = top + line + pad;
            let bottom = body + 16 + pad + line;
            let p = binary(400, bottom + 20, |x, y| {
                let inside = (14 + line..292 - line).contains(&x)
                    && (top + line..bottom - line).contains(&y);
                let frame = (14..292).contains(&x) && (top..bottom).contains(&y) && !inside;
                let ruby = glyphs((x, y), (56, top - 9), 4, (7, 1))
                    || glyphs((x, y), (164, top - 9), 3, (7, 1));
                ruby || frame || glyphs((x, y), (20, body), 14, (16, 2))
            });
            let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
            let ruby = Rect::new(56, top as u32 - 9, 133, 7);
            let rubies: Vec<Rect> = lines
                .candidates
                .iter()
                .flat_map(|c| c.ruby.clone())
                .collect();
            assert_eq!(rubies == [ruby], attached, "{line}, {pad}");
        }
    }

    /// 線の太さ 2 の枠 (x 30..174、y `top`..`top + height`) と、枠の上下の中央の、大きさ `size` の字
    /// 9 字 (x 40 から) のインクか。
    fn framed_word(x: usize, y: usize, top: usize, height: usize, size: usize) -> bool {
        let inside = (32..172).contains(&x) && (top + 2..top + height - 2).contains(&y);
        let frame = (30..174).contains(&x) && (top..top + height).contains(&y) && !inside;
        frame || glyphs((x, y), (40, top + (height - size) / 2), 9, (size, 1))
    }

    #[test]
    fn a_small_line_with_two_possible_parents_stays_in_the_body_above_a_frame() {
        // 上から、高さ 8 の小見出し、高さ 14 の行、高さ 36 の枠 (中の字 12・10) を、2 画素ずつあけて、
        // 横の位置をそろえて置く。小見出しは、大きさと位置では 14 の行と枠のどちらのルビにもなれ、親が
        // 決まらないので本文に残る。14 の行は枠の行が親に決まるが、枠の中の字より大きいのでルビに
        // しない。中の字 10 (上限 6) の枠を親の候補から外すと、小見出しが 14 の行のルビになってしまう
        for inner in [12, 10] {
            let p = binary(240, 90, |x, y| {
                glyphs((x, y), (40, 10), 10, (8, 1))
                    || glyphs((x, y), (40, 20), 7, (14, 2))
                    || framed_word(x, y, 36, 36, inner)
            });
            for ruby in [false, true] {
                let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
                let detected = [(0, 10, 240, 8), (0, 20, 240, 14), (0, 36, 240, 36)];
                assert_eq!(spans(&lines.layout.detected), detected);
                assert_eq!(spans(&lines.layout.after_ruby), detected, "{inner}, {ruby}");
                assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn ruby_of_a_heading_above_a_frame_goes_to_the_heading() {
        // 見出し (y 69..85) の上に 2 画素あけてルビ (y 60..67)、見出しのすぐ下 (8 画素あけた y 93 から) に
        // 高さ 48・線の太さ 3 の枠 (中の字 16)。見出しは枠の行のルビにならないので、見出しのルビは
        // 見出しに付く (見出しが枠の行の子のままだと、子の行を親にする親子は外れる)
        let p = binary(400, 157, |x, y| {
            let inside = (19..381).contains(&x) && (96..138).contains(&y);
            let frame = (16..384).contains(&x) && (93..141).contains(&y) && !inside;
            glyphs((x, y), (24, 60), 3, (7, 1))
                || glyphs((x, y), (20, 69), 7, (16, 2))
                || frame
                || glyphs((x, y), (40, 109), 12, (16, 2))
        });
        let on = detect_lines(&p, Ink::Strokes, true).unwrap();
        let rects: Vec<Rect> = on.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(16, 69, 132, 16), (0, 93, 400, 48)]);
        assert_eq!(on.candidates[0].ruby, [Rect::new(24, 60, 25, 7)]);
        assert!(on.candidates[1].ruby.is_empty());
    }

    #[test]
    fn ruby_one_pixel_over_the_limit_for_the_framed_text_stays_with_the_frame() {
        // 高さ 24 の枠の中に高さ 12 の語、枠の 2 画素上に高さ 8 の読み。読みは、枠の中の字の 3/5
        // (7.2) を端数の分だけ超えるが、上限を整数の画素に切り上げる (8) ので、枠の行のルビに付く
        let p = binary(240, 70, |x, y| {
            glyphs((x, y), (60, 20), 4, (8, 1)) || framed_word(x, y, 30, 24, 12)
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(lines.candidates.len(), 1);
        assert_eq!(lines.candidates[0].ruby, [Rect::new(60, 20, 38, 8)]);
    }

    #[test]
    fn a_frame_is_lines_around_a_line_of_text() {
        // 線だけの枠 (線の太さ 2、中に字の行) は、枠の中の字の範囲を返す
        let framed = binary(300, 40, |x, y| {
            let inside = (12..288).contains(&x) && (6..34).contains(&y);
            ((10..290).contains(&x) && (4..36).contains(&y) && !inside)
                || glyphs((x, y), (20, 12), 10, (16, 2))
        });
        let bounds = ink_bounds(&framed, framed.bounds());
        assert_eq!(
            framed_content(&framed, bounds, Direction::Horizontal),
            Some(Rect::new(20, 12, 178, 16))
        );
        // 1 字の中の囲み (「回」の形) は、行の向きに長くないので枠でない
        let glyph = binary(60, 60, |x, y| {
            let outer = (10..50).contains(&x) && (10..50).contains(&y);
            let outer_inside = (14..46).contains(&x) && (14..46).contains(&y);
            let inner = (22..38).contains(&x) && (22..38).contains(&y);
            let inner_inside = (25..35).contains(&x) && (25..35).contains(&y);
            (outer && !outer_inside) || (inner && !inner_inside)
        });
        let bounds = ink_bounds(&glyph, glyph.bounds());
        assert_eq!(framed_content(&glyph, bounds, Direction::Horizontal), None);
        // 囲みの字を並べた行は、上下の端の走査線が字の間で切れる。上下に罫を引いた行は、左右の端の
        // 画素の列がつながらない
        let boxes = binary(300, 40, |x, y| {
            (10..290).contains(&x) && (8..32).contains(&y) && (x - 10) % 28 < 26 && {
                let (cx, cy) = ((x - 10) % 28, y - 8);
                !(3..23).contains(&cx) || !(3..21).contains(&cy)
            }
        });
        let ruled = binary(300, 40, |x, y| {
            ((10..290).contains(&x) && ((4..6).contains(&y) || (34..36).contains(&y)))
                || glyphs((x, y), (20, 12), 10, (16, 2))
        });
        for page in [boxes, ruled] {
            let bounds = ink_bounds(&page, page.bounds());
            assert_eq!(framed_content(&page, bounds, Direction::Horizontal), None);
        }
    }

    #[test]
    fn a_surface_has_room_for_a_line_between_its_edges() {
        // 塗りは、上端と下端の 3 本ずつの地の間に、字の入る中があるときだけ面の帯 (高さ 9 以上)。
        // 罫や 1 字の離れた点ほどの塗りは、帯にしない
        for height in [8, 9] {
            let page = binary(40, 20, |x, y| {
                (5..35).contains(&x) && (2..2 + height).contains(&y)
            });
            let bounds = ink_bounds(&page, page.bounds());
            assert_eq!(
                is_filled_surface(&page, bounds, Direction::Horizontal),
                height >= 9,
                "{height}"
            );
            // 縦書きの列は、太さ (幅) で同じに決める
            let column = binary(20, 40, |x, y| page.at(y, x) == 0);
            let bounds = ink_bounds(&column, column.bounds());
            assert_eq!(
                is_filled_surface(&column, bounds, Direction::Vertical),
                height >= 9,
                "{height}"
            );
        }
    }

    #[test]
    fn a_filled_label_above_a_large_line_is_not_its_ruby() {
        // 大きい字の行 (高さ 32) のすぐ上の、塗りの札 (高さ 14。中に明るい字)。札は字の行ではないので、
        // 大きさと位置がルビの条件に合っても、行のルビにしない
        let p = binary(400, 80, |x, y| {
            let label = (30..110).contains(&x)
                && (8..22).contains(&y)
                && !glyphs((x, y), (40, 11), 6, (8, 1));
            label || glyphs((x, y), (20, 28), 10, (32, 4))
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 8, 400, 14), (0, 28, 400, 32)]
        );
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }

    /// 幅 128 の小さいページの、見出し (y 8..24。16 px の字 3 つ) と、そのすぐ下 (8 画素あけた y 32
    /// から) の高さ `height` の面の帯 (x 8..120。中に 16 px の字 4 つのインクの抜け) のインクか。
    fn heading_and_panel(x: usize, y: usize, height: usize) -> bool {
        let panel = (8..120).contains(&x)
            && (32..32 + height).contains(&y)
            && !glyphs((x, y), (16, 32 + (height - 16) / 2), 4, (16, 2));
        glyphs((x, y), (8, 8), 3, (16, 2)) || panel
    }

    #[test]
    fn a_heading_and_a_panel_band_on_a_small_page_are_not_strokes_of_one_glyph() {
        // ページは 1 字の枠の形 (縦横の比が 2 以下) で、行は見出しと帯の 2 つ。帯は 1 字の画ではない
        // ので、まとめない。まとめた矩形 (見出しの上端から帯の下端まで) が 64 に届かない (帯 32 で
        // 56。1 行として読まれ、見出しと面の中の字が混ざる) ときも、届く (帯 48・64。面の中のラベルに
        // 置き換わり、見出しが消える) ときも
        for height in [32, 48, 64] {
            let page = binary(128, 32 + height + 8, |x, y| heading_and_panel(x, y, height));
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert!(!lines.layout.merged_strokes, "{height}, {ruby}");
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(
                    spans(&rects),
                    [(4, 8, 60, 16), (0, 32, 128, height as u32)],
                    "{height}, {ruby}"
                );
            }
        }
        // 帯を面の中のラベルに分け直しても、見出しは行に残る
        let engine = crate::testutil::tiny_engine();
        let image = Image::from_fn_u8(128, 104, miwake_core::Layout::Gray, |x, y, _| {
            if heading_and_panel(x as usize, y as usize, 64) {
                30
            } else {
                235
            }
        })
        .unwrap();
        let prep = engine.prepare(&image, &crate::Options::default()).unwrap();
        assert!(!prep.layout.merged_strokes);
        // 見出しの行 (y 8..24) の矩形は、上下に 2 行ずつの余白を含む
        assert_eq!(prep.layout.lines[0], Rect::new(4, 6, 60, 20));
    }

    #[test]
    fn filled_strokes_of_one_glyph_are_still_merged() {
        // 大きい字の太い画も、面の帯と同じ塗りの形になる。「!」の縦の画は横長ではなく、「二」の横の
        // 画は、ほぼ同じ太さ (1 画素の差) の画と並ぶので、1 字の離れた画としてまとめる
        let exclamation = binary(64, 56, |x, y| {
            (28..36).contains(&x) && ((6..34).contains(&y) || (40..48).contains(&y))
        });
        let two = binary(80, 64, |x, y| {
            (10..70).contains(&x) && ((14..24).contains(&y) || (40..51).contains(&y))
        });
        // 角張った太い「旦」。上の「日」(36 × 28、画の太さ 5) は、塗りの割合が 6 割を超え、上端と下端が
        // 埋まるので、面の帯と同じ形になる。帯の上に行が無いので、下の「一」とまとめる
        let dawn = binary(64, 64, |x, y| {
            let sun = (14..50).contains(&x)
                && (12..40).contains(&y)
                && (!(19..45).contains(&x) || !((17..24).contains(&y) || (29..35).contains(&y)));
            sun || ((10..54).contains(&x) && (44..48).contains(&y))
        });
        for page in [exclamation, two, dawn] {
            let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
            assert_eq!(lines.layout.after_ruby.len(), 2);
            assert!(lines.layout.merged_strokes);
            assert_eq!(lines.candidates.len(), 1);
        }
    }

    #[test]
    fn detached_rules_do_not_enter_recognition_or_join_the_remaining_words() {
        // ほぼ正方形のページで、罫線を外したあと、残る 3 行を 1 字の離れた画としてまとめない。
        let page = binary(160, 124, |x, y| {
            let words = (12..146).contains(&x)
                && (x - 12) % 16 < 12
                && ((x - 12) % 16 < 2 || ![16, 62, 108].contains(&y))
                && [(10..22), (56..68), (102..114)]
                    .iter()
                    .any(|r| r.contains(&y));
            let rules = (8..152).contains(&x) && ((37..40).contains(&y) || (86..91).contains(&y));
            words || rules
        });
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.detected.len(), 5);
            assert_eq!(lines.candidates.len(), 3);
            assert!(!lines.layout.merged_strokes);
            for (line, y) in lines.candidates.iter().zip([10, 56, 102]) {
                assert_eq!((line.rect.y, line.rect.height), (y, 12));
                assert!(line.ruby.is_empty());
            }
        }
    }

    #[test]
    fn removing_a_rule_does_not_enlarge_the_remaining_word_to_the_page() {
        let page = binary(160, 124, |x, y| {
            let word = (12..146).contains(&x)
                && (10..22).contains(&y)
                && (x - 12) % 16 < 12
                && (y != 16 || (x - 12) % 16 < 2);
            word || (8..152).contains(&x) && (37..40).contains(&y)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.detected.len(), 2);
            assert_eq!(lines.candidates.len(), 1);
            let body = lines.candidates[0].rect;
            assert_eq!((body.y, body.height), (10, 12));
            assert_eq!(body.intersection(&Rect::new(8, 37, 144, 3)), None);
        }
    }

    #[test]
    fn components_share_a_line_from_half_the_height_of_the_lower_one() {
        let line = Rect::new(0, 10, 50, 20);
        // 高さ 8 の成分は、4 行が重なれば同じ行
        assert!(shares_a_line(&line, &Rect::new(60, 26, 9, 8)));
        assert!(!shares_a_line(&line, &Rect::new(60, 27, 9, 8)));
        assert!(shares_a_line(&Rect::new(60, 6, 9, 8), &line));
        assert!(!shares_a_line(&Rect::new(60, 5, 9, 8), &line));
        // 高さ 7 の成分は、3 行では足りない (3 × 2 < 7)
        assert!(shares_a_line(&line, &Rect::new(60, 26, 9, 7)));
        assert!(!shares_a_line(&line, &Rect::new(60, 27, 9, 7)));
        // 接するだけなら別の行
        assert!(!shares_a_line(&line, &Rect::new(60, 30, 9, 8)));
    }
}
