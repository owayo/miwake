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
    EndBar, EndGlyph, EndMark, LayoutInfo, LineMethod, Orientation, OrientationInfo, RubySplit,
};
use crate::geometry::union;
use crate::plane::{Plane, ink_bounds};
use crate::profile::{
    column_counts, extent, fold, glyph_pitches, has_multiple_text_rows, runs, upper_median,
};
use crate::result::{Direction, LineRegion};
use crate::ruby::{
    BAND_MIN_THICKNESS, across, along, can_attach, has_bare_glyph, is_ruby_thickness_in_pixels,
    overlaps, parents,
};

/// 射影の鋭さだけで縦書きを採るページの縦横比 (高さ ÷ 幅) の下限。
const VERTICAL_ASPECT: f32 = 1.5;
/// 1 字しか入らない枠の縦横比の上限 (幅 ÷ 高さと、その逆)。
pub(crate) const GLYPH_FRAME_ASPECT: f32 = 2.0;
/// 1 字の画をまとめるときに、インクが枠の高さに占める割合の下限。
const GLYPH_INK_COVERAGE: f32 = 0.4;
/// 枠の高さに対してこれ以下の高さのインクは、文字ではなく句読点などの記号。
const TINY_MARK_COVERAGE: f32 = 0.20;
/// ルビの位置と大きさの帯を、字の上 (縦書きは右) の部分とは見ない、行の長さ。帯が字の一部だと
/// したときの字の升目 (帯と本文を合わせた太さ) の何倍か ([`is_ruby_band`])。帯が字の一部なら、
/// 行の全部の字が、同じ高さ (縦書きは同じ位置) で 2 つに分かれている。上下に分かれる字だけの語
/// (「草花」「安定」) は 2 字が多く、升目の 4 倍ぶんも続くことは、ふつう無い。字の数は数えないので、
/// 字間の広い行は、少ない字でも届く。
const SPLIT_GLYPHS: u32 = 4;
/// ルビの位置と大きさの帯を、字の並んだ行 (仮名の並ぶルビ、小さい字の見出し) と見る、帯の字の形の塊
/// ([`band_ink`]) の数の下限 ([`is_ruby_band`])。字の上 (縦書きは右) の部分は、ふつう、横長の画
/// (山、艹、宀) や点で、字の形の塊が並ばない。
const BAND_GLYPH_ROW: usize = 2;
/// 帯と本文を合わせた形が、1 字の升目に収まらない (帯が、本文の字の升目の外にある) と見る、合わせた
/// 太さの、行の向きの長さに対する割合の下限 (分子, 分母)。字の形の塊を上に持つ 1 字 (「デ」「章」) の
/// インクは、ほぼ正方形 (合成画像の 6 書体・16〜64 px で、高さが幅の 1.17 倍まで)。1 字の本文に
/// 1〜2 字のルビが付いた形は、高さが幅の 1.43 倍から ([`is_ruby_band`])。
const BEYOND_GLYPH_CELL: (u64, u64) = (4, 3);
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
/// 字形を確かめずに上下に余白を含める行の高さの下限。6〜7 画素の行は [`include_row_margins`] を参照。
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
    /// 横書きの行は、行の端の横棒 (「一」「ー」) か、枠の中の横棒の隣の字 1 つまで延ばす
    /// ([`Target`])。延ばした先の字を、読みで確かめるために残す (延ばした枠の読みが、延ばす前の
    /// 枠の読みの、延ばした端に、その字を足したものと認められなければ、延ばす前の行を返す。決まりは
    /// [`crate::diagnostics::Extension`])。
    pub unextended: Option<Shorter>,
}

/// 延ばす前の行。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Shorter {
    pub rect: Rect,
    /// 延ばす前の矩形から作った入力面 ([`Candidate::normalized`] と同じ作り方)。
    pub normalized: Option<Plane>,
    /// 延ばした先。
    pub target: Target,
}

/// 行の枠を延ばした先。読みで確かめる決まりは、延ばした先ごとに違う
/// ([`crate::diagnostics::Extension`])。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// 縦書きの列の、行末の小さい字 (句読点)。`cut` は、延ばす前の矩形の端が、その字を切って
    /// いたか (字の一部が、延ばす前の矩形の中にある)。
    EndMark { cut: bool },
    /// 横書きの行の、端の横棒 (延ばした側ごと)。
    Bars(Bars),
    /// 横書きの行の、端の横棒 (枠の中) の隣の字 1 つ。`trailing` は、字が行末の側 (右) か。偽なら、
    /// 行の先頭の側 (左)。
    Glyph { trailing: bool },
}

impl Target {
    /// 延ばす前の矩形の端が、延ばした先の字を切っていたか。横棒まで延ばした行は、どちらかの側の
    /// 棒を切っていたか ([`Bars::cut`])。横棒の隣の字まで延ばした行は、偽 (枠の縁が字の端を切って
    /// いても、切れた字の読みの置き換えは許さない)。
    pub(crate) fn cut(&self) -> bool {
        match self {
            Target::EndMark { cut } => *cut,
            Target::Bars(bars) => bars.cut(),
            Target::Glyph { .. } => false,
        }
    }

    /// 横棒まで延ばした側。ほかの字まで延ばした行は `None`。
    pub(crate) fn bars(&self) -> Option<Bars> {
        match self {
            Target::Bars(bars) => Some(*bars),
            _ => None,
        }
    }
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
    /// 横棒だけを囲む枠の行と、その棒まで延ばした横書きの行の組 (番号は `candidates` の添字。
    /// 延ばした行の順)。棒の枠の行は、読みで確かめて結果から外すことがある ([`EndBar`])。番号は、
    /// [`Lines::end_marks`] と同じに合わせる。
    pub end_bars: Vec<EndBar>,
    /// 横棒の隣の字 1 つを囲む枠の行と、その字まで延ばした横書きの行の組 (番号は `candidates` の
    /// 添字。延ばした行の順)。字の枠の行は、読みで確かめて結果から外すことがある ([`EndGlyph`])。
    /// 番号は、[`Lines::end_marks`] と同じに合わせる。
    pub end_glyphs: Vec<EndGlyph>,
}

impl Lines {
    /// 候補のうち `keep` が真のものだけを、順を保って残す。行末の句読点の組 ([`Lines::end_marks`])、
    /// 横棒の枠の組 ([`Lines::end_bars`])、横棒の隣の字の枠の組 ([`Lines::end_glyphs`]) は、両端の
    /// 番号を残した候補の番号に振り直し、片方でも候補が消えた組は外す。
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
        self.end_bars = self
            .end_bars
            .iter()
            .filter_map(|pair| {
                Some(EndBar {
                    line: moved(pair.line)?,
                    bar: moved(pair.bar)?,
                    trailing: pair.trailing,
                })
            })
            .collect();
        self.end_glyphs = self
            .end_glyphs
            .iter()
            .filter_map(|pair| {
                Some(EndGlyph {
                    line: moved(pair.line)?,
                    glyph: moved(pair.glyph)?,
                })
            })
            .collect();
    }
}

/// 二値画像から本文を検出する。親が一意な独立ルビを本文から外し、指定時に矩形を記録する。
///
/// ルビの位置と大きさの行でも、親の行の字の一部かもしれないもの (上下に分かれる字の上の部分) は、
/// 外さずに親の行に入れる ([`RubyRows::settle`])。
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
    // ルビの位置と大きさの行のうち、ルビにするのは、ルビだと言える組だけ (親の行に、その行の
    // かからない字があるか、親の行が長いか、その行のインクが字の形をしている。[`is_ruby_band`])。
    // ほかは、字の上 (縦書きは右) の部分かもしれないので、行から外さずに、親の行に入れる
    let found = parents_among_text_lines(&bounds, &shapes, direction, panels);
    let RubyRows {
        owners,
        hosts,
        rows,
        apart,
    } = RubyRows::settle(binary, &detected_rects, &bounds, &shapes, &found, direction);
    let mut annotations = vec![Vec::new(); detected_rects.len()];
    for (i, owner) in owners.iter().enumerate() {
        if let Some(parent) = *owner {
            annotations[parent].push(bounds[i]);
        }
    }
    let mut after_ruby = Vec::new();
    let mut ruby = ruby_separation.then(Vec::new);
    // 行ごとの、ルビの位置と大きさの行と成分を、ルビだと言えるかを確かめずに、どれもルビとして
    // 外したときの本文の矩形 (この確かめを入れる前の決まりで読んだ行)。親の行に入れた間の行
    // (細い画や印の行) は、成分のルビを見ずに、検出した矩形のまま数える
    let mut plain = detected_rects.clone();
    let kept: Vec<usize> = (0..detected_rects.len())
        .filter(|&i| owners[i].is_none() && hosts[i].is_none() && shapes[i] != LineShape::Rule)
        .collect();
    for &i in &kept {
        let line = rows[i];
        if let Some(splits) = &mut ruby {
            // ルビの行が付いた行と、ほかの行を入れた行からは、成分のルビを取り出さない。入れた行は、
            // ルビとは言えないと決めた帯で、成分で見直すと、本文の範囲が変わって、決めたことが覆る
            let settled = !annotations[i].is_empty() || hosts.contains(&Some(i));
            let split = if !settled {
                let ink = match &mut mask {
                    Some(ink) => ink,
                    None => mask.insert(ink_mask(binary)?),
                };
                let separated = separate_ruby(ink, binary, &line, vertical)?;
                plain[i] = separated.plain;
                RubySplit {
                    body: separated.body,
                    ruby: separated.ruby,
                }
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

    // 明暗が逆の面の帯は 1 字の画ではないので、帯が主になるページ ([`has_panel_band`]) の行はまとめない。
    // ルビの位置の行と親の行の間に、親の行に入れずに残した行 (`apart`) があるページも、字の行が
    // 上下に並ぶページで、1 字の画ではない
    let has_rules = shapes.contains(&LineShape::Rule);
    let separate =
        vertical || has_rules || apart || has_panel_band(binary, &bounds, &shapes, &kept);
    // ルビの位置と大きさの行と成分を、どれもルビとして外したときの行 (この確かめを入れる前の行)
    let before: Vec<Rect> = (0..detected_rects.len())
        .filter(|&i| found[i].is_none() && shapes[i] != LineShape::Rule)
        .map(|i| plain[i])
        .collect();
    let after_merge = if separate || !merges_as_before(binary, &before, &after_ruby) {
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
            joined: Vec::new(),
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
        end_bars: Vec::new(),
        end_glyphs: Vec::new(),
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
/// 「旦」の「日」) は、帯の上に行が無い。「員」の「目」のように上にも画があれば、枠の中の
/// 抜けの形で見分ける ([`has_only_horizontal_gaps`])。
fn has_panel_band(binary: &Plane, bounds: &[Rect], shapes: &[LineShape], lines: &[usize]) -> bool {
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
            && !has_only_horizontal_gaps(binary, band)
    })
}

/// 「口」「目」のように、抜けが横画の間だけにあるか。抜けのある走査線では、左右の縦画
/// (それぞれ幅の 1/6 まで) の間が一続きに抜ける。塗りつぶしや、中に字の形の抜けがある面は残す。
fn has_only_horizontal_gaps(binary: &Plane, band: Rect) -> bool {
    let xs = band.x as usize..band.right() as usize;
    let stroke = 1..=xs.len() / 6;
    let mut found = false;
    for y in band.y as usize..band.bottom() as usize {
        let row = binary.row(y);
        let mut gaps = runs(xs.clone(), 0, |x| row[x] != 0);
        let Some(gap) = gaps.next() else {
            continue;
        };
        if !stroke.contains(&(gap.start - xs.start))
            || !stroke.contains(&(xs.end - gap.end))
            || gaps.next().is_some()
        {
            return false;
        }
        found = true;
    }
    found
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

/// 検出した行 (縦書きは列) の、ルビの扱い。添字は、検出した行の添字。
struct RubyRows {
    /// 行ごとの、ルビとして付いた本文の行。本文の行と、ルビにしなかった行は `None`。
    owners: Vec<Option<usize>>,
    /// 行ごとの、字の一部として入れた先の行。入れなかった行は `None`。
    hosts: Vec<Option<usize>>,
    /// 行ごとの矩形。ほかの行を入れた行は、入れた行までを囲む。
    rows: Vec<Rect>,
    /// ルビの位置と大きさの行とその親の行の間に、親の行に入れずに残した行があるか (間にルビなどが
    /// あって、その行ごと入れなかったときと、間の別の文字列の行だけを残したとき)。
    apart: bool,
}

impl RubyRows {
    /// ルビの位置と大きさの行 (`found`。[`parents_among_text_lines`] が決めた親) を、ルビと、親の行の
    /// 字の一部に分ける。`detected` は検出した行の矩形、`bounds` はそのインクの範囲。
    ///
    /// 射影の行は、インクの無い走査線で分かれただけの帯で、そこが本文と別の字の行だという根拠を
    /// 持たない。上下に分かれる字 (「岩」「草」「箱」) だけの行では、字の上の部分 (山、艹、⺮) が、
    /// 下の部分に対して、ルビと同じ位置と大きさの行になり、位置と大きさではルビと見分けられない。
    /// そこで、ルビにするのは、ルビだと言える組だけにする ([`is_ruby_band`]。親の行に、その帯の
    /// かからない本文の字があるか、親の行が、帯を字の一部と見たときの字の升目の [`SPLIT_GLYPHS`] 倍
    /// 以上に長いか、帯のインクが、字の並びの形をしている)。本文の字の条件と、帯のインクの形を見る
    /// 帯の太さの下限は、学習した検出が本文と同じ枠にまとめた帯 ([`crate::ruby::glyphs`]) と同じ。
    /// ここで新しくルビになる行は無い (`found` の親子が、減るだけ)。
    ///
    /// - 親が線だけの枠で囲まれた行 ([`LineShape::Framed`]) なら、枠の中の字で確かめる。ほかの行は、
    ///   行に沿う罫 (下線、傍線) を除いた字のインク ([`text_ink`]) で確かめる (罫は、字を 1 つに
    ///   つなぐ)。
    /// - ルビとは言えない組の子は、行から外さずに、親の行に入れる (親の行の矩形を、子の行まで
    ///   広げる)。子と親の間にある行も、同じ親に入る行 (同じ親の、ルビとは言えない子) か、どの行の
    ///   親でも子でもない字の行 (「量」の「日」と「里」の間の横画) なら、一緒に入れる。射影の行は
    ///   ページの幅 (縦書きは高さ) いっぱいの帯なので、間の行は、子や親と左右 (縦書きは上下) に
    ///   離れた印でも入る (字が上下に分かれていなければ、その印は、はじめから字と同じ行にある)。
    /// - ただし、間の行が、字の並んだ行 (別の文字列。[`rules::is_text_run`] か、字の形の塊
    ///   ([`band_ink`]) が [`BAND_GLYPH_ROW`] 個以上並ぶ行。後のほうは、長さが太さの 2 倍を超えない、
    ///   2 字の短い表示) なら、字の一部ではないので、入れずに、行のまま残す。その行が、子とも
    ///   親とも行の向きに重ならなければ、子は入れて、親の行の矩形は、行の向きの範囲を、入れた行と
    ///   親のインクに限る (残した行のインクを含めない)。残した行が、入れる行のインクと行の向きに
    ///   重なるとき (帯と本文の間に、説明の 1 行がはさまるページ) は、矩形を分けられないので、子も
    ///   入れない (`apart`)。字の行をはさんで本文の上にある行は、本文の字の上の部分ではない。
    /// - 間に、ほかの行 (ルビ、ルビの付いた行、罫、面の帯) があれば、子は入れずに、行のまま残す
    ///   (`apart`)。ルビをはさんで本文の上にある行は、本文の字の上の部分ではない。
    ///
    /// 短い行の全部の字にかかるルビも、インクが字の並びの形に見えないもの (字が触れ合うほど小さい、
    /// 2 字以上の本文の上の 1 字だけ) は、行に入る (ルビの矩形は返らない)。
    fn settle(
        binary: &Plane,
        detected: &[Rect],
        bounds: &[Rect],
        shapes: &[LineShape],
        found: &[Option<usize>],
        direction: Direction,
    ) -> RubyRows {
        let n = detected.len();
        let pairs = || {
            found
                .iter()
                .enumerate()
                .filter_map(|(child, owner)| Some((child, (*owner)?)))
        };
        let mut owners = vec![None; n];
        // ルビだと言えない組
        let mut loose = vec![None; n];
        for (child, parent) in pairs() {
            let own = match shapes[parent] {
                LineShape::Framed(content) => content,
                _ => text_ink(binary, bounds[parent], direction),
            };
            if is_ruby_band(binary, bounds[child], own, direction) {
                owners[child] = Some(parent);
            } else {
                loose[child] = Some(parent);
            }
        }
        let mut is_parent = vec![false; n];
        for (_, parent) in pairs() {
            is_parent[parent] = true;
        }
        let mut hosts = vec![None; n];
        let mut rows = detected.to_vec();
        // 行を入れた親ごとの、入れた行と親のインクの範囲と、間に別の文字列の行を残したか
        let mut inks: Vec<Option<Rect>> = vec![None; n];
        let mut beside = vec![false; n];
        let mut apart = false;
        for child in 0..n {
            let Some(parent) = loose[child] else {
                continue;
            };
            let span = union(detected[child], detected[parent]);
            let pair = union(bounds[child], bounds[parent]);
            let between: Vec<usize> = (0..n)
                .filter(|&k| k != child && k != parent && span.contains(&detected[k]))
                .collect();
            // 同じ親に入る行と、どの行の親でも子でもない字の行
            let sibling = |k: usize| loose[k] == Some(parent);
            let free =
                |k: usize| found[k].is_none() && !is_parent[k] && shapes[k] == LineShape::Text;
            // 字の並んだ行 (別の文字列)。字の一部ではないので、入れない。2 字の短い表示は、長さが
            // 太さの 2 倍を超えないので、字の形の塊が並ぶことでも見分ける
            let glyphs =
                |k: usize| band_ink(binary, bounds[k], direction).map_or(0, |ink| ink.glyphs);
            let aside = |k: usize| {
                !sibling(k)
                    && (rules::is_text_run(binary, bounds[k], direction)
                        || glyphs(k) >= BAND_GLYPH_ROW)
            };
            let (asides, joined): (Vec<usize>, Vec<usize>) =
                between.iter().copied().partition(|&k| aside(k));
            // 入れる行と親のインクの範囲。残す行と行の向きに重なるなら、矩形を分けられないので、
            // 子も入れない (字の行をはさんで本文の上にある行は、本文の字の上の部分ではない)
            let ink = joined.iter().fold(pair, |ink, &k| union(ink, bounds[k]));
            let clear = asides
                .iter()
                .all(|&k| !overlaps(&along(bounds[k], direction), &along(ink, direction)));
            if clear && between.iter().all(|&k| sibling(k) || free(k)) {
                for k in joined.into_iter().chain([child]) {
                    hosts[k] = Some(parent);
                }
                rows[parent] = union(rows[parent], span);
                inks[parent] = Some(inks[parent].map_or(ink, |all| union(all, ink)));
                beside[parent] |= !asides.is_empty();
                apart |= !asides.is_empty();
            } else {
                apart = true;
            }
        }
        // 別の文字列の行を残した親の行は、行の向きの範囲を、入れた行と親のインクに限る (残した行の
        // インクを、親の行の矩形に入れない)
        for parent in 0..n {
            if let (true, Some(ink)) = (beside[parent], inks[parent]) {
                let row = rows[parent];
                rows[parent] = match direction {
                    Direction::Horizontal => Rect::new(ink.x, row.y, ink.width, row.height),
                    Direction::Vertical => Rect::new(row.x, ink.y, row.width, ink.height),
                };
            }
        }
        RubyRows {
            owners,
            hosts,
            rows,
            apart,
        }
    }
}

/// 本文の字のインク `own` のルビの側 (横書きは上、縦書きは右) にある、ルビの位置と大きさの帯 `band`
/// (インクの外接矩形) が、本文の字の一部 (上下に分かれる字の上の部分) ではなく、ルビだと言えるか。
///
/// 次のどれかが成り立つとき。
///
/// - 本文に、帯のかからない字がある ([`has_bare_glyph`])。帯が字の上の部分なら、行のどの字にも、
///   その字の上の部分がかかる。小書きの字の横の横画は [`stroke_above_one_of_two`] で除く。
/// - 本文が、帯と本文を合わせた太さ (帯が字の一部だとしたときの、字の升目) の [`SPLIT_GLYPHS`] 倍
///   以上に長い。その数の字の全部が、同じ高さ (縦書きは同じ位置) で分かれて並ぶことは、ふつう無い
///   (字ごとにルビの付いた行は、ルビのかからない字が無くても、ここで決まる)。
/// - 帯に、字の形の塊 ([`band_ink`]。1 字の離れた画と、積んだ字の行を見分けるときと同じ数え方) が
///   [`BAND_GLYPH_ROW`] 個以上並ぶ。帯は、字の並んだ行 (仮名の並ぶルビ、値の上の小さい字の見出し)。
///   ただし「哭」「咒」の 2 つの「口」、「単」の 3 つの点、「ぶ」の上の画と濁点のように、横長の
///   下の部分と組み合わせて 1 字になるときは、行に入れる。
/// - 帯に字の形の塊が 1 つあり、帯と本文を合わせた形が、1 字の升目に収まらない (合わせた太さが、
///   行の向きの長さの [`BEYOND_GLYPH_CELL`] 倍以上)。帯は、本文の字の升目の外にある字 (1 字の本文に
///   付いた 1 字のルビ)。字の形の塊が無い帯 (「う」の上の画、i の点) は、細い字の一部でありうるので、
///   ここでは決めない。
///
/// 後の 2 つ (帯のインクの形) は、帯の太さが [`BAND_MIN_THICKNESS`] 画素以上のときだけ見る (学習した
/// 検出が本文と同じ枠にまとめた帯と同じ下限。[`crate::ruby::glyphs`])。これより細い帯は、塊の形で
/// 字と印を見分けられない (16 px の「芸」の艹は、4 画素の「十」が 2 つ並ぶ)。
///
/// どれにも当たらない帯 (字が触れ合って塊が字の形にならない小さいルビ、2 字以上の本文に付いた
/// 1 字だけのルビ、字でない印) が、短い行の全部の字にかかるときは、ルビとは言えず、行に入る。
fn is_ruby_band(binary: &Plane, band: Rect, own: Rect, direction: Direction) -> bool {
    let both = union(band, own);
    let (length, cell, span) = match direction {
        Direction::Horizontal => (own.width, both.height, both.width),
        Direction::Vertical => (own.height, both.width, both.height),
    };
    if u64::from(length) >= u64::from(cell) * u64::from(SPLIT_GLYPHS) {
        return true;
    }
    let bare = has_bare_glyph(binary, band, own, direction);
    if bare && stroke_above_one_of_two(binary, band, both, direction) {
        return false;
    }
    let (thickness, band_length, depth) = match direction {
        Direction::Horizontal => (band.height, band.width, own.height),
        Direction::Vertical => (band.width, band.height, own.width),
    };
    if thickness < BAND_MIN_THICKNESS {
        return bare;
    }
    let (cell, span) = (u64::from(cell), u64::from(span));
    if !bare {
        let Some(ink) = band_ink(binary, band, direction) else {
            return false;
        };
        if ink.glyphs < BAND_GLYPH_ROW {
            let (over, cells) = BEYOND_GLYPH_CELL;
            if cell * cells < span * over {
                return false;
            }
            // 1 字の升目に収まらないときだけ、帯の字の幅の上限 (高さの 6/5) を切り上げる。
            // 例えば高さ 6 画素の「め」は幅 8 画素になる。点や横画は本文に残す。
            let (w, h) = (band_length as usize, thickness as usize);
            return ink.glyphs == 1
                || (5 * w > 6 * h && w == (6 * h).div_ceil(5) && is_stroked(ink.pixels, w, h));
        }
    }
    // 上下を合わせるとほぼ正方形 (長辺が短辺の 6/5 以下) で、下だけなら横長 (幅が高さの
    // 5/4 以上) のときに限る。上の部分は下の幅の 3/5 以上に広がり、間の空きは上の高さの
    // 半分まで。小さいルビは短く、見出しは値と離れていることが多い。
    let (length, depth) = (u64::from(length), u64::from(depth));
    let gap = cell.saturating_sub(depth + u64::from(thickness));
    let one_cell = 5 * cell.max(span) <= 6 * cell.min(span)
        && 4 * length >= 5 * depth
        && 5 * u64::from(band_length) >= 3 * length
        && 2 * gap <= u64::from(thickness);
    // 「ぶ」の左の画も帯のかからない字に見える。下に字が並ぶときだけ上を見出しとして残す。
    // 「3回」のような値の数字は細いので、下の字は幅が高さの 1/3 まで数える。
    !one_cell
        || measure_band(binary, own, direction, (1, 3))
            .is_some_and(|ink| ink.glyphs >= BAND_GLYPH_ROW)
}

/// 「草っ」のように小書きの字が本文の上端に届くときも、1 字目の艹は本文に残す。
/// 合わせて 2 字分の長さで、片端の 1 字分の幅に横画が通る薄い帯だけを画とみなす。
fn stroke_above_one_of_two(binary: &Plane, band: Rect, both: Rect, direction: Direction) -> bool {
    let span = along(both, direction);
    let width = along(band, direction);
    let height = across(both, direction);
    let cell = height.end - height.start;
    let depth = across(band, direction);
    let size = 7 * cell..=9 * cell;
    if !size.contains(&(4 * (span.end - span.start)))
        || !size.contains(&(8 * (width.end - width.start)))
        || 3 * (depth.end - depth.start) > cell
        || 8 * (width.start - span.start).min(span.end - width.end) > cell
    {
        return false;
    }
    let xs = width.start as usize..width.end as usize;
    depth.into_iter().any(|q| {
        is_ruled(xs.clone(), |p| match direction {
            Direction::Horizontal => binary.at(p, q as usize) == 0,
            Direction::Vertical => binary.at(q as usize, p) == 0,
        })
    })
}

/// 範囲 `range` を、1 つにつながったインク (`ink` が真の位置の連なり) が、長さの
/// [`SURFACE_ROW_FILL`] 以上通るか (罫や枠の線の走査線)。
fn is_ruled(range: Range<usize>, ink: impl Fn(usize) -> bool) -> bool {
    let (fill, whole) = SURFACE_ROW_FILL;
    let longest = runs(range.clone(), 0, ink).map(|run| run.len()).max();
    longest.unwrap_or(0) * whole >= range.len() * fill
}

/// 行 (縦書きは列) のインクの範囲 `bounds` から、行に沿う罫 (下線、上下の罫、縦書きの傍線) を除いた、
/// 字のインクの範囲。
///
/// 罫は、行の太さの向きの端から続く走査線 (縦書きは画素の列) で、1 つにつながったインクが、行の
/// 長さの [`SURFACE_ROW_FILL`] 以上を通るもの (枠の線と同じ見方。[`frame_interior`])。行の向きに
/// 太さの 1.5 倍以上の長さがあり、罫を除くと 1 字の枠より長くなるか、2 字以上が並ぶ行で見る。
/// 「旦」の下の横画のように 1 字の中の長い画は、罫ではない。
fn text_ink(binary: &Plane, bounds: Rect, direction: Direction) -> Rect {
    let (length, thickness) = match direction {
        Direction::Horizontal => (bounds.width, bounds.height),
        Direction::Vertical => (bounds.height, bounds.width),
    };
    if 2 * u64::from(length) < 3 * u64::from(thickness) {
        return bounds;
    }
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    // 行の太さの向きの位置 (横書きは走査線、縦書きは画素の列) が、罫か
    let ruled = |p: usize| match direction {
        Direction::Horizontal => is_ruled(xs.clone(), |x| binary.at(x, p) == 0),
        Direction::Vertical => is_ruled(ys.clone(), |y| binary.at(p, y) == 0),
    };
    let across = match direction {
        Direction::Horizontal => ys.clone(),
        Direction::Vertical => xs.clone(),
    };
    let leading = across.clone().take_while(|&p| ruled(p)).count();
    let trailing = across.clone().rev().take_while(|&p| ruled(p)).count();
    if leading + trailing == 0 || leading + trailing >= across.len() {
        return bounds;
    }
    let (start, len) = (leading as u32, (across.len() - leading - trailing) as u32);
    let text = ink_bounds(
        binary,
        match direction {
            Direction::Horizontal => Rect::new(bounds.x, bounds.y + start, bounds.width, len),
            Direction::Vertical => Rect::new(bounds.x + start, bounds.y, len, bounds.height),
        },
    );
    // 短い行で両端に線があるときは「口」などの一部かもしれない。片側の下線だけを除く。
    let long = |height| f64::from(length) > f64::from(height) * f64::from(GLYPH_FRAME_ASPECT);
    if long(thickness)
        || ((leading == 0 || trailing == 0)
            && (long(len) || band_ink(binary, text, direction).is_some_and(|ink| ink.glyphs >= 2)))
    {
        text
    } else {
        bounds
    }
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
    let row_is_line = |y: usize| is_ruled(xs.clone(), |x| binary.at(x, y) == 0);
    let column_is_line = |x: usize| is_ruled(ys.clone(), |y| binary.at(x, y) == 0);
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
            joined: Vec::new(),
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
        end_bars: Vec::new(),
        end_glyphs: Vec::new(),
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

/// 本文と同じ枠に入ったルビ。本文の帯より完全に外にある成分だけを取り出す。`ink` は連結成分の
/// マスク、`binary` は同じページの二値の画像。
///
/// 取り出すのは、その成分がルビだと言えるときだけ ([`is_ruby_band`]。本文に、成分のかからない字が
/// あるか、本文が長いか、成分のインクが字の並びの形をしている。独立した行のルビと同じ決まり。
/// [`RubyRows::settle`])。本文は、行に沿う罫を除いた字のインク ([`text_ink`]) で確かめる。1 字の
/// 上の部分 (「箱」の ⺮) は、本文より外にあるルビの大きさの成分になるが、その下の字のほかに本文の
/// 字が無く、横長の画は字の形の塊でもないので、取り出さない。
///
/// ルビの行が付いた行と、ほかの行を入れた行 ([`RubyRows::hosts`]) には、使わない。
fn separate_ruby(ink: &Image, binary: &Plane, line: &Rect, vertical: bool) -> Result<Separated> {
    let unchanged = Separated {
        body: *line,
        ruby: Vec::new(),
        plain: *line,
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
    let direction = if vertical {
        Direction::Vertical
    } else {
        Direction::Horizontal
    };
    let band = ruby.iter().copied().reduce(union).unwrap_or_default();
    if !is_ruby_band(binary, band, text_ink(binary, body, direction), direction) {
        return Ok(Separated {
            plain: body,
            ..unchanged
        });
    }
    Ok(Separated {
        body,
        ruby,
        plain: body,
    })
}

/// [`separate_ruby`] が分けた、行の本文とルビ。
struct Separated {
    /// 本文の矩形。ルビを取り出さなければ、行のまま。
    body: Rect,
    /// 取り出したルビの成分。
    ruby: Vec<Rect>,
    /// 本文より外にあるルビの大きさの成分を、ルビだと言えるかを確かめずに取り出したときの、本文の
    /// 矩形。そういう成分が無ければ、行のまま。ルビだと言えるかを確かめる前の決まりで読んだ行と
    /// 比べるのに使う ([`merges_as_before`])。
    plain: Rect,
}

/// 1 字の、離れた画 (う、こ、き) の行を 1 つにまとめる。
///
/// 文字の行が複数あるページは除く。まとめた高さがページの高さの 4 割以上ある行のうち、
/// 1 字の枠 (縦横比が 1/2〜2) では、上下に独立した字が積まれていない ([`has_stacked_glyph_rows`])
/// 2〜4 行をまとめる。横長のページでは、1〜2 字の上下の部分と分かる行だけをまとめる。
fn merge_strokes_of_one_glyph(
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
fn merges_as_before(binary: &Plane, before: &[Rect], after: &[Rect]) -> bool {
    let (width, height) = (binary.width as u32, binary.height as u32);
    before == after
        || merge_strokes_of_one_glyph(before.to_vec(), width, height, binary).len() < before.len()
}

/// 行 (縦書きは列) の帯の、実際のインク。
#[derive(Clone, Copy, Debug)]
struct BandInk {
    /// インクの外接矩形。
    bounds: Rect,
    /// インクの画素の数。
    pixels: usize,
    /// 帯の太さと同じくらいの長さと太さを持つ塊 (字) の数。
    glyphs: usize,
}

/// 幅 `width`・高さ `height` の外接矩形に `pixels` 画素のインクがある形が、画でできているか
/// (インクが外接矩形の 3/4 以下)。インクの詰まった形は、字ではなく点 (∴ や ： の点)。
fn is_stroked(pixels: usize, width: usize, height: usize) -> bool {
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
fn band_ink(binary: &Plane, rect: Rect, direction: Direction) -> Option<BandInk> {
    measure_band(binary, rect, direction, (9, 20))
}

/// 字の幅の下限を高さに対する比で指定して、帯のインクと字の数を測る。
fn measure_band(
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
/// 自前の入力面を持たない横書きの行 ([`Candidate::normalized`] が `None`) を、上下に同じ数の
/// 走査線だけ広げる。
///
/// - 通常は高さ [`ROW_MARGIN_MIN_HEIGHT`] 以上の行に、枠の高さの [`ROW_MARGIN`] (端数は切り上げ)
///   まで。小さい字の行は、インクが字の画で、枠の上下の端まで届くときに限り、字形 ([`band_ink`])
///   も見る。高さ 6〜7 画素で字があれば 1 画素まで、高さ 10〜12 画素で字が 2 つ以上あり、インクが
///   外接矩形の半分以上を占めれば 4 画素まで。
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
    if rect.height < 6 || !binary.bounds().contains(&rect) {
        return rect;
    }
    let small = if ink == Ink::Strokes && matches!(rect.height, 6 | 7 | 10..=12) {
        band_ink(binary, rect, Direction::Horizontal)
    } else {
        None
    };
    let inked = small.map_or_else(|| ink_bounds(binary, rect), |band| band.bounds);
    let (wide, tall) = ROW_MARGIN_GLYPH_ASPECT;
    if tall * u64::from(inked.width) <= wide * u64::from(inked.height) {
        return rect;
    }
    if ink == Ink::Strokes && is_filled_surface(binary, inked, Direction::Horizontal) {
        return rect;
    }
    let most = match small.filter(|band| band.bounds.height == rect.height) {
        // 先頭の 2 字が触れていても、残りに字形があればよい。点や縦線の並びは広げない。
        Some(band) if rect.height < ROW_MARGIN_MIN_HEIGHT && band.glyphs > 0 => 1,
        _ if rect.height < ROW_MARGIN_MIN_HEIGHT => return rect,
        // 画の密な小さい字は、上下 2 画素では余分な字を読みやすい。
        Some(band)
            if band.glyphs >= 2
                && 2 * band.pixels >= inked.width as usize * inked.height as usize =>
        {
            4
        }
        _ => {
            let (numerator, denominator) = ROW_MARGIN;
            (u64::from(rect.height) * numerator).div_ceil(denominator) as usize
        }
    };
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
        // 横棒の枠の組と、横棒の隣の字の枠の組も、同じに振り直す
        let bar = |line, bar| EndBar {
            line,
            bar,
            trailing: true,
        };
        let glyph = |line, glyph| EndGlyph { line, glyph };
        lines.end_bars = vec![bar(0, 1), bar(2, 4)];
        lines.end_glyphs = vec![glyph(1, 0), glyph(4, 2)];
        // 何も落とさなければ、組はそのまま
        lines.retain(|_| true);
        assert_eq!(lines.end_marks, [pair(0, 1), pair(2, 4), pair(3, 4)]);
        assert_eq!(lines.end_bars, [bar(0, 1), bar(2, 4)]);
        assert_eq!(lines.end_glyphs, [glyph(1, 0), glyph(4, 2)]);
        // x 20 と 60 の行を落とす。句読点の行が消えた (0, 1) と、列が消えた (3, 4) は外れ、(2, 4) は
        // 残した行の番号 (1, 2) になる。行の順は変わらない
        lines.retain(|c| ![20, 60].contains(&c.rect.x));
        let xs: Vec<_> = lines.candidates.iter().map(|c| c.rect.x).collect();
        assert_eq!(xs, [0, 40, 80]);
        assert_eq!(lines.end_marks, [pair(1, 2)]);
        assert_eq!(lines.end_bars, [bar(1, 2)]);
        assert_eq!(lines.end_glyphs, [glyph(2, 1)]);
        // 全部を落とすと、組も無い
        lines.retain(|_| false);
        assert!(lines.candidates.is_empty() && lines.end_marks.is_empty());
        assert!(lines.end_bars.is_empty() && lines.end_glyphs.is_empty());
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
        // 本文の字は 2 つ。小さな成分は、左の字の上と、字の間の上。右の字には、かからない
        let p = binary(200, 50, |x, y| {
            ((5..15).contains(&y) && ((20..30).contains(&x) || (40..50).contains(&x)))
                || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
        });
        let split = separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 200, 50), false).unwrap();
        assert_eq!(spans(&split.ruby), [(20, 5, 10, 10), (40, 5, 10, 10)]);
        assert_eq!(split.body, Rect::new(10, 20, 70, 25));
        // 縦書きでは右の小さな成分 (上の字の右だけ)
        let p = binary(80, 200, |x, y| {
            ((10..35).contains(&y) || (50..75).contains(&y)) && (5..35).contains(&x)
                || (15..25).contains(&y) && (50..60).contains(&x)
        });
        let split = separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 80, 200), true).unwrap();
        assert_eq!(spans(&split.ruby), [(50, 15, 10, 10)]);
        assert_eq!(split.body, Rect::new(5, 10, 30, 65));
        // 本文の 2 字が、下端の下線で 1 つの成分につながる行。下線は字ではないので、小さな成分の
        // かからない右の字が、ルビの無い本文の字になる
        let p = binary(200, 50, |x, y| {
            ((5..15).contains(&y) && (15..35).contains(&x))
                || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
                || ((45..48).contains(&y) && (10..80).contains(&x))
        });
        let split = separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 200, 50), false).unwrap();
        assert_eq!(spans(&split.ruby), [(15, 5, 20, 10)]);
        assert_eq!(split.body, Rect::new(10, 20, 70, 28));
        // 同じ大きさの成分だけならルビは無い。範囲外の行はそのまま
        let p = binary(200, 50, |x, y| (15..35).contains(&y) && x % 40 < 20);
        assert!(
            separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 200, 50), false)
                .unwrap()
                .ruby
                .is_empty()
        );
        let outside = Rect::new(u32::MAX, u32::MAX, 2, 2);
        assert_eq!(
            separate_ruby(&mask(&p), &p, &outside, false).unwrap().body,
            outside
        );
    }

    #[test]
    fn small_components_over_every_glyph_of_the_body_are_not_taken_as_ruby() {
        // どの字にも小さな成分がかかる行は、字の上 (縦書きは右) の部分と見分けられないので、取り出さない
        let whole = Rect::new(0, 0, 200, 50);
        let row = |over: &[(usize, usize)]| {
            binary(200, 50, |x, y| {
                ((5..15).contains(&y) && over.iter().any(|&(from, to)| (from..to).contains(&x)))
                    || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
            })
        };
        // 字ごとに 1 つ (字の上の部分)、字ごとに 2 つ (⺮ の形)、行の全部にかかる 1 つ
        for over in [
            vec![(15, 35), (55, 75)],
            vec![(12, 22), (27, 37), (52, 62), (67, 77)],
            vec![(10, 80)],
        ] {
            let p = row(&over);
            let split = separate_ruby(&mask(&p), &p, &whole, false).unwrap();
            assert_eq!((split.body, split.ruby.len()), (whole, 0), "{over:?}");
        }
        // 小さな成分が左の字の上だけなら、ルビ
        let p = row(&[(15, 35)]);
        let split = separate_ruby(&mask(&p), &p, &whole, false).unwrap();
        assert_eq!(spans(&split.ruby), [(15, 5, 20, 10)]);
        // 縦書き
        let whole = Rect::new(0, 0, 80, 200);
        let p = binary(80, 200, |x, y| {
            ((10..35).contains(&y) || (50..75).contains(&y)) && (5..35).contains(&x)
                || ((15..25).contains(&y) || (55..65).contains(&y)) && (50..60).contains(&x)
        });
        let split = separate_ruby(&mask(&p), &p, &whole, true).unwrap();
        assert_eq!((split.body, split.ruby.len()), (whole, 0));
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
    fn close_halves_of_one_or_two_glyphs_on_a_wide_page_merge() {
        // 上下の画が 1 画素だけ離れた字。上は下より少し幅が広い。2 字のときはインクの幅が
        // 高さの 2 倍を超える。小さい字では空きの 1 画素が帯の高さの 1/6 にもなる。
        let one = fields(160, 56, &[(62, 12, 36, 18), (65, 31, 30, 17)]);
        let two = fields(
            160,
            56,
            &[
                (42, 11, 36, 19),
                (82, 11, 36, 19),
                (45, 31, 30, 17),
                (85, 31, 34, 17),
            ],
        );
        let small = fields(64, 24, &[(25, 5, 14, 6), (26, 12, 12, 6)]);
        for p in [one, two, small] {
            let rows = lines_by_projection(&p);
            assert_eq!(rows.len(), 2);
            let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
            assert_eq!(lines.layout.after_ruby, rows);
            assert_eq!(lines.layout.after_merge, [union(rows[0], rows[1])]);
            assert_eq!(lines.candidates.len(), 1);
        }
    }

    #[test]
    fn three_parts_on_a_wide_page_must_fit_one_cell() {
        // 「意」のような 3 段。各段が近くても、全体が 1 字より横長なら別の行のまま。
        for (width, expected) in [(30, 1), (60, 3)] {
            let p = fields(
                144,
                48,
                &[
                    (42, 8, width, 10),
                    (46, 19, width - 8, 9),
                    (43, 29, width - 2, 9),
                ],
            );
            let rows = lines_by_projection(&p);
            assert_eq!(rows.len(), 3);
            assert_eq!(
                merge_strokes_of_one_glyph(rows, 144, 48, &p).len(),
                expected
            );
        }
    }

    #[test]
    fn independent_rows_on_a_wide_page_stay_separate() {
        // 2 字ずつの 2 行。行間が 1 画素でも、各行に正方形の字が並んでいる。
        let words = fields(
            160,
            56,
            &[
                (62, 11, 17, 17),
                (81, 11, 17, 17),
                (62, 29, 17, 17),
                (81, 29, 17, 17),
            ],
        );
        for p in [
            words,
            // 1 字ずつの 2 行
            fields(160, 56, &[(71, 11, 17, 17), (71, 29, 17, 17)]),
            // 上下の空きが大きい
            fields(160, 56, &[(62, 8, 36, 17), (62, 31, 36, 17)]),
            // 上下のインクが左右にずれている
            fields(160, 56, &[(45, 11, 36, 17), (75, 29, 36, 17)]),
            // 2 字の幅を超える長い行
            fields(160, 56, &[(25, 11, 110, 17), (25, 29, 110, 17)]),
        ] {
            let rows = lines_by_projection(&p);
            assert_eq!(rows.len(), 2);
            assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 160, 56, &p), rows);
        }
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
        let glyphs = |p: &Plane, row: Rect, direction: Direction| {
            band_ink(p, row, direction).map(|band| band.glyphs)
        };
        assert_eq!(glyphs(&p, rows[0], Direction::Horizontal), Some(2));
        assert_eq!(glyphs(&p, rows[1], Direction::Horizontal), Some(3));
        assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 64, 56, &p), rows);
        // 縦書きの列 (行の上が右になるように回したページ) も、同じ数になる。向きを取り違えると、列の
        // 全体が 1 つの塊になり、字を 1 つずつ数えられない
        let column = turned(64, 56, |x, y| p.at(x, y) == 0);
        for (row, count) in [(rows[0], 2), (rows[1], 3)] {
            let (x, y, w, h) = turned_span(56, (row.x, row.y, row.width, row.height));
            let rect = Rect::new(x, y, w, h);
            assert_eq!(glyphs(&column, rect, Direction::Vertical), Some(count));
            assert_ne!(glyphs(&column, rect, Direction::Horizontal), Some(count));
        }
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
    fn small_row_margins_allow_touching_letters() {
        // 幅 5・4・4 の H 字形。先頭の 2 字は隙間なく並び、最後の字の前だけ 1 列空く。
        for (height, margin) in [(5, 0), (6, 1), (7, 1)] {
            let page = binary(27, 20, |x, y| {
                (7..7 + height).contains(&y)
                    && (6..20).contains(&x)
                    && (matches!(x, 6 | 10 | 11 | 14 | 16 | 19) || (y == 10 && x != 15))
            });
            let mut lines = detect_lines(&page, Ink::Strokes, false).unwrap();
            assert_eq!(spans(&lines.layout.lines), [(0, 7, 27, height as u32)]);
            include_row_margins(&page, Ink::Strokes, &mut lines);
            let expected = Rect::new(0, 7 - margin, 27, height as u32 + 2 * margin);
            assert_eq!(lines.layout.lines, [expected]);
            assert_eq!(lines.candidates[0].rect, expected);
            let rect = Rect::new(0, 7, 27, height as u32);
            assert_eq!(with_row_margins(&page, Ink::Rims, rect), rect);
        }
    }

    #[test]
    fn small_row_margins_depend_on_the_density_of_the_strokes() {
        // 正方形の字を 2 つ置く。縦横とも外枠だけなら疎、内側にも 2 本ずつ画を足すと密。
        for height in 10..=12 {
            let rect = Rect::new(0, 6, 36, height as u32);
            let stroke = |pos: usize, dense| {
                pos == 0 || pos == height - 1 || (dense && (pos == 3 || pos == height - 4))
            };
            let word = |x, y, dense| {
                (6..6 + height).contains(&y)
                    && (6..6 + 2 * height + 1).contains(&x)
                    && (x - 6) % (height + 1) < height
                    && (stroke((x - 6) % (height + 1), dense) || stroke(y - 6, dense))
            };
            for (dense, margin) in [(false, 2), (true, 4)] {
                let page = binary(36, 22, |x, y| word(x, y, dense));
                assert_eq!(
                    with_row_margins(&page, Ink::Strokes, rect),
                    Rect::new(0, 6 - margin, 36, rect.height + 2 * margin)
                );
            }
            // 縦線の並びはインクが多くても、字形がないので従来の 2 画素まで。
            let bars = binary(36, 22, |x, y| (6..6 + height).contains(&y) && x % 3 < 2);
            assert_eq!(
                with_row_margins(&bars, Ink::Strokes, rect),
                Rect::new(0, 4, 36, rect.height + 4)
            );
            // 1 字の行はそのまま。隣の行まで 1 行しか空いていなければ、上下とも 1 行だけ広げる。
            let single = binary(36, 22, |x, y| x < 6 + height && word(x, y, true));
            assert_eq!(with_row_margins(&single, Ink::Strokes, rect), rect);
            let near = binary(36, 22, |x, y| word(x, y, true) || y == 4);
            assert_eq!(
                with_row_margins(&near, Ink::Strokes, rect),
                Rect::new(0, 5, 36, rect.height + 2)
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

    /// 上下に分かれる字の画素か。上の部分は、3 本の縦画を下端の横画でつないだ形 (幅 20・高さ 8)、下の
    /// 部分は、画の太さ 2 の「口」の形 (幅 28・高さ 21)。字の左上は `(left, top)`、字は 28 × 32 で、
    /// 上の部分と下の部分の間に、インクの無い走査線が 3 本ある。上の部分は、下の部分に対して、ルビの
    /// 位置と大きさ ([`can_attach`]) になる。
    fn split_glyph((x, y): (usize, usize), (left, top): (usize, usize)) -> bool {
        let (dx, dy) = (x.wrapping_sub(left), y.wrapping_sub(top));
        let upper = (4..24).contains(&dx) && dy < 8 && (dy >= 6 || (dx - 4) % 9 < 2);
        let lower =
            dx < 28 && (11..32).contains(&dy) && !((2..26).contains(&dx) && (13..30).contains(&dy));
        upper || lower
    }

    /// 矩形 `(xs, ys)` の縁 (太さ 2) の画素か (「口」の形)。
    fn outline((x, y): (usize, usize), xs: Range<usize>, ys: Range<usize>) -> bool {
        xs.contains(&x)
            && ys.contains(&y)
            && (x < xs.start + 2 || x >= xs.end - 2 || y < ys.start + 2 || y >= ys.end - 2)
    }

    #[test]
    fn the_upper_part_of_a_glyph_stays_in_the_line_of_its_lower_part() {
        assert!(can_attach(
            Rect::new(14, 8, 20, 8),
            Rect::new(10, 19, 28, 21),
            Direction::Horizontal
        ));
        // 1 字の枠のページ、横長のページ、字が 2 つ並ぶ横長のページ。どれも、上の部分は、ルビとして
        // 外れずに、下の部分の行に入る。ルビを分けるときも、ルビの矩形は付かない
        for (width, lefts, line) in [
            (48, vec![10], (0, 8, 48, 32)),
            (200, vec![86], (78, 8, 44, 32)),
            (200, vec![60, 92], (52, 8, 76, 32)),
        ] {
            let p = binary(width, 48, |x, y| {
                lefts.iter().any(|&left| split_glyph((x, y), (left, 8)))
            });
            let w = width as u32;
            for ruby in [false, true] {
                let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.method, LineMethod::Projection);
                assert_eq!(
                    spans(&lines.layout.detected),
                    [(0, 8, w, 8), (0, 19, w, 21)]
                );
                assert_eq!(
                    spans(&lines.layout.after_ruby),
                    [(0, 8, w, 32)],
                    "{width}, {ruby}"
                );
                assert!(!lines.layout.merged_strokes);
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(spans(&rects), [line], "{width}, {ruby}");
                assert!(lines.candidates[0].ruby.is_empty());
                if let Some(splits) = &lines.layout.ruby {
                    assert_eq!(splits.len(), 1);
                    assert!(splits[0].ruby.is_empty());
                }
            }
        }
    }

    #[test]
    fn a_band_over_one_glyph_is_ruby_when_the_line_has_a_glyph_without_it() {
        // 上下に分かれる字と同じ形の横に、上の部分の無い字 (下の部分と同じ「口」の形) が並ぶ行。上の
        // 帯が字の上の部分なら、行のどの字にも上の部分があるはずなので、帯はルビ
        let p = binary(200, 48, |x, y| {
            split_glyph((x, y), (60, 8)) || outline((x, y), 92..120, 19..40)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 19, 200, 21)]);
            assert_eq!(spans(&rects), [(55, 19, 70, 21)], "{ruby}");
            let band: &[Rect] = if ruby {
                &[Rect::new(64, 8, 20, 8)]
            } else {
                &[]
            };
            assert_eq!(lines.candidates[0].ruby, band);
        }
    }

    #[test]
    fn a_band_over_every_glyph_is_ruby_on_a_line_of_four_glyph_cells_or_more() {
        // 上下に分かれる字の形 (升目は 28 × 32) を、4 画素あけて並べた行。上の部分は、字の形の塊では
        // ないので、帯が字の並びだとは言えず、帯のかからない字も無い
        let page = |count: usize| {
            binary(200, 48, |x, y| {
                (0..count).any(|k| split_glyph((x, y), (10 + 32 * k, 8)))
            })
        };
        // 5 字の行 (長さ 156) は、升目の太さ (32) の 4 倍 (128) 以上。その数の字の全部が、同じ高さで
        // 上下に分かれて並ぶことは、ふつう無いので、帯はルビ
        for ruby in [false, true] {
            let lines = detect_lines(&page(5), Ink::Strokes, ruby).unwrap();
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 19, 200, 21)]);
            assert_eq!(lines.candidates.len(), 1, "{ruby}");
            let band: &[Rect] = if ruby {
                &[Rect::new(14, 8, 148, 8)]
            } else {
                &[]
            };
            assert_eq!(lines.candidates[0].ruby, band);
        }
        // 4 字の行 (長さ 124) と 3 字の行 (長さ 92) は届かないので、帯を、字の上の部分として行に入れる
        // (4 字の行は、左右の余白が行の高さの 2 倍に届かないので、切り詰めない)
        for (count, line) in [(4, (0, 8, 200, 32)), (3, (2, 8, 108, 32))] {
            for ruby in [false, true] {
                let lines = detect_lines(&page(count), Ink::Strokes, ruby).unwrap();
                assert_eq!(spans(&lines.layout.after_ruby), [(0, 8, 200, 32)]);
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(spans(&rects), [line], "{count}, {ruby}");
                assert!(lines.candidates[0].ruby.is_empty());
            }
        }
    }

    #[test]
    fn a_band_of_glyph_shapes_is_ruby_on_a_short_line_too() {
        // 本文 (20 画素の「口」の形。y 18..38) の全部の字の上に、3 画素あけて、小さい字 (9 画素の「口」の
        // 形。y 6..15) が 2 つずつ並ぶ行。帯のかからない字は無く、3 字の行 (長さ 64) も 1 字の行
        // (長さ 20) も、升目 (帯の上端から本文の下端までの 32) の 4 倍に届かないが、帯は、字の形の塊が
        // 2 つ以上並ぶ字の行なので、ルビ
        let body = |x: usize, y: usize, count: usize| {
            (0..count).any(|k| outline((x, y), 20 + 22 * k..40 + 22 * k, 18..38))
        };
        let ink = |x: usize, y: usize, count: usize| {
            (0..2 * count).any(|i| outline((x, y), 20 + 11 * i..29 + 11 * i, 6..15))
                || body(x, y, count)
        };
        let page = |count: usize| binary(200, 44, |x, y| ink(x, y, count));
        for (count, length) in [(3, 64), (1, 20)] {
            for ruby in [false, true] {
                let lines = detect_lines(&page(count), Ink::Strokes, ruby).unwrap();
                assert_eq!(spans(&lines.layout.after_ruby), [(0, 18, 200, 20)]);
                assert_eq!(lines.candidates.len(), 1, "{count}, {ruby}");
                let band: &[Rect] = if ruby {
                    &[Rect::new(20, 6, length, 9)]
                } else {
                    &[]
                };
                assert_eq!(lines.candidates[0].ruby, band, "{count}");
            }
        }
        // 本文が 2 字で、小さい字が 1 字に 1 つずつ (字の形の塊が、ちょうど 2 つ) でも、ルビ。合わせた形
        // (42 × 32) は 1 字の升目に収まるので、塊の数だけで決まる
        let pair = binary(200, 44, |x, y| {
            outline((x, y), 25..34, 6..15) || outline((x, y), 47..56, 6..15) || body(x, y, 2)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&pair, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 18, 200, 20)],
                "{ruby}"
            );
            let band: &[Rect] = if ruby {
                &[Rect::new(25, 6, 31, 9)]
            } else {
                &[]
            };
            assert_eq!(lines.candidates[0].ruby, band);
        }
        // 縦書きの列 (行の上が右になるように回したページ) も同じ。塊は、列の向きに数える (行の向きに
        // 数えると、帯の全体が 1 つの細長い塊になり、字の形の塊が無い)
        let column = turned(200, 44, |x, y| ink(x, y, 3));
        let [band, own] = [(20, 6, 64, 9), (20, 18, 64, 20)].map(|span| {
            let (x, y, w, h) = turned_span(44, span);
            Rect::new(x, y, w, h)
        });
        assert_eq!(ink_bounds(&column, band), band);
        assert_eq!(ink_bounds(&column, own), own);
        assert!(!has_bare_glyph(&column, band, own, Direction::Vertical));
        assert!(is_ruby_band(&column, band, own, Direction::Vertical));
        // 小さい字の代わりに、塗りの塊 (字の形ではない印。5 × 8) が並ぶ帯は、字の行だとは言えないので、
        // 字の上の部分として行に入れる
        let marks = binary(200, 44, |x, y| {
            (0..6).any(|i| (22 + 11 * i..27 + 11 * i).contains(&x)) && (7..15).contains(&y)
                || body(x, y, 3)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&marks, Ink::Strokes, ruby).unwrap();
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 7, 200, 31)], "{ruby}");
            assert!(lines.candidates[0].ruby.is_empty());
        }
    }

    #[test]
    fn several_glyph_shapes_can_be_parts_of_a_single_glyph() {
        // 「哭」「咒」のように、横長の下の部分の上に「口」が 2 つ並ぶ。上と下の間は 1 画素と 4 画素。
        let mouths = |top| {
            binary(48, 48, |x, y| {
                outline((x, y), 11..21, 8..18)
                    || outline((x, y), 27..37, 8..18)
                    || outline((x, y), 8..40, top..40)
            })
        };
        // 「単」の上の 3 つの点。斜めの画がそれぞれ字の形の塊になる。
        let dots = binary(48, 48, |x, y| {
            (8..15).contains(&y)
                && [11, 22, 33].into_iter().any(|left| {
                    let start = left + (y - 8) / 2;
                    (start..start + 2).contains(&x)
                })
                || outline((x, y), 8..40, 16..40)
        });
        // 「ぶ」のように、上の画と濁点は右に寄り、下の左右の画は中央の画から離れている。
        let marks = binary(48, 48, |x, y| {
            outline((x, y), 17..25, 8..16)
                || outline((x, y), 30..38, 8..16)
                || outline((x, y), 17..28, 20..40)
                || outline((x, y), 8..15, 26..38)
                || outline((x, y), 31..40, 26..38)
        });
        for (page, height, top, count) in [
            (mouths(19), 10, 19, 2),
            (mouths(22), 10, 22, 2),
            (dots, 7, 16, 3),
            (marks, 8, 20, 2),
        ] {
            let band = ink_bounds(&page, Rect::new(0, 8, 48, height));
            let own = Rect::new(8, top, 32, 40 - top);
            let direction = Direction::Horizontal;
            assert!(can_attach(band, own, direction));
            assert_eq!(band_ink(&page, band, direction).unwrap().glyphs, count);
            assert!(!has_bare_glyph(&page, band, own, direction));
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.detected.len(), 2);
                assert_eq!(spans(&lines.layout.after_ruby), [(0, 8, 48, 32)], "{top}");
                assert_eq!(lines.candidates.len(), 1);
                assert!(lines.candidates[0].ruby.is_empty());
            }
        }
    }

    #[test]
    fn a_short_stroke_beside_the_lower_part_is_not_a_narrow_digit() {
        // 「ぶ」の左の画は上端近くまで届くが、下まで届かない。「3回」の「3」は細くても高い。
        for digit in [false, true] {
            let page = binary(48, 48, |x, y| {
                outline((x, y), 17..25, 8..16)
                    || outline((x, y), 30..38, 8..16)
                    || outline((x, y), 8..16, 22..if digit { 40 } else { 35 })
                    || outline((x, y), 18..40, 20..40)
            });
            let band = Rect::new(17, 8, 21, 8);
            let own = Rect::new(8, 20, 32, 20);
            assert!(has_bare_glyph(&page, band, own, Direction::Horizontal));
            assert_eq!(is_ruby_band(&page, band, own, Direction::Horizontal), digit);
        }
    }

    #[test]
    fn a_small_ruby_or_caption_can_fit_in_a_single_cell_too() {
        // 合わせた形がほぼ正方形でも、本文の 1/4 の大きさのルビ (短いものと、正方形に近い字の上の
        // 長いもの)、2 桁の値の上の見出し、本文から離れた見出しは、行に入れない。
        let small = binary(64, 64, |x, y| {
            outline((x, y), 23..31, 10..18)
                || outline((x, y), 33..41, 10..18)
                || outline((x, y), 12..52, 20..52)
        });
        let wide_ruby = binary(64, 64, |x, y| {
            [19, 28, 37]
                .into_iter()
                .any(|left| outline((x, y), left..left + 8, 10..18))
                || outline((x, y), 14..50, 20..52)
        });
        let caption = |top, pair| {
            binary(64, 64, |x, y| {
                outline((x, y), 19..29, 8..18)
                    || outline((x, y), 35..45, 8..18)
                    || if pair {
                        outline((x, y), 16..31, top..top + 20)
                            || outline((x, y), 33..48, top..top + 20)
                    } else {
                        outline((x, y), 16..48, top..top + 20)
                    }
            })
        };
        for (page, band, top) in [
            (small, Rect::new(23, 10, 18, 8), 20),
            (wide_ruby, Rect::new(19, 10, 26, 8), 20),
            (caption(20, true), Rect::new(19, 8, 26, 10), 20),
            (caption(24, false), Rect::new(19, 8, 26, 10), 24),
        ] {
            let lines = detect_lines(&page, Ink::Strokes, true).unwrap();
            assert_eq!(lines.candidates.len(), 1);
            assert_eq!(lines.candidates[0].ruby, [band]);
            assert_eq!(lines.layout.after_ruby[0].y, top);
        }
    }

    #[test]
    fn short_ruby_over_one_glyph_allows_rounding_by_one_pixel() {
        // 高さ 6 の小さい字。幅 8 は高さの 6/5 を切り上げた幅。塗りつぶしや長い横画は除く。
        for (width, solid, expected) in [(8, false, true), (8, true, false), (9, false, false)] {
            let page = binary(22, 35, |x, y| {
                outline((x, y), 5..17, 11..25)
                    || ((7..7 + width).contains(&x)
                        && (3..9).contains(&y)
                        && (solid || x == 7 || x == 6 + width || matches!(y, 3 | 8)))
            });
            let band = Rect::new(7, 3, width as u32, 6);
            let body = Rect::new(5, 11, 12, 14);
            assert_eq!(
                is_ruby_band(&page, band, body, Direction::Horizontal),
                expected
            );
        }
    }

    #[test]
    fn short_ruby_beside_a_low_glyph_reaches_the_rounded_edge() {
        // 高さ 17 の本文。2 字目は上から 4〜5 行目には 1 画素、6 行目には複数の画素がある。
        let page = binary(43, 40, |x, y| {
            outline((x, y), 10..15, 2..9)
                || outline((x, y), 4..20, 12..29)
                || (x == 27 && (15..17).contains(&y))
                || outline((x, y), 25..36, 17..26)
        });
        let result = detect_lines(&page, Ink::Strokes, true).unwrap();
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].ruby, [Rect::new(10, 2, 5, 7)]);
    }

    #[test]
    fn short_ruby_on_the_first_of_two_underlined_glyphs() {
        // 下線は字に接している。本文の矩形には下線を残し、ルビの判定だけで除く。
        for touching in [false, true] {
            // 2 字の境目に 1 画素ずつ画の先が残る場合もある。
            let page = binary(44, 40, |x, y| {
                outline((x, y), 8..15, 2..9)
                    || outline((x, y), 4..21, 12..28)
                    || outline((x, y), 23..39, 12..28)
                    || (touching && matches!((x, y), (21, 25) | (22, 24)))
                    || ((4..39).contains(&x) && (28..30).contains(&y))
            });
            let result = detect_lines(&page, Ink::Strokes, true).unwrap();
            assert_eq!(result.layout.after_ruby, [Rect::new(0, 12, 44, 18)]);
            assert_eq!(result.candidates[0].ruby, [Rect::new(8, 2, 7, 7)]);
        }
    }

    #[test]
    fn a_glyph_shape_beyond_the_cell_of_a_single_glyph_is_ruby() {
        // 1 字の本文 (20 × 20 の「口」の形) の上に、3 画素あけて、小さい字 (9 × 9 の「口」の形) が 1 つ。
        // 帯の字の形の塊は 1 つだけで、字の並びとは言えないが、帯と本文を合わせた形 (20 × 32) は、
        // 1 字の升目に収まらない (高さが幅の 4/3 倍以上) ので、帯は本文の字の升目の外にある字 (ルビ)
        let page = |band: fn(usize, usize) -> bool, body: fn(usize, usize) -> bool| {
            binary(100, 48, move |x, y| band(x, y) || body(x, y))
        };
        let small = |x: usize, y: usize| outline((x, y), 35..44, 10..19);
        let one = |x: usize, y: usize| outline((x, y), 30..50, 22..42);
        for ruby in [false, true] {
            let lines = detect_lines(&page(small, one), Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 22, 100, 20)],
                "{ruby}"
            );
            let band: &[Rect] = if ruby {
                &[Rect::new(35, 10, 9, 9)]
            } else {
                &[]
            };
            assert_eq!(lines.candidates[0].ruby, band);
        }
        // 帯が塗りの塊 (i の点のような、字の形ではない印。8 × 8) なら、細い字の一部でありうるので、
        // 行に入れる
        let dot = |x: usize, y: usize| (36..44).contains(&x) && (11..19).contains(&y);
        // 本文が 2 字で、小さい字が 2 字の間の上にあるとき (どちらの字にもかかる) は、合わせた形
        // (44 × 32) が 1 字の升目に収まるので、字の上の部分と見分けられず、行に入れる
        let two =
            |x: usize, y: usize| outline((x, y), 18..38, 22..42) || outline((x, y), 42..62, 22..42);
        for (page, top, name) in [(page(dot, one), 11, "dot"), (page(small, two), 10, "two")] {
            for ruby in [false, true] {
                let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
                assert_eq!(
                    spans(&lines.layout.after_ruby),
                    [(0, top, 100, 42 - top)],
                    "{name}, {ruby}"
                );
                assert!(lines.candidates[0].ruby.is_empty());
            }
        }
        // 境は、合わせた太さが、行の向きの長さの 4/3 倍。横書きも縦書きも同じ
        for vertical in [false, true] {
            let direction = if vertical {
                Direction::Vertical
            } else {
                Direction::Horizontal
            };
            for (width, ruby) in [(24, true), (25, false)] {
                let shapes = move |x: usize, y: usize| {
                    outline((x, y), 30..39, 10..19) || outline((x, y), 30..30 + width, 22..42)
                };
                let spans = [(30, 10, 9, 9), (30, 22, width as u32, 20)];
                let (p, spans) = if vertical {
                    (turned(96, 48, shapes), spans.map(|s| turned_span(48, s)))
                } else {
                    (binary(96, 48, shapes), spans)
                };
                let [band, own] = spans.map(|(x, y, w, h)| Rect::new(x, y, w, h));
                assert_eq!(ink_bounds(&p, band), band);
                assert_eq!(ink_bounds(&p, own), own);
                assert_eq!(band_ink(&p, band, direction).map(|ink| ink.glyphs), Some(1));
                assert!(!has_bare_glyph(&p, band, own, direction));
                assert_eq!(
                    is_ruby_band(&p, band, own, direction),
                    ruby,
                    "{width}, {vertical}"
                );
            }
        }
    }

    #[test]
    fn the_shapes_in_a_band_count_only_from_five_pixels() {
        // 帯は、画の太さ 1 の「口」の形が 2 つ (字の形の塊が 2 つ)。本文は、帯と同じ幅の「口」の形が
        // 1 つで、帯のかからない字は無い。帯の太さが 5 画素以上のときだけ、塊の形を見て、帯を字の行
        // (ルビ) とする。本文に対する太さの割合 (1/4 でも) は、問わない
        let page = |size: usize, body: usize| {
            binary(64, 48, move |x, y| {
                let hollow = |left: usize| {
                    (left..left + size).contains(&x)
                        && (4..4 + size).contains(&y)
                        && (x == left || x == left + size - 1 || y == 4 || y == 3 + size)
                };
                let (top, right) = (6 + size, 11 + 2 * size);
                hollow(10) || hollow(11 + size) || outline((x, y), 10..right, top..top + body)
            })
        };
        for (size, body, ruby) in [
            (5, 12, true),
            (5, 20, true),
            (4, 10, false),
            (4, 16, false),
            (6, 24, true),
        ] {
            let p = page(size, body);
            let width = 2 * size as u32 + 1;
            let band = Rect::new(10, 4, width, size as u32);
            let own = Rect::new(10, 6 + size as u32, width, body as u32);
            assert_eq!(ink_bounds(&p, band), band);
            assert_eq!(ink_bounds(&p, own), own);
            let direction = Direction::Horizontal;
            assert_eq!(band_ink(&p, band, direction).map(|ink| ink.glyphs), Some(2));
            assert!(!has_bare_glyph(&p, band, own, direction));
            assert_eq!(
                is_ruby_band(&p, band, own, direction),
                ruby,
                "{size}, {body}"
            );
        }
    }

    #[test]
    fn wide_stroke_above_one_of_two_glyphs_stays_with_the_text() {
        // 「草っ」の形。2 字目が下の部分の上端まで届いても、1 字目の横画はルビではない。
        // 同じ矩形でも、小さい字が離れて並ぶならルビとして残す。
        for joined in [false, true] {
            let page = binary(96, 56, |x, y| {
                let top = (10..46).contains(&x)
                    && (8..17).contains(&y)
                    && (matches!(x, 18..=20 | 34..=36)
                        || (11..14).contains(&y) && (joined || x % 9 < 6));
                top || outline((x, y), 9..47, 18..46) || outline((x, y), 53..81, 20..44)
            });
            let band = Rect::new(10, 8, 36, 9);
            let own = Rect::new(9, 18, 72, 28);
            assert!(has_bare_glyph(&page, band, own, Direction::Horizontal));
            assert_eq!(
                is_ruby_band(&page, band, own, Direction::Horizontal),
                !joined
            );
        }
    }

    #[test]
    fn a_rule_or_a_frame_does_not_hide_the_glyphs_without_ruby_of_a_short_line() {
        // 3 字の行 (長さ 52。字の升目の 4 倍に届かない) の先頭の字の上に、字の形ではない帯 (高さ 6 の
        // 塗りの塊)。行は、下端に 3 画素の下線を付けたものと、3 画素の枠で囲んだもの。下線と枠の線は、
        // 行の字を 1 つにつなぐが、字ではないので、帯のかからない 2 字目と 3 字目が、ルビの無い本文の
        // 字になり、帯はルビ
        let ruby = |x: usize, y: usize| (20..36).contains(&x) && (10..16).contains(&y);
        let underlined = binary(120, 50, |x, y| {
            ruby(x, y)
                || glyphs((x, y), (20, 19), 3, (16, 2))
                || ((35..38).contains(&y) && (20..72).contains(&x))
        });
        let boxed = binary(120, 60, |x, y| {
            let frame = (19..44).contains(&y)
                && (14..78).contains(&x)
                && !((22..41).contains(&y) && (17..75).contains(&x));
            ruby(x, y) || frame || glyphs((x, y), (20, 24), 3, (16, 2))
        });
        for (page, body) in [(&underlined, (0, 19, 120, 19)), (&boxed, (0, 19, 120, 25))] {
            let lines = detect_lines(page, Ink::Strokes, true).unwrap();
            assert_eq!(lines.layout.detected.len(), 2);
            assert_eq!(spans(&lines.layout.after_ruby), [body]);
            assert_eq!(lines.candidates.len(), 1);
            assert_eq!(lines.candidates[0].ruby, [Rect::new(20, 10, 16, 6)]);
        }
    }

    #[test]
    fn a_stroke_between_the_upper_part_and_the_lower_part_joins_the_line_too() {
        // 上から、上の部分 (高さ 9 の「口」の形)、2 画素の横画、下の部分 (高さ 19 の「口」の形)。横画は
        // 細すぎてルビの大きさではなく、どの行の親でも子でもない。上の部分と一緒に、下の部分の行に入る
        let glyph = |x: usize, y: usize, left: usize| {
            outline((x, y), left + 4..left + 24, 6..15)
                || ((left - 2..left + 30).contains(&x) && (18..20).contains(&y))
                || outline((x, y), left..left + 28, 23..42)
        };
        for (width, left, line) in [(48, 10, (0, 6, 48, 36)), (160, 66, (55, 6, 50, 36))] {
            let p = binary(width, 48, |x, y| glyph(x, y, left));
            let w = width as u32;
            for ruby in [false, true] {
                let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
                assert_eq!(
                    spans(&lines.layout.detected),
                    [(0, 6, w, 9), (0, 18, w, 2), (0, 23, w, 19)]
                );
                assert_eq!(spans(&lines.layout.after_ruby), [(0, 6, w, 36)]);
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(spans(&rects), [line], "{width}, {ruby}");
                assert!(lines.candidates[0].ruby.is_empty());
            }
        }
    }

    #[test]
    fn a_small_line_is_not_joined_to_a_line_across_the_ruby_of_that_line() {
        // 上から、本文と同じ幅の印の並び (6 × 8 の塗りの塊。字の形ではない)、本文の先頭の字にかかる
        // ルビ (7 × 7 の塗りの塊が 2 つ。字の並びには見えないが、本文の 2 字目から先にはかからない
        // ので、ルビ)、本文 (高さ 32)。印の並びは、本文に対してルビの位置と大きさで、本文のどの字にも
        // かかり、字の行だとも言えないので、ルビとは言えない。本文との間にルビがあるので、本文の字の
        // 上の部分でもない。行のまま残る
        let p = binary(220, 70, |x, y| {
            ((0..15).any(|i| (20 + 12 * i..26 + 12 * i).contains(&x)) && (10..18).contains(&y))
                || (((20..27).contains(&x) || (29..36).contains(&x)) && (21..28).contains(&y))
                || glyphs((x, y), (20, 30), 5, (32, 3))
        });
        let annotation = Rect::new(20, 21, 16, 7);
        assert!(!rules::is_text_run(&p, annotation, Direction::Horizontal));
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.detected),
                [(0, 10, 220, 8), (0, 21, 220, 7), (0, 30, 220, 32)]
            );
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(
                spans(&rects),
                [(18, 10, 178, 8), (0, 30, 220, 32)],
                "{ruby}"
            );
            assert!(lines.candidates[0].ruby.is_empty());
            let band: &[Rect] = if ruby { &[annotation] } else { &[] };
            assert_eq!(lines.candidates[1].ruby, band);
        }
    }

    #[test]
    fn a_page_with_a_small_line_kept_apart_is_not_one_glyph() {
        // 上の試験と同じ並びを、1 字の枠の形のページ (96 × 64) に収めたもの。印の並び (y 10..18) は、
        // 本文 (y 30..62) との間にルビ (y 21..28) があるので、本文に入れない。残った 2 行の間には
        // ルビのインクがあり、上下に積んだ字の行とは見分けられないが、1 字の画としてまとめない
        let marks = |x: usize, y: usize| {
            (0..6).any(|i| (18 + 10 * i..23 + 10 * i).contains(&x)) && (10..18).contains(&y)
        };
        let p = binary(96, 64, |x, y| {
            marks(x, y)
                || outline((x, y), 20..27, 21..28)
                || outline((x, y), 29..36, 21..28)
                || outline((x, y), 16..46, 30..62)
                || outline((x, y), 50..80, 30..62)
        });
        assert!(is_glyph_frame(96, 64));
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 10, 96, 8), (0, 30, 96, 32)]
            );
            assert!(!lines.layout.merged_strokes, "{ruby}");
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [(16, 10, 59, 8), (0, 30, 96, 32)]);
            assert!(lines.candidates[0].ruby.is_empty());
            let band: &[Rect] = if ruby {
                &[Rect::new(20, 21, 16, 7)]
            } else {
                &[]
            };
            assert_eq!(lines.candidates[1].ruby, band);
        }
        // ルビが無ければ、印の並びは本文に入り、1 行になる
        let p = binary(96, 64, |x, y| {
            marks(x, y) || outline((x, y), 16..46, 30..62) || outline((x, y), 50..80, 30..62)
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(spans(&lines.layout.after_ruby), [(0, 10, 96, 52)]);
        assert!(lines.candidates[0].ruby.is_empty());

        // 本文の下に、もう 1 行 (y 66..78) あるページ (96 × 84)。印の並びとルビが無ければ、本文と下の
        // 行は、1 字の離れた画としてまとまる。ルビ (字の形ではない塗りの塊) の付いた本文の上に、行の
        // まま残した印の並びがあるページは、1 字の画ではないので、3 行のまま残す
        let lower = |x: usize, y: usize| {
            outline((x, y), 16..46, 30..62)
                || outline((x, y), 50..80, 30..62)
                || outline((x, y), 16..80, 66..78)
        };
        let annotation = |x: usize, y: usize| {
            ((20..27).contains(&x) || (29..36).contains(&x)) && (21..28).contains(&y)
        };
        assert!(is_glyph_frame(96, 84));
        let plain = binary(96, 84, lower);
        let lines = detect_lines(&plain, Ink::Strokes, false).unwrap();
        assert!(lines.layout.merged_strokes);
        assert_eq!(lines.candidates.len(), 1);
        let p = binary(96, 84, |x, y| {
            marks(x, y) || annotation(x, y) || lower(x, y)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 10, 96, 8), (0, 30, 96, 32), (0, 66, 96, 12)],
                "{ruby}"
            );
            assert!(!lines.layout.merged_strokes, "{ruby}");
            assert_eq!(lines.candidates.len(), 3);
        }
    }

    #[test]
    fn a_line_that_took_a_band_in_is_not_split_into_ruby_again() {
        // 本文の字 (「口」の形。y 25..45) の右上に、本文と同じ行になる小さな塊 (y 17..25) があり、
        // その上に、同じ幅の帯 (y 6..14)。帯は、本文の行に対してルビの位置と大きさだが、帯のかからない
        // 字 (「口」の形) が行の上端に届かないので、行に入る。入れた後の行を成分で見直すと、小さな
        // 塊も帯も本文より上の成分になり、「口」の形が、どちらもかからない字になるが、決めたことは変えない
        let block = |x: usize, y: usize, ys: Range<usize>| (44..52).contains(&x) && ys.contains(&y);
        let p = binary(96, 52, |x, y| {
            block(x, y, 6..14) || block(x, y, 17..25) || outline((x, y), 16..36, 25..45)
        });
        // 線だけの枠 (y 17..41) で囲まれた 1 字 (y 21..37) と、枠のすぐ上の、字と同じ幅の帯 (y 8..15)。
        // 帯は、枠の中のただ 1 つの字にかかるので、行に入る。入れた後の行を成分で見直すと、枠の左右の
        // 辺が、帯のかからない字に見える
        let framed = binary(128, 48, |x, y| {
            let frame = (17..41).contains(&y)
                && (20..80).contains(&x)
                && !((19..39).contains(&y) && (22..78).contains(&x));
            (43..57).contains(&x) && (8..15).contains(&y)
                || frame
                || outline((x, y), 41..59, 21..37)
        });
        for (page, line) in [(&p, (0, 6, 96, 39)), (&framed, (0, 8, 128, 33))] {
            for ruby in [false, true] {
                let lines = detect_lines(page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.detected.len(), 2);
                assert_eq!(spans(&lines.layout.after_ruby), [line], "{ruby}");
                assert_eq!(lines.candidates.len(), 1);
                assert!(lines.candidates[0].ruby.is_empty(), "{ruby}");
                if let Some(splits) = &lines.layout.ruby {
                    assert_eq!(splits.len(), 1);
                    assert!(splits[0].ruby.is_empty());
                }
            }
        }
    }

    #[test]
    fn ink_in_the_rows_between_the_two_parts_is_in_the_line_wherever_it_lies() {
        // 上の部分 (y 6..15) と下の部分 (y 23..42) の間の走査線 (y 18..20) にある、右に離れた短い線。
        // 射影の行はページの幅いっぱいの帯なので、字が上下に分かれていなければ、この線は、はじめから
        // 字と同じ行にある。上下に分かれる字でも、同じ 1 行にする
        let mark = |x: usize, y: usize| (132..142).contains(&x) && (18..20).contains(&y);
        let split = binary(160, 48, |x, y| {
            outline((x, y), 64..84, 6..15) || mark(x, y) || outline((x, y), 60..88, 23..42)
        });
        let whole = binary(160, 48, |x, y| outline((x, y), 60..88, 6..42) || mark(x, y));
        for (page, rows) in [(&split, 3), (&whole, 1)] {
            for ruby in [false, true] {
                let lines = detect_lines(page, Ink::Strokes, ruby).unwrap();
                assert_eq!(lines.layout.detected.len(), rows);
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(spans(&rects), [(0, 6, 160, 36)], "{rows}, {ruby}");
                assert!(lines.candidates[0].ruby.is_empty());
            }
        }
    }

    /// 上の帯 (6 × 8 の塗りの塊が 6 つ。y 6..14) と、その下の大きい字 (32 画素の字が 2 つ。y 28..60)
    /// のページ (192 × 64) の画素か。`beside` なら、間の走査線 (y 16..26) の右に離れた所に、10 画素の
    /// 字が 3 つ並ぶ。上の帯は、大きい字の行に対してルビの位置と大きさで、どの字にもかかる。塗りの
    /// 塊は字の形ではないので、帯が字の行だとは言えない (字の上の部分と見分けられない)。
    fn band_over_a_word((x, y): (usize, usize), beside: bool) -> bool {
        let word = |left: usize, top: usize, count: usize, size: usize, gap: usize| {
            (0..count).any(|i| {
                let from = left + i * (size + gap);
                outline((x, y), from..from + size, top..top + size)
            })
        };
        let band = (0..6).any(|i| (12 + 12 * i..18 + 12 * i).contains(&x)) && (6..14).contains(&y);
        band || (beside && word(136, 16, 3, 10, 2)) || word(12, 28, 2, 32, 4)
    }

    #[test]
    fn a_run_of_text_beside_the_rows_between_stays_a_line_of_its_own() {
        // 上の帯は、大きい字のどれにもかかるので、その行に入る。間の走査線の右に離れた 3 字は、帯とも
        // 大きい字とも左右に重ならない別の文字列なので、行のまま残し、大きい字の行の矩形にも入れない
        let p = binary(192, 64, |x, y| band_over_a_word((x, y), true));
        // 行を残したページは、1 字の枠の形でも、1 字の画としてまとめない (`apart`)
        let detected = [(0, 6, 192, 8), (0, 16, 192, 10), (0, 28, 192, 32)];
        let rects = detected.map(|(x, y, w, h)| Rect::new(x, y, w, h));
        let rows = RubyRows::settle(
            &p,
            &rects,
            &rects.map(|r| ink_bounds(&p, r)),
            &[LineShape::Text; 3],
            &[Some(2), None, None],
            Direction::Horizontal,
        );
        assert_eq!(rows.hosts, [Some(2), None, None]);
        assert!(rows.apart);
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(spans(&lines.layout.detected), detected);
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 16, 192, 10), (12, 6, 68, 54)],
                "{ruby}"
            );
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [(134, 16, 38, 10), (12, 6, 68, 54)]);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
        // 離れた 3 字が無ければ、大きい字の行は、ページの幅のまま、上の帯まで広がる
        let p = binary(192, 64, |x, y| band_over_a_word((x, y), false));
        let lines = detect_lines(&p, Ink::Strokes, false).unwrap();
        assert_eq!(spans(&lines.layout.after_ruby), [(0, 6, 192, 54)]);
        // 離れた所にあるのが 2 字の短い表示 (9 × 10 の字が 2 つ。長さ 20 は、太さ 10 の 2 倍を
        // 超えない) でも、字の形の塊が 2 つ並ぶので、別の文字列として、行のまま残す
        let short = binary(192, 64, |x, y| {
            band_over_a_word((x, y), false)
                || outline((x, y), 136..145, 16..26)
                || outline((x, y), 147..156, 16..26)
        });
        // 間の走査線に、大きい字の真上を通る 1 行の文 (10 画素の字が 9 つ。x 4..110。大きい字より
        // 長いので、大きい字のルビの候補ではない) があるとき。帯とも大きい字とも左右に重なり、矩形を
        // 分けられないので、帯も入れない。字の行をはさんで上にある帯は、大きい字の上の部分ではない。
        // 3 行のまま残り、1 字の画としても、まとめない
        let over = binary(192, 64, |x, y| {
            band_over_a_word((x, y), false)
                || (0..9).any(|i| outline((x, y), 4 + 12 * i..14 + 12 * i, 16..26))
        });
        for ruby in [false, true] {
            let lines = detect_lines(&over, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 6, 192, 8), (0, 16, 192, 10), (0, 28, 192, 32)],
                "{ruby}"
            );
            assert!(!lines.layout.merged_strokes);
            assert_eq!(lines.candidates.len(), 3);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
        let label = Rect::new(136, 16, 20, 10);
        assert!(!rules::is_text_run(&short, label, Direction::Horizontal));
        // 細い字 (3 × 10 の字が 5 つ) の並びは、字の形の塊にならないが、長さが太さの 2 倍を超え、
        // 字間の空きと、上下に分かれた画があるので、同じく、行のまま残す
        let narrow = binary(192, 64, |x, y| {
            let letters = (0..5).any(|i| {
                let left = 136 + 5 * i;
                (left..left + 3).contains(&x) && (x != left + 1 || y == 16 || y == 25)
            });
            band_over_a_word((x, y), false) || (letters && (16..26).contains(&y))
        });
        let letters = Rect::new(136, 16, 23, 10);
        assert!(rules::is_text_run(&narrow, letters, Direction::Horizontal));
        let glyphs =
            |p: &Plane, row: Rect| band_ink(p, row, Direction::Horizontal).map(|ink| ink.glyphs);
        assert_eq!(glyphs(&short, label), Some(2));
        assert_eq!(glyphs(&narrow, letters), Some(0));
        for (page, line) in [(&short, (134, 16, 24, 10)), (&narrow, (134, 16, 27, 10))] {
            for ruby in [false, true] {
                let lines = detect_lines(page, Ink::Strokes, ruby).unwrap();
                assert_eq!(
                    spans(&lines.layout.after_ruby),
                    [(0, 16, 192, 10), (12, 6, 68, 54)],
                    "{ruby}"
                );
                let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
                assert_eq!(spans(&rects), [line, (12, 6, 68, 54)]);
                assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn rows_merge_into_one_glyph_only_if_they_did_before_a_band_was_taken_in() {
        // 余白の広いページ (96 × 96) の中央に、2 字の語が上下に 2 行 (字は 16 画素、行の間は 2 画素)。
        // 上の行の字の上に、2 画素あけて、字の形ではない印 (6 × 6 の塗りの塊)。印の帯を入れる前の
        // 2 行は、まとめた高さ 34 がページの 4 割に届かず、1 字の画ではない。印の帯は上の行に入り、
        // まとめた高さは 42 (ページの 4 割以上) になるが、入れる前に 1 字の画ではなかったので、
        // 下の行とは、まとめない
        let words = |x: usize, y: usize| {
            [32, 50].iter().any(|&top| {
                outline((x, y), 30..46, top..top + 16) || outline((x, y), 50..66, top..top + 16)
            })
        };
        let marks = |x: usize, y: usize| {
            ((35..41).contains(&x) || (55..61).contains(&x)) && (24..30).contains(&y)
        };
        let p = binary(96, 96, |x, y| marks(x, y) || words(x, y));
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.detected),
                [(0, 24, 96, 6), (0, 32, 96, 16), (0, 50, 96, 16)]
            );
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 24, 96, 24), (0, 50, 96, 16)]
            );
            assert!(!lines.layout.merged_strokes, "{ruby}");
            assert_eq!(lines.candidates.len(), 2);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
        // 印の帯が無いページは、今までどおり 2 行
        let plain = binary(96, 96, words);
        let lines = detect_lines(&plain, Ink::Strokes, false).unwrap();
        assert_eq!(lines.candidates.len(), 2);
        assert!(!lines.layout.merged_strokes);

        // 上から、上の部分 (上下に分かれる字の上の部分の形。y 4..12)、中の部分 (y 15..31)、下の部分
        // (y 35..45) の 3 つに分かれる 1 字。上の部分を入れる前の 2 行 (中と下) は、1 字の画として
        // まとまるので、上の部分を中の部分の行に入れた後も、下の部分とまとめて 1 行にする
        let glyph = binary(48, 48, |x, y| {
            split_glyph((x, y), (10, 4)) && y < 12
                || outline((x, y), 10..38, 15..31)
                || outline((x, y), 10..38, 35..45)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&glyph, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.detected),
                [(0, 4, 48, 8), (0, 15, 48, 16), (0, 35, 48, 10)]
            );
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 4, 48, 27), (0, 35, 48, 10)]
            );
            assert!(lines.layout.merged_strokes, "{ruby}");
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [(0, 4, 48, 41)]);
        }

        // 2 字の語が上下に 2 行 (80 × 64)。上の行の字の上に、字の形ではない印 (5 × 8 の塗りの塊)。
        // 印と字の間の走査線 (y 14) に字の画があり、印は、上の行と同じ射影の行の中の、本文より外の
        // 成分になる。成分のルビを取り出すとき (`--ruby`) も、印はルビとは言えないので取り出さず、
        // 上の行は高さ 28 のまま。印を取り出したときの 2 行 (高さ 20 と 20) は、上下に積んだ語で、
        // 1 字の画ではなかったので、取り出さなくなった後も、まとめない
        let stacked = binary(80, 64, |x, y| {
            let marks = [20, 31, 44, 55]
                .iter()
                .any(|&left| (left..left + 5).contains(&x) && (6..14).contains(&y));
            let strokes = y == 14 && ((26..30).contains(&x) || (50..54).contains(&x));
            let upper = outline((x, y), 18..38, 15..34) || outline((x, y), 42..62, 15..34);
            let lower = outline((x, y), 18..38, 40..60) || outline((x, y), 42..62, 40..60);
            marks || strokes || upper || lower
        });
        let lines = detect_lines(&stacked, Ink::Strokes, true).unwrap();
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 6, 80, 28), (0, 40, 80, 20)]
        );
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 6, 80, 28), (0, 40, 80, 20)]
        );
        assert!(!lines.layout.merged_strokes);
        assert_eq!(lines.candidates.len(), 2);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }

    #[test]
    fn rows_of_words_stay_apart_when_one_of_them_takes_a_band_in() {
        // 2 字の語が上下に 2 行 (字は 20 画素、行の間は 6 画素)。上の行の字の上に、2 画素あけて、
        // 字の形ではない印 (5 × 8 の塗りの塊。⺮ のような、字の上の部分) が 2 つずつ並ぶ。印の帯は、
        // 上の行のどの字にもかかるので、上の行に入る。入れた後の上の行は高さ 30 で、下の行 (高さ 20)
        // との比が 3/4 に届かず、入れた後の矩形では、上下に積んだ字の行に見えない。入れる前の行で
        // 確かめて、1 字の画としてまとめない
        let page = |band: bool| {
            binary(80, 64, |x, y| {
                let small = [20, 31, 44, 55]
                    .iter()
                    .any(|&left| (left..left + 5).contains(&x) && (4..12).contains(&y));
                let words = [14, 40].iter().any(|&top| {
                    outline((x, y), 18..38, top..top + 20) || outline((x, y), 42..62, top..top + 20)
                });
                band && small || words
            })
        };
        assert!(is_glyph_frame(80, 64));
        for ruby in [false, true] {
            let lines = detect_lines(&page(true), Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.detected),
                [(0, 4, 80, 8), (0, 14, 80, 20), (0, 40, 80, 20)]
            );
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 4, 80, 30), (0, 40, 80, 20)]
            );
            assert!(!lines.layout.merged_strokes, "{ruby}");
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [(0, 4, 80, 30), (0, 40, 80, 20)]);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
        // 印の帯が無いページは、今までどおり 2 行
        let lines = detect_lines(&page(false), Ink::Strokes, false).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 14, 80, 20), (0, 40, 80, 20)]
        );
        assert!(!lines.layout.merged_strokes);
    }

    #[test]
    fn columns_take_or_leave_what_lies_between_like_rows() {
        // 横書きの試験のページを、行の上が右になるように回した縦書きの列で、列の決まりを確かめる
        let found = [Some(2), None, None];
        let shapes = [LineShape::Text; 3];
        let settle = |p: &Plane, height: u32, rows: [(u32, u32, u32, u32); 3]| {
            let rect = |span| {
                let (x, y, w, h) = turned_span(height, span);
                Rect::new(x, y, w, h)
            };
            let width = p.height as u32;
            let detected = rows.map(|(_, y, _, h)| rect((0, y, width, h)));
            let bounds = rows.map(rect);
            for (row, ink) in detected.iter().zip(&bounds) {
                assert_eq!(ink_bounds(p, *row), *ink);
            }
            RubyRows::settle(p, &detected, &bounds, &shapes, &found, Direction::Vertical)
        };
        // 右の部分と左の部分の間の列にある、上下に離れた短い線は、同じ列に入る
        let mark = turned(160, 48, |x, y| {
            outline((x, y), 64..84, 6..15)
                || ((132..142).contains(&x) && (18..20).contains(&y))
                || outline((x, y), 60..88, 23..42)
        });
        let rows = settle(
            &mark,
            48,
            [(64, 6, 20, 9), (132, 18, 10, 2), (60, 23, 28, 19)],
        );
        assert_eq!(rows.owners, [None; 3]);
        assert_eq!(rows.hosts, [Some(2), Some(2), None]);
        assert_eq!(rows.rows[2], Rect::new(6, 0, 36, 160));
        assert!(!rows.apart);
        // 間の列にある、上下に離れた字の並びは、列のまま残り、広げた列の矩形に入らない
        let text = turned(192, 64, |x, y| band_over_a_word((x, y), true));
        let rows = settle(
            &text,
            64,
            [(12, 6, 66, 8), (136, 16, 34, 10), (12, 28, 68, 32)],
        );
        assert_eq!(rows.owners, [None; 3]);
        assert_eq!(rows.hosts, [Some(2), None, None]);
        assert_eq!(
            spans(&rows.rows),
            [(50, 0, 8, 192), (38, 0, 10, 192), (4, 12, 54, 68)]
        );
        assert!(rows.apart);
    }

    #[test]
    fn a_band_is_ruby_from_four_glyph_cells_of_text_on() {
        // 本文 (太さ 16) と、2 画素あけた帯 (太さ 7) が、同じ長さで続く。本文は 1 つの連なりで、帯の
        // かからない字は無い。帯が字の一部なら、字の升目は 25。本文の長さが 100 から、帯はルビ
        for vertical in [false, true] {
            let direction = if vertical {
                Direction::Vertical
            } else {
                Direction::Horizontal
            };
            for (length, ruby) in [(99, false), (100, true), (101, true)] {
                let page = |x: usize, y: usize| {
                    (10..10 + length).contains(&x)
                        && ((10..17).contains(&y) || (19..35).contains(&y))
                };
                let spans = [(10, 10, length as u32, 7), (10, 19, length as u32, 16)];
                let (p, spans) = if vertical {
                    (turned(130, 45, page), spans.map(|s| turned_span(45, s)))
                } else {
                    (binary(130, 45, page), spans)
                };
                let [band, own] = spans.map(|(x, y, w, h)| Rect::new(x, y, w, h));
                assert_eq!(ink_bounds(&p, band), band);
                assert_eq!(ink_bounds(&p, own), own);
                assert!(!has_bare_glyph(&p, band, own, direction));
                assert_eq!(
                    is_ruby_band(&p, band, own, direction),
                    ruby,
                    "{length}, {vertical}"
                );
            }
        }
    }

    #[test]
    fn columns_settle_their_ruby_like_rows() {
        // 上の 2 つの試験の横書きのページを、行の上が右になるように回した縦書きの列。右の部分は、
        // 列のどの字にもかかるなら列に入り、かからない字があればルビ
        let height = 48;
        let found = [Some(1), None];
        let shapes = [LineShape::Text; 2];
        let settle = |p: &Plane, band: (u32, u32, u32, u32), own: (u32, u32, u32, u32)| {
            let rect = |span| {
                let (x, y, w, h) = turned_span(height, span);
                Rect::new(x, y, w, h)
            };
            let detected = [rect((0, 8, 200, 8)), rect((0, 19, 200, 21))];
            let bounds = [rect(band), rect(own)];
            assert_eq!(ink_bounds(p, detected[0]), bounds[0]);
            assert_eq!(ink_bounds(p, detected[1]), bounds[1]);
            RubyRows::settle(p, &detected, &bounds, &shapes, &found, Direction::Vertical)
        };
        let split = turned(200, 48, |x, y| {
            split_glyph((x, y), (60, 8)) || split_glyph((x, y), (92, 8))
        });
        let rows = settle(&split, (64, 8, 52, 8), (60, 19, 60, 21));
        assert_eq!(rows.owners, [None, None]);
        assert_eq!(rows.hosts, [Some(1), None]);
        assert_eq!(spans(&rows.rows), [(32, 0, 8, 200), (8, 0, 32, 200)]);
        assert!(!rows.apart);
        let bare = turned(200, 48, |x, y| {
            split_glyph((x, y), (60, 8)) || outline((x, y), 92..120, 19..40)
        });
        let rows = settle(&bare, (64, 8, 20, 8), (60, 19, 60, 21));
        assert_eq!(rows.owners, [Some(1), None]);
        assert_eq!(rows.hosts, [None, None]);
        assert_eq!(spans(&rows.rows), [(32, 0, 8, 200), (8, 0, 21, 200)]);
    }

    #[test]
    fn rules_along_a_line_are_left_out_of_its_text_ink() {
        // 14 字の行 (y 10..26) の下端に続く、3 画素の下線。罫を除くと、字のインクだけが残る
        let text = |x: usize, y: usize| glyphs((x, y), (20, 10), 14, (16, 2));
        let underline = |x: usize, y: usize| (26..29).contains(&y) && (20..270).contains(&x);
        let p = binary(300, 40, |x, y| text(x, y) || underline(x, y));
        let row = ink_bounds(&p, p.bounds());
        assert_eq!(row, Rect::new(20, 10, 250, 19));
        let letters = Rect::new(20, 10, 250, 16);
        assert_eq!(text_ink(&p, row, Direction::Horizontal), letters);
        // 上下の罫 (上は 2 画素あけた 2 画素の線)
        let ruled = binary(300, 40, |x, y| {
            text(x, y) || underline(x, y) || ((6..8).contains(&y) && (20..270).contains(&x))
        });
        let row = ink_bounds(&ruled, ruled.bounds());
        assert_eq!(row, Rect::new(20, 6, 250, 23));
        assert_eq!(text_ink(&ruled, row, Direction::Horizontal), letters);
        // 縦書きの列の傍線
        let column = turned(300, 40, |x, y| text(x, y) || underline(x, y));
        let (x, y, w, h) = turned_span(40, (20, 10, 250, 16));
        assert_eq!(
            text_ink(
                &column,
                ink_bounds(&column, column.bounds()),
                Direction::Vertical
            ),
            Rect::new(x, y, w, h)
        );
        // 罫の無い行、罫だけの行、1 字の中の長い画 (行が 1 字の枠より長くない) は、そのまま
        let plain = binary(300, 40, text);
        assert_eq!(text_ink(&plain, letters, Direction::Horizontal), letters);
        let line = binary(300, 40, underline);
        let bar = Rect::new(20, 26, 250, 3);
        assert_eq!(text_ink(&line, bar, Direction::Horizontal), bar);
        let glyph = binary(40, 40, |x, y| outline((x, y), 8..36, 10..31));
        let frame = Rect::new(8, 10, 28, 21);
        assert_eq!(text_ink(&glyph, frame, Direction::Horizontal), frame);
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
    fn boxed_strokes_of_one_glyph_are_not_a_panel_below_a_heading() {
        // 「員」の形。上の「口」と中央の「目」は太い画で囲まれ、「目」の高さはほかの各部分の
        // 1.5 倍を超える。横画の間の抜けは左右の縦画まで続く。
        let page = binary(89, 89, |x, y| {
            let mouth = (24..66).contains(&x)
                && (16..30).contains(&y)
                && !((28..62).contains(&x) && (20..26).contains(&y));
            let eye = (20..70).contains(&x)
                && (34..63).contains(&y)
                && !(((24..66).contains(&x) && ((38..42).contains(&y) || (55..59).contains(&y)))
                    || ((25..65).contains(&x) && (46..51).contains(&y)));
            let legs = (65..76).contains(&y) && ((16..30).contains(&x) || (60..74).contains(&x));
            mouth || eye || legs
        });
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.detected.len(), 3);
            assert!(lines.layout.merged_strokes);
            assert_eq!(lines.candidates.len(), 1);
            assert_eq!(lines.layout.after_merge, [Rect::new(0, 16, 89, 60)]);
        }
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
