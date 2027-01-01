//! 射影と連結成分による行の検出。二値画像は 0 が前景 (文字)、255 が背景。
//!
//! [`detect_page_lines`] は [`orientation`] で書字方向を決め、[`regions`] で行や列を探す。
//! [`shapes`] と [`rules`] で枠や罫線を見分け、[`ruby_rows`] でルビと本文を分ける。
//! [`glyphs`] で 1 字の離れた画や小さい記号の枠を扱い、[`margins`] で余白を調整する。
//!
//! [`regions::Regions`] の添字は検出した行の順、[`BodyLines`] の添字は本文だけを残した順。
//! 各段階の矩形は [`LayoutInfo`] に記録する。

mod glyphs;
mod headings;
mod margins;
mod orientation;
mod regions;
mod ruby_rows;
pub(crate) mod ruled_columns;
mod rules;
mod shapes;
pub(crate) mod vertical_panels;

use miwake_core::{Image, Rect, Result};

pub(crate) use margins::include_row_margins;
pub(crate) use orientation::orientation_of;
use ruby_rows::BodyLines;
pub(crate) use rules::discard_crop_background;
use shapes::LineShape;

use crate::binarize::Ink;
use crate::diagnostics::{
    EndBar, EndGlyph, EndMark, LayoutInfo, LineMethod, Orientation, OrientationInfo,
};
use crate::plane::Plane;
use crate::result::{Direction, LineRegion};

/// 1 字しか入らない枠の縦横比の上限 (幅 ÷ 高さと、その逆)。
pub(crate) const GLYPH_FRAME_ASPECT: f32 = 2.0;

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
    /// 横書きの指定行で、下に離れた塊の位置を両隣にそろえた入力。元画像の枠は変わらない。
    LowGlyph,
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
            Target::Glyph { .. } | Target::LowGlyph => false,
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
    /// 行の端で字の並びから離れた枠 ([`Aside`])。行を読む前に、単独で読んで確かめる。
    pub asides: Vec<Aside>,
    /// 小さい切り出しで、検出モデルの反応がどこにも無く、地も単色でないか。行は、読みが確かなときだけ
    /// 残す。
    pub doubtful: bool,
}

/// 小さい切り出しの横書きの行の端で、字の並びから離れている 1 字ほどの枠。見出しの横のヘルプの
/// アイコンなどは、検出モデルも字と見る。単独で読んでも字にならなければ、行から外す。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Aside {
    /// 行 (`candidates` の添字)。
    pub line: usize,
    /// 離れた枠。
    pub part: Rect,
    /// 離れた枠を外したときに、行に残す左右の範囲。離れた枠の無い側は限らない (0 と `u32::MAX`)。
    pub rest: (u32, u32),
}

impl Lines {
    /// 候補のうち `keep` が真のものだけを、順を保って残す。行末の句読点の組 ([`Lines::end_marks`])、
    /// 横棒の枠の組 ([`Lines::end_bars`])、横棒の隣の字の枠の組 ([`Lines::end_glyphs`]) は、両端の
    /// 番号を残した候補の番号に振り直し、片方でも候補が消えた組は外す。
    pub(crate) fn retain(&mut self, keep: impl Fn(&Candidate) -> bool) {
        let kept: Vec<bool> = self.candidates.iter().map(keep).collect();
        if kept.iter().all(|&keep| keep) {
            return;
        }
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
        let mut flags = kept.iter();
        self.layout
            .lines
            .retain(|_| *flags.next().expect("one flag per line"));
        // 色面の記録は、最終の行と同じ並びのときだけ合わせる
        if let Some(panels) = &mut self.layout.panel_refinement {
            let mut flags = kept.iter();
            if panels.origins.len() == kept.len() {
                panels
                    .origins
                    .retain(|_| *flags.next().expect("one flag per origin"));
            }
            let mut flags = kept.iter();
            if let Some(ruby) = panels.ruby.as_mut().filter(|r| r.len() == kept.len()) {
                ruby.retain(|_| *flags.next().expect("one flag per ruby record"));
            }
        }
        let moved = |i: usize| position.get(i).copied().flatten();
        self.asides = self
            .asides
            .iter()
            .filter_map(|aside| {
                Some(Aside {
                    line: moved(aside.line)?,
                    ..*aside
                })
            })
            .collect();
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

impl Lines {
    /// 候補を `order` の順 (今の番号の並べ替え) に並べ直す。行末や行の端の組を持たない、射影と連結成分の
    /// 行に使う。
    pub(crate) fn reorder(&mut self, order: &[usize]) {
        debug_assert!(
            self.end_marks.is_empty() && self.end_bars.is_empty() && self.end_glyphs.is_empty()
        );
        debug_assert_eq!(order.len(), self.candidates.len());
        fn permuted<T>(items: &mut Vec<T>, order: &[usize]) {
            if items.len() == order.len() {
                let mut old: Vec<_> = std::mem::take(items).into_iter().map(Some).collect();
                items.extend(order.iter().filter_map(|&i| old[i].take()));
            }
        }
        permuted(&mut self.candidates, order);
        permuted(&mut self.layout.lines, order);
        if let Some(panels) = &mut self.layout.panel_refinement {
            permuted(&mut panels.origins, order);
            if let Some(ruby) = &mut panels.ruby {
                permuted(ruby, order);
            }
        }
        for aside in &mut self.asides {
            if let Some(line) = order.iter().position(|&i| i == aside.line) {
                aside.line = line;
            }
        }
    }
}

/// 行の検出と行内のルビの分離で、必要になったときだけ連結成分のマスクを作って共有する。
struct Page<'a> {
    binary: &'a Plane,
    mask: Option<Image>,
}

impl Page<'_> {
    fn mask(&mut self) -> Result<&Image> {
        match self.mask {
            Some(ref mask) => Ok(mask),
            None => Ok(self.mask.insert(ink_mask(self.binary)?)),
        }
    }
}

/// 連結成分のマスク。二値の画像の前景 (0) を 255、背景を 0 にする。
fn ink_mask(binary: &Plane) -> Result<Image> {
    binary.map(|v| if v == 0 { 255 } else { 0 }).to_image()
}

/// 二値画像から本文を検出する。親が一意な独立ルビを本文から外し、指定時に矩形を記録する。
///
/// ルビの位置と大きさの行でも、親の行の字の一部かもしれないもの (上下に分かれる字の上の部分) は、
/// 外さずに親の行に入れる ([`ruby_rows`])。
pub(crate) fn detect_lines(
    binary: &Plane,
    gray: &Plane,
    ink: Ink,
    ruby_separation: bool,
) -> Result<Lines> {
    if let Some(lines) = headings::detect(gray, ruby_separation)? {
        return Ok(lines);
    }
    let lines = detect_page_lines(binary, gray, ink, ruby_separation, &[])?;
    // 二値化で文字の一部だけが小さな点として残ることもある。
    // 元の点が復元した行に収まらなければ、独立した記号として残す。
    let speck = match lines.candidates.as_slice() {
        [] => None,
        [line] if line.rect.height <= 2 && line.rect.width <= 4 => Some(line.rect),
        _ => return Ok(lines),
    };
    if let Some(word) = headings::faint_word(gray, ruby_separation)?
        && speck.is_none_or(|r| word.candidates[0].rect.intersection(&r) == Some(r))
    {
        return Ok(word);
    }
    Ok(lines)
}

/// 面の中と外を別の極性で二値化したページでは、面の境をはさむ 2 列をルビの親子にしない。
fn detect_page_lines(
    binary: &Plane,
    gray: &Plane,
    ink: Ink,
    ruby_separation: bool,
    panels: &[Rect],
) -> Result<Lines> {
    let orientation = orientation::detect_orientation(binary, ink);
    let direction = if orientation.used == Orientation::Vertical {
        Direction::Vertical
    } else {
        Direction::Horizontal
    };

    let mut page = Page { binary, mask: None };
    let detected = regions::detect(&mut page, gray, ink, direction)?;
    let BodyLines {
        after_ruby,
        ruby,
        can_merge,
        has_rules,
    } = ruby_rows::separate(&mut page, &detected, panels, ruby_separation)?;

    let (width, height) = (binary.width as u32, binary.height as u32);
    let after_merge = if can_merge {
        glyphs::merge_strokes_of_one_glyph(after_ruby.clone(), width, height, binary)
    } else {
        after_ruby.clone()
    };
    let merged_strokes = after_merge != after_ruby;
    // 線を含むページは 1 字の枠ではない。本文が 1 行だけ残っても、線まで含むページ全体へ広げない。
    let after_tiny_mark = if has_rules {
        after_merge.clone()
    } else {
        glyphs::keep_frame_for_tiny_mark(after_merge.clone(), width, height)
    };
    let tiny_mark_frame = after_tiny_mark != after_merge;
    // 行の前後の余白 (横書きの経路 (Mixed を含む) は左右、縦書きは上下) を切り詰める
    let lines = margins::trim_line_ends(
        binary,
        after_tiny_mark.clone(),
        direction == Direction::Vertical,
    );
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
            method: detected.method,
            detected: detected.rects,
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
        asides: Vec::new(),
        doubtful: false,
    })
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
        candidates: given_candidates(regions),
        end_marks: Vec::new(),
        end_bars: Vec::new(),
        end_glyphs: Vec::new(),
        asides: Vec::new(),
        doubtful: false,
    }
}

pub(crate) fn given_candidates(regions: &[LineRegion]) -> Vec<Candidate> {
    regions
        .iter()
        .map(|region| Candidate {
            rect: region.rect,
            direction: region.direction,
            ruby: Vec::new(),
            normalized: None,
            unextended: None,
        })
        .collect()
}

#[cfg(test)]
mod tests;
