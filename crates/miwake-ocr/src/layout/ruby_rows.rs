//! 行どうしの関係と行内の連結成分から、ルビと本文を分ける。

use miwake_core::{Image, Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

use super::glyphs::{band_ink, is_stroked, measure_band, merges_as_before};
use super::regions::Regions;
use super::shapes::{has_panel_band, is_ruled, text_ink};
use super::{LineShape, Page, rules};
use crate::diagnostics::RubySplit;
use crate::geometry::union;
use crate::plane::Plane;
use crate::result::Direction;
use crate::ruby::{
    BAND_MIN_THICKNESS, across, along, can_attach, has_bare_glyph, is_ruby_thickness_in_pixels,
    overlaps, parents,
};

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

/// 本文だけを検出順に残した行。`ruby` を記録するときは `after_ruby` と同じ添字で引ける。
pub(super) struct BodyLines {
    pub(super) after_ruby: Vec<Rect>,
    pub(super) ruby: Option<Vec<RubySplit>>,
    /// 1 字の離れた画をまとめる判定に進めるか。
    pub(super) can_merge: bool,
    /// 本文から罫線を除いたページでは小さい記号の枠をページ全体に広げない。
    pub(super) has_rules: bool,
}

/// 独立したルビの行は常に本文から外す。指定時には行内のルビも分け、矩形を記録する。
pub(super) fn separate(
    page: &mut Page<'_>,
    detected: &Regions,
    panels: &[Rect],
    ruby_separation: bool,
) -> Result<BodyLines> {
    let binary = page.binary;
    let direction = detected.direction;
    let vertical = direction == Direction::Vertical;
    let bounds = &detected.bounds;
    let shapes = &detected.shapes;
    // ルビの位置と大きさの行のうち、ルビにするのは、ルビだと言える組だけ (親の行に、その行の
    // かからない字があるか、親の行が長いか、その行のインクが字の形をしている。[`is_ruby_band`])。
    // ほかは、字の上 (縦書きは右) の部分かもしれないので、行から外さずに、親の行に入れる
    let found = parents_among_text_lines(bounds, shapes, direction, panels);
    let RubyRows {
        owners,
        hosts,
        rows,
        apart,
    } = RubyRows::settle(binary, &detected.rects, bounds, shapes, &found, direction);
    let mut annotations = vec![Vec::new(); detected.rects.len()];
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
    let mut plain = detected.rects.clone();
    let kept: Vec<usize> = (0..detected.rects.len())
        .filter(|&i| owners[i].is_none() && hosts[i].is_none() && shapes[i] != LineShape::Rule)
        .collect();
    for &i in &kept {
        let line = rows[i];
        if let Some(splits) = &mut ruby {
            // ルビの行が付いた行と、ほかの行を入れた行からは、成分のルビを取り出さない。入れた行は、
            // ルビとは言えないと決めた帯で、成分で見直すと、本文の範囲が変わって、決めたことが覆る
            let settled = !annotations[i].is_empty() || hosts.contains(&Some(i));
            let split = if !settled {
                let separated = separate_ruby(page.mask()?, binary, &line, vertical)?;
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
    let keep_separate =
        vertical || has_rules || apart || has_panel_band(binary, bounds, shapes, &kept);
    // ルビの位置と大きさの行と成分を、どれもルビとして外したときの行 (この確かめを入れる前の行)
    let before: Vec<Rect> = (0..detected.rects.len())
        .filter(|&i| found[i].is_none() && shapes[i] != LineShape::Rule)
        .map(|i| plain[i])
        .collect();
    let can_merge = !keep_separate && merges_as_before(binary, &before, &after_ruby);
    Ok(BodyLines {
        after_ruby,
        ruby,
        can_merge,
        has_rules,
    })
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
pub(super) fn parents_among_text_lines(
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

#[cfg(test)]
mod tests;
