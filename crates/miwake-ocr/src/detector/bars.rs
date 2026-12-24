//! 横書きの行の横棒。検出の枠の外に落ちた「一」「ー」を、ページのインクから見つける。
//!
//! 検出モデルは、細い横棒の字 (漢数字の「一」、長音符「ー」) を、行と同じ成分にしないことがある
//! (罫や下線と同じ形に見え、確率の地図に残らない)。行の枠は、成分の外接矩形を字の高さの半分ほど
//! 広げたものなので、1 字ぶん離れた横棒には届かず、その字は読まれない (「一覧」が「覧」になる)。
//! 語の中の横棒では、行の枠が棒の所で切れる (「リーダー」が「リ」と「ダ」の枠になる)。
//!
//! ここでは、枠の左右の、行のインクの帯の中に、細い横棒が 1 本あるかを調べる ([`Row::scan`])。
//!
//! - 棒の先にインクが無ければ、行の端の棒。その棒までを行の枠にする ([`Ends`])。画素からは、字の
//!   横棒と、同じ形の飾り (見出しの両脇の線) を見分けられない。延ばした枠の行は、延ばす前の枠と
//!   両方を読んで、延ばした先に増えた字が横棒の字かを確かめる ([`crate::Engine::recognize`])。
//! - 棒の先に、字間の上限までに字が続けば、語の中の棒。その先の字と、1 つの行の枠にまとめる
//!   ([`super::bridges`])。
//!
//! インクは、枠の中のグレーから、枠ごとに決める ([`Local`])。ページと明暗が逆の面にある行でも、
//! 行の字の明るさに近い画素がインクになる。
//!
//! 縁取りの付いた字 (字の塗りが地の明るさに近く、縁取りや落ち影だけが地と違う字) では、インクは
//! 縁取りと影で、字の塗りは、インクに囲まれた、インクの無い面になる。横棒の字は、細い面を囲む輪に
//! なり、インクの上端から下端までは、縁取りと影のぶん太い。輪の中の面が、細くて横長の 1 つの面で、
//! 両端を縁取りが閉じていれば、同じ横棒に数える ([`ring`])。

use std::ops::Range;

use miwake_core::Rect;

use crate::frame_ink::Local;
use crate::layout::{Bar, Bars};
use crate::plane::{Plane, ink_bounds};

/// 行のインクの高さがこれより小さい行は、棒を探さない (横棒の太さを、字の画と見分けられない)。
const MIN_HEIGHT: usize = 8;

/// 行の先頭の側 (左) か、行末の側 (右)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Side {
    /// 行の先頭 (左)。
    Leading,
    /// 行末 (右)。
    Trailing,
}

impl Side {
    /// 反対の側。
    pub(super) fn other(self) -> Side {
        match self {
            Side::Leading => Side::Trailing,
            Side::Trailing => Side::Leading,
        }
    }
}

/// 行のインクの端から外へ見つけた横棒。位置は窓の座標。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Found {
    /// 棒を探した側 (棒は、行のインクの、この側の端にある)。
    side: Side,
    /// 棒のインクの、左端と右端の列 (枠の中の続きを含む)。
    columns: (usize, usize),
    /// 棒のインクの、外側の端の列。
    outer: usize,
    /// 棒の、枠のインクの中にある長さ (枠が棒を切っていたときだけ、0 でない)。
    inside: usize,
    /// 棒のインク (枠の中の続きを含む) の、上端と下端の行。
    rows: (usize, usize),
    /// 行のインクの端 (枠が切った字の端を読み飛ばしたときは、その列) から、棒までの間の列の数。
    before: usize,
    /// 棒の先に続けて見た、インクの無い列の数。次のインクの列 (`next`) までか、見る範囲 (字と棒の
    /// 間の上限より 3 画素広い幅) までか、窓の端まで。棒が窓の端まで続くときは 0。
    clear: usize,
    /// 棒の先の、次のインクの列。見た範囲にインクが無いときは `None`。
    next: Option<usize>,
}

impl Found {
    /// 棒が、枠のインクの中にある長さ (列の数)。
    pub(super) fn inside(&self) -> usize {
        self.inside
    }
}

/// 横棒と数える大きさと位置の範囲 (画素。行のインクの高さから決める)。
struct Limits {
    /// ふつうの字間 (行のインクの高さの 30%)。枠が切った字の端と数える長さの上限。
    gap: usize,
    /// 行の端の棒の先に、インクが無いことを確かめる幅の下限 (ふつうの字間より 2 画素広い)。
    quiet: usize,
    /// 字と棒の間の上限 (`gap` 以上)。行のインクの端から棒までの間と、語の中の棒から次の字までの間。
    ///
    /// 行のインクの高さの 60%。字と長音符の間は、字の両脇の余白のぶん広い。ゴシック体 6 書体の
    /// 16〜40 px で、カタカナと長音符の間を測ると、字の高さの 30% を超える組が、書体によって
    /// 1%〜62% あり (「ート」「コー」「ノー」「リー」など。細い書体と、字の両脇の余白が広い書体に
    /// 多い)、60% までに、5,112 組のうち 5,105 組が収まる。
    reach: usize,
    /// 棒の太さの上限。
    thickness: usize,
    /// 棒の長さの範囲。
    length: std::ops::RangeInclusive<usize>,
    /// 行のインクの帯 (行の範囲)。棒の中心が、この上下 1/4 ずつを除いた範囲にあること。
    band: Range<usize>,
}

impl Limits {
    /// 行のインクの帯 `band` (高さは [`MIN_HEIGHT`] 以上) から決める。ふつうの字間は 2 画素以上、
    /// 字と棒の間は 4 画素以上、太さは 2 画素以上、長さは 4 画素以上になる。
    fn new(band: Range<usize>) -> Limits {
        let height = band.len();
        let gap = height * 3 / 10;
        Limits {
            gap,
            quiet: gap + 2,
            reach: height * 3 / 5,
            thickness: height / 4,
            length: (height * 2).div_ceil(5)..=height + height * 3 / 10,
            band,
        }
    }

    /// 行の範囲 `rows` (上端と下端) が、棒の太さに収まるか。
    fn thin(&self, rows: (usize, usize)) -> bool {
        rows.1 - rows.0 < self.thickness
    }

    /// 行の範囲 `rows` (上端と下端) が、縁取りの付いた棒 (輪) の太さに収まるか。上限は、棒の太さの
    /// 上限 (行のインクの高さの 1/4 の切り捨て) の 2 倍。縁取りと落ち影は、棒の上下に足される。
    fn flat(&self, rows: (usize, usize)) -> bool {
        rows.1 - rows.0 < 2 * self.thickness
    }

    /// 行の範囲 `rows` の中心 (上端の行の上の縁と、下端の行の下の縁の中央) が、帯 `band` の上下
    /// 1/4 ずつを除いた範囲にあるか。位置を 4 倍して比べる。
    fn centered(rows: (usize, usize), band: &Range<usize>) -> bool {
        let height = band.len();
        let center = 2 * (rows.0 + rows.1 + 1);
        4 * band.start + height <= center && center + height <= 4 * band.end
    }
}

/// 横書きの行の枠と、その左右の窓のインク。
///
/// インクは、枠の中の明暗で、窓 (枠の行の、枠の左右に広げた範囲) の画素を分けたもの ([`Local`])。
/// 行のインクは、枠の中のインクの外接矩形。その上端から下端までの行が、行のインクの帯。
pub(super) struct Row {
    /// 枠 (ページの中に切ったもの)。
    frame: Rect,
    /// 窓の左端の列 (ページの座標)。窓の行は、枠の行。
    left: u32,
    /// ページの幅 (窓の右端がページの縁かを見分ける)。
    page_width: u32,
    local: Local,
    /// 行のインク (窓の座標)。
    own: Rect,
    limits: Limits,
}

impl Row {
    /// 行の端の棒を探す窓で測る。窓は、枠の左右に、字と棒の間 (高さの 60% まで) と棒 (130% まで)
    /// と静かな幅 (60% と 2 画素まで) が入る長さを足す (行のインクの高さは、枠の高さ以下)。窓が
    /// 棒の外側で終わるのは、ページの縁だけ。
    pub(super) fn beside(gray: &Plane, frame: Rect) -> Option<Row> {
        Row::new(gray, frame, |height| {
            height.saturating_mul(3).saturating_add(4)
        })
    }

    /// 語の中の棒と、その先の字を探す窓で測る。窓は、[`Row::beside`] の長さに、棒の先の字間と、
    /// 字 2 つぶんを足す。
    pub(super) fn along(gray: &Plane, frame: Rect) -> Option<Row> {
        Row::new(gray, frame, |height| {
            height.saturating_mul(4).saturating_add(4)
        })
    }

    /// 枠 `frame` の左右に、`reach(枠の高さ)` 列ずつ広げた窓で測る。枠がページの外、枠の中の明暗が
    /// 1 つの明るさだけ、行のインクの高さが [`MIN_HEIGHT`] に満たないときは `None`。
    fn new(gray: &Plane, frame: Rect, reach: impl Fn(u32) -> u32) -> Option<Row> {
        let page = gray.bounds();
        let frame = frame.intersection(&page)?;
        let reach = reach(frame.height);
        let left = frame.x.saturating_sub(reach);
        let right = (frame.right() + u64::from(reach)).min(page.right()) as u32;
        let window = Rect::new(left, frame.y, right - left, frame.height);
        let local = Local::new(gray, frame, window)?;
        let own = ink_bounds(&local.ink, local.local(frame));
        if (own.height as usize) < MIN_HEIGHT {
            return None;
        }
        let limits = Limits::new(own.y as usize..own.bottom() as usize);
        Some(Row {
            frame,
            left,
            page_width: page.width,
            local,
            own,
            limits,
        })
    }

    /// 枠 (ページの中に切ったもの)。
    pub(super) fn frame(&self) -> Rect {
        self.frame
    }

    /// 行のインクの帯 (ページの座標の行)。
    pub(super) fn band(&self) -> Range<u32> {
        self.frame.y + self.own.y..self.frame.y + self.own.y + self.own.height
    }

    /// 延ばした枠の端に足す余白。枠の上下の余白と同じだけ (1 画素以上で、静かな幅より小さく)。
    pub(super) fn margin(&self) -> u32 {
        let spare = (self.frame.height - self.own.height) as usize / 2;
        spare.clamp(1, self.limits.quiet - 1) as u32
    }

    /// 窓の列の範囲 (ページの座標)。
    pub(super) fn columns(&self) -> Range<u32> {
        self.left..self.left + self.local.ink.width as u32
    }

    /// 窓 (ページの座標)。
    fn window(&self) -> Rect {
        Rect::new(
            self.left,
            self.frame.y,
            self.local.ink.width as u32,
            self.frame.height,
        )
    }

    /// ページの列 `xs` と行 `ys` の範囲 (字 1 つのインクの外接矩形) のインクが、図形の印と
    /// 見分けられない形か。中の空いた矩形の輪 ([`is_box`]) と、離れた横の画だけの形 ([`is_bars`])。
    ///
    /// `gray` はページのグレー。インクは、この枠の明暗で分ける ([`Local`])。範囲が空か、ページの
    /// 外に出るとき、明暗を分けられないときは、形を確かめられないので、真。
    pub(super) fn plain(&self, gray: &Plane, xs: Range<u32>, ys: Range<u32>) -> bool {
        if xs.is_empty() || ys.is_empty() {
            return true;
        }
        let area = Rect::new(xs.start, ys.start, xs.end - xs.start, ys.end - ys.start);
        if !gray.bounds().contains(&area) {
            return true;
        }
        Local::new(gray, self.frame, area).is_none_or(|local| {
            let ink = &local.ink;
            let found = ink_bounds(ink, local.local(area));
            if found.is_empty() {
                return true;
            }
            // インクの外接矩形に詰めて見る
            let (x, y) = (found.x as usize, found.y as usize);
            let (width, height) = (found.width as usize, found.height as usize);
            let rows = (y..y + height).flat_map(|y| ink.row(y)[x..x + width].iter().copied());
            let tight = Plane::from_vec(width, height, rows.collect());
            is_box(&tight) || is_bars(&tight)
        })
    }

    /// 行のインクの、`side` の側の端の列 (ページの座標)。
    pub(super) fn edge(&self, side: Side) -> u32 {
        match side {
            Side::Leading => self.left + self.own.x,
            Side::Trailing => self.left + self.own.x + self.own.width - 1,
        }
    }

    /// 窓の列 `x` の、帯の中のインク。インクが無ければ `None`。
    fn column(&self, x: usize) -> Option<Column> {
        column(&self.local.ink, x, &self.limits.band)
    }

    /// ページの列 `x` (窓の中) の、帯の中にインクがあるか。窓の外の列は偽。
    pub(super) fn inked(&self, x: u32) -> bool {
        self.columns().contains(&x) && self.column((x - self.left) as usize).is_some()
    }

    /// 窓の座標の列を、ページの座標にする。
    pub(super) fn page_column(&self, x: usize) -> u32 {
        self.left + x as u32
    }

    /// 行のインクの `side` の側の端から外へ、横棒を探す。
    ///
    /// 次のすべてが成り立つとき、棒を返す。
    ///
    /// - 行のインクの端から、字と棒の間の上限 (行のインクの高さの 60%) までに、インクの列が始まる。
    ///   枠が棒を切っているとき (枠の縁をまたいでインクが続く) は、間は 0。
    /// - そこから続くインクの列をまとめた、帯の中のインクの上端から下端までが、細い横棒に収まる
    ///   (太さが高さの 1/4 以下)。縦の画や、上下に 2 本ある画 (「二」「工」) の列は、収まらない。
    ///   枠が切っていた棒は、枠の中の続き (足しても、この太さに収まる列) も、同じ棒に数える。
    /// - 棒の長さ (枠の中の続きも足す) は、高さの 40% 以上、130% 以下 (「一」「ー」は 1 字ぶんの幅。
    ///   短い点や、長い罫は、当たらない)。
    /// - 棒の上下の位置は、帯の中ほど (棒の上端と下端の中央が、帯の上下 1/4 ずつを除いた範囲に
    ///   ある)。下線や、上の罫は当たらない。
    ///
    /// 縁取りの付いた字の横棒 (インクが、細い面を囲む輪になる) は、太さの決まりを、輪の中の面
    /// (細い横棒と同じ上限) と、輪の全体 (その 2 倍まで) に分けて見る ([`ring`])。長さと上下の位置は、
    /// 輪のインクで、同じ決まり。
    ///
    /// 枠のインクから続く、ふつうの字間までの長さの並びが、細い横棒でないときは、先に、枠が切った
    /// 字の端として、その先を探す。先に棒があれば、その棒を返す (字の端が輪の形でも)。無ければ、
    /// その並びを、枠が切った輪として見る。
    ///
    /// 棒が、行の端の棒か ([`Row::ends`])、語の中の棒か ([`Row::continues`]) は、棒の前後の間の
    /// 広さで決まる。
    ///
    /// 枠の縁が、行の字の端を切っていることがある (濁点の端、小書きの仮名の横の画)。枠のインクから
    /// 続く、枠の外のインクの列が、ふつうの字間 (行のインクの高さの 30%) までの長さで、棒の形に
    /// ならないときは、その列を行のインクの続きとして、そこから間を測り直す (片側につき 1 回だけ)。
    /// その先の棒は、枠の外の棒 (枠の中の続きは数えない)。
    ///
    /// 枠が切った字の横の画 (「ナ」「オ」「サ」の、縦の画の先へ出る横画) は、枠の中の続きを足すと、
    /// 細い横棒の形になることがある。枠の外の列がふつうの字間までの長さで、枠の中の続きが、インクの
    /// 無い列でなく、棒の太さに収まらない列 (字の本体) で終わるときは、同じように、先に字の端として
    /// その先を探す。先に棒があれば、その棒を返す。無ければ、枠が切った棒として返す (棒の字は 1 つの
    /// 字なので、続きは、ふつう、前の字との間で終わる。前の字に触れている棒も、これまでどおり棒)。
    pub(super) fn scan(&self, side: Side) -> Option<Found> {
        let column = |x: usize, rows: &Range<usize>| column(&self.local.ink, x, rows);
        let (first, last) = (self.own.x as usize, self.own.right() as usize - 1);
        match side {
            Side::Leading => scan(side, (0..first).rev(), first..=last, &column, &self.limits),
            Side::Trailing => scan(
                side,
                last + 1..self.local.ink.width,
                (first..=last).rev(),
                &column,
                &self.limits,
            ),
        }
    }

    /// 窓の `side` の側の端が、ページの縁か。
    fn at_page_edge(&self, side: Side) -> bool {
        match side {
            Side::Leading => self.left == 0,
            Side::Trailing => self.columns().end == self.page_width,
        }
    }

    /// 棒 `found` が、行の端の棒か。棒の先に、インクの無い静かな幅があること。静かな幅は、ふつうの
    /// 字間 (行のインクの高さの 30%) より 2 画素広く、行から棒までの間よりも 2 画素広い (棒は、先の
    /// インクより、この行に近い)。棒の先に字が続く行 (検出が行の途中で枠を切った) は、当たらない。
    ///
    /// 静かな幅を見終える前にページが終わるとき (棒がページの縁まで続くときを含む) は、行の端の棒に
    /// 数える。窓が、ページの途中で終わるとき ([`Row::ends_with_bar`] が、窓の中の列から探した棒) は、
    /// 確かめられないので、数えない。
    pub(super) fn ends(&self, found: &Found) -> bool {
        let quiet = self.limits.quiet.max(found.before + 2);
        found.clear >= quiet || (found.next.is_none() && self.at_page_edge(found.side))
    }

    /// 棒 `found` が、語の中の棒のとき、棒の先の、次のインクの列 (ページの座標)。棒の先、字と棒の
    /// 間の上限 (行のインクの高さの 60%) までに、次のインクの列が始まること。
    ///
    /// 棒の先が、行の端の静かな幅 ([`Row::ends`]) と、この上限の両方に当たる棒は、先の字が検出の
    /// 成分に支えられていれば、語の中の棒に数える ([`super::bridges`] が先に見る)。
    pub(super) fn continues(&self, found: &Found) -> Option<u32> {
        found
            .next
            .filter(|_| found.clear <= self.limits.reach)
            .map(|x| self.page_column(x))
    }

    /// 棒 `found` と、その前後の間の列の範囲 (ページの座標)。棒の先は、次のインクの列
    /// ([`Row::continues`] が返した `next`) の手前まで。棒の手前は、棒から内へ続く、インクの無い列
    /// (行の字と棒の間。字と棒の間の上限まで)。枠の中にある棒と、その手前の間も入る。
    pub(super) fn span(&self, found: &Found, next: u32) -> Range<u32> {
        let width = self.local.ink.width;
        // 棒の、内側の端の列から、内へ 1 列
        let inward = |x: usize| match found.side {
            Side::Leading => Some(x + 1).filter(|&x| x < width),
            Side::Trailing => x.checked_sub(1),
        };
        let mut edge = match found.side {
            Side::Leading => found.columns.1,
            Side::Trailing => found.columns.0,
        };
        for _ in 0..self.limits.reach {
            match inward(edge) {
                Some(x) if self.column(x).is_none() => edge = x,
                _ => break,
            }
        }
        match found.side {
            Side::Leading => next + 1..self.page_column(edge) + 1,
            Side::Trailing => self.page_column(edge)..next,
        }
    }

    /// 行のインクの `side` の側の端が横棒 (枠の中にあるもの) で、その先、字と棒の間の上限までに
    /// 次のインクの列が始まるとき、その棒 ([`Row::continues`] が、次のインクの列を返す)。
    ///
    /// 棒は、行のインクの端から内へ続くインクの列。太さ・長さ・上下の位置は、[`Row::scan`] の細い
    /// 横棒と同じ決まり (縁取りの付いた字の輪は、見ない)。枠の縁をまたいでインクが続く行 (間が 0)
    /// は、[`Row::scan`] が見る。
    pub(super) fn inner(&self, side: Side) -> Option<Found> {
        self.inner_within(side, self.limits.reach, *self.limits.length.end())
    }

    /// 行のインクの `side` の側の端の横棒 (枠の中) の隣の字を探すための [`Row::inner`]。
    ///
    /// 棒と低い字だけの行 (「ルー」「コー」) は、行のインクの高さが、字の高さ (その書体の、高い字の
    /// インクの高さ) に届かない。棒の長さの上限と、棒の先の次のインクの列を見る幅を、行のインクの
    /// 高さの 5/3 倍の高さの字に合わせて広げる (隣の字は、高さの比が 3/5 までなら、行と同じ高さと
    /// 見る)。棒の長さと、字と棒の間は、隣の字の高さを測ってから、[`Row::fits`] で確かめる。
    ///
    /// 枠の縁が、隣の字の端を切っている行も見る。行のインクの端から内へ続くインクの列が、枠の縁を
    /// またいで外へ続き、ふつうの字間 (行のインクの高さの 30%) までの長さで、その内側に、インクの
    /// 無い列をはさんで横棒があるとき、その棒を返す。次のインクの列は、切れた字の、内側の端の列
    /// (枠の中)。
    pub(super) fn inner_far(&self, side: Side) -> Option<Found> {
        let taller = Limits::new(0..self.limits.band.len() * 5 / 3);
        let (reach, longest) = (taller.reach, *taller.length.end());
        self.inner_within(side, reach, longest)
            .or_else(|| self.inner_behind(side, reach, longest))
    }

    /// 棒の先の、次のインクの列 (ページの座標)。見た範囲にインクが無ければ `None`。
    pub(super) fn next(&self, found: &Found) -> Option<u32> {
        found.next.map(|x| self.page_column(x))
    }

    /// [`Row::inner_far`] の棒 `found` の長さと、行の範囲 `glyph` にある次の字までの間が、横棒の
    /// 長さの上限と、字と棒の間の上限に収まるか。上限は、行のインクの高さと、字の高さの、大きい方
    /// から決める (棒の長さは 130% まで、間は 60% まで。[`Limits`])。
    ///
    /// どちらの上限も、字の高さ (その書体の、高い字のインクの高さ) に対するもの。ゴシック体 6 書体の
    /// 16〜40 px で、長音符と片仮名の間 (5,112 組) を、その書体の最も高い片仮名の高さで測ると、
    /// 60% を超える組は 2 つ (MS ゴシックの「ート」「ード」)。
    pub(super) fn fits(&self, found: &Found, glyph: &Range<u32>) -> bool {
        let height = (glyph.end - glyph.start) as usize;
        let taller = Limits::new(0..height.max(self.limits.band.len()));
        found.clear <= taller.reach && found.inside <= *taller.length.end()
    }

    /// 行のインクの端から内へ `k` 列めの列 (窓の座標)。行のインクの外へは出ない。
    fn inward(&self, side: Side, k: usize) -> Option<usize> {
        let (first, last) = (self.own.x as usize, self.own.right() as usize - 1);
        match side {
            Side::Leading => Some(first + k).filter(|&x| x <= last),
            Side::Trailing => last.checked_sub(k).filter(|&x| x >= first),
        }
    }

    /// 行のインクの端から外へ `k` 列めの列 (窓の座標)。窓の外は `None`。
    fn outward(&self, side: Side, k: usize) -> Option<usize> {
        let (first, last) = (self.own.x as usize, self.own.right() as usize - 1);
        match side {
            Side::Leading => first.checked_sub(k),
            Side::Trailing => Some(last + k).filter(|&x| x < self.local.ink.width),
        }
    }

    /// 行のインクの端から内へ `skip` 列めの列から、内へ続くインクの列が、横棒か。横棒なら、その
    /// 長さ (列の数) と、インクの上端と下端の行。太さ・長さの下限・上下の位置は、[`Row::scan`] の
    /// 細い横棒と同じ決まり。長さの上限は `longest`。
    fn bar_inward(
        &self,
        side: Side,
        skip: usize,
        longest: usize,
    ) -> Option<(usize, (usize, usize))> {
        let limits = &self.limits;
        let mut rows = self.column(self.inward(side, skip)?)?.rows;
        let mut length = 1;
        while let Some(column) = self
            .inward(side, skip + length)
            .and_then(|x| self.column(x))
        {
            rows = union(rows, column.rows);
            length += 1;
            if length > longest {
                return None;
            }
        }
        let bar = limits.thin(rows)
            && length >= *limits.length.start()
            && Limits::centered(rows, &limits.band);
        bar.then_some((length, rows))
    }

    /// [`Row::inner`] の本体。棒の長さは `longest` まで。棒の先の、次のインクの列を、`reach` 列
    /// まで見る。
    fn inner_within(&self, side: Side, reach: usize, longest: usize) -> Option<Found> {
        let (length, rows) = self.bar_inward(side, 0, longest)?;
        // 縁をまたいで続くインクは、枠が切った棒か字 ([`Row::scan`] が見る)
        let touching = self
            .outward(side, 1)
            .is_some_and(|x| self.column(x).is_some());
        if touching {
            return None;
        }
        // 棒の先の、字と棒の間の上限までに始まるインクの列と、そこまでの間の列の数
        let (next, clear) = (2..=reach + 1)
            .filter_map(|k| Some((self.outward(side, k)?, k - 1)))
            .find(|&(x, _)| self.column(x).is_some())?;
        let (edge, innermost) = (self.inward(side, 0)?, self.inward(side, length - 1)?);
        Some(Found {
            side,
            columns: (edge.min(innermost), edge.max(innermost)),
            outer: edge,
            inside: length,
            rows,
            before: 0,
            clear,
            next: Some(next),
        })
    }

    /// 枠の縁が、棒の先の字の端を切っている行の、枠の中の棒 ([`Row::inner_far`])。
    fn inner_behind(&self, side: Side, reach: usize, longest: usize) -> Option<Found> {
        // 行のインクの端のインクが、枠の縁をまたいで外へ続く
        self.column(self.outward(side, 1)?)?;
        // 端から内へ続くインクの列 (切れた字の端)。ふつうの字間までの長さ
        let cut = (0..=self.limits.gap).find(|&k| {
            self.inward(side, k)
                .is_none_or(|x| self.column(x).is_none())
        })?;
        // その内側の、インクの無い列 (字と棒の間)
        let clear = (0..=reach)
            .find(|&k| {
                self.inward(side, cut + k)
                    .is_none_or(|x| self.column(x).is_some())
            })
            .filter(|&k| k > 0)?;
        let (length, rows) = self.bar_inward(side, cut + clear, longest)?;
        let edge = self.inward(side, cut + clear)?;
        let innermost = self.inward(side, cut + clear + length - 1)?;
        Some(Found {
            side,
            columns: (edge.min(innermost), edge.max(innermost)),
            outer: edge,
            inside: length,
            rows,
            before: 0,
            clear,
            next: self.inward(side, cut - 1),
        })
    }

    /// ページの列 `from` (帯の中にインクの無い列) から `side` の向きに、字と棒の間の上限までに
    /// 始まる横棒で、行の端の棒 ([`Row::ends`]) があるか。間は、`from` の列から数える。`from` が
    /// 窓の外なら偽。棒か、その先の静かな幅が、窓 (ページの途中で終わるもの) に収まらないときも偽。
    pub(super) fn ends_with_bar(&self, from: u32, side: Side) -> bool {
        let columns = self.columns();
        if !columns.contains(&from) || self.inked(from) {
            return false;
        }
        let from = (from - self.left) as usize;
        let column = |x: usize, rows: &Range<usize>| column(&self.local.ink, x, rows);
        let none = std::iter::empty();
        let found = match side {
            Side::Leading => scan(side, (0..=from).rev(), none, &column, &self.limits),
            Side::Trailing => scan(
                side,
                from..self.local.ink.width,
                none,
                &column,
                &self.limits,
            ),
        };
        found.is_some_and(|bar| self.ends(&bar))
    }

    /// 棒 `found` のインクの外接矩形 (ページの座標。枠の中の続きを含む)。
    pub(super) fn bar(&self, found: &Found) -> Rect {
        self.to_page(
            found.columns.0..found.columns.1 + 1,
            found.rows.0..found.rows.1 + 1,
        )
    }

    /// 窓の座標の列と行の範囲を、ページの座標の矩形にする。
    fn to_page(&self, xs: Range<usize>, ys: Range<usize>) -> Rect {
        Rect::new(
            self.left + xs.start as u32,
            self.frame.y + ys.start as u32,
            (xs.end - xs.start) as u32,
            (ys.end - ys.start) as u32,
        )
    }

    /// ページの列 `start` (帯の中にインクのある列) から、`side` の向きに続くインクの列の範囲
    /// (ページの座標)。窓の端で切り詰める。
    pub(super) fn run(&self, start: u32, side: Side) -> Range<u32> {
        let columns = self.columns();
        match side {
            Side::Trailing => {
                let mut end = start + 1;
                while end < columns.end && self.inked(end) {
                    end += 1;
                }
                start..end
            }
            Side::Leading => {
                let mut first = start;
                while first > columns.start && self.inked(first - 1) {
                    first -= 1;
                }
                first..start + 1
            }
        }
    }

    /// ページの列の範囲 `xs` にある字の、インクの上端から下端までの行 (ページの座標)。`gray` は
    /// ページのグレー。
    ///
    /// 枠の行の外まで続く字 (行の字より高い字) も測れるように、帯の上下に、帯の高さの半分ずつ広げた
    /// 行の範囲を、この枠の明暗で分けて見る ([`Local`])。範囲がページの外に出るとき、インクが無い
    /// とき、インクが、広げた範囲の上端か下端の行 (ページの縁を除く) に届くとき (帯の 1.5 倍より
    /// 高い画) は `None`。
    pub(super) fn glyph(&self, gray: &Plane, xs: Range<u32>) -> Option<Range<u32>> {
        let page = gray.bounds();
        if xs.is_empty() || u64::from(xs.end) > page.right() {
            return None;
        }
        let band = self.band();
        let spare = (band.end - band.start).div_ceil(2);
        let top = band.start.saturating_sub(spare);
        let bottom = (u64::from(band.end + spare)).min(page.bottom()) as u32;
        let window = Rect::new(xs.start, top, xs.end - xs.start, bottom - top);
        let local = Local::new(gray, self.frame, window)?;
        let found = ink_bounds(&local.ink, local.local(window));
        let cut = (found.y == 0 && top > 0)
            || (found.bottom() == u64::from(window.height) && u64::from(bottom) < page.bottom());
        (!found.is_empty() && !cut).then(|| top + found.y..top + found.y + found.height)
    }

    /// ページの列の範囲 `xs` にインクのある字の、インクの外接矩形 (列の範囲と、行の範囲。ページの
    /// 座標)。`gray` はページのグレー。
    ///
    /// [`Row::glyph`] と同じ行の範囲 (帯の上下に、帯の高さの半分ずつ広げたもの) を、この枠の明暗で
    /// 分けて見る。`xs` の列のインクの外接矩形から始めて、矩形の左右の隣の列に、矩形の行の中の
    /// インクがあれば、その列へ、上下の隣の行に、矩形の列の中のインクがあれば、その行へ、矩形を
    /// 広げる (広がらなくなるまで)。帯の中では離れて見える画 (行の字より高い「□」の、左右の縦の
    /// 画) も、帯の外でつながっていれば、1 つの字になる。左右は、`xs` の両側に、帯の高さの 2 倍
    /// まで見る。
    ///
    /// 範囲がページの外に出るとき、インクが無いとき、矩形が、見る範囲の上端か下端の行 (帯の 1.5 倍
    /// より高い画) か、左端か右端の列 (ページの縁を除く) に届くときは `None`。
    pub(super) fn whole(&self, gray: &Plane, xs: Range<u32>) -> Option<(Range<u32>, Range<u32>)> {
        let page = gray.bounds();
        if xs.is_empty() || u64::from(xs.end) > page.right() {
            return None;
        }
        let band = self.band();
        let height = band.end - band.start;
        let spare = height.div_ceil(2);
        let top = band.start.saturating_sub(spare);
        let bottom = (u64::from(band.end + spare)).min(page.bottom()) as u32;
        let left = xs.start.saturating_sub(2 * height);
        let right = (u64::from(xs.end) + u64::from(2 * height)).min(page.right()) as u32;
        let window = Rect::new(left, top, right - left, bottom - top);
        let local = Local::new(gray, self.frame, window)?;
        let ink = &local.ink;
        // 以下は、窓の座標
        let columns = Rect::new(xs.start - left, 0, xs.end - xs.start, window.height);
        let start = ink_bounds(ink, columns);
        if start.is_empty() {
            return None;
        }
        let (mut x0, mut x1) = (start.x as usize, start.right() as usize);
        let (mut y0, mut y1) = (start.y as usize, start.bottom() as usize);
        let inked = |x: usize, y: usize| ink.at(x, y) == 0;
        loop {
            if x0 > 0 && (y0..y1).any(|y| inked(x0 - 1, y)) {
                x0 -= 1;
            } else if x1 < ink.width && (y0..y1).any(|y| inked(x1, y)) {
                x1 += 1;
            } else if y0 > 0 && (x0..x1).any(|x| inked(x, y0 - 1)) {
                y0 -= 1;
            } else if y1 < ink.height && (x0..x1).any(|x| inked(x, y1)) {
                y1 += 1;
            } else {
                break;
            }
        }
        // 見る範囲の端に届く字は、測りきれない
        let cut = (y0 == 0 && top > 0)
            || (y1 == ink.height && u64::from(bottom) < page.bottom())
            || (x0 == 0 && left > 0)
            || (x1 == ink.width && u64::from(right) < page.right());
        (!cut).then(|| {
            (
                left + x0 as u32..left + x1 as u32,
                top + y0 as u32..top + y1 as u32,
            )
        })
    }

    /// ページの列の範囲 `xs` (窓の中) に、行を区切る縦の画 (罫線、面の境) があるか。
    ///
    /// 帯の中にインクが無く、インクのある列に隣り合わない列 (字の縁のにじみの外) のうち、帯の高さの
    /// 半分以上の行で、地でない画素 ([`Local::marked`]) が並ぶ列があれば真。
    pub(super) fn crossed(&self, xs: Range<u32>) -> bool {
        let columns = self.columns();
        let band = &self.limits.band;
        xs.filter(|x| columns.contains(x)).any(|x| {
            let near_ink = self.inked(x) || (x > 0 && self.inked(x - 1)) || self.inked(x + 1);
            let column = (x - self.left) as usize;
            let marked = band
                .clone()
                .filter(|&y| self.local.marked.at(column, y) == 0)
                .count();
            !near_ink && 2 * marked >= band.len()
        })
    }

    /// 枠 `other` (ページの座標) の中の、地でない画素 ([`Local::marked`]) が、どれも、棒のインク
    /// `bar` とその縁 (まわりの 1 画素) にあり、`other` が、棒の列の半分より多くを囲むか。
    ///
    /// 検出が棒だけに出した枠を見分ける。枠が窓に収まらないときは、中を確かめられないので偽。
    ///
    /// `beside` が、棒のある側 (行の端の棒) のときは、次の画素も、数えない。語の中の棒 (`None`。
    /// まとめた行は読みで確かめない) では、数えない画素は、棒とその縁だけ。
    ///
    /// - 行の枠の中の列のうち、棒の内側の端の左右、ふつうの字間 (行のインクの高さの 30%) までの
    ///   列にある画素。検出が棒に出した枠は、行の枠の端に重なって、棒の隣の字の縁を囲むことがある
    ///   (縁取りの付いた字では、字の縁取りと影が、棒の輪につながり、輪の端の列の上下にも重なる)。
    ///   それより内側の画素 (別の字) も囲む枠は、棒だけの枠ではない。
    /// - 棒の飾り (縁取りと落ち影)。棒とその縁に、8 近傍でつながる、地でないがインクでもない画素
    ///   ([`Row::decoration`])。字の塗りがインクになる描き方 (明るい塗りに暗い縁取り) では、棒の
    ///   まわりの縁取りと影が、縁の 1 画素より広い。棒から離れた画と、棒のほかのインク (別の字の
    ///   塗り) は、つながらない。
    pub(super) fn holds_only(&self, bar: Rect, other: Rect, beside: Option<Side>) -> bool {
        if !self.window().contains(&other) {
            return false;
        }
        let enclosed = other
            .intersection(&bar)
            .is_some_and(|shared| 2 * shared.width > bar.width);
        if !enclosed {
            return false;
        }
        let inside = |x: u32, y: u32| around(bar, x, y);
        let marked = |x: u32, y: u32| self.local.marked_at(x as usize, y as usize);
        // 棒の隣の字の縁 (行の枠の中の、棒の内側の端の左右、ふつうの字間までの列)
        let gap = self.limits.gap as u64;
        let neighbor = |x: u32| {
            let x = u64::from(x);
            let own = u64::from(self.frame.x) <= x && x < self.frame.right();
            // 棒の内側の端 (棒の列と、隣の字の列の境)
            let inner = match beside {
                Some(Side::Leading) => bar.right(),
                Some(Side::Trailing) => u64::from(bar.x),
                None => return false,
            };
            own && inner <= x + gap && x < inner + gap
        };
        // 棒とその縁、棒の隣の字の縁のほかにある、地でない画素。インクの画素は、棒の飾りではない
        let pixels = || {
            (other.y..other.y + other.height)
                .flat_map(|y| (other.x..other.x + other.width).map(move |x| (x, y)))
        };
        let rest = |&(x, y): &(u32, u32)| marked(x, y) && !inside(x, y) && !neighbor(x);
        let mut faint = false;
        for (x, y) in pixels().filter(rest) {
            if beside.is_none() || self.ink_at(x, y) {
                return false;
            }
            faint = true;
        }
        if !faint {
            return true;
        }
        let decoration = self.decoration(bar, other);
        pixels()
            .zip(&decoration)
            .all(|(pixel, &attached)| attached || !rest(&pixel))
    }

    /// ページの画素 `(x, y)` (窓の中) が、インクか。
    fn ink_at(&self, x: u32, y: u32) -> bool {
        let (column, row) = ((x - self.left) as usize, (y - self.frame.y) as usize);
        self.local.ink.at(column, row) == 0
    }

    /// 枠 `other` (窓の中) の画素ごとの、棒 `bar` の飾りか (行ごとに、左から)。
    ///
    /// 棒の飾りは、棒とその縁 (まわりの 1 画素) と、そこから、地でないがインクでもない画素
    /// ([`Local::marked`] で、[`Local::ink`] でない画素) を、`other` の中で 8 近傍にたどって届く
    /// 画素。字の塗りがインクになる描き方の、縁取りと落ち影に当たる。インクの画素 (別の字の塗り) は
    /// たどらないので、縁取りがつながった隣の字の塗りには、届かない。
    fn decoration(&self, bar: Rect, other: Rect) -> Vec<bool> {
        let width = other.width as usize;
        let at = |x: u32, y: u32| (y - other.y) as usize * width + (x - other.x) as usize;
        let faint =
            |x: u32, y: u32| self.local.marked_at(x as usize, y as usize) && !self.ink_at(x, y);
        let mut reached: Vec<(u32, u32)> = (other.y..other.y + other.height)
            .flat_map(|y| (other.x..other.x + other.width).map(move |x| (x, y)))
            .filter(|&(x, y)| around(bar, x, y))
            .collect();
        let mut decoration = vec![false; width * other.height as usize];
        for &(x, y) in &reached {
            decoration[at(x, y)] = true;
        }
        while let Some((x, y)) = reached.pop() {
            let xs = x.max(other.x + 1) - 1..(x + 2).min(other.x + other.width);
            let ys = y.max(other.y + 1) - 1..(y + 2).min(other.y + other.height);
            for (nx, ny) in ys.flat_map(|ny| xs.clone().map(move |nx| (nx, ny))) {
                if !decoration[at(nx, ny)] && faint(nx, ny) {
                    decoration[at(nx, ny)] = true;
                    reached.push((nx, ny));
                }
            }
        }
        decoration
    }
}

/// インクの面 `ink` (字 1 つのインクの外接矩形。0 がインク) が、中の空いた矩形の輪か。
///
/// 図形の「□」と、片仮名の「ロ」は、画素でも読みでも見分けられない。四辺のそれぞれで、外から、
/// 短い辺の 1/4 までの帯にインクのある位置が、辺の長さの 15/16 以上あり (円や、角の大きく丸い形は、
/// 角で届かない)、帯より内側に、インクが無いこと。
fn is_box(ink: &Plane) -> bool {
    let (width, height) = (ink.width, ink.height);
    let band = width.min(height) / 4;
    if band == 0 {
        return false;
    }
    let inked = |x: usize, y: usize| ink.at(x, y) == 0;
    let closed = |length: usize, hit: &dyn Fn(usize) -> bool| {
        16 * (0..length).filter(|&k| hit(k)).count() >= 15 * length
    };
    closed(width, &|x| (0..band).any(|y| inked(x, y)))
        && closed(width, &|x| (height - band..height).any(|y| inked(x, y)))
        && closed(height, &|y| (0..band).any(|x| inked(x, y)))
        && closed(height, &|y| (width - band..width).any(|x| inked(x, y)))
        && (band..height - band).all(|y| (band..width - band).all(|x| !inked(x, y)))
}

/// インクの面 `ink` (字 1 つのインクの外接矩形。0 がインク) が、離れた横の画 2 本か 3 本だけの形か。
///
/// 図形の「≡」「=」と、片仮名の「ニ」は、画素でも読みでも見分けにくい。インクのある行の並び
/// (並びの間に、インクの無い行がある) が 2 つか 3 つで、どの並びも、横に長く (幅が太さの 2 倍
/// 以上)、まっすぐな画 (並びのインクの外接矩形の 7/8 以上がインク。斜めの画や、縦の画の付いた
/// 画は、当たらない) であること。
fn is_bars(ink: &Plane) -> bool {
    let (width, height) = (ink.width, ink.height);
    let inked = |x: usize, y: usize| ink.at(x, y) == 0;
    // インクのある行の並び
    let mut runs: Vec<Range<usize>> = Vec::new();
    for y in (0..height).filter(|&y| (0..width).any(|x| inked(x, y))) {
        match runs.last_mut() {
            Some(run) if run.end == y => run.end = y + 1,
            _ => runs.push(y..y + 1),
        }
    }
    let stroke = |rows: &Range<usize>| {
        let column = |x: &usize| rows.clone().any(|y| inked(*x, y));
        let (Some(first), Some(last)) = ((0..width).find(column), (0..width).rfind(column)) else {
            return false;
        };
        let (length, thickness) = (last - first + 1, rows.len());
        let filled: usize = rows
            .clone()
            .map(|y| (first..=last).filter(|&x| inked(x, y)).count())
            .sum();
        length >= 2 * thickness && 8 * filled >= 7 * length * thickness
    };
    (2..=3).contains(&runs.len()) && runs.iter().all(stroke)
}

/// 画素 `(x, y)` が、矩形 `bar` か、その縁 (まわりの 1 画素。ページの縁では、ページの中だけ) に
/// あるか。
fn around(bar: Rect, x: u32, y: u32) -> bool {
    let (x, y) = (u64::from(x), u64::from(y));
    x + 1 >= u64::from(bar.x) && x <= bar.right() && y + 1 >= u64::from(bar.y) && y <= bar.bottom()
}

/// 端の横棒まで延ばした行の枠。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stretch {
    /// 延ばした枠 (上下は、延ばす前の枠のまま)。
    pub frame: Rect,
    /// 延ばした側と、その側の横棒を、延ばす前の枠が切っていたか (棒の一部が、延ばす前の枠の中に
    /// ある)。
    pub ends: Bars,
}

/// 行の端の横棒 1 本と、その棒まで延ばしたときの枠の端。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct End {
    /// 棒のある側。
    pub side: Side,
    /// 延ばした枠の、この側の端の列 (ページの座標。先頭の側は左端、行末の側は右端の次の列)。
    edge: u32,
    /// 棒が、延ばす前の枠の外にあったか、枠が切っていたか。
    pub bar: Bar,
    /// 棒のインクの外接矩形 (ページの座標。枠の中の続きを含む)。
    pub ink: Rect,
    /// 延ばした枠が新しく囲む範囲 (棒と、棒の外側に足す余白と、棒と枠の間。高さは枠の高さ)。
    pub added: Rect,
    /// 枠が切っていた棒の、枠の中の続き (棒の太さの範囲)。枠の外の棒では `None`。
    pub held: Option<Rect>,
}

/// 横書きの行の枠の、左右の端の横棒。
///
/// 行のインク (枠の中の明暗で分けたインクの、枠の中の外接矩形) の左右に、[`Row::scan`] の棒で、
/// 行の端の棒 ([`Row::ends`]) を探す。左右は別々に決める。
///
/// 延ばした枠の端は、棒の外側に、枠の上下の余白と同じだけ (1 画素以上で、静かな幅より小さく。
/// ページの縁までで切り詰める) 足した所。
pub(super) struct Ends {
    row: Row,
    /// 行の先頭 (左) の棒。
    pub leading: Option<End>,
    /// 行末 (右) の棒。
    pub trailing: Option<End>,
}

impl Ends {
    /// 横書きの行の枠 `frame` の左右の、行の端の横棒を探す。どちらの側にも無ければ `None`。行の
    /// インクの高さが [`MIN_HEIGHT`] に満たない行と、枠の中の明暗が 1 つの明るさだけの枠も `None`。
    pub(super) fn find(gray: &Plane, frame: Rect) -> Option<Ends> {
        let row = Row::beside(gray, frame)?;
        let (frame, left) = (row.frame, row.left);
        let margin = row.margin() as usize;
        let (first, last) = (row.own.x as usize, row.own.right() as usize - 1);
        let width = row.local.ink.width;
        // 枠の列の範囲 (窓の座標)。枠の外で見つかる棒は、この外にある
        let inner = (frame.x - left) as usize..(frame.x - left + frame.width) as usize;
        let quiet = |side: Side| {
            row.scan(side)
                .filter(|bar| row.ends(bar))
                .map(|bar| (row.bar(&bar), bar))
        };
        let rows = 0..frame.height as usize;
        let bar_of = |inside: usize| {
            if inside > 0 { Bar::Cut } else { Bar::Outside }
        };
        // 左は、行のインクの左端から左へ。右は、右端から右へ。延ばした枠の端は、棒の外側に余白を
        // 足した列 (窓の端までで切り詰める。窓が棒の外側で終わるのは、ページの縁だけ)
        let leading = quiet(Side::Leading).map(|(ink, bar)| {
            let start = bar.outer.saturating_sub(margin);
            let thickness = bar.rows.0..bar.rows.1 + 1;
            End {
                side: Side::Leading,
                edge: left + start as u32,
                bar: bar_of(bar.inside),
                ink,
                added: row.to_page(start..inner.start, rows.clone()),
                held: (bar.inside > 0).then(|| row.to_page(first..first + bar.inside, thickness)),
            }
        });
        let trailing = quiet(Side::Trailing).map(|(ink, bar)| {
            let end = (bar.outer + 1 + margin).min(width);
            let thickness = bar.rows.0..bar.rows.1 + 1;
            End {
                side: Side::Trailing,
                edge: left + end as u32,
                bar: bar_of(bar.inside),
                ink,
                added: row.to_page(inner.end..end, rows.clone()),
                held: (bar.inside > 0)
                    .then(|| row.to_page(last + 1 - bar.inside..last + 1, thickness)),
            }
        });
        (leading.is_some() || trailing.is_some()).then_some(Ends {
            row,
            leading,
            trailing,
        })
    }

    /// 選んだ側 (`leading` と `trailing`。その側に棒があること) の棒まで延ばした枠。どちらも
    /// 選ばなければ `None`。
    pub(super) fn stretch(&self, leading: bool, trailing: bool) -> Option<Stretch> {
        let leading = self.leading.as_ref().filter(|_| leading);
        let trailing = self.trailing.as_ref().filter(|_| trailing);
        if leading.is_none() && trailing.is_none() {
            return None;
        }
        let mut frame = self.row.frame;
        if let Some(end) = leading {
            frame.width += frame.x - end.edge;
            frame.x = end.edge;
        }
        if let Some(end) = trailing {
            frame.width = end.edge - frame.x;
        }
        Some(Stretch {
            frame,
            ends: Bars {
                leading: leading.map(|end| end.bar),
                trailing: trailing.map(|end| end.bar),
            },
        })
    }

    /// 枠 `other` (ページの座標) が、棒 `end` だけを囲む枠か ([`Row::holds_only`]。行の枠の端に
    /// 重なって、棒の隣の字の縁も囲む枠と、棒の縁取りと落ち影も囲む枠を含む)。
    pub(super) fn holds_only(&self, end: &End, other: Rect) -> bool {
        self.row.holds_only(end.ink, other, Some(end.side))
    }
}

/// 横書きの行の枠 `frame` の左右に、行の端の横棒があれば、その棒まで延ばした枠を返す ([`Ends`])。
///
/// 延ばした枠が新しく囲む範囲が、ほかの行の枠 (`taken` が真を返す矩形) に重なる側は、延ばさない。
/// 枠が切っていた棒は、枠の中の続き (棒の太さの範囲) も、ほかの行の枠に重ならないこと。
#[cfg(test)]
fn find(gray: &Plane, frame: Rect, taken: impl Fn(Rect) -> bool) -> Option<Stretch> {
    let ends = Ends::find(gray, frame)?;
    let free = |end: &Option<End>| {
        end.as_ref()
            .is_some_and(|end| !taken(end.added) && !end.held.is_some_and(&taken))
    };
    ends.stretch(free(&ends.leading), free(&ends.trailing))
}

/// 棒のインクの矩形 `bar` の上下の中心が、行のインクの帯 `band` (行の範囲) の上下 1/4 ずつを除いた
/// 範囲にあるか ([`Row::scan`] の、棒の上下の位置と同じ決まり)。
pub(super) fn centered(bar: Rect, band: &Range<u32>) -> bool {
    let rows = (bar.y as usize, (bar.y + bar.height) as usize - 1);
    Limits::centered(rows, &(band.start as usize..band.end as usize))
}

/// 列の、帯の中のインク。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Column {
    /// インクの上端と下端の行。
    rows: (usize, usize),
    /// インクの上端と下端の間にある、インクの無い行の、上端と下端。無ければ `None`。縁取りの
    /// 付いた字では、縁取りのインクに囲まれた、字の塗りの面。
    hole: Option<(usize, usize)>,
    /// インクの無い行の並びが、インクをはさんで 2 つ以上あるか (横の画が 3 本以上重なる列)。
    split: bool,
}

impl Column {
    /// 行の範囲 `rows` (上端と下端) の全部が、インクか。
    fn covers(&self, rows: (usize, usize)) -> bool {
        let clear = self
            .hole
            .is_none_or(|hole| hole.1 < rows.0 || rows.1 < hole.0);
        self.rows.0 <= rows.0 && rows.1 <= self.rows.1 && clear
    }

    /// インクの無い行の並びが 1 つだけのとき、その上端と下端 (輪の中の面)。
    fn single_hole(&self) -> Option<(usize, usize)> {
        self.hole.filter(|_| !self.split)
    }
}

/// 2 つの行の範囲 (上端と下端) を合わせた範囲。
fn union(a: (usize, usize), b: (usize, usize)) -> (usize, usize) {
    (a.0.min(b.0), a.1.max(b.1))
}

/// 列 `x` の、行の範囲 `rows` の中のインク。インクが無ければ `None`。
fn column(ink: &Plane, x: usize, rows: &Range<usize>) -> Option<Column> {
    let inked = |y: usize| ink.at(x, y) == 0;
    let top = rows.clone().find(|&y| inked(y))?;
    let bottom = rows.clone().rev().find(|&y| inked(y)).unwrap_or(top);
    let mut hole: Option<(usize, usize)> = None;
    let mut runs = 0;
    let mut open = false;
    for y in top..=bottom {
        if inked(y) {
            open = false;
            continue;
        }
        runs += usize::from(!open);
        open = true;
        hole = Some(hole.map_or((y, y), |(first, _)| (first, y)));
    }
    Some(Column {
        rows: (top, bottom),
        hole,
        split: runs > 1,
    })
}

/// 続くインクの列に見つけた横棒 (窓の座標)。
struct Shape {
    /// 棒のインクの、内側の端の列 (枠の中の続きを含む)。
    inner: usize,
    /// 棒の、枠のインクの中にある長さ (列の数)。
    inside: usize,
    /// 棒のインク (枠の中の続きを含む) の、上端と下端の行。
    rows: (usize, usize),
}

/// 行のインクの端から外へ並ぶ列 `outward` (`side` の向き) を見て、横棒を探す ([`Row::scan`])。
/// `inward` は、行のインクの端から内へ並ぶ列 (枠が棒を切っていたときに、棒の続きをたどる)。`ink` は、
/// 列の、行の範囲の中のインク。
fn scan(
    side: Side,
    outward: impl Iterator<Item = usize> + Clone,
    inward: impl Iterator<Item = usize> + Clone,
    ink: &impl Fn(usize, &Range<usize>) -> Option<Column>,
    limits: &Limits,
) -> Option<Found> {
    search(side, outward, inward, ink, limits, 0, false)
}

/// [`scan`] の本体。`blank` は、ここまでに数えた、棒までの間の列の数。`skipped` は、枠が切った字の
/// 端を、もう読み飛ばしたか (読み飛ばすのは、片側につき 1 回だけ)。
fn search(
    side: Side,
    mut outward: impl Iterator<Item = usize> + Clone,
    inward: impl Iterator<Item = usize> + Clone,
    ink: &impl Fn(usize, &Range<usize>) -> Option<Column>,
    limits: &Limits,
    mut blank: usize,
    skipped: bool,
) -> Option<Found> {
    // 列の、帯の中のインク
    let column = &|x: usize| ink(x, &limits.band);
    // 棒までの間
    let first = loop {
        let x = outward.next()?;
        match column(x) {
            Some(column) => break (x, column),
            None => blank += 1,
        }
        if blank > limits.reach {
            return None;
        }
    };
    // 枠のインクから続く列か (枠の縁をまたいでインクが続く)
    let touching = blank == 0;
    // 続くインクの列 (行のインクに近い側から)。数の上限は、棒の長さの上限に、輪のふたに重なる字の
    // 端 (ふつうの字間まで) を足したもの。それより長い並びは、棒でも、字の端でもない
    let longest = *limits.length.end() + limits.gap;
    let mut run: Vec<(usize, Column)> = Vec::with_capacity(longest + 1);
    run.push(first);
    let mut ended = false;
    for x in outward.by_ref() {
        let Some(column) = column(x) else {
            ended = true;
            break;
        };
        run.push((x, column));
        if run.len() > longest {
            return None;
        }
    }
    let (near, outer, length) = (first.0, run[run.len() - 1].0, run.len());
    let rows = run
        .iter()
        .fold(first.1.rows, |rows, (_, column)| union(rows, column.rows));
    // 細い横棒。枠が棒を切っていたら、枠の中の続き (足しても、棒の太さに収まる列) も棒に数える。
    // `attached` は、続きが、インクの無い列でなく、棒の太さに収まらない列 (字の本体) で終わったか
    let mut inside = 0;
    let mut whole = rows;
    let mut innermost = near;
    let mut attached = false;
    if touching && limits.thin(rows) {
        for x in inward.clone() {
            let Some(column) = column(x) else {
                break;
            };
            let grown = union(whole, column.rows);
            if !limits.thin(grown) {
                attached = true;
                break;
            }
            whole = grown;
            inside += 1;
            innermost = x;
            if length + inside > *limits.length.end() {
                return None;
            }
        }
    }
    let bar = limits.thin(whole)
        && limits.length.contains(&(length + inside))
        && Limits::centered(whole, &limits.band);
    let shape = if bar {
        // 枠の外の列がふつうの字間までで、枠の中の続きが字の本体につながる棒は、枠が切った字の
        // 横の画 (「ナ」「オ」の横画の端) かもしれない。先に、字の端として、その先を探す。先に棒が
        // あれば、その棒 (この画は、字の端)。無ければ、枠が切った棒
        let stub = attached && !skipped && ended && length <= limits.gap;
        let beyond = stub
            .then(|| search(side, outward.clone(), inward.clone(), ink, limits, 1, true))
            .flatten();
        if beyond.is_some() {
            return beyond;
        }
        Shape {
            inner: innermost,
            inside,
            rows: whole,
        }
    } else {
        // 枠の縁が切った字の端 (枠のインクにつながる、枠の外の、ふつうの字間までの長さの列)。行の
        // インクの続きとして、その先の字間と棒を探す。その先に棒があれば、その棒
        let stub = touching && !skipped && ended && length <= limits.gap && {
            let edge = inward.clone().next().and_then(column);
            edge.is_some_and(|edge| rows.0 <= edge.rows.1 + 1 && edge.rows.0 <= rows.1 + 1)
        };
        let beyond = stub
            .then(|| search(side, outward.clone(), inward.clone(), ink, limits, 1, true))
            .flatten();
        if beyond.is_some() {
            return beyond;
        }
        // 縁取りの付いた字の横棒 (輪)
        ring(&run, touching, inward, ink, limits)?
    };
    // 棒の先に続く、インクの無い列の数と、次のインクの列。行の端の静かな幅 (字と棒の間の
    // 上限より 2 画素広い幅まで) を超える所まで見る。棒が、見る列の終わりまで続くときは 0
    let mut next = None;
    let mut clear = 0;
    if ended {
        clear = 1;
        for x in outward.by_ref() {
            if column(x).is_some() {
                next = Some(x);
                break;
            }
            clear += 1;
            if clear > limits.reach + 2 {
                break;
            }
        }
    }
    Some(Found {
        side,
        columns: (shape.inner.min(outer), shape.inner.max(outer)),
        outer,
        inside: shape.inside,
        rows: shape.rows,
        before: blank,
        clear,
        next,
    })
}

/// 縁取りの付いた字の横棒を、続くインクの列 `run` (行のインクに近い側から外へ) に探す
/// ([`search`] が、細い横棒に収まらなかった並びに使う)。`ink` は、列の、行の範囲の中のインク。
///
/// 縁取りの付いた字では、インクは縁取りと落ち影で、字の塗りは、インクに囲まれた面になる。横棒の
/// 字は、外側のふた・中が空の列の並び・内側のふたの輪になる。列を、外側から内へ見る。枠のインク
/// から続く並び (`touching`) は、枠の外の列の次に、枠の中の列 `inward` を見る。次のすべてが成り
/// 立つとき、棒を返す。
///
/// - 外側に、ふた (中の詰まった列) がある。中が空の列のすぐ外の列は、面の行の全部がインク (面が、
///   外へ開いていない)。上下に並ぶ 2 本の画 (「=」「二」) には、ふたが無い。
/// - ふたの内側に、中が空の列 (インクの無い行の並びが 1 つの列) が続く。面は、隣の列の面と上下に
///   重なり (同じ 1 つの面)、合わせた範囲が、細い横棒の太さに収まる。面は横長 (列の数が、面の
///   太さの 3 倍以上。小さい「0」「o」の中は、当たらない)。
/// - 輪のインクの上端から下端まで (外側のふたと、中が空の列) が、輪の太さの上限
///   ([`Limits::flat`]) に収まる。
/// - 内側にも、ふた (面の行の全部がインクの列) がある。字の横の画は、塗りが字の本体の塗りに
///   つながるので、ふたが無い (面が、細い横棒より広がるか、輪の行のインクが途切れる)。
///   - 隣の字の縁取りが、ふたの手前の列の上下にあってよい (縁取りは、字間を埋める)。その列は、
///     輪の行の中だけを見る。ふつうの字間までの数。
///   - 枠のインクから離れた輪は、ふたも、輪の行に収まる、中の詰まった列で、ふたの続きで並びが
///     終わる。
///   - 枠のインクから続く並びでは、ふたが、行の字の縁取りに重なっていてよい (輪の行より高い列)。
///     枠の縁から、棒の内側の端までの列 (行の字の端) は、ふつうの字間まで。
/// - 長さ (ふたを含む。枠の中の続きも足す) と、上下の位置 (輪のインクの上端と下端) は、細い横棒と
///   同じ決まり。
fn ring(
    run: &[(usize, Column)],
    touching: bool,
    inward: impl Iterator<Item = usize>,
    ink: &impl Fn(usize, &Range<usize>) -> Option<Column>,
    limits: &Limits,
) -> Option<Shape> {
    // 列を、外側から内へ。枠の外の列は、もう測ってある
    let known = run.iter().rev().map(|&(x, column)| (x, Some(column)));
    let unknown = inward.filter(|_| touching).map(|x| (x, None));
    let mut columns = known.chain(unknown).enumerate().peekable();
    // 帯の全体で見た列
    let whole = |(x, known): (usize, Option<Column>)| known.or_else(|| ink(x, &limits.band));
    // 外側のふた。`outer` は、中が空の列のすぐ外の列
    let mut rows: Option<(usize, usize)> = None;
    let mut outer = None;
    while let Some(&(_, at)) = columns.peek() {
        let column = whole(at)?;
        if column.hole.is_some() {
            break;
        }
        rows = Some(rows.map_or(column.rows, |rows| union(rows, column.rows)));
        outer = Some(column);
        columns.next();
    }
    let (mut rows, outer) = (rows?, outer?);
    // 中が空の列。面は、隣の列の面と重なる
    let same = |last: Option<(usize, usize)>, next: (usize, usize)| {
        last.is_none_or(|last| next.0 <= last.1 && last.0 <= next.1)
    };
    let mut hole: Option<(usize, usize)> = None;
    let mut last = None;
    let mut face = 0;
    while let Some(&(_, at)) = columns.peek() {
        let Some(next) = whole(at).and_then(|column| Some((column.single_hole()?, column.rows)))
        else {
            break;
        };
        let (next, taller) = (next.0, union(rows, next.1));
        let grown = hole.map_or(next, |hole| union(hole, next));
        if !same(last, next) || !limits.thin(grown) || !limits.flat(taller) {
            break;
        }
        (hole, rows, last) = (Some(grown), taller, Some(next));
        face += 1;
        columns.next();
    }
    let mut hole = hole?;
    // 隣の字の縁取りが上下にある列 (輪の行の中だけを見る) と、内側のふた
    let band = rows.0..rows.1 + 1;
    let mut beside = 0;
    let (cap_at, cap) = loop {
        let (k, at) = columns.next()?;
        let column = ink(at.0, &band)?;
        if column.covers(hole) {
            break (k, (at.0, whole(at)?));
        }
        let next = column.single_hole()?;
        hole = union(hole, next);
        (face, beside) = (face + 1, beside + 1);
        if !same(last, next) || !limits.thin(hole) || beside > limits.gap {
            return None;
        }
        last = Some(next);
    };
    // ふたの続き (輪の行に収まる、中の詰まった列)
    let fits = |column: &Column| {
        column.hole.is_none() && rows.0 <= column.rows.0 && column.rows.1 <= rows.1
    };
    let (mut inner_at, mut inner) = (cap_at, cap.0);
    if fits(&cap.1) {
        while let Some(&(k, at)) = columns.peek() {
            if !whole(at).is_some_and(|column| fits(&column)) {
                break;
            }
            (inner_at, inner) = (k, at.0);
            columns.next();
        }
    }
    // 棒の列の数と、棒より内側に残る、枠の外の列の数
    let length = inner_at + 1;
    let (inside, rest) = (
        length.saturating_sub(run.len()),
        run.len().saturating_sub(length),
    );
    let placed = if touching {
        rest < limits.gap
    } else {
        fits(&cap.1) && rest == 0
    };
    // 外側のふたも、面の行の全部がインク (面が、外へ開いていない)
    let closed = outer.covers(hole);
    let long = face >= 3 * (hole.1 - hole.0 + 1);
    let bar = placed
        && closed
        && long
        && limits.length.contains(&length)
        && Limits::centered(rows, &limits.band);
    bar.then_some(Shape {
        inner,
        inside,
        rows,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    /// 幅 200・高さ 60 のページ。地は `ground`。
    fn page(ground: u8) -> Plane {
        Plane::from_vec(200, 60, vec![ground; 200 * 60])
    }

    fn fill(plane: &mut Plane, xs: Range<usize>, ys: Range<usize>, value: u8) {
        for y in ys {
            for x in xs.clone() {
                plane.data[y * plane.width + x] = value;
            }
        }
    }

    /// 高さ 14 の字 (塗りつぶした正方形) を 3 つ、x = 80 から 16 画素ごとに描く (字間は 2)。
    /// 行のインクは x = 80..126、y = 20..34。
    fn glyphs(plane: &mut Plane, ink: u8) {
        for k in 0..3 {
            fill(plane, 80 + 16 * k..94 + 16 * k, 20..34, ink);
        }
    }

    /// 字の検出の枠 (字のまわりに 3 画素の余白)。
    const FRAME: Rect = Rect {
        x: 77,
        y: 17,
        width: 52,
        height: 20,
    };

    fn stretch(plane: &Plane) -> Option<Stretch> {
        find(plane, FRAME, |_| false)
    }

    /// 延ばした側 (先頭、行末)。
    fn ends(leading: Option<Bar>, trailing: Option<Bar>) -> Bars {
        Bars { leading, trailing }
    }

    #[test]
    fn a_bar_before_or_after_the_line_is_taken_into_the_frame() {
        for (ground, ink) in [(230, 30), (30, 230)] {
            // 行の先頭の、長さ 13・太さ 2 の横棒 (字から 3 画素。帯の中ほど)
            let mut leading = page(ground);
            glyphs(&mut leading, ink);
            fill(&mut leading, 64..77, 26..28, ink);
            let found = stretch(&leading).unwrap();
            assert_eq!(found.ends, ends(Some(Bar::Outside), None));
            // 棒の左に、枠の上下の余白と同じ 3 画素を足す。右と上下は変わらない
            assert_eq!(found.frame, Rect::new(61, 17, 68, 20));
            // 行末の横棒
            let mut trailing = page(ground);
            glyphs(&mut trailing, ink);
            fill(&mut trailing, 129..142, 26..28, ink);
            let found = stretch(&trailing).unwrap();
            assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
            assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
            // 両方
            fill(&mut trailing, 64..77, 26..28, ink);
            let found = stretch(&trailing).unwrap();
            assert_eq!(found.ends, ends(Some(Bar::Outside), Some(Bar::Outside)));
            assert_eq!(found.frame, Rect::new(61, 17, 84, 20));
        }
        // 棒の無い行は、延ばさない
        let mut plain = page(230);
        glyphs(&mut plain, 30);
        assert_eq!(stretch(&plain), None);
    }

    #[test]
    fn a_bar_cut_by_the_frame_is_followed_into_the_frame() {
        // 枠 (x = 77 から) が、x = 70..83 の棒を切っている。字は x = 86 から (字の左端を 6 画素削る)
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 80..86, 20..34, 230);
        fill(&mut plane, 70..83, 26..28, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Cut), None));
        assert_eq!(found.frame, Rect::new(67, 17, 62, 20));
        // 棒の、枠の中の続きだけに重なる枠があれば、棒はその枠にも入っている
        let over = |other: Rect| find(&plane, FRAME, |r| r.intersection(&other).is_some());
        assert_eq!(over(Rect::new(79, 24, 4, 6)), None);
        assert!(over(Rect::new(90, 40, 10, 10)).is_some());
        // 続きの上の、延ばす前の枠の余白だけに重なる枠 (隣の行の枠の余白) は、棒に重ならない
        assert!(over(Rect::new(79, 3, 20, 16)).is_some());
        // 行末の、枠の外の棒と合わせて延ばしても、切っていたのは先頭の側だけ
        fill(&mut plane, 129..142, 26..28, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Cut), Some(Bar::Outside)));
        assert!(found.ends.cut());
        assert_eq!(found.frame, Rect::new(67, 17, 78, 20));
    }

    #[test]
    fn a_bar_cut_at_the_end_of_the_line_is_followed_into_the_frame() {
        // 枠 (x = 129 まで) が、行末の x = 123..136 の棒を切っている。字は x = 120 まで (字の右端を
        // 6 画素削る)
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 120..126, 20..34, 230);
        fill(&mut plane, 123..136, 26..28, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Cut)));
        assert_eq!(found.frame, Rect::new(77, 17, 62, 20));
        let over = |other: Rect| find(&plane, FRAME, |r| r.intersection(&other).is_some());
        // 枠の中の続き (x = 123..129) だけに重なる枠と、新しく囲む範囲 (x = 129..139) に重なる枠
        assert_eq!(over(Rect::new(123, 24, 4, 6)), None);
        assert_eq!(over(Rect::new(130, 17, 5, 3)), None);
        // 続きの上の、延ばす前の枠の余白だけに重なる枠は、棒に重ならない
        assert!(over(Rect::new(110, 3, 17, 16)).is_some());
    }

    #[test]
    fn a_thicker_stroke_inside_the_frame_is_not_part_of_the_bar() {
        // 枠の外の画 (太さ 2) が、枠の中で太さ 4 の画に続く。太さの上限は 3 なので、枠の中の画は
        // 棒に数えない
        let draw = |outside: Range<usize>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 80..86, 20..34, 230);
            fill(&mut plane, outside, 26..28, 30);
            fill(&mut plane, 77..83, 25..29, 30);
            stretch(&plane)
        };
        // 枠の外だけで棒の長さ (6 画素以上) があれば、枠の外の棒
        assert_eq!(draw(70..77).unwrap().ends, ends(Some(Bar::Outside), None));
        // 枠の外が短ければ、枠の中の画を足さないので、棒にならない
        assert_eq!(draw(73..77), None);
    }

    #[test]
    fn marks_that_are_not_a_bar_of_the_line_are_left_out() {
        let with = |draw: &dyn Fn(&mut Plane)| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            draw(&mut plane);
            stretch(&plane)
        };
        // 字から離れた棒 (間が 9 画素。字と棒の間の上限は、高さ 14 の 60% で、8)
        assert_eq!(with(&|p| fill(p, 58..71, 26..28, 30)), None);
        assert!(with(&|p| fill(p, 59..72, 26..28, 30)).is_some());
        // 太い画 (太さ 5。上限は 3)
        assert_eq!(with(&|p| fill(p, 64..77, 24..29, 30)), None);
        // 短い点 (長さ 5。下限は、高さ 14 の 40% を切り上げた 6) と、長い罫 (長さ 19。上限は 18)
        assert_eq!(with(&|p| fill(p, 72..77, 26..28, 30)), None);
        assert!(with(&|p| fill(p, 71..77, 26..28, 30)).is_some());
        assert_eq!(with(&|p| fill(p, 58..77, 26..28, 30)), None);
        assert!(with(&|p| fill(p, 59..77, 26..28, 30)).is_some());
        // 下線の高さの棒と、上の罫の高さの棒
        assert_eq!(with(&|p| fill(p, 64..77, 32..34, 30)), None);
        assert_eq!(with(&|p| fill(p, 64..77, 20..22, 30)), None);
        // 棒の中心が、帯 (y = 20..34) の上下 1/4 ずつ (3.5 画素) を除いた範囲 (23.5 から 30.5) の
        // すぐ外と、すぐ内
        assert_eq!(with(&|p| fill(p, 64..77, 22..24, 30)), None);
        assert_eq!(with(&|p| fill(p, 64..77, 30..32, 30)), None);
        assert!(with(&|p| fill(p, 64..77, 23..25, 30)).is_some());
        assert!(with(&|p| fill(p, 64..77, 29..31, 30)).is_some());
        // 上下に 2 本ある画 (「二」の形)
        assert_eq!(
            with(&|p| {
                fill(p, 64..77, 22..24, 30);
                fill(p, 64..77, 30..32, 30);
            }),
            None
        );
        // 棒の先に、すぐ字が続く (行の途中で枠が切れた)
        assert_eq!(
            with(&|p| {
                fill(p, 64..77, 26..28, 30);
                fill(p, 48..62, 20..34, 30);
            }),
            None
        );
        // 字から離れた棒 (間が 7 画素) は、先の字が、それより 2 画素以上離れていること (棒は、先の
        // 字より、この行に近い)
        let apart = |far: Range<usize>| {
            with(&|p| {
                fill(p, 60..73, 26..28, 30);
                fill(p, far.clone(), 20..34, 30);
            })
        };
        assert_eq!(apart(38..52), None);
        assert!(apart(37..51).is_some());
        // 棒の先の字が、静かな幅 (6 画素) より離れていれば、棒までを行にする
        let found = with(&|p| {
            fill(p, 64..77, 26..28, 30);
            fill(p, 38..57, 20..34, 30);
        });
        assert!(found.is_some_and(|s| s.ends.leading.is_some()));
    }

    #[test]
    fn a_bar_inside_another_frame_or_beside_tiny_text_is_left_out() {
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 64..77, 26..28, 30);
        // 延ばした枠が新しく囲む範囲 (x = 61..77、枠の高さ) が、ほかの行の枠に重なる。棒の上だけに
        // 重なる枠でも、延ばさない
        for other in [Rect::new(50, 15, 20, 24), Rect::new(60, 17, 10, 3)] {
            assert_eq!(
                find(&plane, FRAME, |r| r.intersection(&other).is_some()),
                None
            );
        }
        assert!(
            find(&plane, FRAME, |r| r
                .intersection(&Rect::new(0, 0, 50, 60))
                .is_some())
            .is_some()
        );
        // 両端に棒がある行で、先頭の棒だけがほかの枠に重なれば、行末の側だけを延ばす
        fill(&mut plane, 129..142, 26..28, 30);
        let left = Rect::new(50, 15, 20, 24);
        let found = find(&plane, FRAME, |r| r.intersection(&left).is_some()).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
        // 棒 (x = 63..76) と枠 (x = 77 から) の間の列 (x = 76) も、新しく囲む範囲。枠の中の列
        // だけに重なる枠は、重ならない
        let mut apart = page(230);
        glyphs(&mut apart, 30);
        fill(&mut apart, 63..76, 26..28, 30);
        let over = |other: Rect| find(&apart, FRAME, |r| r.intersection(&other).is_some());
        assert_eq!(over(Rect::new(76, 0, 1, 60)), None);
        assert_eq!(
            over(Rect::new(77, 0, 2, 60)).map(|s| s.frame),
            Some(Rect::new(60, 17, 69, 20))
        );
        // インクの高さが 8 に満たない行
        let mut tiny = page(230);
        fill(&mut tiny, 80..120, 24..30, 30);
        fill(&mut tiny, 70..78, 26..28, 30);
        assert_eq!(find(&tiny, Rect::new(78, 22, 44, 10), |_| false), None);
        // 1 つの明るさだけの枠
        assert_eq!(find(&page(230), FRAME, |_| false), None);
    }

    #[test]
    fn the_window_reaches_the_last_quiet_column_of_the_longest_bar() {
        // 行のインク (十字の字が 3 つ) が枠の高さ (10) いっぱいで、左端が枠の左端にある行。字間 3、
        // 棒 13、静かな幅 5 の最後の列は、枠の左端から 21 列めにある
        let draw = |beyond: Range<usize>| {
            let mut plane = page(230);
            for k in 0..3 {
                fill(&mut plane, 104 + 12 * k..106 + 12 * k, 20..30, 30);
                fill(&mut plane, 100 + 12 * k..110 + 12 * k, 24..26, 30);
            }
            fill(&mut plane, 84..97, 24..26, 30);
            fill(&mut plane, beyond, 20..30, 30);
            find(&plane, Rect::new(100, 20, 34, 10), |_| false)
        };
        // 棒の先の 5 列めにインクがあれば、棒の先に字が続く行
        assert_eq!(draw(70..80), None);
        // 6 列めからなら、棒までを行にする
        let found = draw(69..79).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Outside), None));
        assert_eq!(found.frame, Rect::new(83, 20, 51, 10));
    }

    #[test]
    fn a_bar_at_the_edge_of_the_page_ends_the_search() {
        // 棒がページの左の縁まである (静かな幅を確かめる列が無い)
        let mut plane = page(230);
        for k in 0..3 {
            fill(&mut plane, 16 + 16 * k..30 + 16 * k, 20..34, 30);
        }
        fill(&mut plane, 0..13, 26..28, 30);
        let found = find(&plane, Rect::new(13, 17, 52, 20), |_| false).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Outside), None));
        assert_eq!(found.frame, Rect::new(0, 17, 65, 20));
    }

    #[test]
    fn a_bar_followed_by_a_glyph_is_reported_with_the_column_of_the_glyph() {
        // 字 (x = 80..126) の右に、棒 (x = 129..142) と、その先の字 (x = 145 から)
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 129..142, 26..28, 30);
        fill(&mut plane, 145..159, 20..34, 30);
        let row = Row::along(&plane, FRAME).unwrap();
        // 棒の先の、インクの列 (ページの座標)。行の端の棒は `None`
        let next = |row: &Row, found: &Found| (row.continues(found), row.ends(found));
        let found = row.scan(Side::Trailing).unwrap();
        assert_eq!(next(&row, &found), (Some(145), false));
        assert_eq!(found.inside(), 0);
        assert_eq!(row.bar(&found), Rect::new(129, 26, 13, 2));
        assert_eq!(row.run(145, Side::Trailing), 145..159);
        assert_eq!(row.run(126 - 1, Side::Leading), 112..126);
        assert_eq!((row.band(), row.margin()), (20..34, 3));
        assert_eq!(
            (row.edge(Side::Leading), row.edge(Side::Trailing)),
            (80, 125)
        );
        // 棒と、その前後の間の列
        assert_eq!(row.span(&found, 145), 126..145);
        // 行の端の棒としては、延ばさない
        assert_eq!(stretch(&plane), None);
        // 棒の先の字が、ふつうの字間 (4) より 2 画素以上離れていれば、行の端の棒。字と棒の間の
        // 上限 (8) までは、語の中の棒でもある (先の字を検出が支えていれば、語の中の棒に数える)
        let apart = |gap: usize| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 129..142, 26..28, 30);
            fill(&mut plane, 142 + gap..156 + gap, 20..34, 30);
            let row = Row::along(&plane, FRAME).unwrap();
            row.scan(Side::Trailing).map(|found| next(&row, &found))
        };
        assert_eq!(apart(4), Some((Some(146), false)));
        assert_eq!(apart(5), Some((Some(147), false)));
        assert_eq!(apart(6), Some((Some(148), true)));
        assert_eq!(apart(8), Some((Some(150), true)));
        assert_eq!(apart(9), Some((None, true)));
        // 先頭の側も同じ
        let mut leading = page(230);
        glyphs(&mut leading, 30);
        fill(&mut leading, 64..77, 26..28, 30);
        fill(&mut leading, 47..61, 20..34, 30);
        let row = Row::along(&leading, FRAME).unwrap();
        let found = row.scan(Side::Leading).unwrap();
        assert_eq!(next(&row, &found), (Some(60), false));
        assert_eq!(row.bar(&found), Rect::new(64, 26, 13, 2));
        assert_eq!(row.span(&found, 60), 61..80);
    }

    #[test]
    fn a_bar_at_the_end_of_the_window_is_an_end_only_at_the_edge_of_the_page() {
        // 窓は、枠 (x = 77..129) の右へ 84 列 (x = 213 まで)。字 (x = 180..194) の先の棒
        // (x = 198..211) の先には、窓の列が 2 つしか無い (静かな幅は 6)
        let ended = |width: usize, bar: Range<usize>| {
            let mut plane = Plane::from_vec(width, 60, vec![230; width * 60]);
            glyphs(&mut plane, 30);
            fill(&mut plane, 180..194, 20..34, 30);
            fill(&mut plane, bar, 26..28, 30);
            let row = Row::along(&plane, FRAME).unwrap();
            assert_eq!(row.columns(), 0..213);
            row.ends_with_bar(194, Side::Trailing)
        };
        // ページの途中で終わる窓では、棒の先を確かめられない。ページが窓の端で終わるなら、行の端の棒
        assert!(!ended(400, 198..211));
        assert!(ended(213, 198..211));
        // 棒が窓の端まで続くときも、同じ
        assert!(!ended(400, 200..213));
        assert!(ended(213, 200..213));
        // 静かな幅 (6) が窓に収まれば、ページの途中でも、行の端の棒
        assert!(ended(400, 194 + 4..194 + 13));
        assert!(!ended(400, 194 + 4..194 + 14));
    }

    #[test]
    fn the_end_of_a_glyph_cut_by_the_frame_is_skipped_before_the_bar() {
        // 枠 (x = 129 まで) が、右の字の端 (濁点の先) を 1 列切っている。その先の棒は、枠の外の棒
        let draw = |stub: Range<usize>, bar: Range<usize>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 126..129, 21..23, 30);
            fill(&mut plane, stub, 21..23, 30);
            fill(&mut plane, bar, 26..28, 30);
            stretch(&plane)
        };
        let found = draw(129..130, 133..146).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 72, 20));
        // 切れた字の端から棒までの間は、その端から数える (字と棒の間の上限は 8)
        assert!(draw(129..130, 138..151).is_some());
        assert_eq!(draw(129..130, 139..152), None);
        // はみ出した画は、ふつうの字間 (4) までの長さなら、字の端。それより長い画は、読み飛ばさない
        assert!(draw(129..133, 137..150).is_some());
        assert_eq!(draw(129..134, 138..151), None);
        // 棒の太さに収まらない画 (枠が切った縦の画) も、同じ長さまで、字の端
        let tall = |stub: Range<usize>, bar: Range<usize>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 126..129, 20..34, 30);
            fill(&mut plane, stub, 20..34, 30);
            fill(&mut plane, bar, 26..28, 30);
            stretch(&plane)
        };
        let found = tall(129..133, 136..149).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 75, 20));
        assert_eq!(tall(129..134, 137..150), None);
        // 枠のインクから離れた点 (間が 1 以上) は、字の端ではない
        let mut dot = page(230);
        glyphs(&mut dot, 30);
        fill(&mut dot, 130..131, 21..23, 30);
        fill(&mut dot, 134..147, 26..28, 30);
        assert_eq!(stretch(&dot), None);
        // 枠の縁の列のインクにつながらない列 (上下に離れた点) も、読み飛ばさない
        let mut loose = page(230);
        glyphs(&mut loose, 30);
        fill(&mut loose, 120..126, 20..34, 230);
        fill(&mut loose, 126..129, 21..23, 30);
        fill(&mut loose, 129..130, 30..32, 30);
        fill(&mut loose, 133..146, 26..28, 30);
        assert_eq!(stretch(&loose), None);
    }

    #[test]
    fn the_stroke_of_a_glyph_cut_by_the_frame_is_not_taken_for_a_cut_bar() {
        // 右の字を、縦の画 (x = 117..119) と、その先へ出る横の画 (y = 25..27。x = 112 から `end`
        // まで) にする。横の画は、枠 (x = 129 まで) の外へ出て、枠の中の続き (x = 119..129) は、縦の
        // 画につながる。`bar` は、その先の横棒
        let draw = |end: usize, bar: Option<Range<usize>>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 112..126, 20..34, 230);
            fill(&mut plane, 117..119, 20..34, 30);
            fill(&mut plane, 112..end, 25..27, 30);
            if let Some(bar) = bar {
                fill(&mut plane, bar, 26..28, 30);
            }
            stretch(&plane)
        };
        // 横の画が枠の外に 2 列。枠の中の続き (10 列) を足すと、細い横棒の形 (長さ 12) になるが、
        // 先に棒 (x = 134..147) があれば、横の画は字の端で、先の棒まで延ばす
        let found = draw(131, Some(134..147)).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 73, 20));
        // 先に棒が無ければ、これまでどおり、枠が切った棒
        let found = draw(131, None).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Cut)));
        assert_eq!(found.frame, Rect::new(77, 17, 57, 20));
        // 枠の外の列が、ふつうの字間 (4) より長い画は、字の端として読み飛ばさない (先の棒は、棒の
        // 先に続く字に当たり、行の端の棒にならない)
        assert!(draw(133, Some(136..149)).is_some());
        assert_eq!(draw(134, Some(137..150)), None);
        // 字の本体から離れた棒 (枠の中の続きが、インクの無い列で終わる) は、枠の外が 2 列でも、
        // 枠が切った棒。その先に別の棒が続けば、行の端の棒ではない
        let mut twice = page(230);
        glyphs(&mut twice, 30);
        fill(&mut twice, 114..126, 20..34, 230);
        fill(&mut twice, 118..131, 26..28, 30);
        fill(&mut twice, 134..147, 26..28, 30);
        assert_eq!(stretch(&twice), None);
    }

    #[test]
    fn a_bar_at_the_end_of_the_ink_inside_the_frame_is_found_with_the_glyph_after_it() {
        // 枠 (x = 77..145) の中の、行のインクの右の端が棒 (x = 129..142)。その先に字 (x = 145 から)
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 129..142, 26..28, 30);
        fill(&mut plane, 145..159, 20..34, 30);
        let frame = Rect::new(77, 17, 68, 20);
        let row = Row::along(&plane, frame).unwrap();
        assert_eq!(row.scan(Side::Trailing), None);
        let found = row.inner(Side::Trailing).unwrap();
        assert_eq!(
            (row.continues(&found), row.ends(&found)),
            (Some(145), false)
        );
        assert_eq!(
            (row.page_column(0), found.inside()),
            (row.columns().start, 13)
        );
        assert_eq!(row.bar(&found), Rect::new(129, 26, 13, 2));
        // 棒と、その前後の間の列は、枠の中の、字と棒の間から
        assert_eq!(row.span(&found, 145), 126..145);
        // 端が字の行、棒の先の字が、字と棒の間の上限 (8) より離れた行、棒の先にインクの無い行は、
        // 当たらない
        assert_eq!(row.inner(Side::Leading), None);
        let far = |gap: usize| {
            let mut far = page(230);
            glyphs(&mut far, 30);
            fill(&mut far, 129..142, 26..28, 30);
            fill(&mut far, 142 + gap..156 + gap, 20..34, 30);
            let row = Row::along(&far, frame).unwrap();
            row.inner(Side::Trailing)
                .and_then(|found| row.continues(&found))
        };
        assert_eq!((far(8), far(9)), (Some(150), None));
        let mut alone = page(230);
        glyphs(&mut alone, 30);
        fill(&mut alone, 129..142, 26..28, 30);
        assert_eq!(
            Row::along(&alone, frame).unwrap().inner(Side::Trailing),
            None
        );
        // 字の先の、行の端の棒
        let mut ended = plane.clone();
        fill(&mut ended, 162..175, 26..28, 30);
        let row = Row::along(&ended, frame).unwrap();
        assert!(row.ends_with_bar(159, Side::Trailing));
        assert!(!row.ends_with_bar(158, Side::Trailing));
        assert!(
            !Row::along(&plane, frame)
                .unwrap()
                .ends_with_bar(159, Side::Trailing)
        );
        // 先に字が続く棒は、行の端の棒ではない
        fill(&mut ended, 178..192, 20..34, 30);
        let row = Row::along(&ended, frame).unwrap();
        assert!(!row.ends_with_bar(159, Side::Trailing));
    }

    /// 縁取りの付いた横棒 (輪)。`xs`・`ys` の矩形をインクで塗り、縁 (上と左右は 2 画素、下は
    /// `bottom` 画素) を残して、中を、字の塗りの明るさ `face` (インクにならない明るさ) にする。
    fn hollow(
        plane: &mut Plane,
        xs: Range<usize>,
        ys: Range<usize>,
        bottom: usize,
        shades: (u8, u8),
    ) {
        let (ink, face) = shades;
        fill(plane, xs.clone(), ys.clone(), ink);
        fill(
            plane,
            xs.start + 2..xs.end - 2,
            ys.start + 2..ys.end - bottom,
            face,
        );
    }

    #[test]
    fn an_outlined_bar_is_a_ring_around_a_thin_face() {
        for (ground, ink, face) in [(230, 30, 200), (30, 230, 60)] {
            // 行末の輪 (x = 129..142、y = 24..30)。縁は 2 画素、中の面は 2 行。太さは 6 行で、細い
            // 棒の上限 (3) を超える
            let mut trailing = page(ground);
            glyphs(&mut trailing, ink);
            hollow(&mut trailing, 129..142, 24..30, 2, (ink, face));
            let found = stretch(&trailing).unwrap();
            assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
            assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
            // 行の先頭の輪
            let mut leading = page(ground);
            glyphs(&mut leading, ink);
            hollow(&mut leading, 64..77, 24..30, 2, (ink, face));
            let found = stretch(&leading).unwrap();
            assert_eq!(found.ends, ends(Some(Bar::Outside), None));
            assert_eq!(found.frame, Rect::new(61, 17, 68, 20));
            // 中まで詰まった、同じ太さの画は、棒ではない
            let mut solid = page(ground);
            glyphs(&mut solid, ink);
            fill(&mut solid, 129..142, 24..30, ink);
            assert_eq!(stretch(&solid), None);
        }
    }

    #[test]
    fn shapes_that_are_not_a_ring_around_a_thin_face_are_left_out() {
        const SHADES: (u8, u8) = (30, 200);
        let with = |draw: &dyn Fn(&mut Plane)| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            draw(&mut plane);
            stretch(&plane)
        };
        // 落ち影のぶん、下の縁が太い輪 (上 1 行、面 2 行、下 3 行) は、棒
        let shadowed = |p: &mut Plane| {
            fill(p, 129..142, 24..30, 30);
            fill(p, 131..140, 25..27, 200);
        };
        assert!(with(&shadowed).is_some());
        // 輪の太さは、細い棒の上限 (3) の 2 倍まで。7 行の輪は、当たらない
        assert_eq!(with(&|p| hollow(p, 129..142, 23..30, 3, SHADES)), None);
        // 中の面は、細い棒の太さまで。4 行の面 (上下の縁は 1 行ずつ) は、当たらない
        let wide_face = |p: &mut Plane| {
            fill(p, 129..142, 24..30, 30);
            fill(p, 131..140, 25..29, 200);
        };
        assert_eq!(with(&wide_face), None);
        // ふたの無い形: 上下に並ぶ 2 本の画 (「=」)、外側だけ開いた形、内側だけ開いた形
        let strokes = |p: &mut Plane| {
            fill(p, 129..142, 24..26, 30);
            fill(p, 129..142, 28..30, 30);
        };
        assert_eq!(with(&strokes), None);
        let open_outside = |p: &mut Plane| {
            hollow(p, 129..142, 24..30, 2, SHADES);
            fill(p, 140..142, 26..28, 200);
        };
        assert_eq!(with(&open_outside), None);
        let open_inside = |p: &mut Plane| {
            hollow(p, 129..142, 24..30, 2, SHADES);
            fill(p, 129..131, 26..28, 200);
        };
        assert_eq!(with(&open_inside), None);
        // 外側の端の列に、上の横の画だけがある形 (中の詰まった列でも、面を閉じていない)
        let ajar = |p: &mut Plane| {
            fill(p, 129..142, 24..26, 30);
            fill(p, 129..141, 28..30, 30);
            fill(p, 129..131, 26..28, 30);
        };
        assert_eq!(with(&ajar), None);
        // 面が 2 つある列 (横の画が 3 本)
        let two_faces = |p: &mut Plane| {
            fill(p, 129..142, 23..30, 30);
            fill(p, 131..140, 24..25, 200);
            fill(p, 131..140, 27..28, 200);
        };
        assert_eq!(with(&two_faces), None);
        // 中の面は横長 (列の数が、面の太さの 3 倍以上)。2 行の面は 6 列から。小さい「0」の中は、
        // 当たらない
        assert!(with(&|p| hollow(p, 129..139, 24..30, 2, SHADES)).is_some());
        assert_eq!(with(&|p| hollow(p, 129..138, 24..30, 2, SHADES)), None);
        let zero = |p: &mut Plane| {
            fill(p, 129..135, 24..30, 30);
            fill(p, 130..134, 26..28, 200);
        };
        assert_eq!(with(&zero), None);
        // 長さ (18 まで) と上下の位置は、細い棒と同じ決まり
        assert!(with(&|p| hollow(p, 129..147, 24..30, 2, SHADES)).is_some());
        assert_eq!(with(&|p| hollow(p, 129..148, 24..30, 2, SHADES)), None);
        assert_eq!(with(&|p| hollow(p, 129..142, 20..26, 2, SHADES)), None);
        // 枠から離れた輪は、内側のふたも、輪の行に収まること。行の高さの縦の画がふたの形
        // (縦の画・上下の横の画・右の縦の画) は、当たらない
        let tall_cap = |p: &mut Plane| {
            fill(p, 129..130, 20..34, 30);
            fill(p, 130..140, 24..26, 30);
            fill(p, 130..140, 28..30, 30);
            fill(p, 140..142, 24..30, 30);
        };
        assert_eq!(with(&tall_cap), None);
        // 面が、途中で別の面に替わる形 (隣の列の面と上下に重ならない) は、同じ 1 つの面ではない
        let switched = |p: &mut Plane| {
            hollow(p, 129..142, 24..30, 2, SHADES);
            fill(p, 131..134, 26..27, 30);
            fill(p, 134..140, 27..28, 30);
        };
        assert_eq!(with(&switched), None);
    }

    #[test]
    fn a_ring_cut_by_the_frame_or_joined_to_a_glyph_is_followed_to_its_inner_end() {
        const SHADES: (u8, u8) = (30, 200);
        // 枠 (x = 129 まで) が、行末の輪 (x = 123..136) を切っている。字は x = 120 まで。枠の中の
        // 続きを、内側のふた (x = 123・124) までたどる
        let mut cut = page(230);
        glyphs(&mut cut, 30);
        fill(&mut cut, 120..126, 20..34, 230);
        hollow(&mut cut, 123..136, 24..30, 2, SHADES);
        let found = stretch(&cut).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Cut)));
        assert_eq!(found.frame, Rect::new(77, 17, 62, 20));
        let ends_of = Ends::find(&cut, FRAME).unwrap();
        let end = ends_of.trailing.as_ref().unwrap();
        assert_eq!(end.ink, Rect::new(123, 24, 13, 6));
        assert_eq!(end.held, Some(Rect::new(123, 24, 6, 6)));
        // 輪の内側のふたが、行の字の縁取りに重なる。字 (x = 126 から) が、枠の外へ `overhang` 列
        // はみ出して、そのまま、中が空の列 (9 列) と外側のふた (2 列) に続く
        let joined = |overhang: usize| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            let start = 129 + overhang;
            fill(&mut plane, 126..start, 20..34, 30);
            fill(&mut plane, start..start + 11, 24..30, 30);
            fill(&mut plane, start..start + 9, 26..28, 200);
            stretch(&plane)
        };
        // はみ出しが無ければ、ふたは枠の中の、字の端の列
        let found = joined(0).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Cut)));
        assert_eq!(found.frame, Rect::new(77, 17, 66, 20));
        // はみ出した字の端は、ふつうの字間 (4) まで。輪は、枠の外の棒
        let found = joined(2).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
        assert!(joined(4).is_some());
        assert_eq!(joined(5), None);
        // 隣の字の縁取りが、輪の列の上下にあってもよい (輪の行の中だけを見る)。枠が切った輪の、
        // 枠の中の列 (x = 125..128) の下に、字の画がある
        let mut under = cut.clone();
        fill(&mut under, 125..129, 32..34, 30);
        let found = stretch(&under).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Cut)));
        assert_eq!(found.frame, Rect::new(77, 17, 62, 20));
        // 枠の外の列 (字の端が 2 列はみ出した輪の、ふたのすぐ外の 2 列) の下にあるときも、同じ
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 126..131, 20..34, 30);
        fill(&mut plane, 131..142, 24..30, 30);
        fill(&mut plane, 131..140, 26..28, 200);
        fill(&mut plane, 131..133, 32..34, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
        // 枠が、内側のふたの 2 列 (x = 128・129) の間を通る輪。枠の中のふたの列も、棒に数える。右の
        // 字は、x = `cut` まで
        let across = |cut: usize, xs: Range<usize>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, cut..126, 20..34, 230);
            hollow(&mut plane, xs, 24..30, 2, SHADES);
            Ends::find(&plane, FRAME).and_then(|ends| ends.trailing)
        };
        let end = across(120, 128..141).unwrap();
        assert_eq!((end.bar, end.ink), (Bar::Cut, Rect::new(128, 24, 13, 6)));
        assert_eq!(end.held, Some(Rect::new(128, 24, 1, 6)));
        // 長さの上限 (18) は、枠の中の列も数える
        assert!(across(120, 128..146).is_some());
        assert_eq!(across(120, 128..147), None);
        // 枠の外に、外側のふただけがある輪 (x = 116..131。右の字は無い)
        let end = across(112, 116..131).unwrap();
        assert_eq!((end.bar, end.ink), (Bar::Cut, Rect::new(116, 24, 15, 6)));
        assert_eq!(end.held, Some(Rect::new(116, 24, 13, 6)));
        // 枠が切った字の端 (ふつうの字間までの長さ) が輪の形でも、その先に棒があれば、先の棒を取る。
        // 右の字から、上下の横の画と縦の画 (x = 126..133) が出て、その先に細い棒 (x = 136..149)
        let mut beyond = page(230);
        glyphs(&mut beyond, 30);
        fill(&mut beyond, 126..131, 24..26, 30);
        fill(&mut beyond, 126..131, 28..30, 30);
        fill(&mut beyond, 131..133, 24..30, 30);
        fill(&mut beyond, 136..149, 26..28, 30);
        let found = stretch(&beyond).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 75, 20));
        // 字の横の画は、塗りが字の本体の塗りにつながるので、内側のふたが無い。右の字を、縁取りと
        // 塗りにして、右へ、縁取りの付いた横の画を出す
        let mut stroke = page(230);
        glyphs(&mut stroke, 30);
        fill(&mut stroke, 114..124, 22..32, 200);
        fill(&mut stroke, 126..139, 24..30, 30);
        fill(&mut stroke, 124..137, 26..28, 200);
        assert_eq!(stretch(&stroke), None);
    }

    /// `inked(x, y)` が真の画素をインクにした、幅 `width`・高さ `height` のインクの面。
    fn shape(width: usize, height: usize, inked: impl Fn(usize, usize) -> bool) -> Plane {
        let pixels = (0..height).flat_map(|y| (0..width).map(move |x| (x, y)));
        let data = pixels.map(|(x, y)| if inked(x, y) { 0 } else { 255 });
        Plane::from_vec(width, height, data.collect())
    }

    #[test]
    fn a_hollow_rectangle_is_the_shape_of_a_mark() {
        // 太さ 2 の、中の空いた矩形 (「□」と、片仮名の「ロ」)。縦長でも横長でも
        let edge =
            |x: usize, y: usize, w: usize, h: usize| x < 2 || y < 2 || x >= w - 2 || y >= h - 2;
        for (w, h) in [(16, 16), (12, 18), (20, 14)] {
            let hollow = shape(w, h, |x, y| edge(x, y, w, h));
            assert!(is_box(&hollow) && !is_bars(&hollow), "{w}x{h}");
        }
        // 辺が 1 つ無い形 (「コ」)、中に画のある形 (「ヨ」「日」)、塗りつぶした形は、当たらない
        let open = shape(16, 16, |x, y| !(2..14).contains(&y) || x >= 14);
        let barred = shape(16, 16, |x, y| edge(x, y, 16, 16) || (7..9).contains(&y));
        let solid = shape(16, 16, |_, _| true);
        assert!(!is_box(&open) && !is_box(&barred) && !is_box(&solid));
        // 円の輪は、角にインクが無い
        let ring = shape(16, 16, |x, y| {
            let distance = (x as f64 - 7.5).hypot(y as f64 - 7.5);
            (5.5..=8.0).contains(&distance)
        });
        assert!(!is_box(&ring));
        // 小さすぎる面は、形を決めない
        assert!(!is_box(&shape(3, 3, |x, y| x != 1 || y != 1)));
    }

    #[test]
    fn stacked_bars_are_the_shape_of_a_mark() {
        // 横の画 3 本 (「≡」) と 2 本 (「=」)。長さが違っても (片仮名の「ニ」)、太くても (「〓」)
        let three = shape(16, 16, |_, y| y < 2 || (7..9).contains(&y) || y >= 14);
        let two = shape(16, 10, |_, y| !(2..8).contains(&y));
        let uneven = shape(16, 14, |x, y| (y < 2 && (3..13).contains(&x)) || y >= 12);
        let thick = shape(16, 14, |_, y| !(6..8).contains(&y));
        for bars in [&three, &two, &uneven, &thick] {
            assert!(is_bars(bars) && !is_box(bars));
        }
        // 1 本だけ、4 本、点の並び (「:」) は、当たらない
        let one = shape(16, 2, |_, _| true);
        let four = shape(16, 14, |_, y| y % 4 < 2);
        let dots = shape(2, 10, |_, y| !(2..8).contains(&y));
        assert!(!is_bars(&one) && !is_bars(&four) && !is_bars(&dots));
        // 斜めの画 (「ミ」) と、縦の画でつながる形 (「エ」「コ」) は、当たらない
        let slanted = shape(16, 17, |x, y| {
            [0, 6, 12]
                .iter()
                .any(|base| (base + x / 4..base + x / 4 + 2).contains(&y))
        });
        let joined = shape(16, 16, |x, y| !(2..14).contains(&y) || (7..9).contains(&x));
        assert!(!is_bars(&slanted) && !is_bars(&joined));
    }

    #[test]
    fn the_shape_of_a_glyph_is_told_on_the_ink_of_the_row() {
        for (ground, ink) in [(230, 30), (30, 230)] {
            // 行 (x = 80..126) の右に、中の空いた矩形 (x = 140..154)、横の画 2 本 (x = 160..174)、
            // 塗りつぶした字 (x = 180..194)
            let mut plane = page(ground);
            glyphs(&mut plane, ink);
            fill(&mut plane, 140..154, 20..34, ink);
            fill(&mut plane, 142..152, 22..32, ground);
            fill(&mut plane, 160..174, 21..23, ink);
            fill(&mut plane, 160..174, 31..33, ink);
            fill(&mut plane, 180..194, 20..34, ink);
            let row = Row::along(&plane, FRAME).unwrap();
            assert!(row.plain(&plane, 140..154, 20..34));
            assert!(row.plain(&plane, 160..174, 20..34));
            assert!(!row.plain(&plane, 180..194, 20..34));
            // 範囲がインクより広くても、インクの外接矩形で見る
            assert!(row.plain(&plane, 138..156, 18..36));
            // 空の範囲、インクの無い範囲、ページの外に出る範囲は、確かめられない
            assert!(row.plain(&plane, 140..140, 20..34));
            assert!(row.plain(&plane, 130..136, 20..34));
            assert!(row.plain(&plane, 190..201, 20..34));
        }
    }

    #[test]
    fn the_whole_glyph_is_followed_past_the_band_but_not_past_the_window() {
        for (ground, ink) in [(230, 30), (30, 230)] {
            // 行 (x = 80..126、y = 20..34) の右の、行の字より高い輪 (x = 140..158、y = 18..36。太さ 2)
            let mut plane = page(ground);
            glyphs(&mut plane, ink);
            fill(&mut plane, 140..158, 18..36, ink);
            fill(&mut plane, 142..156, 20..34, ground);
            let row = Row::along(&plane, FRAME).unwrap();
            // 片側の縦の画だけの列から始めても、輪の全体になる
            assert_eq!(row.whole(&plane, 140..142), Some((140..158, 18..36)));
            assert_eq!(row.whole(&plane, 156..158), Some((140..158, 18..36)));
            // インクの無い列、空の範囲、ページの外に出る範囲
            assert_eq!(row.whole(&plane, 130..136), None);
            assert_eq!(row.whole(&plane, 140..140), None);
            assert_eq!(row.whole(&plane, 190..201), None);
            // 見る範囲 (帯の上下に 7 行ずつ。y = 13..41) の端に届く画は、測りきれない
            let mut tall = plane.clone();
            fill(&mut tall, 140..142, 13..36, ink);
            let row = Row::along(&tall, FRAME).unwrap();
            assert_eq!(row.whole(&tall, 140..142), None);
            // 左右に見る範囲 (帯の高さの 2 倍。x = 112..170) の端に届く画も、測りきれない
            let mut wide = plane.clone();
            fill(&mut wide, 158..172, 18..20, ink);
            let row = Row::along(&wide, FRAME).unwrap();
            assert_eq!(row.whole(&wide, 140..142), None);
            // ページの縁は、見る範囲の端に数えない (ページの右の縁まで続く字)
            let mut edge = page(ground);
            glyphs(&mut edge, ink);
            fill(&mut edge, 186..200, 20..34, ink);
            let row = Row::along(&edge, FRAME).unwrap();
            assert_eq!(row.whole(&edge, 186..188), Some((186..200, 20..34)));
        }
    }

    #[test]
    fn the_outline_and_the_shadow_of_a_bar_belong_to_the_bar() {
        // 棒 (x = 129..142、y = 26..28) のまわりに、2 画素の縁取りと、下へ 3 画素の影 (どちらも、
        // インクにならない、地と違う明るさ)。`mark` は、ほかの画 (同じ明るさ)
        let draw = |mark: Option<(Range<usize>, Range<usize>)>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 127..144, 24..33, 180);
            fill(&mut plane, 129..142, 26..28, 30);
            if let Some((xs, ys)) = mark {
                fill(&mut plane, xs, ys, 180);
            }
            plane
        };
        // 縁取りと影を囲む枠は、棒の枠 (縁の 1 画素より広い飾りも、棒につながっていれば、棒のもの)
        let (plain, other) = (draw(None), Rect::new(126, 22, 20, 15));
        let ends = Ends::find(&plain, FRAME).unwrap();
        let end = ends.trailing.as_ref().unwrap();
        assert_eq!(end.ink, Rect::new(129, 26, 13, 2));
        assert!(ends.holds_only(end, other));
        // 語の中の棒 (読みで確かめない) では、棒とその縁だけ
        let row = Row::along(&plain, FRAME).unwrap();
        assert!(!row.holds_only(end.ink, other, None));
        // 飾りから離れた画 (y = 35..37。間に、地の行が 2 つ) があれば、棒だけの枠ではない。飾りに
        // 触れている画 (y = 33..35) は、飾りの続き
        let apart = draw(Some((138..141, 35..37)));
        let ends = Ends::find(&apart, FRAME).unwrap();
        assert!(!ends.holds_only(ends.trailing.as_ref().unwrap(), other));
        let joined = draw(Some((138..141, 33..35)));
        let ends = Ends::find(&joined, FRAME).unwrap();
        assert!(ends.holds_only(ends.trailing.as_ref().unwrap(), other));
        // 飾りに触れていても、棒のほかのインク (帯の下の、別の画) は、棒のものではない。影を
        // y = 36 まで延ばして、その中に、インクの画 (y = 34..36) を置く
        let mut inked = draw(Some((127..144, 33..36)));
        let ends = Ends::find(&inked, FRAME).unwrap();
        assert!(ends.holds_only(ends.trailing.as_ref().unwrap(), other));
        fill(&mut inked, 138..141, 34..36, 30);
        let ends = Ends::find(&inked, FRAME).unwrap();
        assert!(!ends.holds_only(ends.trailing.as_ref().unwrap(), other));
    }

    #[test]
    fn a_frame_holds_only_the_bar_when_nothing_else_is_marked_in_it() {
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 129..142, 26..28, 30);
        let ends = Ends::find(&plane, FRAME).unwrap();
        let end = ends.trailing.as_ref().unwrap();
        assert_eq!(end.ink, Rect::new(129, 26, 13, 2));
        assert_eq!((end.added, end.held), (Rect::new(129, 17, 16, 20), None));
        // 棒を囲む枠。棒の列の半分より多くを囲むこと
        assert!(ends.holds_only(end, Rect::new(127, 23, 17, 8)));
        assert!(ends.holds_only(end, Rect::new(135, 23, 9, 8)));
        assert!(!ends.holds_only(end, Rect::new(136, 23, 8, 8)));
        // 行の枠 (x = 129 まで) の端に重なって、棒の隣の字の縁 (棒から、ふつうの字間の 4 列まで。
        // x = 125 から) も囲む枠は、棒の枠。それより内側の字のインクも囲む枠は、当たらない
        assert!(ends.holds_only(end, Rect::new(125, 23, 19, 8)));
        assert!(!ends.holds_only(end, Rect::new(124, 23, 20, 8)));
        // 語の中の棒 (読みで確かめない) では、字の縁も数える
        let row = Row::along(&plane, FRAME).unwrap();
        assert!(row.holds_only(end.ink, Rect::new(127, 23, 17, 8), None));
        assert!(!row.holds_only(end.ink, Rect::new(125, 23, 19, 8), None));
        // 枠の行からはみ出す枠は、中を確かめられない
        assert!(!ends.holds_only(end, Rect::new(127, 10, 17, 21)));
        // 棒のほかに、薄い画 (地から 30 階調) がある枠
        fill(&mut plane, 131..134, 20..22, 200);
        let ends = Ends::find(&plane, FRAME).unwrap();
        let end = ends.trailing.as_ref().unwrap();
        assert!(!ends.holds_only(end, Rect::new(127, 19, 17, 12)));
        assert!(ends.holds_only(end, Rect::new(127, 23, 17, 8)));
        // ページの左の縁の棒 (x = 0..13) でも、棒の縁は、まわりの 1 画素 (x = 13 まで)。行の枠は
        // x = 15 から。返すのは、行の端の棒としての判定と、語の中の棒としての判定
        let draw = |mark: usize| {
            let mut plane = page(230);
            for k in 0..3 {
                fill(&mut plane, 18 + 16 * k..32 + 16 * k, 20..34, 30);
            }
            fill(&mut plane, 0..13, 26..28, 30);
            fill(&mut plane, mark..mark + 1, 26..28, 200);
            let frame = Rect::new(15, 17, 52, 20);
            let ends = Ends::find(&plane, frame).unwrap();
            let end = ends.leading.as_ref().unwrap();
            assert_eq!(end.ink, Rect::new(0, 26, 13, 2));
            let (row, other) = (Row::along(&plane, frame).unwrap(), Rect::new(0, 23, 16, 8));
            (
                ends.holds_only(end, other),
                row.holds_only(end.ink, other, None),
            )
        };
        assert_eq!(draw(13), (true, true));
        // 縁の外 (x = 14) の薄い画は、縁につながっているので、行の端の棒では、棒の飾り
        assert_eq!(draw(14), (true, false));
        // 行の枠の中の、棒の隣の列 (x = 15) の薄い画は、行の字の縁
        assert_eq!(draw(15), (true, false));
    }
}
