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

    /// 行のインクの、`side` の側の端の列 (ページの座標)。
    pub(super) fn edge(&self, side: Side) -> u32 {
        match side {
            Side::Leading => self.left + self.own.x,
            Side::Trailing => self.left + self.own.x + self.own.width - 1,
        }
    }

    /// 窓の列 `x` の、帯の中のインクの、上端と下端の行。インクが無ければ `None`。
    fn column(&self, x: usize) -> Option<(usize, usize)> {
        extent(&self.local.ink, x, &self.limits.band)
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
    /// 棒が、行の端の棒か ([`Row::ends`])、語の中の棒か ([`Row::continues`]) は、棒の前後の間の
    /// 広さで決まる。
    ///
    /// 枠の縁が、行の字の端を切っていることがある (濁点の端、小書きの仮名の横の画)。枠のインクから
    /// 続く、枠の外のインクの列が、ふつうの字間 (行のインクの高さの 30%) までの長さで、棒の形に
    /// ならないときは、その列を行のインクの続きとして、そこから間を測り直す (片側につき 1 回だけ)。
    /// その先の棒は、枠の外の棒 (枠の中の続きは数えない)。
    pub(super) fn scan(&self, side: Side) -> Option<Found> {
        let column = |x: usize| self.column(x);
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
    /// 棒は、行のインクの端から内へ続くインクの列。太さ・長さ・上下の位置は、[`Row::scan`] の棒と
    /// 同じ決まり。枠の縁をまたいでインクが続く行 (間が 0) は、[`Row::scan`] が見る。
    pub(super) fn inner(&self, side: Side) -> Option<Found> {
        let limits = &self.limits;
        let (first, last) = (self.own.x as usize, self.own.right() as usize - 1);
        let width = self.local.ink.width;
        // 端から内へ `k` 列めと、外へ `k` 列め (窓の外は `None`)
        let inward = |k: usize| match side {
            Side::Leading => first + k,
            Side::Trailing => last - k,
        };
        let outward = |k: usize| match side {
            Side::Leading => first.checked_sub(k),
            Side::Trailing => Some(last + k).filter(|&x| x < width),
        };
        // 端から内へ続くインクの列
        let mut rows = self.column(inward(0))?;
        let mut length = 1;
        while length <= last - first {
            let Some((top, bottom)) = self.column(inward(length)) else {
                break;
            };
            rows = (rows.0.min(top), rows.1.max(bottom));
            length += 1;
            if length > *limits.length.end() {
                return None;
            }
        }
        let bar = limits.thin(rows)
            && limits.length.contains(&length)
            && Limits::centered(rows, &limits.band);
        // 縁をまたいで続くインクは、枠が切った棒か字 ([`Row::scan`] が見る)
        let touching = outward(1).is_some_and(|x| self.column(x).is_some());
        if !bar || touching {
            return None;
        }
        // 棒の先の、字と棒の間の上限までに始まるインクの列と、そこまでの間の列の数
        let (next, clear) = (2..=limits.reach + 1)
            .filter_map(|k| Some((outward(k)?, k - 1)))
            .find(|&(x, _)| self.column(x).is_some())?;
        let (edge, innermost) = (inward(0), inward(length - 1));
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

    /// ページの列 `from` (帯の中にインクの無い列) から `side` の向きに、字と棒の間の上限までに
    /// 始まる横棒で、行の端の棒 ([`Row::ends`]) があるか。間は、`from` の列から数える。`from` が
    /// 窓の外なら偽。棒か、その先の静かな幅が、窓 (ページの途中で終わるもの) に収まらないときも偽。
    pub(super) fn ends_with_bar(&self, from: u32, side: Side) -> bool {
        let columns = self.columns();
        if !columns.contains(&from) || self.inked(from) {
            return false;
        }
        let from = (from - self.left) as usize;
        let column = |x: usize| self.column(x);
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
    pub(super) fn holds_only(&self, bar: Rect, other: Rect) -> bool {
        if !self.window().contains(&other) {
            return false;
        }
        let enclosed = other
            .intersection(&bar)
            .is_some_and(|shared| 2 * shared.width > bar.width);
        // 棒とその縁 (ページの縁では、ページの中だけ)
        let inside = |x: u32, y: u32| {
            let (x, y) = (u64::from(x), u64::from(y));
            x + 1 >= u64::from(bar.x)
                && x <= bar.right()
                && y + 1 >= u64::from(bar.y)
                && y <= bar.bottom()
        };
        enclosed
            && (other.y..other.y + other.height).all(|y| {
                (other.x..other.x + other.width)
                    .all(|x| inside(x, y) || !self.local.marked_at(x as usize, y as usize))
            })
    }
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

    /// 枠 `other` (ページの座標) が、棒 `end` だけを囲む枠か ([`Row::holds_only`])。
    pub(super) fn holds_only(&self, end: &End, other: Rect) -> bool {
        self.row.holds_only(end.ink, other)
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

/// 列 `x` の、行の範囲 `rows` の中のインクの、上端と下端の行。インクが無ければ `None`。
fn extent(ink: &Plane, x: usize, rows: &Range<usize>) -> Option<(usize, usize)> {
    let mut inked = rows.clone().filter(|&y| ink.at(x, y) == 0);
    let top = inked.next()?;
    Some((top, inked.next_back().unwrap_or(top)))
}

/// 行のインクの端から外へ並ぶ列 `outward` (`side` の向き) を見て、横棒を探す ([`Row::scan`])。
/// `inward` は、行のインクの端から内へ並ぶ列 (枠が棒を切っていたときに、棒の続きをたどる)。`column`
/// は、列のインクの上端と下端。
fn scan(
    side: Side,
    mut outward: impl Iterator<Item = usize>,
    inward: impl Iterator<Item = usize> + Clone,
    column: &impl Fn(usize) -> Option<(usize, usize)>,
    limits: &Limits,
) -> Option<Found> {
    // 棒までの間
    let mut blank = 0;
    let mut skipped = false;
    loop {
        let (near, mut rows) = loop {
            let x = outward.next()?;
            match column(x) {
                Some(extent) => break (x, extent),
                None => blank += 1,
            }
            if blank > limits.reach {
                return None;
            }
        };
        // 枠のインクから続く列か (枠の縁をまたいでインクが続く)
        let touching = blank == 0;
        // 続くインクの列。棒の太さに収まる並びは、棒の長さの上限まで。収まらない並びは、枠が
        // 切った字の端の長さ (ふつうの字間) まで。それより長い並びは、棒でも、字の端でもない
        let (mut outer, mut length) = (near, 1);
        let mut ended = false;
        for x in outward.by_ref() {
            let Some((top, bottom)) = column(x) else {
                ended = true;
                break;
            };
            rows = (rows.0.min(top), rows.1.max(bottom));
            (outer, length) = (x, length + 1);
            let longest = if limits.thin(rows) {
                *limits.length.end()
            } else {
                limits.gap
            };
            if length > longest {
                return None;
            }
        }
        // 枠が棒を切っていたら、枠の中の続き (足しても、棒の太さに収まる列) も棒に数える
        let mut inside = 0;
        let mut whole = rows;
        let mut innermost = near;
        if touching && limits.thin(rows) {
            for x in inward.clone() {
                let Some((top, bottom)) = column(x) else {
                    break;
                };
                let grown = (whole.0.min(top), whole.1.max(bottom));
                if !limits.thin(grown) {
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
        if !bar {
            // 枠の縁が切った字の端 (枠のインクにつながる、枠の外の、ふつうの字間までの長さの列)。
            // 行のインクの続きとして、その先の字間と棒を探す
            let stub = touching && !skipped && ended && length <= limits.gap && {
                let edge = inward.clone().next().and_then(column);
                edge.is_some_and(|(top, bottom)| rows.0 <= bottom + 1 && top <= rows.1 + 1)
            };
            if stub {
                skipped = true;
                blank = 1;
                continue;
            }
            return None;
        }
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
        return Some(Found {
            side,
            columns: (
                near.min(outer).min(innermost),
                near.max(outer).max(innermost),
            ),
            outer,
            inside,
            rows: whole,
            before: blank,
            clear,
            next,
        });
    }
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
        // 行の字のインクも囲む枠、枠の行からはみ出す枠
        assert!(!ends.holds_only(end, Rect::new(120, 23, 24, 8)));
        assert!(!ends.holds_only(end, Rect::new(127, 10, 17, 21)));
        // 棒のほかに、薄い画 (地から 30 階調) がある枠
        fill(&mut plane, 131..134, 20..22, 200);
        let ends = Ends::find(&plane, FRAME).unwrap();
        let end = ends.trailing.as_ref().unwrap();
        assert!(!ends.holds_only(end, Rect::new(127, 19, 17, 12)));
        assert!(ends.holds_only(end, Rect::new(127, 23, 17, 8)));
        // ページの左の縁の棒 (x = 0..13) でも、棒の縁は、まわりの 1 画素 (x = 13 まで)
        let draw = |mark: usize| {
            let mut plane = page(230);
            for k in 0..3 {
                fill(&mut plane, 16 + 16 * k..30 + 16 * k, 20..34, 30);
            }
            fill(&mut plane, 0..13, 26..28, 30);
            fill(&mut plane, mark..mark + 1, 26..28, 200);
            let ends = Ends::find(&plane, Rect::new(13, 17, 52, 20)).unwrap();
            let end = ends.leading.as_ref().unwrap();
            assert_eq!(end.ink, Rect::new(0, 26, 13, 2));
            ends.holds_only(end, Rect::new(0, 23, 15, 8))
        };
        assert!(draw(13));
        assert!(!draw(14));
    }
}
