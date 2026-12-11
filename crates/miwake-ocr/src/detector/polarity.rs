//! 検出の枠ごとの、字のインクの面。ページと明暗が逆の面にある行の枠は、枠の中の明暗で分け直した
//! インクで測る。
//!
//! ページの二値の画像は、ページの地の側の極性で字をインクにする。ページと明暗が逆の面 (明るい
//! ページの中の暗い面、暗いページの中の明るい面) では、面の地がインクになり、字はインクでない画素に
//! なる。その面にある行の枠は、枠の全体がインクになるので、行自身のインクの範囲
//! ([`ruby::measure`])、ルビの親子の判定 ([`ruby::parents`])、ルビで本文の枠を切る処理
//! ([`super::merged::cut`]) が成り立たない。
//!
//! 枠ごとに、極性を決め直す。
//!
//! - 自分で決める枠 ([`reversed`]): ページの二値のインクが枠の四辺を囲み、枠の中の明暗 ([`Local`])
//!   で分け直すと、四辺のどれでも縁の多くが同じ地の明るさにあり、分け直したインクが字の行に見える
//!   枠。分け直したインクで測る。
//! - 親の候補の極性を借りる枠 ([`borrowed`]): 自分では決められない小さい枠 (字のインクで縁が埋まる
//!   ルビの枠) のうち、位置から決まる親の候補が、極性を決め直した 1 つの枠で、その間の余白がその枠の
//!   地の明るさにある枠。親の候補の枠の中の明暗で分けたインクで測る。親がその枠に決まらなければ、
//!   ページの二値の画像で測り直す ([`Inks::revert`])。
//! - ほかの枠 (ふつうのページの枠、面の境をまたいで地が決まらない枠) は、ページの二値の画像のまま
//!   測る。
//!
//! ルビの親子は、同じ見方で測った枠の間でだけ決める ([`Inks::together`])。分け直したインクで測る
//! 枠の組は、2 つの行の間に、行を区切る画 (罫線、点線、見出しの下線) があれば、親子にしない
//! ([`ruled`])。窓の重なる枠は、分け直したインクを別の層に書く ([`Inks::write`]) ので、どの枠も、
//! 窓の重なるほかの枠のしきい値に左右されない。

use miwake_core::Rect;

use super::tail::Local;
use crate::Direction;
use crate::layout::ruby;
use crate::plane::Plane;

/// 枠の四辺を囲むかを見る、縁の帯の太さ (外側からの行と列の数)。縦書きの行の入力と同じ。
const GROUND_BAND: usize = 2;

/// 枠ごとの、字のインクの見方。
#[derive(Clone, Copy, Debug, PartialEq)]
enum Use {
    /// ページの二値の画像。
    Page,
    /// 枠の中の明暗で分け直したインク。
    Own,
    /// 親の候補 (添字) の枠の中の明暗で分けたインク。
    Borrowed(usize),
}

/// 検出の枠ごとの、字のインクの面。
pub(super) struct Inks {
    /// 分け直したインクを書いた面の層。どの層も、ページの二値の画像の写しの、極性を決め直した枠の窓
    /// ([`spread`]。極性を借りた枠は、親の候補の行の手前までの窓) を、その枠の極性で分けたインクで
    /// 書き換えたもの。1 つの層には、窓の重ならない枠だけを書く。
    layers: Vec<Plane>,
    /// 層ごとの、書いた窓。
    windows: Vec<Vec<Rect>>,
    /// 枠ごとの、インクの見方。
    uses: Vec<Use>,
    /// 枠ごとの、分け直したインクを書いた層。
    layer_of: Vec<Option<usize>>,
}

impl Inks {
    /// ページのグレー `gray` と二値の画像 `binary` での、検出の枠 `bounds` (向き `dirs`) の字の
    /// インクの面。
    pub(super) fn new(gray: &Plane, binary: &Plane, bounds: &[Rect], dirs: &[Direction]) -> Inks {
        let n = bounds.len();
        let page = binary.bounds();
        let mut inks = Inks {
            layers: Vec::new(),
            windows: Vec::new(),
            uses: vec![Use::Page; n],
            layer_of: vec![None; n],
        };
        for k in 0..n {
            let Some(frame) = bounds[k].intersection(&page) else {
                continue;
            };
            let window = spread(binary, frame, dirs[k]);
            if let Some(local) = reversed(gray, binary, frame, dirs[k], window) {
                inks.write(binary, k, window, &local.ink, Use::Own);
            }
        }
        if inks.layers.is_empty() {
            return inks;
        }
        // 自分では決められない枠が、極性を決め直した枠のルビの位置にあるか。位置は、決め直した
        // インクで測った行自身のインクで見る
        let own: Vec<Rect> = (0..n)
            .map(|k| ruby::measure(inks.plane(binary, k), bounds[k], dirs[k]).own)
            .collect();
        for c in 0..n {
            if inks.uses[c] != Use::Page {
                continue;
            }
            let found = borrowed(gray, binary, bounds, dirs, &own, &inks.uses, c);
            if let Some((p, window, ink)) = found {
                inks.write(binary, c, window, &ink, Use::Borrowed(p));
            }
        }
        inks
    }

    /// 枠 `k` の分け直したインク `ink` (窓 `window` の大きさ) を、窓の重なる枠をまだ書いていない
    /// 最初の層 (無ければ、ページの二値の画像 `binary` の写しの新しい層) に書き、見方を `usage` に
    /// する。
    ///
    /// 窓の重なる枠は、別の層に書くので、どの枠も、自分の窓の中では自分のインクを見る (窓の重なる
    /// ほかの枠のしきい値で、自分の画が消えない。検出の順に依らない)。枠のインクを読む処理 (行自身の
    /// インク、帯のルビの連なりと、その広げ方、切って落とす画) は、どれも自分の窓の中 (窓の外は、
    /// ページの地) だけを見る。層の数は、互いに窓の重なる枠の数まで。
    fn write(&mut self, binary: &Plane, k: usize, window: Rect, ink: &Plane, usage: Use) {
        let free = |windows: &Vec<Rect>| windows.iter().all(|w| w.intersection(&window).is_none());
        let layer = match self.windows.iter().position(free) {
            Some(layer) => layer,
            None => {
                self.layers.push(binary.clone());
                self.windows.push(Vec::new());
                self.layers.len() - 1
            }
        };
        paint(&mut self.layers[layer], ink, window);
        self.windows[layer].push(window);
        self.uses[k] = usage;
        self.layer_of[k] = Some(layer);
    }

    /// 枠 `k` の字のインクの面。極性を決め直していない枠は、ページの二値の画像 `binary`。
    pub(super) fn plane<'a>(&'a self, binary: &'a Plane, k: usize) -> &'a Plane {
        match (self.uses[k], self.layer_of[k]) {
            (Use::Own | Use::Borrowed(_), Some(layer)) => &self.layers[layer],
            _ => binary,
        }
    }
    /// 枠 `c` (子の候補) と `p` (親の候補) を、ルビの親子にしてよいか。`own` は、枠ごとの行自身の
    /// インク。
    ///
    /// - 同じ見方 (どちらもページの二値の画像か、どちらも分け直したインク) で測った枠の間でだけ、
    ///   親子にする (片方の行自身のインクが、面の地を含んだ枠の全体になる組では、大きさと位置の
    ///   関係が成り立たない)。
    /// - 分け直したインクで測った組は、2 つの行の間に、行を区切る画 (罫線、点線、見出しの下線) が
    ///   あれば、親子にしない ([`ruled`])。ページの二値の画像で測る組 (面の地がページと同じ所) は、
    ///   いまのまま。
    pub(super) fn together(
        &self,
        gray: &Plane,
        bounds: &[Rect],
        own: &[Rect],
        dirs: &[Direction],
        c: usize,
        p: usize,
    ) -> bool {
        let (page_c, page_p) = (self.uses[c] == Use::Page, self.uses[p] == Use::Page);
        if page_c != page_p {
            return false;
        }
        page_c || !ruled(gray, bounds[p], own[c], own[p], dirs[c])
    }

    /// 枠 `k` が極性を借りた、親の候補の枠。
    pub(super) fn lender(&self, k: usize) -> Option<usize> {
        match self.uses[k] {
            Use::Borrowed(p) => Some(p),
            _ => None,
        }
    }

    /// 枠 `k` を、ページの二値の画像で測るように戻す (極性を借りた親の候補に付かなかった枠)。
    pub(super) fn revert(&mut self, k: usize) {
        self.uses[k] = Use::Page;
    }
}

/// 枠 `frame` (向き `direction`) が、ページと明暗が逆の面にある行の枠なら、窓 `window` の画素を
/// 枠の中の明暗で分けたもの ([`Local`])。次のすべてが成り立つときだけ、逆の面の行の枠とする。
///
/// - 行の長手 (横書きは幅、縦書きは高さ) が、太さの 2 倍を超える (字 2 つ分より長い)。
/// - ページの二値の画像 `binary` のインクが、枠の四辺を囲む ([`surrounded`])。逆の面では、枠の
///   まわりの余白が面の地で、インクになる。
/// - 枠の中のページの二値のインクが、字の行に見えない ([`glyph_line`])。逆の面では、そのインクは
///   面の地で、字のまわりでひと続きになる。
/// - 枠の中の明暗で分けると、枠の四辺のどれでも、縁の画素の半分を超えて地の明るさ (地のむらの内)
///   にある ([`sides_agree`])。面の境をまたぐ枠は、境の外の辺が別の明るさになる。
/// - 分け直したインクが、外接矩形の半分に満たず (字は画でできている)、行の両端に触れる連なりを
///   除いて、字の行に見える。
///
/// ふつうのページの枠は、余白がページの地なので、四辺を囲まれない。字に詰めた枠や、罫線・枠線で
/// 囲んだ行は、四辺がインクでも、ページの二値のインクが字の行に見えるか、分け直すと字の間や枠線の
/// 内側の地がインクになって外接矩形の半分を超えて埋まる。
fn reversed(
    gray: &Plane,
    binary: &Plane,
    frame: Rect,
    direction: Direction,
    window: Rect,
) -> Option<Local> {
    let (long, thick) = match direction {
        Direction::Horizontal => (frame.width, frame.height),
        Direction::Vertical => (frame.height, frame.width),
    };
    if u64::from(long) <= 2 * u64::from(thick) || !surrounded(binary, frame) {
        return None;
    }
    if glyph_line(&cropped(binary, binary.bounds(), frame), direction) {
        return None;
    }
    let local = Local::new(gray, frame, window)?;
    if !sides_agree(&local, frame) {
        return None;
    }
    let ink = cropped(&local.ink, window, frame);
    let bounds = ruby::ink_bounds(&ink, ink.bounds());
    let inked = ink.data.iter().filter(|&&v| v == 0).count();
    let strokes = 2 * inked < bounds.area() as usize;
    (strokes && glyph_line(&inner(&ink, direction), direction)).then_some(local)
}

/// 自分では極性を決められない枠 `c` が、極性を決め直した枠のルビの位置にあるなら、その枠の添字と、
/// 窓と、その枠の中の明暗で分けた窓のインク (0 がインク)。`own` は、枠ごとの行自身のインク
/// (極性を決め直した枠は、分け直したインクで測ったもの)。次のすべてが成り立つときだけ、借りる。
///
/// - 位置から決まる親の候補 ([`placed`]) が 1 つだけで、それが極性を決め直した枠。
/// - その枠の中の明暗で分けて測った行自身のインクと、親の候補の行自身のインクの間に余白 (横書きは
///   上下、縦書きは左右) があり、余白の行 (縦書きは列) のどれも、画素の半分を超えて、その枠の地の
///   明るさにある (面の地が 2 つの行の間に続く)。面の外の枠 (面のすぐ上のページの行) は、間に
///   ページの地をはさむので、借りない。
///
/// 枠の縁は見ない。ルビの字のかけらを囲んだ小さい枠は、縁の多くが字の画になる。
fn borrowed(
    gray: &Plane,
    binary: &Plane,
    bounds: &[Rect],
    dirs: &[Direction],
    own: &[Rect],
    uses: &[Use],
    c: usize,
) -> Option<(usize, Rect, Plane)> {
    let page = binary.bounds();
    let frame = bounds[c].intersection(&page)?;
    let direction = dirs[c];
    let mut candidates = (0..bounds.len()).filter(|&p| {
        p != c && dirs[p] == direction && !own[p].is_empty() && placed(frame, own[p], direction)
    });
    let p = candidates.next()?;
    if candidates.next().is_some() || uses[p] != Use::Own {
        return None;
    }
    let parent = own[p];
    let lender = bounds[p].intersection(&page)?;
    // 窓は、枠を太さの向きに 1 画素ずつ広げ、親の候補の行自身のインクの手前まで延ばした範囲
    let window = toward(thickened(frame, direction, page), parent, direction);
    let local = Local::new(gray, lender, window)?;
    let inside = Rect::new(
        frame.x - window.x,
        frame.y - window.y,
        frame.width,
        frame.height,
    );
    let found = ruby::measure(&local.ink, inside, direction).own;
    if found.is_empty() {
        return None;
    }
    let child = Rect::new(
        found.x + window.x,
        found.y + window.y,
        found.width,
        found.height,
    );
    // 余白の行 (縦書きは列) のどれも、インク (分けた字の側の画素) が半分に満たない。余白は、子と
    // 親の行自身のインクの間なので、字のインクは入らない (字の端のにじみは、地の側に入る)。面の外の
    // ページの地は、逆の面の字と同じ側の明るさで、行の全体がインクになる
    let gap = between(child, parent, direction)?;
    let ground = |x: u32, y: u32| {
        local
            .ink
            .at((x - window.x) as usize, (y - window.y) as usize)
            != 0
    };
    let (xs, ys) = (gap.x..gap.right() as u32, gap.y..gap.bottom() as u32);
    let clear = match direction {
        Direction::Horizontal => ys
            .clone()
            .all(|y| 2 * xs.clone().filter(|&x| ground(x, y)).count() > xs.len()),
        Direction::Vertical => xs
            .clone()
            .all(|x| 2 * ys.clone().filter(|&y| ground(x, y)).count() > ys.len()),
    };
    clear.then_some((p, window, local.ink))
}

/// 枠 `frame` が、行自身のインク `parent` (向き `direction`) のルビの位置にあるか。枠の中心が、行の
/// ルビの側 (横書きは上、縦書きは右) に、行の太さの内にあり、枠の長手の範囲の半分以上が、行の
/// 長手の範囲にかかる。
fn placed(frame: Rect, parent: Rect, direction: Direction) -> bool {
    let span = ruby::along(frame, direction);
    let shared = ruby::along(parent, direction);
    let overlap = span
        .end
        .min(shared.end)
        .saturating_sub(span.start.max(shared.start));
    if 2 * overlap < span.end - span.start {
        return false;
    }
    match direction {
        Direction::Horizontal => {
            let center = 2 * u64::from(frame.y) + u64::from(frame.height);
            let top = 2 * u64::from(parent.y);
            center < top && top - center <= 2 * u64::from(parent.height)
        }
        Direction::Vertical => {
            let center = 2 * u64::from(frame.x) + u64::from(frame.width);
            let right = 2 * parent.right();
            center >= right && center - right <= 2 * u64::from(parent.width)
        }
    }
}

/// 子の候補の行自身のインク `child` と、親の候補 (枠 `frame`) の行自身のインク `parent` (向き
/// `direction`) の間に、2 つの行を区切る画 (罫線、点線、短い罫、見出しの下線) があるか。ルビと親の
/// 本文の間は、面の地だけで、ほかの画をはさまない。
///
/// 親の候補の枠の中の明暗 ([`Local`]) で分けたインク (面の地に対するインク) で、子のインクの始まり
/// から親のインクの終わりまで (横書きは上から下、縦書きは右から左) を、2 つの行の長手の範囲を合わせた
/// 範囲で見る。区切る画は、子と親のインクの間の余白にあっても、どちらかの枠に入って行自身のインクの端に
/// 含まれていてもよい。太さの向きの位置 (横書きは行、縦書きは列) ごとにインクの有無を並べ、インクの
/// ある位置の連なり (帯) を作る。細い帯 (太さが子のインクの太さの 1/3 まで。2 画素までは細いとする)
/// で、長手のインクの広がり (帯の中の最初と最後のインクの間) が子の太さ以上のものが、太い帯 (子の行の
/// 字と、親の行の字) にはさまれていれば、区切る画とする。字の画は、行のほかの字の画と同じ位置に並んで
/// 太い帯になる。字の点や、1 字の中で離れた横画が細い帯になっても、広がりは字の太さに届かないか、親の
/// 側に太い帯が残らない。
fn ruled(gray: &Plane, frame: Rect, child: Rect, parent: Rect, direction: Direction) -> bool {
    let page = gray.bounds();
    let thick = |r: Rect| match direction {
        Direction::Horizontal => r.height as usize,
        Direction::Vertical => r.width as usize,
    };
    // 子のインクの始まりから親のインクの終わりまでの、2 つの行の長手の範囲を合わせた範囲
    let region = match direction {
        Direction::Horizontal => {
            let (left, right) = (child.x.min(parent.x), child.right().max(parent.right()));
            let bottom = parent.bottom();
            (bottom > u64::from(child.y)).then(|| {
                Rect::new(
                    left,
                    child.y,
                    (right - u64::from(left)) as u32,
                    (bottom - u64::from(child.y)) as u32,
                )
            })
        }
        Direction::Vertical => {
            let (top, bottom) = (child.y.min(parent.y), child.bottom().max(parent.bottom()));
            let right = child.right();
            (right > u64::from(parent.x)).then(|| {
                Rect::new(
                    parent.x,
                    top,
                    (right - u64::from(parent.x)) as u32,
                    (bottom - u64::from(top)) as u32,
                )
            })
        }
    };
    let Some(region) = region.and_then(|r| r.intersection(&page)) else {
        return false;
    };
    let Some(local) = frame
        .intersection(&page)
        .and_then(|f| Local::new(gray, f, region))
    else {
        return false;
    };
    let ink = &local.ink;
    let (positions, extent) = match direction {
        Direction::Horizontal => (ink.height, ink.width),
        Direction::Vertical => (ink.width, ink.height),
    };
    let at = |position: usize, along: usize| match direction {
        Direction::Horizontal => ink.at(along, position),
        Direction::Vertical => ink.at(position, along),
    };
    // 位置ごとの、長手のインクの最初と最後
    let spans: Vec<Option<(usize, usize)>> = (0..positions)
        .map(|position| {
            let mut inked = (0..extent).filter(|&along| at(position, along) == 0);
            let first = inked.next()?;
            Some((first, inked.next_back().unwrap_or(first)))
        })
        .collect();
    // インクのある位置の連なりごとの、太さと、長手のインクの広がり
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut position = 0;
    while position < positions {
        if spans[position].is_none() {
            position += 1;
            continue;
        }
        let start = position;
        let (mut first, mut last) = (usize::MAX, 0);
        while let Some(Some((a, b))) = spans.get(position) {
            (first, last) = (first.min(*a), last.max(*b));
            position += 1;
        }
        bands.push((position - start, last + 1 - first));
    }
    let size = thick(child);
    let narrow = (size / 3).max(2);
    let wide = |&(thickness, _): &(usize, usize)| thickness > narrow;
    bands.iter().enumerate().any(|(k, &(thickness, spread))| {
        thickness <= narrow
            && spread >= size
            && bands[..k].iter().any(wide)
            && bands[k + 1..].iter().any(wide)
    })
}

/// ルビのインク `child` と、行自身のインク `parent` (向き `direction`) の間の余白。間が無ければ
/// `None`。長手の範囲は `child` のまま。
fn between(child: Rect, parent: Rect, direction: Direction) -> Option<Rect> {
    match direction {
        Direction::Horizontal => {
            let gap = u64::from(parent.y).checked_sub(child.bottom())?;
            (gap > 0).then(|| Rect::new(child.x, child.bottom() as u32, child.width, gap as u32))
        }
        Direction::Vertical => {
            let gap = u64::from(child.x).checked_sub(parent.right())?;
            (gap > 0).then(|| Rect::new(parent.right() as u32, child.y, gap as u32, child.height))
        }
    }
}

/// 極性を決め直した枠 `frame` (向き `direction`) のインクを書き換える窓。枠を、太さの向き (横書きは
/// 上下、縦書きは左右) に 1 画素ずつ広げ ([`ruby::measure`] は枠のすぐ外の行 (縦書きは列) も見る)、
/// さらに、太さの向きにも長手の向きにも、ページの二値の画像 `binary` で、画素の半分を超えてインクの
/// 行と列 (面の地が続く所。行は枠の幅、列は枠の高さの範囲で見る) を、枠の太さまで広げた範囲。面の外
/// (ページの地) へは広げない。
///
/// 帯のルビは、枠の外まで、本文の太さの 3/5 まで測り ([`ruby::glyphs`])、連なりは帯の長手の範囲の
/// 前後に帯の太さだけ広げて探し、返す矩形は、そのまわりにルビの太さの半分まで広げる
/// ([`super::merged`] の `widened`)。枠の外へ、合わせて枠の太さの 9/10 ほどまでを読むので、その範囲も、
/// 同じ極性で見る (枠の外の面の地を、インクとしてつながない)。
fn spread(binary: &Plane, frame: Rect, direction: Direction) -> Rect {
    let page = binary.bounds();
    let window = thickened(frame, direction, page);
    let (xs, ys) = (
        frame.x as usize..frame.right() as usize,
        frame.y as usize..frame.bottom() as usize,
    );
    let most = |inked: usize, pixels: usize| 2 * inked > pixels;
    let row = |y: usize| {
        let inked = binary.row(y)[xs.clone()]
            .iter()
            .filter(|&&v| v == 0)
            .count();
        most(inked, xs.len())
    };
    let column = |x: usize| {
        let inked = ys.clone().filter(|&y| binary.at(x, y) == 0).count();
        most(inked, ys.len())
    };
    let thickness = match direction {
        Direction::Horizontal => frame.height,
        Direction::Vertical => frame.width,
    } as usize;
    let limit = thickness;
    let (first_row, first_column) = (frame.y as usize, frame.x as usize);
    let (end_row, end_column) = (frame.bottom() as usize, frame.right() as usize);
    let mut top = window.y as usize;
    while top > 0 && first_row - top < limit && row(top - 1) {
        top -= 1;
    }
    let mut bottom = window.bottom() as usize;
    while bottom < page.height as usize && bottom - end_row < limit && row(bottom) {
        bottom += 1;
    }
    let mut left = window.x as usize;
    while left > 0 && first_column - left < limit && column(left - 1) {
        left -= 1;
    }
    let mut right = window.right() as usize;
    while right < page.width as usize && right - end_column < limit && column(right) {
        right += 1;
    }
    Rect::new(
        left as u32,
        top as u32,
        (right - left) as u32,
        (bottom - top) as u32,
    )
}

/// 矩形 `frame` を、太さの向き (横書きは上下、縦書きは左右) に 1 画素ずつ広げた範囲 (ページ `page`
/// の中)。
fn thickened(frame: Rect, direction: Direction, page: Rect) -> Rect {
    let grown = match direction {
        Direction::Horizontal => {
            let top = frame.y.saturating_sub(1);
            Rect::new(frame.x, top, frame.width, frame.bottom() as u32 + 1 - top)
        }
        Direction::Vertical => {
            let left = frame.x.saturating_sub(1);
            Rect::new(left, frame.y, frame.right() as u32 + 1 - left, frame.height)
        }
    };
    grown.intersection(&page).unwrap_or(frame)
}

/// 窓 `window` を、行自身のインク `parent` (向き `direction`) のルビの側の端まで延ばした範囲。
fn toward(window: Rect, parent: Rect, direction: Direction) -> Rect {
    match direction {
        Direction::Horizontal if u64::from(parent.y) > window.bottom() => {
            Rect::new(window.x, window.y, window.width, parent.y - window.y)
        }
        Direction::Vertical if parent.right() < u64::from(window.x) => {
            let left = parent.right() as u32;
            Rect::new(left, window.y, window.right() as u32 - left, window.height)
        }
        _ => window,
    }
}

/// 面 `ink` (窓 `window` の大きさ) を、面 `plane` の窓の位置に写す。
fn paint(plane: &mut Plane, ink: &Plane, window: Rect) {
    let (left, width) = (window.x as usize, window.width as usize);
    for (row, y) in (window.y as usize..window.bottom() as usize).enumerate() {
        let start = y * plane.width + left;
        plane.data[start..start + width].copy_from_slice(&ink.data[row * width..(row + 1) * width]);
    }
}

/// 面 `source` (ページの座標で矩形 `area` を占める) の、矩形 `rect` (`area` の中) の部分。
fn cropped(source: &Plane, area: Rect, rect: Rect) -> Plane {
    let (left, top) = ((rect.x - area.x) as usize, (rect.y - area.y) as usize);
    let (width, height) = (rect.width as usize, rect.height as usize);
    let mut data = Vec::with_capacity(width * height);
    for y in top..top + height {
        data.extend_from_slice(&source.row(y)[left..left + width]);
    }
    Plane::from_vec(width, height, data)
}

/// 二値の画像 `binary` のインクが、矩形 `rect` を囲むか。矩形の四辺のどれでも、外側から
/// [`GROUND_BAND`] 本の行と列のどれもが、画素の半分を超えてインクなら真。
fn surrounded(binary: &Plane, rect: Rect) -> bool {
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    if xs.len() < 2 * GROUND_BAND || ys.len() < 2 * GROUND_BAND {
        return false;
    }
    let row = |y: usize| {
        binary.row(y)[xs.clone()]
            .iter()
            .filter(|&&v| v == 0)
            .count()
    };
    let column = |x: usize| ys.clone().filter(|&y| binary.at(x, y) == 0).count();
    let most = |inked: usize, pixels: usize| 2 * inked > pixels;
    (0..GROUND_BAND).all(|k| {
        most(row(ys.start + k), xs.len())
            && most(row(ys.end - 1 - k), xs.len())
            && most(column(xs.start + k), ys.len())
            && most(column(xs.end - 1 - k), ys.len())
    })
}

/// 枠 `frame` の四辺のどれでも、縁の画素の半分を超えて、枠の中の明暗 `local` で地の明るさ (地の
/// むらの内。[`Local`] の地でない画素の外) にあるか。
fn sides_agree(local: &Local, frame: Rect) -> bool {
    let xs = frame.x as usize..frame.right() as usize;
    let ys = frame.y as usize..frame.bottom() as usize;
    let ground = |pixels: &mut dyn Iterator<Item = (usize, usize)>, count: usize| {
        2 * pixels.filter(|&(x, y)| !local.marked_at(x, y)).count() > count
    };
    let (top, bottom) = (ys.start, ys.end - 1);
    let (left, right) = (xs.start, xs.end - 1);
    ground(&mut xs.clone().map(|x| (x, top)), xs.len())
        && ground(&mut xs.clone().map(|x| (x, bottom)), xs.len())
        && ground(&mut ys.clone().map(|y| (left, y)), ys.len())
        && ground(&mut ys.clone().map(|y| (right, y)), ys.len())
}

/// 二値の面 `ink` (0 がインク) が、向き `direction` の字の行に見えるか。インクが、地の列 (縦書きは
/// 行。インクの無い列) で区切られた 2 つ以上のかたまりに分かれ、長手に、インクの太さの 2 倍 (字 2 つ
/// 分) を超えて広がるなら真。
fn glyph_line(ink: &Plane, direction: Direction) -> bool {
    let bounds = ruby::ink_bounds(ink, ink.bounds());
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    match direction {
        Direction::Horizontal => {
            let mut columns = xs.clone();
            xs.len() > 2 * ys.len() && columns.any(|x| ys.clone().all(|y| ink.at(x, y) != 0))
        }
        Direction::Vertical => {
            let mut rows = ys.clone();
            ys.len() > 2 * xs.len() && rows.any(|y| !ink.row(y)[xs.clone()].contains(&0))
        }
    }
}

/// 面 `ink` (0 がインク) のうち、行の両端 (横書きは左右、縦書きは上下) に触れるインクの連なりを除いた
/// 部分。最初のインクの無い列 (縦書きは行) から、最後のインクの無い列までの部分。
fn inner(ink: &Plane, direction: Direction) -> Plane {
    let rect = match direction {
        Direction::Horizontal => {
            let blank = |x: &usize| (0..ink.height).all(|y| ink.at(*x, y) != 0);
            let left = (0..ink.width).find(blank).unwrap_or(ink.width);
            let right = (0..ink.width)
                .rev()
                .find(blank)
                .map_or(0, |x| x + 1)
                .max(left);
            Rect::new(left as u32, 0, (right - left) as u32, ink.height as u32)
        }
        Direction::Vertical => {
            let blank = |y: &usize| !ink.row(*y).contains(&0);
            let top = (0..ink.height).find(blank).unwrap_or(ink.height);
            let bottom = (0..ink.height)
                .rev()
                .find(blank)
                .map_or(0, |y| y + 1)
                .max(top);
            Rect::new(0, top as u32, ink.width as u32, (bottom - top) as u32)
        }
    };
    cropped(ink, ink.bounds(), rect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;

    /// 地 `ground` の、横 `width`・縦 `height` の面に、矩形 `(行, 列, 値)` を順に塗ったグレーの面。
    fn filled(
        width: usize,
        height: usize,
        ground: u8,
        fills: &[(Range<usize>, Range<usize>, u8)],
    ) -> Plane {
        let mut plane = Plane::from_vec(width, height, vec![ground; width * height]);
        for (rows, columns, value) in fills {
            for y in rows.clone() {
                plane.data[y * width + columns.start..y * width + columns.end].fill(*value);
            }
        }
        plane
    }

    /// グレーの面 `gray` の、ページの地の明るさ `paper` の極性の二値の面 (地から離れた画素がインク)。
    fn page_binary(gray: &Plane, paper: u8) -> Plane {
        gray.map(|v| if v.abs_diff(paper) > 100 { 0 } else { 255 })
    }

    /// 行 `rows` の、列 `columns` に並ぶ字 (幅 14、間 2) の、左右の端の幅 3 の縦画 (明るさ `value`)。
    fn strokes(
        rows: Range<usize>,
        columns: Range<usize>,
        value: u8,
    ) -> Vec<(Range<usize>, Range<usize>, u8)> {
        columns
            .step_by(16)
            .flat_map(|x| {
                [
                    (rows.clone(), x..x + 3, value),
                    (rows.clone(), x + 11..x + 14, value),
                ]
            })
            .collect()
    }

    /// 横 200・縦 100 のページの中の面 (y 20..90、x 10..190) に、字の行 (y 40..56、x 30..174) を描いた
    /// グレーの面と、ページの極性の二値の面。`dark_panel` なら、明るいページ (250) の中の暗い面 (24) の
    /// 明るい字 (240)。偽なら、暗いページ (24) の中の明るい面 (250) の暗い字 (20)。
    fn panel(dark_panel: bool) -> (Plane, Plane) {
        let (page, ground, ink) = if dark_panel {
            (250, 24, 240)
        } else {
            (24, 250, 20)
        };
        let mut fills = vec![(20..90, 10..190, ground)];
        fills.extend(strokes(40..56, 30..174, ink));
        let gray = filled(200, 100, page, &fills);
        let binary = page_binary(&gray, page);
        (gray, binary)
    }

    /// 枠 `frame` の、横書きの [`reversed`] (窓は [`spread`])。
    fn decided(gray: &Plane, binary: &Plane, frame: Rect) -> bool {
        let window = spread(binary, frame, Direction::Horizontal);
        reversed(gray, binary, frame, Direction::Horizontal, window).is_some()
    }

    #[test]
    fn a_line_in_a_panel_of_the_other_shade_is_measured_on_its_own_ink() {
        let frame = Rect::new(26, 36, 152, 24);
        for dark_panel in [true, false] {
            let (gray, binary) = panel(dark_panel);
            let window = spread(&binary, frame, Direction::Horizontal);
            // 窓は、面の地が続く上下と左右へ、枠の太さ (24) まで広がる。面 (y 20..90、x 10..190) の外へは
            // 広げない
            assert_eq!(window, Rect::new(10, 20, 180, 64), "{dark_panel}");
            let local = reversed(&gray, &binary, frame, Direction::Horizontal, window);
            let local = local.unwrap_or_else(|| panic!("{dark_panel}"));
            // 分け直したインクは、字の縦画だけ
            let ink = cropped(&local.ink, window, frame);
            assert_eq!(
                ruby::ink_bounds(&ink, ink.bounds()),
                Rect::new(4, 4, 142, 16),
                "{dark_panel}"
            );
            // 縦書きの列でも同じ (横書きの配置を回す)
            let turn = |plane: &Plane| {
                let (w, h) = (plane.height, plane.width);
                let data = (0..h)
                    .flat_map(|y| (0..w).map(move |x| (x, y)))
                    .map(|(x, y)| plane.at(y, w - 1 - x))
                    .collect();
                Plane::from_vec(w, h, data)
            };
            let (gray, binary) = (turn(&gray), turn(&binary));
            let column = Rect::new(100 - 36 - 24, 26, 24, 152);
            let window = spread(&binary, column, Direction::Vertical);
            assert!(
                reversed(&gray, &binary, column, Direction::Vertical, window).is_some(),
                "{dark_panel}"
            );
        }
    }

    #[test]
    fn frames_whose_windows_overlap_are_written_on_separate_layers() {
        // 明るいページ (250) の中の暗い面 (24。y 10..130、x 10..190) の、3 つの行 (明るい字 240)。A と B、
        // B と C は窓が重なり、A と C は重ならない
        for dark_panel in [true, false] {
            let (page, ground, ink) = if dark_panel {
                (250, 24, 240)
            } else {
                (24, 250, 20)
            };
            let mut fills = vec![(10..130, 10..190, ground)];
            for rows in [30..46, 54..70, 100..116] {
                fills.extend(strokes(rows, 30..174, ink));
            }
            let gray = filled(200, 140, page, &fills);
            let binary = page_binary(&gray, page);
            let frames = [
                Rect::new(26, 27, 152, 22),
                Rect::new(26, 51, 152, 22),
                Rect::new(26, 97, 152, 22),
            ];
            let dirs = [Direction::Horizontal; 3];
            let inks = Inks::new(&gray, &binary, &frames, &dirs);
            assert_eq!(inks.uses, [Use::Own; 3], "{dark_panel}");
            // 窓の重なる B は別の層、A と重ならない C は A と同じ層 (層の数は、互いに窓の重なる枠の数まで)
            assert_eq!(inks.layer_of, [Some(0), Some(1), Some(0)], "{dark_panel}");
            assert_eq!(inks.layers.len(), 2, "{dark_panel}");
            // どの枠も、自分の窓の中では自分のインク (字の縦画だけ) を見る
            for (k, rows) in [30, 54, 100].into_iter().enumerate() {
                let plane = inks.plane(&binary, k);
                let own = ruby::measure(plane, frames[k], Direction::Horizontal).own;
                assert_eq!(own, Rect::new(30, rows, 142, 16), "{dark_panel} {k}");
            }
        }
    }

    #[test]
    fn marks_that_part_two_lines_are_told_from_the_strokes_of_glyphs() {
        // 明るいページ (250) の中の暗い面 (24) の、小さい行 (字の高さ 8、y 40..48、x 40..90) と、そのすぐ下の
        // 大きい行 (字の高さ 16、y 56..72、x 30..174)。間 (y 48..56) の画で、親子にするかが決まる
        let (page, ground, ink) = (250, 24, 240);
        let child = Rect::new(40, 40, 50, 8);
        let parent = Rect::new(30, 56, 144, 16);
        let frame = Rect::new(26, 53, 152, 22);
        let seen = |marks: &[(Range<usize>, Range<usize>, u8)]| {
            let mut fills = vec![(20..110, 10..190, ground)];
            fills.extend(strokes(56..72, 30..174, ink));
            fills.extend((40..90).step_by(8).map(|x| (40..48, x..x + 1, ink)));
            fills.extend(marks.iter().cloned());
            let gray = filled(200, 120, page, &fills);
            ruled(&gray, frame, child, parent, Direction::Horizontal)
        };
        // 何も無い間 (ルビと親の本文)
        assert!(!seen(&[]));
        // 罫線、点線、小さい行の下の短い罫、小さい行の下線
        assert!(seen(&[(52..53, 30..174, ink)]));
        let dots: Vec<_> = (30..174)
            .step_by(4)
            .map(|x| (52..53, x..x + 2, ink))
            .collect();
        assert!(seen(&dots));
        assert!(seen(&[(52..53, 40..58, ink)]));
        assert!(seen(&[(49..50, 40..90, ink)]));
        // 小さい行の字の、離れた横画 (「二」の下の横画のように、字の中の細い帯) は、区切る画ではない。
        // 字の点 (長さが小さい行の太さに届かない) も同じ
        assert!(!seen(&[(47..48, 40..47, ink)]));
        assert!(!seen(&[(50..51, 60..62, ink)]));
        // 大きい行の上に離れた細い帯 (字の上の点や横画) は、親の側の太い帯の手前にあるが、子の太さに
        // 届かない短い画なら区切りではない
        assert!(!seen(&[(53..54, 100..104, ink)]));
    }

    #[test]
    fn frames_on_the_page_ground_are_not_measured_again() {
        // 面の境をまたぐ枠 (上の端が、面の外のページの地にある)
        let (gray, binary) = panel(true);
        assert!(!decided(&gray, &binary, Rect::new(26, 14, 152, 46)));
        // 罫線 (幅 2) で囲んだ行。枠は罫線に重なる。四辺はインクだが、分け直すと、罫線の内側の地が
        // インクになり、外接矩形の半分を超えて埋まる
        let mut fills = vec![
            (36..38, 26..178, 20),
            (58..60, 26..178, 20),
            (36..60, 26..28, 20),
            (36..60, 176..178, 20),
        ];
        fills.extend(strokes(40..56, 30..174, 20));
        let boxed = filled(200, 100, 250, &fills);
        assert!(!decided(
            &boxed,
            &page_binary(&boxed, 250),
            Rect::new(26, 36, 152, 24)
        ));
        // 太い字に詰めた枠。字の画が四辺を埋めるが、ページの二値のインクは、字の間の地の列で分かれた
        // 字の行に見える
        let mut fills = Vec::new();
        for x in (30..174).step_by(16) {
            fills.extend([
                (40..56, x..x + 14, 20),
                (44..46, x + 4..x + 10, 250),
                (50..52, x + 4..x + 10, 250),
            ]);
        }
        let bold = filled(200, 100, 250, &fills);
        assert!(!decided(
            &bold,
            &page_binary(&bold, 250),
            Rect::new(30, 40, 142, 16)
        ));
        // 下線つきの行。下の辺だけがインク
        let mut fills = strokes(40..56, 30..174, 20);
        fills.push((58..60, 20..184, 20));
        let underlined = filled(200, 100, 250, &fills);
        assert!(!decided(
            &underlined,
            &page_binary(&underlined, 250),
            Rect::new(26, 36, 152, 24)
        ));
    }
}
