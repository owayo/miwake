//! 縦書きの列の行末の小さい字。検出の枠の外に落ちた句読点を、ページのインクから見つける。
//!
//! 横書きの字形を上から積んだ列では、行末の句読点は升目の左下にあり、前の字から 1 字ぶん近く
//! 離れる。検出モデルは、この字を列と同じ成分にしないことが多く、確率の地図にも残さない。ここでは、
//! 列の升目の並びを本文のインクから求め、本文の次の升目のインクが小さい字 1 つぶんに収まれば、
//! その字までを列にする。
//!
//! インクは、枠の中のグレーから、枠ごとに決める ([`Local`])。ページ全体の二値の画像は、ページの地の
//! 側の極性でしか字をインクにしない (暗いページの中の明るい面にある暗い字は、面ごとインクになる)。

use std::ops::Range;

use miwake_core::{Image, Rect};

use crate::binarize::otsu_threshold;
use crate::layout::ruby::own_ink;
use crate::plane::Plane;
use crate::profile::fold;
use crate::result::Direction;
use crate::vertical_marks::grid;

/// 升目に区切る列の、本文のインクの幅の範囲 (縦書きの行の入力を升目に区切る列と同じ)。
const COLUMN_WIDTHS: std::ops::RangeInclusive<usize> = 8..=192;
/// 窓を枠の下へ広げる長さの、枠の幅に対する倍率。次の升目とその下の余白が入る長さ
/// (升目の周期は本文の幅の 7/5 以下で、本文の幅は枠の幅以下)。
const REACH: u32 = 4;
/// 地の色とも本文のインクの色とも違うと数える、色の離れの下限の上限 ([`Tint`])。
const TINT: f64 = 32.0;

/// 検出の枠のまわりの窓の画素を、枠の中の明暗で分けた面。
pub(crate) struct Local {
    /// 窓 (ページの座標)。
    window: Rect,
    /// 窓の画素。0 がインク (地よりも、字の明るさに近い画素)、255 が地。
    pub(crate) ink: Plane,
    /// 窓の画素。0 が、地でない画素、255 が地。インクのほかに、インクの縁のにじみ、インクより薄い字、
    /// 地をはさんで明暗が逆の字も 0 になる。
    marked: Plane,
}

impl Local {
    /// 枠 `frame` の画素を Otsu のしきい値で 2 つに分け、枠の縁に多い側を地、もう一方を字として、
    /// 窓 `window` の画素を分ける。枠と窓は、ページの中にあること (窓は、枠の外へ広がっても、枠の
    /// 一部だけでもよい)。枠の画素が 1 つの明るさだけなら `None`。
    ///
    /// インクは、分けた 2 つの側の平均 (地と字の明るさ) のうち、字の明るさに近い画素。
    ///
    /// 地でない画素 (`marked`) は、インクと、地の明るさから離れた画素。地の明るさは、枠の縁の画素の
    /// うち地の側にあるものの中央値。離れの下限は、その画素の中央値からの離れの 90% 点の 2 倍
    /// (地のむらと雑音)、地と字の差の 1/16、4 階調のうち最も大きい値。ただし、地と字の差の 1/4 を
    /// 上回らない (差が 16 階調に満たない枠では、この上限が 4 階調より先に効く)。地のむらより薄い字は、
    /// 地と見分けられない。
    ///
    /// 枠は 1 行とそのまわりの余白なので、縁の画素の多くは地になる。
    pub(crate) fn new(gray: &Plane, frame: Rect, window: Rect) -> Option<Local> {
        let xs = frame.x as usize..frame.right() as usize;
        let ys = frame.y as usize..frame.bottom() as usize;
        let histogram = gray.histogram(xs, ys);
        let threshold = otsu_threshold(&histogram, frame.area() as usize);
        let mean = |values: Range<usize>| {
            let count: u64 = values.clone().map(|v| histogram[v] as u64).sum();
            let sum: u64 = values.map(|v| v as u64 * histogram[v] as u64).sum();
            (count > 0).then(|| sum as f64 / count as f64)
        };
        let split = usize::from(threshold) + 1;
        let (dark, light) = (mean(0..split)?, mean(split..256)?);
        let ring = ring(frame, |x, y| gray.at(x, y));
        let dark_border: usize = ring[..split].iter().sum();
        let dark_ground = dark_border * 2 > ring.iter().sum();
        let (paper, glyph) = if dark_ground {
            (dark, light)
        } else {
            (light, dark)
        };
        // 縁の画素のうち、地の側にあるものの、中央値と、中央値からの離れの 90% 点
        let ground = if dark_ground { 0..split } else { split..256 };
        let level = percentile(ground.clone().map(|v| (v, ring[v])), 1, 2)?;
        let mut away = [0usize; 256];
        for v in ground {
            away[v.abs_diff(level)] += ring[v];
        }
        let spread = percentile(away.iter().copied().enumerate(), 9, 10)? as f64;
        let (level, contrast) = (level as f64, (glyph - paper).abs());
        let faint = (2.0 * spread)
            .max(contrast / 16.0)
            .max(4.0)
            .min(contrast / 4.0);
        let columns = window.x as usize..window.right() as usize;
        let mut ink = Vec::with_capacity(window.area() as usize);
        let mut marked = Vec::with_capacity(window.area() as usize);
        for y in window.y as usize..window.bottom() as usize {
            for &v in &gray.row(y)[columns.clone()] {
                let v = f64::from(v);
                let inked = (v - glyph).abs() < (v - paper).abs();
                ink.push(if inked { 0 } else { 255 });
                marked.push(if inked || (v - level).abs() >= faint {
                    0
                } else {
                    255
                });
            }
        }
        let (width, height) = (window.width as usize, window.height as usize);
        Some(Local {
            window,
            ink: Plane::from_vec(width, height, ink),
            marked: Plane::from_vec(width, height, marked),
        })
    }

    /// ページの座標の矩形を、窓の座標にする。
    fn local(&self, r: Rect) -> Rect {
        Rect::new(r.x - self.window.x, r.y - self.window.y, r.width, r.height)
    }

    /// ページの座標の画素 `(x, y)` (窓の中) が、地でない画素 ([`Local::marked`]) か。
    pub(super) fn marked_at(&self, x: usize, y: usize) -> bool {
        let (left, top) = (self.window.x as usize, self.window.y as usize);
        self.marked.at(x - left, y - top) == 0
    }
}

/// 矩形 `area` の縁の画素の、値 `value(x, y)` ごとの数。
fn ring(area: Rect, value: impl Fn(usize, usize) -> u8) -> [usize; 256] {
    let mut histogram = [0usize; 256];
    for (x, y) in border(area) {
        histogram[usize::from(value(x, y))] += 1;
    }
    histogram
}

/// 矩形 `area` の縁の画素 (1 つずつ)。
pub(super) fn border(area: Rect) -> impl Iterator<Item = (usize, usize)> {
    let (xs, ys) = (
        area.x as usize..area.right() as usize,
        area.y as usize..area.bottom() as usize,
    );
    let on_edge = move |&(x, y): &(usize, usize)| {
        x == xs.start || x + 1 == xs.end || y == ys.start || y + 1 == ys.end
    };
    let (xs, ys) = (
        area.x as usize..area.right() as usize,
        area.y as usize..area.bottom() as usize,
    );
    ys.flat_map(move |y| xs.clone().map(move |x| (x, y)))
        .filter(on_edge)
}

/// 値と数の並び (値の小さい順) の、小さいほうから `numerator / denominator` の位置の値。数の合計が
/// 0 なら `None`。
fn percentile(
    counts: impl Iterator<Item = (usize, usize)> + Clone,
    numerator: usize,
    denominator: usize,
) -> Option<usize> {
    let total: usize = counts.clone().map(|(_, n)| n).sum();
    let mut seen = 0;
    let mut reached = |n: usize| {
        seen += n;
        n > 0 && seen * denominator >= total * numerator
    };
    counts
        .into_iter()
        .find(|&(_, n)| reached(n))
        .map(|(v, _)| v)
}

/// 枠の地の色と、本文のインクの色。色で、地でも列の字でもない画素を見分ける。
///
/// グレーの面では、地と同じ明るさの色の字 (灰色の地の緑の字、赤い地の青い字) は地に見え、本文と
/// 同じ明るさの別の色の画 (黒い字に接した青い罫) は本文のインクに見える。検出モデルは色を見るので、
/// そういう字にも枠を出し、出さないこともある。行末の字を探すときに、色で確かめる。
///
/// 列の字とその縁のにじみの色は、地の色と本文のインクの色を結ぶ線分の近くにある (字の縁では、
/// 2 つの色が混ざる)。線分から離れた色の画素は、地でも列の字でもない。
///
/// 扱うのは、単色の字の列だけ。色を変えた字が混じる列では、少ないほうの色の字の画素が、色の
/// 見積もりを動かす (その列でだけ通る色ができる) ので、色が決まらないものとして、列を延ばさない。
pub(super) struct Tint<'a> {
    /// 検出モデルに渡すのと同じ、8 bit の BGR の画像。
    image: &'a Image,
    /// 地の色 (地の画素の、チャネルごとの中央値)。
    ground: [f64; 3],
    /// 本文のインクの色 (本文のインクの画素のうち、地から遠い側の画素の色)。
    ink: [f64; 3],
    /// 線分から離れていると数える、離れの下限。
    limit: f64,
}

impl<'a> Tint<'a> {
    /// 画像 `image` (8 bit の BGR) の、地の画素 `paper` (枠の縁の、明暗で地と決めた画素) と、本文の
    /// インクの画素 `inked` から、地の色と本文のインクの色を決める。色が決まらなければ `None`。
    ///
    /// - 地の色は、地の画素の、チャネルごとの中央値。地の画素の半分以上が、その色の近く ([`TINT`]
    ///   まで) にあること。離れの下限は、地の画素の離れの 90% 点の 2 倍 (地の色のむら)。8 以上、
    ///   [`TINT`] 以下。
    /// - 本文のインクの色は、画素の色そのものから選ぶ。インクの画素のチャネルごとの中央値へ仮の
    ///   線分を引き、その近く (離れが下限に満たない) にある画素を、線分に沿った位置の順に並べて、
    ///   地から遠い側の 90% 点の画素の色を採る (字の縁の、地と混ざった色ではなく、字の中の色)。
    ///   線分は、その色へ引き直す。
    /// - 引き直した線分から、下限以上に離れたインクの画素が、1/20 を越える列は、単色の字の列では
    ///   ない (色を変えた字、濃淡が線分から外れて散らばる字)。色が決まらない。
    pub(super) fn new(
        image: &'a Image,
        paper: &[(usize, usize)],
        inked: &[(usize, usize)],
    ) -> Option<Tint<'a>> {
        let pixel = |x: usize, y: usize| &image.row(y as u32)[3 * x..3 * x + 3];
        let median = |pixels: &[(usize, usize)], c: usize| {
            let mut counts = [0usize; 256];
            for &(x, y) in pixels {
                counts[usize::from(pixel(x, y)[c])] += 1;
            }
            percentile(counts.into_iter().enumerate(), 1, 2).map(|v| v as f64)
        };
        let mut tint = Tint {
            image,
            ground: [median(paper, 0)?, median(paper, 1)?, median(paper, 2)?],
            ink: [median(inked, 0)?, median(inked, 1)?, median(inked, 2)?],
            limit: TINT,
        };
        let away = |tint: &Tint, pixels: &[(usize, usize)]| {
            let mut counts = [0usize; 256];
            for &(x, y) in pixels {
                counts[tint.away(tint.color(x, y)).min(255.0) as usize] += 1;
            }
            counts
        };
        let uneven = away(&tint, paper);
        if percentile(uneven.into_iter().enumerate(), 1, 2)? as f64 > TINT {
            return None;
        }
        let spread = percentile(uneven.into_iter().enumerate(), 9, 10)? as f64;
        tint.limit = (2.0 * spread).clamp(8.0, TINT);
        let placed = |&(x, y): &(usize, usize)| {
            let color = tint.color(x, y);
            (tint.place(color), color)
        };
        // 仮の線分の先 (中央値の色より地から遠い側) は、切らずに延ばして測る。字の中の色は、
        // 縁の色 (中央値になりうる) より先にある
        let on_line = |&(_, color): &(f64, [f64; 3])| tint.off(color, f64::INFINITY) < tint.limit;
        let mut placed: Vec<_> = inked.iter().map(placed).filter(on_line).collect();
        placed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (place, color) = *placed.get(placed.len().checked_sub(1)? * 9 / 10)?;
        if place <= 0.0 {
            return None;
        }
        tint.ink = color;
        let shades = away(&tint, inked);
        let off: usize = shades[tint.limit.ceil() as usize..].iter().sum();
        (off * 20 <= inked.len()).then_some(tint)
    }

    /// 画素 `(x, y)` の色。
    fn color(&self, x: usize, y: usize) -> [f64; 3] {
        let pixel = &self.image.row(y as u32)[3 * x..3 * x + 3];
        [0, 1, 2].map(|c| f64::from(pixel[c]))
    }

    /// 色 `color` を、地の色と本文のインクの色を結ぶ直線に直交に射影した点の、直線に沿った位置。
    /// 地の色が 0、本文のインクの色が 1。2 つの色が同じなら 0。
    fn place(&self, color: [f64; 3]) -> f64 {
        let along = [0, 1, 2].map(|c| self.ink[c] - self.ground[c]);
        let length: f64 = along.iter().map(|v| v * v).sum();
        let offset: f64 = (0..3).map(|c| (color[c] - self.ground[c]) * along[c]).sum();
        if length > 0.0 { offset / length } else { 0.0 }
    }

    /// 色 `color` の、地の色と本文のインクの色を結ぶ線分からの離れ。色を線分に直交に射影した点との、
    /// チャネルごとの差の最大。線分は、両端を長さの 1/4 ずつ延ばす (地より少し明るい画素、インクより
    /// 少し濃い画素)。
    fn away(&self, color: [f64; 3]) -> f64 {
        self.off(color, 1.25)
    }

    /// 色 `color` の、地の色から本文のインクの色へ向かう線分からの離れ。線分は、地の側を長さの
    /// 1/4 だけ延ばし、インクの側を、位置 `reach` (インクの色が 1) まで取る。
    fn off(&self, color: [f64; 3], reach: f64) -> f64 {
        let t = self.place(color).clamp(-0.25, reach);
        (0..3)
            .map(|c| (color[c] - self.ground[c] - t * (self.ink[c] - self.ground[c])).abs())
            .fold(0.0, f64::max)
    }

    /// 画素 `(x, y)` の色が、地の色でも、本文のインクの色でも、その間の色でもないか。
    pub(super) fn differs(&self, x: usize, y: usize) -> bool {
        self.away(self.color(x, y)) >= self.limit
    }
}
/// 行末まで延ばした縦書きの列の枠。
pub(super) struct Tail {
    /// 延ばした後の枠 (ページの座標)。
    pub frame: Rect,
    /// 取り込んだ行末の字のインクの外接矩形 (ページの座標)。
    mark: Rect,
    /// 新しく枠に入る範囲 (ページの座標)。検出の枠の下端から、延ばした枠の下端まで。
    grown: Rect,
    /// 延ばす前の枠 (ページの中に切った検出の枠)。地と字の明るさは、この枠の画素で決める
    /// ([`Local::new`])。
    column: Rect,
    /// 行末の字を探した窓 (ページの座標)。
    window: Rect,
    /// 窓の画素ごとの、行末の字のインクとその縁のにじみ (インクの画素から、にじみの幅の中の画素)
    /// に入るかどうか。
    around: Vec<bool>,
    /// 色で確かめた列の、地の色・本文のインクの色・線分から離れていると数える下限 ([`Tint`])。
    /// 色の無いページは `None`。
    shades: Option<([f64; 3], [f64; 3], f64)>,
}

impl Tail {
    /// 取り込んだ行末の字のインクの外接矩形 (ページの座標)。
    ///
    /// 延ばした先が句読点かは、読みで確かめる (画素からは、句読点と、同じ大きさの印を
    /// 見分けられない)。
    pub(super) fn mark(&self) -> Rect {
        self.mark
    }

    /// 枠 `other` が、この列に新しく入る範囲に重なるか。重なるなら、列を延ばすと、重なりの画素が、
    /// 延ばした列と枠 `other` の両方に入る。
    ///
    /// 重なりの中身は見ない。検出が枠を出した所は、その枠の行のものとして扱う (グレーで地と同じ
    /// 明るさの色の字のように、画素の明るさからは地と見分けられない字もある)。
    pub(super) fn reaches(&self, other: Rect) -> bool {
        other.intersection(&self.grown).is_some()
    }

    /// 枠 `other` (ページの座標) の中の、地でない画素が、どれも、延ばした枠 ([`Tail::frame`]) の中の、
    /// 行末の字のインクとその縁のにじみ (インクの画素から、にじみの幅の中の画素) にあるか。枠が
    /// ページの外なら偽。
    ///
    /// 検出が行末の字に別の枠を出したとき、その枠の行が、この列に入る字のほかに何も持たないかを
    /// 確かめる。枠にしか入っていない画 (別の字、別の印、離れた数画素の点、本文の字の画) が 1 つでも
    /// あれば偽。
    ///
    /// 地でない画素は、[`find`] と同じに見分ける。明暗は、延ばす前の枠の画素で決めた地と字の明るさで
    /// 分け ([`Local`])、色のあるページ (`colors`。[`find`] に渡したのと同じ画像) では、色が地とも
    /// 本文のインクとも違う画素も数える ([`Tint`])。枠 `other` の画素は、[`find`] が見た窓の外に
    /// あっても、地とはみなさずに見分ける。
    pub(super) fn holds_only_the_mark(
        &self,
        gray: &Plane,
        colors: Option<&Image>,
        other: Rect,
    ) -> bool {
        let Some(area) = other.intersection(&gray.bounds()) else {
            return false;
        };
        let Some(local) = Local::new(gray, self.column, area) else {
            return false;
        };
        let tint = match (colors, self.shades) {
            (Some(image), Some((ground, ink, limit))) => Some(Tint {
                image,
                ground,
                ink,
                limit,
            }),
            (None, None) => None,
            // 色を見たかどうかが、行末の字を探したときと違う
            _ => return false,
        };
        let (left, top) = (area.x as usize, area.y as usize);
        (0..area.height as usize).all(|dy| {
            (0..area.width as usize).all(|dx| {
                let (x, y) = (left + dx, top + dy);
                let tinted = tint.as_ref().is_some_and(|tint| tint.differs(x, y));
                let ground = local.marked.at(dx, dy) != 0 && !tinted;
                ground || self.takes(x, y)
            })
        })
    }

    /// ページの画素 `(x, y)` が、延ばした枠の中の、行末の字のインクとその縁のにじみにあるか。
    fn takes(&self, x: usize, y: usize) -> bool {
        let inside = |r: Rect| {
            (r.x as usize..r.right() as usize).contains(&x)
                && (r.y as usize..r.bottom() as usize).contains(&y)
        };
        let (window, width) = (self.window, self.window.width as usize);
        inside(self.frame)
            && inside(window)
            && self.around[(y - window.y as usize) * width + x - window.x as usize]
    }
}

/// 縦書きの列の枠 `frame` を、行末の小さい字まで延ばす。延ばす所が無ければ `None`。
///
/// 枠の中のグレーからインクを決め ([`Local`])、本文のインク ([`own_ink`]) の行ごとのインクの数から、
/// 升目の周期と位相を取る ([`grid`])。インクの上下の広がりが足りない列 (字が 1 つの列) と、字の間の
/// 余白が同じ周期で繰り返さない列は、升目に区切れないので、行末を探さない。
///
/// 行末の字は、升目のインクのつながり ([`blob`]) が、小さい字 1 つぶんに収まるもの ([`small`])。
///
/// 1. 枠の下端にかかるインクが小さい字で、枠の下へ続いているなら、枠はその字の途中か、字の画と画の
///    間で終わっている。その字の下まで延ばす。インクは、本文の下端がある升目のインク (升目の上の
///    境の近くの空いた行から数える) と、枠の最後の行で終わるインクの行の連なりの、2 通りに取る
///    (升目の境の近くで切れた字は、前の升目に数わることがある)。
/// 2. そうでなければ、本文の下端は大きい字にある。枠の下端がその字の画を切っていれば、枠の最後の
///    行のインクにつながる画素 (画の残り) を、本文に数える。残りが周期の 1/4 を超えるなら、行末が
///    決まらないので、何もしない。
/// 3. 2 の本文の下から、次の升目の下の境までのインクが小さい字なら、その字の下まで延ばす。升目は
///    1 つだけ見る。升目は、枠の中の本文の下端から決める (2 の画の残りが升目の境を越えても、
///    その先の升目へは進まない)。本文の最後の字と同じ升目に残る、離れた小さい画 (枠が「！」の棒と
///    点の間で終わったときの点) も、ここで取る。小さい字が無ければ、延ばさない (画の残りだけを
///    足しても字は増えないので、足した画が列の字かを、読みで確かめられない)。
///
/// 新しく枠に入る行 (検出の枠の下端から、足したインクの下端まで) の、枠の幅の中に、足したインクと
/// その縁のにじみのほかの、地でない画素がまとまってあるときは、延ばさない (別のラベルやルビ。
/// インクより薄い字も数える)。`colors` (検出モデルに渡すのと同じ、8 bit の BGR の画像。色の無い
/// ページは `None`) があれば、色でも確かめる ([`Tint`])。グレーでは地に見えて、色が地とも本文の
/// インクとも違う画素を、地でない画素に数える。足すインクの色が本文のインクの色と違うときは、
/// 延ばさない。色を変えた字が混じる列は、本文のインクの色が決まらないので、延ばさない。
///
/// 足す画が、ほかの画の一部でないことを、つながりで確かめる。
///
/// - 行末の字と、その縁のにじみから、地でない画素をどの向きにもたどったつながりは、全体が、枠の
///   幅の中の、小さい字 1 つぶんに収まること (列の脇を上へ延びる罫の先、字に接した薄い線)。その
///   インクには、本文と同じ色の画素が、字と数える数だけまとまった所があり、別の色の画素が
///   まとまっては無いこと (離れた数画素の点、枠の下端が色の境で切った 2 色の印)。インクに
///   囲まれた画素 (輪郭の中の、色の付いた中身) も、別の色の画素に数える。
/// - 画の残りは、インクをどの向きにたどっても、本文の最後の字の升目と、枠の幅の中にあること。
///   新しく枠に入る画素からたどったインクに、別の色の画素がまとまっては無いこと (枠の下端が色の
///   境で切った画)。画の残りと、その縁のにじみから、地でない画素をたどったつながりも、最後の字の
///   升目と、枠の幅の中にあり、画の残りの下へ、にじみの幅の 2 倍を越えて続かないこと (枠の外から
///   来て、最後の画のにじみの中を通る罫。枠の縁をまたぐ所だけ薄い罫。升目より上へ続く薄い罫。
///   画の残りから下へ続く薄い線)。最後の字が、前の字と薄い画素でつながる列は、見分けられないので、
///   延ばさない。
///
/// 枠の下端は、行末の字の下に、枠の上の余白と同じだけ足した所にする。余白は、足したインクのほかの
/// 地でない画素の手前と、ページの下端で止める。字の位置 (升目の左下、中央) は問わない。全角の
/// 句読点は升目の左下、半角の句読点は中央寄りにある。
///
/// `hint` は、1 字ずつの検出の枠をまとめた列の、枠の並びから測った字送り。あれば、升目の周期の
/// 候補に足す ([`cells`])。
pub(super) fn find(
    gray: &Plane,
    colors: Option<&Image>,
    frame: Rect,
    hint: Option<u32>,
) -> Option<Tail> {
    let page = gray.bounds();
    let frame = frame.intersection(&page)?;
    // 窓は、枠の左右と上に 1 画素 (枠のすぐ外のインクを見る) と、下に次の升目が入る長さを足す
    let (left, top) = (frame.x.saturating_sub(1), frame.y.saturating_sub(1));
    let right = (frame.right() + 1).min(page.right());
    let bottom = (frame.bottom() + u64::from(frame.width) * u64::from(REACH)).min(page.bottom());
    let window = Rect::new(
        left,
        top,
        (right - u64::from(left)) as u32,
        (bottom - u64::from(top)) as u32,
    );
    let local = Local::new(gray, frame, window)?;
    let inner = local.local(frame);
    let body = own_ink(&local.ink, inner, Direction::Vertical);
    let width = body.width as usize;
    if !COLUMN_WIDTHS.contains(&width) {
        return None;
    }
    let xs = body.x as usize..body.right() as usize;
    let columns = inner.x as usize..inner.right() as usize;
    let ink = &local.ink;
    let inked = |y: usize, xs: Range<usize>| ink.row(y)[xs].iter().filter(|&&v| v == 0).count();
    let rows: Vec<usize> = (0..ink.height).map(|y| inked(y, xs.clone())).collect();
    let (start, bottom) = (body.y as usize, body.bottom() as usize);
    let (pitch, phase) = cells(&rows[start..bottom], width, hint)?;
    // 本文の下端がある升目の、下の境と上の境。字のインクは、境を radius までは越えてよい
    let radius = (pitch / 9).max(1);
    let past = (bottom - radius).saturating_sub(start + phase);
    let boundary = start + phase + past.div_ceil(pitch) * pitch;
    let edge = boundary.saturating_sub(pitch);
    let limit = inner.bottom() as usize;
    // 本文の最後の字の升目の、上の端 (字のインクが上の境を越える分を含む)
    let floor = edge.saturating_sub(radius);
    let size = ink.width * ink.height;
    let position = |at: usize| (at % ink.width, at / ink.width);
    let dark: Vec<bool> = ink.data.iter().map(|&v| v == 0).collect();
    let inside = |across: &Range<usize>| columns.start <= across.start && across.end <= columns.end;
    let is_mark = |b: &Blob| small(ink, b, pitch, width, &columns);
    // 升目のインクは、上の境の近くの最初の空いた行の後から数える (前の字のインクが境を越える分)
    let near = floor..(edge + radius + 1).min(bottom);
    let top = near.clone().find(|&y| rows[y] == 0);
    let top = top.and_then(|blank| (blank..bottom).find(|&y| rows[y] > 0));
    let cell = top.and_then(|top| blob(ink, top..boundary, &xs));
    // 枠の最後の行で終わる、インクの行の連なり
    let run = (bottom == limit).then(|| {
        let above = rows[start..bottom].iter().rev();
        let top = bottom - above.take_while(|&&n| n > 0).count();
        blob(ink, top..bottom, &xs)
    });
    let cut = [cell, run.flatten()].into_iter().flatten();
    let cut = cut.into_iter().find(|b| is_mark(b) && b.rows.end > limit);
    let (rest, mark) = match cut {
        Some(mark) => (None, mark),
        None => {
            // 枠の下端が画を切っているときは、その画の残りを本文に入れる。切られた画は、本文の
            // 大きい字 (枠の最後の行まで、周期の半分を越えて続くインクの行) のもの。枠の最後の行で
            // 終わる短い連なりは、行末の字の候補で、候補にならなかったもの (列の脇を上へ延びる罫の、
            // 曲がった先など) は、画の残りにもしない
            let trailing = rows[start..bottom].iter().rev();
            let tall = trailing.take_while(|&&n| n > 0).count() > pitch / 2;
            if bottom == limit && !tall {
                return None;
            }
            let rest = (bottom == limit)
                .then(|| blob(ink, bottom - 1..bottom, &xs))
                .flatten();
            // 画の残りは、本文の最後の字の画。インクをどの向きにもたどったつながりが、枠の幅の
            // 外へ出るもの (別の行の画、横から入る罫) と、最後の字の升目より上へ続くもの (列の脇を
            // 上へ延びる罫) は、字の画ではない
            let end = rest.as_ref().map_or(bottom, |b| b.rows.end);
            let stray = |b: &Blob| {
                let seeds = (0..size).filter(|&at| b.pixels[at]);
                let stroke = joined(&dark, ink.width, seeds, 0);
                extent(&stroke, ink.width)
                    .is_some_and(|(across, down)| !inside(&across) || down.start < floor)
            };
            if rest.as_ref().is_some_and(stray) || end - bottom > pitch / 4 {
                return None;
            }
            // 行末の字が無ければ、延ばさない。画の残りだけを足しても字は増えないので、足した画が
            // 列の字かを、読みで確かめられない
            let next = blob(ink, end..boundary + pitch, &xs).filter(|b| is_mark(b))?;
            (rest, next)
        }
    };
    // 足したインクと、その縁のにじみ (インクの画素から、にじみの幅の中の画素)
    let halo = (pitch / 16).max(1);
    let content = rest
        .iter()
        .fold(mark.rows.end, |end, b| end.max(b.rows.end));
    let beside = |blob: Option<&Blob>| {
        let mut mask = vec![false; size];
        let pixels = blob.iter().flat_map(|b| b.pixels.iter().enumerate());
        for (at, _) in pixels.filter(|(_, p)| **p) {
            spread(&mut mask, ink.width, position(at), halo);
        }
        mask
    };
    // 画の残りのつながりは、枠の最後の行のインクを含む。本文のインクが枠の最後の行で終わるときの、
    // すぐ下の縁のにじみも、ここに入る
    let (by_rest, by_mark) = (beside(rest.as_ref()), beside(Some(&mark)));
    let known: Vec<bool> = (0..size).map(|at| by_rest[at] || by_mark[at]).collect();
    let smallest = (pitch / 16).max(2);
    let speck = smallest * smallest;
    // 色。窓の画素 (x, y) の、ページの中の位置
    let on_page = |(x, y): (usize, usize)| (window.x as usize + x, window.y as usize + y);
    // 色のあるページで、地の色と本文のインクの色が決まらないときは、色を確かめられないので、
    // 延ばさない。本文のインクの色は、行末の字の画素を除いて決める (枠の下端が行末の字を切って
    // いると、字の上の側が枠の中にある。字の色を、本文の色の見積もりに混ぜない)
    let tint = match colors {
        Some(image) => {
            let body = (start..bottom).flat_map(|y| xs.clone().map(move |x| (x, y)));
            let inked =
                body.filter(|&(x, y)| dark[y * ink.width + x] && !mark.pixels[y * ink.width + x]);
            let inked: Vec<_> = inked.map(on_page).collect();
            // 地の色は、枠の縁の画素のうち、明暗で地と決めたものから取る (縁が字にかかる枠で、字の
            // 画素を地の色のむらに数えない)
            let paper = border(inner).filter(|&(x, y)| local.marked.at(x, y) != 0);
            let paper: Vec<_> = paper.map(on_page).collect();
            Some(Tint::new(image, &paper, &inked)?)
        }
        None => None,
    };
    // 本文のインクの色でない画素
    let another = |(x, y): (usize, usize)| {
        let (x, y) = on_page((x, y));
        tint.as_ref().is_some_and(|tint| tint.differs(x, y))
    };
    // 地でない画素。グレーでは地に見えても、色が地とも本文のインクとも違う画素を含む
    let stands: Vec<bool> = (0..size)
        .map(position)
        .map(|(x, y)| {
            let tinted = tint.as_ref().is_some_and(|tint| {
                let (x, y) = on_page((x, y));
                tint.differs(x, y)
            });
            local.marked.at(x, y) == 0 || tinted
        })
        .collect();
    // 画の残りのうち、新しく枠に入る画素と、そこからインクをどの向きにもたどったつながりは、本文の
    // インクと同じ色であること。本文の最後の画に接した別の色の罫は、グレーでは、枠の下端が切った
    // 画の残りに見える。枠の下端が色の境で切った画は、枠の中の側が別の色。つながりのインクに
    // 囲まれた画素 (最後の字に接した輪郭の中の、色の付いた中身) も数える
    if let Some(rest) = &rest {
        let seeds = (limit * ink.width..size).filter(|&at| rest.pixels[at]);
        let stroke = joined(&dark, ink.width, seeds, 0);
        if let Some((across, down)) = extent(&stroke, ink.width) {
            let hollow = enclosed(ink, &across, &down);
            let other = |at: &usize| (stroke[*at] || hollow[*at]) && another(position(*at));
            if (0..size).filter(other).count() >= speck {
                return None;
            }
        }
    }
    // 行末の字と、その縁のにじみから、地でない画素をどの向きにもたどったつながり (字に接した薄い画、
    // 色の違う画、検出の枠の中の画を含む) は、全体が、小さい字 1 つぶんであること
    {
        let seeds = (0..size).filter(|&at| by_mark[at]);
        let island = joined(&stands, ink.width, seeds, 0);
        let (across, down) = extent(&island, ink.width)?;
        // 枠の幅の中にあり、にじみの幅を足した小さい字の大きさに収まる
        let (wide, tall) = (width / 2 + 2 * halo, pitch / 2 + 2 * halo);
        if !inside(&across) || across.len() > wide || down.len() > tall {
            return None;
        }
        // つながりのインクには、本文と同じ色の画素が、字と数える数だけまとまった所があり (離れた
        // 数画素の点は、字ではない)、別の色の画素は、まとまっては無い。検出の枠の中にある画素も、
        // インクに囲まれた画素 (輪郭の中の、色の付いた中身) も数える。インクの外の縁の色のにじみは、
        // 数えない
        let hollow = enclosed(ink, &across, &down);
        let own: Vec<bool> = (0..size)
            .map(|at| island[at] && dark[at] && !another(position(at)))
            .collect();
        let other =
            |at: &usize| ((island[*at] && dark[*at]) || hollow[*at]) && another(position(*at));
        if largest(&own, ink.width) < speck || (0..size).filter(other).count() >= speck {
            return None;
        }
    }
    // 画の残りと、その縁のにじみから、地でない画素をどの向きにもたどったつながり (本文の最後の字と、
    // 字に接した薄い画、色の違う画) は、枠の幅の中の、最後の字の升目にあり、画の残りの下へ、
    // にじみの幅の 2 倍を越えて続かないこと。枠の外から来て、最後の画のにじみの中を通る罫、
    // 升目より上へ続く薄い罫、画の残りから下へ続く薄い線は、字の画ではない。最後の字が、前の字と
    // 薄い画素でつながる列 (字の間に地の行が無い列) は、見分けられないので、延ばさない
    if let Some(rest) = &rest {
        let seeds = (0..size).filter(|&at| by_rest[at]);
        let island = joined(&stands, ink.width, seeds, 0);
        let (across, down) = extent(&island, ink.width)?;
        if !inside(&across) || down.start < floor || down.end > rest.rows.end + 2 * halo {
            return None;
        }
    }
    // 新しく枠に入る行の、枠の幅の中の、足したインクとそのにじみのほかの、地でない画素
    let foreign = |y: usize| {
        let marked = |x: &usize| stands[y * ink.width + *x] && !known[y * ink.width + *x];
        columns.clone().filter(marked).count()
    };
    if (limit..content).map(foreign).sum::<usize>() >= speck {
        return None;
    }
    // 下の余白は、枠の上の余白と同じだけ (足したインクの縁のにじみの幅は、上の余白が無くても取る)。
    // ほかの地でない画素の手前で止める
    let margin = ((body.y - inner.y) as usize).max(halo);
    let blank = (content..ink.height)
        .take(margin)
        .take_while(|&y| foreign(y) == 0)
        .count();
    let reached = ((content + blank) as u64).max(inner.bottom());
    let extended = Rect::new(
        frame.x,
        frame.y,
        frame.width,
        (reached - u64::from(inner.y)) as u32,
    );
    let grown = Rect::new(
        frame.x,
        frame.bottom() as u32,
        frame.width,
        extended.height - frame.height,
    );
    // 検出が行末の字に別の枠を出したときに、その枠の中身を確かめるために、字のインクとにじみと、
    // 地と字の見分け方を残す ([`Tail::holds_only_the_mark`])
    let shades = tint.map(|tint| (tint.ground, tint.ink, tint.limit));
    Some(Tail {
        frame: extended,
        mark: Rect::new(
            window.x + mark.columns.start as u32,
            window.y + mark.rows.start as u32,
            mark.columns.len() as u32,
            mark.rows.len() as u32,
        ),
        grown,
        column: frame,
        window,
        around: by_mark,
        shades,
    })
}

/// 本文のインクの行ごとのインクの数 `rows` (本文の幅 `width` の中) から、升目の周期と位相を取る
/// ([`grid`])。
///
/// `hint` (1 字ずつの枠をまとめた列の、枠の並びから測った字送り) があれば、その 7/8 倍から 3/2 倍
/// までの周期も試し、[`grid`] と同じ決まり (字の間の余白が最もそろう周期) で採る。字送りの広い列の
/// 周期は、[`grid`] が試す範囲 (本文の幅の 7/5 倍まで) を超える。枠の並びから測った字送りは、縦に
/// 伸びた枠が混じると短めになる。
fn cells(rows: &[usize], width: usize, hint: Option<u32>) -> Option<(usize, usize)> {
    let found = grid(rows, width);
    let Some(hint) = hint else {
        return found;
    };
    let first = rows.iter().position(|&v| v > 0)?;
    let last = rows.iter().rposition(|&v| v > 0)?;
    if last - first < 2 * width {
        return found;
    }
    let hint = hint as usize;
    let tried = found.map(|(pitch, _)| pitch).into_iter();
    let mut best: Option<(f64, usize, usize)> = None;
    for pitch in tried.chain(hint * 7 / 8..=hint * 3 / 2) {
        // 谷の浅い周期は、字の間の余白がそろっていない ([`grid`] と同じ)
        let Some(fold) = fold(rows, first..last + 1, pitch, width / 2)
            .filter(|fold| fold.valley <= 1.8 * fold.mean)
        else {
            continue;
        };
        if best.is_none_or(|(score, _, _)| fold.sharpness > score) {
            best = Some((fold.sharpness, pitch, fold.phase));
        }
    }
    best.map(|(_, pitch, phase)| (pitch, phase)).or(found)
}

/// 面 `ink` の、列 `across`・行 `down` の矩形の中の、インクでない画素のうち、インクに囲まれたもの
/// (矩形のすぐ外から、インクを通らずに、上下左右へ進んで届かない画素)。
fn enclosed(ink: &Plane, across: &Range<usize>, down: &Range<usize>) -> Vec<bool> {
    let (width, height) = (ink.width, ink.height);
    // 矩形を 1 画素広げた範囲 (面の中) を、縁から塗る
    let xs = across.start.saturating_sub(1)..(across.end + 1).min(width);
    let ys = down.start.saturating_sub(1)..(down.end + 1).min(height);
    let open = |x: usize, y: usize| ink.at(x, y) != 0;
    let mut reached = vec![false; width * height];
    let mut stack = Vec::new();
    for y in ys.clone() {
        for x in xs.clone() {
            let on_edge = x == xs.start || x + 1 == xs.end || y == ys.start || y + 1 == ys.end;
            if on_edge && open(x, y) {
                reached[y * width + x] = true;
                stack.push((x, y));
            }
        }
    }
    while let Some((x, y)) = stack.pop() {
        let around = [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ];
        for (nx, ny) in around {
            let within = xs.contains(&nx) && ys.contains(&ny);
            if within && open(nx, ny) && !reached[ny * width + nx] {
                reached[ny * width + nx] = true;
                stack.push((nx, ny));
            }
        }
    }
    let mut hollow = vec![false; width * height];
    for y in down.clone() {
        for x in across.clone() {
            hollow[y * width + x] = open(x, y) && !reached[y * width + x];
        }
    }
    hollow
}
/// 画素ごとの真偽 `mask` (幅 `width`) の真の画素のうち、画素 `seeds` から (斜めを含めて) つながる
/// もの。行 `floor` より上へはたどらない。真でない `seeds` は数えない。
fn joined(
    mask: &[bool],
    width: usize,
    seeds: impl Iterator<Item = usize>,
    floor: usize,
) -> Vec<bool> {
    let height = mask.len() / width;
    let mut reached = vec![false; mask.len()];
    let mut stack: Vec<_> = seeds
        .filter(|&at| mask[at] && at / width >= floor)
        .collect();
    for &at in &stack {
        reached[at] = true;
    }
    while let Some(at) = stack.pop() {
        let (x, y) = (at % width, at / width);
        for ny in y.saturating_sub(1).max(floor)..(y + 2).min(height) {
            for nx in x.saturating_sub(1)..(x + 2).min(width) {
                let next = ny * width + nx;
                if mask[next] && !reached[next] {
                    reached[next] = true;
                    stack.push(next);
                }
            }
        }
    }
    reached
}
/// 画素ごとの真偽 `mask` (幅 `width`) の真の画素の、(斜めを含めて) つながったまとまりのうち、
/// 最も大きいものの画素の数。
fn largest(mask: &[bool], width: usize) -> usize {
    let mut left = mask.to_vec();
    let mut most = 0;
    while let Some(seed) = left.iter().position(|&p| p) {
        let piece = joined(mask, width, std::iter::once(seed), 0);
        most = most.max(piece.iter().filter(|&&p| p).count());
        for (left, piece) in left.iter_mut().zip(&piece) {
            *left &= !piece;
        }
    }
    most
}
/// 画素ごとの真偽 `mask` (幅 `width`) の、真の画素の外接の、列の範囲と行の範囲。真の画素が
/// 無ければ `None`。
fn extent(mask: &[bool], width: usize) -> Option<(Range<usize>, Range<usize>)> {
    let spots = || (0..mask.len()).filter(|&at| mask[at]);
    let (xs, ys) = (spots().map(|at| at % width), spots().map(|at| at / width));
    let across = xs.clone().min()?..xs.max()? + 1;
    let down = ys.clone().min()?..ys.max()? + 1;
    Some((across, down))
}
/// 画素ごとの真偽 `mask` (幅 `width`) の、画素 `(x, y)` から上下左右に `halo` 画素までを、真にする。
fn spread(mask: &mut [bool], width: usize, (x, y): (usize, usize), halo: usize) {
    let height = mask.len() / width;
    for ny in y.saturating_sub(halo)..(y + halo + 1).min(height) {
        let row = ny * width;
        mask[row + x.saturating_sub(halo)..row + (x + halo + 1).min(width)].fill(true);
    }
}

/// 面のインクのつながり。
struct Blob {
    /// 外接の列の範囲。
    columns: Range<usize>,
    /// 外接の行の範囲。
    rows: Range<usize>,
    /// 面の画素ごとの、つながりに入るかどうか。
    pixels: Vec<bool>,
}

/// 行の範囲 `ys` の、列 `xs` の中のインクと、そこから (斜めを含めて) つながるインク。行 `ys` の始まり
/// より上へはたどらない。インクが無ければ `None`。
///
/// 範囲の中のインクは、つながっていなくても、まとめて 1 つに数える (「：」のように画が離れた字も
/// ある)。範囲の外へは、つながる画素だけをたどる (下へ払う読点は、升目の下の境を少し越える。
/// 本文の列の外へ曲がる画もある)。
fn blob(ink: &Plane, ys: Range<usize>, xs: &Range<usize>) -> Option<Blob> {
    let (width, height) = (ink.width, ink.height);
    let floor = ys.start;
    let mut pixels = vec![false; width * height];
    let mut stack = Vec::new();
    for y in floor..ys.end.min(height) {
        for x in xs.clone().filter(|&x| ink.at(x, y) == 0) {
            pixels[y * width + x] = true;
            stack.push((x, y));
        }
    }
    let (mut left, mut right, mut top, mut bottom) = (width, 0, height, 0);
    while let Some((x, y)) = stack.pop() {
        (left, right) = (left.min(x), right.max(x + 1));
        (top, bottom) = (top.min(y), bottom.max(y + 1));
        for ny in y.saturating_sub(1).max(floor)..(y + 2).min(height) {
            for nx in x.saturating_sub(1)..(x + 2).min(width) {
                if !pixels[ny * width + nx] && ink.at(nx, ny) == 0 {
                    pixels[ny * width + nx] = true;
                    stack.push((nx, ny));
                }
            }
        }
    }
    (bottom > top).then_some(Blob {
        columns: left..right,
        rows: top..bottom,
        pixels,
    })
}

/// つながり `blob` が、行末の小さい字か。
///
/// - 高さが周期 `pitch` の 1/2 以下、幅が本文の幅 `body` の 1/2 以下で、どちらも周期の 1/16
///   (2 以上) 以上。次の字へつながる画、升目に散らばる点 (点線)、罫は、大きさで外れる。
/// - 枠の列 `frame` に収まる。
/// - 同じ行の、枠の列の中に、つながりのほかのインクが無い (隣の列やルビと並ぶ字、つながらない
///   別の画)。
fn small(ink: &Plane, blob: &Blob, pitch: usize, body: usize, frame: &Range<usize>) -> bool {
    let smallest = (pitch / 16).max(2);
    let (width, height) = (blob.columns.len(), blob.rows.len());
    let alone = |y: usize| {
        frame
            .clone()
            .all(|x| (ink.at(x, y) == 0) == blob.pixels[y * ink.width + x])
    };
    height <= pitch / 2
        && width <= body / 2
        && height >= smallest
        && width >= smallest
        && frame.start <= blob.columns.start
        && blob.columns.end <= frame.end
        && blob.rows.clone().all(alone)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Lines;

    /// 色の無いページの [`find`]。
    fn find_gray(gray: &Plane, frame: Rect) -> Option<Tail> {
        find(gray, None, frame, None)
    }

    /// 色の無いページの [`crate::detector::arrange`]。
    fn arrange(bounds: &[Rect], gray: &Plane, binary: &Plane, include_ruby: bool) -> Lines {
        crate::detector::arrange(bounds, gray, None, binary, include_ruby)
    }

    /// 升目の中の字。
    #[derive(Clone, Copy, PartialEq)]
    enum Glyph {
        /// 升目を埋める字
        Full,
        /// 横書きの位置の全角の句読点 (升目の左下)
        Low,
        /// 半角の句読点 (升目の下の中央)
        Mid,
        /// 縦書き用の位置の句読点 (升目の右上)
        High,
        /// 升目の左下から、下の境を 4 画素越えて払う読点
        Hang,
        /// 上下に並ぶ 2 つの点 (コロン)
        Colon,
        /// 字の無い升目
        Blank,
        /// 升目の上と下に 1 つずつある点 (升目の周期の半分の間隔で並ぶ点線)
        Dots,
        /// 升目を横切る罫
        Rule,
    }
    use Glyph::{Blank, Colon, Dots, Full, Hang, High, Low, Mid, Rule};

    /// 幅 20・高さ 20 の升目を上から並べた列を、幅 40 のページの x 10 から描く。ページの上に 10 行の
    /// 余白がある。升目の中の画素は、[`crate::vertical_marks`] の試験の列と同じ。
    fn column(glyphs: &[Glyph], paper: u8, ink: u8) -> Plane {
        let (width, height) = (40, 10 + 20 * glyphs.len() + 10);
        let mut p = Plane::from_vec(width, height, vec![paper; width * height]);
        let mut fill = |cell: usize, xs: Range<usize>, ys: Range<usize>| {
            for y in ys {
                let row = (10 + cell * 20 + y) * width + 10;
                p.data[row + xs.start..row + xs.end].fill(ink);
            }
        };
        for (cell, glyph) in glyphs.iter().enumerate() {
            match glyph {
                Full => fill(cell, 1..19, 2..19),
                Low => fill(cell, 2..6, 13..17),
                Mid => fill(cell, 8..11, 14..17),
                High => fill(cell, 14..18, 2..6),
                Hang => fill(cell, 2..6, 14..24),
                Colon => {
                    fill(cell, 8..11, 8..11);
                    fill(cell, 8..11, 13..16);
                }
                Blank => {}
                Dots => {
                    fill(cell, 2..5, 3..6);
                    fill(cell, 2..5, 13..16);
                }
                Rule => fill(cell, 0..20, 14..16),
            }
        }
        p
    }

    /// ページの矩形 `(x の範囲, y の範囲)` を、値 `value` で塗る。
    fn paint(page: &mut Plane, xs: Range<usize>, ys: Range<usize>, value: u8) {
        for y in ys {
            page.data[y * page.width + xs.start..y * page.width + xs.end].fill(value);
        }
    }

    /// 上から `cells` 個の升目のインクを囲む、検出の枠 (インクの外に 4 画素の余白)。
    fn frame_of(cells: usize) -> Rect {
        Rect::new(7, 8, 26, 20 * cells as u32 + 5)
    }

    #[test]
    fn the_pitch_of_gathered_frames_finds_the_cells_of_a_wide_pitch_column() {
        // 升目の周期 30 の 4 字の列 (本文の幅 18 の 5/3 倍。[`grid`] が探すのは幅の 7/5 倍まで) の、
        // 次の升目の左下に句読点がある
        let mut page = Plane::from_vec(40, 200, vec![245; 40 * 200]);
        for k in 0..4 {
            paint(&mut page, 11..29, 12 + 30 * k..29 + 30 * k, 15);
        }
        paint(&mut page, 12..16, 143..147, 15);
        let frame = Rect::new(7, 8, 26, 115);
        assert!(find(&page, None, frame, None).is_none());
        // 枠の並びから測った字送りを候補に足すと、升目に区切れて、句読点まで延びる
        let tail = find(&page, None, frame, Some(30)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 143, 4, 4));
        // 測った字送りが短め (縦に伸びた枠が混じる列) でも、その 3/2 倍までの周期を試す
        assert!(find(&page, None, frame, Some(24)).is_some());
    }

    #[test]
    fn a_small_mark_in_the_next_cell_becomes_the_end_of_the_column() {
        for (paper, ink) in [(245, 15), (20, 235), (128, 235), (128, 20)] {
            for (mark, expected) in [
                (Low, Rect::new(12, 103, 4, 4)),
                (Mid, Rect::new(18, 104, 3, 3)),
                // 画が離れた字は、まとめて 1 つの字
                (Colon, Rect::new(18, 98, 3, 8)),
            ] {
                let page = column(&[Full, Full, Full, Full, mark], paper, ink);
                let tail = find_gray(&page, frame_of(4)).unwrap();
                assert_eq!(tail.mark(), expected, "{paper} {ink}");
                // 枠の下端は、字の下に、上の余白 (4 画素) を足した所
                let bottom = expected.bottom() as u32 + 4;
                assert_eq!(tail.frame, Rect::new(7, 8, 26, bottom - 8));
            }
        }
    }

    #[test]
    fn the_rows_added_to_the_frame_hold_nothing_but_the_added_ink() {
        // 本文と行末の字の間の、新しく枠に入る行に、薄い字 (170) の横書きのラベルがある。インクでは
        // ないが、地でもないので、延ばさない
        let mut label = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut label, 18..28, 96..100, 170);
        assert!(find_gray(&label, frame_of(4)).is_none());
        // 行末の字の横 (枠の幅の中) の薄い字も同じ
        let mut beside = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut beside, 22..30, 102..108, 170);
        assert!(find_gray(&beside, frame_of(4)).is_none());
        // 枠の下端 (y 89) が切った画の残り (x 12..16、y 89..93) を入れる行に、離れた濃い画がある。
        // 画の残りのつながりは、枠の最後の行の横画 (x 11..29) を含むが、その幅の中の画も別のもの
        let mut page = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut page, 12..16, 89..93, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 81)).is_some());
        paint(&mut page, 24..27, 90..93, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 81)).is_none());
    }

    #[test]
    fn a_mark_that_hangs_below_its_cell_is_followed_to_its_end() {
        // 下へ払う読点 (y 104..114) は、升目の下の境 (y 110) を越える
        let page = column(&[Full, Full, Full, Full, Hang], 245, 15);
        let tail = find_gray(&page, frame_of(4)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 104, 4, 10));
        assert_eq!(tail.frame.bottom(), 118);
        // 境を越えて、周期の半分より長く続く画は、行末の字ではない
        let mut long = page.clone();
        paint(&mut long, 12..16, 114..116, 15);
        assert!(find_gray(&long, frame_of(4)).is_none());
        // 境の下の、つながらない画 (次の字の画) は、字に数えない。枠の下端は、その画の手前で止まる
        let mut apart = column(&[Full, Full, Full, Full, Blank, Blank], 245, 15);
        paint(&mut apart, 12..14, 108..112, 15);
        paint(&mut apart, 16..18, 112..115, 15);
        let tail = find_gray(&apart, frame_of(4)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 108, 2, 4));
        assert_eq!(tail.frame.bottom(), 112);
        // 境をたどった行の、枠の幅の中にほかの画がある
        paint(&mut apart, 16..18, 111..112, 15);
        assert!(find_gray(&apart, frame_of(4)).is_none());
        // 本文の列 (x 11..29) の外へ 1 画素曲がる払い。境の下で曲がるものと、境の手前で曲がるもの
        for top in [108, 105] {
            let mut bent = column(&[Full, Full, Full, Full, Blank, Blank], 245, 15);
            paint(&mut bent, 11..13, top..top + 2, 15);
            paint(&mut bent, 10..12, top + 2..top + 4, 15);
            let tail = find_gray(&bent, frame_of(4)).unwrap();
            assert_eq!(tail.mark(), Rect::new(10, top as u32, 3, 4));
            assert_eq!(tail.frame.bottom(), top as u64 + 8);
        }
    }

    #[test]
    fn a_column_that_ends_inside_its_frame_is_left_alone() {
        // 行末の字まで枠に入っている列と、次の升目に字の無い列
        let whole = column(&[Full, Full, Full, Full, Low], 245, 15);
        assert!(find_gray(&whole, frame_of(5)).is_none());
        let plain = column(&[Full, Full, Full, Full, Blank], 245, 15);
        assert!(find_gray(&plain, frame_of(4)).is_none());
        // 字の無いページと、ページの外の枠
        let blank = Plane::from_vec(40, 120, vec![245; 40 * 120]);
        assert!(find_gray(&blank, frame_of(4)).is_none());
        assert!(find_gray(&whole, Rect::new(40, 0, 10, 60)).is_none());
    }

    #[test]
    fn only_one_small_mark_alone_in_the_next_cell_is_taken() {
        let after = |glyphs: &[Glyph]| {
            let mut all = vec![Full; 4];
            all.extend_from_slice(glyphs);
            find_gray(&column(&all, 245, 15), frame_of(4)).is_some()
        };
        assert!(after(&[Low]));
        // 次の字 (大きい字)、升目に散らばる点、升目を横切る罫
        assert!(!after(&[Full]));
        assert!(!after(&[Dots]));
        assert!(!after(&[Rule]));
        // 1 升あいた先の字は、この列の行末ではない。次の升目のすぐ下から始まる字も同じ
        assert!(!after(&[Blank, Low]));
        let mut below = column(&[Full, Full, Full, Full, Blank, Blank], 245, 15);
        paint(&mut below, 12..16, 111..114, 15);
        assert!(find_gray(&below, frame_of(4)).is_none());
        // 行末の字の次の升目に字が続いても、見るのは 1 升だけ
        assert!(after(&[Low, Low]));
        let two = column(&[Full, Full, Full, Full, Low, Low], 245, 15);
        assert_eq!(find_gray(&two, frame_of(4)).unwrap().frame.bottom(), 111);
        // 升目の下の境をまたいで次の字へ続く画
        let mut joined = column(&[Full, Full, Full, Full, Low, Full], 245, 15);
        paint(&mut joined, 12..16, 107..113, 15);
        assert!(find_gray(&joined, frame_of(4)).is_none());
        // 同じ行の、枠の幅の中にあるほかのインク (隣の列やルビ)
        let mut beside = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut beside, 31..33, 100..108, 15);
        assert!(find_gray(&beside, frame_of(4)).is_none());
        // 本文と小さい字の間の、新しく枠に入る行にあるほかのインク (別のラベルやルビ)
        let mut between = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut between, 30..33, 96..99, 15);
        assert!(find_gray(&between, frame_of(4)).is_none());
        // 1 画素の点は字にしない
        let mut speck = column(&[Full, Full, Full, Full, Blank], 245, 15);
        speck.data[104 * 40 + 13] = 15;
        assert!(find_gray(&speck, frame_of(4)).is_none());
    }

    #[test]
    fn a_column_that_cannot_be_cut_into_cells_is_left_alone() {
        // 字が 1 つの列は、升目の周期が決まらない。字が 2 つあれば、字の間から決まる
        let single = column(&[Full, Low], 245, 15);
        assert!(find_gray(&single, frame_of(1)).is_none());
        let pair = column(&[Full, Full, Low], 245, 15);
        assert!(find_gray(&pair, frame_of(2)).is_some());
        // 塗り面は升目に区切れない
        let mut solid = column(&[Blank, Blank, Blank, Blank, Low], 245, 15);
        paint(&mut solid, 11..29, 12..89, 15);
        assert!(find_gray(&solid, frame_of(4)).is_none());
        // 細い列 (本文の幅が 8 未満) は、次の升目に小さい字があっても見ない。升目の周期は 8
        // (字の高さ 6)、小さい字は 2 × 2
        let narrow = |width: usize| {
            let mut page = Plane::from_vec(40, 120, vec![245; 40 * 120]);
            for cell in 0..8 {
                paint(&mut page, 16..16 + width, 12 + cell * 8..18 + cell * 8, 15);
            }
            paint(&mut page, 16..18, 80..82, 15);
            find_gray(&page, Rect::new(13, 9, width as u32 + 6, 70))
        };
        assert_eq!(narrow(8).unwrap().mark(), Rect::new(16, 80, 2, 2));
        assert!(narrow(7).is_none());
    }

    #[test]
    fn a_mark_cut_by_the_end_of_the_frame_is_taken_whole() {
        // 縦書き用の位置の句読点 (升目の右上) を、枠の下端が途中で切っている
        let page = column(&[Full, Full, Full, Full, High], 245, 15);
        let cut = Rect::new(7, 8, 26, 86);
        let tail = find_gray(&page, cut).unwrap();
        assert_eq!(tail.mark(), Rect::new(24, 92, 4, 4));
        // 句読点の下端 (y 96) に、上の余白を足す
        assert_eq!(tail.frame, Rect::new(7, 8, 26, 92));
        // 大きい字を切っている枠は、そのまま
        let page = column(&[Full, Full, Full, Full, Full], 245, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 90)).is_none());
        // 画が離れた字 (コロン。点は y 98..101 と 103..106)。下の点を切っている枠と、点と点の間で
        // 終わる枠。どちらも、上の点と下の点が同じ字に入る
        let page = column(&[Full, Full, Full, Full, Colon], 245, 15);
        for height in [96, 94] {
            let tail = find_gray(&page, Rect::new(7, 8, 26, height)).unwrap();
            assert_eq!(tail.mark(), Rect::new(18, 98, 3, 8), "{height}");
            assert_eq!(tail.frame, Rect::new(7, 8, 26, 102));
            // 上の点だけを囲む枠は、検出の枠の中にあって、新しく入る範囲に重ならない
            assert!(!tail.reaches(Rect::new(16, 96, 8, 6)));
            assert!(tail.reaches(Rect::new(16, 96, 8, 12)));
        }
        // 升目の境 (y 90) のすぐ下から始まる句点 (y 90..94) の、最初の 1 行だけを含む枠。本文の
        // 下端は境の近くなので、升目は前の字のものに数わるが、枠の最後の行のインクの連なりは句点
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 12..16, 90..94, 15);
        let tail = find_gray(&page, Rect::new(7, 8, 26, 83)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 90, 4, 4));
        assert_eq!(tail.frame, Rect::new(7, 8, 26, 90));
    }

    #[test]
    fn a_small_stroke_left_in_the_cell_of_the_last_glyph_is_taken() {
        // 「！」の棒 (y 92..102) と点 (y 104..107) の間で終わる枠。棒と点を合わせると小さい字では
        // ないが、枠の下に残った点は小さいので、列に入れる
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 18..21, 92..102, 15);
        paint(&mut page, 18..21, 104..107, 15);
        let tail = find_gray(&page, Rect::new(7, 8, 26, 95)).unwrap();
        assert_eq!(tail.mark(), Rect::new(18, 104, 3, 3));
        assert_eq!(tail.frame.bottom(), 111);
        // 「！」の全部が枠の外 (枠は y 92 まで) にあれば、小さい字ではないので、延ばさない
        assert!(find_gray(&page, Rect::new(7, 8, 26, 84)).is_none());
    }

    #[test]
    fn only_ink_joined_to_the_last_row_of_the_frame_is_the_rest_of_a_cut_stroke() {
        // 枠の最後の行 (y 93) で終わる句読点の下に、つながらない横の画 (y 94..97) がある。画の行は
        // 続いているが、句読点の残りではないので、枠は延びない
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 24..28, 92..94, 15);
        paint(&mut page, 11..21, 94..97, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 86)).is_none());
        // つながっていても同じ。枠の最後の行で終わる短い連なり (句読点の大きさ) は、行末の字の候補で、
        // 画の残りにはしない。つながった全体は、小さい字の大きさではない
        paint(&mut page, 20..25, 94..95, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 86)).is_none());
        // 枠の幅 (x 7..33) の外へ続く画は、別の行の画かもしれない。句読点の角に斜めに接する横の画
        // (x 28..40) があっても、枠は延びない
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 24..28, 92..94, 15);
        paint(&mut page, 28..40, 94..97, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 86)).is_none());
        // 枠の幅の中で終わる画なら、句読点と合わせて、枠の下端が切った小さい字
        paint(&mut page, 33..40, 94..97, 245);
        let tail = find_gray(&page, Rect::new(7, 8, 26, 86)).unwrap();
        assert_eq!(tail.mark(), Rect::new(24, 92, 9, 5));
    }

    #[test]
    fn the_rest_of_a_cut_stroke_does_not_move_the_search_to_the_cell_after() {
        // 枠の下端 (y 89) が、最後の字から下へ 4 画素続く画を切っている。画の残りは升目の境 (y 90) を
        // 越えるが、行末の字を探すのは、その升目 (y 90..110) まで。次の升目の小さい字は採らない。
        // 画の残りだけでは、延ばさない (字が増えない延長は、読みで確かめられない)
        let mut page = column(&[Full, Full, Full, Full, Blank, Low], 245, 15);
        paint(&mut page, 12..16, 89..93, 15);
        assert!(find_gray(&page, Rect::new(7, 8, 26, 81)).is_none());
        // 同じ升目に小さい字があれば、画の残りと合わせて採る
        let mut page = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut page, 12..16, 89..93, 15);
        let tail = find_gray(&page, Rect::new(7, 8, 26, 81)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 103, 4, 4));
        assert_eq!(tail.frame, Rect::new(7, 8, 26, 103));
    }

    #[test]
    fn the_margin_below_the_mark_stops_at_the_next_ink_and_at_the_page() {
        // 行末の字の 2 行下の、列の右 (枠の幅の中) に、別の行のインクがある
        let mut page = column(&[Full, Full, Full, Full, Low, Blank], 245, 15);
        paint(&mut page, 29..33, 109..112, 15);
        let tail = find_gray(&page, frame_of(4)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 103, 4, 4));
        assert_eq!(tail.frame.bottom(), 109);
        // ページの下端
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let mut cropped = page.clone();
        cropped.height = 109;
        cropped.data.truncate(40 * 109);
        let tail = find_gray(&cropped, frame_of(4)).unwrap();
        assert_eq!(tail.frame.bottom(), 109);
    }

    #[test]
    fn the_ink_is_decided_inside_the_frame_whatever_the_page_looks_like() {
        // 暗いページ (20) の中の明るい面 (240) に、暗い字 (15) の列。面は枠より 2 画素ずつ広い
        let column_page = column(&[Full, Full, Full, Full, Low], 240, 15);
        let mut page = Plane::from_vec(80, 140, vec![20; 80 * 140]);
        for y in 0..column_page.height {
            for x in 5..35 {
                page.data[(y + 10) * 80 + x + 20] = column_page.at(x, y);
            }
        }
        let frame = Rect::new(27, 18, 26, 85);
        let tail = find_gray(&page, frame).unwrap();
        assert_eq!(tail.mark(), Rect::new(32, 113, 4, 4));
        assert_eq!(tail.frame, Rect::new(27, 18, 26, 103));
        // 面が行末の字のすぐ下 (同じ升目の中) で終わると、その下はページの地で、面の地と明暗が逆。
        // 升目のインクが小さい字に収まらないので、延ばさない
        paint(&mut page, 0..80, 118..140, 20);
        assert_eq!(page.at(33, 115), 15);
        assert!(find_gray(&page, frame).is_none());
        // 枠の画素が 1 つの明るさだけなら、地と字を分けられない
        let flat = Plane::from_vec(80, 140, vec![20; 80 * 140]);
        assert!(Local::new(&flat, frame, frame).is_none());
        assert!(find_gray(&flat, frame).is_none());
    }

    #[test]
    fn pixels_away_from_the_ground_are_marked_above_its_unevenness() {
        // 地 245、字 15 の枠。地でない画素の下限は、地と字の差 (230) の 1/16
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let marked = |page: &Plane, value: u8| {
            let mut page = page.clone();
            page.data[105 * 40 + 20] = value;
            let local = Local::new(&page, frame_of(4), page.bounds()).unwrap();
            (local.ink.at(20, 105) == 0, local.marked.at(20, 105) == 0)
        };
        assert_eq!(marked(&page, 245), (false, false));
        assert_eq!(marked(&page, 232), (false, false));
        assert_eq!(marked(&page, 230), (false, true));
        assert_eq!(marked(&page, 131), (false, true));
        assert_eq!(marked(&page, 129), (true, true));
        // 地にむらがある枠 (1 行おきに 245 と 225) では、下限が、むら (20) の 2 倍に上がる。
        // 地の明るさは、縁の画素の中央値の 225
        let mut uneven = page.clone();
        for y in (0..uneven.height).step_by(2) {
            for x in 0..40 {
                if uneven.at(x, y) == 245 {
                    uneven.data[y * 40 + x] = 225;
                }
            }
        }
        assert_eq!(marked(&uneven, 215), (false, false));
        assert_eq!(marked(&uneven, 187), (false, false));
        assert_eq!(marked(&uneven, 185), (false, true));
    }

    /// 暗い画素をインクにした、ページの二値の画像。
    fn binary_of(page: &Plane) -> Plane {
        page.map(|v| if v < 128 { 0 } else { 255 })
    }

    /// [`arrange`] が返す行の枠。
    fn lines_of(frames: &[Rect], page: &Plane) -> Vec<Rect> {
        let lines = arrange(frames, page, &binary_of(page), true);
        assert_eq!(lines.layout.detected, frames);
        assert_eq!(lines.layout.lines.len(), lines.candidates.len());
        lines.layout.lines
    }

    /// [`lines_of`] の枠を、上の端の順に並べたもの (読む順を問わない試験)。
    fn sorted_lines_of(frames: &[Rect], page: &Plane) -> Vec<Rect> {
        let mut lines = lines_of(frames, page);
        lines.sort_by_key(|r| (r.y, r.x));
        lines
    }

    #[test]
    fn a_frame_that_ends_on_the_ink_takes_the_soft_edge_below_it() {
        // 上の余白の無い枠 (y 12 から)。下の余白は、行末の字の縁のにじみの幅 (1 画素) だけ取る
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let tail = find_gray(&page, Rect::new(7, 12, 26, 81)).unwrap();
        assert_eq!(tail.frame, Rect::new(7, 12, 26, 96));
        // 本文のインクが枠の最後の行 (y 88) で終わり、すぐ下に縁のにじみ (170) の行がある。にじみは、
        // 新しく枠に入る行にあるが、本文の画の縁なので、別の字には数えない
        let mut soft = page.clone();
        paint(&mut soft, 11..29, 89..90, 170);
        let tail = find_gray(&soft, Rect::new(7, 8, 26, 81)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 103, 4, 4));
        // にじみの幅 (1 画素) を越えて続く薄い画は、別の字
        paint(&mut soft, 11..29, 90..91, 170);
        assert!(find_gray(&soft, Rect::new(7, 8, 26, 81)).is_none());
    }

    /// 色を塗る矩形 `(x の範囲, y の範囲)` と、その色 `(b, g, r)`。
    type Patch = ((Range<usize>, Range<usize>), [u8; 3]);

    /// グレーの面 `gray` と同じ明るさで、矩形 `patches` の画素だけが色の付いた画像と、そのグレー。
    /// 色の無い画素は、地の色 `ground` (地の明るさの画素) か、灰色。矩形が重なる画素は、先の矩形の色。
    fn colored(gray: &Plane, ground: [u8; 3], patches: &[Patch]) -> (Image, Plane) {
        let paper = gray.at(0, 0);
        let image = Image::from_fn_u8(
            gray.width as u32,
            gray.height as u32,
            miwake_core::Layout::Bgr,
            |x, y, c| {
                let (x, y) = (x as usize, y as usize);
                let holds = |p: &&Patch| p.0.0.contains(&x) && p.0.1.contains(&y);
                match patches.iter().find(holds) {
                    Some((_, color)) => color[c],
                    None if gray.at(x, y) == paper => ground[c],
                    None => gray.at(x, y),
                }
            },
        )
        .unwrap();
        let seen = crate::gray::to_gray(&image);
        (image, seen)
    }

    /// 矩形が 1 つの [`colored`]。
    fn tinted(
        gray: &Plane,
        ground: [u8; 3],
        patch: (Range<usize>, Range<usize>),
        color: [u8; 3],
    ) -> (Image, Plane) {
        colored(gray, ground, &[(patch, color)])
    }

    #[test]
    fn ink_that_differs_only_in_color_keeps_the_column_from_growing() {
        let (body, extended) = (frame_of(4), Rect::new(7, 8, 26, 103));
        let lines = |gray: &Plane, colors: Option<&Image>| {
            crate::detector::arrange(&[body], gray, colors, &binary_of(gray), true)
                .layout
                .lines
        };
        // 灰色の地 (149) の列。行末の字の右 (枠の幅の中) に、緑 (0, 255, 0) の線。緑は、グレーでは
        // 地と同じ 149 になる
        let page = column(&[Full, Full, Full, Full, Low], 149, 15);
        let (image, gray) = tinted(&page, [149; 3], (18..30, 103..107), [0, 255, 0]);
        assert_eq!(gray, page);
        assert_eq!(lines(&gray, None), [extended]);
        assert_eq!(lines(&gray, Some(&image)), [body]);
        // 赤い地 (R 224・G 96・B 96) の列と、青い線 (R 120・G 120・B 248)。明るさ (134) も、チャネルの
        // 最大と最小の差 (128) も同じで、色相だけが違う
        let page = column(&[Full, Full, Full, Full, Low], 134, 15);
        let (image, gray) = tinted(&page, [96, 96, 224], (18..30, 103..107), [248, 120, 120]);
        assert_eq!(gray, page);
        assert_eq!(lines(&gray, None), [extended]);
        assert_eq!(lines(&gray, Some(&image)), [body]);
        // 色の画が無ければ、色の付いた地でも延びる。行末の字の縁の 1 画素の色のにじみ (サブピクセルの
        // 描画) は、字の縁
        let (image, gray) = tinted(&page, [96, 96, 224], (16..17, 103..107), [96, 96, 255]);
        assert_eq!(lines(&gray, Some(&image)), [extended]);
        let (image, gray) = tinted(&page, [96, 96, 224], (0..0, 0..0), [0; 3]);
        assert_eq!(lines(&gray, Some(&image)), [extended]);
        // 一様な灰色の地 (128) の、弱い色の線 (B 159・G 138・R 97。明るさは 128 で、チャネルの差は
        // 31 まで)。地に色のむらが無ければ、弱い色の違いも数える
        let page = column(&[Full, Full, Full, Full, Low], 128, 15);
        let (image, gray) = tinted(&page, [128; 3], (18..30, 103..107), [159, 138, 97]);
        assert_eq!(gray, page);
        assert_eq!(lines(&gray, None), [extended]);
        assert_eq!(lines(&gray, Some(&image)), [body]);
    }

    #[test]
    fn added_ink_has_the_color_of_the_text() {
        // 本文の最後の行 (y 88) のすぐ下の、青い横の罫 (x 9..31、y 89..91)。グレーでは本文と同じ
        // 暗さ (28) で、枠の下端 (y 89) が切った画の残りに見える。色は、本文の字 (黒) と違う
        let page = column(&[Full, Full, Full, Full, Low], 149, 15);
        let (image, gray) = tinted(&page, [149; 3], (9..31, 89..91), [255, 0, 0]);
        let cut = Rect::new(7, 8, 26, 81);
        let bottom =
            |colors: Option<&Image>| find(&gray, colors, cut, None).map(|t| t.frame.bottom());
        assert_eq!(bottom(None), Some(111));
        assert_eq!(bottom(Some(&image)), None);
        // 本文と同じ色の画の残りは、色を見ても入れる
        let mut page = column(&[Full, Full, Full, Full, Low], 149, 15);
        paint(&mut page, 12..16, 89..91, 15);
        let (image, gray) = tinted(&page, [149; 3], (0..0, 0..0), [0; 3]);
        assert_eq!(
            find(&gray, Some(&image), cut, None).map(|t| t.frame.bottom()),
            Some(111)
        );
        // 枠の下端 (y 95) までの黒い点 (y 92..95) の、すぐ下の青い横の線 (x 22..30、y 95)。点と線を
        // 合わせると小さい字の大きさで、黒い画素のほうが多いが、新しく枠に入る画素は、どれも青い
        let mut page = column(&[Full, Full, Full, Full, Blank], 149, 15);
        paint(&mut page, 24..28, 92..95, 15);
        let (image, gray) = tinted(&page, [149; 3], (22..30, 95..96), [255, 0, 0]);
        let cut = Rect::new(7, 8, 26, 87);
        assert_eq!(
            find(&gray, None, cut, None).map(|t| t.mark()),
            Some(Rect::new(22, 92, 8, 4))
        );
        assert!(find(&gray, Some(&image), cut, None).is_none());
        // 配色が逆の印。青い点 (y 92..95) は検出の枠の中にあり、新しく枠に入るのは、本文と同じ黒の
        // 線 (y 95) だけ。印の色は、枠の中の画素も含めて確かめる
        let mut page = column(&[Full, Full, Full, Full, Blank], 149, 15);
        paint(&mut page, 24..28, 92..95, 28);
        paint(&mut page, 22..30, 95..96, 15);
        let (image, gray) = tinted(&page, [149; 3], (24..28, 92..95), [255, 0, 0]);
        assert!(gray == page);
        assert!(find(&gray, None, cut, None).is_some());
        assert!(find(&gray, Some(&image), cut, None).is_none());
        // 枠の下端 (y 89) が色の境で切った画 (x 26..28)。枠の中 (y 85..89) は赤、枠の下 (y 89..92) は
        // 本文と同じ黒。新しく枠に入る画素は黒いが、つながった画の、枠の中の側は、別の色
        let narrow = Rect::new(7, 8, 22, 81);
        let mut page = column(&[Full, Full, Full, Full, Low], 149, 15);
        paint(&mut page, 23..29, 72..89, 149);
        paint(&mut page, 26..28, 85..92, 15);
        let (image, gray) = tinted(&page, [149; 3], (26..28, 85..89), [0, 0, 255]);
        assert_eq!(
            find(&gray, None, narrow, None).map(|t| t.frame.bottom()),
            Some(111)
        );
        assert!(find(&gray, Some(&image), narrow, None).is_none());
        // 最後の字の横画 (y 88) に接した、黒い輪郭 (x 16..20、y 89..93) の中 (2 × 2) が緑の印。
        // 輪郭は、最後の字とつながって画の残りに見える。輪郭に囲まれた画素の色も数える
        let cut = Rect::new(7, 8, 26, 81);
        let mut page = column(&[Full, Full, Full, Full, Low], 149, 15);
        paint(&mut page, 16..20, 89..93, 15);
        paint(&mut page, 17..19, 90..92, 149);
        let (image, gray) = tinted(&page, [149; 3], (17..19, 90..92), [0, 255, 0]);
        assert!(gray == page);
        assert!(find(&gray, None, cut, None).is_some());
        assert!(find(&gray, Some(&image), cut, None).is_none());
        // 中が地の色の輪は、色を見ても、画の残り
        let (image, gray) = tinted(&page, [149; 3], (0..0, 0..0), [0; 3]);
        assert!(find(&gray, Some(&image), cut, None).is_some());
        // 行末の字が赤 (R 200・G 0・B 0) で、本文が黒。別の印かもしれないので、延ばさない
        let page = column(&[Full, Full, Full, Full, Low], 149, 15);
        let (image, gray) = tinted(&page, [149; 3], (12..16, 103..107), [0, 0, 200]);
        assert!(find(&gray, None, frame_of(4), None).is_some());
        assert!(find(&gray, Some(&image), frame_of(4), None).is_none());
    }

    #[test]
    fn a_stroke_that_runs_up_beside_the_column_is_not_a_mark() {
        // 列の右脇 (本文の列の外、枠の幅の中) を上へ延びる罫 (x 30..34、y 55..95) の、左へ曲がった
        // 先 (x 27..34、y 94..96)。次の升目に入るのは罫の下の端だけで、小さい字の大きさに見える
        let frame = Rect::new(7, 8, 29, 85);
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 30..34, 55..95, 15);
        paint(&mut page, 27..34, 94..96, 15);
        assert!(find_gray(&page, frame).is_none());
        // 枠が、曲がった先の最初の行 (y 94) まで含んでいても同じ。枠の最後の行で終わる短い連なりは、
        // 枠の下端が切った本文の画ではない
        assert!(find_gray(&page, Rect::new(7, 8, 29, 87)).is_none());
        // 罫が 1 行 (y 92) だけ薄くても同じ。インクは切れているが、地ではない
        paint(&mut page, 30..34, 92..93, 170);
        assert!(find_gray(&page, frame).is_none());
        // 罫の全体が薄くても (y 55..93)、幅が 1 画素 (x 31) でも同じ。地でない画素のつながりを、
        // 太さや濃さを問わずにたどる
        paint(&mut page, 30..34, 55..93, 170);
        assert!(find_gray(&page, frame).is_none());
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 31..32, 55..94, 170);
        paint(&mut page, 27..34, 94..96, 15);
        assert!(find_gray(&page, frame).is_none());
        // 罫が無く、先だけなら、小さい字。先に接した薄い画 (y 89..94) が、小さい字の大きさに収まる
        // ときも、小さい字 (字の薄い画と見分けられない)
        let mut page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        paint(&mut page, 27..34, 94..96, 15);
        let tail = find_gray(&page, frame).unwrap();
        assert_eq!(tail.mark(), Rect::new(27, 94, 7, 2));
        paint(&mut page, 30..34, 89..94, 170);
        let tail = find_gray(&page, frame).unwrap();
        assert_eq!(tail.mark(), Rect::new(27, 94, 7, 2));
    }

    #[test]
    fn a_rule_that_enters_the_last_cell_from_the_side_is_not_the_rest_of_a_glyph() {
        // 最後の字は幅が狭く (x 11..23)、その右に、枠の外から来て (y 85、x 26..40)、下へ曲がる罫
        // (x 26..28、y 85..92)。罫は、枠の最後の行 (y 88) を通り、枠の下端が切った画に見える
        // 次の升目には行末の字 (y 103..107) がある。画の残りが字の画でなければ、行末の字があっても
        // 延ばさない
        let frame = Rect::new(7, 8, 22, 81);
        let mut page = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut page, 23..29, 72..89, 245);
        paint(&mut page, 26..40, 85..86, 15);
        paint(&mut page, 26..28, 85..92, 15);
        assert!(find_gray(&page, frame).is_none());
        // 罫が、枠の縁をまたぐ所 (x 28..31) だけ薄くても同じ
        paint(&mut page, 28..31, 85..86, 170);
        assert!(find_gray(&page, frame).is_none());
        // 枠の外へ続かない画 (x 26..28、y 85..92) は、最後の字の升目の中の画の残り
        paint(&mut page, 28..40, 85..86, 245);
        let tail = find_gray(&page, frame).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 103, 4, 4));
        assert_eq!(tail.frame.bottom(), 111);
        // その画から上へ、字の後ろを通って続く薄い罫 (x 26..28、y 50..85)。画は、罫の濃い先で、
        // 最後の字の升目より上へ続く
        for y in 50..85 {
            for x in 26..28 {
                if page.at(x, y) == 245 {
                    paint(&mut page, x..x + 1, y..y + 1, 170);
                }
            }
        }
        assert!(find_gray(&page, frame).is_none());
    }

    #[test]
    fn a_mark_with_a_colored_inside_is_not_a_mark_of_the_text() {
        // 黒い輪郭 (4 × 4) の中 (2 × 2) が緑の印。緑は、グレーでは地と同じ 149 で、インクではない。
        // グレーでは、輪の形の行末の字 (「。」) に見える
        let mut page = column(&[Full, Full, Full, Full, Low], 149, 15);
        paint(&mut page, 13..15, 104..106, 149);
        assert_eq!(find_gray(&page, frame_of(4)).unwrap().frame.bottom(), 111);
        let (image, gray) = tinted(&page, [149; 3], (13..15, 104..106), [0, 255, 0]);
        assert!(gray == page);
        assert!(find(&gray, Some(&image), frame_of(4), None).is_none());
        // 中が地の色の輪は、色を見ても、行末の字
        let (image, gray) = tinted(&page, [149; 3], (0..0, 0..0), [0; 3]);
        let bottom = find(&gray, Some(&image), frame_of(4), None).map(|t| t.frame.bottom());
        assert_eq!(bottom, Some(111));
    }

    #[test]
    fn the_rest_of_a_glyph_does_not_run_on_below_it() {
        // 枠の下端 (y 87) が、最後の字 (y 72..89) を切っている。次の升目に行末の字があれば、字の
        // 残りの 2 行と、行末の字までを、列に入れる
        let frame = Rect::new(7, 8, 26, 79);
        let mut page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let tail = find_gray(&page, frame).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 103, 4, 4));
        assert_eq!(tail.frame.bottom(), 111);
        // 行末の字が無ければ、延ばさない (字の残りだけを足しても、字は増えない)
        let alone = column(&[Full, Full, Full, Full, Blank], 245, 15);
        assert!(find_gray(&alone, frame).is_none());
        // 残りのすぐ下の、縁のにじみ (1 行) は、字の縁
        paint(&mut page, 11..29, 89..90, 170);
        assert_eq!(find_gray(&page, frame).unwrap().frame.bottom(), 111);
        // 残りから下へ続く薄い線 (x 20、y 89..94) は、字の画ではない。線の先 (にじみの先の 3 画素) は、
        // まとまった数に満たないが、残りの下へ続いている
        paint(&mut page, 11..29, 89..90, 245);
        paint(&mut page, 20..21, 89..94, 170);
        assert!(find_gray(&page, frame).is_none());
    }

    #[test]
    fn a_rule_that_passes_under_the_last_glyph_is_not_its_soft_edge() {
        // 枠 (x 10..33) の外から来て、本文の最後の行 (y 88) のすぐ下を通る罫 (y 89、x 0..29)。枠の
        // 中の画素は、どれも最後の画の縁のにじみの幅の中にある
        let frame = Rect::new(10, 8, 23, 81);
        // 薄い罫 (170)
        let clean = column(&[Full, Full, Full, Full, Low], 245, 15);
        assert_eq!(find_gray(&clean, frame).unwrap().frame.bottom(), 111);
        let mut page = clean.clone();
        paint(&mut page, 0..29, 89..90, 170);
        assert!(find_gray(&page, frame).is_none());
        // 枠の幅の中で終わる薄い画 (x 10..29) は、縁のにじみと見分けられない
        paint(&mut page, 0..10, 89..90, 245);
        assert_eq!(find_gray(&page, frame).unwrap().frame.bottom(), 111);
        // 緑の罫。グレーでは、地と同じ 149 になる
        let page = column(&[Full, Full, Full, Full, Low], 149, 15);
        let (image, gray) = tinted(&page, [149; 3], (0..29, 89..90), [0, 255, 0]);
        assert_eq!(gray, page);
        assert_eq!(find(&gray, None, frame, None).unwrap().frame.bottom(), 111);
        assert!(find(&gray, Some(&image), frame, None).is_none());
    }

    #[test]
    fn a_few_stray_pixels_are_not_a_mark() {
        // 次の升目の、離れた 2 つの画素 (12, 98) と (19, 105)。外接の矩形は、小さい字の大きさ
        let mut page = column(&[Full, Full, Full, Full, Blank], 149, 15);
        paint(&mut page, 12..13, 98..99, 15);
        paint(&mut page, 19..20, 105..106, 15);
        assert!(find_gray(&page, frame_of(4)).is_none());
        // 濃い赤と青の画素。どちらも、本文 (黒) の色ではない
        let (red, blue) = ((12..13, 98..99), (19..20, 105..106));
        let patches = [(red, [0, 0, 139]), (blue, [255, 0, 0])];
        let (image, gray) = colored(&page, [149; 3], &patches);
        assert!(find(&gray, Some(&image), frame_of(4), None).is_none());
        // 離れた 4 つの画素も同じ。本文と同じ色の画素は 4 つあるが、まとまっていない
        paint(&mut page, 14..15, 101..102, 15);
        paint(&mut page, 17..18, 99..100, 15);
        assert!(find_gray(&page, frame_of(4)).is_none());
        // 字と数える数 (4 画素) の、つながった画素は、小さい字
        let mut page = column(&[Full, Full, Full, Full, Blank], 149, 15);
        paint(&mut page, 12..14, 98..100, 15);
        let tail = find_gray(&page, frame_of(4)).unwrap();
        assert_eq!(tail.mark(), Rect::new(12, 98, 2, 2));
    }

    #[test]
    fn a_column_of_more_than_one_color_is_not_extended() {
        // 色を変えた字が混じる列は、延ばさない。少ないほうの色の字の画素が、本文の色の見積もりを
        // 動かして、その列でだけ通る色ができる。行末の字の色にかかわらず、検出の枠のままにする
        let cell = |k: usize| (11..29, 12 + 20 * k..29 + 20 * k);
        let mark = || (12..16, 103..107);
        // (色を見ないとき、色を見るとき) に延びるか
        let extends = |page: &Plane, ground: [u8; 3], patches: &[Patch], frame: Rect| {
            let (image, gray) = colored(page, ground, patches);
            let plain = find(&gray, None, frame, None).is_some();
            (plain, find(&gray, Some(&image), frame, None).is_some())
        };
        // 黒い字 3 つと、青い字 (または紺の字) 1 つ。黒い行末の字も、赤・青・暗い赤の行末の字も、
        // 入らない
        let page = column(&[Full, Full, Full, Full, Low], 149, 15);
        let gray = [149; 3];
        for word in [[255, 0, 0], [72, 0, 0]] {
            let patches = [(cell(1), word)];
            assert_eq!(extends(&page, gray, &patches, frame_of(4)), (true, false));
            for last in [[0, 0, 255], [255, 0, 0], [0, 0, 90]] {
                let patches = [(cell(1), word), (mark(), last)];
                assert_eq!(extends(&page, gray, &patches, frame_of(4)), (true, false));
            }
        }
        // 単色の列なら、黒い行末の字は入り、暗い赤は入らない
        assert_eq!(extends(&page, gray, &[], frame_of(4)), (true, true));
        let red = [(mark(), [0, 0, 90])];
        assert_eq!(extends(&page, gray, &red, frame_of(4)), (true, false));
        // 最後の字のすぐ下の、暗い赤の横の罫 (画の残りに見える) も、色の混じる列では入らない
        let rule = [(cell(1), [72, 0, 0]), ((9..31, 89..91), [0, 0, 90])];
        let cut = Rect::new(7, 8, 26, 81);
        assert_eq!(extends(&page, gray, &rule, cut), (true, false));
        // 緑の字 2 つと、赤の字 2 つ (どれも、グレーでは 75)。チャネルごとの中央値の色 (黒) は、
        // どの字にも無い。灰色の行末の字、字と字の間の数画素と同じ色 (暗い黄緑) の行末の字、枠の
        // 下端 (y 94) が切る暗い黄緑の行末の字の、どれも入らない
        let page = column(&[Full, Full, Full, Full, Low], 245, 75);
        let (green, crimson, olive) = ([0, 128, 0], [0, 0, 250], [0, 96, 64]);
        let halves = [
            (cell(0), green),
            (cell(1), green),
            (cell(2), crimson),
            (cell(3), crimson),
        ];
        assert_eq!(
            extends(&page, [245; 3], &halves, frame_of(4)),
            (true, false)
        );
        let mut tipped = halves.to_vec();
        tipped.extend([((27..29, 69..72), olive), (mark(), olive)]);
        assert_eq!(
            extends(&page, [245; 3], &tipped, frame_of(4)),
            (true, false)
        );
        let high = column(&[Full, Full, Full, Full, High], 245, 75);
        let mut clipped = halves.to_vec();
        clipped.push(((24..28, 92..96), olive));
        let cut = Rect::new(7, 8, 26, 86);
        assert_eq!(extends(&high, [245; 3], &clipped, cut), (true, false));
        // 色の地 (B 0・G 240・R 128) の、2 色が半々の列 (どの色も、グレーでは同じ)。行末の字が、
        // チャネルごとの中央値の色 (どの字にも無い色)、先の 2 字の色、先の 2 字の色から少し離れた
        // 色の、どれでも入らない
        let ground = [0, 240, 128];
        for (level, first, second, last) in [
            (97, [0, 100, 128], [200, 0, 248], [0, 0, 128]),
            (97, [0, 100, 128], [200, 0, 248], [0, 100, 128]),
            (99, [0, 100, 135], [240, 57, 128], [0, 108, 121]),
        ] {
            let page = column(&[Full, Full, Full, Full, Low], 179, level);
            let patches = [
                (cell(0), first),
                (cell(1), first),
                (cell(2), second),
                (cell(3), second),
                (mark(), last),
            ];
            let got = extends(&page, ground, &patches, frame_of(4));
            assert_eq!(got, (true, false), "{first:?} {last:?}");
        }
    }

    #[test]
    fn the_colors_of_a_column_come_from_its_ground_and_the_inside_of_its_glyphs() {
        // 本文の色 (灰色 96) から、にじみの幅ほど離れた色 (離れ 7。下限は 8) の字が 1 つある列は、
        // 単色の列。その字の画素は、別の色と数える下限を広げない。本文から 12 離れた色の行末の字は、
        // 入らない
        let cell = |k: usize| (11..29, 12 + 20 * k..29 + 20 * k);
        let mark = || (12..16, 103..107);
        let page = column(&[Full, Full, Full, Full, Low], 240, 96);
        let extends = |page: &Plane, patches: &[Patch], frame: Rect| {
            let (image, gray) = colored(page, [240; 3], patches);
            let plain = find(&gray, None, frame, None).is_some();
            (plain, find(&gray, Some(&image), frame, None).is_some())
        };
        let (near, third) = ([106, 94, 97], [87, 93, 108]);
        assert_eq!(
            extends(&page, &[(cell(1), near)], frame_of(4)),
            (true, true)
        );
        let patches = [(cell(1), near), (mark(), third)];
        assert_eq!(extends(&page, &patches, frame_of(4)), (true, false));
        // 枠の縁が、その字にかかっていても同じ (x 11・y 12 から始まる枠)。地の色のむらは、縁の画素の
        // うち、明暗で地と決めたものから測る (字の画素を、地のむらに数えない)
        let tight = Rect::new(11, 12, 22, 81);
        assert_eq!(extends(&page, &[(cell(0), near)], tight), (true, true));
        let patches = [(cell(0), near), (mark(), third)];
        assert_eq!(extends(&page, &patches, tight), (true, false));
        // 字の縁が広く地と混ざる列 (外周の 3 画素が、被覆率 5/8 の色。字の中は灰色 112)。本文の
        // インクの色は、字の中の色 (地から遠い側の色) に置く。字の中の色に近い行末の字 (離れ 7) は
        // 入る。縁の色に置くと、字の中の色が線分の先に外れて、同じ色の行末の字が入らない
        let mut soft = column(&[Full, Full, Full, Full, Low], 240, 160);
        for k in 0..4 {
            paint(&mut soft, 14..26, 15 + 20 * k..26 + 20 * k, 112);
        }
        let last = (mark(), [102, 112, 112]);
        assert_eq!(
            extends(&soft, std::slice::from_ref(&last), frame_of(4)),
            (true, true)
        );
        // 同じ列の 1 字が、黒に近い別の色 (B 16。縁は B 100・G 90・R 90)。縁の色は灰色の線分の
        // 近くにあるが、字の中の色は外れる。色の混じる列なので、延ばさない
        let inside = ((14..26, 35..46), [16, 0, 0]);
        let other = [inside, (cell(1), [100, 90, 90]), last];
        assert_eq!(extends(&soft, &other, frame_of(4)), (true, false));
    }
    #[test]
    fn the_new_part_of_the_frame_is_what_other_frames_must_not_overlap() {
        // 新しく入る範囲は、検出の枠の下端 (y 93) から、延ばした枠の下端 (y 111) まで × 枠の幅 (x 7..33)
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let tail = find_gray(&page, frame_of(4)).unwrap();
        assert!(tail.reaches(Rect::new(9, 100, 14, 10)));
        assert!(tail.reaches(Rect::new(24, 100, 6, 10)));
        assert!(tail.reaches(Rect::new(0, 110, 40, 5)));
        assert!(!tail.reaches(Rect::new(24, 80, 6, 13)));
        assert!(!tail.reaches(Rect::new(9, 111, 14, 10)));
        assert!(!tail.reaches(Rect::new(33, 100, 6, 10)));
    }

    #[test]
    fn a_column_is_extended_to_a_mark_that_no_frame_holds() {
        let (body, extended) = (frame_of(4), Rect::new(7, 8, 26, 103));
        // 明るいページ、反転されなかった暗いページ (二値の画像では、地がインクになる)
        for (paper, ink) in [(245, 15), (20, 235)] {
            let page = column(&[Full, Full, Full, Full, Low], paper, ink);
            assert_eq!(lines_of(&[body], &page), [extended], "{paper}");
        }
        // 検出の枠が行末の字まで届いている列は、そのまま
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        assert_eq!(lines_of(&[frame_of(5)], &page), [frame_of(5)]);
        // 枠の下端が途中で切った句読点
        let page = column(&[Full, Full, Full, Full, High], 245, 15);
        assert_eq!(
            lines_of(&[Rect::new(7, 8, 26, 86)], &page),
            [Rect::new(7, 8, 26, 92)]
        );
    }

    #[test]
    fn a_column_is_extended_to_a_mark_in_a_frame_that_holds_nothing_else() {
        let (body, extended) = (frame_of(4), Rect::new(7, 8, 26, 103));
        for (paper, ink) in [(245, 15), (20, 235)] {
            let page = column(&[Full, Full, Full, Full, Low], paper, ink);
            // 検出が行末の字だけを囲む枠を出していれば、列を延ばし、その枠の行も残す (外すかは読みで
            // 決める)。上の端が本文の最後の字にかかる枠は、字のほかの画を持つので、その枠の行のまま。
            // 列は延ばさない。枠の並ぶ順は問わない
            let (alone, deep) = (Rect::new(9, 100, 14, 10), Rect::new(9, 80, 14, 30));
            for frames in [[body, alone], [alone, body]] {
                assert_eq!(
                    sorted_lines_of(&frames, &page),
                    [extended, alone],
                    "{paper}"
                );
            }
            for frames in [[body, deep], [deep, body]] {
                assert_eq!(sorted_lines_of(&frames, &page), [body, deep], "{paper}");
            }
        }
        // 枠の下端が途中で切った句読点。その句読点だけを囲む枠があっても、同じに延ばす
        let page = column(&[Full, Full, Full, Full, High], 245, 15);
        let (cut, mark) = (Rect::new(7, 8, 26, 86), Rect::new(22, 90, 8, 8));
        assert_eq!(
            sorted_lines_of(&[cut, mark], &page),
            [Rect::new(7, 8, 26, 92), mark]
        );
    }

    #[test]
    fn a_frame_holds_only_the_mark_when_nothing_else_in_it_differs_from_the_ground() {
        let alone = Rect::new(9, 100, 14, 10);
        for (paper, ink) in [(245, 15), (20, 235)] {
            // 行末の字 (x 12..16、y 103..107) だけを囲む枠と、字にぴったりの枠
            let page = column(&[Full, Full, Full, Full, Low], paper, ink);
            let tail = find_gray(&page, frame_of(4)).unwrap();
            assert!(tail.holds_only_the_mark(&page, None, alone), "{paper}");
            assert!(tail.holds_only_the_mark(&page, None, tail.mark()));
            // 本文の最後の字の画 (y 72..89) にかかる枠
            let deep = Rect::new(9, 80, 14, 30);
            assert!(!tail.holds_only_the_mark(&page, None, deep));
        }
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let holds = |page: &Plane, frame: Rect| {
            let tail = find_gray(page, frame_of(4)).unwrap();
            tail.holds_only_the_mark(page, None, frame)
        };
        // 延ばした枠 (y 8..111) の下にはみ出す、次の升目の字
        let two = column(&[Full, Full, Full, Full, Low, Low], 245, 15);
        assert!(!holds(&two, Rect::new(9, 100, 14, 30)));
        // 字の縁のにじみ (1 画素) の外の、薄い点 1 つ (列は延びる)。インクではないが、地でもない
        let mut speck = page.clone();
        paint(&mut speck, 19..20, 101..102, 170);
        assert!(!holds(&speck, alone));
        // にじみの中の薄い画素は、字の縁
        let mut soft = page.clone();
        paint(&mut soft, 16..17, 103..107, 170);
        assert!(holds(&soft, alone));
        // 行末の字を探した窓 (x 6..34) の外の画。窓の外へ広がる枠の画素も、地とはみなさずに見る
        let mut wide = page.clone();
        paint(&mut wide, 35..38, 103..106, 15);
        assert!(holds(&wide, Rect::new(9, 100, 25, 10)));
        assert!(!holds(&wide, Rect::new(9, 100, 31, 10)));
        // ページの外の枠
        assert!(!holds(&page, Rect::new(40, 100, 10, 10)));
    }

    #[test]
    fn the_frame_of_a_mark_is_checked_in_color_when_the_column_was() {
        // 灰色の地 (149) の列。列の窓 (x 6..34) の外の、緑の線 (x 35..38)。グレーでは地と同じ 149
        let page = column(&[Full, Full, Full, Full, Low], 149, 15);
        let (image, gray) = tinted(&page, [149; 3], (35..38, 103..106), [0, 255, 0]);
        assert_eq!(gray, page);
        let (alone, wide) = (Rect::new(9, 100, 14, 10), Rect::new(9, 100, 31, 10));
        let tail = find(&gray, Some(&image), frame_of(4), None).unwrap();
        assert!(tail.holds_only_the_mark(&gray, Some(&image), alone));
        assert!(!tail.holds_only_the_mark(&gray, Some(&image), wide));
        // 色を見ずに探した列は、色を見ずに確かめる
        let plain = find(&gray, None, frame_of(4), None).unwrap();
        assert!(plain.holds_only_the_mark(&gray, None, wide));
        // 行末の字を探したときと、色を見るかどうかが違えば、確かめられない
        assert!(!plain.holds_only_the_mark(&gray, Some(&image), alone));
        assert!(!tail.holds_only_the_mark(&gray, None, alone));
    }

    #[test]
    fn a_column_extended_to_a_mark_keeps_its_frame_for_the_reading_check() {
        // 行末の字を足した列の候補は、延ばす前の枠を持つ (延ばした先が句読点かを、読みで確かめる)
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let lines = arrange(&[frame_of(4)], &page, &binary_of(&page), true);
        let line = &lines.candidates[0];
        let shorter = line.unextended.as_ref().map(|s| (s.rect, s.cut));
        assert_eq!(line.rect, Rect::new(7, 8, 26, 103));
        assert_eq!(shorter, Some((frame_of(4), false)));
        // 枠の下端 (y 94) が行末の字 (y 92..96) を切っていた列は、そのことも残す
        let page = column(&[Full, Full, Full, Full, High], 245, 15);
        let cut = Rect::new(7, 8, 26, 86);
        let lines = arrange(&[cut], &page, &binary_of(&page), true);
        let line = &lines.candidates[0];
        let shorter = line.unextended.as_ref().map(|s| (s.rect, s.cut));
        assert_eq!(line.rect, Rect::new(7, 8, 26, 92));
        assert_eq!(shorter, Some((cut, true)));
        // 延ばさない列 (行末の字が無い列、枠の下端が最後の字を切っているだけの列) は、検出の枠のまま
        let page = column(&[Full, Full, Full, Full, Blank], 245, 15);
        for frame in [frame_of(4), Rect::new(7, 8, 26, 79)] {
            let lines = arrange(&[frame], &page, &binary_of(&page), true);
            let line = &lines.candidates[0];
            assert_eq!((line.rect, &line.unextended), (frame, &None));
        }
    }

    #[test]
    fn a_column_is_not_extended_into_another_frame() {
        let two = column(&[Full, Full, Full, Full, Low, Low], 245, 15);
        let (body, extended) = (frame_of(4), Rect::new(7, 8, 26, 103));
        // 行末の字の下の字も囲む枠
        let both = Rect::new(9, 100, 14, 30);
        assert_eq!(sorted_lines_of(&[body, both], &two), [body, both]);
        // 下の字だけを囲む枠は、新しく入る範囲 (y 93..111) に重ならない
        let below = Rect::new(9, 120, 14, 10);
        assert_eq!(sorted_lines_of(&[body, below], &two), [extended, below]);
        // 余白だけが重なる枠でも、延ばさない (重なりの中身は見ない)
        let blank = Rect::new(24, 108, 14, 10);
        assert_eq!(sorted_lines_of(&[body, blank], &two), [body, blank]);
        // 2 つの列が、同じ字まで延びようとするとき (延ばした後の枠どうしが重なる)
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let part = Rect::new(7, 29, 26, 64);
        assert!(find_gray(&page, part).is_some());
        assert_eq!(sorted_lines_of(&[body, part], &page), [body, part]);
        // 検出の枠どうしの、もとからの重なり (列の枠の中の薄い字のラベル。y 95..101) は、延長を
        // 止めない。列の枠は、行末の字の最初の行 (y 103) までを含む
        let mut inside = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut inside, 18..30, 95..101, 170);
        let (cut, small) = (Rect::new(7, 8, 26, 96), Rect::new(15, 93, 18, 11));
        assert_eq!(sorted_lines_of(&[cut, small], &inside), [extended, small]);
    }

    #[test]
    fn a_column_with_ruby_is_extended_and_keeps_its_ruby() {
        // 列の右のルビ (x 32..38、y 30..60)。本文の枠は、ルビの左の 1 列を含む
        let mut page = column(&[Full, Full, Full, Full, Low], 245, 15);
        paint(&mut page, 32..38, 30..60, 15);
        let (body, ruby) = (frame_of(4), Rect::new(30, 28, 10, 34));
        let lines = arrange(&[ruby, body], &page, &binary_of(&page), true);
        // 本文の枠は、ルビの始まり (x 32) までで、行末の字の下まで
        assert_eq!(lines.layout.lines, [Rect::new(7, 8, 25, 103)]);
        assert_eq!(lines.candidates[0].ruby, [ruby]);
    }

    #[test]
    fn horizontal_lines_and_frames_without_a_column_are_left_alone() {
        // 横書きの行 (升目の幅 20) と、その右の小さい字
        let mut page = Plane::from_vec(120, 40, vec![245; 120 * 40]);
        for cell in 0..4 {
            paint(&mut page, 11 + cell * 20..29 + cell * 20, 12..29, 15);
        }
        paint(&mut page, 92..96, 23..27, 15);
        let (line, mark) = (Rect::new(7, 8, 85, 25), Rect::new(88, 19, 12, 12));
        assert_eq!(lines_of(&[line], &page), [line]);
        assert_eq!(lines_of(&[line, mark], &page), [line, mark]);
        // 縦の列の下にあっても、列の枠が無ければ、小さい字の枠は行のまま
        let page = column(&[Full, Full, Full, Full, Low], 245, 15);
        let mark = Rect::new(9, 100, 14, 10);
        assert_eq!(lines_of(&[mark], &page), [mark]);
    }
}
