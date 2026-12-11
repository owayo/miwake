//! 暗い背景の反転と二値化。二値の画像は 0 が前景 (文字)、255 が背景。

use std::ops::Range;

use miwake_core::{Image, Layout};
use miwake_ops::components::{Component, Connectivity, connected_components};

use crate::diagnostics::{Binarization, BinarizeMethod, Inversion};
use crate::plane::{Plane, value_at_rank};
use crate::profile::has_multiple_text_rows;

/// 二値の画像の前景 (インク) が表すもの。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ink {
    /// 文字の画。
    Strokes,
    /// 明るい文字のまわりの縁。暗い地のページを反転しなかったときは、局所のしきい値が、文字に近い
    /// 地を前景にする (文字の画は抜ける)。
    Rims,
}

impl Binarization {
    /// 二値の画像のインクが表すもの。Otsu の暗い側が 6 割以上のまま二値化したページは、縁になる。
    pub(crate) fn ink(&self) -> Ink {
        if self.foreground_ratio >= 0.6 {
            Ink::Rims
        } else {
            Ink::Strokes
        }
    }
}

/// Otsu のしきい値。この値以下が暗い側。
pub(crate) fn otsu_threshold(histogram: &[usize; 256], pixels: usize) -> u8 {
    let total = pixels as f64;
    let mut sum_total = 0.0;
    for (i, &count) in histogram.iter().enumerate() {
        sum_total += i as f64 * count as f64;
    }
    let mut sum_bg = 0.0;
    let mut weight_bg = 0.0;
    let mut max_variance = 0.0;
    let mut best = 0u8;
    for (i, &count) in histogram.iter().enumerate() {
        weight_bg += count as f64;
        if weight_bg == 0.0 {
            continue;
        }
        let weight_fg = total - weight_bg;
        if weight_fg == 0.0 {
            break;
        }
        sum_bg += i as f64 * count as f64;
        let mean_bg = sum_bg / weight_bg;
        let mean_fg = (sum_total - sum_bg) / weight_fg;
        let variance = weight_bg * weight_fg * (mean_bg - mean_fg).powi(2);
        if variance > max_variance {
            max_variance = variance;
            best = i as u8;
        }
    }
    best
}

/// 局所のしきい値 (Sauvola) の窓の一辺。
const SAUVOLA_WINDOW: usize = 15;
/// 局所のしきい値 (Sauvola) の感度。
const SAUVOLA_K: f32 = 0.2;
/// 字と地の明るさの差とみなす下限。これより小さい差は、地のむらや丸めの誤差と見る。
const INK_CONTRAST: i32 = 32;
/// その場所の地より暗い字とみなす、明るさの差の下限。丸めの誤差より大きい差。
const DARKER_THAN_GROUND: u8 = 8;
/// その場所の地を測るときに外す、明るい画素のまわりの幅 (縦・横・斜めに数えた画素)。明るい画と
/// 地の混ざった明るさ (にじみや光) の幅。
const BLEED: usize = 3;
/// その場所の地を決めるのに要る、窓の中の地の画素の数の下限。明るい画が詰まって地がほとんど
/// 見えない窓では、地を決めない。
const GROUND_SAMPLES: usize = 32;
/// 地より暗い字の画とみなす、画素のつながり (8 近傍) の画素の数の下限。1〜2 画素の点は字と見ない。
const INK_PIXELS: usize = 5;
/// 枠の内側の面の明るさがそろっているとみなす、面の地 (中央値) からの差の上限。これを超えて地より
/// 暗い画素を、面の上の字と見る。
const FLAT_SPREAD: u8 = 2;
/// 地より暗い字の画とみなす、画素のつながりの縦か横の広がり (画素) の下限。
const INK_EXTENT: usize = 3;
/// JPEG 輝度の DCT を計算する区画の一辺 (画素)。
const JPEG_BLOCK: usize = 8;
/// 明るい画と地の差のうち、地を下回るにじみに許す割合 (8 分の 1)。
const HALO_RATIO: u32 = 8;
/// 地より暗い字を探すときに、手間を減らすために数える区画の一辺。窓の半分より大きいので、
/// まわりの 3 × 3 の区画が窓を含む。
const TILE: usize = SAUVOLA_WINDOW / 2 + 1;
/// 窓の行を縦に足して数える並びの長さ。窓の一辺以上の、まとめて比べやすい長さ。
const WINDOW_LINE: usize = 16;
const _: () = assert!(SAUVOLA_WINDOW <= WINDOW_LINE);
/// 字の画とみなす連結成分の、外接矩形の長い辺の下限。これより小さい成分は点 (光点や句読点)。
const STROKE_EXTENT: u32 = 6;
/// 字の画の連結成分が埋める、外接矩形の割合の上限。明るい面や塗った図形は、これ以上を埋める。
const STROKE_FILL: f64 = 0.65;
/// 字の画の連結成分が埋める、凸包の割合の上限。傾いた面 (菱形・三角・円の板) も、これ以上を埋める。
pub(crate) const STROKE_SOLIDITY: f64 = 0.75;
/// 明るい面とみなす塗りの厚さの下限 (画素)。読めるラベルを載せる面はラベルの字 (高さ 8〜10 画素以上)
/// より厚く、字の画は字の高さの 5 分の 1 ほどより太くならない。成分の画素だけでできた、この一辺の正方形
/// が入る明るい成分だけを、面の候補として見る ([`has_stroke_components`])。判定に使う画像の上の画素の
/// 数で決め、ページの大きさには比例させない (余白を足しただけで、同じ字や面の扱いが変わらないように)。
const SURFACE_SIDE: u32 = 5;

/// 暗い地に明るい文字の画像か。`histogram` は値ごとの画素の数、`threshold` は Otsu のしきい値、
/// `dark` はその暗い側の画素の数。`sums` には、判定のために作った局所のしきい値の窓の和を残す
/// (二値化で使い回す。反転したときは、反転した画素の和に直して使う)。
///
/// 縁 (4 分の 3 以上) と画像の大半 (6 割以上) が Otsu の暗い側にあり、明るい画素が文字に見えれば
/// 真。文字に見えるのは、明るい画素が左右に広がっていない (左右の余白が高さの 2 倍より広い) か、
/// 明るい文字の行が複数あるか、明るい画素が字の画の形 ([`has_light_strokes`]) のとき。最後の
/// 条件が、短い行を積んだ狭いページや縦書きの 1 列を拾う (2 字の行や、帯が 1 字ずつの列は、左右に
/// 離れた塊が 3 つに届かず、行が複数あるとは見ない)。白い紙を囲む黒い枠や、灰色の紙の暗い文字は偽。
/// 条件は、かかる手間の小さい順に確かめる。
fn is_dark_background(
    gray: &Plane,
    histogram: &[usize; 256],
    threshold: u8,
    dark: usize,
    sums: &mut Option<WindowSums>,
) -> bool {
    let (h, w) = (gray.height, gray.width);
    if dark == gray.data.len()
        || (dark as f64) < gray.data.len() as f64 * 0.6
        || !has_dark_border(gray, threshold)
    {
        return false;
    }
    // 明るい画素の外接矩形
    let (mut left, mut right, mut top, mut bottom) = (w, 0, h, 0);
    for y in 0..h {
        for (x, &v) in gray.row(y).iter().enumerate() {
            if v > threshold {
                left = left.min(x);
                right = right.max(x + 1);
                top = top.min(y);
                bottom = y + 1;
            }
        }
    }
    if left >= right {
        return false;
    }
    let padded = w - (right - left) > h.saturating_mul(2);
    padded
        || has_multiple_text_rows(gray, |v| v > threshold)
        || has_light_strokes(
            gray,
            histogram,
            threshold,
            dark,
            (left..right, top..bottom),
            sums,
        )
}

/// 明るい画素が、暗い地の上の字の画の形か。`histogram` は値ごとの画素の数、`threshold` は Otsu の
/// しきい値、`dark` はその暗い側の画素の数、`(xs, ys)` は明るい画素の外接矩形の列と行。`sums` は
/// 局所のしきい値の窓の和 (要るときに作って残す)。
///
/// 字の画は、自分が広がる外接矩形の半分も埋めない (明るい面や紙は埋める)。そのうえで、次をすべて
/// 確かめる。手間の小さい順。
///
/// - 明るい側の中央値が、暗い側の中央値より [`INK_CONTRAST`] 以上明るい (地のむらや丸めの誤差では
///   ない)。
/// - 反転しないときに局所のしきい値が前景にする画に、その場所の地より暗い字が無く
///   ([`darker_ink`])、明るい画素に囲まれた面 (枠の内側) の地より暗い字も無い
///   ([`has_framed_ink`])。反転すると、そういう字は地と同じ側に移って消える。明るい画のまわりの
///   JPEG のにじみは、字と見ない ([`is_halo`])。
/// - 明るい画素の連結成分が字の画の形で、塗りの面の中に暗い字が無い ([`has_stroke_components`])。
fn has_light_strokes(
    gray: &Plane,
    histogram: &[usize; 256],
    threshold: u8,
    dark: usize,
    (xs, ys): (Range<usize>, Range<usize>),
    sums: &mut Option<WindowSums>,
) -> bool {
    let light = gray.data.len() - dark;
    if light * 2 >= xs.len() * ys.len() {
        return false;
    }
    let at = |rank: usize| value_at_rank(histogram, rank).map_or(0, i32::from);
    let dark_median = at(dark.div_ceil(2));
    let light_median = at(dark + light.div_ceil(2));
    if light_median - dark_median < INK_CONTRAST {
        return false;
    }
    let ground = ground_pixels(gray, threshold, xs.clone(), ys.clone());
    let ground_level = dark_median as u8;
    let ringing_ground = match darker_ink(gray, threshold, ground_level, &ground, sums) {
        DarkInk::None => None,
        DarkInk::Ringing
            if sums
                .get_or_insert_with(|| WindowSums::new(gray))
                .has_single_ground(threshold, ground_level) =>
        {
            Some(ground_level)
        }
        DarkInk::Ringing | DarkInk::Stroke => return false,
    };
    !has_framed_ink(
        gray,
        threshold,
        ringing_ground,
        &ground,
        (xs.clone(), ys.clone()),
        sums,
    ) && has_stroke_components(gray, threshold, light, (xs, ys), sums)
}

/// 明るい画素に囲まれた暗い側の面 (枠や字の画の内側) のうち、明るさのそろった面に、その面の地より
/// 暗い字があるか。`threshold` は Otsu のしきい値、`ground` は地の画素の明るさ ([`ground_pixels`])、
/// `(xs, ys)` は明るい画素の外接矩形の列と行。`sums` は局所のしきい値の窓の和 (要るときに作って
/// 残す)。
///
/// 面は、暗い側の画素の 4 近傍のつながりで、明るい画素の外接矩形の縁に届かないもの (明るい画素に
/// 囲まれている)。面の地は面の画素の中央値 (2 つあれば明るい方)。面の画素の 4 分の 3 以上が地から
/// [`FLAT_SPREAD`] 以内にあり、明るい画素から [`BLEED`] より離れた面の画素 (地の画素) の 4 分の 1
/// 以上も地から [`FLAT_SPREAD`] 以内にあれば、明るさのそろった塗りの面と見る (明るい画のすぐまわり
/// だけのにじみや光が、そろって見える面は外す)。そろった面の、地より [`FLAT_SPREAD`] を超えて暗い
/// 画素の 4 分の 1 以上、かつ [`INK_PIXELS`] 個以上が、局所のしきい値の前景になれば真。
///
/// 小さいバッジの中の字 (窓に地の画素が足りない)、点で描いた字 (点がつながらない)、暗い地との差が
/// 小さい字 ([`darker_ink`] の差の下限に届かない) も、反転しないときの局所のしきい値は前景に
/// 残すので、ここで見つける。局所のしきい値が切れ端しか残さない字 (塗りとの差が小さい字) は、
/// 反転しないときにも読めないので、数えない。暗い地に明るい字のページで、字の画に囲まれた面
/// (字の内側) にあるのは、地と同じ明るさの縁と、地より明るいにじみで、地より暗い画素は無い。
///
/// 外接矩形の縁に届く面 (枠の一辺が欠けて外とつながる面) と、明るい画素から [`BLEED`] より離れた
/// 画素の無い細い面 (幅 8 画素ほどのバッジの内側) は見ない。細い面は、光のにじむ明るい字の画に
/// 囲まれた穴と同じ形で、見分けられない。そうした面の中の、点で描いた字や数画素の字は、ページを
/// 反転すると消える。
fn has_framed_ink(
    gray: &Plane,
    threshold: u8,
    ringing_ground: Option<u8>,
    ground: &Plane,
    (xs, ys): (Range<usize>, Range<usize>),
    sums: &mut Option<WindowSums>,
) -> bool {
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    // 行ごとの暗い側の画素の連なり (行、左端、右端の次) と、上下で重なる連なりをつないだ木。
    // `open` は、連なりのつながりが外接矩形の縁に届くか (木の根で見る)
    let (mut runs, mut parent, mut open) = (Vec::new(), Vec::new(), Vec::new());
    let mut above = 0..0;
    for y in ys.clone() {
        let row = &gray.row(y)[xs.clone()];
        let first = runs.len();
        let mut x = 0;
        while x < row.len() {
            if row[x] > threshold {
                x += 1;
                continue;
            }
            let start = x;
            while x < row.len() && row[x] <= threshold {
                x += 1;
            }
            parent.push(runs.len());
            open.push(y == ys.start || y + 1 == ys.end || start == 0 || x == row.len());
            runs.push((y, xs.start + start, xs.start + x));
        }
        // 上の行の連なりのうち、横に重なるものとつなぐ
        let (mut i, mut j) = (above.start, first);
        while i < above.end && j < runs.len() {
            let ((_, a0, a1), (_, b0, b1)) = (runs[i], runs[j]);
            if a0 < b1 && b0 < a1 {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                if ri != rj {
                    parent[rj] = ri;
                    open[ri] |= open[rj];
                }
            }
            if a1 < b1 {
                i += 1;
            } else {
                j += 1;
            }
        }
        above = first..runs.len();
    }
    // 囲まれた面ごとに (木の根でまとめて)
    let mut enclosed: Vec<(usize, usize)> = (0..runs.len())
        .map(|i| (root(&mut parent, i), i))
        .filter(|&(r, _)| !open[r])
        .collect();
    enclosed.sort_unstable();
    let mut histogram = [0usize; 256];
    for face in enclosed.chunk_by(|a, b| a.0 == b.0) {
        let pixels: usize = face.iter().map(|&(_, i)| runs[i].2 - runs[i].1).sum();
        // 地より暗い画素は面の 4 分の 1 以下なので、INK_PIXELS 個に届くには 4 倍の画素が要る
        if pixels < 4 * INK_PIXELS {
            continue;
        }
        histogram.fill(0);
        for &(_, i) in face {
            let (y, a, b) = runs[i];
            for &v in &gray.row(y)[a..b] {
                histogram[usize::from(v)] += 1;
            }
        }
        // 面の地 (塗りの明るさ) と、それにそろう画素
        let Some(fill) = value_at_rank(&histogram, pixels / 2 + 1) else {
            continue;
        };
        let near = |v: u8| v.abs_diff(fill) <= FLAT_SPREAD;
        let flat: usize = (0..=u8::MAX)
            .filter(|&v| near(v))
            .map(|v| histogram[usize::from(v)])
            .sum();
        // 圧縮のにじみに見える画があったときは、ページより明るい塗りの面も調べる。
        // 塗りとページの地の中間より暗い画があれば、細い枠内の文字をにじみと区別できる。
        let panel_contrast = ringing_ground.and_then(|level| {
            let rise = fill.saturating_sub(level);
            if rise < INK_CONTRAST as u8 {
                return None;
            }
            let spread = rise / 4;
            let near_fill: usize = histogram[usize::from(fill.saturating_sub(spread))
                ..=usize::from(fill.saturating_add(spread))]
                .iter()
                .sum();
            (near_fill * 4 >= pixels * 3).then_some(rise / 2)
        });
        if panel_contrast.is_none() && flat * 4 < pixels * 3 {
            continue;
        }
        // 明るい画素から離れた地の画素にも、そろった明るさが続くか
        let (mut core, mut filled) = (0, 0);
        for &(_, i) in face {
            let (y, a, b) = runs[i];
            for &g in &ground.row(y)[a..b] {
                if g != u8::MAX {
                    core += 1;
                    filled += usize::from(near(g));
                }
            }
        }
        let contrast = if flat * 4 >= pixels * 3 && core != 0 && filled * 4 >= core {
            FLAT_SPREAD
        } else if let Some(contrast) = panel_contrast {
            contrast
        } else {
            continue;
        };
        // 塗りより contrast を超えて暗い画素の 4 分の 1 (INK_PIXELS 個以上) が前景になるか
        let darker: usize = histogram[..usize::from(fill.saturating_sub(contrast))]
            .iter()
            .sum();
        let needed = INK_PIXELS.max(darker.div_ceil(4));
        if darker < needed {
            continue;
        }
        let mut ink = 0;
        for &(_, i) in face {
            let (y, a, b) = runs[i];
            for x in a..b {
                let v = gray.at(x, y);
                if v.saturating_add(contrast) >= fill {
                    continue;
                }
                let sums = sums.get_or_insert_with(|| WindowSums::new(gray));
                if sums.is_foreground(v, x, y) {
                    ink += 1;
                    if ink >= needed {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// 地より暗い画のつながり。JPEG のにじみだけで説明できる場合はページの地も調べる。
enum DarkInk {
    None,
    Ringing,
    Stroke,
}

/// 反転しないときに局所のしきい値 (Sauvola) が前景にする画に、その場所の地より暗い字があるか。
/// `threshold` は Otsu のしきい値、`ground` は地の画素の明るさ ([`ground_pixels`])、`sums` は局所の
/// しきい値の窓の和 (要るときに作って残す)。
///
/// 地の画素は、Otsu の暗い側にあって、明るい画素から [`BLEED`] より離れた画素 ([`ground_pixels`])。
/// 画素の、その場所の地は、局所のしきい値の窓の中の、地の画素の中央値 (2 つあれば明るい方)。地の
/// 画素が [`GROUND_SAMPLES`] 個に満たない窓では、地を決めない。局所のしきい値の前景のうち、その
/// 場所の地より [`DARKER_THAN_GROUND`] 以上暗い画素が、8 近傍で [`INK_PIXELS`] 個以上、縦か横に
/// [`INK_EXTENT`] 画素以上つながれば字と見る。ただし、つながりのどの画素も明るい画の JPEG のにじみの形
/// ([`is_halo`]) なら、字と見ない。
///
/// 暗い地に明るい字のページでは、局所のしきい値の前景は明るい画のまわりの地 (縁) で、その場所の
/// 地と同じ明るさ。灰色の紙や、画面と明るさの違うボタンの中に暗い字があると、紙やボタンの中も字も
/// Otsu の暗い側に入り、明るい側は枠線や飾りだけになるが、局所のしきい値は字を前景にする。中央値を
/// 地にするので、地の中の少しの淡い画 (しきい値に届かない句読点など) には引かれない。字が小さく
/// ても見逃さないように、画素の数ではなくつながりで見る。
///
/// JPEG では明るい画のある区画の中に、地より暗いにじみが生じる。地との差が小さい画素だけの
/// つながり ([`is_halo`]) しか見つからなければ、字かにじみかはここでは決めない。
///
/// 手間を減らすため、[`TILE`] 四方の区画ごとに地の画素の数と最も明るい値を数え、まわりの 3 × 3 の
/// 区画 (窓を含む) で、地が決まらないか地より暗くなりようがない画素は外す。暗い地に明るい字の
/// ページでは、ほとんどの画素がここで外れ、局所のしきい値の窓の和も作らない。残る画素も、前景の
/// つながりが字の画ほどあるところだけ、窓の地を見る。窓の平均とは比べない (局所のしきい値は
/// 平均 × (1 + k (標準偏差 / 128 − 1)) で、画素の標準偏差は 127.5 を超えないので、前景はどれも窓の
/// 平均より暗い。平均より一定以上暗いことを求めると、窓の中で字の画が多いとき、地との差が足りる字を
/// 落とす)。
fn darker_ink(
    gray: &Plane,
    threshold: u8,
    dark_median: u8,
    ground: &Plane,
    sums: &mut Option<WindowSums>,
) -> DarkInk {
    let (w, h) = (gray.width, gray.height);
    let tw = w.div_ceil(TILE);
    let (darkest, samples, brightest) = tile_bounds(gray, ground);
    let mut seen = DarkInk::None;
    // 地が決まり、区画の最も暗い画素なら地より暗くなりうる区画
    let tiles: Vec<usize> = (0..darkest.len())
        .filter(|&t| {
            usize::from(samples[t]) >= GROUND_SAMPLES
                && darkest[t].saturating_add(DARKER_THAN_GROUND) <= brightest[t]
        })
        .collect();
    if tiles.is_empty() {
        return DarkInk::None;
    }
    // 画素ごとの印。候補 (CANDIDATE)、候補のつながりをたどった (TRACED)、地より暗い (INK)・暗く
    // ない (PLAIN)、地より暗い画素のつながりをたどった (JOINED)
    const CANDIDATE: u8 = 1;
    const TRACED: u8 = 2;
    const INK: u8 = 4;
    const PLAIN: u8 = 8;
    const JOINED: u8 = 16;
    let mut marks = vec![0u8; w * h];
    // 候補は、区画で外れず、局所のしきい値の前景になる画素。区画の行の、外れない区画の続く列の範囲
    // ごとに見る。bounds は列ごとの、区画の地の画素の最も明るい値
    let sums = &*sums.get_or_insert_with(|| WindowSums::new(gray));
    let mut bounds = vec![0u8; w];
    for run in tiles.chunk_by(|&a, &b| b == a + 1 && a / tw == b / tw) {
        let top = run[0] / tw * TILE;
        let left = run[0] % tw * TILE;
        let right = ((run[run.len() - 1] % tw + 1) * TILE).min(w);
        for &t in run {
            let x0 = t % tw * TILE;
            bounds[x0..(x0 + TILE).min(w)].fill(brightest[t]);
        }
        for y in top..(top + TILE).min(h) {
            let out = &mut marks[y * w + left..y * w + right];
            let row = (gray.row(y), &bounds[..]);
            sums.map_row::<true>(y, row, left..right, out, |v, bound, window| {
                let darker = v.saturating_add(DARKER_THAN_GROUND) <= bound;
                u8::from(darker & (sauvola_pixel(v, window, false) == 0)) * CANDIDATE
            });
        }
    }
    // 候補のつながりが字の画ほどの大きさのときだけ、その中の画素が地より暗いかを窓で確かめる
    let is_ink = |x: usize, y: usize, marks: &mut [u8]| {
        let p = y * w + x;
        match marks[p] & (INK | PLAIN) {
            INK => true,
            PLAIN => false,
            _ => {
                let ink = is_darker_than_ground(ground, x, y, gray.data[p]);
                marks[p] |= if ink { INK } else { PLAIN };
                ink
            }
        }
    };
    let (mut group, mut inks) = (Vec::new(), Vec::new());
    for y in 0..h {
        // 候補の無い 8 画素は、まとめて飛ばす
        for chunk in (0..w).step_by(8) {
            let columns = chunk..(chunk + 8).min(w);
            if marks[y * w + chunk..y * w + columns.end]
                .iter()
                .all(|&m| m & CANDIDATE == 0)
            {
                continue;
            }
            for x in columns {
                if marks[y * w + x] & (CANDIDATE | TRACED) != CANDIDATE {
                    continue;
                }
                let joins = |x, y, marks: &mut [u8]| marks[y * w + x] & CANDIDATE != 0;
                let (n, extent) = trace((x, y), (w, h), &mut marks, TRACED, joins, &mut group);
                if n < INK_PIXELS || extent < INK_EXTENT {
                    continue;
                }
                for &(x, y) in &group {
                    if marks[y * w + x] & JOINED != 0 || !is_ink(x, y, &mut marks) {
                        continue;
                    }
                    let joins = |x, y, marks: &mut [u8]| {
                        marks[y * w + x] & CANDIDATE != 0 && is_ink(x, y, marks)
                    };
                    let (n, extent) = trace((x, y), (w, h), &mut marks, JOINED, joins, &mut inks);
                    if n >= INK_PIXELS && extent >= INK_EXTENT {
                        if !inks
                            .iter()
                            .all(|&(x, y)| is_halo(gray, threshold, dark_median, x, y))
                        {
                            return DarkInk::Stroke;
                        }
                        seen = DarkInk::Ringing;
                    }
                }
            }
        }
    }
    seen
}

/// 明るい画から JPEG の区画の端から端までの距離以内にあり、地からの落ち込みが画と地の差の
/// 1/8 以下の画素。グレーへ変換した画の縁は輝度の区画と一致するとは限らない。
fn is_halo(gray: &Plane, threshold: u8, ground: u8, x: usize, y: usize) -> bool {
    let value = gray.at(x, y);
    if value >= ground {
        return false;
    }
    let reach = JPEG_BLOCK - 1;
    let columns = x.saturating_sub(reach)..(x + reach + 1).min(gray.width);
    let rows = y.saturating_sub(reach)..(y + reach + 1).min(gray.height);
    let peak = rows
        .flat_map(|row| gray.row(row)[columns.clone()].iter().copied())
        .max()
        .unwrap_or(0);
    peak > threshold
        && u32::from(ground - value) * HALO_RATIO <= u32::from(peak.saturating_sub(ground))
}

/// 画素 `start` (列、行) から、8 近傍のつながりをたどる。`(w, h)` は画像の幅と高さ。たどるのは、
/// `joins(列, 行, 印)` が真で、印 `mark` の無い画素で、たどった画素に `mark` を付けて `members` に
/// 入れる。たどった画素の数と、縦か横の広がりの大きい方を返す。
fn trace(
    start: (usize, usize),
    (w, h): (usize, usize),
    marks: &mut [u8],
    mark: u8,
    joins: impl Fn(usize, usize, &mut [u8]) -> bool,
    members: &mut Vec<(usize, usize)>,
) -> (usize, usize) {
    members.clear();
    members.push(start);
    marks[start.1 * w + start.0] |= mark;
    let (mut left, mut right, mut top, mut bottom) = (w, 0, h, 0);
    let mut next = 0;
    while let Some(&(x, y)) = members.get(next) {
        next += 1;
        (left, right) = (left.min(x), right.max(x + 1));
        (top, bottom) = (top.min(y), bottom.max(y + 1));
        for ny in y.saturating_sub(1)..(y + 2).min(h) {
            for nx in x.saturating_sub(1)..(x + 2).min(w) {
                let q = ny * w + nx;
                if marks[q] & mark == 0 && joins(nx, ny, marks) {
                    marks[q] |= mark;
                    members.push((nx, ny));
                }
            }
        }
    }
    (members.len(), (right - left).max(bottom - top))
}

/// [`TILE`] 四方の区画ごとの、画素の最も暗い値と、まわりの 3 × 3 の区画 (区画のどの画素の窓も
/// 含む) の地の画素の数と最も明るい値 (地の画素が無ければ 0)。`ground` は地の画素の明るさ
/// ([`ground_pixels`])。区画は、上の行から、行ごとに左から並べる。
fn tile_bounds(gray: &Plane, ground: &Plane) -> (Vec<u8>, Vec<u16>, Vec<u8>) {
    let (w, h) = (gray.width, gray.height);
    let (tw, th) = (w.div_ceil(TILE), h.div_ceil(TILE));
    let mut darkest = vec![u8::MAX; tw * th];
    let mut samples = vec![0u16; tw * th];
    let mut brightest = vec![0u8; tw * th];
    // 区画の 1 行ぶんの帯で、列ごとに集めてから区画にまとめる。地の画素は明るさに 1 を足して
    // 数え、地でない画素 (u8::MAX) は 0 になる
    let (mut lowest, mut count, mut highest) = (vec![0u8; w], vec![0u8; w], vec![0u8; w]);
    for ty in 0..th {
        lowest.fill(u8::MAX);
        count.fill(0);
        highest.fill(0);
        for y in ty * TILE..(ty * TILE + TILE).min(h) {
            for (low, &v) in lowest.iter_mut().zip(gray.row(y)) {
                *low = (*low).min(v);
            }
            for ((n, high), &g) in count.iter_mut().zip(&mut highest).zip(ground.row(y)) {
                let shifted = g.wrapping_add(1);
                *n += u8::from(shifted != 0);
                *high = (*high).max(shifted);
            }
        }
        let tiles = lowest
            .chunks(TILE)
            .zip(count.chunks(TILE))
            .zip(highest.chunks(TILE));
        for (t, ((low, n), high)) in (ty * tw..).zip(tiles) {
            darkest[t] = low.iter().fold(u8::MAX, |a, &v| a.min(v));
            samples[t] = n.iter().map(|&n| u16::from(n)).sum();
            brightest[t] = high.iter().fold(0, |a, &v| a.max(v)).saturating_sub(1);
        }
    }
    // 左右の区画を足してから、上下の区画を足す (`width` 個ずつの並びの中で、前後に `step` 個
    // ずれた区画を足す)
    let spread = |samples: &[u16], brightest: &[u8], step: usize, width: usize| {
        let (mut n, mut b) = (samples.to_vec(), brightest.to_vec());
        let rows = n.chunks_mut(width).zip(b.chunks_mut(width));
        for ((n, b), (s, v)) in rows.zip(samples.chunks(width).zip(brightest.chunks(width))) {
            for (to, from) in [(step, 0), (0, step)] {
                let pairs = n[to..].iter_mut().zip(&mut b[to..]);
                for ((n, b), (&s, &v)) in pairs.zip(s[from..].iter().zip(&v[from..])) {
                    *n += s;
                    *b = (*b).max(v);
                }
            }
        }
        (n, b)
    };
    let (samples, brightest) = spread(&samples, &brightest, 1, tw);
    let (samples, brightest) = spread(&samples, &brightest, tw, tw * th);
    (darkest, samples, brightest)
}

/// 明るさ `v` の画素 (`x`, `y`) が、その場所の地より [`DARKER_THAN_GROUND`] 以上暗いか。`ground` は
/// 地の画素の明るさ ([`ground_pixels`])。
fn is_darker_than_ground(ground: &Plane, x: usize, y: usize, v: u8) -> bool {
    let half = SAUVOLA_WINDOW / 2;
    let rows = y.saturating_sub(half)..(y + half + 1).min(ground.height);
    let Some(limit) = v.checked_add(DARKER_THAN_GROUND) else {
        return false;
    };
    // 窓の地の画素の数と、そのうち limit より暗いものの数。地の画素の中央値が limit 以上なのは、
    // limit より暗い地の画素が半分以下のとき
    let (samples, below) = if x >= half && x + WINDOW_LINE - half <= ground.width {
        // 窓が左右で切り詰められないときは、窓の行を WINDOW_LINE 画素の並びのまま縦に足し (窓の右の
        // 余りも読む)、最後に窓の一辺の分だけ数える
        let (mut samples, mut below) = ([0u8; WINDOW_LINE], [0u8; WINDOW_LINE]);
        for row in rows {
            let line: &[u8; WINDOW_LINE] = ground.row(row)[x - half..][..WINDOW_LINE]
                .try_into()
                .expect("WINDOW_LINE 画素の並び");
            for ((n, b), &g) in samples.iter_mut().zip(&mut below).zip(line) {
                *n += u8::from(g != u8::MAX);
                *b += u8::from(g < limit);
            }
        }
        let count = |lanes: &[u8]| {
            lanes[..SAUVOLA_WINDOW]
                .iter()
                .map(|&n| usize::from(n))
                .sum()
        };
        (count(&samples), count(&below))
    } else {
        let columns = x.saturating_sub(half)..(x + half + 1).min(ground.width);
        let (mut samples, mut below) = (0usize, 0usize);
        for row in rows {
            for &g in &ground.row(row)[columns.clone()] {
                samples += usize::from(g != u8::MAX);
                below += usize::from(g < limit);
            }
        }
        (samples, below)
    };
    samples >= GROUND_SAMPLES && below <= samples / 2
}

/// 地の画素の明るさ。地の画素は、Otsu の暗い側 (`threshold` 以下) にあり、明るい画素から縦・横・
/// 斜めに [`BLEED`] 画素より離れた画素で、ほかは `u8::MAX`。明るい画素は、列 `xs`・行 `ys` の中に
/// ある。
///
/// 明るい画のすぐまわりは、画と地の混ざった明るさ (にじみや光) で、地ではない。地に数えると、画の
/// 詰まった字の中で地が明るく見え、字の間の地が「地より暗い」ことになる。
pub(crate) fn ground_pixels(
    gray: &Plane,
    threshold: u8,
    xs: Range<usize>,
    ys: Range<usize>,
) -> Plane {
    let mut ground = gray.map(|v| if v <= threshold { v } else { u8::MAX });
    let w = gray.width;
    let (left, right) = (xs.start.saturating_sub(BLEED), (xs.end + BLEED).min(w));
    let top = ys.start.saturating_sub(BLEED);
    let bottom = (ys.end + BLEED).min(gray.height);
    let (span, rows) = (right - left, bottom - top);
    // 行の中で、左右 BLEED 以内に明るい画素がある印 (1)。`lit` は明るい画素の印で、両端に 0 を
    // BLEED 個ずつ足す
    let mut across = vec![0u8; span * rows];
    let mut lit = vec![0u8; span + 2 * BLEED];
    for (y, marks) in (top..bottom).zip(across.chunks_exact_mut(span)) {
        let pixels = &gray.row(y)[left..right];
        for (l, &v) in lit[BLEED..].iter_mut().zip(pixels) {
            *l = u8::from(v > threshold);
        }
        marks.copy_from_slice(&lit[BLEED..][..span]);
        for d in 1..=BLEED {
            let (before, after) = (&lit[BLEED - d..], &lit[BLEED + d..]);
            for ((m, &a), &b) in marks.iter_mut().zip(before).zip(after) {
                *m |= a | b;
            }
        }
    }
    // 上下 BLEED 以内の行に印がある画素を、地から外す。印の数を、行の窓を下へずらしながら数える
    let mut count = vec![0u8; span];
    let row = |r: usize| &across[r * span..][..span];
    for r in 0..BLEED.min(rows) {
        for (c, &m) in count.iter_mut().zip(row(r)) {
            *c += m;
        }
    }
    for r in 0..rows {
        if r + BLEED < rows {
            for (c, &m) in count.iter_mut().zip(row(r + BLEED)) {
                *c += m;
            }
        }
        if r > BLEED {
            for (c, &m) in count.iter_mut().zip(row(r - BLEED - 1)) {
                *c -= m;
            }
        }
        let pixels = &mut ground.data[(top + r) * w + left..][..span];
        for (g, &c) in pixels.iter_mut().zip(&count) {
            *g = if c == 0 { *g } else { u8::MAX };
        }
    }
    ground
}

/// 明るい画素 (`threshold` より明るい、`light` 個。どれも列 `xs`・行 `ys` の中にある) の 8 近傍の
/// 連結成分が、字の画の形か。`sums` は局所のしきい値の窓の和 (要るときに作って残す)。
///
/// 点 (外接矩形の長い辺が [`STROKE_EXTENT`] 未満) を除いた成分が明るい画素の半分以上を占め、その
/// 成分が、画素の数で重み付けた平均で、外接矩形の [`STROKE_FILL`] 未満、凸包の [`STROKE_SOLIDITY`]
/// 未満しか埋めないとき真。字の画は、太字でも、外接矩形と凸包の中に空きを残す。散らばる光点、
/// 離れて並ぶ明るい面やボタン (外接矩形をほぼ埋める)、傾いた面 (菱形・三角・円の板。凸包をほぼ
/// 埋める) は偽。連結成分を数えられない大きさの画像も偽。
///
/// 平均では字の画の形でも、明るい面の候補の矩形の中に、反転しないときの二値 (局所のしきい値) の前景が
/// 1 画素でもあれば偽。反転しないときに二値に残る、明るい面 (ボタン・帯・タブ・縁) の上の暗い字を、
/// 反転で失わない。面の候補は、成分の画素だけでできた一辺 [`SURFACE_SIDE`] の正方形を 1 つでも持つ明るい
/// 成分。矩形は、塗りの面の形の成分 (外接矩形の [`STROKE_FILL`] 以上か、凸包の [`STROKE_SOLIDITY`] 以上を
/// 埋める) ならその外接矩形、ほかは、その正方形で覆える成分の画素の外接矩形 (成分ごとに 1 つ)。矩形の
/// 中は、成分の画素でないものも、穴も、すべて見る。どの矩形を見るかは、その成分だけで決まり、ほかの
/// 場所の明るい画には依らない。
///
/// 面の候補にならない明るい部分 (一辺 [`SURFACE_SIDE`] の正方形が入らない細い面。幅 8 画素のバッジの
/// 内側など) の上や、矩形の外にある暗い字は守らない。字の画そのものに一辺 [`SURFACE_SIDE`] の正方形が
/// 入る太い明るい字のページでは、字のまわりの縁が矩形の中の前景になり、ここでは反転しない (反転は
/// main と同じ、ほかの条件だけで決まる)。
fn has_stroke_components(
    gray: &Plane,
    threshold: u8,
    light: usize,
    (xs, ys): (Range<usize>, Range<usize>),
    sums: &mut Option<WindowSums>,
) -> bool {
    let (w, h) = (xs.len() as u32, ys.len() as u32);
    let (left, top) = (xs.start, ys.start);
    let Ok(labels) = Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| {
        if gray.at(left + x as usize, top + y as usize) > threshold {
            255
        } else {
            0
        }
    })
    .and_then(|mask| connected_components(&mask, Connectivity::Eight)) else {
        return false;
    };
    let components = labels.components();
    let is_stroke = |c: &Component| c.bounds.width.max(c.bounds.height) >= STROKE_EXTENT;
    // 点でない成分の、行ごとのインクの左右の端 (行、左端、右端の次)。凸包を作る。あわせて、成分ごとに、
    // 成分の画素だけでできた一辺 SURFACE_SIDE の正方形で覆える画素の外接矩形 (左, 上, 右の次, 下の次) を、
    // 正方形の右下の角 (そこで終わる、成分の画素だけでできた正方形の一辺が SURFACE_SIDE 以上) から求める
    let mut rows: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); components.len()];
    let mut covered: Vec<Option<(u32, u32, u32, u32)>> = vec![None; components.len()];
    let (mut above, mut current) = (vec![0u32; w as usize], vec![0u32; w as usize]);
    let mut above_labels: &[u32] = &[];
    for y in 0..h {
        let line = labels.row(y);
        for (x, &label) in line.iter().enumerate() {
            let Some(i) = (label as usize).checked_sub(1) else {
                current[x] = 0;
                continue;
            };
            let same =
                |side: u32, other: Option<&u32>| if other == Some(&label) { side } else { 0 };
            let up = same(above.get(x).copied().unwrap_or(0), above_labels.get(x));
            let (left, corner) = match x.checked_sub(1) {
                Some(p) => (
                    same(current[p], line.get(p)),
                    same(above[p], above_labels.get(p)),
                ),
                None => (0, 0),
            };
            current[x] = 1 + up.min(left).min(corner);
            let x = x as u32;
            if current[x as usize] >= SURFACE_SIDE {
                let (x0, y0) = (x + 1 - SURFACE_SIDE, y + 1 - SURFACE_SIDE);
                covered[i] = Some(covered[i].map_or((x0, y0, x + 1, y + 1), |(a, b, c, d)| {
                    (a.min(x0), b.min(y0), c.max(x + 1), d.max(y + 1))
                }));
            }
            if !is_stroke(&components[i]) {
                continue;
            }
            match rows[i].last_mut() {
                Some((row, _, right)) if *row == y => *right = x + 1,
                _ => rows[i].push((y, x, x + 1)),
            }
        }
        std::mem::swap(&mut above, &mut current);
        above_labels = line;
    }
    let (mut pixels, mut boxed, mut hulled) = (0u64, 0.0, 0.0);
    // 成分ごとに、塗りの面の形 (外接矩形の STROKE_FILL 以上か、凸包の STROKE_SOLIDITY 以上を埋める) か
    let mut solid = vec![false; components.len()];
    for (i, (c, rows)) in components.iter().zip(&rows).enumerate() {
        if !is_stroke(c) {
            continue;
        }
        let n = c.pixels as f64;
        let (area, hull) = (c.bounds.area() as f64, hull_area(rows));
        pixels += c.pixels;
        boxed += n * n / area;
        hulled += n * n / hull;
        solid[i] = n >= STROKE_FILL * area || n >= STROKE_SOLIDITY * hull;
    }
    let pixels_f = pixels as f64;
    if pixels * 2 < light as u64
        || boxed >= STROKE_FILL * pixels_f
        || hulled >= STROKE_SOLIDITY * pixels_f
    {
        return false;
    }
    let sums = &*sums.get_or_insert_with(|| WindowSums::new(gray));
    !components
        .iter()
        .zip(&covered)
        .enumerate()
        .any(|(i, (c, covered))| {
            let Some((x0, y0, x1, y1)) = *covered else {
                return false;
            };
            let b = c.bounds;
            let (x0, y0, x1, y1) = if solid[i] {
                (b.x, b.y, b.x + b.width, b.y + b.height)
            } else {
                (x0, y0, x1, y1)
            };
            let columns = left + x0 as usize..left + x1 as usize;
            has_foreground(gray, sums, (columns, top + y0 as usize..top + y1 as usize))
        })
}

/// 画像の列 `xs`・行 `ys` の矩形に、反転しないときの二値 (局所のしきい値) の前景が 1 画素でもあるか。
/// `sums` は局所のしきい値の窓の和。
fn has_foreground(gray: &Plane, sums: &WindowSums, (xs, ys): (Range<usize>, Range<usize>)) -> bool {
    let mut line = vec![0u8; xs.len()];
    ys.into_iter().any(|y| {
        let row = gray.row(y);
        sums.map_row::<true>(y, (row, row), xs.clone(), &mut line, |v, _, window| {
            u8::from(sauvola_pixel(v, window, false) == 0)
        });
        line.contains(&1)
    })
}

/// 行ごとの左右の端 `rows` (行、左端、右端の次) で表した画素の集まりの、凸包の面積。画素は 1 × 1 の
/// 正方形と見て、その角を囲む。
pub(crate) fn hull_area(rows: &[(u32, u32, u32)]) -> f64 {
    let mut points: Vec<(i64, i64)> = rows
        .iter()
        .flat_map(|&(y, left, right)| {
            let (y, left, right) = (i64::from(y), i64::from(left), i64::from(right));
            [(left, y), (right, y), (left, y + 1), (right, y + 1)]
        })
        .collect();
    points.sort_unstable();
    points.dedup();
    // Andrew の単調連鎖。左から右への下側の鎖と、右から左への上側の鎖をつなぐ
    let chain = |points: &mut dyn Iterator<Item = (i64, i64)>| {
        let mut chain: Vec<(i64, i64)> = Vec::new();
        for p in points {
            while let [.., o, a] = chain[..] {
                if (a.0 - o.0) * (p.1 - o.1) - (a.1 - o.1) * (p.0 - o.0) > 0 {
                    break;
                }
                chain.pop();
            }
            chain.push(p);
        }
        chain.pop();
        chain
    };
    let mut hull = chain(&mut points.iter().copied());
    hull.extend(chain(&mut points.iter().rev().copied()));
    let twice: i64 = (0..hull.len())
        .map(|i| {
            let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
            a.0 * b.1 - b.0 * a.1
        })
        .sum();
    twice.abs() as f64 / 2.0
}

/// 明るい地に、地より明るい文字の画像か。`threshold` と `foreground_ratio` はいまの Otsu のしきい値と
/// その暗い側の割合、`binary` はその二値の画像。
///
/// [`is_dark_background`] から外れた白い文字 (地との差が小さい 1 行など) は、Sauvola では紙だけが
/// 残る。
/// 二値の画像に前景が無く、輝度の下半分が空で、縁と面積の大半を地が占めるときだけ真。
fn is_pale_text_on_light(
    gray: &Plane,
    histogram: &[usize; 256],
    threshold: u8,
    foreground_ratio: f32,
    binary: &Plane,
) -> bool {
    (0.60..=0.99).contains(&foreground_ratio)
        && threshold >= 128
        && !binary.data.contains(&0)
        && has_pale_contrast(histogram)
        && has_dark_border(gray, threshold)
}

/// 画素の明暗を反転する。値ごとの画素の数 `histogram` も、反転した画素のものにする。
fn invert(gray: &mut Plane, histogram: &mut [usize; 256]) {
    for v in &mut gray.data {
        *v = 255 - *v;
    }
    histogram.reverse();
}

/// 縁の画素の 4 分の 3 以上が、しきい値以下 (暗い側) か。
fn has_dark_border(gray: &Plane, threshold: u8) -> bool {
    border_is_dark(gray, threshold) == Some(true)
}

/// 縁の 3/4 以上がしきい値以下なら暗い地、3/4 以上がしきい値を超えれば明るい地。
pub(crate) fn border_is_dark(gray: &Plane, threshold: u8) -> Option<bool> {
    let (h, w) = (gray.height, gray.width);
    let mut border = 0usize;
    let mut dark_border = 0usize;
    for x in 0..w {
        border += 1;
        dark_border += usize::from(gray.at(x, 0) <= threshold);
        if h > 1 {
            border += 1;
            dark_border += usize::from(gray.at(x, h - 1) <= threshold);
        }
    }
    for y in 1..h.saturating_sub(1) {
        border += 1;
        dark_border += usize::from(gray.at(0, y) <= threshold);
        if w > 1 {
            border += 1;
            dark_border += usize::from(gray.at(w - 1, y) <= threshold);
        }
    }
    if dark_border as f64 >= border as f64 * 0.75 {
        Some(true)
    } else if (border - dark_border) as f64 >= border as f64 * 0.75 {
        Some(false)
    } else {
        None
    }
}

/// しきい値以下を前景 (0)、それより明るい画素を背景 (255) にする。
pub(crate) fn binarize_at(gray: &Plane, threshold: u8) -> Plane {
    gray.map(|v| if v <= threshold { 0 } else { 255 })
}

/// 全画素が明るい側にあり、丸め誤差だけでは説明できない輝度差があるか。
fn has_pale_contrast(histogram: &[usize; 256]) -> bool {
    histogram
        .iter()
        .position(|&n| n != 0)
        .is_some_and(|low| low >= 128 && histogram.iter().skip(low + 8).any(|&n| n != 0))
}

/// Sauvola の局所的な二値化。窓は一辺 [`SAUVOLA_WINDOW`] で、画像の端で切り詰める。感度は
/// [`SAUVOLA_K`]。
fn sauvola(gray: &Plane) -> Plane {
    WindowSums::new(gray).binarize(gray, false)
}

/// 局所のしきい値 (Sauvola) の窓の、画素の明るさの和と二乗の和。積分画像 (上と左に 0 の行と列を
/// 足す) で持つ。明暗を反転した画素 (255 − v) の窓の和も、ここから求める。
///
/// 積分画像は 2^32 で割った余り (u32 の桁あふれのまま) で持つ。窓の和と二乗の和は 2^32 より小さい
/// ので、窓の四隅の余りの足し引き (これも桁あふれのまま) で、正しい値が求まる。
struct WindowSums {
    width: usize,
    height: usize,
    integral: Vec<u32>,
    integral_sq: Vec<u32>,
}

// 窓の画素の数・和・二乗の和と、反転した画素の和に直す途中の値 (65025 × 数 − 510 × 和 + 二乗の和)
// は i32 に収まる。どれも整数のまま正しく求めてから浮動小数にする
const _: () =
    assert!(SAUVOLA_WINDOW * SAUVOLA_WINDOW * (65025 + 510 * 255 + 65025) <= i32::MAX as usize);

impl WindowSums {
    /// 地が一様で、地より暗い画が JPEG のにじみだけなら、明るい画の近くで明暗は相殺される。
    /// 8 × 8 の窓を全位置で調べ、平均が丸めの 1 階調を超えて地を下回れば、暗い画を守る。
    /// 窓をずらすのは、同じ JPEG 区画にある明るい画と淡い暗文字を、独立して測るため。
    /// 別の明るさで平らな暗側の窓があれば、ページ全体の地を基準にすることもできない。
    fn has_single_ground(&self, threshold: u8, ground: u8) -> bool {
        let (w, h) = (self.width.min(JPEG_BLOCK), self.height.min(JPEG_BLOCK));
        let count = (w * h) as i32;
        let lowest = i32::from(ground.saturating_sub(1)) * count;
        let flat_above = (i32::from(ground) + i32::from(FLAT_SPREAD)) * count;
        let dark_limit = i32::from(threshold) * count;
        let stride = self.width + 1;
        for y in 0..=self.height - h {
            let (top, bottom) = (y * stride, (y + h) * stride);
            for x in 0..=self.width - w {
                let sum = |table: &[u32]| {
                    area(
                        (table[top + x], table[top + x + w]),
                        (table[bottom + x], table[bottom + x + w]),
                    )
                };
                let total = sum(&self.integral);
                // 分散が 0 なら、窓の画素はすべて同じ明るさ。
                if total < lowest
                    || (total > flat_above
                        && total <= dark_limit
                        && total * total == count * sum(&self.integral_sq))
                {
                    return false;
                }
            }
        }
        true
    }

    /// `gray` の窓の和。
    fn new(gray: &Plane) -> WindowSums {
        let (h, w) = (gray.height, gray.width);
        let iw = w + 1;
        let mut integral = vec![0u32; (h + 1) * iw];
        let mut integral_sq = vec![0u32; (h + 1) * iw];
        // 行 y + 1 の値は、行 y の値に、行 y の左からの和を足したもの
        for y in 0..h {
            let (above, below) = integral[y * iw..(y + 2) * iw].split_at_mut(iw);
            let (above_sq, below_sq) = integral_sq[y * iw..(y + 2) * iw].split_at_mut(iw);
            let (mut row_sum, mut row_sum_sq) = (0u32, 0u32);
            let lines = below[1..].iter_mut().zip(&above[1..]);
            let lines_sq = below_sq[1..].iter_mut().zip(&above_sq[1..]);
            for ((&v, (sum, &up)), (sum_sq, &up_sq)) in gray.row(y).iter().zip(lines).zip(lines_sq)
            {
                let v = u32::from(v);
                row_sum = row_sum.wrapping_add(v);
                row_sum_sq = row_sum_sq.wrapping_add(v * v);
                *sum = up.wrapping_add(row_sum);
                *sum_sq = up_sq.wrapping_add(row_sum_sq);
            }
        }
        WindowSums {
            width: w,
            height: h,
            integral,
            integral_sq,
        }
    }

    /// 局所のしきい値の二値の画像。`gray` は和を作った画像 (`inverted` なら、その明暗を反転した
    /// 画像)。
    fn binarize(&self, gray: &Plane, inverted: bool) -> Plane {
        let (h, w) = (self.height, self.width);
        let mut out = vec![0u8; h * w];
        for y in 0..h {
            let (row, line) = (gray.row(y), &mut out[y * w..(y + 1) * w]);
            self.map_row::<true>(y, (row, row), 0..w, line, |v, _, window| {
                sauvola_pixel(v, window, inverted)
            });
        }
        Plane::from_vec(w, h, out)
    }

    /// 明るさ `v` の画素 (`x`, `y`) が、和を作った画像の局所のしきい値の前景か。
    fn is_foreground(&self, v: u8, x: usize, y: usize) -> bool {
        sauvola_pixel(v, self.window(x, y), false) == 0
    }

    /// 画素 (`x`, `y`) の窓 (画像の端で切り詰める) の、画素の数・明るさの和・二乗の和。
    fn window(&self, x: usize, y: usize) -> Window {
        const HALF: usize = SAUVOLA_WINDOW / 2;
        let (h, w, iw) = (self.height, self.width, self.width + 1);
        let (y1, y2) = (y.saturating_sub(HALF), (y + HALF).min(h - 1));
        let (x1, x2) = (x.saturating_sub(HALF), (x + HALF).min(w - 1));
        let (top, bottom) = (y1 * iw, (y2 + 1) * iw);
        let corners = |integral: &[u32]| {
            area(
                (integral[top + x1], integral[top + x2 + 1]),
                (integral[bottom + x1], integral[bottom + x2 + 1]),
            )
        };
        Window {
            pixels: ((y2 - y1 + 1) * (x2 - x1 + 1)) as i32,
            sum: corners(&self.integral),
            sum_sq: corners(&self.integral_sq),
        }
    }

    /// 行 `y` の列 `xs` の画素ごとに、`f(明るさ, 添え, 窓)` を `out` に書く (`out` の先頭が列
    /// `xs.start`)。`(row, extra)` は行 `y` の画素と、列ごとに添える値 (どちらも行の全体)。窓が左右で
    /// 切り詰められない列は、窓の大きさがそろうので、積分画像の行をまとめて引く (同じ値を、1 列ずつ
    /// より速く求める)。`SQUARES` が偽なら、窓の二乗の和を引かない (0 のまま渡す)。
    #[inline]
    fn map_row<const SQUARES: bool>(
        &self,
        y: usize,
        (row, extra): (&[u8], &[u8]),
        xs: Range<usize>,
        out: &mut [u8],
        f: impl Fn(u8, u8, Window) -> u8,
    ) {
        const HALF: usize = SAUVOLA_WINDOW / 2;
        let (h, w, iw) = (self.height, self.width, self.width + 1);
        let (y1, y2) = (y.saturating_sub(HALF), (y + HALF).min(h - 1));
        // 窓が左右で切り詰められない列 first..last。無ければ、どの列も端の列
        let (mut first, mut last) = (xs.start.max(HALF), xs.end.min(w.saturating_sub(HALF)));
        if first >= last {
            (first, last) = (xs.end, xs.end);
        }
        for x in (xs.start..first).chain(last..xs.end) {
            out[x - xs.start] = f(row[x], extra[x], self.window(x, y));
        }
        let n = last - first;
        if n == 0 {
            return;
        }
        // 積分画像の、窓の上の境 (t, s) と下の境 (b, q) の行の、窓の右の境 (1) と左の境 (0) から n 個
        let (top, bottom) = (y1 * iw, (y2 + 1) * iw);
        let (right, left) = (first + HALF + 1, first - HALF);
        let sums = &self.integral;
        let (t1, b1) = (&sums[top + right..][..n], &sums[bottom + right..][..n]);
        let (t0, b0) = (&sums[top + left..][..n], &sums[bottom + left..][..n]);
        let squares = &self.integral_sq;
        let (s1, q1) = (
            &squares[top + right..][..n],
            &squares[bottom + right..][..n],
        );
        let (s0, q0) = (&squares[top + left..][..n], &squares[bottom + left..][..n]);
        let pixels = (SAUVOLA_WINDOW * (y2 - y1 + 1)) as i32;
        let (row, extra) = (&row[first..last], &extra[first..last]);
        let out = &mut out[first - xs.start..][..n];
        for i in 0..n {
            let window = Window {
                pixels,
                sum: area((t0[i], t1[i]), (b0[i], b1[i])),
                sum_sq: if SQUARES {
                    area((s0[i], s1[i]), (q0[i], q1[i]))
                } else {
                    0
                },
            };
            out[i] = f(row[i], extra[i], window);
        }
    }
}

/// 積分画像 (2^32 で割った余り) の、窓の上の境の行の左と右の値 `(top_left, top_right)` と、下の境の
/// 行の値 `(bottom_left, bottom_right)` から、窓の和。窓の和は 2^32 より小さく (i32 にも収まる)、
/// 余りの足し引きで正しく求まる。
#[inline]
fn area((top_left, top_right): (u32, u32), (bottom_left, bottom_right): (u32, u32)) -> i32 {
    bottom_right
        .wrapping_sub(top_right)
        .wrapping_sub(bottom_left)
        .wrapping_add(top_left) as i32
}

/// 局所のしきい値の窓の、画素の数・明るさの和・二乗の和。
#[derive(Clone, Copy)]
struct Window {
    pixels: i32,
    sum: i32,
    sum_sq: i32,
}

/// 明るさ `v` の画素を、窓 `window` の局所のしきい値で、前景 (0) か背景 (255) にする。`inverted`
/// なら、窓の和は明暗を反転する前の画素のもので、整数のまま `255 × 数 − 和`、二乗の和は
/// `65025 × 数 − 510 × 和 + 二乗の和` に直す。反転した画素から作り直した和と同じ値なので、しきい値も
/// 丸めまで同じ。
#[inline]
fn sauvola_pixel(v: u8, window: Window, inverted: bool) -> u8 {
    let Window {
        pixels,
        sum,
        sum_sq,
    } = window;
    let (sum, sum_sq) = if inverted {
        (255 * pixels - sum, 65025 * pixels - 510 * sum + sum_sq)
    } else {
        (sum, sum_sq)
    };
    // 整数の和をそのまま浮動小数にする (画素から作り直した和と、丸めまで同じ値になる)
    let count = pixels as f32;
    let mean = sum as f32 / count;
    let variance = (sum_sq as f32 / count) - mean * mean;
    let std = variance.max(0.0).sqrt();
    let threshold = mean * (1.0 + SAUVOLA_K * (std / 128.0 - 1.0));
    if (v as f32) < threshold { 0 } else { 255 }
}

/// 暗い背景の反転と二値化。反転したときは `gray` の画素も反転する。
///
/// Otsu のしきい値を求め、暗い地の画像 ([`is_dark_background`]) なら反転してしきい値を
/// 求め直し、二値化する。まだ反転していなければ、明るい地の明るい文字 ([`is_pale_text_on_light`]) を
/// 確かめ、当たれば反転して Otsu で二値化し直す。[`Inversion`] のしきい値と暗い側の割合は、どちらの
/// 反転でも、最初に求めた値。反転の判定と二値化で、画素のヒストグラムと、局所のしきい値の窓の和を
/// 共用する (判定で窓の和を作ったら、反転してもしなくても、局所のしきい値はその和から求める)。
pub(crate) fn binarize_page(gray: &mut Plane) -> (Inversion, Plane, Binarization) {
    let mut histogram = [0usize; 256];
    for &v in &gray.data {
        histogram[v as usize] += 1;
    }
    let pixels = gray.data.len();
    let split = |bins: &[usize; 256]| {
        let threshold = otsu_threshold(bins, pixels);
        (
            threshold,
            bins[..=usize::from(threshold)].iter().sum::<usize>(),
        )
    };
    let (mut threshold, mut foreground) = split(&histogram);
    let mut inversion = Inversion {
        threshold,
        dark_fraction: if pixels == 0 {
            0.0
        } else {
            foreground as f64 / pixels as f64
        },
        inverted: false,
    };
    let mut sums = None;
    if is_dark_background(gray, &histogram, threshold, foreground, &mut sums) {
        invert(gray, &mut histogram);
        inversion.inverted = true;
        (threshold, foreground) = split(&histogram);
    }
    let foreground_ratio = foreground as f32 / pixels as f32;
    let sauvola_needed = !(0.01..0.60).contains(&foreground_ratio);
    let binarization = Binarization {
        threshold,
        foreground_ratio,
        method: if sauvola_needed {
            BinarizeMethod::Sauvola
        } else {
            BinarizeMethod::Otsu
        },
    };
    let binary = if !sauvola_needed {
        binarize_at(gray, threshold)
    } else if gray
        .data
        .first()
        .is_some_and(|&v| histogram[v as usize] == pixels)
    {
        // 単色なら局所窓の分散は 0。どの画素も Sauvola のしきい値 (平均 × 0.8) を下回らない。
        Plane::from_vec(gray.width, gray.height, vec![255; pixels])
    } else {
        match sums {
            // 判定で作った和は、反転する前の画素のもの
            Some(sums) => sums.binarize(gray, inversion.inverted),
            None => sauvola(gray),
        }
    };
    // 反対の極性で文字を探すのは、まだ反転していないときだけ
    if !inversion.inverted
        && is_pale_text_on_light(gray, &histogram, threshold, foreground_ratio, &binary)
    {
        invert(gray, &mut histogram);
        inversion.inverted = true;
        let (threshold, foreground) = split(&histogram);
        let recovered = Binarization {
            threshold,
            foreground_ratio: foreground as f32 / pixels as f32,
            method: BinarizeMethod::Otsu,
        };
        return (inversion, binarize_at(gray, threshold), recovered);
    }
    (inversion, binary, binarization)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    #[test]
    fn otsu_splits_two_levels_at_the_darker_one() {
        let mut p = plane(10, 4, |x, _| if x < 3 { 40 } else { 200 });
        assert_eq!(binarize_page(&mut p).0.threshold, 40);
    }

    #[test]
    fn uniform_pages_match_sauvola_at_every_intensity() {
        for value in 0..=255 {
            let mut p = plane(17, 16, |_, _| value);
            let reference = sauvola(&p);
            let (inversion, binary, b) = binarize_page(&mut p);
            assert_eq!(inversion.threshold, 0);
            assert!(!inversion.inverted);
            assert_eq!(b.method, BinarizeMethod::Sauvola);
            assert_eq!(binary, reference);
        }
    }

    #[test]
    fn dark_background_is_inverted_before_binarization() {
        let mut gray = plane(80, 24, |x, y| {
            if (6..18).contains(&y) && (8..28).contains(&x) {
                230
            } else {
                24
            }
        });
        let (inversion, binary, b) = binarize_page(&mut gray);
        assert!(inversion.inverted);
        assert_eq!(gray.at(0, 0), 231);
        assert_eq!(gray.at(12, 10), 25);
        assert_eq!((inversion.threshold, b.threshold), (24, 25));
        assert_eq!(b.method, BinarizeMethod::Otsu);
        assert_eq!(binary.at(0, 0), 255);
        assert_eq!(binary.at(12, 10), 0);
    }

    #[test]
    fn pale_single_line_is_recovered_only_when_the_background_has_contrast() {
        // 1 行で左右の余白の合計が高さの 2 倍に満たない。背景も文字も明るい。地との差が 8 以上
        // あれば、明るい地の救済で反転する (暗い地の判定には当たらない。塗った縦線は字の画の形では
        // なく、地との差が 16 の 201 は字と地の差にも届かない)
        let block = |x, y| (5..18).contains(&y) && (8..86).contains(&x) && x % 13 < 3;
        for (paper, ink, expected) in [
            (185, 250, true),
            (185, 201, true),
            (185, 187, false),
            (185, 185, false),
        ] {
            let mut gray = plane(96, 24, |x, y| if block(x, y) { ink } else { paper });
            let histogram = gray.histogram(0..96, 0..24);
            let threshold = otsu_threshold(&histogram, 96 * 24);
            let dark = histogram[..=usize::from(threshold)].iter().sum();
            assert!(!is_dark_background(
                &gray, &histogram, threshold, dark, &mut None
            ));
            let (inversion, binary, _) = binarize_page(&mut gray);
            assert_eq!(inversion.inverted, expected);
            assert_eq!(binary.at(0, 0), 255);
            assert_eq!(binary.at(14, 8), if expected { 0 } else { 255 });
        }
    }

    #[test]
    fn the_inversion_record_keeps_the_first_threshold() {
        let otsu = |threshold, foreground_ratio| Binarization {
            threshold,
            foreground_ratio,
            method: BinarizeMethod::Otsu,
        };
        // 暗い地の反転。反転の記録は反転の前のしきい値と暗い側の割合、二値化の記録は反転の後のもの
        let mut gray = plane(80, 24, |x, y| {
            if (6..18).contains(&y) && (8..28).contains(&x) {
                230
            } else {
                24
            }
        });
        let (inversion, _, b) = binarize_page(&mut gray);
        assert_eq!(
            inversion,
            Inversion {
                threshold: 24,
                dark_fraction: 1680.0 / 1920.0,
                inverted: true
            }
        );
        assert_eq!(b, otsu(25, 240.0 / 1920.0));
        // 明るい地の明るい文字の反転でも、反転の記録は最初の値のまま。二値化の記録は、反転した
        // 画素で求め直したしきい値
        let mut gray = plane(96, 24, |x, y| {
            if (5..18).contains(&y) && (8..86).contains(&x) && x % 13 < 3 {
                250
            } else {
                185
            }
        });
        let (inversion, binary, b) = binarize_page(&mut gray);
        assert_eq!(
            inversion,
            Inversion {
                threshold: 185,
                dark_fraction: 2070.0 / 2304.0,
                inverted: true
            }
        );
        assert_eq!(b, otsu(5, 234.0 / 2304.0));
        assert_eq!((gray.at(0, 0), gray.at(14, 8)), (70, 5));
        assert_eq!(binary.data.iter().filter(|&&v| v == 0).count(), 234);
    }

    #[test]
    fn dark_paper_with_darker_text_keeps_its_polarity() {
        let mut gray = plane(80, 24, |x, y| {
            if (6..18).contains(&y) && (8..28).contains(&x) {
                0
            } else {
                90
            }
        });
        let original = gray.clone();
        assert!(!binarize_page(&mut gray).0.inverted);
        assert_eq!(gray, original);
    }

    #[test]
    fn sparse_ink_falls_back_to_sauvola() {
        let mut p = plane(200, 100, |x, y| if x == 50 && y == 50 { 0 } else { 255 });
        let (_, binary, b) = binarize_page(&mut p);
        assert_eq!(b.method, BinarizeMethod::Sauvola);
        assert!(b.foreground_ratio < 0.01);
        assert_eq!(binary.at(50, 50), 0);
        assert_eq!(binary.at(0, 0), 255);
    }

    /// 窓の和を共用する前の Sauvola (画像ごとに i64 の積分画像を作り、1 画素ずつ求める)。二値の画像が
    /// 1 画素も違わないことを確かめるための写し。
    fn sauvola_reference(gray: &Plane, window: usize, k: f32) -> Plane {
        let (h, w) = (gray.height, gray.width);
        let half = (window / 2) as i64;
        let iw = w + 1;
        let mut integral = vec![0i64; (h + 1) * iw];
        let mut integral_sq = vec![0i64; (h + 1) * iw];
        for y in 0..h {
            let mut row_sum = 0i64;
            let mut row_sum_sq = 0i64;
            for x in 0..w {
                let v = gray.at(x, y) as i64;
                row_sum += v;
                row_sum_sq += v * v;
                integral[(y + 1) * iw + x + 1] = integral[y * iw + x + 1] + row_sum;
                integral_sq[(y + 1) * iw + x + 1] = integral_sq[y * iw + x + 1] + row_sum_sq;
            }
        }
        let mut out = vec![0u8; h * w];
        for y in 0..h {
            let y1 = (y as i64 - half).max(0) as usize;
            let y2 = ((y as i64 + half) as usize).min(h - 1);
            for x in 0..w {
                let x1 = (x as i64 - half).max(0) as usize;
                let x2 = ((x as i64 + half) as usize).min(w - 1);
                let count = ((y2 - y1 + 1) * (x2 - x1 + 1)) as f32;
                let sum = integral[(y2 + 1) * iw + x2 + 1]
                    - integral[y1 * iw + x2 + 1]
                    - integral[(y2 + 1) * iw + x1]
                    + integral[y1 * iw + x1];
                let sum_sq = integral_sq[(y2 + 1) * iw + x2 + 1]
                    - integral_sq[y1 * iw + x2 + 1]
                    - integral_sq[(y2 + 1) * iw + x1]
                    + integral_sq[y1 * iw + x1];
                let mean = sum as f32 / count;
                let variance = (sum_sq as f32 / count) - mean * mean;
                let std = variance.max(0.0).sqrt();
                let threshold = mean * (1.0 + k * (std / 128.0 - 1.0));
                out[y * w + x] = if (gray.at(x, y) as f32) < threshold {
                    0
                } else {
                    255
                };
            }
        }
        Plane::from_vec(w, h, out)
    }

    /// 座標で決まる、ばらついた明るさ (0〜255)。
    fn scatter(x: usize, y: usize) -> u8 {
        let n = (x as u32).wrapping_mul(2_654_435_761) ^ (y as u32).wrapping_mul(2_246_822_519);
        (n.rotate_left(13).wrapping_mul(3_266_489_917) >> 24) as u8
    }

    #[test]
    fn window_sums_binarize_either_polarity_like_sauvola_built_from_that_page() {
        // 窓の和から求めた局所のしきい値の二値が、和を作った画像でも、その明暗を反転した画像でも、
        // その画像から作り直した Sauvola と、丸めまで含めて 1 画素も違わない
        let (dark, light) = dark_and_light(&strokes(COLUMNS[0]));
        let pages = [
            plane(97, 61, scatter),
            plane(80, 70, |x, y| 18 + scatter(x, y) % 13),
            plane(
                40,
                33,
                |x, y| if (x / 3 + y / 2) % 2 == 0 { 0 } else { 255 },
            ),
            plane(64, 48, |x, y| ((x * 4 + y * 3) % 256) as u8),
            plane(20, 20, |_, _| 0),
            plane(20, 20, |_, _| 255),
            plane(1, 1, |_, _| 77),
            plane(3, 40, scatter),
            plane(50, 2, scatter),
            dark,
            light,
        ];
        for (i, page) in pages.iter().enumerate() {
            let sums = WindowSums::new(page);
            let reference = sauvola_reference(page, SAUVOLA_WINDOW, SAUVOLA_K);
            assert_eq!(sums.binarize(page, false), reference, "{i}");
            let inverted = page.map(|v| 255 - v);
            let reference = sauvola_reference(&inverted, SAUVOLA_WINDOW, SAUVOLA_K);
            assert_eq!(sums.binarize(&inverted, true), reference, "{i} inverted");
        }
    }

    #[test]
    fn window_sums_are_exact_after_the_integral_image_wraps() {
        // 積分画像の値が 2^32 を超えて余りになっても、窓の四隅の足し引きで、窓の和 (いちばん大きい
        // 二乗の和も) が正しく求まる
        let wrap = 1u64 << 32;
        let largest = (SAUVOLA_WINDOW * SAUVOLA_WINDOW * 255 * 255) as u64;
        for (top_left, top_right, bottom_left) in [
            (wrap - 7, wrap + 50, wrap + 1_000),
            (5 * wrap + 3, 7 * wrap - 1, 9 * wrap),
        ] {
            for sum in [0, 1, 57_375, largest] {
                let bottom_right = bottom_left + top_right - top_left + sum;
                let r = |v: u64| (v % wrap) as u32;
                let corners = (
                    (r(top_left), r(top_right)),
                    (r(bottom_left), r(bottom_right)),
                );
                assert_eq!(area(corners.0, corners.1), sum as i32);
            }
        }
    }

    #[test]
    fn a_noisy_dark_page_is_binarized_from_the_window_sums_of_its_decision() {
        // ざらついた暗い地 (18〜30) に明るい字 (235) の縦の 1 列。地のざらつきが区画の下限を越えるので、
        // 判定で局所のしきい値の窓の和を作るが、地より暗い字は無く、反転する。反転の後は字が 1% に
        // 満たず局所のしきい値で二値化するが、判定の和を反転した画素の和に直して使い、反転した画像
        // から作り直した Sauvola と 1 画素も違わない
        let ink = strokes(COLUMNS[0]);
        let (aw, ah) = (ink[0].len(), ink.len());
        let (w, h) = (400, 320);
        let (left, top) = ((w - aw) / 2, (h - ah) / 2);
        let mut gray = plane(w, h, |x, y| {
            let inside = (left..left + aw).contains(&x) && (top..top + ah).contains(&y);
            if inside && ink[y - top][x - left] {
                235
            } else {
                18 + scatter(x, y) % 13
            }
        });
        let histogram = gray.histogram(0..w, 0..h);
        let threshold = otsu_threshold(&histogram, w * h);
        let dark = histogram[..=usize::from(threshold)].iter().sum();
        let mut sums = None;
        assert!(is_dark_background(
            &gray, &histogram, threshold, dark, &mut sums
        ));
        assert!(sums.is_some());
        let (inversion, binary, b) = binarize_page(&mut gray);
        assert!(inversion.inverted);
        assert_eq!(b.method, BinarizeMethod::Sauvola);
        let reference = sauvola_reference(&gray, SAUVOLA_WINDOW, SAUVOLA_K);
        assert_eq!(binary, reference);
    }

    /// 明るい地に BIZ UDGothic 16 px で組んだ縦の 1 列を二値化したもの (layout の試験と同じ)。幅は
    /// 32 で、字は x 8〜24 の、上から 8 行目から 16 行ごとの升目にある (隣の升目に触れる字もある)。
    const COLUMNS: [&str; 3] = [
        // 通知の一覧を表示する
        include_str!("../tests/data/vertical-column-1.txt"),
        // 一時停止中の申請
        include_str!("../tests/data/vertical-column-2.txt"),
        // 承認済みの一覧
        include_str!("../tests/data/vertical-column-3.txt"),
    ];

    /// `#` が字の画の、行ごとの真偽の並び。
    fn strokes(art: &str) -> Vec<Vec<bool>> {
        art.lines()
            .map(|line| line.bytes().map(|b| b == b'#').collect())
            .collect()
    }

    /// [`COLUMNS`] の 1 つを 16 × 16 の升目に切り、`lines` の行ごとに、升目の番号の字を中央ぞろえで
    /// 横に並べた狭いページの画。行送りは 24、まわりの余白は 8。
    fn short_lines(art: &str, lines: &[&[usize]]) -> Vec<Vec<bool>> {
        let column = strokes(art);
        let longest = lines.iter().map(|line| line.len()).max().unwrap_or(0);
        let width = 16 * longest + 16;
        let mut page = vec![vec![false; width]; 24 * lines.len() + 8];
        for (i, line) in lines.iter().enumerate() {
            let left = 8 + 8 * (longest - line.len());
            for (j, &glyph) in line.iter().enumerate() {
                for dy in 0..16 {
                    for dx in 0..16 {
                        page[8 + 24 * i + dy][left + 16 * j + dx] =
                            column[8 + 16 * glyph + dy][8 + dx];
                    }
                }
            }
        }
        page
    }

    /// 画 `ink` を、暗い地に明るい字で描いたページと、明暗を入れ替えたページ。
    fn dark_and_light(ink: &[Vec<bool>]) -> (Plane, Plane) {
        let (w, h) = (ink[0].len(), ink.len());
        (
            plane(w, h, |x, y| if ink[y][x] { 235 } else { 24 }),
            plane(w, h, |x, y| if ink[y][x] { 20 } else { 231 }),
        )
    }

    /// 暗いページ `dark` が反転され、明暗を入れ替えたページ `light` と同じグレーと二値の画像に
    /// なり、二値のインクが字の画 `ink` になること。
    fn assert_read_like_the_light_page(mut dark: Plane, mut light: Plane, ink: &[Vec<bool>]) {
        let (inversion, binary, b) = binarize_page(&mut dark);
        assert!(inversion.inverted);
        assert_eq!(b.ink(), Ink::Strokes);
        let (_, light_binary, light_b) = binarize_page(&mut light);
        assert_eq!((&dark, &binary, b), (&light, &light_binary, light_b));
        for (y, row) in ink.iter().enumerate() {
            for (x, &stroke) in row.iter().enumerate() {
                assert_eq!(binary.at(x, y) == 0, stroke, "({x}, {y})");
            }
        }
    }

    #[test]
    fn a_dark_column_of_glyphs_is_inverted_like_its_light_page() {
        // 暗い地に明るい字の縦の 1 列。左右の余白は高さの 2 倍より狭く、行の帯は 1 字ずつ
        for art in COLUMNS {
            let ink = strokes(art);
            let (dark, light) = dark_and_light(&ink);
            assert!(!has_multiple_text_rows(&dark, |v| v > 128));
            assert_read_like_the_light_page(dark, light, &ink);
        }
    }

    #[test]
    fn a_narrow_dark_page_of_short_lines_is_inverted_like_its_light_page() {
        // 1 行 2 字の短い行を中央ぞろえで積んだ、幅 48 の狭いページ。左右に離れた塊が 3 つ以上ある
        // 行は半分に満たず、行が複数あるとは見ない
        let ink = short_lines(COLUMNS[0], &[&[0, 1], &[2, 3], &[4, 5], &[6, 7], &[8, 9]]);
        let (dark, light) = dark_and_light(&ink);
        assert!(!has_multiple_text_rows(&dark, |v| v > 128));
        assert_read_like_the_light_page(dark, light, &ink);
    }

    #[test]
    fn specks_darker_than_the_ground_do_not_stop_the_inversion() {
        // 暗い地 (24) に明るい字の縦の 1 列と、地より暗い (0) 1〜2 画素の点が左の余白に 12 個
        // (合わせて 18 画素)。局所のしきい値は点を前景にするが、点は字の画ほどつながらない
        for art in COLUMNS {
            let ink = strokes(art);
            let (w, h) = (ink[0].len(), ink.len());
            let speck = |x: usize, y: usize| {
                let k = y / 11;
                y % 11 == 3 && k < 12 && (x == 2 || (x == 3 && k % 2 == 1))
            };
            let page = |stroke, ground, dot| {
                plane(w, h, |x, y| match (ink[y][x], speck(x, y)) {
                    (true, _) => stroke,
                    (false, true) => dot,
                    (false, false) => ground,
                })
            };
            assert_eq!(
                (0..h)
                    .flat_map(|y| (0..w).filter(move |&x| speck(x, y)))
                    .count(),
                18
            );
            assert_read_like_the_light_page(page(235, 24, 0), page(20, 231, 255), &ink);
        }
    }

    #[test]
    fn a_dark_column_of_glowing_glyphs_is_inverted_like_its_light_page() {
        // 暗い地 (24) に明るい字 (235) の縦の 1 列。字のまわり 3 画素に、Otsu のしきい値に届かない
        // 光 (100・70・45) がにじむ。字の詰まったところでは窓の暗い側の多くが光で、字の間の地が
        // 光より暗く見えるが、明るい画のまわりは地に数えないので、反転を止めない
        for art in COLUMNS {
            let ink = strokes(art);
            let (w, h) = (ink[0].len(), ink.len());
            // 字の画からの、縦・横・斜めの距離 (3 まで)
            let distance = |x: usize, y: usize| {
                (0..4).find(|&r: &usize| {
                    (y.saturating_sub(r)..(y + r + 1).min(h))
                        .any(|v| (x.saturating_sub(r)..(x + r + 1).min(w)).any(|u| ink[v][u]))
                })
            };
            let glow = [235, 100, 70, 45];
            let mut dark = plane(w, h, |x, y| distance(x, y).map_or(24, |r| glow[r]));
            let mut light = dark.map(|v| 255 - v);
            let (inversion, binary, b) = binarize_page(&mut dark);
            assert!(inversion.inverted);
            assert_eq!(b.ink(), Ink::Strokes);
            let (_, light_binary, light_b) = binarize_page(&mut light);
            assert_eq!((&dark, &binary, b), (&light, &light_binary, light_b));
        }
    }

    /// 製品と同じコーデックでグレーのページを JPEG にして読み戻す。
    fn jpeg_page(page: &Plane, quality: u8) -> Plane {
        use miwake_codec::{DecodeOptions, EncodeOptions, FileFormat, decode, encode};
        let bytes = encode(
            &page.to_image().unwrap(),
            FileFormat::Jpeg,
            &EncodeOptions {
                quality: Some(quality),
                ..Default::default()
            },
        )
        .unwrap();
        let decoded = decode(
            &bytes,
            &DecodeOptions {
                gray: true,
                ..Default::default()
            },
        )
        .unwrap();
        Plane::from_vec(page.width, page.height, decoded.image.to_packed_vec())
    }

    #[test]
    fn a_dark_column_in_a_jpeg_is_inverted_like_its_light_page() {
        // 暗い地に明るい字を描いた列。JPEG で地より暗くなった画素を、別の字として数えない。
        for art in COLUMNS {
            let ink = strokes(art);
            let (dark, _) = dark_and_light(&ink);
            let mut dark = jpeg_page(&dark, 75);
            let ringing = dark
                .data
                .iter()
                .filter(|&&v| v.saturating_add(DARKER_THAN_GROUND) <= 24)
                .count();
            assert!(ringing >= 200, "{ringing}");
            let mut light = dark.map(|v| 255 - v);
            let (inversion, binary, b) = binarize_page(&mut dark);
            assert!(inversion.inverted);
            assert_eq!(b.ink(), Ink::Strokes);
            let (_, light_binary, light_b) = binarize_page(&mut light);
            assert_eq!((&dark, &binary, b), (&light, &light_binary, light_b));
        }
    }

    #[test]
    fn faint_dark_strokes_reduce_the_mean_of_a_jpeg_block() {
        // 同じ明るい画と、そのそばの暗いにじみ。同じ区画に淡い暗画があると、窓をずらすとその平均が地を下回る。
        let page = |letter| {
            plane(16, 8, |x, y| match (x, y) {
                (1, 1..=6) => 240,
                (2, 1..=6) => 37,
                (3..=7, 3..=4) if letter => 24,
                _ => 40,
            })
        };
        assert!(WindowSums::new(&page(false)).has_single_ground(120, 40));
        assert!(!WindowSums::new(&page(true)).has_single_ground(120, 40));
    }

    #[test]
    fn jpeg_ringing_on_a_small_badge_preserves_the_digit_inside() {
        let original = plane(48, 48, |x, y| {
            if (20..28).contains(&x) && (18..30).contains(&y) {
                if x == 20 || x == 27 || y == 18 || y == 29 {
                    return 235;
                }
                if (23..26).contains(&x)
                    && (22..27).contains(&y)
                    && SEVEN_3X5[y - 22].as_bytes()[x - 23] == b'#'
                {
                    return 24;
                }
                return 96;
            }
            24
        });
        let jpeg = jpeg_page(&original, 75);
        let threshold = otsu_threshold(&jpeg.histogram(0..48, 0..48), jpeg.data.len());
        let area = (20..28, 18..30);
        let ground = ground_pixels(&jpeg, threshold, area.0.clone(), area.1.clone());
        assert!(has_framed_ink(
            &jpeg,
            threshold,
            Some(24),
            &ground,
            area,
            &mut None
        ));
    }

    #[test]
    fn faint_short_marks_along_a_light_frame_keep_their_polarity() {
        // 暗い画面 (40) に、明るい (240) 線の幅 2 の枠。枠の上の辺の内側から 0〜3 画素下に、地より
        // 8・9・16 暗い短い横画 (10 × 2) と 3 × 5 の「7」。枠のすぐそばの、地との差の小さい画で、
        // JPEG のにじみと同じ形をしているが、枠の内側の明るさのそろった面の上の字なので、反転せず、局所の
        // しきい値の二値の画像のまま
        let (w, h) = (96, 64);
        for gap in 0..4 {
            for depth in [8, 9, 16] {
                let top = 10 + gap;
                let mut marks: Vec<(usize, usize)> =
                    (0..20).map(|i| (20 + i % 10, top + i / 10)).collect();
                marks.extend(
                    (0..15)
                        .filter(|&i| SEVEN_3X5[i / 3].as_bytes()[i % 3] == b'#')
                        .map(|i| (40 + i % 3, top + i / 3)),
                );
                let frame = |x: usize, y: usize| {
                    (8..88).contains(&x)
                        && (8..56).contains(&y)
                        && !((10..86).contains(&x) && (10..54).contains(&y))
                };
                let gray = plane(w, h, |x, y| {
                    if marks.contains(&(x, y)) {
                        40 - depth
                    } else if frame(x, y) {
                        240
                    } else {
                        40
                    }
                });
                let original = gray.clone();
                let local = sauvola_reference(&original, SAUVOLA_WINDOW, SAUVOLA_K);
                let mut gray = gray;
                let (inversion, binary, _) = binarize_page(&mut gray);
                let case = format!("gap {gap}, depth {depth}");
                assert!(!inversion.inverted, "{case}");
                assert_eq!((&gray, &binary), (&original, &local), "{case}");
            }
        }
    }

    #[test]
    fn dark_bars_beside_light_glyphs_keep_their_polarity() {
        // 暗い地 (40) に明るい字 (240) の縦の 1 列 (幅 32) を、右に 24 画素広げたページ。それだけなら
        // 反転する。字の右の余白に、(1) その行の字の画の右端との間を 2 画素あけた、地より 32 暗い短い
        // 縦画 (2 × 10)、(2) その行の字の画の右端との間を 3 画素あけて右へ延びる、地より 16 暗い横画
        // (6 × 2、字の画から 4〜9 画素)。(1) は明るい画のすぐそばだが、地との差が、画と地の差の 1/8 (25)
        // より大きい。(2) は明るい画から 7 画素より遠くまでつながる。どちらも JPEG のにじみとは見ず、
        // 反転しない
        let ink = strokes(COLUMNS[0]);
        let (w, h) = (ink[0].len() + 24, ink.len());
        // 行 `rows` の字の画の右端
        let right = |rows: std::ops::Range<usize>| {
            rows.filter_map(|y| ink[y].iter().rposition(|&stroke| stroke))
                .max()
                .expect("字の画のある行")
        };
        let page = |bar: &[(usize, usize)], value: u8| {
            plane(w, h, |x, y| {
                if x < ink[0].len() && ink[y][x] {
                    240
                } else if bar.contains(&(x, y)) {
                    value
                } else {
                    40
                }
            })
        };
        let mut plain = page(&[], 0);
        assert!(binarize_page(&mut plain).0.inverted);
        let x = right(42..52) + 3;
        let short: Vec<(usize, usize)> = (0..20).map(|i| (x + i % 2, 42 + i / 2)).collect();
        let x = right(63..65) + 4;
        let long: Vec<(usize, usize)> = (0..12).map(|i| (x + i % 6, 63 + i / 6)).collect();
        for (name, bar, value) in [("short", &short, 8), ("long", &long, 24)] {
            let mut gray = page(bar, value);
            let (inversion, binary, _) = binarize_page(&mut gray);
            assert!(!inversion.inverted, "{name}");
            assert!(bar.iter().all(|&(x, y)| binary.at(x, y) == 0), "{name}");
        }
    }

    // 小さい升目の字形。`#` が画
    /// 5 × 7 の「H」。
    const H_5X7: [&str; 7] = [
        "#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#",
    ];
    /// 5 × 7 の「7」。上の辺に 5 画素、続く 6 行に 1 画素ずつ (11 画素)。
    const SEVEN_5X7: [&str; 7] = [
        "#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#...",
    ];
    /// 3 × 5 の「1」(8 画素)。
    const ONE_3X5: [&str; 5] = [".#.", "##.", ".#.", ".#.", "###"];
    /// 3 × 5 の「7」(7 画素)。
    const SEVEN_3X5: [&str; 5] = ["###", "..#", "..#", ".#.", ".#."];
    /// 7 × 7 の「H」。縦の画は 2 画素幅、横の画は 1 画素幅 (31 画素)。
    const H_7X7: [&str; 7] = [
        "##...##", "##...##", "##...##", "#######", "##...##", "##...##", "##...##",
    ];

    #[test]
    fn a_glyph_on_a_light_button_inside_a_light_frame_keeps_its_polarity() {
        // 暗い画面 (24) に、明るい (240) 200 × 144・線の幅 2 の枠と、その真ん中に明るい 48 × 32 の
        // ボタン。ボタンの真ん中に、高さ 16・画の太さ 2 の「H」を、ボタンより暗い灰色 (150、Otsu の
        // 明るい側) と黒 (24、Otsu の暗い側) で描く。明るい成分の平均では枠の細い画が勝って字の画の
        // 形に見えるが、ボタンの中に、反転しないときの局所のしきい値が前景にする字がある
        let (w, h) = (256, 192);
        let (gw, gh, stroke) = (12, 16, 2);
        let (gx, gy) = ((w - gw) / 2, (h - gh) / 2);
        let glyph = |x: usize, y: usize| {
            (gx..gx + gw).contains(&x)
                && (gy..gy + gh).contains(&y)
                && (x < gx + stroke
                    || x >= gx + gw - stroke
                    || (gy + gh / 2 - 1..gy + gh / 2 + 1).contains(&y))
        };
        let strokes: Vec<(usize, usize)> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| glyph(x, y))
            .collect();
        for ink in [150, 24] {
            let gray = plane(w, h, |x, y| {
                let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
                let frame = (fx..fx + 200).contains(&x)
                    && (fy..fy + 144).contains(&y)
                    && (x < fx + 2 || x >= fx + 198 || y < fy + 2 || y >= fy + 142);
                let button = ((w - 48) / 2..(w + 48) / 2).contains(&x)
                    && ((h - 32) / 2..(h + 32) / 2).contains(&y);
                if glyph(x, y) {
                    ink
                } else if frame || button {
                    240
                } else {
                    24
                }
            });
            assert_kept_with_local_threshold(gray, &strokes, &format!("{ink}"));
        }
    }

    #[test]
    fn a_glyph_on_a_light_title_band_of_a_frame_keeps_its_polarity() {
        // 暗い画面 (24) に、明るい (240) 200 × 144・線の幅 2 の枠。枠の上辺は高さ 32 の塗りの帯で、
        // 帯の真ん中に、高さ 16・画の太さ 2 の「H」を灰色 (150) と黒 (24) で描く。帯と枠は 1 つの
        // 明るい成分で、成分の全体では外接矩形も凸包も 4 分の 1 ほどしか埋めない
        let (w, h) = (256, 192);
        let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
        let (gw, gh, stroke) = (12, 16, 2);
        let (gx, gy) = ((w - gw) / 2, fy + (32 - gh) / 2);
        let glyph = |x: usize, y: usize| {
            (gx..gx + gw).contains(&x)
                && (gy..gy + gh).contains(&y)
                && (x < gx + stroke
                    || x >= gx + gw - stroke
                    || (gy + gh / 2 - 1..gy + gh / 2 + 1).contains(&y))
        };
        let strokes: Vec<(usize, usize)> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| glyph(x, y))
            .collect();
        for ink in [150, 24] {
            let gray = plane(w, h, |x, y| {
                let inside = (fx..fx + 200).contains(&x) && (fy..fy + 144).contains(&y);
                let edge = x < fx + 2 || x >= fx + 198 || y < fy + 32 || y >= fy + 142;
                if glyph(x, y) {
                    ink
                } else if inside && edge {
                    240
                } else {
                    24
                }
            });
            assert_kept_with_local_threshold(gray, &strokes, &format!("{ink}"));
        }
    }

    #[test]
    fn three_bars_on_a_light_button_inside_a_light_frame_keep_their_polarity() {
        // 枠とボタン (上の試験と同じ配置) のボタンの真ん中に、離れた横棒 3 本だけの字 (「三」。幅 14、
        // 太さ 2、間 4) を灰色 (150) と黒 (24) で描く。横棒はどれも外接矩形を埋める
        let (w, h) = (256, 192);
        let strokes: Vec<(usize, usize)> = (0..3)
            .flat_map(|k| {
                let y0 = h / 2 - 7 + 6 * k;
                (y0..y0 + 2).flat_map(|y| (w / 2 - 7..w / 2 + 7).map(move |x| (x, y)))
            })
            .collect();
        for ink in [150, 24] {
            let gray = plane(w, h, |x, y| {
                let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
                let frame = (fx..fx + 200).contains(&x)
                    && (fy..fy + 144).contains(&y)
                    && (x < fx + 2 || x >= fx + 198 || y < fy + 2 || y >= fy + 142);
                let button = ((w - 48) / 2..(w + 48) / 2).contains(&x)
                    && ((h - 32) / 2..(h + 32) / 2).contains(&y);
                if strokes.contains(&(x, y)) {
                    ink
                } else if frame || button {
                    240
                } else {
                    24
                }
            });
            assert_kept_with_local_threshold(gray, &strokes, &format!("{ink}"));
        }
    }

    /// 左上が `(gx, gy)` の、幅 12・高さ 16・画の太さ 2 の「H」の画素。
    fn h_strokes(gx: usize, gy: usize) -> Vec<(usize, usize)> {
        (gy..gy + 16)
            .flat_map(|y| (gx..gx + 12).map(move |x| (x, y)))
            .filter(|&(x, y)| x < gx + 2 || x >= gx + 10 || (gy + 7..gy + 9).contains(&y))
            .collect()
    }

    #[test]
    fn a_glyph_on_a_thick_light_rim_keeps_its_polarity() {
        // 暗い画面 (24) に、明るい (240) 200 × 144・幅 24 の太い縁だけがある。縁の上辺の真ん中に「H」を
        // 灰色 (150) と黒 (24) で描く。縁は外接矩形も凸包も半分ほどしか埋めない成分で、ほかに明るい画が
        // 無いので、明るい画素の連なりの長さの最頻値は縁の幅になる
        let (w, h) = (256, 192);
        let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
        let strokes = h_strokes((w - 12) / 2, fy + 4);
        for ink in [150, 24] {
            let gray = plane(w, h, |x, y| {
                let outer = (fx..fx + 200).contains(&x) && (fy..fy + 144).contains(&y);
                let inner = (fx + 24..fx + 176).contains(&x) && (fy + 24..fy + 120).contains(&y);
                if strokes.contains(&(x, y)) {
                    ink
                } else if outer && !inner {
                    240
                } else {
                    24
                }
            });
            assert_kept_with_local_threshold(gray, &strokes, &format!("{ink}"));
        }
    }

    #[test]
    fn a_glyph_on_a_light_button_inside_a_thick_light_rim_keeps_its_polarity() {
        // 暗い画面 (24) に、明るい (240) 200 × 144・幅 16 の太い縁 (字なし) があり、その内側の真ん中に
        // 明るい 48 × 32 のボタン、ボタンの真ん中に「H」を灰色 (150) と黒 (24) で描く。縁は明るい画素の
        // 連なりの長さの最頻値と、字の画の形の成分の芯の太さを、縁の幅にするが、ボタンの太さの基準には
        // ならない
        let (w, h) = (256, 192);
        let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
        let strokes = h_strokes((w - 12) / 2, (h - 16) / 2);
        for ink in [150, 24] {
            let gray = plane(w, h, |x, y| {
                let outer = (fx..fx + 200).contains(&x) && (fy..fy + 144).contains(&y);
                let inner = (fx + 16..fx + 184).contains(&x) && (fy + 16..fy + 128).contains(&y);
                let button = ((w - 48) / 2..(w + 48) / 2).contains(&x)
                    && ((h - 32) / 2..(h + 32) / 2).contains(&y);
                if strokes.contains(&(x, y)) {
                    ink
                } else if (outer && !inner) || button {
                    240
                } else {
                    24
                }
            });
            assert_kept_with_local_threshold(gray, &strokes, &format!("{ink}"));
        }
    }

    #[test]
    fn a_glyph_on_a_low_title_band_keeps_its_polarity_beside_a_thick_cross() {
        // 暗い画面 (24) に、明るい (240) 200 × 144・線の幅 2 の枠。枠の上辺は高さ 20 の帯で、帯の中央に
        // 高さ 16 の「H」を灰色 (150) と黒 (24) で描く。枠の中には、線の幅 t の明るい「＋」(腕の長さ 40)。
        // 帯を面の候補とみなすかは帯だけで決まり、「＋」の太さ (t = 0 は「＋」なし) では変わらない
        let (w, h) = (256, 192);
        let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
        let strokes = h_strokes((w - 12) / 2, fy + 2);
        let (cx, cy) = (w / 2, fy + 80);
        for t in [0, 2, 4, 8, 12] {
            for ink in [150, 24] {
                let gray = plane(w, h, |x, y| {
                    let inside = (fx..fx + 200).contains(&x) && (fy..fy + 144).contains(&y);
                    let edge = x < fx + 2 || x >= fx + 198 || y < fy + 20 || y >= fy + 142;
                    let across = (cy - t / 2..cy - t / 2 + t).contains(&y);
                    let down = (cx - t / 2..cx - t / 2 + t).contains(&x);
                    let plus = ((cx - 20..cx + 20).contains(&x) && across)
                        || ((cy - 20..cy + 20).contains(&y) && down);
                    if strokes.contains(&(x, y)) {
                        ink
                    } else if (inside && edge) || plus {
                        240
                    } else {
                        24
                    }
                });
                assert_kept_with_local_threshold(gray, &strokes, &format!("{t} {ink}"));
            }
        }
    }

    #[test]
    fn a_single_foreground_pixel_on_a_light_face_keeps_the_polarity() {
        // 暗い画面 (24) に、明るい (240) 200 × 144・線の幅 2 の枠と、枠の中の 24 × 24 の明るい面。面の
        // 中央に暗い画素 (24) が 1 つあれば、反転しないときの二値の前景が面の矩形の中にあるので反転しない。
        // 無ければ、枠の細い画で字の画の形と見て反転する
        let (w, h) = (256, 192);
        let (fx, fy) = ((w - 200) / 2, (h - 144) / 2);
        let (sx, sy) = (w / 2 - 12, h / 2 - 12);
        for dot in [true, false] {
            let mut gray = plane(w, h, |x, y| {
                let frame = (fx..fx + 200).contains(&x)
                    && (fy..fy + 144).contains(&y)
                    && (x < fx + 2 || x >= fx + 198 || y < fy + 2 || y >= fy + 142);
                let face = (sx..sx + 24).contains(&x) && (sy..sy + 24).contains(&y);
                if dot && (x, y) == (w / 2, h / 2) {
                    24
                } else if frame || face {
                    240
                } else {
                    24
                }
            });
            let (inversion, _, _) = binarize_page(&mut gray);
            assert_eq!(inversion.inverted, !dot, "dot {dot}");
        }
    }

    #[test]
    fn a_glyph_darker_than_the_ground_but_near_the_window_mean_keeps_its_polarity() {
        // 地 (32) の左上に、明るい (235) 16 × 16 の 1 画素幅の枠。枠から離れた所に、地より 9 暗い (23)
        // 「H」。字の画の窓は「H」を丸ごと含み、地の中央値は 32 で、平均は字に引かれて約 30.8 になる。
        // 地との差 9 は下限 (8) に届き、局所のしきい値も字を前景にするが、窓の平均との差は 8 に届かない
        let strokes: Vec<(usize, usize)> = (0..7)
            .flat_map(|dy| (0..7).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| H_7X7[dy].as_bytes()[dx] == b'#')
            .map(|(dx, dy)| (40 + dx, 40 + dy))
            .collect();
        assert_eq!(strokes.len(), 31);
        let gray = plane(64, 64, |x, y| {
            let frame = (4..20).contains(&x)
                && (4..20).contains(&y)
                && (x == 4 || x == 19 || y == 4 || y == 19);
            if strokes.contains(&(x, y)) {
                23
            } else if frame {
                235
            } else {
                32
            }
        });
        let sums = WindowSums::new(&gray);
        for &(x, y) in &strokes {
            let window = sums.window(x, y);
            let darker = |by: i32| (23 + by) * window.pixels < window.sum;
            assert!(darker(0) && !darker(8), "({x}, {y})");
        }
        assert_kept_with_local_threshold(gray, &strokes, "H");
    }

    /// 64 × 64 の画面 (明るさ `screen`) の (12, 20) に、1 画素幅の明るい枠 (235) で囲んだ
    /// 40 × 24 の面 (内側の明るさ `inside`) を置き、面の真ん中に字形 `glyph` を明るさ `ink` で
    /// 描いた画像と、字形の画素。
    fn framed_glyph(
        screen: u8,
        inside: u8,
        glyph: &[&str],
        ink: u8,
    ) -> (Plane, Vec<(usize, usize)>) {
        framed((64, 64), (40, 24), (screen, inside), (glyph, ink, 1))
    }

    /// `w` × `h` の画面 (明るさ `screen`) の真ん中に、1 画素幅の明るい枠 (235) で囲んだ
    /// `fw` × `fh` の面 (内側の明るさ `inside`) を置き、面の真ん中に字形 `glyph` を明るさ `ink` で
    /// 描いた画像と、字形の画素。字形の 1 画素は `dot` 四方の点で、点の間を 1 画素空ける (`dot` が 1
    /// なら詰めて描く)。
    fn framed(
        (w, h): (usize, usize),
        (fw, fh): (usize, usize),
        (screen, inside): (u8, u8),
        (glyph, ink, dot): (&[&str], u8, usize),
    ) -> (Plane, Vec<(usize, usize)>) {
        let pitch = if dot == 1 { 1 } else { dot + 1 };
        let (gw, gh) = (
            pitch * (glyph[0].len() - 1) + dot,
            pitch * (glyph.len() - 1) + dot,
        );
        let (left, top) = (w / 2 - gw / 2, h / 2 - gh / 2);
        let strokes: Vec<(usize, usize)> = (0..glyph.len())
            .flat_map(|dy| (0..glyph[dy].len()).map(move |dx| (dx, dy)))
            .filter(|&(dx, dy)| glyph[dy].as_bytes()[dx] == b'#')
            .flat_map(|(dx, dy)| {
                (0..dot * dot)
                    .map(move |i| (left + pitch * dx + i % dot, top + pitch * dy + i / dot))
            })
            .collect();
        let (x0, y0) = ((w - fw) / 2, (h - fh) / 2);
        let gray = plane(w, h, |x, y| {
            if strokes.contains(&(x, y)) {
                ink
            } else if !(x0..x0 + fw).contains(&x) || !(y0..y0 + fh).contains(&y) {
                screen
            } else if x == x0 || x == x0 + fw - 1 || y == y0 || y == y0 + fh - 1 {
                235
            } else {
                inside
            }
        });
        (gray, strokes)
    }

    /// 反転せず、局所のしきい値の二値の画像のままで、字形の画素 `strokes` がどれも前景に残ること。
    fn assert_kept_with_local_threshold(mut gray: Plane, strokes: &[(usize, usize)], case: &str) {
        let original = gray.clone();
        let local = sauvola_reference(&original, SAUVOLA_WINDOW, SAUVOLA_K);
        let (inversion, binary, _) = binarize_page(&mut gray);
        assert!(!inversion.inverted, "{case}");
        assert_eq!((&gray, &binary), (&original, &local), "{case}");
        assert!(strokes.iter().all(|&(x, y)| binary.at(x, y) == 0), "{case}");
    }

    #[test]
    fn a_glyph_as_dark_as_the_screen_inside_a_framed_button_keeps_its_polarity() {
        // 暗い画面 (24) の、1 画素幅の明るい枠 (235) で囲んだボタンの真ん中に、画面と同じ明るさの
        // 「H」。ボタンの内側が Otsu の暗い側に入る明るさ (40・64) では、明るい側は枠だけで、暗い
        // 側の中央値 (画面) と字が同じ明るさになる。字はその場所の地 (ボタンの内側) より暗い
        for inside in [40, 64, 100, 150] {
            let (gray, strokes) = framed_glyph(24, inside, &H_5X7, 24);
            assert_kept_with_local_threshold(gray, &strokes, &format!("{inside}"));
        }
    }

    #[test]
    fn small_dark_digits_inside_a_frame_keep_their_polarity() {
        // 灰色の地 (枠の内外とも 70) の、1 画素幅の明るい枠 (235) の真ん中に、暗い (10) 小さい
        // 数字。5 × 7 の「7」は 11 画素、3 × 5 の「1」「7」は 8 画素と 7 画素で、字が小さくても、
        // 地より暗い画が数行にわたってつながる
        for (name, digit) in [
            ("7 (5 x 7)", &SEVEN_5X7[..]),
            ("1 (3 x 5)", &ONE_3X5[..]),
            ("7 (3 x 5)", &SEVEN_3X5[..]),
        ] {
            let (gray, strokes) = framed_glyph(70, 70, digit, 10);
            assert_kept_with_local_threshold(gray, &strokes, name);
        }
    }

    #[test]
    fn dark_glyphs_inside_a_bright_frame_keep_their_polarity_when_the_window_misses_them() {
        // 枠の内側の、明るさのそろった面の上の暗い字。どれも、窓の地との比べ方では見つからないが、
        // 反転しないときの局所のしきい値は字を前景に残す
        let cases = [
            // 48 × 48 の画面 (24) の、外寸 12 × 12 のバッジ (内側 96) に 3 × 5 の「7」(24)。枠から
            // BLEED 離れた内側は 4 × 4 で、窓の地の画素が足りない
            (
                "badge",
                framed((48, 48), (12, 12), (24, 96), (&SEVEN_3X5, 24, 1)),
            ),
            // 枠の内外とも 70 の地に、2 × 2 の点を 1 画素ずつ空けて描いた 3 × 5 の「7」(10)。点は
            // 4 画素ずつで、つながらない
            (
                "dots",
                framed((64, 64), (40, 32), (70, 70), (&SEVEN_3X5, 10, 2)),
            ),
            // 枠の内外とも 24 の暗い地に、地より 6 だけ暗い「H」(18)。地との差が下限 (8) に届かない
            ("faint", framed_glyph(24, 24, &H_5X7, 18)),
        ];
        for (name, (gray, strokes)) in cases {
            assert_kept_with_local_threshold(gray, &strokes, name);
        }
    }

    #[test]
    fn gray_paper_with_darker_text_keeps_its_polarity_beside_a_bright_frame() {
        // 灰色の紙 (70) に暗い字 (10) の列と、明るい枠線 (235)。Otsu は紙と字を暗い側に入れ、明るい
        // 側は細い枠線だけになる。暗い側に字があるので、反転すると字が消える
        let ink = strokes(COLUMNS[0]);
        let (w, h) = (ink[0].len(), ink.len());
        let frame = |x: usize, y: usize| {
            (2..w - 2).contains(&x)
                && (2..h - 2).contains(&y)
                && (x == 2 || x == w - 3 || y == 2 || y == h - 3)
        };
        let mut gray = plane(w, h, |x, y| {
            if frame(x, y) {
                235
            } else if ink[y][x] {
                10
            } else {
                70
            }
        });
        let original = gray.clone();
        let (inversion, binary, _) = binarize_page(&mut gray);
        assert!(!inversion.inverted);
        assert_eq!(gray, original);
        // 字の画は、局所のしきい値で二値のインクに残る
        let found = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| ink[y][x] && binary.at(x, y) == 0)
            .count();
        let total = ink.iter().flatten().filter(|&&stroke| stroke).count();
        assert!(found * 10 >= total * 9, "{found} of {total}");
    }

    #[test]
    fn a_light_panel_on_a_dark_screen_keeps_its_polarity() {
        // 暗い画面 (24) の中の明るい面 (245) に暗い字 (20) の列。明るい側は面で、自分の外接矩形の
        // 大半を埋める
        let ink = strokes(COLUMNS[0]);
        let (w, h) = (ink[0].len(), ink.len());
        // 面は字の列のまわりに 4 画素広い
        let panel = |x: usize, y: usize| (36..w + 44).contains(&x) && (16..h + 24).contains(&y);
        let text = |x: usize, y: usize| {
            (40..w + 40).contains(&x) && (20..h + 20).contains(&y) && ink[y - 20][x - 40]
        };
        let mut gray = plane(w + 80, h + 40, |x, y| match (panel(x, y), text(x, y)) {
            (_, true) => 20,
            (true, false) => 245,
            (false, false) => 24,
        });
        let original = gray.clone();
        assert!(!binarize_page(&mut gray).0.inverted);
        assert_eq!(gray, original);
    }

    #[test]
    fn a_small_dark_glyph_on_gray_paper_keeps_its_polarity_inside_a_bright_frame() {
        // 灰色の紙 (70) の真ん中に暗い字が 1 つ (60 画素) と、端から 2 画素内側の 1 画素幅の明るい
        // 枠 (235)。紙を広げて、字の画素が画像の 1% に満たなくても、字と紙の差が 32 に満たなく
        // ても、反転しないときの局所のしきい値が字を前景にするなら、反転せず、その二値の画像のまま
        let column = strokes(COLUMNS[0]);
        for side in [100, 300] {
            let corner = side / 2 - 8;
            // 10 字目「る」の升目を真ん中に置く
            let ink = |x: usize, y: usize| {
                (corner..corner + 16).contains(&x)
                    && (corner..corner + 16).contains(&y)
                    && column[8 + 16 * 9 + y - corner][8 + x - corner]
            };
            let frame = |x: usize, y: usize| {
                (2..side - 2).contains(&x)
                    && (2..side - 2).contains(&y)
                    && (x == 2 || x == side - 3 || y == 2 || y == side - 3)
            };
            let pixels = || (0..side).flat_map(|y| (0..side).map(move |x| (x, y)));
            assert_eq!(pixels().filter(|&(x, y)| ink(x, y)).count(), 60);
            for (level, kept) in [(10, true), (39, true), (45, true), (50, true), (55, false)] {
                let mut gray = plane(side, side, |x, y| {
                    if frame(x, y) {
                        235
                    } else if ink(x, y) {
                        level
                    } else {
                        70
                    }
                });
                let original = gray.clone();
                let local = sauvola_reference(&original, SAUVOLA_WINDOW, SAUVOLA_K);
                let found = |binary: &Plane| {
                    pixels()
                        .filter(|&(x, y)| ink(x, y) && binary.at(x, y) == 0)
                        .count()
                };
                // 地との差が 15 の字は、局所のしきい値でもほとんど前景にならない
                assert_eq!(found(&local) == 60, kept, "{side}, {level}");
                let (inversion, binary, _) = binarize_page(&mut gray);
                if kept {
                    assert!(!inversion.inverted, "{side}, {level}");
                    assert_eq!((&gray, &binary), (&original, &local), "{side}, {level}");
                    assert_eq!(found(&binary), 60, "{side}, {level}");
                }
            }
        }
    }

    #[test]
    fn light_surfaces_set_apart_keep_their_polarity() {
        // 暗い画面 (24) の明るい面 (240) に、暗い字 (20)。面の間の暗い画面で、明るい画素の外接矩形
        // は半分も埋まらないが、面はそれぞれ自分の外接矩形をほぼ埋める
        let column = strokes(COLUMNS[0]);
        // 左上が (left, top) の 32 × 32 の面の真ん中に、k 字目の字
        let panel = |left: usize, top: usize, k: usize, x: usize, y: usize| {
            let inside = |v: usize, from: usize| (from..from + 32).contains(&v);
            (inside(x, left) && inside(y, top)).then(|| {
                let (u, v) = (x - left, y - top);
                let stroke = (8..24).contains(&u) && (8..24).contains(&v) && column[16 * k + v][u];
                if stroke { 20 } else { 240 }
            })
        };
        // 同じ高さに離れて並ぶ 2 つのボタン
        let buttons = plane(200, 64, |x, y| {
            panel(16, 16, 2, x, y)
                .or_else(|| panel(152, 16, 9, x, y))
                .unwrap_or(24)
        });
        // 明るい札と、離れた 2 × 2 の明るい点 (カーソル)
        let cursor = plane(200, 64, |x, y| {
            if (8..10).contains(&x) && (8..10).contains(&y) {
                240
            } else {
                panel(152, 16, 2, x, y).unwrap_or(24)
            }
        });
        for mut gray in [buttons, cursor] {
            let original = gray.clone();
            assert!(!binarize_page(&mut gray).0.inverted);
            assert_eq!(gray, original);
        }
    }

    #[test]
    fn tilted_light_surfaces_keep_their_polarity() {
        // 暗い画面 (24) の、傾いた辺の明るい面 (240) に暗い字 (24)。面の外接矩形は半分ほどしか
        // 埋まらないが、凸包はほぼ埋まる。反転せず、局所のしきい値で字を前景に残す
        let column = strokes(COLUMNS[0]);
        // 対角線が縦横 33 の菱形の中央に、縦 11 画素の「1」
        let diamond = plane(64, 64, |x, y| {
            let inside = x.abs_diff(32) + y.abs_diff(32) <= 16;
            let one = x == 32 && (27..38).contains(&y);
            if inside && !one { 240 } else { 24 }
        });
        // 底辺 64・高さ 48 の三角の、下寄りの真ん中に、10 字目「る」(16 × 16)
        let triangle = plane(96, 64, |x, y| {
            let inside = (8..56).contains(&y) && 2 * x.abs_diff(48) <= 64 * (y - 8) / 48;
            let glyph = (40..56).contains(&x)
                && (36..52).contains(&y)
                && column[8 + 16 * 9 + y - 36][8 + x - 40];
            if inside && !glyph { 240 } else { 24 }
        });
        for mut gray in [diamond, triangle] {
            let original = gray.clone();
            let local = sauvola_reference(&original, SAUVOLA_WINDOW, SAUVOLA_K);
            let (inversion, binary, _) = binarize_page(&mut gray);
            assert!(!inversion.inverted);
            assert_eq!((&gray, &binary), (&original, &local));
        }
    }

    #[test]
    fn scattered_light_points_keep_their_polarity() {
        // 幅 64・高さ 192 の暗いページ (20) に、明るい点 (200) が 6 行ごとに 1 つずつ散らばる。字の
        // 画の大きさの明るい成分が無い
        for sparkle in [false, true] {
            let mut gray = plane(64, 192, |x, y| {
                let k = y / 6;
                let (left, top) = ((17 * k + 5) % 54 + 2, 6 * k);
                let lit = if sparkle {
                    // 斜めに並ぶ 4 つの光点 (8 近傍で 1 つの成分、長い辺 4)
                    k % 2 == 0 && x >= left && x - left == y - top && x - left < 4
                } else {
                    // 1〜2 画素の点
                    let size = 1 + k % 2;
                    y - top < size && (left..left + size).contains(&x)
                };
                if lit { 200 } else { 20 }
            });
            let original = gray.clone();
            assert!(!binarize_page(&mut gray).0.inverted, "{sparkle}");
            assert_eq!(gray, original);
        }
    }
}
