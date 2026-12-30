//! 経路の同値性の試験。
//!
//! 全位置のスコアを基準実装で計算し、ここで素朴に選んだ結果 (しきい値 → 並べ替え → 素朴な NMS → limit) と、
//! 各経路の `find`・`find_all`・`score_map` の結果が、座標・順序・スコアのビット列まで一致することを確かめる。
//!
//! SIMD の水準 (`miwake_core::simd::set_level`) はプロセス全体の設定なので、ここの試験では変えない
//! (並行して走るほかの試験のカーネルまで変わる)。変える試験は `tests/simd_override.rs` に置く。

use miwake_core::{Image, Layout, PixelFormat, Rect, SampleType};

use crate::bound::{BlockPlan, BoundScratch};
use crate::kernels::Kernels;
use crate::prep::Prepared;
use crate::reference;
use crate::score::{corr_score, key_of};
use crate::stop::Stop;
use crate::window::{IntSample, RowSums, SumsRow, fits_u32};
use crate::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// 画像の種類。
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// 一様な乱数。
    Noise,
    /// 0・1・255 の 3 値。
    Ternary,
    /// 滑らかな模様と小さな雑音。
    Smooth,
    /// 平坦な領域が多い (UI 風)。
    Flat,
}

fn value(rng: &mut Rng, kind: Kind, x: u32, y: u32, c: usize) -> u8 {
    match kind {
        Kind::Noise => rng.below(256) as u8,
        Kind::Ternary => [0u8, 1, 255][rng.below(3) as usize],
        Kind::Smooth => {
            let v =
                (x as f64 * 0.37 + c as f64).sin() * 60.0 + (y as f64 * 0.23).cos() * 50.0 + 128.0;
            (v as i64 + rng.below(9) as i64 - 4).clamp(0, 255) as u8
        }
        Kind::Flat => {
            if (x / 7 + y / 5).is_multiple_of(3) {
                (rng.below(256)) as u8
            } else {
                [255u8, 240, 30][((x / 11 + y / 9) % 3) as usize]
            }
        }
    }
}

fn make_u8(rng: &mut Rng, w: u32, h: u32, layout: Layout, kind: Kind) -> Image {
    let cpp = layout.channels();
    let mut bytes = vec![0u8; (w * h) as usize * cpp];
    for y in 0..h {
        for x in 0..w {
            for c in 0..cpp {
                bytes[((y * w + x) as usize) * cpp + c] = value(rng, kind, x, y, c);
            }
        }
    }
    Image::from_packed(w, h, PixelFormat::new(SampleType::U8, layout), &bytes).unwrap()
}

fn to_u16(img: &Image, rng: &mut Rng) -> Image {
    let (w, h) = (img.width(), img.height());
    let mut out = Vec::new();
    for y in 0..h {
        for &v in img.row(y) {
            let v = ((v as u16) * 257).saturating_add(rng.below(3) as u16);
            out.extend_from_slice(&v.to_ne_bytes());
        }
    }
    Image::from_packed(w, h, img.format().with_sample(SampleType::U16), &out).unwrap()
}

fn to_f32(img: &Image) -> Image {
    let (w, h) = (img.width(), img.height());
    let mut out = Vec::new();
    for y in 0..h {
        for &v in img.row(y) {
            out.extend_from_slice(&(v as f32 / 255.0).to_ne_bytes());
        }
    }
    Image::from_packed(w, h, img.format().with_sample(SampleType::F32), &out).unwrap()
}

/// 画像の一部を切り出してテンプレートにする。`noise` 個の要素を少し変える。
fn cut(img: &Image, rect: Rect, rng: &mut Rng, noise: usize) -> Image {
    let t = img.crop(rect).unwrap().copy();
    if noise == 0 || t.sample_type() != SampleType::U8 {
        return t;
    }
    let mut bytes = t.to_packed_vec();
    for _ in 0..noise {
        let i = rng.below(bytes.len() as u64) as usize;
        bytes[i] = bytes[i].wrapping_add(1 + rng.below(20) as u8);
    }
    Image::from_packed(t.width(), t.height(), t.format(), &bytes).unwrap()
}

/// 積和の指標 ([`Metric::ALL`] のうち積和から求まるもの、同じ順)。
const CORR: [Metric; 6] = {
    let mut out = [Metric::Zncc; 6];
    let (mut i, mut n) = (0, 0);
    while i < Metric::ALL.len() {
        if Metric::ALL[i].is_correlation() {
            out[n] = Metric::ALL[i];
            n += 1;
        }
        i += 1;
    }
    assert!(n == out.len());
    out
};

/// テンプレートの準備。中断も期限も無しで、成功するはずの入力に使う (失敗や中断を試す箇所は
/// [`Prepared::new`] を直接呼ぶ)。
fn prepared(
    image: &Image,
    template: &Image,
    mask: &MaskMode,
    metric: Metric,
    tolerance: f64,
) -> Prepared {
    Prepared::new(image, template, mask, metric, tolerance, Stop::default()).unwrap()
}

/// アルファの値が異なる同点を作り、照合する色だけを並べた場合と、全位置のスコアと
/// 同点の選び方が変わらないことを確かめる。切り抜きの左右に余白を残す。
#[test]
fn pixel_ignores_source_alpha_on_short_windows() {
    for layout in [Layout::Bgr, Layout::Rgb, Layout::Gray] {
        let data = |x: u32, y: u32, c: usize| ((x % 23 * 79 + y * 67 + c as u32 * 37) % 251) as u8;
        let plain = Image::from_fn_u8(306, 21, layout, data).unwrap();
        let alpha = Image::from_fn_u8(306, 21, layout.with_alpha(), |x, y, c| {
            if c == layout.channels() {
                (x ^ y) as u8
            } else {
                data(x, y, c)
            }
        })
        .unwrap();
        for (w, h) in [(1, 1), (2, 2), (1, 7), (3, 5), (4, 4), (7, 6), (16, 16)] {
            let template = plain.crop(Rect::new(12, 3, w, h)).unwrap();
            for metric in [Metric::Pixel, Metric::PixelRms] {
                let options = MatchOptions {
                    metric,
                    roi: Some(Rect::new(2, 1, 300, 19)),
                    threshold: Threshold::Value(1.0),
                    ..Default::default()
                };
                let best = find(&plain, &template, &options).unwrap().unwrap();
                assert_eq!(find(&alpha, &template, &options).unwrap(), Some(best));
                assert_eq!(
                    find_all(&alpha, &template, &options).unwrap(),
                    find_all(&plain, &template, &options).unwrap()
                );
                assert_eq!(
                    score_map(&alpha, &template, &options)
                        .unwrap()
                        .to_packed_vec(),
                    score_map(&plain, &template, &options)
                        .unwrap()
                        .to_packed_vec()
                );
            }
        }
    }
}

#[test]
fn pixel_exact_search_with_alpha_uses_first_matching_color() {
    let img = Image::from_fn_u8(96, 96, Layout::Bgra, |x, y, c| {
        if c == 3 {
            (x + y) as u8
        } else if c == 1 {
            y as u8
        } else {
            (x % 32) as u8
        }
    })
    .unwrap();
    let tpl = img.crop(Rect::new(51, 63, 8, 8)).unwrap();
    for metric in [Metric::Pixel, Metric::PixelRms] {
        let opts = MatchOptions {
            metric,
            ..Default::default()
        };
        let (best, report) = find_with_report(&img, &tpl, &opts).unwrap();
        let best = best.unwrap();
        assert_eq!((best.x, best.y, best.score), (19, 63, 1.0));
        assert_eq!(report.evaluated, 1);
    }
}

#[test]
fn score_map_with_color_runs_matches_direct_in_every_pixel() {
    for layout in [Layout::Gray, Layout::GrayA, Layout::Rgb, Layout::Bgra] {
        // アルファは色と無関係に変える。各チャネルの増える変化と減る変化の両方を、原点が 0 でない ROI、
        // タイルの境目、右端の短い端数をまたいで比べる
        let image = Image::from_fn_u8(350, 44, layout, |x, y, c| {
            if Some(c) == layout.alpha_index() {
                return (x ^ y) as u8;
            }
            ((x / 17 * 73 + y % 9 * 131 + c as u32 * 191) % 256) as u8
        })
        .unwrap();
        let template = image.crop(Rect::new(21, 3, 32, 12)).unwrap();
        for width in [288, 302, 319] {
            let opts = MatchOptions {
                roi: Some(Rect::new(5, 4, width, 32)),
                mask: MaskMode::Off,
                ..MatchOptions::default()
            };
            let prep = prepared(&image, &template, &opts.mask, opts.metric, 0.0);
            let edges = edge_map::TemplateEdges::new(&prep, Stop::default())
                .unwrap()
                .expect("sparse template");
            assert!(
                edge_map::TileEdges::new(&edges, &image, 5, 4, 256, 8, Stop::default())
                    .unwrap()
                    .is_some()
            );
            for metric in CORR {
                let auto = MatchOptions {
                    metric,
                    ..opts.clone()
                };
                let direct = MatchOptions {
                    path: Path::Direct,
                    ..auto.clone()
                };
                let expected = score_map(&image, &template, &direct).unwrap();
                let actual = score_map(&image, &template, &auto).unwrap();
                assert_eq!(
                    actual.to_packed_vec(),
                    expected.to_packed_vec(),
                    "{layout:?} {width} {metric:?}"
                );
            }
        }
    }
}

#[test]
fn score_map_recovers_large_unsigned_dot_products() {
    // Even the darkest window has a dot product above i32::MAX.
    let image = Image::from_fn_u8(156, 131, Layout::Rgb, |x, y, c| {
        224 + ((x / 20 + y + c as u32) % 32) as u8
    })
    .unwrap();
    let template = image.crop(Rect::new(13, 2, 128, 128)).unwrap();
    let opts = MatchOptions {
        metric: Metric::Zncc,
        ..MatchOptions::default()
    };
    let expected = score_map(
        &image,
        &template,
        &MatchOptions {
            path: Path::Direct,
            ..opts.clone()
        },
    )
    .unwrap();
    assert_eq!(
        score_map(&image, &template, &opts).unwrap().to_packed_vec(),
        expected.to_packed_vec()
    );
}

type Hit = (u32, u32, u64, u32);

fn hits(ms: &[Match]) -> Vec<Hit> {
    ms.iter()
        .map(|m| (m.x, m.y, m.score.to_bits(), m.template))
        .collect()
}

/// 基準実装の全スコア (`opts.roi` の中、行優先) と、その幅。しきい値と経路には依らない。
fn reference_scores(image: &Image, template: &Image, opts: &MatchOptions) -> (Vec<f64>, usize) {
    let area = match opts.roi {
        Some(r) => image.crop(r).unwrap(),
        None => image.clone(),
    };
    let prep = prepared(&area, template, &opts.mask, opts.metric, opts.tolerance);
    let nx = area.width() as usize - prep.w + 1;
    (reference::score_map(&area, &prep, opts.metric), nx)
}

/// 画像の 1 要素を、型ごとの値のまま読む (整数はそのまま、`f32` は `f64` に直す)。
fn element(img: &Image, x: usize, y: usize, channel: usize) -> (u64, f64) {
    let k = x * img.channels() + channel;
    match img.sample_type() {
        SampleType::U8 => (u64::from(img.row(y as u32)[k]), 0.0),
        SampleType::U16 => (u64::from(img.row_u16(y as u32)[k]), 0.0),
        SampleType::F32 => (0, f64::from(img.row_f32(y as u32)[k])),
    }
}

/// 試験の側で持つ、同点を決める値 (差の二乗の平均)。整数の画像は二乗和と要素の数、`f32` の画像は
/// 割った値。1 つの画像の上の値どうしだけを比べる。
#[derive(Clone, Copy, Debug)]
enum NaiveTie {
    Ratio(u64, u64),
    Mean(f64),
}

impl NaiveTie {
    /// 小さい順。整数は、割らずに掛け合わせて比べる (本体の比較の関数は使わない)。
    fn order(self, other: NaiveTie) -> std::cmp::Ordering {
        match (self, other) {
            (NaiveTie::Ratio(a, n), NaiveTie::Ratio(b, m)) => {
                (u128::from(a) * u128::from(m)).cmp(&(u128::from(b) * u128::from(n)))
            }
            (NaiveTie::Mean(a), NaiveTie::Mean(b)) => a.total_cmp(&b),
            _ => panic!("ties of an integer image and of a float image never meet"),
        }
    }
}

/// `pixel` と `pixel_rms` でスコアが同じ位置の順を決める値 (差の二乗の平均) を、全位置について素朴に
/// 求めたもの (`opts.roi` の中、行優先)。指標がそのどちらにも決まらないときは、すべて 0。
///
/// 本体の計算 (基準実装の `mean_square_at`、探索の窓の計算、`score` の関数) を使わず、画像の要素を
/// 直接読む。除くのは、マスクの外の画素 (整数は 0、`f32` は 0 以下) と、色でないチャネル (アルファ)。
/// 整数は二乗和を整数で足して、足した要素の数と一緒に持つ。`f32` は `f64` で行優先・画像のチャネルの
/// 順に足してから、足した要素の数で割る。
fn naive_ties(image: &Image, template: &Image, opts: &MatchOptions) -> Vec<NaiveTie> {
    let area = match opts.roi {
        Some(r) => image.crop(r).unwrap(),
        None => image.clone(),
    };
    let (tw, th) = (template.width() as usize, template.height() as usize);
    let nx = area.width() as usize - tw + 1;
    let ny = area.height() as usize - th + 1;
    let float = area.sample_type() == SampleType::F32;
    let prep = prepared(&area, template, &opts.mask, opts.metric, opts.tolerance);
    let resolved = prep.resolve_metric(opts.metric);
    if !matches!(resolved, Metric::Pixel | Metric::PixelRms) {
        let zero = if float {
            NaiveTie::Mean(0.0)
        } else {
            NaiveTie::Ratio(0, 1)
        };
        return vec![zero; nx * ny];
    }
    // 色のチャネルの組 (画像の中の位置、テンプレートの中の位置) を、画像の中の位置の順に
    let mut pairs: Vec<(usize, usize)> =
        match (area.layout().rgb_indices(), template.layout().rgb_indices()) {
            (Some(i), Some(t)) => (0..3).map(|k| (i[k], t[k])).collect(),
            _ => vec![(0, 0)],
        };
    pairs.sort_unstable();
    let kept = |x: usize, y: usize| {
        let positive = |img: &Image, channel| {
            let (int, float) = element(img, x, y, channel);
            int != 0 || float > 0.0
        };
        match &opts.mask {
            MaskMode::Off => true,
            MaskMode::Alpha => template
                .layout()
                .alpha_index()
                .is_none_or(|a| positive(template, a)),
            MaskMode::Image(mask) => (0..mask.layout().color_channels()).any(|c| positive(mask, c)),
        }
    };
    let mut out = Vec::with_capacity(nx * ny);
    for y in 0..ny {
        for x in 0..nx {
            let (mut ints, mut floats, mut count) = (0u64, 0.0f64, 0u64);
            for ty in 0..th {
                for tx in (0..tw).filter(|&tx| kept(tx, ty)) {
                    for &(ic, tc) in &pairs {
                        let (ai, af) = element(&area, x + tx, y + ty, ic);
                        let (bi, bf) = element(template, tx, ty, tc);
                        ints += ai.abs_diff(bi).pow(2);
                        floats += (af - bf) * (af - bf);
                        count += 1;
                    }
                }
            }
            out.push(if float {
                let mean = floats / count as f64;
                NaiveTie::Mean(if mean.is_nan() { f64::INFINITY } else { mean })
            } else {
                NaiveTie::Ratio(ints, count)
            });
        }
    }
    out
}

/// 基準実装の全スコア ([`reference_scores`]) と、同点を決める値 ([`naive_ties`]) から、素朴に選んだ結果。
/// 並べ方は、スコアの良い順、同点を決める値の小さい順、y の小さい順、x の小さい順 (本体の比較の関数は
/// 使わない)。
fn naive(
    scores: &[f64],
    ties: &[NaiveTie],
    nx: usize,
    template: &Image,
    opts: &MatchOptions,
    best: bool,
) -> Vec<Hit> {
    assert_eq!(scores.len(), ties.len());
    let (ox, oy) = opts.roi.map_or((0, 0), |r| (r.x, r.y));
    let thr = opts
        .threshold
        .resolve(opts.metric)
        .unwrap()
        .map(|t| key_of(opts.metric, t));
    let mut c: Vec<(f64, f64, u32, u32, NaiveTie)> = scores
        .iter()
        .zip(ties)
        .enumerate()
        .map(|(i, (&s, &tie))| {
            (
                key_of(opts.metric, s),
                s,
                (i % nx) as u32 + ox,
                (i / nx) as u32 + oy,
                tie,
            )
        })
        .filter(|&(k, ..)| thr.is_none_or(|t| k >= t))
        .collect();
    c.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(a.4.order(b.4))
            .then(a.3.cmp(&b.3))
            .then(a.2.cmp(&b.2))
    });
    if best {
        return c
            .first()
            .map(|&(_, s, x, y, _)| (x, y, s.to_bits(), 0))
            .into_iter()
            .collect();
    }
    let (w, h) = (template.width(), template.height());
    let mut kept: Vec<(f64, f64, u32, u32, NaiveTie)> = Vec::new();
    for cand in c {
        let r = Rect::new(cand.2, cand.3, w, h);
        if opts.max_overlap < 1.0
            && kept
                .iter()
                .any(|k| r.iou(&Rect::new(k.2, k.3, w, h)) > opts.max_overlap)
        {
            continue;
        }
        kept.push(cand);
        if opts.limit.is_some_and(|l| kept.len() >= l) {
            break;
        }
    }
    if opts.limit == Some(0) {
        kept.clear();
    }
    kept.iter()
        .map(|&(_, s, x, y, _)| (x, y, s.to_bits(), 0))
        .collect()
}

/// 8×8 で小さいテンプレートにも枝刈りを使う。マスクと細長い窓では
/// ブロックが揃わない場合があるため、直接計算を残す。
#[test]
fn small_correlation_route_matches_direct_at_64_pixels() {
    let mut rng = Rng(675);
    for layout in [Layout::Gray, Layout::Rgb] {
        let img = make_u8(&mut rng, 90, 38, layout, Kind::Smooth);
        for (w, h, expected) in [
            (7, 9, Path::Direct),
            (8, 8, Path::Pruned),
            (9, 9, Path::Pruned),
            (12, 12, Path::Pruned),
            (12, 15, Path::Pruned),
            (13, 15, Path::Pruned),
            (4, 16, Path::Pruned),
            (64, 1, Path::Direct),
            (15, 15, Path::Pruned),
        ] {
            let tpl = cut(&img, Rect::new(11, 8, w, h), &mut rng, 3);
            let masked = MaskMode::Image(
                Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| u8::from((x + y) % 5 > 0)).unwrap(),
            );
            for (mask, path) in [(MaskMode::Alpha, expected), (masked, Path::Direct)] {
                let opts = MatchOptions {
                    mask,
                    metric: Metric::Zncc,
                    threshold: Threshold::Off,
                    limit: Some(7),
                    ..Default::default()
                };
                let direct = MatchOptions {
                    path: Path::Direct,
                    ..opts.clone()
                };
                let key = |m: Match| (m.x, m.y, m.score.to_bits());
                let (best, report) = find_with_report(&img, &tpl, &opts).unwrap();
                assert_eq!(best.map(key), find(&img, &tpl, &direct).unwrap().map(key));
                assert_eq!(report.path, path, "{layout:?} {w}×{h}");
                if path == Path::Pruned {
                    let block = match (w, h) {
                        (9, 9) | (12, 12) | (12, 15) | (15, 15) => 3,
                        _ => 2,
                    };
                    assert_eq!(report.block, Some(block));
                }
                let (all, report) = find_all_with_report(&img, &tpl, &opts).unwrap();
                assert_eq!(report.path, Path::Direct);
                assert_eq!(hits(&all), hits(&find_all(&img, &tpl, &direct).unwrap()));
            }
        }
    }
}

/// 基準のスコアの上位から、しきい値の候補を選ぶ。
fn thresholds(scores: &[f64], metric: Metric) -> Vec<f64> {
    let mut s = scores.to_vec();
    s.retain(|v| !v.is_nan());
    s.sort_by(|a, b| key_of(metric, *b).total_cmp(&key_of(metric, *a)));
    let mut out = Vec::new();
    for &i in &[0usize, 3, 12] {
        if let Some(&v) = s.get(i.min(s.len() - 1)) {
            out.extend([v, v.next_up(), v.next_down()]);
        }
    }
    out
}

/// 全経路で find と find_all が素朴な結果と一致することを確かめる。
fn check_all_paths(image: &Image, template: &Image, base: &MatchOptions, blocks: &[Option<u32>]) {
    let mut paths: Vec<(Path, Option<u32>)> = vec![
        (Path::Reference, None),
        (Path::Direct, None),
        (Path::Auto, None),
    ];
    for &b in blocks {
        paths.push((Path::Pruned, b));
    }
    let (scores, nx) = reference_scores(image, template, base);
    let ties = naive_ties(image, template, base);
    let ths = thresholds(&scores, base.metric);
    let mut threshold_set: Vec<Threshold> = ths.iter().map(|&t| Threshold::Value(t)).collect();
    threshold_set.push(Threshold::Off);
    for th in threshold_set {
        let opts = MatchOptions {
            threshold: th,
            ..base.clone()
        };
        let want_best = naive(&scores, &ties, nx, template, &opts, true);
        let want_all = if th == Threshold::Off {
            None
        } else {
            Some(naive(&scores, &ties, nx, template, &opts, false))
        };
        for &(path, block) in &paths {
            let o = MatchOptions {
                path,
                block,
                ..opts.clone()
            };
            let got = find(image, template, &o).unwrap();
            assert_eq!(
                hits(&got.into_iter().collect::<Vec<_>>()),
                want_best,
                "find: path={path:?} block={block:?} metric={:?} th={th:?}",
                o.metric
            );
            if let Some(want) = &want_all {
                let got = find_all(image, template, &o).unwrap();
                assert_eq!(
                    &hits(&got),
                    want,
                    "find_all: path={path:?} block={block:?} metric={:?} th={th:?}",
                    o.metric
                );
            }
        }
    }
}

const BLOCKS: [Option<u32>; 5] = [None, Some(1), Some(2), Some(3), Some(4)];

#[test]
fn gray_all_metrics_all_paths() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for kind in [Kind::Noise, Kind::Ternary, Kind::Smooth, Kind::Flat] {
        let img = make_u8(&mut rng, 37, 29, Layout::Gray, kind);
        for (tw, th) in [(7u32, 5u32), (9, 9), (12, 4), (1, 1)] {
            let tx = rng.below((37 - tw + 1) as u64) as u32;
            let ty = rng.below((29 - th + 1) as u64) as u32;
            let t = cut(&img, Rect::new(tx, ty, tw, th), &mut rng, 2);
            for metric in Metric::ALL {
                if metric == Metric::Zncc && tw * th == 1 {
                    continue; // 1 画素のテンプレートは分散が 0
                }
                let base = MatchOptions {
                    metric,
                    max_overlap: 0.3,
                    limit: Some(5),
                    ..MatchOptions::default()
                };
                if Prepared::new(&img, &t, &base.mask, metric, 0.0, Stop::default()).is_err() {
                    continue; // 平坦なテンプレートと zncc
                }
                check_all_paths(&img, &t, &base, &BLOCKS);
            }
        }
    }
}

#[test]
fn color_layouts_and_alpha_mask() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    for (il, tl) in [
        (Layout::Rgb, Layout::Rgb),
        (Layout::Bgra, Layout::Rgb),
        (Layout::Rgba, Layout::Bgra),
        (Layout::Bgr, Layout::Rgba),
        (Layout::GrayA, Layout::Gray),
        (Layout::Gray, Layout::GrayA),
    ] {
        for kind in [Kind::Noise, Kind::Smooth, Kind::Flat] {
            let img = make_u8(&mut rng, 33, 26, il, kind);
            // テンプレートは別の並びで、画像の一部を写したもの (アルファには穴をあける)
            let (tw, th) = (8u32, 7u32);
            let (tx, ty) = (rng.below(26) as u32, rng.below(20) as u32);
            let src = img.crop(Rect::new(tx, ty, tw, th)).unwrap();
            let tcpp = tl.channels();
            let mut bytes = vec![0u8; (tw * th) as usize * tcpp];
            for y in 0..th {
                for x in 0..tw {
                    let p =
                        &src.row(y)[(x as usize) * il.channels()..(x as usize + 1) * il.channels()];
                    let rgb: [u8; 3] = match il.rgb_indices() {
                        Some(ix) => [p[ix[0]], p[ix[1]], p[ix[2]]],
                        None => [p[0]; 3],
                    };
                    let o = &mut bytes
                        [((y * tw + x) as usize) * tcpp..((y * tw + x) as usize + 1) * tcpp];
                    match tl.rgb_indices() {
                        Some(ix) => {
                            for k in 0..3 {
                                o[ix[k]] = rgb[k];
                            }
                        }
                        None => o[0] = rgb[0],
                    }
                    if let Some(a) = tl.alpha_index() {
                        o[a] = if (x + y) % 4 == 0 { 0 } else { 200 };
                    }
                }
            }
            let t =
                Image::from_packed(tw, th, PixelFormat::new(SampleType::U8, tl), &bytes).unwrap();
            for metric in Metric::ALL {
                for mask in [MaskMode::Alpha, MaskMode::Off] {
                    let base = MatchOptions {
                        metric,
                        mask,
                        limit: Some(4),
                        ..MatchOptions::default()
                    };
                    if Prepared::new(&img, &t, &base.mask, metric, 0.0, Stop::default()).is_err() {
                        continue;
                    }
                    check_all_paths(&img, &t, &base, &[None, Some(2), Some(3)]);
                }
            }
        }
    }
}

#[test]
fn image_mask_and_roi() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let img = make_u8(&mut rng, 40, 31, Layout::Rgb, Kind::Smooth);
    let t = cut(&img, Rect::new(11, 9, 10, 8), &mut rng, 0);
    // 穴のあいたマスク (外周の画素と中央の 1 画素を除く)
    let mask = Image::from_fn_u8(10, 8, Layout::Gray, |x, y, _| {
        if x == 0 || y == 7 || (x == 5 && y == 4) {
            0
        } else {
            1
        }
    })
    .unwrap();
    for metric in Metric::ALL {
        for roi in [None, Some(Rect::new(3, 2, 30, 25))] {
            let base = MatchOptions {
                metric,
                mask: MaskMode::Image(mask.clone()),
                roi,
                limit: Some(6),
                max_overlap: 0.5,
                ..MatchOptions::default()
            };
            check_all_paths(&img, &t, &base, &[None, Some(2), Some(4)]);
        }
    }
}

#[test]
fn image_mask_uses_all_color_channels() {
    let img = Image::from_fn_u8(2, 1, Layout::Gray, |_, _, _| 10).unwrap();
    let t = Image::from_fn_u8(2, 1, Layout::Gray, |x, _, _| 10 + x as u8).unwrap();
    let exact = |mask| {
        let opts = MatchOptions {
            metric: Metric::Exact,
            mask: MaskMode::Image(mask),
            ..MatchOptions::default()
        };
        find(&img, &t, &opts)
    };
    // 左は赤、違いのある右は緑か青。どちらを塗っても完全一致にはならない。
    for layout in [Layout::Rgb, Layout::Bgr, Layout::Rgba, Layout::Bgra] {
        let [r, g, b] = layout.rgb_indices().unwrap();
        for right in [g, b] {
            let mask = Image::from_fn_u8(2, 1, layout, |x, _, c| {
                u8::from(c == [r, right][x as usize])
            })
            .unwrap();
            assert_eq!(exact(mask).unwrap(), None, "{layout:?} {right}");
        }
    }
    // 左が白で右が黒なら左だけを照合する。アルファは逆にしても影響しない。
    for layout in Layout::ALL {
        let mask = Image::from_fn_u8(2, 1, layout, |x, _, c| {
            if Some(c) == layout.alpha_index() {
                [0, 255][x as usize]
            } else {
                [255, 0][x as usize]
            }
        })
        .unwrap();
        assert!(exact(mask).unwrap().is_some(), "{layout:?}");
    }
    let black = Image::from_fn_u8(2, 1, Layout::Rgba, |_, _, c| u8::from(c == 3)).unwrap();
    assert!(matches!(exact(black), Err(Error::InvalidArgument(_))));
    let wrong_size = Image::from_fn_u8(1, 2, Layout::Rgb, |_, _, _| 1).unwrap();
    assert!(matches!(exact(wrong_size), Err(Error::InvalidArgument(_))));
}

#[test]
fn image_mask_uses_its_own_sample_type() {
    let t = Image::from_fn_u8(2, 1, Layout::Gray, |_, _, _| 10).unwrap();
    let kept = |mask| prepared(&t, &t, &MaskMode::Image(mask), Metric::Exact, 0.0).mask;
    let mut bgr = ImageBuf::new(2, 1, PixelFormat::new(SampleType::U16, Layout::Bgr)).unwrap();
    bgr.row_u16_mut(0).copy_from_slice(&[0, 0, 256, 0, 0, 0]);
    assert_eq!(kept(bgr.into_image()), [1, 0]);

    let mut rgba = ImageBuf::new(2, 1, PixelFormat::new(SampleType::F32, Layout::Rgba)).unwrap();
    rgba.row_f32_mut(0)
        .copy_from_slice(&[-1.0, f32::NAN, 0.0, 1.0, f32::NAN, 0.01, -1.0, 0.0]);
    assert_eq!(kept(rgba.into_image()), [0, 1]);
}

#[test]
fn exact_with_tolerance() {
    let mut rng = Rng(42);
    let img = make_u8(&mut rng, 30, 22, Layout::Bgra, Kind::Flat);
    let t = cut(&img, Rect::new(4, 6, 9, 6), &mut rng, 3);
    for tol in [0.0, 1.0 / 255.0, 20.0 / 255.0, 1.0] {
        let base = MatchOptions {
            metric: Metric::Exact,
            tolerance: tol,
            limit: Some(3),
            ..MatchOptions::default()
        };
        check_all_paths(&img, &t, &base, &[None]);
    }
}

/// 1 行のグレーの `u16` の画像。
fn gray_u16(v: &[u16]) -> Image {
    let bytes: Vec<u8> = v.iter().flat_map(|s| s.to_ne_bytes()).collect();
    Image::from_packed(
        v.len() as u32,
        1,
        PixelFormat::new(SampleType::U16, Layout::Gray),
        &bytes,
    )
    .unwrap()
}

/// 1 行のグレーの `f32` の画像。
fn gray_f32(v: &[f32]) -> Image {
    let bytes: Vec<u8> = v.iter().flat_map(|s| s.to_ne_bytes()).collect();
    Image::from_packed(
        v.len() as u32,
        1,
        PixelFormat::new(SampleType::F32, Layout::Gray),
        &bytes,
    )
    .unwrap()
}

/// `exact` の許容差の境界は定義どおり。要素の差 d について `d / 最大値 ≤ tolerance` なら一致
/// (`u8` は 255、`u16` は 65535 で割る。掛けて四捨五入しない)。`f32` は差をそのまま比べる。
#[test]
fn exact_tolerance_boundary_follows_the_definition() {
    // 1×1 のテンプレートに対して、差が 0・1・2 の 3 つの位置
    let u8img = Image::from_fn_u8(3, 1, Layout::Gray, |x, _, _| 100 + x as u8).unwrap();
    let u8t = u8img.crop(Rect::new(0, 0, 1, 1)).unwrap().copy();
    let u16img = gray_u16(&[1000, 1001, 1002]);
    let u16t = u16img.crop(Rect::new(0, 0, 1, 1)).unwrap().copy();
    let step = 2f32.powi(-10);
    let f32img = gray_f32(&[0.5, 0.5 + step, 0.5 + 2.0 * step]);
    let f32t = f32img.crop(Rect::new(0, 0, 1, 1)).unwrap().copy();
    // 一致した位置の x (どの経路でも同じ)
    let found = |img: &Image, t: &Image, tolerance: f64| -> Vec<u32> {
        let per_path: Vec<Vec<u32>> = [Path::Reference, Path::Direct, Path::Auto]
            .into_iter()
            .map(|path| {
                let o = MatchOptions {
                    metric: Metric::Exact,
                    tolerance,
                    path,
                    ..MatchOptions::default()
                };
                find_all(img, t, &o).unwrap().iter().map(|m| m.x).collect()
            })
            .collect();
        assert!(per_path.windows(2).all(|w| w[0] == w[1]), "{per_path:?}");
        per_path[0].clone()
    };
    for (img, t, max) in [(&u8img, &u8t, 255.0), (&u16img, &u16t, 65535.0)] {
        let one = 1.0 / max;
        assert_eq!(found(img, t, 0.0), [0], "{max}");
        assert_eq!(found(img, t, one), [0, 1], "{max}");
        assert_eq!(found(img, t, one.next_down()), [0], "{max}");
        assert_eq!(found(img, t, one.next_up()), [0, 1], "{max}");
        // 掛けて丸めると、0.6 段で差 1 が、1.5 段で差 2 が通っていた
        assert_eq!(found(img, t, 0.6 / max), [0], "{max}");
        assert_eq!(found(img, t, 1.5 / max), [0, 1], "{max}");
        assert_eq!(found(img, t, 2.0 / max), [0, 1, 2], "{max}");
    }
    let step = step as f64;
    assert_eq!(found(&f32img, &f32t, 0.0), [0]);
    assert_eq!(found(&f32img, &f32t, step), [0, 1]);
    assert_eq!(found(&f32img, &f32t, step.next_down()), [0]);
    assert_eq!(found(&f32img, &f32t, 2.0 * step), [0, 1, 2]);
}

/// `f32` の画像は負の値や 1 を超える値も持てる。有限の値なら、どの指標も定義の式どおりの値を返す。
/// `ncc` は符号つき (-1〜1) で、負の相関を 0 に丸めない。`ccorr` は負に、`sad_normed` は 0 より
/// 小さくなりうる。`zncc` は -1〜1 のまま。
#[test]
fn f32_scores_outside_the_nominal_range_follow_the_definitions() {
    // テンプレート [1, 2] と、窓 [1, 2] (x=0)、[2, -1] (x=1)、[-1, -2] (x=2)
    let img = gray_f32(&[1.0, 2.0, -1.0, -2.0]);
    let t = img.crop(Rect::new(0, 0, 2, 1)).unwrap().copy();
    let map = |metric: Metric| -> Vec<f32> {
        let per_path: Vec<Vec<f32>> = [Path::Reference, Path::Direct]
            .into_iter()
            .map(|path| {
                let o = MatchOptions {
                    metric,
                    path,
                    ..MatchOptions::default()
                };
                score_map(&img, &t, &o).unwrap().row_f32(0).to_vec()
            })
            .collect();
        assert_eq!(per_path[0], per_path[1], "{metric:?}");
        per_path[0].clone()
    };
    assert_eq!(map(Metric::Ncc), [1.0, 0.0, -1.0]);
    assert_eq!(map(Metric::Zncc), [1.0, -1.0, -1.0]);
    assert_eq!(map(Metric::Ccorr), [5.0, 0.0, -5.0]);
    // 1 - SAD / (1 × 要素数 2): SAD は 0、1 + 3、2 + 4
    assert_eq!(map(Metric::SadNormed), [1.0, -1.0, -2.0]);
    // 検出も符号つきのスコアで決まる (重なる位置も残すため NMS はかけない)
    let found = |threshold: f64| -> Vec<(u32, f64)> {
        let o = MatchOptions {
            metric: Metric::Ncc,
            threshold: Threshold::Value(threshold),
            max_overlap: 1.0,
            ..MatchOptions::default()
        };
        find_all(&img, &t, &o)
            .unwrap()
            .iter()
            .map(|m| (m.x, m.score))
            .collect()
    };
    assert_eq!(found(-0.5), [(0, 1.0), (1, 0.0)]);
    assert_eq!(found(-1.0), [(0, 1.0), (1, 0.0), (2, -1.0)]);
}

/// 横にまとめて評価しても、位置と同点の順、スコアのビット列が変わらない。
#[test]
fn f32_adjacent_windows_match_reference() {
    let check = |img: &Image, t: &Image, mask: MaskMode| {
        for metric in Metric::ALL {
            let run = |path| {
                let opts = MatchOptions {
                    metric,
                    path,
                    mask: mask.clone(),
                    threshold: Threshold::Off,
                    max_overlap: 1.0,
                    tolerance: 0.2,
                    ..Default::default()
                };
                let best = find(img, t, &opts).unwrap();
                (
                    hits(best.as_slice()),
                    hits(&find_all(img, t, &opts).unwrap()),
                    score_map(img, t, &opts).unwrap().to_packed_vec(),
                )
            };
            assert_eq!(run(Path::Direct), run(Path::Reference), "{metric:?}");
        }
    };

    // 加算順が結果に影響する数値を使い、16 位置の前後と次のタイルの端数を通す。
    let values: Vec<_> = [1e20, -1.0, -1e20, 0.1, 1.0, -0.3, 0.25]
        .into_iter()
        .cycle()
        .take(280)
        .collect();
    let t = gray_f32(&[1.0, 1.0, 1.0, -0.3, 0.7]);
    for width in [15, 16, 17, 31, 32, 33, 273] {
        check(&gray_f32(&values[..width + 4]), &t, MaskMode::Off);
    }

    // 切り抜いた画像、異なる色の並び、アルファで除く画素を含む。
    let img = to_f32(&make_u8(&mut Rng(359), 43, 10, Layout::Rgba, Kind::Noise));
    let img = img.crop(Rect::new(2, 1, 39, 7)).unwrap();
    let t = Image::from_fn_u8(6, 4, Layout::Bgra, |x, y, c| {
        if c == 3 {
            ((x + y) % 2) as u8
        } else {
            (x + 7 * y + 41 * c as u32) as u8
        }
    })
    .unwrap();
    check(&img, &to_f32(&t), MaskMode::Alpha);
    check(&img, &to_f32(&t), MaskMode::Off);

    // マスクでテンプレートの NaN を除外。画像の非有限値はマスクの内側と外側を通る。
    let mut values = values[..39].to_vec();
    let t = gray_f32(&[1.0, f32::NAN, 0.1, 0.5]);
    let mask = MaskMode::Image(gray_f32(&[1.0, 0.0, 1.0, 1.0]));
    check(&gray_f32(&values), &t, mask.clone());
    values[2] = f32::NAN;
    values[15] = f32::INFINITY;
    values[17] = f32::NEG_INFINITY;
    check(&gray_f32(&values), &t, mask);
}

#[test]
fn f32_batches_respect_cancel_and_deadline_granularity() {
    // 2^20 要素の上限で、16 窓をまとめられる境界。17 位置目は右端の組で計算する。
    let img = to_f32(&make_u8(&mut Rng(35), 272, 256, Layout::Gray, Kind::Noise));
    for (w, expected) in [(256, Kernels::select().level), (257, SimdLevel::Scalar)] {
        let t = img.crop(Rect::new(0, 0, w, 256)).unwrap();
        for deadline in [false, true] {
            let opts = MatchOptions {
                metric: Metric::Ssd,
                path: Path::Direct,
                threshold: Threshold::Off,
                max_overlap: 1.0,
                cancel: (!deadline).then(Cancel::new),
                deadline: deadline.then_some(Duration::from_secs(60)),
                ..Default::default()
            };
            let (matches, report) = find_all_with_report(&img, &t, &opts).unwrap();
            assert_eq!(report.simd, Some(expected));
            assert_eq!(report.evaluated, u64::from(273 - w));
            assert_eq!(matches.len(), report.evaluated as usize);
        }
    }
}

#[test]
fn f32_single_sum_metrics_match_reference() {
    let check = |img: &Image, t: &Image, mask: MaskMode, roi: Option<Rect>| {
        for metric in [Metric::Ssd, Metric::Ccorr, Metric::Sad] {
            let opts = MatchOptions {
                metric,
                roi,
                mask: mask.clone(),
                max_overlap: 1.0,
                ..MatchOptions::default()
            };
            check_all_paths(img, t, &opts, &[]);
            let (scores, _) = reference_scores(img, t, &opts);
            let want: Vec<u8> = scores
                .iter()
                .flat_map(|&s| (s as f32).to_ne_bytes())
                .collect();
            let map = score_map(img, t, &opts).unwrap();
            assert_eq!(map.to_packed_vec(), want, "{metric:?} {mask:?}");
        }
    };

    // 先頭の積和は加算順で変わる。定数の窓では同点の順も比べる。
    let img = gray_f32(&[1e20, 1.0, -1e20, 1.0, 1.0, 1.0, 1.0, 1.0]);
    check(&img, &gray_f32(&[1.0; 4]), MaskMode::Off, None);

    // 非有限値を含む画素がマスクの内側と外側の両方に来る。
    let img = gray_f32(&[f32::INFINITY, 1.0, f32::NAN, -0.5, 2.0, f32::NEG_INFINITY]);
    let mask = MaskMode::Image(gray_f32(&[1.0, 0.0, 1.0]));
    check(&img, &gray_f32(&[2.0, f32::NAN, 1.0]), mask, None);
    check(&img, &gray_f32(&[2.0, 1.0]), MaskMode::Off, None);

    // 行に隙間のある画像とテンプレートで、色の並べ替えとアルファの除外を確かめる。
    let img = to_f32(&make_u8(&mut Rng(189), 13, 10, Layout::Rgba, Kind::Noise));
    let t = Image::from_fn_u8(9, 6, Layout::Bgra, |x, y, c| {
        if c == 3 {
            ((x + y) % 2) as u8
        } else {
            (x + 7 * y + 41 * c as u32) as u8
        }
    })
    .unwrap();
    let t = to_f32(&t).crop(Rect::new(2, 1, 5, 3)).unwrap();
    for mask in [MaskMode::Off, MaskMode::Alpha] {
        check(&img, &t, mask, Some(Rect::new(2, 3, 9, 6)));
    }
}

/// 整数の画像の `pixel` は `1 - 最大の要素の差 / 型の最大値` (`f64` で割り、1 から引く)。`score_map` は
/// その値を `f32` に丸める。同じスコアの位置は y → x の順に並ぶ。
///
/// 経路ごとの基準実装との比較は、両方が同じ向きに変わると気づけない。ここは値そのもの (ビット列) を
/// 固定する。位置ごとの計算の分かれ目 (`u8` をまとめて比べる計算、1 位置ずつの計算、マスクつき、
/// `u16`) をすべて通す。
#[test]
fn integer_pixel_scores_and_tie_order_are_fixed() {
    let gray = |v: &[u8]| {
        Image::from_fn_u8(v.len() as u32, 1, Layout::Gray, |x, _, _| v[x as usize]).unwrap()
    };
    // どの組も、差が 0 (x=0)、最大の差が 1/4 強 (x=1)、差が 0 (x=2) の 3 つの位置を持つ
    let rgb = Image::from_fn_u8(4, 1, Layout::Rgb, |x, _, c| {
        if x % 2 == 0 { 0 } else { [10, 64, 20][c] }
    })
    .unwrap();
    let masked = gray(&[0, 64, 0, 64, 7]);
    let wide = gray(&[0, 64, 0, 64, 0, 64, 0]);
    let cases: [(&str, Image, Image, MaskMode, f64); 5] = [
        // テンプレートが 4 画素以下の `u8`: 検出も全位置のスコアも、まとめて比べる計算を通る
        (
            "u8",
            gray(&[0, 64, 0, 64]),
            gray(&[0, 64]),
            MaskMode::Alpha,
            1.0 - 64.0 / 255.0,
        ),
        // 5 画素以上: 検出は 1 位置ずつの計算を通る
        (
            "u8 wide",
            wide.clone(),
            wide.crop(Rect::new(0, 0, 5, 1)).unwrap().copy(),
            MaskMode::Alpha,
            1.0 - 64.0 / 255.0,
        ),
        // 画素の中の最大の要素の差 (10・64・20 の 64) で決まる
        (
            "u8 rgb",
            rgb.clone(),
            rgb.crop(Rect::new(0, 0, 2, 1)).unwrap().copy(),
            MaskMode::Alpha,
            1.0 - 64.0 / 255.0,
        ),
        // マスクで除いた画素 (テンプレートの 200) は差に入らない
        (
            "u8 masked",
            masked,
            gray(&[0, 64, 200]),
            MaskMode::Image(gray(&[1, 1, 0])),
            1.0 - 64.0 / 255.0,
        ),
        (
            "u16",
            gray_u16(&[0, 16448, 0, 16448]),
            gray_u16(&[0, 16448]),
            MaskMode::Alpha,
            1.0 - 16448.0 / 65535.0,
        ),
    ];
    // 式の値そのもの (丸めの向きまで含めて固定する)
    assert_eq!((1.0 - 64.0 / 255.0f64).to_bits(), 0x3fe7_f7f7_f7f7_f7f8);
    assert_eq!(((1.0 - 64.0 / 255.0f64) as f32).to_bits(), 0x3f3f_bfc0);
    assert_eq!(
        (1.0 - 16448.0 / 65535.0f64).to_bits(),
        0x3fe7_f7f7_f7f7_f7f8
    );
    let one = 1.0f64.to_bits();
    for (name, img, t, mask, low) in &cases {
        for path in [Path::Reference, Path::Direct, Path::Auto, Path::Pruned] {
            let o = MatchOptions {
                metric: Metric::Pixel,
                threshold: Threshold::Off,
                mask: mask.clone(),
                max_overlap: 1.0,
                path,
                ..MatchOptions::default()
            };
            let map = score_map(img, t, &o).unwrap();
            assert_eq!(map.row_f32(0), [1.0, *low as f32, 1.0], "{name} {path:?}");
            // 同点の x=0 と x=2 は左から。しきい値なしなので全位置が並ぶ
            assert_eq!(
                hits(&find_all(img, t, &o).unwrap()),
                [(0, 0, one, 0), (2, 0, one, 0), (1, 0, low.to_bits(), 0)],
                "{name} {path:?}"
            );
            assert_eq!(
                hits(&find(img, t, &o).unwrap().into_iter().collect::<Vec<_>>()),
                [(0, 0, one, 0)],
                "{name} {path:?}"
            );
            // しきい値はスコアと比べる (ちょうどの値は検出、それより上は外れる)
            let xs = |threshold: f64| -> Vec<u32> {
                let o = MatchOptions {
                    threshold: Threshold::Value(threshold),
                    ..o.clone()
                };
                find_all(img, t, &o).unwrap().iter().map(|m| m.x).collect()
            };
            assert_eq!(xs(*low), [0, 2, 1], "{name} {path:?}");
            assert_eq!(xs(low.next_up()), [0, 2], "{name} {path:?}");
        }
    }
}

#[test]
fn u16_and_f32_match_reference() {
    let mut rng = Rng(77);
    let base8 = make_u8(&mut rng, 26, 21, Layout::Rgb, Kind::Smooth);
    let t8 = cut(&base8, Rect::new(5, 7, 7, 6), &mut rng, 0);
    for (img, t) in [
        (to_u16(&base8, &mut rng), to_u16(&t8, &mut rng)),
        (to_f32(&base8), to_f32(&t8)),
    ] {
        for metric in Metric::ALL {
            let base = MatchOptions {
                metric,
                limit: Some(3),
                tolerance: 0.01,
                ..MatchOptions::default()
            };
            check_all_paths(&img, &t, &base, &[None]);
            // スコアマップのビット列も基準と同じ
            let a = score_map(
                &img,
                &t,
                &MatchOptions {
                    path: Path::Direct,
                    ..base.clone()
                },
            )
            .unwrap();
            let b = score_map(
                &img,
                &t,
                &MatchOptions {
                    path: Path::Reference,
                    ..base.clone()
                },
            )
            .unwrap();
            assert!(
                a.same_pixels(&b),
                "score_map {metric:?} {:?}",
                img.sample_type()
            );
        }
    }
}

#[test]
fn multiple_tiles() {
    // タイルの幅 (256) をまたぎ、行も複数のタイルに分かれる大きさ
    let mut rng = Rng(5);
    let img = make_u8(&mut rng, 300, 80, Layout::Gray, Kind::Smooth);
    let t = cut(&img, Rect::new(270, 50, 16, 16), &mut rng, 1);
    for metric in [Metric::Zncc, Metric::Ssd, Metric::Sad, Metric::Exact] {
        let base = MatchOptions {
            metric,
            limit: Some(10),
            ..MatchOptions::default()
        };
        check_all_paths(&img, &t, &base, &[None, Some(4)]);
    }
}

#[test]
fn pixel_rms_rows_count_only_positions_with_a_score() {
    let template = Image::from_fn_u8(2, 2, Layout::Rgb, |_, _, _| 255).unwrap();
    let opts = MatchOptions {
        metric: Metric::PixelRms,
        ..MatchOptions::default()
    };
    // 行全体を捨てる場合と、二乗和の判定または完全一致で片方だけ残る場合を比べる。
    for (columns, evaluated) in [
        ([0; 3], 0),
        ([0, 254, 254], 1),
        ([0, 255, 255], 1),
        ([255; 3], 2),
    ] {
        let img = Image::from_fn_u8(3, 2, Layout::Rgb, |x, _, _| columns[x as usize]).unwrap();
        let (_, best) = find_with_report(&img, &template, &opts).unwrap();
        let (_, all) = find_all_with_report(&img, &template, &opts).unwrap();
        for report in [best, all] {
            assert_eq!(
                (report.positions, report.evaluated, report.pruned),
                (2, evaluated, 2 - evaluated),
                "{columns:?}"
            );
        }
    }
}

#[test]
fn pixel_rows_stop_only_after_the_first_exact_row_in_best_mode() {
    for layout in [Layout::Gray, Layout::Rgb] {
        let template = Image::from_fn_u8(2, 2, layout, |_, _, _| 90).unwrap();
        // 1 タイルに収め、2 行目以降に完全一致が複数並ぶようにする。
        let img = Image::from_fn_u8(8, 5, layout, |_, y, _| if y == 0 { 200 } else { 90 }).unwrap();
        for metric in [Metric::Pixel, Metric::PixelRms] {
            // RGB の pixel_rms は最初の 7 位置を二乗和の計算前に捨てる。
            // グレーの 2×2 は 9 要素以下なので、pixel_rms も pixel として探す。
            let (best_counts, all_counts) = if layout == Layout::Rgb && metric == Metric::PixelRms {
                ((28, 7, 21), (28, 21, 7))
            } else {
                ((28, 14, 14), (28, 28, 0))
            };
            let opts = MatchOptions {
                metric,
                path: Path::Direct,
                threshold: Threshold::Value(1.0),
                max_overlap: 1.0,
                ..MatchOptions::default()
            };
            let (hit, best) = find_with_report(&img, &template, &opts).unwrap();
            let hit = hit.unwrap();
            assert_eq!((hit.x, hit.y, hit.score), (0, 1, 1.0));
            assert_eq!((best.positions, best.evaluated, best.pruned), best_counts);

            let (hits, all) = find_all_with_report(&img, &template, &opts).unwrap();
            assert_eq!((all.positions, all.evaluated, all.pruned), all_counts);
            assert_eq!(hits.len(), 21);
            assert_eq!((hits[20].x, hits[20].y), (6, 3));
        }
    }
}

#[test]
fn pixel_first_exact_in_a_crop_keeps_scan_order_and_falls_back_on_repeated_endpoints() {
    for layout in [Layout::Gray, Layout::Rgb, Layout::Bgr] {
        let tpl = Image::from_fn_u8(
            5,
            3,
            layout,
            |x, y, _| {
                if (x, y) == (2, 1) { 104 } else { 100 }
            },
        )
        .unwrap();
        for background in [0, 100] {
            // 背景が 100 なら、先頭と末尾だけが同じ窓が続き、完全一致を見つける前に通常の探索に戻る。
            let img = Image::from_fn_u8(91, 34, layout, |x, y, _| {
                for (x0, y0) in [(60, 20), (4, 24), (73, 20)] {
                    if (x0..x0 + 5).contains(&x) && (y0..y0 + 3).contains(&y) {
                        return if (x, y) == (x0 + 2, y0 + 1) { 104 } else { 100 };
                    }
                }
                background
            })
            .unwrap();
            let crop = img.crop(Rect::new(2, 3, 80, 25)).unwrap();
            for metric in [Metric::Pixel, Metric::PixelRms] {
                let opts = MatchOptions {
                    metric,
                    path: Path::Direct,
                    threshold: Threshold::Value(1.0),
                    ..Default::default()
                };
                let (hit, report) = find_with_report(&crop, &tpl, &opts).unwrap();
                let reference = find(
                    &crop,
                    &tpl,
                    &MatchOptions {
                        path: Path::Reference,
                        ..opts
                    },
                )
                .unwrap();
                assert_eq!(hit, reference);
                let m = hit.unwrap();
                assert_eq!((m.x, m.y, m.score), (58, 17, 1.0));
                assert_eq!(report.evaluated + report.pruned, 76 * 23);
                if background == 0 {
                    assert_eq!(report.evaluated, 1);
                }
            }
        }
    }
}

#[test]
fn pixel_best_keeps_the_first_tie_across_tiles_and_includes_the_threshold() {
    for layout in [Layout::Gray, Layout::Rgb] {
        for side in [2, 5] {
            let template = Image::from_fn_u8(side, side, layout, |_, _, _| 90).unwrap();
            for delta in [0u8, 12] {
                let img = Image::from_fn_u8(530, 24, layout, |x, y, _| {
                    // 左のタイルには 1 行遅れて同点の候補がある。
                    if (x >= 270 && y >= 2) || (x < 16 && y >= 3) {
                        90 + delta
                    } else {
                        200
                    }
                })
                .unwrap();
                let score = 1.0 - f64::from(delta) / 255.0;
                for threshold in [
                    Threshold::Off,
                    Threshold::Value(score),
                    Threshold::Value(1.0),
                ] {
                    let opts = MatchOptions {
                        metric: Metric::Pixel,
                        path: Path::Direct,
                        threshold,
                        ..MatchOptions::default()
                    };
                    let (hit, report) = find_with_report(&img, &template, &opts).unwrap();
                    let reference = find(
                        &img,
                        &template,
                        &MatchOptions {
                            path: Path::Reference,
                            ..opts
                        },
                    )
                    .unwrap();
                    assert_eq!(hit, reference);
                    assert_eq!(report.evaluated + report.pruned, report.positions);
                    if let Some(hit) = hit {
                        assert_eq!((hit.x, hit.y, hit.score), (270, 2, score));
                    }
                }
            }
        }
    }
}

/// 同点の試験の画像とテンプレート。画像は 200 で埋め、`blocks` の各位置 (左上) に、色の要素がすべて 100 の、
/// テンプレートと同じ大きさの塊を置く。塊の色の要素には、先頭 (行優先、画素の中はチャネルの順) から
/// `bumps` の値を足す。アルファは、画像が 7、テンプレートが 255 (照合には入らない)。
fn blocks_u8(
    (w, h): (u32, u32),
    layout: Layout,
    side: u32,
    blocks: &[((u32, u32), &[u8])],
) -> (Image, Image) {
    let cpp = layout.channels();
    let alpha = layout.alpha_index();
    let mut bytes = vec![200u8; (w * h) as usize * cpp];
    if let Some(a) = alpha {
        bytes.chunks_exact_mut(cpp).for_each(|px| px[a] = 7);
    }
    for &((bx, by), bumps) in blocks {
        let mut bump = bumps.iter();
        for y in by..by + side {
            for x in bx..bx + side {
                let px = &mut bytes[(y * w + x) as usize * cpp..][..cpp];
                for (c, v) in px.iter_mut().enumerate() {
                    if Some(c) != alpha {
                        *v = 100 + bump.next().copied().unwrap_or(0);
                    }
                }
            }
        }
    }
    let image = Image::from_packed(w, h, PixelFormat::new(SampleType::U8, layout), &bytes).unwrap();
    let template = Image::from_fn_u8(
        side,
        side,
        layout,
        |_, _, c| {
            if Some(c) == alpha { 255 } else { 100 }
        },
    )
    .unwrap();
    (image, template)
}

/// `u8` の画像を、値を 257 倍した `u16` の画像にする (差の比も同点もそのまま残る)。
fn scaled_u16(img: &Image) -> Image {
    let mut out = Vec::new();
    for y in 0..img.height() {
        for &v in img.row(y) {
            out.extend_from_slice(&(u16::from(v) * 257).to_ne_bytes());
        }
    }
    let format = img.format().with_sample(SampleType::U16);
    Image::from_packed(img.width(), img.height(), format, &out).unwrap()
}

/// `pixel` でスコア (最大の要素差) が同じ位置は、差の二乗の平均が小さい順に並ぶ。後ろの位置でも、
/// 別のタイルの位置でも、平均が小さければ先になる。平均も同じなら y → x の順。
///
/// 塊 A と C の差は [3, 3] (絶対値の和 6、二乗和 18)、塊 B の差は [3, 2, 2] (絶対値の和 7、二乗和 17)。
/// 絶対値の和で決めるなら A が先、二乗で決めるなら B が先になる。型 (`u8`・`u16`・`f32`)、並び、
/// テンプレートの大きさ (4 画素以下と 5 画素以上で、探索の経路が違う)、経路、スレッドの数によらない。
#[test]
fn pixel_ties_go_to_the_smaller_mean_square() {
    const A: &[u8] = &[3, 3];
    const B: &[u8] = &[3, 2, 2];
    // A・B・C の位置。B が、A と同じ行の後ろ、別のタイルの後ろの行、A より前のタイルにある場合
    let places = [
        [(3, 2), (40, 2), (60, 2)],
        [(3, 2), (300, 20), (10, 20)],
        [(300, 20), (3, 2), (60, 2)],
    ];
    let pools = [1, 4].map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    });
    for (layout, side) in [
        (Layout::Gray, 2),
        (Layout::Gray, 3),
        (Layout::Rgb, 1),
        (Layout::Rgb, 2),
        (Layout::Rgba, 1),
        (Layout::Bgra, 3),
    ] {
        for [a, b, c] in places {
            let (img8, t8) = blocks_u8((330, 40), layout, side, &[(a, A), (b, B), (c, A)]);
            for (img, t) in [
                (scaled_u16(&img8), scaled_u16(&t8)),
                (to_f32(&img8), to_f32(&t8)),
                (img8, t8),
            ] {
                // どの塊も、最大の差は 3 階調
                let score = match img.sample_type() {
                    SampleType::F32 => {
                        1.0 - (f64::from(103.0f32 / 255.0) - f64::from(100.0f32 / 255.0)).abs()
                    }
                    _ => 1.0 - 3.0 / 255.0,
                };
                let mut rest = [a, c];
                rest.sort_by_key(|&(x, y)| (y, x));
                let want: Vec<Hit> = [b, rest[0], rest[1]]
                    .iter()
                    .map(|&(x, y)| (x, y, score.to_bits(), 0))
                    .collect();
                for path in [Path::Reference, Path::Direct, Path::Auto, Path::Pruned] {
                    for roi in [None, Some(Rect::new(1, 1, 328, 38))] {
                        for pool in &pools {
                            let label = format!(
                                "{layout:?} side={side} {:?} {path:?} roi={roi:?} threads={}",
                                img.sample_type(),
                                pool.current_num_threads()
                            );
                            let opts = MatchOptions {
                                metric: Metric::Pixel,
                                threshold: Threshold::Value(score),
                                max_overlap: 1.0,
                                roi,
                                path,
                                ..MatchOptions::default()
                            };
                            let (best, all, report) = pool.install(|| {
                                let (best, report) = find_with_report(&img, &t, &opts).unwrap();
                                (best, find_all(&img, &t, &opts).unwrap(), report)
                            });
                            assert_eq!(hits(&all), want, "{label}");
                            assert_eq!(
                                hits(&best.into_iter().collect::<Vec<_>>()),
                                want[..1],
                                "{label}"
                            );
                            assert_eq!(
                                report.evaluated + report.pruned,
                                report.positions,
                                "{label}"
                            );
                            // `auto` は、この大きさでは `pixel` に決まる (既定のしきい値は 0.95)
                            let auto = MatchOptions {
                                roi,
                                path,
                                ..MatchOptions::default()
                            };
                            let best = pool.install(|| find(&img, &t, &auto).unwrap());
                            assert_eq!(
                                hits(&best.into_iter().collect::<Vec<_>>()),
                                want[..1],
                                "{label}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// NMS は、スコアが同じなら差の二乗の平均が小さい位置を先に確定し、それと重なる位置を落とす。
#[test]
fn pixel_nms_keeps_the_tie_with_the_smaller_mean_square() {
    // (3, 1) から幅 5・高さ 4 が値 100 の領域。左端の列の 2 画素と、右端の列の 1 画素だけが 103。
    // x=3 の窓 (領域の列 0〜3) は 103 を 2 つ、x=4 の窓 (列 1〜4) は 1 つ含む。最大の差はどちらも 3
    let img = Image::from_fn_u8(12, 6, Layout::Gray, |x, y, _| {
        match (x as i32 - 3, y as i32 - 1) {
            (0, 0) | (0, 1) | (4, 0) => 103,
            (0..5, 0..4) => 100,
            _ => 200,
        }
    })
    .unwrap();
    let t = Image::from_fn_u8(4, 4, Layout::Gray, |_, _, _| 100).unwrap();
    let score = 1.0f64 - 3.0 / 255.0;
    for path in [Path::Reference, Path::Direct, Path::Auto] {
        let opts = MatchOptions {
            metric: Metric::Pixel,
            threshold: Threshold::Value(score),
            path,
            ..MatchOptions::default()
        };
        // 2 つの窓の IoU は 12 / 20 で、既定の上限 0.3 を超える
        let kept = find_all(&img, &t, &opts).unwrap();
        assert_eq!(hits(&kept), [(4, 1, score.to_bits(), 0)], "{path:?}");
        let best = find(&img, &t, &opts).unwrap();
        assert_eq!(
            hits(&best.into_iter().collect::<Vec<_>>()),
            hits(&kept),
            "{path:?}"
        );
        let every = find_all(
            &img,
            &t,
            &MatchOptions {
                max_overlap: 1.0,
                ..opts
            },
        )
        .unwrap();
        assert_eq!(
            hits(&every),
            [(4, 1, score.to_bits(), 0), (3, 1, score.to_bits(), 0)],
            "{path:?}"
        );
    }
}

/// 複数のテンプレートをまたいでも、スコアが同じなら差の二乗の平均で比べる (二乗和そのものではない)。
/// 平均の分母は、マスクの内側の画素の数 × 照合するチャネルの数。
///
/// | テンプレート | 要素の数 | 候補の差 | 二乗和 | 平均 |
/// |---|---|---|---|---|
/// | 0: 2×2、右下をマスクで除く | 3 | [3, 0, 0] | 9 | 3 |
/// | 1: 2×2 | 4 | [3, 1, 1, 0] | 11 | 2.75 |
/// | 2: 4×4 | 16 | [3, 3, 0, …] | 18 | 1.125 |
///
/// 二乗和の順は 0・1・2、平均の順は 2・1・0。マスクで除いた画素を分母に入れると、0 の平均が 2.25 に
/// なって 1 より先になる。
#[test]
fn matcher_compares_ties_by_the_mean_square_across_templates() {
    let mut bytes = vec![250u8; 30 * 8];
    let mut put = |x: usize, y: usize, v: u8| bytes[y * 30 + x] = v;
    // 0 の塊 (値 50)。右下はマスクの外なので、大きく違ってよい
    for (x, y, v) in [(2, 1, 53), (3, 1, 50), (2, 2, 50), (3, 2, 250)] {
        put(x, y, v);
    }
    // 1 の塊 (値 100)
    for (x, y, v) in [(10, 1, 103), (11, 1, 101), (10, 2, 101), (11, 2, 100)] {
        put(x, y, v);
    }
    // 2 の塊 (値 150)
    for y in 2..6 {
        for x in 20..24 {
            put(
                x,
                y,
                if (x, y) == (20, 2) || (x, y) == (21, 2) {
                    153
                } else {
                    150
                },
            );
        }
    }
    let img = Image::from_packed(
        30,
        8,
        PixelFormat::new(SampleType::U8, Layout::Gray),
        &bytes,
    )
    .unwrap();
    let flat =
        |side: u32, v: u8| Image::from_fn_u8(side, side, Layout::Gray, move |_, _, _| v).unwrap();
    let mask = Image::from_fn_u8(2, 2, Layout::Gray, |x, y, _| u8::from((x, y) != (1, 1))).unwrap();
    let matcher = Matcher::new([
        Template::new(flat(2, 50)).with_mask(MaskMode::Image(mask)),
        Template::new(flat(2, 100)),
        Template::new(flat(4, 150)),
    ])
    .unwrap();
    let score = 1.0f64 - 3.0 / 255.0;
    let want = [
        (20, 2, score.to_bits(), 2),
        (10, 1, score.to_bits(), 1),
        (2, 1, score.to_bits(), 0),
    ];
    for path in [Path::Reference, Path::Direct, Path::Auto] {
        // `auto` も、3 つとも `pixel` に決まる (既定のしきい値 0.95 は、差 3 を通す)
        for metric in [Metric::Pixel, Metric::Auto] {
            let opts = MatchOptions {
                metric,
                max_overlap: 1.0,
                path,
                ..MatchOptions::default()
            };
            // 2 回目は、準備済みのテンプレートを使い回す
            for _ in 0..2 {
                let all = matcher.find_all(&img, &opts).unwrap();
                assert_eq!(hits(&all), want, "{path:?} {metric:?}");
                let best = matcher.find(&img, &opts).unwrap();
                assert_eq!(
                    hits(&best.into_iter().collect::<Vec<_>>()),
                    want[..1],
                    "{path:?} {metric:?}"
                );
            }
        }
    }
}

/// 整数の画像の差の二乗の平均は、割って丸めずに比べる。
///
/// 探索する画像は 256×256 の `u16` のグレーで、全画素が 0。テンプレートは同じ大きさで、全画素が 3000、
/// 2 画素だけ 3001 と 2999。最大の差はどちらのテンプレートでも 3001。
///
/// | テンプレート | 画素の数 | 二乗和 | 平均 |
/// |---|---|---|---|
/// | 0: 値が 3000 の 1 画素をマスクで除く | 65,535 | 589,815,000,002 | 9,000,000 + 2/65,535 |
/// | 1: 全画素 | 65,536 | 589,824,000,002 | 9,000,000 + 2/65,536 |
///
/// 平均は 1 のほうが小さい。`f64` に割ると、どちらも 9000000.000030517578125 に丸まって、番号の小さい
/// 0 が先になってしまう。
#[test]
fn matcher_compares_integer_means_without_rounding() {
    let format = PixelFormat::new(SampleType::U16, Layout::Gray);
    let packed =
        |values: &[u16]| -> Vec<u8> { values.iter().flat_map(|v| v.to_ne_bytes()).collect() };
    let img = Image::from_packed(256, 256, format, &packed(&[0; 65_536])).unwrap();
    let mut values = [3000u16; 65_536];
    (values[0], values[1]) = (3001, 2999);
    let template = Image::from_packed(256, 256, format, &packed(&values)).unwrap();
    let mask =
        Image::from_fn_u8(256, 256, Layout::Gray, |x, y, _| u8::from((x, y) != (2, 0))).unwrap();
    let matcher = Matcher::new([
        Template::new(template.clone()).with_mask(MaskMode::Image(mask)),
        Template::new(template),
    ])
    .unwrap();
    let score = (1.0f64 - 3001.0 / 65535.0).to_bits();
    // `auto` も、コントラストの低いこのテンプレートを `pixel` に決める
    for metric in [Metric::Pixel, Metric::Auto] {
        for path in [Path::Reference, Path::Direct, Path::Auto] {
            let opts = MatchOptions {
                metric,
                path,
                ..MatchOptions::default()
            };
            let best = matcher.find(&img, &opts).unwrap();
            assert_eq!(
                hits(&best.into_iter().collect::<Vec<_>>()),
                [(0, 0, score, 1)],
                "{metric:?} {path:?}"
            );
            // 同じ位置なので、NMS は先の 1 件だけを残す
            let kept = matcher.find_all(&img, &opts).unwrap();
            assert_eq!(hits(&kept), [(0, 0, score, 1)], "{metric:?} {path:?}");
            let every = matcher
                .find_all(
                    &img,
                    &MatchOptions {
                        max_overlap: 1.0,
                        ..opts
                    },
                )
                .unwrap();
            assert_eq!(
                hits(&every),
                [(0, 0, score, 1), (0, 0, score, 0)],
                "{metric:?} {path:?}"
            );
        }
    }
}

/// `pixel_rms` のスコアを、本体の関数を使わずに式から求める: `1 - min(D, 3√(Q/n)) / L`。
/// `diffs` は窓の要素の差 (0 でないものだけでよい)、`n` は照合する要素の数。
fn rms_score(diffs: &[u8], n: usize, max: f64) -> f64 {
    let largest = f64::from(diffs.iter().copied().max().unwrap_or(0));
    let squares: f64 = diffs.iter().map(|&d| f64::from(d) * f64::from(d)).sum();
    1.0 - largest.min(3.0 * (squares / n as f64).sqrt()) / max
}

/// `pixel_rms` は、全要素の差が許容差以内の位置に加えて、差の RMS が許容差の 1/3 以内の位置も通す。
/// 4×4 のグレーのテンプレート (16 要素、すべて 100) に対して、既定のしきい値 0.95 で次の塊を置く。
///
/// | 塊 | 差 | 最大の差 | 3 × RMS | スコア | `pixel` | `pixel_rms` |
/// |---|---|---|---|---|---|---|
/// | both | 1 要素が 6 | 6 | 4.5 | 1 - 4.5/255 | 通る | 通る |
/// | flat | 全要素が 12 | 12 | 36 | 1 - 12/255 | 通る | 通る |
/// | peak | 1 要素が 17 | 17 | 12.75 | 0.95 | 通らない | 通る (ちょうど) |
/// | over | 1 要素が 17、1 要素が 1 | 17 | 12.77 | 0.9499 | 通らない | 通らない |
///
/// 並びはスコアの高い順 (both、flat、peak)。型 (`u8`・`u16`)、経路、スレッドの数、ROI によらない。
/// `f32` の画像は、値を割るときの丸めでしきい値ちょうどの塊が動くので、経路どうしの一致だけを見る。
#[test]
fn pixel_rms_accepts_by_either_difference() {
    const BOTH: &[u8] = &[6];
    const FLAT: &[u8] = &[12; 16];
    const PEAK: &[u8] = &[17];
    const OVER: &[u8] = &[17, 1];
    // 後ろのタイルにある塊ほどスコアが高い並びと、その逆
    let places = [
        [(300, 20), (40, 20), (3, 2), (60, 2)],
        [(3, 2), (40, 2), (300, 20), (310, 30)],
    ];
    let pools = [1, 4].map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    });
    for [both, flat, peak, over] in places {
        let (img8, t8) = blocks_u8(
            (330, 40),
            Layout::Gray,
            4,
            &[(both, BOTH), (flat, FLAT), (peak, PEAK), (over, OVER)],
        );
        // スコアは式から求める。差も最大値も 257 倍になる `u16` でも、同じ値になる
        let hit =
            |(x, y): (u32, u32), diffs: &[u8]| (x, y, rms_score(diffs, 16, 255.0).to_bits(), 0);
        assert_eq!(rms_score(PEAK, 16, 255.0), 0.95);
        assert!(rms_score(OVER, 16, 255.0) < 0.95);
        let want_rms = [hit(both, BOTH), hit(flat, FLAT), hit(peak, PEAK)];
        let pixel = |(x, y): (u32, u32), diff: f64| (x, y, (1.0 - diff / 255.0).to_bits(), 0);
        let want_pixel = [pixel(both, 6.0), pixel(flat, 12.0)];
        for (img, t) in [
            (scaled_u16(&img8), scaled_u16(&t8)),
            (img8.clone(), t8.clone()),
        ] {
            for path in [Path::Reference, Path::Direct, Path::Auto, Path::Pruned] {
                for roi in [None, Some(Rect::new(1, 1, 328, 38))] {
                    for pool in &pools {
                        let label = format!(
                            "{:?} {path:?} roi={roi:?} threads={}",
                            img.sample_type(),
                            pool.current_num_threads()
                        );
                        let opts = MatchOptions {
                            metric: Metric::PixelRms,
                            max_overlap: 1.0,
                            roi,
                            path,
                            ..MatchOptions::default()
                        };
                        let (best, all, report) = pool.install(|| {
                            let (best, report) = find_with_report(&img, &t, &opts).unwrap();
                            (best, find_all(&img, &t, &opts).unwrap(), report)
                        });
                        assert_eq!(hits(&all), want_rms, "{label}");
                        assert_eq!(
                            hits(&best.into_iter().collect::<Vec<_>>()),
                            want_rms[..1],
                            "{label}"
                        );
                        assert_eq!(
                            report.evaluated + report.pruned,
                            report.positions,
                            "{label}"
                        );
                        // しきい値をスコアのすぐ上にすると、ちょうどの塊が外れる。すぐ下なら残る
                        let at = |threshold: f64| {
                            let opts = MatchOptions {
                                threshold: Threshold::Value(threshold),
                                ..opts.clone()
                            };
                            pool.install(|| find_all(&img, &t, &opts).unwrap().len())
                        };
                        assert_eq!(at(0.95f64.next_up()), 2, "{label}");
                        assert_eq!(at(0.95f64.next_down()), 3, "{label}");
                        // しきい値なしなら、最良は変わらず、全位置が候補になる
                        let off = MatchOptions {
                            threshold: Threshold::Off,
                            ..opts.clone()
                        };
                        let best = pool.install(|| find(&img, &t, &off).unwrap());
                        assert_eq!(
                            hits(&best.into_iter().collect::<Vec<_>>()),
                            want_rms[..1],
                            "{label}"
                        );
                        // `pixel` は、最大の差が 12 を超える塊を通さない
                        let strict = MatchOptions {
                            metric: Metric::Pixel,
                            ..opts
                        };
                        let all = pool.install(|| find_all(&img, &t, &strict).unwrap());
                        assert_eq!(hits(&all), want_pixel, "{label}");
                    }
                }
            }
        }
        // `f32`: どの経路も、基準実装と同じ結果 (座標、順、スコアのビット列)
        let (img, t) = (to_f32(&img8), to_f32(&t8));
        let run = |path: Path| {
            let opts = MatchOptions {
                metric: Metric::PixelRms,
                threshold: Threshold::Value(0.94),
                max_overlap: 1.0,
                path,
                ..MatchOptions::default()
            };
            hits(&find_all(&img, &t, &opts).unwrap())
        };
        let reference = run(Path::Reference);
        assert_eq!(
            reference.len(),
            4,
            "the threshold 0.94 lets all four blocks pass"
        );
        for path in [Path::Direct, Path::Auto, Path::Pruned] {
            assert_eq!(run(path), reference, "f32 {path:?}");
        }
    }
}

/// `pixel_rms` は、先に見つけた位置より最大の差が大きい位置でも、スコアが高ければ選ぶ。スコアが同じなら、
/// 差の二乗の平均が小さい位置を選ぶ。8×8 のグレーのテンプレート (64 要素) で確かめる。
///
/// | 塊 | 差 | 最大の差 | 3 × RMS | 有効な差 | 二乗の平均 |
/// |---|---|---|---|---|---|
/// | dense | 全要素が 3 | 3 | 9 | 3 | 9 |
/// | spike | 1 要素が 5 | 5 | 1.875 | 1.875 | 25/64 |
/// | equal | 4 要素が 4 | 4 | 3 | 3 | 1 |
///
/// spike は dense より最大の差が大きいが、スコアは高い。equal は dense と同じスコアで、差の二乗の
/// 平均が小さい。塊の順 (走査順) を入れ替えても、並びは spike、equal、dense。
#[test]
fn pixel_rms_prefers_the_higher_score_then_the_smaller_mean_square() {
    const DENSE: &[u8] = &[3; 64];
    const SPIKE: &[u8] = &[5];
    const EQUAL: &[u8] = &[4; 4];
    assert_eq!(rms_score(EQUAL, 64, 255.0), rms_score(DENSE, 64, 255.0));
    assert!(rms_score(SPIKE, 64, 255.0) > rms_score(DENSE, 64, 255.0));
    let spots = [(3, 2), (60, 2), (300, 20)];
    // dense・spike・equal を、3 つの場所に置く並べ方をすべて試す
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for order in orders {
        let [dense, spike, equal] = order.map(|i| spots[i]);
        let (img, t) = blocks_u8(
            (330, 40),
            Layout::Gray,
            8,
            &[(dense, DENSE), (spike, SPIKE), (equal, EQUAL)],
        );
        let hit =
            |(x, y): (u32, u32), diffs: &[u8]| (x, y, rms_score(diffs, 64, 255.0).to_bits(), 0);
        let want = [hit(spike, SPIKE), hit(equal, EQUAL), hit(dense, DENSE)];
        for path in [Path::Reference, Path::Direct, Path::Auto] {
            let opts = MatchOptions {
                metric: Metric::PixelRms,
                max_overlap: 1.0,
                path,
                ..MatchOptions::default()
            };
            let (best, report) = find_with_report(&img, &t, &opts).unwrap();
            assert_eq!(
                hits(&best.into_iter().collect::<Vec<_>>()),
                want[..1],
                "{order:?} {path:?}"
            );
            assert_eq!(report.evaluated + report.pruned, report.positions);
            assert_eq!(
                hits(&find_all(&img, &t, &opts).unwrap()),
                want,
                "{order:?} {path:?}"
            );
        }
    }
}

/// 4 画素以下のテンプレートでも、照合する要素が 10 個以上あれば、`pixel_rms` は `pixel` と違う結果に
/// なりうる。2×2 の RGB (12 要素) で、全要素が 12 違う窓より、1 要素だけ 13 違う窓が上になる
/// (有効な差は 3√(169/12) ≈ 11.26)。`pixel` は後者を通さない。
#[test]
fn pixel_rms_differs_from_pixel_on_a_two_by_two_color_template() {
    const FLAT: &[u8] = &[12; 12];
    const PEAK: &[u8] = &[13];
    for (flat, peak) in [
        ((3, 2), (40, 2)),
        ((40, 2), (3, 2)),
        ((3, 2), (300, 20)),
        ((300, 20), (3, 2)),
    ] {
        for layout in [Layout::Rgb, Layout::Bgra] {
            let (img, t) = blocks_u8((330, 40), layout, 2, &[(flat, FLAT), (peak, PEAK)]);
            let hit =
                |(x, y): (u32, u32), diffs: &[u8]| (x, y, rms_score(diffs, 12, 255.0).to_bits(), 0);
            let want = [hit(peak, PEAK), hit(flat, FLAT)];
            assert!(
                want[0].2 != want[1].2 && rms_score(PEAK, 12, 255.0) > rms_score(FLAT, 12, 255.0)
            );
            for path in [Path::Reference, Path::Direct, Path::Auto] {
                let opts = MatchOptions {
                    metric: Metric::PixelRms,
                    max_overlap: 1.0,
                    path,
                    ..MatchOptions::default()
                };
                let label = format!("{layout:?} {path:?} flat={flat:?} peak={peak:?}");
                let (best, report) = find_with_report(&img, &t, &opts).unwrap();
                assert_eq!(
                    hits(&best.into_iter().collect::<Vec<_>>()),
                    want[..1],
                    "{label}"
                );
                assert_eq!(
                    report.evaluated + report.pruned,
                    report.positions,
                    "{label}"
                );
                assert_eq!(hits(&find_all(&img, &t, &opts).unwrap()), want, "{label}");
                let strict = MatchOptions {
                    metric: Metric::Pixel,
                    ..opts
                };
                let only = hits(&find_all(&img, &t, &strict).unwrap());
                assert_eq!(
                    only,
                    [(flat.0, flat.1, (1.0f64 - 12.0 / 255.0).to_bits(), 0)],
                    "{label}"
                );
            }
        }
    }
    // 照合する要素が 9 個以下 (2×2 のグレーは 4 個、1×1 の RGB は 3 個) なら、`pixel` と同じ結果になる
    for (layout, side) in [(Layout::Gray, 2), (Layout::Rgb, 1)] {
        let (img, t) = blocks_u8(
            (330, 40),
            layout,
            side,
            &[((3, 2), &[12]), ((40, 2), &[13])],
        );
        for path in [Path::Reference, Path::Direct, Path::Auto] {
            let run = |metric: Metric| {
                let opts = MatchOptions {
                    metric,
                    max_overlap: 1.0,
                    path,
                    ..MatchOptions::default()
                };
                hits(&find_all(&img, &t, &opts).unwrap())
            };
            assert_eq!(
                run(Metric::PixelRms),
                run(Metric::Pixel),
                "{layout:?} {path:?}"
            );
            assert_eq!(run(Metric::PixelRms).len(), 1);
        }
    }
}

/// 1 行が 8 要素以上のテンプレートでは、探索は窓の 1 行目の先頭 (16 要素か 8 要素) の差の絶対値の和を
/// 先に見て、最大の差も二乗和も上限を超えると分かる窓を捨てる。次の塊を置いて、式から求めたスコアの順と
/// 比べる。
///
/// | 塊 | 差 | 先頭だけで分かること |
/// |---|---|---|
/// | head spike | 先頭の 1 要素が 41 | 差が 1 要素に集まっていて、和では捨てられない |
/// | tail spike | 末尾に近い 1 要素が 39 | 差が無い |
/// | head heavy | 先頭の 16 要素がすべて 30 | 既定のしきい値では、和が上限を超える (捨てる) |
/// | head light | 先頭の 15 要素が 14 | しきい値によって、捨てたり残したりする |
/// | body heavy | 先頭の 1 要素と、17 個目からの 16 要素が 15 | 和は上限以内 (全体では落ちることがある) |
///
/// 1 行の要素の数は、16×16 のグレーが 16、8×8 の RGB が 24 (どちらも先頭の 16 要素を見る)、8×8 のグレーが
/// 8、4×4 の RGB が 12 (どちらも先頭の 8 要素を見る)。しきい値を下げると、既定のしきい値で捨てていた塊も、
/// スコアの順に並ぶ。塊を置く場所を回して、走査の順とタイルの前後を変える。
#[test]
fn pixel_rms_checks_the_head_of_a_wide_template() {
    const HEAD_SPIKE: &[u8] = &[41];
    const HEAD_HEAVY: &[u8] = &[30; 16];
    const HEAD_LIGHT: &[u8] = &[14; 15];
    let body_heavy = [vec![15u8], vec![0; 15], vec![15; 16]].concat();
    let spots = [(3, 2), (40, 2), (300, 20), (60, 22), (120, 5)];
    let pools = [1, 4].map(|threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    });
    for (layout, side) in [
        (Layout::Gray, 16),
        (Layout::Rgb, 8),
        (Layout::Gray, 8),
        (Layout::Rgb, 4),
    ] {
        let n = (side * side) as usize * layout.channels();
        let tail_spike = [vec![0u8; n - 20], vec![39]].concat();
        for turn in 0..spots.len() {
            let place = |i: usize| spots[(i + turn) % spots.len()];
            let blocks: [((u32, u32), &[u8]); 5] = [
                (place(0), HEAD_SPIKE),
                (place(1), &tail_spike),
                (place(2), HEAD_HEAVY),
                (place(3), HEAD_LIGHT),
                (place(4), &body_heavy),
            ];
            let (img, t) = blocks_u8((330, 40), layout, side, &blocks);
            // スコアは式から求める。どの塊もスコアが違うので、順はスコアだけで決まる
            let mut scored: Vec<Hit> = blocks
                .iter()
                .map(|&((x, y), bumps)| (x, y, rms_score(bumps, n, 255.0).to_bits(), 0))
                .collect();
            scored.sort_by(|a, b| f64::from_bits(b.2).total_cmp(&f64::from_bits(a.2)));
            assert!(scored.windows(2).all(|pair| pair[0].2 != pair[1].2));
            let want = |threshold: f64| -> Vec<Hit> {
                scored
                    .iter()
                    .filter(|hit| f64::from_bits(hit.2) >= threshold)
                    .copied()
                    .collect()
            };
            // 既定のしきい値で head heavy は通らず、0.85 まで下げると 5 つとも通る
            assert!(want(0.95).len() < want(0.85).len());
            assert_eq!(want(0.85).len(), 5);
            for path in [Path::Reference, Path::Direct, Path::Auto] {
                for pool in &pools {
                    for threshold in [0.95, 0.94, 0.85] {
                        let label = format!(
                            "{layout:?} side={side} turn={turn} {path:?} threads={} threshold={threshold}",
                            pool.current_num_threads()
                        );
                        let opts = MatchOptions {
                            metric: Metric::PixelRms,
                            threshold: Threshold::Value(threshold),
                            max_overlap: 1.0,
                            path,
                            ..MatchOptions::default()
                        };
                        let (best, all, report) = pool.install(|| {
                            let (best, report) = find_with_report(&img, &t, &opts).unwrap();
                            (best, find_all(&img, &t, &opts).unwrap(), report)
                        });
                        let want = want(threshold);
                        assert_eq!(hits(&all), want, "{label}");
                        assert_eq!(
                            hits(&best.into_iter().collect::<Vec<_>>()),
                            want[..want.len().min(1)],
                            "{label}"
                        );
                        assert_eq!(
                            report.evaluated + report.pruned,
                            report.positions,
                            "{label}"
                        );
                        // 最後まで計算するのは、しきい値に届く塊の位置だけ (基準実装の経路は全位置)
                        if path == Path::Reference {
                            assert_eq!(report.evaluated, report.positions, "{label}");
                        } else {
                            let most = want.len() as u64;
                            assert!(
                                (most.min(1)..=most).contains(&report.evaluated),
                                "{label} evaluated={}",
                                report.evaluated
                            );
                        }
                    }
                    // しきい値なしでも、最良は変わらない
                    let off = MatchOptions {
                        metric: Metric::PixelRms,
                        threshold: Threshold::Off,
                        path,
                        ..MatchOptions::default()
                    };
                    let best = pool.install(|| find(&img, &t, &off).unwrap());
                    assert_eq!(
                        hits(&best.into_iter().collect::<Vec<_>>()),
                        scored[..1],
                        "{layout:?} side={side} turn={turn} {path:?} off"
                    );
                }
            }
        }
    }
}

/// `auto` は、小さいテンプレートと低コントラストのテンプレートを `pixel` に決める (`pixel_rms` は、
/// 名前で指定したときだけ使う)。
#[test]
fn auto_still_resolves_small_templates_to_pixel() {
    let mut rng = Rng(8);
    let img = make_u8(&mut rng, 40, 30, Layout::Rgb, Kind::Noise);
    for (w, h, want) in [
        (16, 16, Metric::Pixel),
        (16, 17, Metric::Zncc),
        (4, 4, Metric::Pixel),
    ] {
        let t = img.crop(Rect::new(3, 3, w, h)).unwrap().copy();
        let prep = prepared(&img, &t, &MaskMode::Alpha, Metric::Auto, 0.0);
        assert_eq!(prep.resolve_metric(Metric::Auto), want, "{w}x{h}");
    }
    let flat = Image::from_fn_u8(20, 20, Layout::Rgb, |_, _, _| 90).unwrap();
    let prep = prepared(&img, &flat, &MaskMode::Alpha, Metric::Auto, 0.0);
    assert_eq!(prep.resolve_metric(Metric::Auto), Metric::Pixel);
    assert_eq!(prep.resolve_metric(Metric::PixelRms), Metric::PixelRms);
}

/// 0 でない同点が大量にある入力 (平坦な色に 1 階調の雑音) でも、どの経路も、素朴に選んだ結果と一致する。
/// テンプレートは 2 要素だけ大きくずらすので、ほとんどの位置で最大の差が同じになり、差の二乗の平均で
/// 順が決まる。幅はタイルの境 (256) をまたぐ。
#[test]
fn pixel_many_noisy_ties_match_naive() {
    let mut rng = Rng(31);
    for layout in [Layout::Gray, Layout::Rgb, Layout::Bgra] {
        let cpp = layout.channels();
        let (w, h) = (530u32, 40u32);
        let bytes: Vec<u8> = (0..(w * h) as usize * cpp)
            .map(|i| {
                if Some(i % cpp) == layout.alpha_index() {
                    255
                } else {
                    100 + rng.below(2) as u8
                }
            })
            .collect();
        let img =
            Image::from_packed(w, h, PixelFormat::new(SampleType::U8, layout), &bytes).unwrap();
        for (tw, th) in [(1u32, 1u32), (2, 2), (3, 2), (8, 8)] {
            let t = cut(&img, Rect::new(400, 21, tw, th), &mut rng, 2);
            // `pixel_rms` では、大きくずらした 2 要素のぶん、RMS の側でスコアが決まる位置が多くなる
            for metric in [Metric::Pixel, Metric::PixelRms] {
                let base = MatchOptions {
                    metric,
                    limit: Some(7),
                    ..MatchOptions::default()
                };
                check_all_paths(&img, &t, &base, &[None]);
            }
        }
    }
}

/// 同じスコアの一致が多数あるとき、どの経路も最初の位置 (y → x) を返し、同じ件数を返す
/// (枝刈りの 2 段目・3 段目の同点の扱い)。
#[test]
fn many_ties_keep_raster_order() {
    let mut rng = Rng(77);
    let cell = make_u8(&mut rng, 8, 6, Layout::Rgb, Kind::Noise);
    let img = Image::from_fn_u8(600, 90, Layout::Rgb, |x, y, c| {
        cell.row(y % 6)[(x % 8) as usize * 3 + c]
    })
    .unwrap();
    let t = img.crop(Rect::new(37, 20, 24, 18)).unwrap().copy();
    for metric in [Metric::Zncc, Metric::Ncc, Metric::Ssd] {
        let base = MatchOptions {
            metric,
            limit: Some(5),
            ..MatchOptions::default()
        };
        check_all_paths(&img, &t, &base, &[None, Some(2), Some(4)]);
    }
}

#[test]
fn score_map_matches_reference_bits() {
    let mut rng = Rng(99);
    let img = make_u8(&mut rng, 31, 24, Layout::Rgba, Kind::Noise);
    let t = cut(&img, Rect::new(3, 4, 6, 5), &mut rng, 0);
    for metric in Metric::ALL {
        let o = MatchOptions {
            metric,
            ..MatchOptions::default()
        };
        let a = score_map(
            &img,
            &t,
            &MatchOptions {
                path: Path::Direct,
                ..o.clone()
            },
        )
        .unwrap();
        let b = score_map(
            &img,
            &t,
            &MatchOptions {
                path: Path::Reference,
                ..o.clone()
            },
        )
        .unwrap();
        assert_eq!((a.width(), a.height()), (26, 20));
        assert!(a.same_pixels(&b), "{metric:?}");
    }
}

/// 幅 257 の出力では、最後のタイルに 1 列だけ残る。切り抜いた画像の行間の余白や、
/// 同じ画素数でも縦横の違うテンプレートで、二乗和と最大差が混ざらないことを確かめる。
#[test]
fn pixel_maps_match_reference_across_row_and_tile_boundaries() {
    let mut rng = Rng(85);
    for layout in [Layout::Gray, Layout::Rgb] {
        let img = make_u8(&mut rng, 300, 48, layout, Kind::Noise);
        for (w, h) in [(2, 2), (3, 3), (2, 5), (4, 4), (1, 16), (16, 1), (8, 8)] {
            let t = img.crop(Rect::new(8, 5, w, h)).unwrap();
            for nx in [1, 15, 16, 17, 31, 255, 256, 257] {
                let roi = Some(Rect::new(3, 2, nx + w - 1, 40));
                for metric in [Metric::Pixel, Metric::PixelRms] {
                    check_score_map_tiles(&img, &t, metric, roi);
                }
            }
        }
    }

    // 1 要素だけが違うと RMS 側の値が採用される。最後の 1 列でも二乗和が要る。
    let (img, t) = blocks_u8((258, 4), Layout::Rgb, 2, &[((256, 1), &[100])]);
    check_score_map_tiles(&img, &t, Metric::PixelRms, None);
}

/// テンプレートを数行ずつ、または 1 行の途中で分けても、全位置のスコアはビット単位で変わらない。
#[test]
fn pixel_map_keeps_the_same_bits_with_deadline_or_cancel() {
    use miwake_core::Cancel;
    use std::time::Duration;

    let mut rng = Rng(360);
    for (w, h) in [(128, 128), (1600, 2)] {
        // 1 枚目は 256 位置、2 枚目は 16 位置と端の 1 位置。
        let img = make_u8(&mut rng, w + 272, h, Layout::Rgb, Kind::Noise);
        let tpl = img.crop(Rect::new(269, 0, w, h)).unwrap();
        let opts = MatchOptions {
            metric: Metric::Pixel,
            ..MatchOptions::default()
        };
        let expected = score_map(&img, &tpl, &opts).unwrap();
        for (deadline, cancel) in [
            (Some(Duration::from_secs(60)), None),
            (None, Some(Cancel::new())),
        ] {
            let limited = MatchOptions {
                deadline,
                cancel,
                ..opts.clone()
            };
            let map = score_map(&img, &tpl, &limited).unwrap();
            assert!(map.same_pixels(&expected), "{w}×{h}");
        }
    }
}

/// 1 列の窓でも、高さが 66,052 になると 255² の合計は u32 に収まらない。
#[test]
fn pixel_rms_map_handles_both_sides_of_the_u32_square_sum_limit() {
    let limit = u32::MAX / (255 * 255);
    for height in [limit, limit + 1] {
        let img = Image::from_fn_u8(
            2,
            height,
            Layout::Gray,
            |x, _, _| {
                if x == 0 { 255 } else { 0 }
            },
        )
        .unwrap();
        let t = img.crop(Rect::new(1, 0, 1, height)).unwrap();
        let opts = MatchOptions {
            metric: Metric::PixelRms,
            ..MatchOptions::default()
        };
        let map = score_map(&img, &t, &opts).unwrap();
        assert_eq!(map.row_f32(0), &[0.0, 1.0]);
    }
}

/// スコアマップは、タイルが直接書く。タイルの切れ目 (幅 256 ごとの列と、複数の行の帯) をまたいでも、
/// 各位置に基準実装の値 (`f32` に丸めたもの) が入る。ROI があれば ROI の中の大きさになる。
/// 出力の幅は、帯を横に分けない 1・2・256 と、分ける 257・580・595 (端のタイルの幅が 1 のものを含む)。
#[test]
fn score_map_puts_every_tile_at_its_position() {
    let mut rng = Rng(21);
    for (layout, sample) in [
        (Layout::Gray, SampleType::U8),
        (Layout::Rgb, SampleType::U8),
        (Layout::Gray, SampleType::U16),
        (Layout::Rgb, SampleType::F32),
    ] {
        // 出力の幅は 595・580、257・256、1、2
        for (width, rois) in [
            (600, vec![None, Some(Rect::new(7, 3, 585, 60))]),
            (262, vec![None, Some(Rect::new(1, 2, 261, 66))]),
            (6, vec![None]),
            (9, vec![Some(Rect::new(2, 0, 7, 70))]),
        ] {
            let img8 = make_u8(&mut rng, width, 70, layout, Kind::Smooth);
            let t8 = cut(&img8, Rect::new((width - 6) / 2, 20, 6, 5), &mut rng, 0);
            let (img, t) = match sample {
                SampleType::U8 => (img8, t8),
                SampleType::U16 => (to_u16(&img8, &mut rng), to_u16(&t8, &mut rng)),
                SampleType::F32 => (to_f32(&img8), to_f32(&t8)),
            };
            for metric in [Metric::Zncc, Metric::Sad, Metric::PixelRms] {
                for &roi in &rois {
                    check_score_map_tiles(&img, &t, metric, roi);
                }
            }
        }
    }
}

/// [`score_map_puts_every_tile_at_its_position`] の 1 件。どの経路のスコアマップも、各位置が基準実装の
/// 値を `f32` に丸めたものとビット単位で同じ。
fn check_score_map_tiles(img: &Image, t: &Image, metric: Metric, roi: Option<Rect>) {
    let o = MatchOptions {
        metric,
        roi,
        ..MatchOptions::default()
    };
    let (scores, nx) = reference_scores(img, t, &o);
    let ny = scores.len() / nx;
    for path in [Path::Reference, Path::Direct, Path::Auto] {
        let map = score_map(img, t, &MatchOptions { path, ..o.clone() }).unwrap();
        assert_eq!((map.width() as usize, map.height() as usize), (nx, ny));
        for y in 0..ny {
            let got: Vec<u32> = map.row_f32(y as u32).iter().map(|v| v.to_bits()).collect();
            let want: Vec<u32> = scores[y * nx..(y + 1) * nx]
                .iter()
                .map(|&v| (v as f32).to_bits())
                .collect();
            assert_eq!(
                got,
                want,
                "{:?} {:?} {metric:?} {roi:?} {path:?} y={y}",
                img.layout(),
                img.sample_type()
            );
        }
    }
}

/// 和が大きくなる値の画像。ほとんどの値が 255 で、チャネルごとにずらした疎な位置だけ 254。
/// 窓の二乗和は `照合するチャネルの数 × 窓の画素数 × 255²` に近くなる (乱数では近づかない)。
fn near_max(w: u32, h: u32, layout: Layout) -> Image {
    Image::from_fn_u8(w, h, layout, |x, y, c| {
        if (x * 7 + y * 13 + c as u32 * 5).is_multiple_of(251) {
            254
        } else {
            255
        }
    })
    .unwrap()
}

/// 254 と 255 の市松模様 (全チャネルが同じ値)。
fn checker(w: u32, h: u32, layout: Layout) -> Image {
    Image::from_fn_u8(w, h, layout, |x, y, _| {
        if (x + y).is_multiple_of(2) { 254 } else { 255 }
    })
    .unwrap()
}

/// RGB の 160×160 で全色が 254 と 255 の市松模様を、同じ画像から探す。照合する 3 チャネルの
/// 二乗和は 4,974,374,400 で `u32` を超える (`u32` で数えると 679,407,104 に折り返り、窓の分散が
/// 負に見えて zncc が 0 になる)。どの経路でも (0, 0) にスコア 1 で一致する。
#[test]
fn rgb_square_sum_beyond_u32_finds_itself() {
    let img = checker(160, 160, Layout::Rgb);
    let got: Vec<(Path, Option<Match>)> = [Path::Auto, Path::Reference, Path::Direct, Path::Pruned]
        .into_iter()
        .map(|path| {
            let o = MatchOptions {
                path,
                ..MatchOptions::default()
            };
            (path, find(&img, &img, &o).unwrap())
        })
        .collect();
    for (path, m) in &got {
        assert_eq!(
            m.map(|m| (m.x, m.y, m.score)),
            Some((0, 0, 1.0)),
            "{path:?}: {got:?}"
        );
    }
}

/// 窓の二乗和が `u32` の境目にある入力で、どの経路も基準と同じ検出の列を返す。RGB の有効な画素
/// 22,017 (`3 × 22,017 × 255² < 2^32`) と 22,018 (超える)、アルファを照合しない RGBA と BGRA、
/// マスク (アルファとマスクの画像) で有効な画素を減らしたテンプレート、上の市松模様を見る。
#[test]
fn square_sums_near_u32_limit_match_reference() {
    let blocks = [None, Some(4)];
    // 有効な画素が 22,017 (123×179) と 22,018 (202×109) のテンプレート
    for (layout, tw, th) in [
        (Layout::Rgb, 123u32, 179u32),
        (Layout::Rgb, 202, 109),
        (Layout::Rgba, 202, 109),
        (Layout::Bgra, 123, 179),
    ] {
        let img = near_max(tw + 1, th + 1, layout);
        let t = img.crop(Rect::new(1, 1, tw, th)).unwrap().copy();
        for metric in CORR {
            let base = MatchOptions {
                metric,
                limit: Some(3),
                ..MatchOptions::default()
            };
            check_all_paths(&img, &t, &base, &blocks);
        }
    }
    // 150×150 = 22,500 画素から n 画素を除き、有効な画素を 22,018 と 22,017 にする
    for n in [482u32, 483] {
        let img = near_max(151, 151, Layout::Rgb);
        let src = img.crop(Rect::new(1, 1, 150, 150)).unwrap();
        let off = move |x: u32, y: u32| {
            let i = y * 150 + x;
            i.is_multiple_of(46) && i / 46 < n
        };
        let t = Image::from_fn_u8(150, 150, Layout::Rgba, |x, y, c| match c {
            3 => {
                if off(x, y) {
                    0
                } else {
                    255
                }
            }
            _ => src.row(y)[x as usize * 3 + c],
        })
        .unwrap();
        let mask = Image::from_fn_u8(150, 150, Layout::Gray, |x, y, _| (!off(x, y)) as u8).unwrap();
        for metric in CORR {
            for mask in [MaskMode::Alpha, MaskMode::Image(mask.clone())] {
                let base = MatchOptions {
                    metric,
                    mask,
                    limit: Some(3),
                    ..MatchOptions::default()
                };
                check_all_paths(&img, &t, &base, &blocks);
            }
        }
    }
    // 市松模様 (二乗和は 22,104 画素あたりから u32 を超える)
    let img = checker(161, 161, Layout::Rgb);
    let t = img.crop(Rect::new(1, 1, 160, 160)).unwrap().copy();
    for metric in CORR {
        let base = MatchOptions {
            metric,
            limit: Some(3),
            ..MatchOptions::default()
        };
        check_all_paths(&img, &t, &base, &blocks);
    }
}

/// 位置 `(xs.., ys..)` のタイルで、全位置の `P ≤ P_hi` と、上界のキーが `corr_score` と同じ
/// ビット列になることを確かめる。
fn assert_bound_in_tile(
    img: &Image,
    prep: &Prepared,
    plan: &BlockPlan,
    metric: Metric,
    ks: &Kernels,
    (xs, ys, tw, th): (usize, usize, usize, usize),
    label: &str,
) {
    let mut sums = RowSums::default();
    let mut scr = BoundScratch::default();
    sums.start::<u8>(img, prep, xs, ys, tw);
    plan.start(img, prep, &mut scr, xs, ys, tw, ks);
    for y in ys..ys + th {
        sums.row::<u8>(img, prep, y, ks);
        plan.row(img, prep, metric, &mut scr, y, &sums, ks);
        for xx in 0..tw {
            let x = xs + xx;
            let mut p = 0u64;
            for ty in 0..prep.h {
                let row = img.row((y + ty) as u32);
                for i in 0..prep.row_len() {
                    p += row[x * prep.cpp + i] as u64 * prep.t8[ty * prep.row_len() + i] as u64;
                }
            }
            let p_hi = scr.work.p_hi[xx];
            assert!(p as f64 <= p_hi, "{label} ({x},{y}) p={p} hi={p_hi}");
            let (s, q) = sums.at(prep.c(), xx);
            let want = key_of(metric, corr_score(metric, p_hi as u64, &s, q, &prep.ts));
            assert_eq!(
                scr.work.key[xx].to_bits(),
                want.to_bits(),
                "{label} {metric:?} ({x},{y}) {} vs {want}",
                scr.work.key[xx]
            );
        }
    }
}

/// 窓の二乗和が `u32` を超える入力 (RGB と BGRA の有効な画素 22,018、マスクつき) でも、上界は積和を
/// 下回らず、上界のキーは `corr_score` と同じビット列になる。境目の 22,017 も見る。
#[test]
fn bound_holds_when_square_sums_exceed_u32() {
    let kernel_sets = [
        Kernels::simd_for_test("bound_holds_when_square_sums_exceed_u32"),
        Some(Kernels::scalar()),
    ];
    let mut cases: Vec<(Image, Image, MaskMode)> = Vec::new();
    for (layout, tw, th) in [
        (Layout::Rgb, 202u32, 109u32),
        (Layout::Bgra, 202, 109),
        (Layout::Rgb, 123, 179),
    ] {
        let img = near_max(tw + 3, th + 2, layout);
        let t = img.crop(Rect::new(2, 1, tw, th)).unwrap().copy();
        cases.push((img, t, MaskMode::Off));
    }
    // 150×150 から 482 画素を除いたマスク (有効な画素 22,018)
    let img = near_max(153, 152, Layout::Rgb);
    let t = img.crop(Rect::new(1, 2, 150, 150)).unwrap().copy();
    let mask = Image::from_fn_u8(150, 150, Layout::Gray, |x, y, _| {
        let i = y * 150 + x;
        !(i % 46 == 0 && i / 46 < 482) as u8
    })
    .unwrap();
    cases.push((img, t, MaskMode::Image(mask)));
    for (ci, (img, t, mask)) in cases.iter().enumerate() {
        let prep = prepared(img, t, mask, Metric::Ncc, 0.0);
        let (nx, ny) = (
            (img.width() - t.width() + 1) as usize,
            (img.height() - t.height() + 1) as usize,
        );
        for mb in [1usize, 4, 16] {
            let plan = BlockPlan::new(&prep, mb);
            for (ki, ks) in kernel_sets.iter().enumerate() {
                let Some(ks) = ks else { continue };
                let metric = CORR[(ci + mb + ki) % CORR.len()];
                for tile in [(0, 0, nx, ny), (1, 1, nx - 1, ny - 1)] {
                    assert_bound_in_tile(
                        img,
                        &prep,
                        &plan,
                        metric,
                        ks,
                        tile,
                        &format!("case={ci} mb={mb} kernels={}", ks.level.name()),
                    );
                }
            }
        }
    }
}

/// 枝刈りを使えるのは、上界のキーの計算に出る整数 (照合するチャネルの数 × 画素数² × 255² まで) が 2^53
/// 未満の大きさまで。グレーは 372,181 画素、カラーは 214,879 画素。マスクがあれば 65,536 画素まで。
#[test]
fn pruning_is_limited_to_exact_template_sizes() {
    let supported = |layout: Layout, w: u32, h: u32, masked: bool| {
        let t = Image::from_fn_u8(w, h, layout, |_, _, _| 255).unwrap();
        let mask = if masked {
            let inside = |x, y, _| (x + y > 0) as u8;
            MaskMode::Image(Image::from_fn_u8(w, h, Layout::Gray, inside).unwrap())
        } else {
            MaskMode::Off
        };
        BlockPlan::supported(&prepared(&t, &t, &mask, Metric::Ncc, 0.0))
    };
    // 372,181 = 21,893×17、372,182 = 186,091×2、214,879 = 30,697×7、214,880 = 632×340
    assert!(supported(Layout::Gray, 21_893, 17, false));
    assert!(!supported(Layout::Gray, 186_091, 2, false));
    assert!(supported(Layout::Rgb, 30_697, 7, false));
    assert!(!supported(Layout::Bgra, 632, 340, false));
    assert!(supported(Layout::Rgb, 256, 256, true));
    assert!(!supported(Layout::Rgb, 257, 256, true));
}

/// 65,536 画素を超えるマスクなしのテンプレートでも、上界と、枝刈りで選ぶ結果が基準と一致する。画素が
/// ほぼ 255 で、和が最も大きくなる入力を使う。
#[test]
fn large_unmasked_templates_match_reference() {
    let ks = Kernels::select();
    for (layout, tw, th, metric) in [
        (Layout::Gray, 610u32, 610u32, Metric::Zncc),
        (Layout::Rgb, 463, 464, Metric::Zncc),
        (Layout::Bgra, 257, 256, Metric::Ncc),
        (Layout::GrayA, 257, 256, Metric::Ccoeff),
    ] {
        let img = near_max(tw + 1, th + 1, layout);
        let t = img.crop(Rect::new(1, 1, tw, th)).unwrap().copy();
        let prep = prepared(&img, &t, &MaskMode::Off, metric, 0.0);
        assert!(BlockPlan::supported(&prep));
        for mb in [16, BlockPlan::default_block(&prep)] {
            let plan = BlockPlan::new(&prep, mb);
            for metric in CORR {
                let label = format!("{layout:?} {tw}x{th} mb={mb}");
                assert_bound_in_tile(&img, &prep, &plan, metric, &ks, (0, 0, 2, 2), &label);
            }
        }
        let base = MatchOptions {
            metric,
            mask: MaskMode::Off,
            limit: Some(3),
            ..MatchOptions::default()
        };
        check_all_paths(&img, &t, &base, &[None]);
    }
}

/// マスクがあるときの窓の和は、画素ごとに数えた和と一致する。途中が途切れる行、全部外れた行、
/// タイルをまたいだ使い回し、累積和をリングに持たない大きさ (500×600 の RGB) を見る。
#[test]
fn masked_window_sums_match_naive_sums() {
    fn check<S: IntSample>(img: &Image, prep: &Prepared, sums: &mut RowSums, label: &str) {
        for (xs, ys, tw, th) in [(0usize, 0usize, 3usize, 4usize), (2, 1, 4, 3)] {
            sums.start::<S>(img, prep, xs, ys, tw);
            for y in ys..ys + th {
                sums.row::<S>(img, prep, y, &Kernels::select());
                for x in 0..tw {
                    let mut want = ([0u64; 3], 0u64);
                    for ty in 0..prep.h {
                        let row = S::row(img, y + ty);
                        for tx in (0..prep.w).filter(|tx| prep.mask[ty * prep.w + tx] != 0) {
                            for (k, &j) in prep.act.iter().enumerate() {
                                let v = row[(xs + x + tx) * prep.cpp + j].get();
                                want.0[k] += v;
                                want.1 += v * v;
                            }
                        }
                    }
                    let (s, q) = sums.at(prep.c(), x);
                    assert_eq!(
                        (&s[..prep.c()], q),
                        (&want.0[..prep.c()], want.1),
                        "{label}"
                    );
                }
            }
        }
    }
    let mut rng = Rng(285);
    // 前の大きさの内容が残っていても正しいように、同じ作業領域を使い回す
    let mut sums = RowSums::default();
    for (layout, w, h) in [
        (Layout::Gray, 23u32, 9u32),
        (Layout::Rgb, 500, 600),
        (Layout::GrayA, 8, 41),
        (Layout::Bgra, 40, 17),
        (Layout::Rgb, 200, 180),
        (Layout::Gray, 1, 5),
    ] {
        let img = make_u8(&mut rng, w + 5, h + 3, layout, Kind::Noise);
        let deep = to_u16(&img, &mut rng);
        let bits: Vec<u8> = (0..w * h).map(|_| (rng.below(9) > 0) as u8).collect();
        let mask = Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| {
            bits[(y * w + x) as usize] * (y % 5 != 3) as u8
        })
        .unwrap();
        for img in [&img, &deep] {
            let t = img.crop(Rect::new(1, 1, w, h)).unwrap().copy();
            let mask = MaskMode::Image(mask.clone());
            let prep = prepared(img, &t, &mask, Metric::Ncc, 0.0);
            let label = format!("{:?} {w}x{h}", img.format());
            if img.sample_type() == SampleType::U8 {
                check::<u8>(img, &prep, &mut sums, &label);
            } else {
                check::<u16>(img, &prep, &mut sums, &label);
            }
        }
    }
}

/// 全位置で `P ≤ P_hi` を確かめ、上界のキーが `corr_score` と同じビット列になることを確かめる
/// (0・1・255 の画像、いろいろなブロックとマスク、タイルの位置、SIMD とスカラの両方のカーネル)。
#[test]
fn bound_is_an_upper_bound_everywhere() {
    let mut rng = Rng(2024);
    let kernel_sets = [
        Kernels::simd_for_test("bound_is_an_upper_bound_everywhere"),
        Some(Kernels::scalar()),
    ];
    for case in 0..60 {
        let kind = [Kind::Ternary, Kind::Noise, Kind::Flat][case % 3];
        let layout = [Layout::Gray, Layout::Rgb, Layout::Bgra][case % 3];
        // 横に 64 位置ずつ計算する経路と、残り 32 位置を計算する経路の両方を通す。
        let width = [20, 64, 96, 138][case % 4];
        let (w, h) = (width + rng.below(12) as u32, 16 + rng.below(10) as u32);
        let img = make_u8(&mut rng, w, h, layout, kind);
        let (tw, th) = (3 + rng.below(9) as u32, 3 + rng.below(9) as u32);
        let t = make_u8(&mut rng, tw, th, layout, kind);
        let mask = if case % 2 == 0 {
            MaskMode::Off
        } else {
            MaskMode::Image(
                Image::from_fn_u8(tw, th, Layout::Gray, |x, y, _| {
                    ((x * 7 + y * 3) % 5 != 0) as u8
                })
                .unwrap(),
            )
        };
        let Ok(prep) = Prepared::new(&img, &t, &mask, Metric::Ncc, 0.0, Stop::default()) else {
            continue;
        };
        let (nx, ny) = ((w - tw + 1) as usize, (h - th + 1) as usize);
        let tiles = [(0, 0, nx, ny), (nx / 3, ny / 3, nx - nx / 3, ny - ny / 3)];
        for mb in 1..=6usize {
            let plan = BlockPlan::new(&prep, mb);
            for (ki, ks) in kernel_sets.iter().enumerate() {
                let Some(ks) = ks else { continue };
                let metric = CORR[(case + mb + ki) % CORR.len()];
                for &tile in &tiles {
                    assert_bound_in_tile(
                        &img,
                        &prep,
                        &plan,
                        metric,
                        ks,
                        tile,
                        &format!("case={case} mb={mb} kernels={}", ks.level.name()),
                    );
                }
            }
        }
    }
}

/// 窓のチャネルごとの和と二乗和の合計を、直接の和と比べる。画素の並びごとに、狭い経路 (`u8`)、
/// 広い経路 (`u16` と、画素の多い `u8` のテンプレート)、マスクの有無、タイルを位置の途中から始める場合を見る。
#[test]
fn window_sums_match_direct_sums() {
    fn check<S: crate::window::IntSample>(img: &Image, t: &Image, label: &str) {
        let cpp = img.channels();
        for mask in [MaskMode::Off, MaskMode::Alpha] {
            let prep = prepared(img, t, &mask, Metric::Ncc, 0.0);
            let c = prep.c();
            let nx = (img.width() - t.width() + 1) as usize;
            let ny = (img.height() - t.height() + 1) as usize;
            let tiles = [(0, 0, nx, ny), (nx / 3, ny / 4, nx - nx / 3, ny - ny / 4)];
            for &(xs, ys, tw, th) in &tiles {
                let mut sums = RowSums::default();
                sums.start::<S>(img, &prep, xs, ys, tw);
                for y in ys..ys + th {
                    sums.row::<S>(img, &prep, y, &Kernels::select());
                    for xx in 0..tw {
                        let (s, q) = sums.at(c, xx);
                        let mut ws = [0u64; 4];
                        let mut wq = 0u64;
                        for ty in 0..prep.h {
                            let row = S::row(img, y + ty);
                            for tx in 0..prep.w {
                                if prep.mask[ty * prep.w + tx] == 0 {
                                    continue;
                                }
                                for (k, &slot) in prep.act.iter().enumerate() {
                                    let v = row[(xs + xx + tx) * cpp + slot].get();
                                    ws[k] += v;
                                    wq += v * v;
                                }
                            }
                        }
                        let masked = matches!(mask, MaskMode::Alpha);
                        let at = (label, masked, xs + xx, y);
                        assert_eq!(&s[..c], &ws[..c], "{at:?}");
                        assert_eq!(q, wq, "{at:?}");
                    }
                }
            }
        }
    }
    let mut rng = Rng(31337);
    for layout in [
        Layout::Gray,
        Layout::GrayA,
        Layout::Rgb,
        Layout::Bgr,
        Layout::Rgba,
        Layout::Bgra,
    ] {
        // テンプレートはアルファを持つ並びにして、アルファのマスクも試す
        let tl = if layout.color_channels() == 1 {
            Layout::GrayA
        } else {
            Layout::Rgba
        };
        let img = make_u8(&mut rng, 23, 19, layout, Kind::Noise);
        let t = make_u8(&mut rng, 6, 5, tl, Kind::Ternary);
        check::<u8>(&img, &t, layout.name());
        check::<u16>(
            &to_u16(&img, &mut rng),
            &to_u16(&t, &mut rng),
            layout.name(),
        );
    }
    // u8 でも二乗和の合計が u32 に収まらなければ広い経路で数える
    let (tw, th) = (260u32, 255u32);
    let img = make_u8(&mut rng, tw + 3, th + 2, Layout::Rgb, Kind::Noise);
    let t = make_u8(&mut rng, tw, th, Layout::Rgba, Kind::Ternary);
    let prep = prepared(&img, &t, &MaskMode::Off, Metric::Ncc, 0.0);
    assert!(!fits_u32(&prep));
    check::<u8>(&img, &t, "large");
}

/// 窓の和を `u32` で数える (狭い経路) かどうかは、有効な画素の数 × 照合するチャネルの数 × 255² が
/// `u32` に収まるかで決まる。グレーは 66,051 画素まで、RGB はアルファの有無によらず 22,017 画素まで。
/// マスクがあれば、マスクの内側の画素で数える。`u16` はいつも `u64` で数える。
#[test]
fn narrow_sums_switch_at_the_u32_limit() {
    let narrow = |il: Layout, tl: Layout, w: u32, h: u32, excluded: u32| -> bool {
        let img = Image::from_fn_u8(w, h, il, |_, _, _| 255).unwrap();
        let t = Image::from_fn_u8(w, h, tl, |_, _, _| 255).unwrap();
        let mask = if excluded == 0 {
            MaskMode::Off
        } else {
            MaskMode::Image(
                Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| (y * w + x >= excluded) as u8)
                    .unwrap(),
            )
        };
        let prep = prepared(&img, &t, &mask, Metric::Ncc, 0.0);
        // 窓の和の数え方も、同じ判定に従う
        let mut sums = RowSums::default();
        sums.start::<u8>(&img, &prep, 0, 0, 1);
        sums.row::<u8>(&img, &prep, 0, &Kernels::select());
        let used = matches!(sums.row_sums(), SumsRow::Narrow { .. });
        assert_eq!(used, fits_u32(&prep), "{il:?} {tl:?} {w}x{h} -{excluded}");
        // 全画素が 255 の窓の二乗和の合計は、ちょうど取りうる最大値
        let (_, q) = sums.at(prep.c(), 0);
        assert_eq!(q as u128, prep.q_max());
        used
    };
    // グレー: 66,051 = 369×179、66,052 = 196×337
    assert!(narrow(Layout::Gray, Layout::Gray, 369, 179, 0));
    assert!(!narrow(Layout::Gray, Layout::Gray, 196, 337, 0));
    assert!(narrow(Layout::GrayA, Layout::GrayA, 369, 179, 0));
    // RGB: 22,017 = 123×179、22,018 = 202×109。RGBA の画像でもアルファは数えない
    assert!(narrow(Layout::Rgb, Layout::Rgb, 123, 179, 0));
    assert!(!narrow(Layout::Rgb, Layout::Rgb, 202, 109, 0));
    assert!(narrow(Layout::Rgba, Layout::Bgr, 123, 179, 0));
    assert!(!narrow(Layout::Bgra, Layout::Rgba, 202, 109, 0));
    // マスクの内側で数える: 150×150 = 22,500 から 483 画素を除くと 22,017、482 画素なら 22,018
    assert!(narrow(Layout::Rgb, Layout::Rgb, 150, 150, 483));
    assert!(!narrow(Layout::Rgb, Layout::Rgb, 150, 150, 482));
    // u16 は小さくても u64
    let mut rng = Rng(1);
    let img = to_u16(
        &make_u8(&mut rng, 8, 8, Layout::Gray, Kind::Noise),
        &mut rng,
    );
    let t = img.crop(Rect::new(0, 0, 2, 2)).unwrap().copy();
    let prep = prepared(&img, &t, &MaskMode::Off, Metric::Ncc, 0.0);
    assert!(!fits_u32(&prep));
}

#[test]
fn special_values() {
    // 全 0 の画像: ncc は 0、ssd_normed は 1、zncc は窓の分散 0 で 0
    let img = Image::from_fn_u8(12, 10, Layout::Gray, |_, _, _| 0).unwrap();
    let t = Image::from_fn_u8(4, 3, Layout::Gray, |x, y, _| (x * 40 + y * 10) as u8).unwrap();
    let o = |metric| MatchOptions {
        metric,
        threshold: Threshold::Off,
        ..MatchOptions::default()
    };
    assert_eq!(find(&img, &t, &o(Metric::Ncc)).unwrap().unwrap().score, 0.0);
    assert_eq!(
        find(&img, &t, &o(Metric::Zncc)).unwrap().unwrap().score,
        0.0
    );
    let zero_t = Image::from_fn_u8(4, 3, Layout::Gray, |_, _, _| 0).unwrap();
    assert_eq!(
        find(&img, &zero_t, &o(Metric::SsdNormed))
            .unwrap()
            .unwrap()
            .score,
        1.0
    );
    // 平坦なテンプレートと zncc はエラー。ssd と exact は使える
    let flat = Image::from_fn_u8(4, 3, Layout::Gray, |_, _, _| 9).unwrap();
    assert!(find(&img, &flat, &o(Metric::Zncc)).is_err());
    assert!(find(&img, &flat, &o(Metric::Ssd)).is_ok());
    assert!(find(&img, &flat, &o(Metric::Exact)).is_ok());
    // 既定のしきい値の無い指標は、しきい値の指定が必須
    let e = find(
        &img,
        &t,
        &MatchOptions {
            metric: Metric::Ssd,
            ..MatchOptions::default()
        },
    );
    assert!(e.is_err());
    // テンプレートが画像より大きい
    assert!(find(&t, &img, &MatchOptions::default()).is_err());
}

#[test]
fn exact_match_found_with_full_score() {
    let mut rng = Rng(8);
    let img = make_u8(&mut rng, 64, 48, Layout::Bgra, Kind::Smooth);
    let t = cut(&img, Rect::new(21, 17, 14, 11), &mut rng, 0);
    let m = find(&img, &t, &MatchOptions::default()).unwrap().unwrap();
    assert_eq!((m.x, m.y), (21, 17));
    assert_eq!(m.score, 1.0);
    let m = find(
        &img,
        &t,
        &MatchOptions {
            metric: Metric::Exact,
            ..MatchOptions::default()
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!((m.x, m.y, m.score), (21, 17, 1.0));
    let roi = Rect::new(10, 10, 40, 30);
    let m = find(
        &img,
        &t,
        &MatchOptions {
            roi: Some(roi),
            ..MatchOptions::default()
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!((m.x, m.y), (21, 17));
}

#[test]
fn matcher_reuses_preparation_and_still_checks_each_frame() {
    let mut rng = Rng(17);
    let image = make_u8(&mut rng, 48, 40, Layout::Rgb, Kind::Noise);
    let template = image.crop(Rect::new(10, 8, 17, 16)).unwrap();
    let opts = MatchOptions::default();
    let matcher = Matcher::new([template.clone()]).unwrap();
    let stop = Stop::default();
    let cached = |matcher: &Matcher, frame: &Image, opts: &MatchOptions| {
        matcher.prepared[0]
            .get(
                frame,
                &template,
                &MaskMode::Alpha,
                opts.metric,
                opts.tolerance,
                stop,
            )
            .unwrap()
    };
    let first = cached(&matcher, &image, &opts);
    assert!(first.default_plan.get().is_none());
    let other_frame = make_u8(&mut rng, 50, 35, Layout::Rgb, Kind::Noise);
    assert_eq!(
        matcher.find(&image, &opts).unwrap(),
        find(&image, &template, &opts).unwrap()
    );
    assert!(first.default_plan.get().is_some());
    assert_eq!(
        matcher.find_all(&other_frame, &opts).unwrap(),
        find_all(&other_frame, &template, &opts).unwrap()
    );
    assert!(Arc::ptr_eq(
        &first,
        &cached(&matcher.clone(), &other_frame, &opts)
    ));

    let small = image.crop(Rect::new(0, 0, 3, 3)).unwrap();
    assert!(matcher.find(&small, &opts).is_err());
    let wrong_depth = Image::from_packed(
        48,
        40,
        PixelFormat::new(SampleType::U16, Layout::Rgb),
        &vec![0; 48 * 40 * 6],
    )
    .unwrap();
    assert!(matcher.find(&wrong_depth, &opts).is_err());
    let bgr = image.relabel(Layout::Bgr).unwrap();
    assert_eq!(
        matcher.find(&bgr, &opts).unwrap(),
        find(&bgr, &template, &opts).unwrap()
    );
    assert!(!Arc::ptr_eq(&first, &cached(&matcher, &bgr, &opts)));
}

#[test]
fn matcher_orders_by_template_index_and_suppresses_across() {
    let mut rng = Rng(3);
    let img = make_u8(&mut rng, 40, 30, Layout::Gray, Kind::Noise);
    let t = cut(&img, Rect::new(10, 8, 8, 8), &mut rng, 0);
    let matcher = Matcher::new([t.clone(), t.clone()]).unwrap();
    let m = matcher
        .find(&img, &MatchOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!((m.x, m.y, m.template), (10, 8, 0));
    let all = matcher
        .find_all(
            &img,
            &MatchOptions {
                threshold: Threshold::Value(0.99),
                ..MatchOptions::default()
            },
        )
        .unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].template, 0);
}

/// スコアが同じ一致は、テンプレートをまたいでも位置の順 (上、次に左) に並ぶ。テンプレートの番号で
/// 決まるのは、位置も同じときだけ。
#[test]
fn matcher_breaks_ties_by_position_before_template_index() {
    let rows: [[u8; 5]; 2] = [[0, 0, 0, 30, 40], [10, 20, 0, 0, 0]];
    let img =
        Image::from_fn_u8(5, 2, Layout::Gray, |x, y, _| rows[y as usize][x as usize]).unwrap();
    // 番号 0 は下の行の左端、番号 1 は上の行の右端、番号 2 は番号 1 と同じ位置で完全に一致する
    let lower_left = img.crop(Rect::new(0, 1, 2, 1)).unwrap().copy();
    let upper_right = img.crop(Rect::new(3, 0, 2, 1)).unwrap().copy();
    let matcher = Matcher::new([lower_left, upper_right.clone(), upper_right]).unwrap();
    let opts = MatchOptions {
        metric: Metric::Exact,
        max_overlap: 1.0,
        ..MatchOptions::default()
    };
    let place = |m: &Match| (m.x, m.y, m.template, m.score);
    let best = matcher.find(&img, &opts).unwrap().unwrap();
    assert_eq!(place(&best), (3, 0, 1, 1.0));
    let all: Vec<_> = matcher
        .find_all(&img, &opts)
        .unwrap()
        .iter()
        .map(place)
        .collect();
    assert_eq!(all, [(3, 0, 1, 1.0), (3, 0, 2, 1.0), (0, 1, 0, 1.0)]);
}

/// 探索の入口。結果の中身は捨て、成功か失敗かだけを返す。
type Entry = fn(&Image, &Image, &MatchOptions) -> miwake_core::Result<()>;

/// 9 つの入口すべて。`Matcher` は同じテンプレートを 2 つ持たせる (テンプレートをまたぐ処理も通す)。
const ENTRIES: [(&str, Entry); 9] = [
    ("find", |i, t, o| find(i, t, o).map(drop)),
    ("find_with_report", |i, t, o| {
        find_with_report(i, t, o).map(drop)
    }),
    ("find_all", |i, t, o| find_all(i, t, o).map(drop)),
    ("find_all_with_report", |i, t, o| {
        find_all_with_report(i, t, o).map(drop)
    }),
    ("score_map", |i, t, o| score_map(i, t, o).map(drop)),
    ("Matcher::find", |i, t, o| {
        Matcher::new([t.clone(), t.clone()])?.find(i, o).map(drop)
    }),
    ("Matcher::find_with_report", |i, t, o| {
        Matcher::new([t.clone(), t.clone()])?
            .find_with_report(i, o)
            .map(drop)
    }),
    ("Matcher::find_all", |i, t, o| {
        Matcher::new([t.clone(), t.clone()])?
            .find_all(i, o)
            .map(drop)
    }),
    ("Matcher::find_all_with_report", |i, t, o| {
        Matcher::new([t.clone(), t.clone()])?
            .find_all_with_report(i, o)
            .map(drop)
    }),
];

/// どの入口も、どの経路・サンプルの型・指標でも、事前に中止した合図なら [`ErrorKind::Cancelled`]、
/// 過ぎた期限なら [`ErrorKind::TimeLimit`] を返す (両方なら中止が先)。途中までの結果を成功として返さない。
#[test]
fn every_entry_point_stops_when_cancelled_or_out_of_time() {
    use miwake_core::{Cancel, ErrorKind};
    use std::time::Duration;

    let mut rng = Rng(4);
    let gray = make_u8(&mut rng, 64, 48, Layout::Gray, Kind::Noise);
    let gray_t = cut(&gray, Rect::new(1, 1, 8, 8), &mut rng, 0);
    // 枝刈りが働く大きさ (Auto で Pruned になる) で、アルファで穴をあけたテンプレート
    let rgba = make_u8(&mut rng, 90, 60, Layout::Rgba, Kind::Smooth);
    let rgba_t = Image::from_fn_u8(24, 18, Layout::Rgba, |x, y, c| {
        if c == 3 {
            if (x + y) % 5 == 0 { 0 } else { 255 }
        } else {
            rgba.row(20 + y)[((30 + x) * 4) as usize + c]
        }
    })
    .unwrap();
    let base8 = make_u8(&mut rng, 40, 30, Layout::Rgb, Kind::Smooth);
    let t8 = cut(&base8, Rect::new(5, 7, 9, 8), &mut rng, 0);
    let cases = [
        (gray.clone(), gray_t.clone()),
        (rgba, rgba_t),
        (to_u16(&base8, &mut rng), to_u16(&t8, &mut rng)),
        (to_f32(&base8), to_f32(&t8)),
    ];
    let cancel = Cancel::new();
    cancel.cancel();
    let stops = [
        (Some(cancel.clone()), None, ErrorKind::Cancelled),
        (None, Some(Duration::ZERO), ErrorKind::TimeLimit),
        (Some(cancel), Some(Duration::ZERO), ErrorKind::Cancelled),
    ];
    for (img, t) in &cases {
        for metric in [
            Metric::Zncc,
            Metric::Ncc,
            Metric::SadNormed,
            Metric::Pixel,
            Metric::PixelRms,
        ] {
            for path in [Path::Auto, Path::Reference, Path::Direct, Path::Pruned] {
                for roi in [
                    None,
                    Some(Rect::new(1, 2, img.width() - 3, img.height() - 2)),
                ] {
                    let base = MatchOptions {
                        metric,
                        path,
                        roi,
                        threshold: Threshold::Value(0.5),
                        ..MatchOptions::default()
                    };
                    for (name, entry) in ENTRIES {
                        // 止めなければ成功する入力
                        entry(img, t, &base).unwrap();
                        for (cancel, deadline, kind) in &stops {
                            let o = MatchOptions {
                                cancel: cancel.clone(),
                                deadline: *deadline,
                                ..base.clone()
                            };
                            let e = entry(img, t, &o).expect_err(name);
                            assert_eq!(
                                e.kind(),
                                *kind,
                                "{name} {:?} {metric:?} {path:?} {roi:?}",
                                img.sample_type()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// 時計で表せないほど長い制限時間 (`Duration::MAX`) は制限なしと同じで、panic しない。
/// 結果は制限なしのときと同じ。中止の合図が立っていれば [`ErrorKind::Cancelled`]。
#[test]
fn a_deadline_beyond_the_clock_never_comes() {
    use miwake_core::{Cancel, ErrorKind};
    use std::time::Duration;

    let mut rng = Rng(6);
    let img = make_u8(&mut rng, 64, 48, Layout::Rgb, Kind::Smooth);
    let t = cut(&img, Rect::new(20, 11, 16, 16), &mut rng, 0);
    let base = MatchOptions {
        threshold: Threshold::Value(0.5),
        ..MatchOptions::default()
    };
    for deadline in [Duration::MAX, Duration::from_secs(u64::MAX / 2)] {
        let far = MatchOptions {
            deadline: Some(deadline),
            ..base.clone()
        };
        for (name, entry) in ENTRIES {
            entry(&img, &t, &far).expect(name);
        }
        assert_eq!(
            find(&img, &t, &far).unwrap(),
            find(&img, &t, &base).unwrap()
        );
        assert_eq!(
            hits(&find_all(&img, &t, &far).unwrap()),
            hits(&find_all(&img, &t, &base).unwrap())
        );
        let cancel = Cancel::new();
        cancel.cancel();
        let both = MatchOptions {
            cancel: Some(cancel),
            ..far
        };
        for (name, entry) in ENTRIES {
            let e = entry(&img, &t, &both).expect_err(name);
            assert_eq!(e.kind(), ErrorKind::Cancelled, "{name}");
        }
    }
}

/// タイルとテンプレートをまたいで上位を選んでも、結果は全件の先頭と一致し、
/// 報告は処理時間以外、件数を制限しないときと同じになる。
#[test]
fn find_all_limit_preserves_order_and_reports() {
    let img =
        Image::from_fn_u8(530, 8, Layout::Gray, |x, y, _| ((x * 7 + y * 3) % 17) as u8).unwrap();
    let tpl = img.crop(Rect::new(11, 2, 3, 3)).unwrap();
    let other = img.crop(Rect::new(13, 2, 2, 2)).unwrap();
    let matcher = Matcher::new([tpl.clone(), other, tpl.clone()]).unwrap();
    for (metric, threshold, path) in [
        (Metric::Pixel, Threshold::Off, Path::Direct),
        (Metric::Pixel, Threshold::Value(0.98), Path::Reference),
        (Metric::Ssd, Threshold::Value(30.0), Path::Pruned),
    ] {
        let base = MatchOptions {
            metric,
            threshold,
            path,
            roi: Some(Rect::new(3, 1, 525, 6)),
            max_overlap: 1.0,
            ..MatchOptions::default()
        };
        let (single, mut expected) = find_all_with_report(&img, &tpl, &base).unwrap();
        let (multi, mut reports) = matcher.find_all_with_report(&img, &base).unwrap();
        assert!(single.len() > 10);
        assert_eq!(expected.candidates, single.len() as u64);
        assert_eq!(reports.candidates, multi.len() as u64);
        expected.elapsed = Duration::ZERO;
        reports.elapsed = Duration::ZERO;
        for report in &mut reports.per_template {
            report.elapsed = Duration::ZERO;
        }
        for limit in [0, 1, 10, usize::MAX] {
            let opts = MatchOptions {
                limit: Some(limit),
                ..base.clone()
            };
            let (found, mut actual) = find_all_with_report(&img, &tpl, &opts).unwrap();
            let (many, mut all) = matcher.find_all_with_report(&img, &opts).unwrap();
            assert_eq!(hits(&found), hits(&single[..limit.min(single.len())]));
            assert_eq!(hits(&many), hits(&multi[..limit.min(multi.len())]));
            assert_eq!(hits(&find_all(&img, &tpl, &opts).unwrap()), hits(&found));
            assert_eq!(hits(&matcher.find_all(&img, &opts).unwrap()), hits(&many));
            actual.elapsed = Duration::ZERO;
            all.elapsed = Duration::ZERO;
            for report in &mut all.per_template {
                report.elapsed = Duration::ZERO;
            }
            assert_eq!(actual, expected);
            assert_eq!(all, reports);
        }
    }
}

#[test]
fn find_all_limit_keeps_replacements_after_suppression() {
    let img = Image::from_fn_u8(10, 1, Layout::Gray, |_, _, _| 8).unwrap();
    let tpl = img.crop(Rect::new(0, 0, 4, 1)).unwrap();
    let other = img.crop(Rect::new(0, 0, 3, 1)).unwrap();
    let matcher = Matcher::new([tpl.clone(), other]).unwrap();
    for limit in [0, 1, 2] {
        let opts = MatchOptions {
            max_overlap: 0.0,
            limit: Some(limit),
            ..MatchOptions::default()
        };
        let (single, report) = find_all_with_report(&img, &tpl, &opts).unwrap();
        let (multi, reports) = matcher.find_all_with_report(&img, &opts).unwrap();
        assert_eq!(
            single.iter().map(|m| m.x).collect::<Vec<_>>(),
            &[0, 4][..limit]
        );
        assert_eq!(single, multi);
        assert_eq!(report.candidates, 7);
        assert_eq!(reports.candidates, 15);
    }
}

#[test]
fn find_all_limit_checks_every_template_and_stop() {
    use miwake_core::ErrorKind;

    let img = Image::from_fn_u8(16, 8, Layout::Gray, |x, y, _| (x + y) as u8).unwrap();
    let tpl = img.crop(Rect::new(1, 1, 4, 3)).unwrap();
    let matcher = Matcher::new([tpl.clone(), img.clone()]).unwrap();
    let cancel = Cancel::new();
    cancel.cancel();
    for limit in [0, 1, 3] {
        let base = MatchOptions {
            max_overlap: 1.0,
            limit: Some(limit),
            ..MatchOptions::default()
        };
        // ROI に収まらない 2 番目のテンプレートも検査する。
        let opts = MatchOptions {
            roi: Some(Rect::new(1, 1, 8, 6)),
            ..base.clone()
        };
        assert!(matcher.find_all(&img, &opts).is_err());
        assert!(matcher.find_all_with_report(&img, &opts).is_err());
        for opts in [
            MatchOptions {
                threshold: Threshold::Value(f64::NAN),
                ..base.clone()
            },
            MatchOptions {
                metric: Metric::Ssd,
                path: Path::Pruned,
                threshold: Threshold::Off,
                block: Some(0),
                ..base.clone()
            },
            MatchOptions {
                max_overlap: f64::NAN,
                ..base.clone()
            },
        ] {
            assert!(find_all(&img, &tpl, &opts).is_err());
            assert!(matcher.find_all(&img, &opts).is_err());
        }
        for (cancel, kind) in [
            (None, ErrorKind::TimeLimit),
            (Some(cancel.clone()), ErrorKind::Cancelled),
        ] {
            let opts = MatchOptions {
                cancel,
                deadline: Some(Duration::ZERO),
                ..base.clone()
            };
            assert_eq!(find_all(&img, &tpl, &opts).unwrap_err().kind(), kind);
            assert_eq!(
                find_all_with_report(&img, &tpl, &opts).unwrap_err().kind(),
                kind
            );
            assert_eq!(matcher.find_all(&img, &opts).unwrap_err().kind(), kind);
            assert_eq!(
                matcher
                    .find_all_with_report(&img, &opts)
                    .unwrap_err()
                    .kind(),
                kind
            );
        }
    }
}

/// 準備・探索・後処理の各段階が、それぞれ中断を確かめる。
#[test]
fn every_stage_checks_for_a_stop() {
    use crate::engine::{self, Job, Mode, Route};
    use crate::select::{Cand, nms};
    use miwake_core::{Cancel, ErrorKind};

    let cancel = Cancel::new();
    cancel.cancel();
    let stop = Stop {
        cancel: Some(&cancel),
        deadline: None,
    };
    let late = Stop {
        cancel: None,
        deadline: Some(std::time::Instant::now()),
    };
    let mut rng = Rng(8);
    let img = make_u8(&mut rng, 70, 50, Layout::Rgba, Kind::Smooth);
    let t = cut(&img, Rect::new(9, 7, 20, 16), &mut rng, 0);
    let hole = Image::from_fn_u8(20, 16, Layout::Gray, |x, y, _| ((x + y) % 7 != 0) as u8).unwrap();

    // 準備 (マスクの作り方とサンプルの型のすべて)
    let base8 = make_u8(&mut rng, 30, 20, Layout::Rgb, Kind::Smooth);
    let t8 = cut(&base8, Rect::new(4, 3, 9, 8), &mut rng, 0);
    let (img16, t16) = (to_u16(&base8, &mut rng), to_u16(&t8, &mut rng));
    let (img32, t32) = (to_f32(&base8), to_f32(&t8));
    for (i, tt, masks) in [
        (
            &img,
            &t,
            vec![
                MaskMode::Alpha,
                MaskMode::Off,
                MaskMode::Image(hole.clone()),
            ],
        ),
        (&img16, &t16, vec![MaskMode::Off]),
        (&img32, &t32, vec![MaskMode::Off]),
    ] {
        for mask in &masks {
            for (s, kind) in [(stop, ErrorKind::Cancelled), (late, ErrorKind::TimeLimit)] {
                let e = Prepared::new(i, tt, mask, Metric::Zncc, 0.0, s)
                    .err()
                    .expect("prepare");
                assert_eq!(e.kind(), kind);
            }
        }
    }

    // 探索 (経路と取り出し方のすべて)
    let prep = prepared(&img, &t, &MaskMode::Alpha, Metric::Zncc, 0.0);
    let plan = BlockPlan::new(&prep, 4);
    for route in [Route::Reference, Route::Direct, Route::Pruned] {
        for mode in [
            Mode::Best,
            Mode::All {
                keep: None,
                record: true,
            },
            Mode::Map,
        ] {
            if route == Route::Pruned && mode == Mode::Map {
                continue;
            }
            for (s, kind) in [(stop, ErrorKind::Cancelled), (late, ErrorKind::TimeLimit)] {
                let job = Job {
                    budget: None,
                    map_edges: None,
                    img: &img,
                    prep: &prep,
                    metric: Metric::Zncc,
                    thr_key: (mode != Mode::Map).then_some(0.5),
                    mode,
                    route,
                    plan: (route == Route::Pruned).then_some(&plan),
                    kernels: Kernels::select(),
                    stop: s,
                    tpl: 0,
                    lead: None,
                };
                let e = engine::run(&job, false).err().expect("search");
                assert_eq!(e.kind(), kind, "{route:?} {mode:?}");
            }
        }
    }

    // 後処理
    let cands = vec![Cand {
        key: 1.0,
        score: 1.0,
        tie: select::Tie::ZERO,
        x: 0,
        y: 0,
        tpl: 0,
    }];
    let e = nms(cands, &[(20, 16)], 0.3, None, stop).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Cancelled);
}

/// 1 行を何度かに分けて評価しても、列の途中で窓の和を次の行に進めず、端数の列まで
/// 同じスコアを返す。完全一致を 2 行目の最後の列に置く。
#[test]
fn checking_within_a_row_preserves_results() {
    let mut rng = Rng(286);
    let bytes = make_u8(&mut rng, 196, 129, Layout::Gray, Kind::Noise);
    let words = to_u16(&bytes, &mut rng);
    let floats = to_f32(&bytes);
    let rect = Rect::new(68, 1, 128, 128);
    for (img, metric) in [
        (&bytes, Metric::Zncc),
        (&words, Metric::Zncc),
        (&floats, Metric::Zncc),
        (&bytes, Metric::Pixel),
        (&bytes, Metric::PixelRms),
    ] {
        let template = img.crop(rect).unwrap();
        let base = MatchOptions {
            metric,
            path: Path::Direct,
            threshold: Threshold::Value(0.99),
            ..MatchOptions::default()
        };
        let timed = MatchOptions {
            deadline: Some(Duration::from_secs(60)),
            ..base.clone()
        };
        let best = find(img, &template, &base).unwrap().unwrap();
        assert_eq!((best.x, best.y), (68, 1));
        assert_eq!(find(img, &template, &timed).unwrap(), Some(best));
        assert_eq!(
            find_all(img, &template, &timed).unwrap(),
            find_all(img, &template, &base).unwrap()
        );
        assert_eq!(
            score_map(img, &template, &timed).unwrap().to_packed_vec(),
            score_map(img, &template, &base).unwrap().to_packed_vec()
        );
    }
}

/// 1 行しかない探索で、最初の窓を評価したときに中止を求める。時計の速さに依存せず、
/// 同じ行の中で中止を確かめることと、次の確認までの仕事量を検査する。
#[test]
fn cancel_during_a_single_tile_row() {
    use crate::engine::{self, Job, Mode, Route};
    use miwake_core::{Cancel, ErrorKind};
    use std::sync::LazyLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CANCEL: LazyLock<Cancel> = LazyLock::new(Cancel::new);
    static WINDOWS: AtomicUsize = AtomicUsize::new(0);
    let image = Image::from_fn_u8(288, 256, Layout::Gray, |_, _, _| 0).unwrap();
    let tpl = image.crop(Rect::new(0, 0, 256, 256)).unwrap();
    let prep = prepared(&image, &tpl, &MaskMode::Off, Metric::Sad, 0.0);
    let mut kernels = Kernels::select();
    kernels.sad_win = |_, _| {
        WINDOWS.fetch_add(1, Ordering::Relaxed);
        CANCEL.cancel();
        Some(0)
    };
    let job = Job {
        budget: None,
        map_edges: None,
        img: &image,
        prep: &prep,
        metric: Metric::Sad,
        thr_key: None,
        mode: Mode::Map,
        route: Route::Direct,
        plan: None,
        kernels,
        stop: Stop {
            cancel: Some(&CANCEL),
            deadline: None,
        },
        tpl: 0,
        lead: None,
    };
    let result = engine::run(&job, false);
    assert!((1..=16).contains(&WINDOWS.load(Ordering::Relaxed)));
    assert_eq!(result.err().unwrap().kind(), ErrorKind::Cancelled);
}

/// 探索の途中で別のスレッドから中止しても、成功を返すなら止めなかったときと同じ結果になる
/// (途中までの結果を成功として返さない)。止まったときは [`ErrorKind::Cancelled`]。
#[test]
fn a_cancel_during_the_search_never_gives_a_partial_result() {
    use miwake_core::{Cancel, ErrorKind};
    use std::time::Duration;

    let mut rng = Rng(12);
    let img = make_u8(&mut rng, 420, 300, Layout::Rgb, Kind::Smooth);
    let t = cut(&img, Rect::new(100, 80, 24, 20), &mut rng, 0);
    let base = MatchOptions {
        threshold: Threshold::Value(0.3),
        max_overlap: 0.9,
        ..MatchOptions::default()
    };
    let want_all = hits(&find_all(&img, &t, &base).unwrap());
    let want_best = find(&img, &t, &base).unwrap();
    let want_map = score_map(&img, &t, &base).unwrap();
    for delay in [0u64, 20, 100, 400, 1500, 6000] {
        let cancel = Cancel::new();
        let o = MatchOptions {
            cancel: Some(cancel.clone()),
            ..base.clone()
        };
        let (all, best, map) = std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_micros(delay));
                cancel.cancel();
            });
            (
                find_all(&img, &t, &o),
                find(&img, &t, &o),
                score_map(&img, &t, &o),
            )
        });
        let cancelled = |e: miwake_core::Error| assert_eq!(e.kind(), ErrorKind::Cancelled);
        match all {
            Ok(v) => assert_eq!(hits(&v), want_all, "{delay}"),
            Err(e) => cancelled(e),
        }
        match best {
            Ok(v) => assert_eq!(v, want_best, "{delay}"),
            Err(e) => cancelled(e),
        }
        match map {
            Ok(v) => assert!(v.same_pixels(&want_map), "{delay}"),
            Err(e) => cancelled(e),
        }
    }
}

#[test]
fn pixel_best_reports_simd_only_when_evaluating_a_window() {
    let img = Image::from_fn_u8(64, 64, Layout::Gray, |_, _, _| 0).unwrap();
    let tpl = img.crop(Rect::new(8, 8, 8, 8)).unwrap();
    // 先頭の行と両端が一致し、窓の差を計算する途中で打ち切る。
    let mismatch =
        Image::from_fn_u8(8, 8, Layout::Gray, |x, y, _| u8::from((x, y) == (4, 4))).unwrap();
    for metric in [Metric::Pixel, Metric::PixelRms] {
        let options = MatchOptions {
            metric,
            threshold: Threshold::Value(1.5),
            ..Default::default()
        };
        let best = find_with_report(&img, &tpl, &options).unwrap().1;
        let all = find_all_with_report(&img, &tpl, &options).unwrap().1;
        for report in [best, all] {
            assert_eq!((report.evaluated, report.simd), (0, None), "{metric:?}");
        }

        let exact = MatchOptions {
            threshold: Threshold::Value(1.0),
            ..options
        };
        for (image, evaluated) in [(&mismatch, 0), (&tpl, 1)] {
            let report = find_with_report(image, &tpl, &exact).unwrap().1;
            assert_eq!(report.evaluated, evaluated, "{metric:?}");
            assert_eq!(report.simd, Some(SimdLevel::Scalar), "{metric:?}");
        }
    }
}

#[test]
fn pruning_skips_positions() {
    // 滑らかな画像と、はっきりした一致: 上界で大半の位置を捨てられる
    let mut rng = Rng(10);
    let img = make_u8(&mut rng, 200, 150, Layout::Gray, Kind::Flat);
    let t = cut(&img, Rect::new(120, 90, 32, 32), &mut rng, 0);
    let (m, rep) = find_with_report(&img, &t, &MatchOptions::default()).unwrap();
    let m = m.unwrap();
    assert_eq!((m.x, m.y), (120, 90));
    assert_eq!(rep.path, Path::Pruned);
    assert!(rep.evaluated < rep.positions, "{rep:?}");
}

#[test]
fn report_counts_each_position_once() {
    let mut rng = Rng(18);
    let img = make_u8(&mut rng, 80, 64, Layout::Gray, Kind::Noise);
    let t = make_u8(&mut rng, 16, 16, Layout::Gray, Kind::Noise);
    for (metric, path) in [
        (Metric::Sad, Path::Direct),
        (Metric::Pixel, Path::Direct),
        (Metric::Zncc, Path::Pruned),
    ] {
        let opts = MatchOptions {
            metric,
            path,
            threshold: Threshold::Off,
            ..MatchOptions::default()
        };
        let (best, rep) = find_with_report(&img, &t, &opts).unwrap();
        let reference = find(
            &img,
            &t,
            &MatchOptions {
                path: Path::Reference,
                ..opts
            },
        )
        .unwrap();
        assert_eq!(best, reference);
        assert_eq!(rep.positions, 65 * 49);
        assert_eq!(
            rep.bounded,
            if path == Path::Pruned {
                rep.positions
            } else {
                0
            }
        );
        assert_eq!(rep.evaluated + rep.pruned, rep.positions, "{rep:?}");
        if path == Path::Direct {
            assert!(rep.pruned > 0, "{rep:?}");
        }
    }
}

#[test]
fn reported_simd_tracks_exact_calls_including_early_exits() {
    let mut rng = Rng(63);
    let img = make_u8(&mut rng, 36, 33, Layout::Gray, Kind::Noise);
    let t = make_u8(&mut rng, 16, 16, Layout::Gray, Kind::Noise);
    let report = |i: &Image, t: &Image, metric, path, threshold| {
        let r = find_all_with_report(
            i,
            t,
            &MatchOptions {
                metric,
                path,
                threshold,
                ..Default::default()
            },
        )
        .unwrap()
        .1;
        assert_eq!(r.evaluated + r.pruned, r.positions);
        assert!(r.bounded <= r.positions);
        r
    };
    let scalar = Some(SimdLevel::Scalar);
    let selected = Some(Kernels::select().level);
    assert_eq!(
        report(&img, &t, Metric::Zncc, Path::Reference, Threshold::Off).simd,
        scalar
    );
    assert_eq!(
        report(&img, &t, Metric::Zncc, Path::Direct, Threshold::Off).simd,
        selected
    );
    assert_eq!(
        report(
            &to_u16(&img, &mut rng),
            &to_u16(&t, &mut rng),
            Metric::Zncc,
            Path::Direct,
            Threshold::Off
        )
        .simd,
        scalar
    );
    assert_eq!(
        report(
            &to_f32(&img),
            &to_f32(&t),
            Metric::Zncc,
            Path::Direct,
            Threshold::Off
        )
        .simd,
        selected
    );
    let small = img.crop(Rect::new(0, 0, 2, 2)).unwrap();
    assert_eq!(
        report(&img, &small, Metric::Pixel, Path::Direct, Threshold::Off).simd,
        scalar
    );
    let early = report(&img, &t, Metric::Sad, Path::Direct, Threshold::Value(0.0));
    assert_eq!(early.evaluated, 0);
    assert_eq!(early.simd, selected);
    let bounded = report(&img, &t, Metric::Zncc, Path::Pruned, Threshold::Value(1.0));
    assert_eq!(bounded.bounded, bounded.positions);
    assert_eq!(bounded.evaluated, 0);
    assert_eq!(bounded.simd, None);
}

#[test]
fn matcher_reports_each_template_in_registration_order() {
    let mut rng = Rng(6363);
    let img = make_u8(&mut rng, 64, 64, Layout::Gray, Kind::Noise);
    let small = img.crop(Rect::new(4, 6, 3, 3)).unwrap();
    let large = img.crop(Rect::new(9, 12, 40, 40)).unwrap();
    let opts = MatchOptions {
        metric: Metric::Zncc,
        threshold: Threshold::Value(0.95),
        limit: Some(1),
        ..Default::default()
    };
    for (templates, paths) in [
        ([small.clone(), large.clone()], [Path::Direct, Path::Pruned]),
        ([large.clone(), small.clone()], [Path::Pruned, Path::Direct]),
    ] {
        let matcher = Matcher::new(templates).unwrap();
        let (best, a) = matcher.find_with_report(&img, &opts).unwrap();
        let (all, b) = matcher.find_all_with_report(&img, &opts).unwrap();
        assert_eq!(matcher.find(&img, &opts).unwrap(), best);
        assert_eq!(matcher.find_all(&img, &opts).unwrap(), all);
        for r in [a, b] {
            assert_eq!(r.per_template.len(), 2);
            for (t, path) in r.per_template.iter().zip(paths) {
                assert_eq!(t.path, path);
                assert_eq!(t.block.is_some(), path == Path::Pruned);
                assert!(t.simd.is_some());
            }
            let [x, y] = r.per_template.as_slice() else {
                unreachable!()
            };
            assert_eq!(
                (r.positions, r.pruned, r.bounded, r.evaluated, r.candidates),
                (
                    x.positions + y.positions,
                    x.pruned + y.pruned,
                    x.bounded + y.bounded,
                    x.evaluated + y.evaluated,
                    x.candidates + y.candidates
                )
            );
            assert_eq!(r.evaluated + r.pruned, r.positions);
            assert!(r.bounded <= r.positions);
            assert!(r.elapsed >= x.elapsed + y.elapsed);
        }
    }
}
