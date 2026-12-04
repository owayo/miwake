//! 経路の同値性の試験。
//!
//! 全位置のスコアを基準実装で計算し、ここで素朴に選んだ結果 (しきい値 → 並べ替え → 素朴な NMS → limit) と、
//! 各経路の `find`・`find_all`・`score_map` の結果が、座標・順序・スコアのビット列まで一致することを確かめる。

use miwake_core::{Image, Layout, PixelFormat, Rect, SampleType, simd};

use crate::bound::{BlockPlan, BoundScratch};
use crate::kernels::Kernels;
use crate::prep::Prepared;
use crate::reference;
use crate::score::{corr_score, key_of};
use crate::window::RowSums;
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

type Hit = (u32, u32, u64, u32);

fn hits(ms: &[Match]) -> Vec<Hit> {
    ms.iter()
        .map(|m| (m.x, m.y, m.score.to_bits(), m.template))
        .collect()
}

/// 基準実装の全スコアから、素朴に選んだ結果。
fn naive(image: &Image, template: &Image, opts: &MatchOptions, best: bool) -> Vec<Hit> {
    let area = match opts.roi {
        Some(r) => image.crop(r).unwrap(),
        None => image.clone(),
    };
    let (ox, oy) = opts.roi.map_or((0, 0), |r| (r.x, r.y));
    let prep = Prepared::new(&area, template, &opts.mask, opts.metric, opts.tolerance).unwrap();
    let scores = reference::score_map(&area, &prep, opts.metric);
    let nx = area.width() as usize - prep.w + 1;
    let thr = opts
        .threshold
        .resolve(opts.metric)
        .unwrap()
        .map(|t| key_of(opts.metric, t));
    let mut c: Vec<(f64, f64, u32, u32)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            (
                key_of(opts.metric, s),
                s,
                (i % nx) as u32 + ox,
                (i / nx) as u32 + oy,
            )
        })
        .filter(|&(k, ..)| thr.is_none_or(|t| k >= t))
        .collect();
    c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.3.cmp(&b.3)).then(a.2.cmp(&b.2)));
    if best {
        return c
            .first()
            .map(|&(_, s, x, y)| (x, y, s.to_bits(), 0))
            .into_iter()
            .collect();
    }
    let (w, h) = (template.width(), template.height());
    let mut kept: Vec<(f64, f64, u32, u32)> = Vec::new();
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
        .map(|&(_, s, x, y)| (x, y, s.to_bits(), 0))
        .collect()
}

/// 基準のスコアの上位から、しきい値の候補を選ぶ。
fn thresholds(image: &Image, template: &Image, opts: &MatchOptions) -> Vec<f64> {
    let area = match opts.roi {
        Some(r) => image.crop(r).unwrap(),
        None => image.clone(),
    };
    let prep = Prepared::new(&area, template, &opts.mask, opts.metric, opts.tolerance).unwrap();
    let mut s = reference::score_map(&area, &prep, opts.metric);
    s.retain(|v| !v.is_nan());
    s.sort_by(|a, b| key_of(opts.metric, *b).total_cmp(&key_of(opts.metric, *a)));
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
    let ths = thresholds(image, template, base);
    let mut threshold_set: Vec<Threshold> = ths.iter().map(|&t| Threshold::Value(t)).collect();
    threshold_set.push(Threshold::Off);
    for th in threshold_set {
        let opts = MatchOptions {
            threshold: th,
            ..base.clone()
        };
        let want_best = naive(image, template, &opts, true);
        let want_all = if th == Threshold::Off {
            None
        } else {
            Some(naive(image, template, &opts, false))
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
                if Prepared::new(&img, &t, &base.mask, metric, 0.0).is_err() {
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
                    if Prepared::new(&img, &t, &base.mask, metric, 0.0).is_err() {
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

/// 全位置で `P ≤ P_hi` を確かめ、上界のキーが `corr_score` と同じビット列になることを確かめる
/// (0・1・255 の画像、いろいろなブロックとマスク、タイルの位置、両方のカーネル)。
#[test]
fn bound_is_an_upper_bound_everywhere() {
    let mut rng = Rng(2024);
    let corr: Vec<Metric> = Metric::ALL
        .into_iter()
        .filter(|m| m.is_correlation())
        .collect();
    let kernel_sets = [Kernels::select(), Kernels::scalar()];
    for case in 0..60 {
        let kind = [Kind::Ternary, Kind::Noise, Kind::Flat][case % 3];
        let layout = [Layout::Gray, Layout::Rgb, Layout::Bgra][case % 3];
        let (w, h) = (20 + rng.below(12) as u32, 16 + rng.below(10) as u32);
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
        let Ok(prep) = Prepared::new(&img, &t, &mask, Metric::Ncc, 0.0) else {
            continue;
        };
        let (nx, ny) = ((w - tw + 1) as usize, (h - th + 1) as usize);
        let tiles = [(0, 0, nx, ny), (nx / 3, ny / 3, nx - nx / 3, ny - ny / 3)];
        for mb in 1..=6usize {
            let plan = BlockPlan::new(&prep, mb);
            for (ki, ks) in kernel_sets.iter().enumerate() {
                let metric = corr[(case + mb + ki) % corr.len()];
                for &(xs, ys, tw, th) in &tiles {
                    let mut sums = RowSums::default();
                    let mut scr = BoundScratch::default();
                    sums.start::<u8>(&img, &prep, xs, ys, tw);
                    plan.start(&img, &prep, &mut scr, xs, ys, tw);
                    for y in ys..ys + th {
                        sums.row::<u8>(&img, &prep, y);
                        plan.row(&img, &prep, metric, &mut scr, y, &sums, ks.taps, ks.keys);
                        for xx in 0..tw {
                            let x = xs + xx;
                            let mut p = 0u64;
                            for ty in 0..prep.h {
                                let row = img.row((y + ty) as u32);
                                for i in 0..prep.row_len() {
                                    p += row[x * prep.cpp + i] as u64
                                        * prep.t8[ty * prep.row_len() + i] as u64;
                                }
                            }
                            let p_hi = scr.work.p_hi[xx];
                            assert!(
                                p as f64 <= p_hi,
                                "case={case} mb={mb} ({x},{y}) p={p} hi={p_hi}"
                            );
                            let (s, q) = sums.at(prep.c(), xx);
                            let want =
                                key_of(metric, corr_score(metric, p_hi as u64, &s, &q, &prep.ts));
                            assert_eq!(
                                scr.work.key[xx].to_bits(),
                                want.to_bits(),
                                "case={case} mb={mb} {metric:?} ({x},{y}) {} vs {want}",
                                scr.work.key[xx]
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn window_sums_match_direct_sums() {
    let mut rng = Rng(31337);
    let img = make_u8(&mut rng, 23, 19, Layout::Rgb, Kind::Noise);
    let t = make_u8(&mut rng, 6, 5, Layout::Rgba, Kind::Noise);
    for mask in [MaskMode::Off, MaskMode::Alpha] {
        let prep = Prepared::new(&img, &t, &mask, Metric::Ncc, 0.0).unwrap();
        let (nx, ny) = (18usize, 15usize);
        // タイルを位置の途中から始める
        let (xs, ys, tw, th) = (3usize, 2usize, nx - 5, ny - 4);
        let mut sums = RowSums::default();
        sums.start::<u8>(&img, &prep, xs, ys, tw);
        for yy in 0..th {
            sums.row::<u8>(&img, &prep, ys + yy);
            for xx in 0..tw {
                let (s, q) = sums.at(3, xx);
                let mut ws = [0u64; 3];
                let mut wq = [0u64; 3];
                for ty in 0..prep.h {
                    for tx in 0..prep.w {
                        if prep.mask[ty * prep.w + tx] == 0 {
                            continue;
                        }
                        for (k, &slot) in prep.act.iter().enumerate() {
                            let v =
                                img.row((ys + yy + ty) as u32)[(xs + xx + tx) * 3 + slot] as u64;
                            ws[k] += v;
                            wq[k] += v * v;
                        }
                    }
                }
                assert_eq!(&s[..3], &ws[..]);
                assert_eq!(&q[..3], &wq[..]);
            }
        }
    }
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

#[test]
fn cancel_and_deadline() {
    let mut rng = Rng(4);
    let img = make_u8(&mut rng, 64, 64, Layout::Gray, Kind::Noise);
    let t = cut(&img, Rect::new(1, 1, 8, 8), &mut rng, 0);
    let cancel = miwake_core::Cancel::new();
    cancel.cancel();
    let e = find(
        &img,
        &t,
        &MatchOptions {
            cancel: Some(cancel),
            ..MatchOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(e.kind(), miwake_core::ErrorKind::Cancelled);
    let e = find(
        &img,
        &t,
        &MatchOptions {
            deadline: Some(std::time::Duration::ZERO),
            ..MatchOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(e.kind(), miwake_core::ErrorKind::TimeLimit);
}

#[test]
fn scalar_kernels_give_the_same_results() {
    let mut rng = Rng(6);
    let img = make_u8(&mut rng, 90, 40, Layout::Rgba, Kind::Smooth);
    let t = cut(&img, Rect::new(30, 12, 20, 15), &mut rng, 4);
    let opts = MatchOptions {
        threshold: Threshold::Value(0.5),
        limit: Some(5),
        ..MatchOptions::default()
    };
    let fast = find_all(&img, &t, &opts).unwrap();
    let prev = simd::set_level(Some(simd::SimdLevel::Scalar)).unwrap();
    let slow = find_all(&img, &t, &opts);
    simd::set_level(None).unwrap();
    let _ = prev;
    assert_eq!(hits(&fast), hits(&slow.unwrap()));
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
