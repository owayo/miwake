use super::*;
use crate::engine::Route;
use crate::kernels::Kernels;
use crate::prep::Prepared;
use crate::stop::Stop;
use crate::{
    MaskMode, MatchOptions, Metric, Path, Threshold, find_all_with_report, find_with_report,
    score_map,
};
use miwake_core::{Cancel, ErrorKind, Image, Rect};
use std::time::Instant;

fn noise(w: u32, h: u32, layout: Layout, seed: u64) -> Image {
    let state = std::cell::Cell::new(seed);
    Image::from_fn_u8(w, h, layout, |_, _, _| {
        let mut seed = state.get();
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        state.set(seed);
        seed as u8
    })
    .unwrap()
}

fn make_job<'a>(img: &'a Image, prep: &'a Prepared) -> Job<'a> {
    Job {
        img,
        prep,
        mode: Mode::Best,
        route: Route::Direct,
        metric: Metric::Ccorr,
        thr_key: None,
        plan: None,
        kernels: Kernels::select(),
        tpl: 0,
        lead: None,
        stop: Stop::default(),
        map_edges: None,
        budget: None,
    }
}

#[test]
fn correlation_matches_direct_across_tiles() {
    for layout in [Layout::Gray, Layout::Rgb, Layout::Rgba] {
        let img = noise(178, 168, layout, 17);
        let tpl = noise(19, 17, layout, 123);
        let mask = if layout == Layout::Rgba {
            MaskMode::Image(
                Image::from_fn_u8(19, 17, Layout::Gray, |x, y, _| u8::from((x + y) % 7 != 0))
                    .unwrap(),
            )
        } else {
            MaskMode::Off
        };
        let roi = Rect::new(7, 11, 141, 145);
        let prep = Prepared::new(&img, &tpl, &mask, Metric::Zncc, 0.0, Stop::default()).unwrap();
        let area = img.crop(roi).unwrap();
        let plan = Plan::choose(&make_job(&area, &prep), 123, 129).unwrap();
        assert!(plan.w < 141 && plan.h < 145);
        for metric in Metric::ALL.into_iter().filter(|m| m.is_correlation()) {
            let opts = MatchOptions {
                metric,
                mask: mask.clone(),
                roi: Some(roi),
                threshold: Threshold::Off,
                limit: Some(17),
                max_overlap: 1.0,
                ..MatchOptions::default()
            };
            let direct = MatchOptions {
                path: Path::Direct,
                ..opts.clone()
            };
            let map = score_map(&img, &tpl, &opts).unwrap();
            assert_eq!(
                map.to_packed_vec(),
                score_map(&img, &tpl, &direct).unwrap().to_packed_vec(),
                "{layout:?} {metric:?}"
            );
            let (best, _) = find_with_report(&img, &tpl, &opts).unwrap();
            let (expected, _) = find_with_report(&img, &tpl, &direct).unwrap();
            assert_eq!(best, expected);
            assert_eq!(
                best.unwrap().score.to_bits(),
                expected.unwrap().score.to_bits()
            );
            let (all, report) = find_all_with_report(&img, &tpl, &opts).unwrap();
            let (expected, _) = find_all_with_report(&img, &tpl, &direct).unwrap();
            assert_eq!(all, expected);
            for (a, b) in all.iter().zip(expected) {
                assert_eq!(a.score.to_bits(), b.score.to_bits());
            }
            assert_eq!(report.evaluated, report.positions);
            assert_eq!(report.pruned, 0);
            assert_eq!(report.candidates, report.positions);
        }
    }
}

#[test]
fn maximum_dot_and_ties() {
    let img = Image::from_fn_u8(1280, 720, Layout::Rgb, |_, _, _| 255).unwrap();
    let tpl = img.crop(Rect::new(0, 0, 512, 512)).unwrap();
    let maximum = 512.0 * 512.0 * 3.0 * 255.0 * 255.0;
    // 小さく丸めた位置が 1 つでもあれば候補数が減り、大きく丸めれば先頭の値が変わる。
    let opts = MatchOptions {
        metric: Metric::Ccorr,
        threshold: Threshold::Value(maximum),
        max_overlap: 1.0,
        limit: Some(3),
        ..MatchOptions::default()
    };
    let (matches, report) = find_all_with_report(&img, &tpl, &opts).unwrap();
    assert_eq!(report.path, Path::Direct);
    assert_eq!(report.evaluated, 769 * 209);
    assert_eq!(report.candidates, report.evaluated);
    assert_eq!(matches.len(), 3);
    for (i, m) in matches.iter().enumerate() {
        assert_eq!((m.x, m.y), (i as u32, 0));
        assert_eq!(m.score, maximum);
    }
}

#[test]
fn capped_scratch_and_interrupts() {
    let img = noise(290, 193, Layout::Rgb, 937);
    let tpl = img.crop(Rect::new(0, 0, 64, 64)).unwrap();
    let prep = Prepared::new(
        &img,
        &tpl,
        &MaskMode::Off,
        Metric::Ccorr,
        0.0,
        Stop::default(),
    )
    .unwrap();
    let mut job = make_job(&img, &prep);
    let plan = Plan::choose(&job, 227, 130).unwrap();
    let image = noise(512, 512, Layout::Rgb, 12);
    let big = Prepared::new(
        &image,
        &image,
        &MaskMode::Off,
        Metric::Ccorr,
        0.0,
        Stop::default(),
    )
    .unwrap();
    let large = Plan::choose(&make_job(&image, &big), 3840 - 511, 2160 - 511).unwrap();
    assert_eq!((large.w, large.h), (1024, 1024));
    assert_eq!(large.workers(3), 1);
    for p in [plan, large] {
        let plane = p.w * p.h * 16;
        let workers = p.workers(3);
        assert!(workers > 0);
        assert!(3 * plane + workers * (2 * plane + p.w * size_of::<Block>()) <= MAX_BYTES);
    }
    let cancel = Cancel::new();
    cancel.cancel();
    for (stop, kind) in [
        (
            Stop {
                cancel: Some(&cancel),
                deadline: None,
            },
            ErrorKind::Cancelled,
        ),
        (
            Stop {
                cancel: None,
                deadline: Some(Instant::now()),
            },
            ErrorKind::TimeLimit,
        ),
    ] {
        job.stop = stop;
        assert_eq!(plan.run(&job, 227, 130).err().unwrap().kind(), kind);
        let fft = Fft {
            w: plan.w,
            h: plan.h,
            x: Transform::new(plan.w),
            y: Transform::new(plan.h),
        };
        assert_eq!(
            fft.forward(
                &job,
                0,
                None,
                &mut vec![Block::default(); fft.w],
                &mut fft.plane()
            )
            .unwrap_err()
            .kind(),
            kind
        );
    }
}

#[test]
fn pruning_keeps_exact_hit_and_switches_for_noise() {
    let img = noise(393, 242, Layout::Rgb, 872);
    let tpl = img.crop(Rect::new(211, 29, 48, 48)).unwrap();
    let other = noise(48, 48, Layout::Rgb, 321);
    let opts = MatchOptions {
        metric: Metric::Zncc,
        ..MatchOptions::default()
    };
    let (best, hit) = find_with_report(&img, &tpl, &opts).unwrap();
    assert_eq!(best.unwrap().score, 1.0);
    assert!(hit.evaluated < hit.positions);
    let (miss, report) = find_with_report(&img, &other, &opts).unwrap();
    assert!(miss.is_none());
    assert_eq!(report.path, Path::Pruned);
    assert_eq!(report.bounded, report.positions);
    assert_eq!(report.evaluated, report.positions);
    assert_eq!(report.pruned, 0);
}
