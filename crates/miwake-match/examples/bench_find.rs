//! 探索の経路ごとの時間を測る簡単な計測。
//!
//! ```text
//! cargo run --release -p miwake-match --example bench_find
//! cargo run --release -p miwake-match --example bench_find -- --matcher
//! ```
//!
//! 1920×1080 の UI 風の合成画像から、切り出したテンプレートを探す。

use std::time::Instant;

use miwake_core::{Image, Layout, PixelFormat, Rect, SampleType};
use miwake_match::{
    MatchOptions, Matcher, Path, Threshold, find, find_all_with_report, find_with_report,
};

fn synth(w: u32, h: u32, cpp: usize, seed: u64) -> Image {
    let mut s = seed;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut bytes = vec![0u8; (w * h) as usize * cpp];
    // 背景の帯、ボタン風の矩形、文字風の細かい模様
    for y in 0..h {
        for x in 0..w {
            let band = if (y / 40) % 2 == 0 { 245u8 } else { 232 };
            let i = ((y * w + x) as usize) * cpp;
            for c in 0..cpp {
                bytes[i + c] = band - c as u8 * 3;
            }
        }
    }
    for _ in 0..400 {
        let (bx, by) = (
            (next() % (w as u64 - 120)) as u32,
            (next() % (h as u64 - 40)) as u32,
        );
        let (bw, bh) = (20 + (next() % 100) as u32, 12 + (next() % 28) as u32);
        let col = [
            (next() % 200) as u8,
            (next() % 200) as u8,
            (next() % 200) as u8,
        ];
        for y in by..(by + bh).min(h) {
            for x in bx..(bx + bw).min(w) {
                let i = ((y * w + x) as usize) * cpp;
                let text =
                    (x + y * 3) % 7 < 2 && (x - bx) > 4 && (x - bx) < bw - 4 && (y - by) % 9 < 6;
                for c in 0..cpp.min(3) {
                    bytes[i + c] = if text { 255 - col[c] } else { col[c] };
                }
            }
        }
    }
    let layout = if cpp == 1 { Layout::Gray } else { Layout::Rgb };
    Image::from_packed(w, h, PixelFormat::new(SampleType::U8, layout), &bytes).unwrap()
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--matcher") {
        bench_matcher();
        return;
    }
    for (cpp, tw, th) in [
        (1usize, 64u32, 48u32),
        (3, 64, 48),
        (3, 32, 24),
        (3, 128, 96),
    ] {
        let img = synth(1920, 1080, cpp, 0x5EED);
        let rect = Rect::new(1301, 702, tw, th);
        let t = img.crop(rect).unwrap().copy();
        println!("== {} ch, template {}x{}", cpp, tw, th);
        for path in [Path::Auto, Path::Direct] {
            let opts = MatchOptions {
                path,
                ..MatchOptions::default()
            };
            // 1 回目は温める
            let _ = find_with_report(&img, &t, &opts).unwrap();
            let t0 = Instant::now();
            let (m, rep) = find_with_report(&img, &t, &opts).unwrap();
            let dt = t0.elapsed();
            let m = m.unwrap();
            println!(
                "find     {:>9} {:>8.2} ms  at=({},{}) score={:.4}  evaluated={} / {}  block={:?}  simd={}",
                rep.path.name(),
                dt.as_secs_f64() * 1e3,
                m.x,
                m.y,
                m.score,
                rep.evaluated,
                rep.positions,
                rep.block,
                rep.simd.map_or("none", |level| level.name())
            );
            let opts = MatchOptions {
                threshold: Threshold::Value(0.9),
                ..opts
            };
            let t0 = Instant::now();
            let (ms, rep) = find_all_with_report(&img, &t, &opts).unwrap();
            let dt = t0.elapsed();
            println!(
                "find_all {:>9} {:>8.2} ms  hits={}  evaluated={} / {}  simd={}",
                rep.path.name(),
                dt.as_secs_f64() * 1e3,
                ms.len(),
                rep.evaluated,
                rep.positions,
                rep.simd.map_or("none", |level| level.name())
            );
        }
    }
}

/// 同じ 20 枚を 1 枚ずつ探す時間と、準備済み Matcher で探す時間。画像としきい値は共通。
fn bench_matcher() {
    let image = synth(1920, 1080, 3, 0x5EED);
    let templates: Vec<_> = (0..20)
        .map(|i| {
            image
                .crop(Rect::new(41 + i * 87, 31 + i * 47, 64, 64))
                .unwrap()
                .copy()
        })
        .collect();
    let matcher = Matcher::new(templates.iter().cloned()).unwrap();
    let opts = MatchOptions::default();
    let individual = || {
        let start = Instant::now();
        for template in &templates {
            std::hint::black_box(find(&image, template, &opts).unwrap().unwrap());
        }
        start.elapsed()
    };
    let grouped = || {
        let start = Instant::now();
        std::hint::black_box(matcher.find(&image, &opts).unwrap().unwrap());
        start.elapsed()
    };
    individual();
    grouped();
    println!("round,individual_ms,matcher_ms");
    for i in 0..11 {
        let (a, b) = if i % 2 == 0 {
            (individual(), grouped())
        } else {
            let b = grouped();
            (individual(), b)
        };
        println!(
            "{},{:.3},{:.3}",
            i + 1,
            a.as_secs_f64() * 1000.,
            b.as_secs_f64() * 1000.
        );
    }
}
