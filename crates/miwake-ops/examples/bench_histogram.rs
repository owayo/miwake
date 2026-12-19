//! ヒストグラムを計測する。画像の用意と初回の呼び出しは計測に含めない。
//! cargo run --locked --profile test -p miwake-ops --example bench_histogram

use std::hint::black_box;
use std::time::Instant;

use miwake_core::{Image, Layout, PixelFormat, SampleType, parallel};
use miwake_ops::stats::histogram;

fn main() {
    parallel::set_threads(1).unwrap();
    println!("sample,width,height,bins,iterations,us_per_call,layout");
    for (sample, w, h, bins, iterations) in [
        (SampleType::U16, 32, 32, 256, 50),
        (SampleType::U16, 256, 256, 257, 20),
        (SampleType::U16, 1920, 1080, 256, 2),
        (SampleType::U16, 256, 256, 65536, 20),
        (SampleType::U16, 256, 256, 65537, 20),
        (SampleType::U8, 256, 256, 256, 50),
        (SampleType::U8, 1920, 1080, 17, 2),
    ] {
        measure(sample, Layout::Rgb, w, h, bins, iterations);
    }
    for layout in [Layout::Gray, Layout::GrayA, Layout::Rgb, Layout::Rgba] {
        for sample in [SampleType::U8, SampleType::U16, SampleType::F32] {
            measure(sample, layout, 512, 256, 256, 10);
        }
    }
}

fn measure(sample: SampleType, layout: Layout, w: u32, h: u32, bins: usize, iterations: u32) {
    // 同じ疑似乱数列で各チャネルを埋める。浮動小数点は 0〜1 に収める。
    let format = PixelFormat::new(sample, layout);
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let len = w as usize * h as usize * format.bytes_per_pixel();
    let bytes: Vec<u8> = if sample == SampleType::F32 {
        (0..len / 4)
            .flat_map(|_| (f32::from(next()) / 255.0).to_ne_bytes())
            .collect()
    } else {
        (0..len).map(|_| next()).collect()
    };
    let img = Image::from_packed(w, h, format, &bytes).unwrap();
    let run = || {
        black_box(histogram(black_box(&img), black_box(bins)).unwrap());
    };
    run();
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..iterations {
            run();
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(iterations);
        println!("{sample:?},{w},{h},{bins},{iterations},{us:.3},{layout:?}");
    }
}
