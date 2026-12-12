//! 整数画像のヒストグラムを計測する。画像の用意と初回の呼び出しは計測に含めない。
//! cargo run --locked --profile test -p miwake-ops --example bench_histogram

use std::hint::black_box;
use std::time::Instant;

use miwake_core::{Image, Layout, PixelFormat, SampleType, parallel};
use miwake_ops::stats::histogram;

fn main() {
    parallel::set_threads(1).unwrap();
    println!("sample,width,height,bins,iterations,us_per_call");
    for (sample, w, h, bins, iterations) in [
        (SampleType::U16, 32, 32, 256, 50),
        (SampleType::U16, 256, 256, 257, 20),
        (SampleType::U16, 1920, 1080, 256, 2),
        (SampleType::U16, 256, 256, 65536, 20),
        (SampleType::U16, 256, 256, 65537, 20),
        (SampleType::U8, 256, 256, 256, 50),
        (SampleType::U8, 1920, 1080, 17, 2),
    ] {
        // 同じ疑似乱数列で RGB の各チャネルを埋める。
        let format = PixelFormat::new(sample, Layout::Rgb);
        let mut seed = 1u32;
        let bytes: Vec<_> = (0..w as usize * h as usize * format.bytes_per_pixel())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect();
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
            println!("{sample:?},{w},{h},{bins},{iterations},{us:.3}");
        }
    }
}
