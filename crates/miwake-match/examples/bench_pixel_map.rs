//! マスクなしの 8 ビット画像で、スコアマップ 1 枚を作る時間を測る。
//!
//! `MIWAKE_THREADS=1 cargo run --locked --release -p miwake-match --example bench_pixel_map`

use std::hint::black_box;
use std::time::Instant;

use miwake_core::{Image, Layout, PixelFormat, Rect, SampleType};
use miwake_match::{MatchOptions, Metric, score_map};

fn main() {
    println!("layout,metric,width,height,tw,th,us_per_map");
    for (layout, channels) in [(Layout::Gray, 1), (Layout::Rgb, 3)] {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for (width, height) in [(96, 96), (1280, 720)] {
            let pixels: Vec<_> = (0..width * height * channels)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            let format = PixelFormat::new(SampleType::U8, layout);
            let image = Image::from_packed(width, height, format, &pixels).unwrap();
            for (tw, th) in [(2, 2), (4, 4), (8, 8), (1, 16), (16, 1), (16, 16)] {
                let template = image.crop(Rect::new(3, 7, tw, th)).unwrap().copy();
                for metric in [Metric::Pixel, Metric::PixelRms] {
                    let options = MatchOptions {
                        metric,
                        ..MatchOptions::default()
                    };
                    let run = || {
                        black_box(score_map(&image, &template, &options).unwrap());
                    };
                    run();
                    let rounds = if width == 96 { 40 } else { 2 };
                    let start = Instant::now();
                    for _ in 0..rounds {
                        run();
                    }
                    let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
                    println!(
                        "{layout:?},{},{width},{height},{tw},{th},{us:.2}",
                        metric.name()
                    );
                }
            }
        }
    }
}
