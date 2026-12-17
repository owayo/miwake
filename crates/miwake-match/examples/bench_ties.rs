//! 0 でない同点が並ぶ入力での、小さなテンプレートの探索の時間を測る。
//!
//! ```text
//! cargo run --release -p miwake-match --example bench_ties
//! MIWAKE_THREADS=1 cargo run --release -p miwake-match --example bench_ties
//! cargo run --release -p miwake-match --example bench_ties -- pixel_rms
//! ```
//!
//! 引数は指標の名前 (既定は `auto`)。
//!
//! 画像は、平坦な色に 1 階調の雑音を足したもの。`pixel` (小さなテンプレートで `auto` が選ぶ指標) は、
//! 最大の差が同じ位置を差の二乗の平均で比べるので、同点の位置を最後まで計算する。いちばん重くなるのは、
//! ほとんどの位置が同点になる入力で、次の 2 つを測る。
//!
//! - `ties`: 別の雑音で作ったテンプレート。完全に一致する位置が無く、ほとんどの位置で最大の差が 1 になる。
//! - `exact`: 画像の中央から切り出したテンプレート。そこまでの位置は同点で、中央で完全に一致して打ち切る。
//!
//! 比較のために、同点がほとんど無い入力 (一様な乱数の画像から切り出したテンプレート) も `busy` として測る。

use std::time::Instant;

use miwake_core::{Image, Layout, PixelFormat, Rect, SampleType};
use miwake_match::{MatchOptions, Metric, find_with_report};

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// 値が `base` 以上 `base + spread` 未満の、RGB の画像。
fn noise(rng: &mut Rng, w: u32, h: u32, base: u8, spread: u64) -> Image {
    let bytes: Vec<u8> = (0..(w * h * 3) as usize)
        .map(|_| base + rng.below(spread) as u8)
        .collect();
    Image::from_packed(w, h, PixelFormat::new(SampleType::U8, Layout::Rgb), &bytes).unwrap()
}

/// 1 回温めてから `rounds` 回測り、最小の時間 (ミリ秒) と最後の報告を返す。
fn measure(image: &Image, template: &Image, metric: Metric, rounds: usize) -> (f64, String) {
    let opts = MatchOptions {
        metric,
        ..MatchOptions::default()
    };
    let mut best = f64::MAX;
    let mut line = String::new();
    for round in 0..=rounds {
        let start = Instant::now();
        let (hit, report) = find_with_report(image, template, &opts).unwrap();
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        if round == 0 {
            continue;
        }
        best = best.min(elapsed);
        line = match hit {
            Some(m) => format!(
                "at=({},{}) score={:.4} evaluated={}/{}",
                m.x, m.y, m.score, report.evaluated, report.positions
            ),
            None => format!("none evaluated={}/{}", report.evaluated, report.positions),
        };
    }
    (best, line)
}

fn main() {
    let metric = match std::env::args().nth(1) {
        Some(name) => Metric::parse(&name).expect("a metric name"),
        None => Metric::Auto,
    };
    println!("metric {}", metric.name());
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (w, h, rounds) in [(96u32, 96u32, 200usize), (1280, 720, 5)] {
        let flat = noise(&mut rng, w, h, 100, 2);
        let busy = noise(&mut rng, w, h, 0, 256);
        println!("== {w}x{h}");
        for n in [2u32, 4, 8, 16] {
            let middle = Rect::new(w / 2, h / 2, n, n);
            let cases = [
                ("ties", &flat, noise(&mut rng, n, n, 100, 2)),
                ("exact", &flat, flat.crop(middle).unwrap().copy()),
                ("busy", &busy, busy.crop(middle).unwrap().copy()),
            ];
            for (name, image, template) in cases {
                let (ms, line) = measure(image, &template, metric, rounds);
                println!("{n:>2}x{n:<2} {name:5} {ms:>9.4} ms  {line}");
            }
        }
    }
}
