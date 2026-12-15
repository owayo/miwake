//! 本物の文字認識モデルでの試験。モデルはリポジトリに含めないので、既定では実行しない。
//!
//! ```text
//! MIWAKE_MODEL_DIR=<miwake-ocr-ja.mwk のあるディレクトリ> cargo test --release -p miwake-ocr \
//!     --test real_model -- --ignored
//! ```

use std::time::Instant;

use miwake_core::{Execution, Image, Layout, Parallelism};
use miwake_ocr::{
    Charset, DEFAULT_MODEL_FILE, Detection, Engine, LineRegion, Mode, OcrResult, Options,
};

fn load() -> Option<Engine> {
    let Some(dir) = std::env::var_os("MIWAKE_MODEL_DIR") else {
        eprintln!("MIWAKE_MODEL_DIR is not set; skipping");
        return None;
    };
    let path = std::path::Path::new(&dir).join(DEFAULT_MODEL_FILE);
    let started = Instant::now();
    let engine = Engine::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    eprintln!("loaded in {:?}", started.elapsed());
    Some(engine)
}

/// 白地に、太さと間隔の違う縦線と横線を 3 行に並べた画像 (文字ではないが行として検出される)。
fn page() -> Image {
    Image::from_fn_u8(480, 160, Layout::Rgb, |x, y, c| {
        let (row, top) = match y {
            16..48 => (0, 16),
            64..96 => (1, 64),
            112..144 => (2, 112),
            _ => return 255,
        };
        let cell = x / 24;
        let dx = x % 24;
        let dy = y - top;
        let ink = (24..456).contains(&x)
            && match (cell + row) % 3 {
                0 => (8..12).contains(&dx),
                1 => (14..18).contains(&dy) && (3..21).contains(&dx),
                _ => (8..12).contains(&dx) || ((14..18).contains(&dy) && (3..21).contains(&dx)),
            };
        if ink {
            [20, 30, 40][c]
        } else {
            [250, 245, 240][c]
        }
    })
    .unwrap()
}

fn bits(result: &OcrResult) -> Vec<(String, [u32; 4], u32, usize)> {
    result
        .lines
        .iter()
        .map(|l| {
            (
                l.text.clone(),
                [l.bbox.x, l.bbox.y, l.bbox.width, l.bbox.height],
                l.confidence.to_bits(),
                l.ruby.len(),
            )
        })
        .collect()
}

#[test]
#[ignore = "needs MIWAKE_MODEL_DIR with miwake-ocr-ja.mwk"]
fn results_do_not_depend_on_parallelism_or_the_entry_point() {
    let Some(engine) = load() else { return };
    let image = page();
    for mode in [Mode::Auto, Mode::Accurate] {
        for charset in [Charset::Japanese, Charset::Full, Charset::Jis] {
            let options = |parallelism| Options {
                mode,
                charset,
                ruby_separation: true,
                execution: Execution {
                    parallelism,
                    ..Execution::default()
                },
                ..Options::default()
            };
            let started = Instant::now();
            let auto = engine
                .recognize(&image, &options(Parallelism::Auto))
                .unwrap();
            eprintln!(
                "{mode:?} {charset:?}: {:?} {:?}",
                started.elapsed(),
                auto.full_text()
            );
            assert_eq!(auto.lines.len(), 3);
            let serial = engine
                .recognize(&image, &options(Parallelism::Serial))
                .unwrap();
            assert_eq!(bits(&auto), bits(&serial), "{mode:?} {charset:?}");
            // 読んだ行の矩形と向きを渡すと、行を探さずに同じ行を読む
            let regions: Vec<_> = auto.lines.iter().map(LineRegion::from).collect();
            let given = engine
                .recognize_lines(&image, &regions, &options(Parallelism::Auto))
                .unwrap();
            assert_eq!(given.detection, Detection::Given);
            assert_eq!(bits(&given), bits(&auto), "{mode:?} {charset:?}");

            let prep = engine.prepare(&image, &options(Parallelism::Auto)).unwrap();
            assert_eq!(prep.lines.len(), 3);
            for (i, line) in prep.lines.iter().enumerate() {
                assert_eq!(line.inputs[0].shape()[..3], [1, 3, 48]);
                let trace = engine
                    .trace_line(&prep, i, &options(Parallelism::Serial))
                    .unwrap();
                assert_eq!(trace.line, auto.lines[i]);
                assert_eq!(
                    trace.line.confidence.to_bits(),
                    auto.lines[i].confidence.to_bits()
                );
            }
        }
    }
}
