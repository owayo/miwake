//! 本物の文字認識モデルの試験。モデルはリポジトリに含めないので、既定では実行しない。
//!
//! ```text
//! MIWAKE_MODEL_DIR=<miwake-ocr-ja.mwk のあるディレクトリ> cargo test --release -p miwake-nn \
//!     --test real_model -- --ignored
//! ```
//!
//! 配布する日本語 OCR モデルの認識設定と数値出力を検証する。

mod common;

use std::time::Instant;

use common::{bits, container, options};
use miwake_core::Parallelism;
use miwake_nn::{Model, Path, RunOptions, Tensor, Workspace};

fn load() -> Option<Model> {
    let Some(dir) = std::env::var_os("MIWAKE_MODEL_DIR") else {
        eprintln!("MIWAKE_MODEL_DIR is not set; skipping");
        return None;
    };
    let path = std::path::Path::new(&dir).join("miwake-ocr-ja.mwk");
    let started = Instant::now();
    let model = Model::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    eprintln!("loaded in {:?}", started.elapsed());
    Some(model)
}

#[test]
#[ignore = "needs MIWAKE_MODEL_DIR with miwake-ocr-ja.mwk"]
fn the_recognition_model_matches_its_golden_records() {
    let Some(model) = load() else { return };
    for parallelism in [Parallelism::Auto, Parallelism::Serial] {
        let started = Instant::now();
        let report = model
            .verify_golden(&options(Path::Auto, parallelism))
            .unwrap();
        eprintln!("{parallelism:?}: golden in {:?}", started.elapsed());
        assert!(report.passed(), "{parallelism:?}: {:?}", report.messages);
        assert!(report.records >= 1);
    }

    let rec = model.meta().recognition().unwrap();
    assert_eq!(rec.input.shape(320), [1, 3, 48, 320]);
    let classes = &rec.classes;
    assert_eq!(classes.blank(), 0);
    assert_eq!(classes.label(0), None);
    assert_eq!(classes.len(), 18710);
    assert_eq!(classes.label(1), Some("!"));
    assert_eq!(classes.label(2731), Some("入"));
    assert_eq!(classes.label(classes.len() - 1), Some(" "));
}

#[test]
#[ignore = "needs MIWAKE_MODEL_DIR with miwake-ocr-ja.mwk"]
fn every_path_gives_the_same_bits_in_parallel_and_serial_on_the_recognition_model() {
    let Some(model) = load() else { return };
    let rec = model.meta().recognition().unwrap();
    let shape = rec.input.shape(104);
    // 文字のない行 (中央が少し明るい横縞)
    let data = (0..shape.iter().product::<usize>())
        .map(|i| {
            let y = i / 104 % 48;
            if (20..28).contains(&y) { 0.5 } else { -1.0 }
        })
        .collect();
    let x = Tensor::new(shape.to_vec(), data).unwrap();
    let run = |path, parallelism| bits(&model.run(&x, &options(path, parallelism)).unwrap());
    let want = run(Path::Reference, Parallelism::Serial);
    for (path, parallelism) in [
        (Path::Auto, Parallelism::Auto),
        (Path::Auto, Parallelism::Serial),
        (Path::Reference, Parallelism::Auto),
    ] {
        assert!(run(path, parallelism) == want, "{path:?}, {parallelism:?}");
    }
}

#[test]
#[ignore = "needs MIWAKE_MODEL_DIR with miwake-ocr-ja.mwk"]
fn release_weights_match_expanded_weights_bit_for_bit() {
    let Some(dir) = std::env::var_os("MIWAKE_MODEL_DIR") else {
        return;
    };
    let file = std::fs::read(std::path::Path::new(&dir).join("miwake-ocr-ja.mwk")).unwrap();
    let (mut meta, weights) = container::split(&file);
    let new = Model::from_bytes(file).unwrap();
    let mut expanded = Vec::new();
    for tensor in meta["tensors"].as_array_mut().unwrap() {
        let offset = tensor["offset"].as_u64().unwrap() as usize;
        let len = tensor["length"].as_u64().unwrap() as usize;
        let data = &weights[offset..offset + len];
        let start = expanded.len().next_multiple_of(64);
        expanded.resize(start, 0u8);
        if tensor["dtype"] == "f16" {
            for &value in data.as_chunks::<2>().0 {
                expanded.extend_from_slice(&half::f16::from_le_bytes(value).to_f32().to_le_bytes());
            }
            tensor["dtype"] = "f32".into();
        } else {
            assert_eq!(tensor["dtype"], "f32");
            expanded.extend_from_slice(data);
        }
        tensor["offset"] = start.into();
        tensor["length"] = (expanded.len() - start).into();
    }
    let old = Model::from_bytes(container::frame(meta, expanded)).unwrap();
    for width in [8, 104, 320, 2048] {
        let shape = old.meta().recognition().unwrap().input.shape(width);
        let input = Tensor::new(
            shape.to_vec(),
            (0..shape.iter().product())
                .map(|i: usize| ((i % 197) as f32 - 98.0) / 99.0)
                .collect(),
        )
        .unwrap();
        let a = old.run(&input, &RunOptions::default()).unwrap();
        let b = new.run(&input, &RunOptions::default()).unwrap();
        assert_eq!(a.shape(), b.shape());
        assert!(bits(&a) == bits(&b), "width {width}");
    }
}

#[test]
#[ignore = "needs MIWAKE_MODEL_DIR with miwake-ocr-ja.mwk"]
fn a_reused_workspace_gives_the_same_bits_and_stops_allocating() {
    let Some(model) = load() else { return };
    let rec = model.meta().recognition().unwrap();
    let input = |width: usize| {
        let shape = rec.input.shape(width);
        let data = (0..shape.iter().product())
            .map(|i: usize| ((i % 197) as f32 - 98.0) / 99.0)
            .collect();
        Tensor::new(shape.to_vec(), data).unwrap()
    };
    let options = RunOptions::default();
    let mut workspace = Workspace::new();
    // 幅を変えながら、同じ作業領域で実行する。出力は、作業領域を渡さない実行と同じ
    for width in [320, 104, 2048, 104, 8, 648, 320] {
        let x = input(width);
        let want = bits(&model.run(&x, &options).unwrap());
        let got = model.run_with(&x, &options, &mut workspace).unwrap();
        assert!(bits(&got) == want, "width {width}");
        workspace.recycle(got);
    }
    // 同じ幅を続けて実行し、出力を返していれば、確保した量も抱える量も 2 回目から増えない
    for width in [320, 104, 2048] {
        let x = input(width);
        let mut sizes = Vec::new();
        for _ in 0..4 {
            let out = model.run_with(&x, &options, &mut workspace).unwrap();
            workspace.recycle(out);
            sizes.push((workspace.allocated_bytes(), workspace.retained_bytes()));
        }
        assert!(
            sizes[1..].windows(2).all(|pair| pair[0] == pair[1]),
            "width {width}: {sizes:?}"
        );
    }
}
