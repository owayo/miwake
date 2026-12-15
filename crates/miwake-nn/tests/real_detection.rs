//! 実モデルの出力全体を直列・並列と基準・高速経路で照合する。

mod common;

use common::{bits, options};
use miwake_core::Parallelism;
use miwake_nn::{Model, Path, RunOptions, Tensor, Workspace};

#[test]
#[ignore = "set MIWAKE_TEST_DETECTOR to a converted DB detector"]
fn detection_maps_are_bit_identical_on_all_execution_paths() {
    let Some(file) = std::env::var_os("MIWAKE_TEST_DETECTOR") else {
        eprintln!("MIWAKE_TEST_DETECTOR is not set; skipping");
        return;
    };
    let model = Model::open(file).unwrap();
    let spec = model.meta().detection().unwrap();
    assert!(spec.height.accepts(1088) && spec.width.accepts(1920));
    miwake_core::parallel::set_threads(4).unwrap();
    for (path, parallelism) in [
        (Path::Auto, Parallelism::Auto),
        (Path::Reference, Parallelism::Serial),
    ] {
        let report = model.verify_golden(&options(path, parallelism)).unwrap();
        assert!(report.passed(), "{:?}", report.messages);
    }
    for (h, w) in [(736, 1280), (1088, 1920)] {
        let shape = vec![1, 3, h, w];
        let mut state = 12345u32;
        let data = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) as f32 / 8388608.0) - 1.0
            })
            .collect();
        let input = Tensor::new(shape, data).unwrap();
        let run = |path, parallelism| {
            let out = model.run(&input, &options(path, parallelism)).unwrap();
            assert_eq!(out.shape(), [1, 1, h, w]);
            bits(&out)
        };
        let expected = run(Path::Reference, Parallelism::Serial);
        for (path, parallelism) in [
            (Path::Auto, Parallelism::Auto),
            (Path::Auto, Parallelism::Serial),
            (Path::Reference, Parallelism::Auto),
        ] {
            assert!(
                run(path, parallelism) == expected,
                "{h}x{w}, {path:?}, {parallelism:?}"
            );
        }
    }
}

#[test]
#[ignore = "set MIWAKE_TEST_DETECTOR to a converted DB detector"]
fn a_reused_workspace_gives_the_same_maps_and_stops_allocating() {
    let Some(file) = std::env::var_os("MIWAKE_TEST_DETECTOR") else {
        eprintln!("MIWAKE_TEST_DETECTOR is not set; skipping");
        return;
    };
    let model = Model::open(file).unwrap();
    let input = |h: usize, w: usize| {
        let shape = vec![1, 3, h, w];
        let data = (0..shape.iter().product())
            .map(|i: usize| ((i % 251) as f32 - 125.0) / 126.0)
            .collect();
        Tensor::new(shape, data).unwrap()
    };
    let options = RunOptions::default();
    let mut workspace = Workspace::new();
    // 大きさを変えながら、同じ作業領域で実行する。出力は、作業領域を渡さない実行と同じ
    for (h, w) in [(320, 480), (736, 1280), (64, 64), (320, 480)] {
        let x = input(h, w);
        let want = bits(&model.run(&x, &options).unwrap());
        let got = model.run_with(&x, &options, &mut workspace).unwrap();
        assert!(bits(&got) == want, "{h}x{w}");
        workspace.recycle(got);
    }
    // 同じ大きさを続けて実行し、出力を返していれば、確保した量も抱える量も 2 回目から増えない
    for (h, w) in [(320, 480), (64, 64), (736, 1280)] {
        let x = input(h, w);
        let mut sizes = Vec::new();
        for _ in 0..4 {
            let out = model.run_with(&x, &options, &mut workspace).unwrap();
            workspace.recycle(out);
            sizes.push((workspace.allocated_bytes(), workspace.retained_bytes()));
        }
        assert!(
            sizes[1..].windows(2).all(|pair| pair[0] == pair[1]),
            "{h}x{w}: {sizes:?}"
        );
    }
}
