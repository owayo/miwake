//! 実行の試験。経路・並列・スレッドの数によらず同じビット列になり、中断・期限・入力の誤りを返す。

mod common;

use std::time::{Duration, Instant};

use common::{TINY, TINY_NODES, input};
use miwake_core::{Cancel, ErrorKind, Execution, Parallelism};
use miwake_nn::{Model, Path, RunOptions, Tensor};

fn tiny() -> Model {
    Model::from_bytes(TINY).unwrap()
}

fn options(path: Path, parallelism: Parallelism) -> RunOptions {
    RunOptions {
        path,
        execution: Execution {
            parallelism,
            ..Execution::default()
        },
    }
}

fn run(model: &Model, x: &Tensor, path: Path, parallelism: Parallelism) -> Tensor {
    model.run(x, &options(path, parallelism)).unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.data().iter().map(|v| v.to_bits()).collect()
}

const PATHS: [Path; 2] = [Path::Auto, Path::Reference];
const PARALLELISMS: [Parallelism; 2] = [Parallelism::Auto, Parallelism::Serial];

#[test]
fn every_width_gives_the_same_bits_on_every_path_and_any_thread_count() {
    let model = tiny();
    let rec = model.meta().recognition().unwrap();
    let widths: Vec<usize> = (8..=64).step_by(8).collect();
    let mut expected = Vec::new();
    for &w in &widths {
        let x = input(&rec.input.shape(w), w as u32);
        let reference = run(&model, &x, Path::Reference, Parallelism::Serial);
        assert_eq!(reference.shape(), [1, w / 2, 5]);
        // 確率なので、フレームごとの和は 1 に近い
        for frame in reference.data().as_chunks::<5>().0 {
            assert!((frame.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
        expected.push((x, bits(&reference)));
    }
    // スレッドの数は全体の設定なので、この試験の中で変えて元に戻す
    for threads in [1, 2, 3, 0] {
        miwake_core::parallel::set_threads(threads).unwrap();
        for (w, (x, want)) in widths.iter().zip(&expected) {
            for path in PATHS {
                for parallelism in PARALLELISMS {
                    assert_eq!(
                        bits(&run(&model, x, path, parallelism)),
                        *want,
                        "width {w}, {path:?}, {parallelism:?}, {threads} threads"
                    );
                }
            }
        }
    }
}

#[test]
fn serial_and_auto_give_the_same_bits() {
    let model = tiny();
    for (w, seed) in [(8, 3), (40, 11), (64, 29)] {
        let x = input(&[1, 3, 8, w], seed);
        let auto = run(&model, &x, Path::Auto, Parallelism::Auto);
        let serial = run(&model, &x, Path::Auto, Parallelism::Serial);
        assert_eq!(bits(&auto), bits(&serial), "width {w}");
        // 計時つきの実行も同じ
        let (profiled, timings) = model
            .run_profiled(&x, &options(Path::Auto, Parallelism::Serial))
            .unwrap();
        assert_eq!(bits(&profiled), bits(&auto), "width {w}");
        assert_eq!(timings.len(), TINY_NODES);
    }
    // golden の照合も、直列で通る
    for path in PATHS {
        let report = model
            .verify_golden(&options(path, Parallelism::Serial))
            .unwrap();
        assert!(report.passed(), "{path:?}: {:?}", report.messages);
    }
}

#[test]
fn serial_runs_on_a_callers_rayon_pool_give_the_same_bits() {
    let model = tiny();
    let x = input(&[1, 3, 8, 48], 5);
    let want = bits(&run(&model, &x, Path::Reference, Parallelism::Serial));
    // 呼び出し側の Rayon のプールの仕事として実行する (直列は呼び出し側のスレッドで、Auto はそのプールで)
    let outside = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    outside.install(|| {
        for parallelism in PARALLELISMS {
            assert_eq!(
                bits(&run(&model, &x, Path::Auto, parallelism)),
                want,
                "{parallelism:?}"
            );
        }
    });
}

#[test]
fn run_profiled_times_every_node_and_returns_the_same_output() {
    let model = tiny();
    let x = input(&[1, 3, 8, 40], 7);
    let (out, timings) = model.run_profiled(&x, &RunOptions::default()).unwrap();
    assert_eq!(
        bits(&out),
        bits(&run(&model, &x, Path::Auto, Parallelism::Auto))
    );
    assert_eq!(timings.len(), TINY_NODES);
    for (i, t) in timings.iter().enumerate() {
        assert_eq!(t.index, i);
        assert!(!t.op.is_empty());
    }
    assert_eq!(timings[0].op, "conv2d");
    assert_eq!(timings[TINY_NODES - 1].op, "softmax");
}

#[test]
fn a_cancelled_run_stops_with_cancelled() {
    let model = tiny();
    let x = input(&[1, 3, 8, 64], 1);
    let cancel = Cancel::new();
    cancel.cancel();
    for path in PATHS {
        for parallelism in PARALLELISMS {
            let options = RunOptions {
                path,
                execution: Execution {
                    cancel: Some(cancel.clone()),
                    parallelism,
                    ..Execution::default()
                },
            };
            let err = model.run(&x, &options).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Cancelled);
            let err = model.run_profiled(&x, &options).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Cancelled);
            let err = model.verify_golden(&options).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Cancelled);
        }
    }
    // 立てていない合図は何もしない
    let options = RunOptions {
        execution: Execution {
            cancel: Some(Cancel::new()),
            ..Execution::default()
        },
        ..RunOptions::default()
    };
    model.run(&x, &options).unwrap();
}

#[test]
fn a_past_deadline_stops_with_time_limit() {
    let model = tiny();
    let x = input(&[1, 3, 8, 64], 1);
    for parallelism in PARALLELISMS {
        let options = RunOptions {
            execution: Execution {
                deadline: Some(Instant::now()),
                parallelism,
                ..Execution::default()
            },
            ..RunOptions::default()
        };
        assert_eq!(
            model.run(&x, &options).unwrap_err().kind(),
            ErrorKind::TimeLimit
        );
    }
    let options = RunOptions {
        execution: Execution::default()
            .with_timeout(Duration::from_secs(3600))
            .unwrap(),
        ..RunOptions::default()
    };
    model.run(&x, &options).unwrap();
}

#[test]
fn consecutive_runs_share_one_deadline() {
    // 文字の検出と行ごとの認識のように、1 つの Execution を続けて渡す
    let model = tiny();
    let x = input(&[1, 3, 8, 64], 1);
    let options = RunOptions {
        execution: Execution::default()
            .with_timeout(Duration::from_millis(100))
            .unwrap(),
        ..RunOptions::default()
    };
    let deadline = options.execution.deadline.unwrap();
    // 1 回目 (検出): 期限まで実行を続けて、持ち時間を使い切る。最後の実行は期限で止まる
    let mut finished = 0;
    let err = loop {
        match model.run(&x, &options) {
            Ok(_) => finished += 1,
            Err(e) => break e,
        }
    };
    assert_eq!(err.kind(), ErrorKind::TimeLimit, "after {finished} runs");
    assert!(Instant::now() >= deadline);
    // 2 回目 (認識): 新しい持ち時間は始まらず、最初の確認で止まる (どのノードも計算しない)
    for path in PATHS {
        let err = model
            .run_profiled(
                &x,
                &RunOptions {
                    path,
                    ..options.clone()
                },
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::TimeLimit);
    }
    // 期限は Execution に残り、同じ値のまま
    assert_eq!(options.execution.deadline, Some(deadline));
}

#[test]
fn inputs_that_do_not_match_the_declaration_are_invalid_arguments() {
    let model = tiny();
    for shape in [
        &[1, 3, 8][..],
        &[1, 3, 8, 16, 1],
        &[2, 3, 8, 16],
        &[1, 1, 8, 16],
        &[1, 3, 48, 16],
        &[1, 3, 8, 12],
        &[1, 3, 8, 72],
        &[1, 3, 8, 0],
    ] {
        let x = Tensor::new(shape.to_vec(), vec![0.0; shape.iter().product()]).unwrap();
        let err = model.run(&x, &RunOptions::default()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument, "{shape:?}: {err}");
    }
}

#[test]
fn non_finite_inputs_do_not_panic() {
    let model = tiny();
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let x = Tensor::new(vec![1, 3, 8, 16], vec![v; 3 * 8 * 16]).unwrap();
        for path in PATHS {
            for parallelism in PARALLELISMS {
                let out = run(&model, &x, path, parallelism);
                assert_eq!(out.shape(), [1, 8, 5]);
            }
        }
    }
}

#[test]
fn a_model_can_run_from_many_threads_at_once() {
    let model = tiny();
    let x = input(&[1, 3, 8, 48], 3);
    let want = bits(&run(&model, &x, Path::Reference, Parallelism::Serial));
    // 直列の実行と並列の実行を同時に走らせても、互いの結果を変えない
    std::thread::scope(|s| {
        for t in 0..4 {
            let parallelism = PARALLELISMS[t % 2];
            let (model, x, want) = (&model, &x, &want);
            s.spawn(move || {
                for _ in 0..3 {
                    assert_eq!(bits(&run(model, x, Path::Auto, parallelism)), *want);
                }
            });
        }
    });
}
