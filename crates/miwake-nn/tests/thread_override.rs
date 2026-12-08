//! プロセス全体のスレッド数を変更するため、この統合試験は単独で実行する。

mod common;

use common::{TINY, bits, input, options};
use miwake_core::Parallelism;
use miwake_nn::{Model, Path};

#[test]
fn every_width_gives_the_same_bits_on_every_path_and_any_thread_count() {
    let model = Model::from_bytes(TINY).unwrap();
    let rec = model.meta().recognition().unwrap();
    let widths: Vec<usize> = (8..=64).step_by(8).collect();
    let mut expected = Vec::new();
    for &w in &widths {
        let x = input(&rec.input.shape(w), w as u32);
        let reference = model
            .run(&x, &options(Path::Reference, Parallelism::Serial))
            .unwrap();
        assert_eq!(reference.shape(), [1, w / 2, 5]);
        // 確率なので、フレームごとの和は 1 に近い
        for frame in reference.data().as_chunks::<5>().0 {
            assert!((frame.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
        expected.push((x, bits(&reference)));
    }
    // 専用の試験プロセスでスレッド数と既定値のすべてを試す
    for threads in [1, 2, 3, 0] {
        miwake_core::parallel::set_threads(threads).unwrap();
        for (w, (x, want)) in widths.iter().zip(&expected) {
            for path in [Path::Auto, Path::Reference] {
                for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                    assert_eq!(
                        bits(&model.run(x, &options(path, parallelism)).unwrap()),
                        *want,
                        "width {w}, {path:?}, {parallelism:?}, {threads} threads"
                    );
                }
            }
        }
    }
}
