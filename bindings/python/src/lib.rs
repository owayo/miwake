//! miwake の Python 拡張 (`miwake._miwake`)。利用者は `import miwake` で使う。
//!
//! 操作のメソッドとキーワード引数 (`Image.crop`、`Pipeline.resize`、`miwake.open` など) は、
//! `cargo xtask codegen` が操作の宣言 (`xtask/src/ops/`) から `generated/ops.rs` に生成する。
//! 型スタブ (`python/miwake/_miwake.pyi`) も同じ生成器が作る。ここにあるのは、生成したコードが
//! 使う変換 (`convert`、`buffer`)、計算の実行 (`run`)、例外 (`errors`) と、手で書くクラスの
//! 部分 (`image`、`matching`、`ocr`、`pipeline`、`types`) と、`miwake.compat` の下回り (`compat`)。
//!
//! 計算の間は GIL を離す。`Image` は不変なので、free-threaded のビルドでも複数のスレッドから
//! 同時に使える (`gil_used = false`)。

mod buffer;
mod compat;
mod convert;
mod errors;
mod image;
mod matching;
mod ocr;
#[path = "generated/ops.rs"]
mod ops;
mod pipeline;
mod run;
mod types;

use pyo3::prelude::*;

#[pymodule(gil_used = false)]
fn _miwake(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<image::PyImage>()?;
    m.add_class::<types::PyRect>()?;
    m.add_class::<types::PyMatch>()?;
    m.add_class::<types::PyHistogram>()?;
    m.add_class::<types::PyChannelStats>()?;
    m.add_class::<matching::PyTemplate>()?;
    m.add_class::<matching::PyMatcher>()?;
    m.add_class::<pipeline::PyPipeline>()?;
    m.add_class::<ocr::PyOcrEngine>()?;
    m.add_class::<ocr::PyOcrResult>()?;
    m.add_class::<ocr::PyTextLine>()?;
    m.add_class::<ocr::PyLineRegion>()?;
    errors::register(m)?;
    ops::register(m)?;
    m.add_function(wrap_pyfunction!(ocr::install_models, m)?)?;
    m.add_function(wrap_pyfunction!(image::image_from_state, m)?)?;
    m.add_function(wrap_pyfunction!(compat::match_template, m)?)?;
    m.add_function(wrap_pyfunction!(compat::match_template_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(compat::min_max_loc, m)?)?;
    Ok(())
}
