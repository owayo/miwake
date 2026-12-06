//! 試験の共通の部品。
//!
//! 試験のモデルは、miwake-nn の試験用の小さな文字認識モデル (`miwake-nn/tests/data/tiny.mwk`)。
//! 同じファイルを読み、写しは持たない (作り直す手順は miwake-nn の `tests/common/mod.rs` にある)。
//! 入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は確率で、クラスは blank・`a`・`あ`・国旗
//! 1 つ・空白。重みは試験用の値なので、読んだ文字列に意味は無い。

use miwake_core::Result;
use miwake_nn::Model;
use serde_json::Value;

use crate::Engine;
use crate::classes::Classes;
use crate::plane::Plane;

const TINY: &[u8] = include_bytes!("../../miwake-nn/tests/data/tiny.mwk");

/// 試験のモデル。
pub fn tiny_model() -> Model {
    Model::from_bytes(TINY).expect("the tiny model loads")
}

/// meta を書き換えた試験のモデル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Result<Model> {
    Model::from_bytes(container::edit_meta(TINY, edit))
}

/// 試験のモデルのエンジン。
pub fn tiny_engine() -> Engine {
    Engine::new(tiny_model()).expect("the tiny model is a recognition model")
}

/// 画素 `(x, y)` の値が `f(x, y)` の面。
pub fn plane(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Plane {
    Plane::from_vec(
        w,
        h,
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect(),
    )
}

/// blank (ID 0) と `chars` のクラスの表。
pub fn classes(chars: &[&str]) -> Classes {
    Classes::from_labels(
        std::iter::once(None).chain(chars.iter().map(|c| Some(*c))),
        0,
    )
}

/// フレームごとに、`ids` のクラスを `hi`、ほかを `lo` にした値。
pub fn one_hot(ids: &[usize], class_count: usize, hi: f32, lo: f32) -> Vec<f32> {
    ids.iter()
        .flat_map(|&id| (0..class_count).map(move |c| if c == id { hi } else { lo }))
        .collect()
}

#[path = "../../miwake-nn/tests/common/container.rs"]
mod container;
