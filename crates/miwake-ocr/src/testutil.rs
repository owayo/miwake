//! 試験の共通の部品。
//!
//! 試験のモデルは、miwake-nn の試験用の小さな文字認識モデル (`miwake-nn/tests/data/tiny.mwk`)。
//! 同じファイルを読み、写しは持たない (作り直す手順は miwake-nn の `tests/common/mod.rs` にある)。
//! 入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は確率で、クラスは blank・`a`・`あ`・国旗
//! 1 つ・空白。重みは試験用の値なので、読んだ文字列に意味は無い。

use miwake_core::Result;
use miwake_nn::Model;
use serde_json::Value;

const TINY: &[u8] = include_bytes!("../../miwake-nn/tests/data/tiny.mwk");

/// 試験のモデル。
pub fn tiny_model() -> Model {
    Model::from_bytes(TINY).expect("the tiny model loads")
}

/// meta を書き換えた試験のモデル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Result<Model> {
    Model::from_bytes(container::edit_meta(TINY, edit))
}

#[path = "../../miwake-nn/tests/common/container.rs"]
mod container;
