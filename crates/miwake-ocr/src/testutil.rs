//! 試験の共通の部品。
//!
//! 試験のモデルは miwake-nn の試験用の小さな文字認識モデルと同じ内容。
//! 入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は確率で、クラスは blank・`a`・`あ`・国旗
//! 1 つ・空白。重みは試験用の値なので、読んだ文字列に意味は無い。

use miwake_core::Result;
use miwake_nn::Model;
use serde_json::Value;

fn tiny_bytes() -> Vec<u8> {
    include_bytes!("../tests/data/tiny.mwk").to_vec()
}

/// 試験のモデル。
pub fn tiny_model() -> Model {
    Model::from_bytes(tiny_bytes()).expect("the tiny model loads")
}

/// meta を書き換えた試験のモデル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Result<Model> {
    let (mut meta, payload) = container::split(&tiny_bytes());
    edit(&mut meta);
    Model::from_bytes(container::frame(meta, payload))
}

#[path = "../../miwake-nn/tests/common/container.rs"]
mod container;
