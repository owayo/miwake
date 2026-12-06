//! 試験の共通の部品。
//!
//! `tests/data/tiny.mwk` は、`tools/model-convert` の試験用の小さな文字認識モデル (ONNX) を変換器で
//! f16 にしたもの。作り直すときは `tools/model-convert` で `MIWAKE_UPDATE_FIXTURE=1` を付けて
//! pytest を実行する。

// 試験のファイルごとに使う部品が違う
#![allow(dead_code)]

use miwake_core::{ErrorKind, Execution, Parallelism};
use miwake_nn::{Model, Path, RunOptions, Tensor};
use serde_json::Value;

/// 試験用の小さなモデル。入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は `[1, W / 2, 5]`。
pub const TINY: &[u8] = include_bytes!("../data/tiny.mwk");

/// 小さなモデルの演算のノードの数。
pub const TINY_NODES: usize = 35;

pub mod container;

/// 小さなモデルの meta を書き換えたファイル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    container::edit_meta(TINY, edit)
}

/// ヘッダの `at` からの欄を書き換え、ヘッダの CRC を計算し直す。
pub fn patch_header(file: &[u8], at: usize, bytes: &[u8]) -> Vec<u8> {
    let mut out = file.to_vec();
    out[at..at + bytes.len()].copy_from_slice(bytes);
    out[48..52].fill(0);
    let header_crc = crc32fast::hash(&out[..64]);
    out[48..52].copy_from_slice(&header_crc.to_le_bytes());
    out
}

/// 読み込みが失敗することを確かめ、エラーの種類と文を返す。
#[track_caller]
pub fn load_error(bytes: &[u8]) -> (ErrorKind, String) {
    match Model::from_bytes(bytes) {
        Ok(_) => panic!("the model was accepted"),
        Err(e) => (e.kind(), e.to_string()),
    }
}

/// 試験の入力。`[-1, 1)` の決まった値 (xorshift)。
pub fn input(shape: &[usize], seed: u32) -> Tensor {
    let mut state = seed | 1;
    let data = (0..shape.iter().product::<usize>())
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect();
    Tensor::new(shape.to_vec(), data).expect("the shape matches")
}

/// 経路と並列の指定だけを既定から変えた、実行の設定。
pub fn options(path: Path, parallelism: Parallelism) -> RunOptions {
    RunOptions {
        path,
        execution: Execution {
            parallelism,
            ..Execution::default()
        },
    }
}

/// 全要素のビット列。
pub fn bits(t: &Tensor) -> Vec<u32> {
    t.data().iter().map(|v| v.to_bits()).collect()
}
