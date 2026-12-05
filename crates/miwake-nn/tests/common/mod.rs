//! 試験の共通の部品。
//!
//! `tests/data/tiny.mwk` は、`tools/model-convert` の試験用の小さな文字認識モデル (ONNX) を変換器で
//! f16 にしたもの。作り直すときは `tools/model-convert` で `MIWAKE_UPDATE_FIXTURE=1` を付けて
//! pytest を実行する。

// 試験のファイルごとに使う部品が違う
#![allow(dead_code)]

use miwake_core::ErrorKind;
use miwake_nn::Model;
use serde_json::Value;

/// 試験用の小さなモデル。入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は `[1, W / 2, 5]`。
pub const TINY: &[u8] = include_bytes!("../data/tiny.mwk");

/// 小さなモデルの演算のノードの数。
pub const TINY_NODES: usize = 35;

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

fn u64_at(file: &[u8], at: usize) -> usize {
    let mut b = [0u8; 8];
    b.copy_from_slice(&file[at..at + 8]);
    u64::from_le_bytes(b) as usize
}

/// ファイルを meta (JSON) と payload に分ける (検証はしない)。
pub fn split(file: &[u8]) -> (Value, Vec<u8>) {
    let meta_len = u64_at(file, 24);
    let data_offset = u64_at(file, 32);
    let meta = serde_json::from_slice(&file[64..64 + meta_len]).expect("the meta is JSON");
    (meta, file[data_offset..].to_vec())
}

/// meta のバイト列と payload に、正しいヘッダと埋め草を付ける (正準配置)。
pub fn frame(meta: &[u8], payload: &[u8]) -> Vec<u8> {
    let data_offset = (64 + meta.len()).div_ceil(64) * 64;
    let mut out = vec![0u8; 64];
    out[..4].copy_from_slice(b"MWK\0");
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out[16..24].copy_from_slice(&64u64.to_le_bytes());
    out[24..32].copy_from_slice(&(meta.len() as u64).to_le_bytes());
    out[32..40].copy_from_slice(&(data_offset as u64).to_le_bytes());
    out[40..48].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    out[48..52].copy_from_slice(&crc32(meta).to_le_bytes());
    out[52..56].copy_from_slice(&crc32(payload).to_le_bytes());
    let header_crc = crc32(&out);
    out[12..16].copy_from_slice(&header_crc.to_le_bytes());
    out.extend_from_slice(meta);
    out.resize(data_offset, 0);
    out.extend_from_slice(payload);
    out
}

/// 小さなモデルの meta を書き換えたファイル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let (mut meta, payload) = split(TINY);
    edit(&mut meta);
    frame(
        &serde_json::to_vec(&meta).expect("the meta serializes"),
        &payload,
    )
}

/// 小さなモデルの meta の JSON の文字列を書き換えたファイル (重複したキーなど、`Value` で作れないもの)。
pub fn tiny_with_text(edit: impl FnOnce(String) -> String) -> Vec<u8> {
    let (meta, payload) = split(TINY);
    let text = edit(serde_json::to_string(&meta).expect("the meta serializes"));
    frame(text.as_bytes(), &payload)
}

/// ヘッダの `at` からの欄を書き換え、ヘッダの CRC を計算し直す。
pub fn patch_header(file: &[u8], at: usize, bytes: &[u8]) -> Vec<u8> {
    let mut out = file.to_vec();
    out[at..at + bytes.len()].copy_from_slice(bytes);
    out[12..16].fill(0);
    let header_crc = crc32(&out[..64]);
    out[12..16].copy_from_slice(&header_crc.to_le_bytes());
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
pub fn input(shape: &[usize], seed: u32) -> miwake_nn::Tensor {
    let mut state = seed | 1;
    let data = (0..shape.iter().product::<usize>())
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect();
    miwake_nn::Tensor::new(shape.to_vec(), data).expect("the shape matches")
}
