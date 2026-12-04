//! 試験の共通の部品。
//!
//! 試験のモデルは miwake-nn の試験用の小さな文字認識モデル (`crates/miwake-nn/tests/data/tiny.mwk`)。
//! 入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は確率で、クラスは blank・`a`・`あ`・国旗
//! 1 つ・空白。重みは試験用の値なので、読んだ文字列に意味は無い。

use miwake_core::Result;
use miwake_nn::Model;
use serde_json::Value;

fn tiny_bytes() -> Vec<u8> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../miwake-nn/tests/data/tiny.mwk"
    );
    std::fs::read(path).expect("the tiny model of miwake-nn is in the repository")
}

/// 試験のモデル。
pub fn tiny_model() -> Model {
    Model::from_bytes(tiny_bytes()).expect("the tiny model loads")
}

/// meta を書き換えた試験のモデル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Result<Model> {
    let file = tiny_bytes();
    let u64_at = |at: usize| u64::from_le_bytes(file[at..at + 8].try_into().unwrap()) as usize;
    let (meta_len, data_offset) = (u64_at(24), u64_at(32));
    let mut meta: Value = serde_json::from_slice(&file[64..64 + meta_len]).unwrap();
    edit(&mut meta);
    Model::from_bytes(frame(
        &serde_json::to_vec(&meta).unwrap(),
        &file[data_offset..],
    ))
}

/// meta と payload に、ヘッダと埋め草を付ける (miwake-nn の試験と同じ配置)。
fn frame(meta: &[u8], payload: &[u8]) -> Vec<u8> {
    let data_offset = (64 + meta.len()).div_ceil(64) * 64;
    let mut out = vec![0u8; 64];
    out[..4].copy_from_slice(b"MWK\0");
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out[16..24].copy_from_slice(&64u64.to_le_bytes());
    out[24..32].copy_from_slice(&(meta.len() as u64).to_le_bytes());
    out[32..40].copy_from_slice(&(data_offset as u64).to_le_bytes());
    out[40..48].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    out[48..52].copy_from_slice(&crc32fast::hash(meta).to_le_bytes());
    out[52..56].copy_from_slice(&crc32fast::hash(payload).to_le_bytes());
    let header = crc32fast::hash(&out);
    out[12..16].copy_from_slice(&header.to_le_bytes());
    out.extend_from_slice(meta);
    out.resize(data_offset, 0);
    out.extend_from_slice(payload);
    out
}
