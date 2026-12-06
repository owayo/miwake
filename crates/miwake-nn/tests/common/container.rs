//! 試験用のモデルのファイルを書き換える部品。節の目次を読んで節に分け、正規の配置で組み立て直す。
//!
//! miwake-nn の結合試験が `common` の部品として使うほか、miwake-nn の単体試験 (`testutil`) と
//! miwake-ocr の試験 (`testutil.rs`) が `#[path]` で取り込む。

// 取り込む側ごとに使う部品が違う
#![allow(dead_code)]

use serde_json::Value;

pub fn split_sections(file: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let count = u32::from_le_bytes(file[32..36].try_into().unwrap()) as usize;
    file[64..64 + 40 * count]
        .as_chunks::<40>()
        .0
        .iter()
        .map(|entry| {
            let id = u32::from_le_bytes(entry[..4].try_into().unwrap());
            let offset = u64::from_le_bytes(entry[8..16].try_into().unwrap()) as usize;
            let size = u64::from_le_bytes(entry[16..24].try_into().unwrap()) as usize;
            (id, file[offset..offset + size].to_vec())
        })
        .collect()
}

pub fn build_sections(sections: Vec<(u32, Vec<u8>)>) -> Vec<u8> {
    let count = sections.len();
    let mut out = vec![0; 64 + count * 40];
    out[..4].copy_from_slice(b"MWK\0");
    for (at, n) in [(4, 2u32), (12, 64), (24, 64), (32, count as u32), (36, 40)] {
        out[at..at + 4].copy_from_slice(&n.to_le_bytes());
    }
    for (i, (id, bytes)) in sections.into_iter().enumerate() {
        let offset = out.len().next_multiple_of(64);
        let entry = &mut out[64 + i * 40..][..40];
        entry[..4].copy_from_slice(&id.to_le_bytes());
        entry[4..8].copy_from_slice(&1u32.to_le_bytes());
        entry[8..16].copy_from_slice(&(offset as u64).to_le_bytes());
        for at in [16, 24] {
            entry[at..at + 8].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        }
        entry[32..36].copy_from_slice(&crc32fast::hash(&bytes).to_le_bytes());
        out.resize(offset, 0);
        out.extend(bytes);
    }
    let len = out.len() as u64;
    out[16..24].copy_from_slice(&len.to_le_bytes());
    let dir_crc = crc32fast::hash(&out[64..64 + count * 40]);
    out[52..56].copy_from_slice(&dir_crc.to_le_bytes());
    let crc = crc32fast::hash(&out[..64]);
    out[48..52].copy_from_slice(&crc.to_le_bytes());
    out
}

const FIELDS: [&str; 4] = ["tensors", "recognition", "golden", "provenance"];

pub fn split(file: &[u8]) -> (Value, Vec<u8>) {
    let mut meta = serde_json::Map::new();
    let mut weights = Vec::new();
    for (id, bytes) in split_sections(file) {
        match id {
            1 => meta
                .extend(serde_json::from_slice::<serde_json::Map<String, Value>>(&bytes).unwrap()),
            2..=5 => {
                meta.insert(
                    FIELDS[id as usize - 2].into(),
                    serde_json::from_slice(&bytes).unwrap(),
                );
            }
            6 => weights = bytes,
            _ => unreachable!(),
        }
    }
    (Value::Object(meta), weights)
}

/// `file` の meta (JSON の節をまとめたもの) を `edit` で書き換えたファイル。重みはそのまま。
pub fn edit_meta(file: &[u8], edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let (mut meta, payload) = split(file);
    edit(&mut meta);
    frame(meta, payload)
}

pub fn frame(mut meta: Value, payload: Vec<u8>) -> Vec<u8> {
    let root = meta.as_object_mut().unwrap();
    let mut sections = Vec::new();
    for (i, field) in FIELDS.iter().enumerate() {
        if let Some(value) = root.remove(*field) {
            sections.push((2 + i as u32, serde_json::to_vec(&value).unwrap()));
        }
    }
    sections.insert(0, (1, serde_json::to_vec(root).unwrap()));
    sections.push((6, payload));
    build_sections(sections)
}
