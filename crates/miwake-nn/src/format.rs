//! MWK v2 のコンテナ。ヘッダ、セクションのディレクトリ、CRC、境界をそろえた重みを検証する。

use std::collections::HashSet;
use std::fmt;

use miwake_core::{Error, Result};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// ファイルの先頭の 4 バイト。
pub(crate) const MAGIC: [u8; 4] = *b"MWK\0";
/// ヘッダの長さ。
pub(crate) const HEADER_LEN: usize = 64;
/// payload とテンソルの境界。
pub(crate) const ALIGN: u64 = 64;
/// この読み手が読める形式の major 版。
pub const FORMAT_MAJOR: u32 = 2;
/// この読み手が知っている形式の minor 版。これより新しい minor も読む (追加は無視できる情報だけ)。
pub const FORMAT_MINOR: u32 = 0;

/// meta の長さの上限。
pub(crate) const MAX_META_LEN: u64 = 64 << 20;
/// payload の長さの上限。
pub(crate) const MAX_DATA_LEN: u64 = 4 << 30;
/// ファイルの長さの上限 (ヘッダ、meta、埋め草、payload の上限の和)。
pub(crate) const MAX_FILE_LEN: u64 = HEADER_LEN as u64
    + MAX_META_LEN
    + MAX_SECTIONS as u64 * (ENTRY_LEN as u64 + ALIGN)
    + MAX_DATA_LEN;

/// 版の判定に使う先頭の長さ (magic、major、minor)。この配置は全 major で変えない。
const VERSION_PREFIX_LEN: usize = 12;
/// ディレクトリの 1 項目の長さ。
const ENTRY_LEN: usize = 40;
/// セクションの数の上限。
const MAX_SECTIONS: usize = 64;
/// ヘッダの CRC の位置 (CRC を計算するときは、この 4 バイトを 0 とする)。
const HEADER_CRC_AT: usize = 48;
/// ディレクトリの CRC の位置 (ヘッダの中)。
const DIRECTORY_CRC_AT: usize = 52;

/// セクションの種類と、ディレクトリの項目のフラグ。
mod section {
    /// グラフ。中身は meta の最上位の項目になる。
    pub(super) const GRAPH: u32 = 1;
    pub(super) const TENSORS: u32 = 2;
    pub(super) const RECOGNITION: u32 = 3;
    pub(super) const GOLDEN: u32 = 4;
    pub(super) const PROVENANCE: u32 = 5;
    /// 重み (payload)。最後のセクション。
    pub(super) const WEIGHTS: u32 = 6;
    /// 読み手が種類を知らなければ拒むセクションの印 (フラグ)。
    pub(super) const REQUIRED: u32 = 1;
}

/// meta の 1 つの項目になる JSON のセクション (種類と項目の名前)。
const JSON_SECTIONS: [(u32, &str); 4] = [
    (section::TENSORS, "tensors"),
    (section::RECOGNITION, "recognition"),
    (section::GOLDEN, "golden"),
    (section::PROVENANCE, "provenance"),
];

/// 検証済みの区間。
pub(crate) struct Container<'a> {
    pub major: u32,
    pub minor: u32,
    pub meta: serde_json::Value,
    pub data: &'a [u8],
}

/// `value` を `ALIGN` の倍数に切り上げる。あふれたら `None`。
pub(crate) fn align_up(value: u64) -> Option<u64> {
    value.checked_add(ALIGN - 1).map(|v| v / ALIGN * ALIGN)
}

/// CRC-32 (IEEE 802.3、zlib の `crc32` と同じ)。
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut v = [0u8; 8];
    v.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(v)
}

/// ファイル全体を検証し、meta と payload の区間を返す。
///
/// ヘッダとディレクトリの CRC を照合してから、各セクションの範囲、埋め草、CRC を検査する。
/// 版をヘッダの CRC より先に見るのは、将来の major でヘッダの配置が変わっても「版が違う」と報告するため。
pub(crate) fn parse(file: &[u8]) -> Result<Container<'_>> {
    if file.len() >= MAGIC.len() && file[..MAGIC.len()] != MAGIC {
        return Err(Error::unsupported(
            "not a .mwk model: the magic bytes do not match",
        ));
    }
    if file.len() < VERSION_PREFIX_LEN {
        return Err(Error::decode(format!(
            "truncated .mwk model: {} bytes is shorter than the version prefix",
            file.len()
        )));
    }
    let major = u32_at(file, 4);
    let minor = u32_at(file, 8);
    if major != FORMAT_MAJOR {
        return Err(Error::unsupported(format!(
            "model format version {major}.{minor} is not supported; this engine requires MWK v{FORMAT_MAJOR}. Install miwake-ocr-ja.mwk from the same release as the engine"
        )));
    }
    parse_v2(file, minor)
}

fn decode_json(bytes: &[u8]) -> Result<serde_json::Value> {
    check_unique_keys(bytes)?;
    serde_json::from_slice(bytes).map_err(|e| Error::decode(format!("invalid metadata: {e}")))
}

/// v2 のヘッダのうち、ディレクトリを読むのに使う値。
struct Header {
    /// セクションの数。
    count: usize,
    directory_crc: u32,
}

/// ディレクトリの 1 項目。
struct Entry {
    kind: u32,
    flags: u32,
    /// ファイルの先頭からの位置。
    offset: u64,
    length: u64,
    crc: u32,
}

/// v2 のヘッダを検証する。CRC を照合してから、配置、フラグの順に確かめる。
fn parse_header(file: &[u8]) -> Result<Header> {
    let head = file
        .get(..HEADER_LEN)
        .ok_or_else(|| Error::decode("truncated v2 header"))?;
    let mut checked = [0; HEADER_LEN];
    checked.copy_from_slice(head);
    checked[HEADER_CRC_AT..HEADER_CRC_AT + 4].fill(0);
    if crc32(&checked) != u32_at(head, HEADER_CRC_AT) {
        return Err(Error::decode("header checksum mismatch"));
    }
    // ヘッダの長さ (12)、ファイルの長さ (16)、ディレクトリの位置 (24、ヘッダの直後)、
    // セクションの数 (32)、ディレクトリの項目の長さ (36)
    let count = u32_at(head, 32) as usize;
    if u32_at(head, 12) != HEADER_LEN as u32
        || u64_at(head, 16) != file.len() as u64
        || u64_at(head, 24) != HEADER_LEN as u64
        || !(1..=MAX_SECTIONS).contains(&count)
        || u32_at(head, 36) != ENTRY_LEN as u32
    {
        return Err(Error::decode("invalid v2 file length or directory"));
    }
    // フラグ (40) と予約 (56)
    if u64_at(head, 40) != 0 || u64_at(head, 56) != 0 {
        return Err(Error::unsupported("unsupported v2 header flags"));
    }
    Ok(Header {
        count,
        directory_crc: u32_at(head, DIRECTORY_CRC_AT),
    })
}

/// ディレクトリの 1 項目を読む。フラグは [`section::REQUIRED`] だけ、格納の長さ (24) は
/// 長さと同じ (圧縮しない)、予約 (36) は 0 であること。
fn parse_entry(bytes: &[u8; ENTRY_LEN]) -> Result<Entry> {
    let entry = Entry {
        kind: u32_at(bytes, 0),
        flags: u32_at(bytes, 4),
        offset: u64_at(bytes, 8),
        length: u64_at(bytes, 16),
        crc: u32_at(bytes, 32),
    };
    if entry.flags & !section::REQUIRED != 0
        || u64_at(bytes, 24) != entry.length
        || u32_at(bytes, 36) != 0
    {
        return Err(Error::decode("duplicate or invalid section"));
    }
    Ok(entry)
}

fn parse_v2(file: &[u8], minor: u32) -> Result<Container<'_>> {
    let header = parse_header(file)?;
    let mut end = HEADER_LEN + header.count * ENTRY_LEN;
    let toc = file
        .get(HEADER_LEN..end)
        .ok_or_else(|| Error::decode("truncated section directory"))?;
    if crc32(toc) != header.directory_crc {
        return Err(Error::decode("directory checksum mismatch"));
    }
    let mut seen = HashSet::new();
    let mut root = serde_json::Map::new();
    let mut data = None;
    let mut metadata_bytes = 0;
    for (index, bytes) in toc.as_chunks::<ENTRY_LEN>().0.iter().enumerate() {
        let entry = parse_entry(bytes)?;
        if !seen.insert(entry.kind) {
            return Err(Error::decode("duplicate or invalid section"));
        }
        // 種類を知らないセクションも、範囲、埋め草、CRC を確かめる
        let stop = entry
            .offset
            .checked_add(entry.length)
            .filter(|&n| n <= file.len() as u64);
        if align_up(end as u64) != Some(entry.offset) || stop.is_none() {
            return Err(Error::decode("invalid section bounds"));
        }
        if file[end..entry.offset as usize].iter().any(|&x| x != 0) {
            return Err(Error::decode("invalid section padding"));
        }
        end = stop.unwrap() as usize;
        let body = &file[entry.offset as usize..end];
        if entry.kind != section::WEIGHTS {
            metadata_bytes += entry.length;
            if metadata_bytes > MAX_META_LEN {
                return Err(Error::LimitExceeded("metadata exceeds size limit".into()));
            }
        } else if entry.length > MAX_DATA_LEN {
            return Err(Error::LimitExceeded("weights exceed size limit".into()));
        }
        if crc32(body) != entry.crc {
            return Err(Error::decode("section checksum mismatch"));
        }
        match entry.kind {
            section::GRAPH => {
                let serde_json::Value::Object(graph) = decode_json(body)? else {
                    return Err(Error::decode("invalid graph section"));
                };
                if JSON_SECTIONS
                    .iter()
                    .any(|&(_, key)| graph.contains_key(key))
                {
                    return Err(Error::decode("misplaced graph field"));
                }
                root.extend(graph);
            }
            section::WEIGHTS => {
                if index + 1 != header.count || end != file.len() {
                    return Err(Error::decode("weights must be last"));
                }
                data = Some(body);
            }
            kind => match JSON_SECTIONS.iter().find(|&&(k, _)| k == kind) {
                Some(&(_, key)) => {
                    root.insert(key.into(), decode_json(body)?);
                }
                None if entry.flags & section::REQUIRED != 0 => {
                    return Err(Error::unsupported("unsupported required section"));
                }
                None => {}
            },
        }
    }
    if !seen.contains(&section::GRAPH) || !seen.contains(&section::TENSORS) || end != file.len() {
        return Err(Error::decode("missing section or trailing bytes"));
    }
    Ok(Container {
        major: FORMAT_MAJOR,
        minor,
        meta: serde_json::Value::Object(root),
        data: data.ok_or_else(|| Error::decode("missing weights"))?,
    })
}

/// JSON のどの階層にも重複したキーがないことを確かめる。
///
/// serde_json は構造体に読み込まない部分 (無視するキー) の重複を見逃し、`Value` では後の値を採る。
/// 読み手ごとに違う値を採る余地を残さないように、型に読み込む前に全体を一度だけ歩く。
pub(crate) fn check_unique_keys(json: &[u8]) -> Result<()> {
    serde_json::from_slice::<UniqueKeys>(json)
        .map(|_| ())
        .map_err(|e| Error::decode(format!("invalid metadata: {e}")))
}

struct UniqueKeys;

impl<'de> Deserialize<'de> for UniqueKeys {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        d.deserialize_any(UniqueKeysVisitor)
    }
}

struct UniqueKeysVisitor;

impl<'de> Visitor<'de> for UniqueKeysVisitor {
    type Value = UniqueKeys;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> std::result::Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_i64<E>(self, _: i64) -> std::result::Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_u64<E>(self, _: u64) -> std::result::Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_f64<E>(self, _: f64) -> std::result::Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_str<E>(self, _: &str) -> std::result::Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_unit<E>(self) -> std::result::Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<UniqueKeys, A::Error> {
        while seq.next_element::<UniqueKeys>()?.is_some() {}
        Ok(UniqueKeys)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<UniqueKeys, A::Error> {
        let mut keys = HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(de::Error::custom(format!("duplicate key {key:?}")));
            }
            map.next_value::<UniqueKeys>()?;
        }
        Ok(UniqueKeys)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        // CRC-32/ISO-HDLC の検査値 (zlib.crc32 と同じ)
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn duplicate_keys_are_rejected_at_any_depth() {
        assert!(check_unique_keys(br#"{"a": 1, "b": [ {"c": 1, "d": 2} ]}"#).is_ok());
        for bad in [
            &br#"{"a": 1, "a": 2}"#[..],
            br#"{"a": {"b": 1, "b": 1}}"#,
            br#"[{"x": [], "x": []}]"#,
            br#"{"a": "a", "a": 1}"#,
            // エスケープを解いた後のキーで比べる
            br#"{"a": 1, "\u0061": 2}"#,
        ] {
            let err = check_unique_keys(bad).unwrap_err();
            assert!(err.to_string().contains("duplicate key"), "{err}");
        }
    }

    #[test]
    fn align_up_rounds_to_the_next_boundary() {
        assert_eq!(align_up(0), Some(0));
        assert_eq!(align_up(1), Some(64));
        assert_eq!(align_up(64), Some(64));
        assert_eq!(align_up(65), Some(128));
        assert_eq!(align_up(u64::MAX), None);
    }
}
