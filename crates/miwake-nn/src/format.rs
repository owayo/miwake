//! `.mwk` の物理形式。64 バイトのヘッダ、JSON の meta、64 バイト境界の payload を切り出して検証する。
//!
//! ```text
//! [0, 64)                       ヘッダ
//! [64, 64 + meta_len)           meta (UTF-8 の JSON)
//! [64 + meta_len, data_offset)  0 の埋め草 (64 バイト未満)
//! [data_offset, + data_len)     payload (テンソルの値)
//! ```
//!
//! 配置は正準形だけを受ける。meta は必ず 64 から始まり、payload は meta の直後の 64 バイト境界から
//! 始まり、ファイルは payload の終端で終わる。どのバイトも CRC で守られるか、0 であることを確かめる。
//! 仕様の全体は `docs/model-format.md` にある。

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
pub const FORMAT_MAJOR: u32 = 1;
/// この読み手が知っている形式の minor 版。これより新しい minor も読む (追加は無視できる情報だけ)。
pub const FORMAT_MINOR: u32 = 0;

/// meta の長さの上限。
pub(crate) const MAX_META_LEN: u64 = 64 << 20;
/// payload の長さの上限。
pub(crate) const MAX_DATA_LEN: u64 = 4 << 30;
/// ファイルの長さの上限 (ヘッダ、meta、埋め草、payload の上限の和)。
pub(crate) const MAX_FILE_LEN: u64 = HEADER_LEN as u64 + MAX_META_LEN + ALIGN + MAX_DATA_LEN;

/// 版の判定に使う先頭の長さ (magic、major、minor)。この配置は全 major で変えない。
const VERSION_PREFIX_LEN: usize = 12;
/// ヘッダの中の CRC 欄の位置。
const HEADER_CRC_AT: usize = 12;
/// 予約領域の位置。
const RESERVED_AT: usize = 56;

/// 検証済みの区間。
pub(crate) struct Container<'a> {
    pub major: u32,
    pub minor: u32,
    pub meta: &'a [u8],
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
/// 検査の順は、版 (先頭 12 バイト) → ヘッダの CRC → 予約領域 → 区間 → 埋め草 → meta と payload の CRC。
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
            "model format version {major}.{minor} is not supported \
             (this reader reads {FORMAT_MAJOR}.x); re-convert the model"
        )));
    }
    if file.len() < HEADER_LEN {
        return Err(Error::decode(format!(
            "truncated .mwk model: {} bytes is shorter than the {HEADER_LEN}-byte header",
            file.len()
        )));
    }
    let head = &file[..HEADER_LEN];
    let mut zeroed = [0u8; HEADER_LEN];
    zeroed.copy_from_slice(head);
    zeroed[HEADER_CRC_AT..HEADER_CRC_AT + 4].fill(0);
    if crc32(&zeroed) != u32_at(head, HEADER_CRC_AT) {
        return Err(Error::decode(
            "header checksum mismatch: the file is corrupt",
        ));
    }
    if head[RESERVED_AT..].iter().any(|&b| b != 0) {
        return Err(Error::decode("reserved header bytes are not zero"));
    }

    let meta_offset = u64_at(head, 16);
    let meta_len = u64_at(head, 24);
    let data_offset = u64_at(head, 32);
    let data_len = u64_at(head, 40);
    let meta_crc = u32_at(head, 48);
    let data_crc = u32_at(head, 52);

    if meta_offset != HEADER_LEN as u64 {
        return Err(Error::decode(format!(
            "metadata must start right after the header at {HEADER_LEN}, not at {meta_offset}"
        )));
    }
    if meta_len == 0 {
        return Err(Error::decode("metadata section is empty"));
    }
    if meta_len > MAX_META_LEN {
        return Err(Error::LimitExceeded(format!(
            "metadata section of {meta_len} bytes exceeds the limit of {MAX_META_LEN} bytes"
        )));
    }
    if data_len > MAX_DATA_LEN {
        return Err(Error::LimitExceeded(format!(
            "tensor payload of {data_len} bytes exceeds the limit of {MAX_DATA_LEN} bytes"
        )));
    }
    // meta_len は上限で抑えたので、ここの加算はあふれない
    let meta_end = HEADER_LEN as u64 + meta_len;
    let expected_data_offset =
        align_up(meta_end).ok_or_else(|| Error::decode("section offsets overflow"))?;
    if data_offset != expected_data_offset {
        return Err(Error::decode(format!(
            "tensor payload must start at {expected_data_offset} (the first {ALIGN}-byte boundary \
             after the metadata), not at {data_offset}"
        )));
    }
    let file_end = data_offset
        .checked_add(data_len)
        .ok_or_else(|| Error::decode("section offsets overflow"))?;
    let actual = file.len() as u64;
    if actual < file_end {
        return Err(Error::decode(format!(
            "truncated .mwk model: the sections need {file_end} bytes but the file has {actual}"
        )));
    }
    if actual > file_end {
        return Err(Error::decode(format!(
            "{} unexpected bytes after the tensor payload",
            actual - file_end
        )));
    }
    // ここまでで、どの区間もファイルの中にあり、usize に収まる
    let meta = &file[HEADER_LEN..meta_end as usize];
    let gap = &file[meta_end as usize..data_offset as usize];
    let data = &file[data_offset as usize..file_end as usize];
    if gap.iter().any(|&b| b != 0) {
        return Err(Error::decode(
            "padding between the metadata and the tensor payload is not zero",
        ));
    }
    if crc32(meta) != meta_crc {
        return Err(Error::decode(
            "metadata checksum mismatch: the file is corrupt",
        ));
    }
    if crc32(data) != data_crc {
        return Err(Error::decode(
            "tensor payload checksum mismatch: the file is corrupt",
        ));
    }
    Ok(Container {
        major,
        minor,
        meta,
        data,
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

/// IEEE 754 の半精度を単精度に広げる。すべてのビット列で正確 (丸めは起きない)。
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        0 if frac == 0 => sign << 31,
        0 => {
            // 非正規化数を正規化し、仮数を動かした分を指数に入れる
            let mut e = 0i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            let exp32 = (127 - 15 + e + 1) as u32;
            (sign << 31) | (exp32 << 23) | ((f & 0x3ff) << 13)
        }
        0x1f => (sign << 31) | (0xff << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(out)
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
    fn f16_all_bit_patterns_match_reference_arithmetic() {
        for bits in 0..=u16::MAX {
            let sign = if bits & 0x8000 == 0 { 1.0f64 } else { -1.0 };
            let exponent = i32::from((bits >> 10) & 0x1f);
            let fraction = f64::from(bits & 0x3ff);
            let expected = match exponent {
                0 => sign * fraction * 2.0f64.powi(-24),
                31 if fraction == 0.0 => sign * f64::INFINITY,
                31 => {
                    assert!(f16_to_f32(bits).is_nan());
                    continue;
                }
                _ => sign * (1.0 + fraction / 1024.0) * 2.0f64.powi(exponent - 15),
            };
            assert_eq!(
                f16_to_f32(bits).to_bits(),
                (expected as f32).to_bits(),
                "{bits:#06x}"
            );
        }
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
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
