//! Pipeline の JSON (版 1)。
//!
//! 操作ごとの型 (`v1::OpV1`) と、実行の操作 ([`Op`]) との変換は `cargo xtask codegen` が
//! 生成する (`generated/pipeline_wire_v1.rs`)。ここには、文書全体の読み書きと、操作に共通の
//! 値の型 (チャネル、矩形) を置く。
//!
//! 読むときは、まず `version` だけを見て版を決め、それから元の文字列を厳密に読み直す
//! (`serde_json::Value` を経由すると、キーの重複が消えてしまう)。serde の構造体は配列の
//! 表現 (`[1, []]`) も受け付けるので、オブジェクトだけを受け付ける読み方 ([`ObjectSeed`]) を
//! 挟む。

#[path = "../../generated/pipeline_wire_v1.rs"]
mod v1;

use std::cell::Cell;
use std::fmt;
use std::marker::PhantomData;

use miwake_core::{Error, Rect, Result};
use miwake_ops::{Channels, NamedChannels};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Unexpected, Visitor};
use serde::ser::{self, SerializeMap, SerializeSeq, Serializer};
use serde::{Deserialize, Serialize};

use super::Op;

/// 読める版。
const VERSION: u64 = 1;

/// JSON (版 1) から操作の列を読む。
pub(crate) fn from_json(text: &str) -> Result<Vec<Op>> {
    check_version(text)?;
    let at = Cell::new(None);
    let mut de = serde_json::Deserializer::from_str(text);
    let parsed = DocSeed { at: &at }
        .deserialize(&mut de)
        .and_then(|ops| de.end().map(|()| ops));
    let ops = parsed.map_err(|e| {
        let err = Error::invalid(e.to_string());
        match at.get() {
            Some(i) => err.with_context(format!("ops[{i}]")),
            None => err,
        }
    })?;
    ops.into_iter()
        .enumerate()
        .map(|(i, op)| {
            let name = op.name();
            op.into_op()
                .map_err(|e| e.with_context(format!("ops[{i}].{name}")))
        })
        .collect()
}

/// 操作の列を JSON (版 1) にする。
pub(crate) fn to_json(ops: &[Op], pretty: bool) -> Result<String> {
    let doc = DocOut {
        ops: ops.iter().map(v1::OpV1::from_op).collect(),
        failed: Cell::new(None),
    };
    let text = if pretty {
        serde_json::to_string_pretty(&doc)
    } else {
        serde_json::to_string(&doc)
    };
    text.map_err(|e| {
        let err = Error::invalid(e.to_string());
        match doc.failed.get() {
            Some(i) => err.with_context(format!("ops[{i}].{}", ops[i].name())),
            None => err,
        }
    })
}

/// `version` だけを見て、読める版かどうかを確かめる。
///
/// 無いか整数でなければ [`Error::InvalidArgument`]、1 以外の整数なら
/// [`Error::UnsupportedFormat`]。JSON として読めなければ [`Error::InvalidArgument`]。
fn check_version(text: &str) -> Result<()> {
    #[derive(Deserialize)]
    struct Probe {
        version: Option<serde_json::Value>,
    }

    let probe: Probe = ObjectSeed(PhantomData)
        .deserialize(&mut serde_json::Deserializer::from_str(text))
        .map_err(|e| Error::invalid(e.to_string()))?;
    let Some(version) = probe.version else {
        return Err(Error::invalid(
            "pipeline JSON needs \"version\" (this build reads version 1)",
        ));
    };
    if version.as_u64() == Some(VERSION) {
        Ok(())
    } else if version.is_u64() || version.is_i64() {
        Err(Error::unsupported(format!(
            "unsupported pipeline version {version} (this build reads version 1)"
        )))
    } else {
        Err(Error::invalid(format!(
            "pipeline \"version\" must be an integer (got {version})"
        )))
    }
}

/// 文書のキー。
#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "lowercase")]
enum DocKey {
    Version,
    Ops,
}

/// 文書 (`{"version": 1, "ops": [...]}`) を読む。読んでいる操作の番号を `at` に残す。
struct DocSeed<'a> {
    at: &'a Cell<Option<usize>>,
}

impl<'de> DeserializeSeed<'de> for DocSeed<'_> {
    type Value = Vec<v1::OpV1>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for DocSeed<'_> {
    type Value = Vec<v1::OpV1>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a pipeline object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut version = false;
        let mut ops = None;
        while let Some(key) = map.next_key::<DocKey>()? {
            match key {
                DocKey::Version => {
                    if version {
                        return Err(de::Error::duplicate_field("version"));
                    }
                    let v: u64 = map.next_value()?;
                    if v != VERSION {
                        return Err(de::Error::invalid_value(
                            Unexpected::Unsigned(v),
                            &"version 1",
                        ));
                    }
                    version = true;
                }
                DocKey::Ops => {
                    if ops.is_some() {
                        return Err(de::Error::duplicate_field("ops"));
                    }
                    ops = Some(map.next_value_seed(OpsSeed { at: self.at })?);
                }
            }
        }
        if !version {
            return Err(de::Error::missing_field("version"));
        }
        ops.ok_or_else(|| de::Error::missing_field("ops"))
    }
}

/// 操作の列を読む。読んでいる操作の番号を `at` に残し、読み終えたら消す。
struct OpsSeed<'a> {
    at: &'a Cell<Option<usize>>,
}

impl<'de> DeserializeSeed<'de> for OpsSeed<'_> {
    type Value = Vec<v1::OpV1>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for OpsSeed<'_> {
    type Value = Vec<v1::OpV1>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a list of operations")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut ops = Vec::new();
        loop {
            self.at.set(Some(ops.len()));
            match seq.next_element_seed(ObjectSeed(PhantomData))? {
                Some(op) => ops.push(op),
                None => break,
            }
        }
        self.at.set(None);
        Ok(ops)
    }
}

/// JSON のオブジェクトだけから `T` を読む (serde の構造体は配列も受け付けるので、それを拒む)。
struct ObjectSeed<T>(PhantomData<T>);

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for ObjectSeed<T> {
    type Value = T;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<T, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectSeed<T> {
    type Value = T;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        T::deserialize(de::value::MapAccessDeserializer::new(map))
    }
}

/// 書き出す文書。書けなかった操作の番号を `failed` に残す。
struct DocOut {
    ops: Vec<v1::OpV1>,
    failed: Cell<Option<usize>>,
}

impl Serialize for DocOut {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(2))?;
        map.serialize_entry("version", &VERSION)?;
        map.serialize_entry("ops", &OpsOut(self))?;
        map.end()
    }
}

struct OpsOut<'a>(&'a DocOut);

impl Serialize for OpsOut<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_seq(Some(self.0.ops.len()))?;
        for (i, op) in self.0.ops.iter().enumerate() {
            seq.serialize_element(op).inspect_err(|_| {
                self.0.failed.set(Some(i));
            })?;
        }
        seq.end()
    }
}

/// 有限の `f64` だけを書く (serde_json は NaN と無限大を null と書いてしまう)。
pub(crate) fn finite<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
    if v.is_finite() {
        s.serialize_f64(*v)
    } else {
        Err(not_finite(*v))
    }
}

/// 有限の `f64` の列だけを書く。
pub(crate) fn finite_list<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
    if let Some(bad) = v.iter().find(|x| !x.is_finite()) {
        return Err(not_finite(*bad));
    }
    v.serialize(s)
}

/// 有限の `(f64, f64)` の列だけを書く。
pub(crate) fn finite_points<S: Serializer>(v: &[(f64, f64)], s: S) -> Result<S::Ok, S::Error> {
    if let Some(bad) = v.iter().flat_map(|&(x, y)| [x, y]).find(|x| !x.is_finite()) {
        return Err(not_finite(bad));
    }
    v.serialize(s)
}

fn not_finite<E: ser::Error>(v: f64) -> E {
    E::custom(format!(
        "{v} cannot be written in JSON (only finite numbers can)"
    ))
}

/// チャネルの指定 (版 1)。
///
/// 文字列は `"color"`、`"all"`、`"alpha"`、`"gray"`、または `r`、`g`、`b`、`a`、`y` の組み合わせ
/// (小文字だけ。`"r"` は並びによらず赤)。予約語を先に解釈するので、`"gray"` は文字の組み
/// 合わせではなくグレーのチャネル。整数はメモリ上のチャネル番号のビットマスク (0〜255。
/// 並びに無いチャネルと 0 は実行のときにエラー)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChannelsV1(pub(crate) Channels);

/// 名前と文字の対応 (書くときの順)。
const LETTERS: [(NamedChannels, char); 5] = [
    (NamedChannels::R, 'r'),
    (NamedChannels::G, 'g'),
    (NamedChannels::B, 'b'),
    (NamedChannels::A, 'a'),
    (NamedChannels::Y, 'y'),
];

impl ChannelsV1 {
    /// 版 1 の文字列を読む。
    fn parse(s: &str) -> Option<Channels> {
        match s {
            "color" => return Some(Channels::Color),
            "all" => return Some(Channels::All),
            "alpha" => return Some(Channels::Alpha),
            "gray" => return Some(Channels::Named(NamedChannels::Y)),
            "" => return None,
            _ => {}
        }
        let mut names = NamedChannels::EMPTY;
        for c in s.chars() {
            names |= LETTERS.iter().find(|&&(_, l)| l == c)?.0;
        }
        Some(Channels::Named(names))
    }
}

impl From<ChannelsV1> for Channels {
    fn from(v: ChannelsV1) -> Channels {
        v.0
    }
}

impl From<Channels> for ChannelsV1 {
    fn from(v: Channels) -> ChannelsV1 {
        ChannelsV1(v)
    }
}

impl Serialize for ChannelsV1 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Channels::Color => s.serialize_str("color"),
            Channels::All => s.serialize_str("all"),
            Channels::Alpha => s.serialize_str("alpha"),
            Channels::Mask(mask) => s.serialize_u8(mask),
            Channels::Named(names) => {
                if names.is_empty() {
                    return Err(ser::Error::custom(
                        "channels that select nothing cannot be written in JSON",
                    ));
                }
                let letters: String = LETTERS
                    .iter()
                    .filter(|&&(n, _)| names.contains(n))
                    .map(|&(_, l)| l)
                    .collect();
                s.serialize_str(&letters)
            }
        }
    }
}

impl<'de> Deserialize<'de> for ChannelsV1 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<ChannelsV1, D::Error> {
        struct ChannelsVisitor;

        impl Visitor<'_> for ChannelsVisitor {
            type Value = ChannelsV1;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "\"color\", \"all\", \"alpha\", \"gray\", letters from r, g, b, a and y, or a \
                     channel bit mask from 0 to 255",
                )
            }

            fn visit_str<E: de::Error>(self, s: &str) -> Result<ChannelsV1, E> {
                ChannelsV1::parse(s)
                    .map(ChannelsV1)
                    .ok_or_else(|| E::invalid_value(Unexpected::Str(s), &self))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<ChannelsV1, E> {
                u8::try_from(v)
                    .map(|mask| ChannelsV1(Channels::Mask(mask)))
                    .map_err(|_| E::invalid_value(Unexpected::Unsigned(v), &self))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<ChannelsV1, E> {
                match u64::try_from(v) {
                    Ok(v) => self.visit_u64(v),
                    Err(_) => Err(E::invalid_value(Unexpected::Signed(v), &self)),
                }
            }
        }

        d.deserialize_any(ChannelsVisitor)
    }
}

/// 矩形 (版 1)。`{"x": .., "y": .., "width": .., "height": ..}` で、配列では書けない。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RectV1(Rect);

/// 矩形のキー。
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RectFields {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl From<RectV1> for Rect {
    fn from(v: RectV1) -> Rect {
        v.0
    }
}

impl From<Rect> for RectV1 {
    fn from(v: Rect) -> RectV1 {
        RectV1(v)
    }
}

impl Serialize for RectV1 {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        RectFields {
            x: self.0.x,
            y: self.0.y,
            width: self.0.width,
            height: self.0.height,
        }
        .serialize(s)
    }
}

impl<'de> Deserialize<'de> for RectV1 {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<RectV1, D::Error> {
        let f: RectFields = ObjectSeed(PhantomData).deserialize(d)?;
        Ok(RectV1(Rect::new(f.x, f.y, f.width, f.height)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples_in_the_reference_are_valid() {
        for example in v1::EXAMPLES {
            let text = format!(r#"{{"version": 1, "ops": [{example}]}}"#);
            let ops = from_json(&text).unwrap_or_else(|e| panic!("{example}: {e}"));
            assert_eq!(ops.len(), 1);
            // 書いて読み直しても同じ
            let again = from_json(&to_json(&ops, false).unwrap()).unwrap();
            assert_eq!(format!("{again:?}"), format!("{ops:?}"));
        }
    }

    #[test]
    fn channels_v1() {
        let read = |s: &str| ChannelsV1::parse(s);
        assert_eq!(read("color"), Some(Channels::Color));
        assert_eq!(read("gray"), Some(Channels::Named(NamedChannels::Y)));
        assert_eq!(
            read("rb"),
            Some(Channels::Named(NamedChannels::R | NamedChannels::B))
        );
        assert_eq!(read("Color"), None);
        assert_eq!(read(" r"), None);
        assert_eq!(read(""), None);
        assert_eq!(read("rx"), None);
        for (channels, text) in [
            (Channels::Color, r#""color""#),
            (Channels::All, r#""all""#),
            (Channels::Alpha, r#""alpha""#),
            (Channels::Mask(5), "5"),
            (Channels::Named(NamedChannels::Y), r#""y""#),
            (
                Channels::Named(NamedChannels::B | NamedChannels::R | NamedChannels::A),
                r#""rba""#,
            ),
        ] {
            let json = serde_json::to_string(&ChannelsV1(channels)).unwrap();
            assert_eq!(json, text);
            let back: ChannelsV1 = serde_json::from_str(&json).unwrap();
            assert_eq!(back.0, channels);
        }
        assert!(serde_json::to_string(&ChannelsV1(Channels::Named(NamedChannels::EMPTY))).is_err());
        assert!(serde_json::from_str::<ChannelsV1>("256").is_err());
        assert!(serde_json::from_str::<ChannelsV1>("-1").is_err());
        assert!(serde_json::from_str::<ChannelsV1>("1.0").is_err());
    }

    #[test]
    fn rect_is_an_object() {
        let r: RectV1 =
            serde_json::from_str(r#"{"x": 1, "y": 2, "width": 3, "height": 4}"#).unwrap();
        assert_eq!(Rect::from(r), Rect::new(1, 2, 3, 4));
        assert!(serde_json::from_str::<RectV1>("[1, 2, 3, 4]").is_err());
        assert!(
            serde_json::from_str::<RectV1>(r#"{"x": 1, "y": 2, "width": 3, "height": 4, "z": 0}"#)
                .is_err()
        );
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            r#"{"x":1,"y":2,"width":3,"height":4}"#
        );
    }
}
