//! 宣言の Rust の型と式を、書く先ごとの表記にする。
//!
//! 宣言 (`xtask/src/ops/`) は、Rust の型や式を facade のクレートの中から見た道で持つ (実装の
//! クレートのものは `miwake_ops::Channels`、facade 自身のものは `crate::OpenOptions`)。facade の
//! クレートに置く生成物はそのまま書ける。Python 拡張とコマンドは同じものを facade (`miwake`) を
//! 通して使うので、道を付け替える。param の値の型と、Rust の引数を所有する型の表はここに 1 つだけ
//! 置き、書く先による違いを [`Target`] で分ける。

use crate::spec::{Param, Presence, RustTy, Ty};

/// 宣言の道の頭 (実装のクレート) と、facade (`miwake`) から見たその頭。先頭の `miwake_core` は、
/// [`Target::Python`] では付け替えない。
static VIA_FACADE: [(&str, &str); 5] = [
    ("miwake_core::", "miwake::"),
    ("miwake_ops::", "miwake::ops::"),
    ("miwake_codec::", "miwake::codec::"),
    ("miwake_match::", "miwake::matching::"),
    ("crate::", "miwake::"),
];

/// 宣言の Rust の型や式を書く先。
#[derive(Clone, Copy)]
pub(super) enum Target {
    /// facade のクレートに置く生成物 (`rust.rs` が作る)。宣言に書かれた道をそのまま出す。
    Declared,
    /// Python 拡張のクレートに置く生成物 (`python.rs` が作る)。facade が出している実装のクレートを
    /// 使い、`miwake_core` は直接の依存をそのまま使う。
    Python,
    /// コマンドのクレートに置く生成物 (`cli.rs` が作る)。実装のクレートの道を、すべて facade の道に
    /// する。
    Cli,
}

impl Target {
    /// 付け替える道の頭。
    fn prefixes(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Target::Declared => &[],
            Target::Python => &VIA_FACADE[1..],
            Target::Cli => &VIA_FACADE,
        }
    }

    /// 宣言の型や式の中の道を、書く先から見た道にする。
    ///
    /// 替えるのは道の頭だけで、道の途中 (`x::miwake_core::Rect`) は替えない。宣言に由来する
    /// 文字列にだけ使う。書く先のクレートの道 (`crate::syntax::setting` など) を含む文字列に使うと、
    /// その `crate::` まで facade の道にしてしまう。
    pub(super) fn path(self, code: &str) -> String {
        let prefixes = self.prefixes();
        let mut out = String::new();
        let mut rest = code;
        'scan: while let Some(c) = rest.chars().next() {
            let boundary = out
                .chars()
                .last()
                .is_none_or(|p| !(p.is_alphanumeric() || p == '_' || p == ':'));
            if boundary {
                for &(from, to) in prefixes {
                    if let Some(r) = rest.strip_prefix(from) {
                        out.push_str(to);
                        rest = r;
                        continue 'scan;
                    }
                }
            }
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
        out
    }

    /// param の値 1 つの型 (省略や null を含まない)。JSON、キーワード引数、設定の値を変換した先の
    /// Rust の型。
    pub(super) fn value_ty(self, ty: Ty) -> String {
        let declared = match ty {
            Ty::Bool => "bool",
            Ty::U8 => "u8",
            Ty::U32 => "u32",
            Ty::U64 => "u64",
            Ty::I32 => "i32",
            Ty::Usize => "usize",
            Ty::F64 => "f64",
            Ty::F64List => "Vec<f64>",
            Ty::Points => "Vec<(f64, f64)>",
            Ty::PixelPoint => "(u64, u64)",
            Ty::Rect => "miwake_core::Rect",
            Ty::Channels => "miwake_ops::Channels",
            Ty::Enum(e) => e.rust,
            Ty::Seconds => "std::time::Duration",
            Ty::Image => "miwake_core::Image",
            Ty::ImageList => "Vec<miwake_core::Image>",
            Ty::Mask => "miwake_match::MaskMode",
            Ty::Path => "std::path::PathBuf",
            // Python 拡張は、バイト列を拡張のクレートの型で受ける。宣言の道ではないので付け替えない
            Ty::Bytes if matches!(self, Target::Python) => {
                return "crate::buffer::Bytes".to_string();
            }
            Ty::Bytes => "Vec<u8>",
            Ty::Palette => "Vec<(String, [u8; 3])>",
            Ty::ColorName => "String",
            Ty::SampleRect => "(i32, i32, i32, i32)",
            Ty::Rgb8 => "[u8; 3]",
        };
        self.path(declared)
    }

    /// param の値の型。省略と null が同じ意味なら `Option`、3 つの状態を持つなら、状態をまとめた
    /// 宣言の型。
    pub(super) fn param_ty(self, p: &Param) -> String {
        match p.presence {
            Presence::Optional { .. } => format!("Option<{}>", self.value_ty(p.ty)),
            Presence::TriState(t) => self.path(t.rust),
            Presence::Required | Presence::Default(_) => self.value_ty(p.ty),
        }
    }

    /// Rust の引数の、所有する値の型。
    pub(super) fn owned_ty(self, ty: RustTy) -> String {
        match ty {
            // `&str` で受ける引数は `String` で持つ。コマンドは宣言の型のまま書く (設定から作る
            // 引数に `&str` のものがまだ無く、書き方を決めていない)
            RustTy::Ref("str") if !matches!(self, Target::Cli) => "String".to_string(),
            RustTy::Copy(t) | RustTy::CopyRef(t) | RustTy::Ref(t) => self.path(t),
            RustTy::Slice(t) => format!("Vec<{}>", self.path(t)),
            RustTy::OptSlice(t) => format!("Option<Vec<{}>>", self.path(t)),
            RustTy::Path => "std::path::PathBuf".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::param;
    use crate::spec::{EnumSpec, TriState, doc};

    const ALL: [Target; 3] = [Target::Declared, Target::Python, Target::Cli];

    static FORMAT: EnumSpec = EnumSpec {
        name: "file_format",
        rust: "miwake_codec::FileFormat",
        wire: "FileFormatV1",
        doc: doc("", ""),
        variants: &[],
    };

    static THRESHOLD: TriState = TriState {
        rust: "miwake_match::Threshold",
        omitted: doc("", ""),
        omitted_rust: "miwake_match::Threshold::Default",
        null: doc("", ""),
        null_rust: "miwake_match::Threshold::Off",
        value_rust: "miwake_match::Threshold::Value({})",
    };

    #[test]
    fn declared_paths_are_written_as_they_are() {
        for code in [
            "crate::OpenOptions::default()",
            "Option<miwake_codec::FileFormat>",
            "miwake_core::Rect",
        ] {
            assert_eq!(Target::Declared.path(code), code);
        }
    }

    #[test]
    fn python_paths_keep_miwake_core() {
        let path = |code| Target::Python.path(code);
        assert_eq!(
            path("miwake_match::MatchOptions { metric, ..miwake_match::MatchOptions::default() }"),
            "miwake::matching::MatchOptions { metric, ..miwake::matching::MatchOptions::default() }"
        );
        assert_eq!(
            path("Option<miwake_codec::FileFormat>"),
            "Option<miwake::codec::FileFormat>"
        );
        assert_eq!(path("miwake_ops::resize::Fit"), "miwake::ops::resize::Fit");
        assert_eq!(
            path("crate::OpenOptions::default()"),
            "miwake::OpenOptions::default()"
        );
        // 直接の依存
        assert_eq!(path("miwake_core::Rect"), "miwake_core::Rect");
        // 道の途中は置き換えない
        assert_eq!(path("x::miwake_ops::Channels"), "x::miwake_ops::Channels");
    }

    #[test]
    fn cli_paths_go_through_the_facade() {
        let path = |code| Target::Cli.path(code);
        assert_eq!(
            path("miwake_match::MatchOptions { metric, ..miwake_match::MatchOptions::default() }"),
            "miwake::matching::MatchOptions { metric, ..miwake::matching::MatchOptions::default() }"
        );
        assert_eq!(
            path("Option<miwake_codec::FileFormat>"),
            "Option<miwake::codec::FileFormat>"
        );
        assert_eq!(path("miwake_core::Rect"), "miwake::Rect");
        assert_eq!(
            path("crate::OpenOptions::default()"),
            "miwake::OpenOptions::default()"
        );
        // 道の途中は置き換えない
        assert_eq!(path("x::miwake_core::Rect"), "x::miwake_core::Rect");
    }

    #[test]
    fn value_types_follow_the_target() {
        let types = |ty| ALL.map(|t| t.value_ty(ty));
        assert_eq!(types(Ty::U32), ["u32", "u32", "u32"]);
        assert_eq!(
            types(Ty::Rect),
            ["miwake_core::Rect", "miwake_core::Rect", "miwake::Rect"]
        );
        assert_eq!(
            types(Ty::Channels),
            [
                "miwake_ops::Channels",
                "miwake::ops::Channels",
                "miwake::ops::Channels"
            ]
        );
        assert_eq!(
            types(Ty::Enum(&FORMAT)),
            [
                "miwake_codec::FileFormat",
                "miwake::codec::FileFormat",
                "miwake::codec::FileFormat"
            ]
        );
        assert_eq!(
            types(Ty::ImageList),
            [
                "Vec<miwake_core::Image>",
                "Vec<miwake_core::Image>",
                "Vec<miwake::Image>"
            ]
        );
        // Python 拡張だけ、拡張のクレートの型で受ける
        assert_eq!(
            types(Ty::Bytes),
            ["Vec<u8>", "crate::buffer::Bytes", "Vec<u8>"]
        );
    }

    #[test]
    fn param_types_add_the_presence() {
        let types = |ty, presence| ALL.map(|t| t.param_ty(&param("p", ty, presence, doc("", ""))));
        let optional = Presence::Optional {
            absent: doc("", ""),
        };
        assert_eq!(
            types(Ty::Mask, Presence::Required),
            [
                "miwake_match::MaskMode",
                "miwake::matching::MaskMode",
                "miwake::matching::MaskMode"
            ]
        );
        assert_eq!(
            types(Ty::Rect, optional),
            [
                "Option<miwake_core::Rect>",
                "Option<miwake_core::Rect>",
                "Option<miwake::Rect>"
            ]
        );
        // 拡張のクレートの道 (`crate::`) は付け替えない
        assert_eq!(
            types(Ty::Bytes, optional),
            [
                "Option<Vec<u8>>",
                "Option<crate::buffer::Bytes>",
                "Option<Vec<u8>>"
            ]
        );
        assert_eq!(
            types(Ty::F64, Presence::TriState(&THRESHOLD)),
            [
                "miwake_match::Threshold",
                "miwake::matching::Threshold",
                "miwake::matching::Threshold"
            ]
        );
    }

    #[test]
    fn owned_types_follow_the_target() {
        let types = |ty| ALL.map(|t| t.owned_ty(ty));
        assert_eq!(
            types(RustTy::Copy("Option<miwake_codec::FileFormat>")),
            [
                "Option<miwake_codec::FileFormat>",
                "Option<miwake::codec::FileFormat>",
                "Option<miwake::codec::FileFormat>"
            ]
        );
        assert_eq!(
            types(RustTy::CopyRef("miwake_ops::tone::Levels")),
            [
                "miwake_ops::tone::Levels",
                "miwake::ops::tone::Levels",
                "miwake::ops::tone::Levels"
            ]
        );
        assert_eq!(
            types(RustTy::Ref("crate::OpenOptions")),
            [
                "crate::OpenOptions",
                "miwake::OpenOptions",
                "miwake::OpenOptions"
            ]
        );
        assert_eq!(
            types(RustTy::Slice("miwake_core::Image")),
            [
                "Vec<miwake_core::Image>",
                "Vec<miwake_core::Image>",
                "Vec<miwake::Image>"
            ]
        );
        assert_eq!(
            types(RustTy::OptSlice("f64")),
            ["Option<Vec<f64>>", "Option<Vec<f64>>", "Option<Vec<f64>>"]
        );
        assert_eq!(
            types(RustTy::Path),
            [
                "std::path::PathBuf",
                "std::path::PathBuf",
                "std::path::PathBuf"
            ]
        );
        // コマンドだけ `String` に読み替えない
        assert_eq!(types(RustTy::Ref("str")), ["String", "String", "str"]);
    }
}
