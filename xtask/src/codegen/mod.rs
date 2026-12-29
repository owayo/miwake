//! 生成。宣言から、facade のメソッド、Pipeline の操作、JSON (版 1) の型と JSON Schema、
//! 操作のリファレンスと、宣言の式を確かめる試験用のコード (`args_check.rs`)、コマンドの
//! オプションの表とリファレンス (`cli.rs`)、Python 拡張の転送コードと型スタブ (`python.rs`)
//! を作る。

mod cli;
mod docs;
mod json;
mod python;
mod rust;
mod rust_types;
mod schema;

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::spec::{
    Arg, Bound, Build, EnumSpec, Lit, OpSpec, Param, Presence, Range, RustTy, Ty, short_type,
};
use rust_types::Target;

/// 生成したファイル。
#[derive(Debug)]
pub struct File {
    /// リポジトリの根からの道 (`/` 区切り)。
    pub path: &'static str,
    pub content: String,
}

/// 生成物を置くディレクトリ。ここにある生成物以外のファイルは余分なものとして扱う。
pub const OWNED_DIRS: [&str; 4] = [
    "crates/miwake/src/generated",
    "crates/miwake-cli/src/generated",
    "bindings/python/src/generated",
    "docs/reference",
];

/// 生成物の印 (Rust のコメント)。
const MARK: &str = "`cargo xtask codegen` が生成した。手で書き換えない。";

/// すべてを生成する。
pub fn generate(root: &Path) -> Result<Vec<File>, String> {
    let ops = crate::ops::all();
    let enums = crate::ops::enums();
    crate::validate::check(&ops, &enums)?;
    let cli = cli::Cli::new(&ops, &crate::ops::cli_forms())?;
    let mut files = vec![
        File {
            path: "crates/miwake/src/generated/image_ext.rs",
            content: rustfmt(root, &rust::image_ext(&ops, crate::ops::IMAGE_ALIASES))?,
        },
        File {
            path: "crates/miwake/src/generated/pipeline_op.rs",
            content: rustfmt(root, &rust::pipeline_op(&ops))?,
        },
        File {
            path: "crates/miwake/src/generated/pipeline_wire_v1.rs",
            content: rustfmt(root, &rust::wire_v1(&ops, &enums))?,
        },
        File {
            path: "crates/miwake/src/generated/args_check.rs",
            content: rustfmt(root, &rust::args_check(&ops))?,
        },
        File {
            path: "crates/miwake/src/generated/pipeline_v1.schema.json",
            content: schema::pipeline_v1(&ops, &enums),
        },
        File {
            path: "docs/reference/operations.md",
            content: docs::reference(&ops, &enums, Lang::En),
        },
        File {
            path: "docs/reference/operations.ja.md",
            content: docs::reference(&ops, &enums, Lang::Ja),
        },
        File {
            path: "crates/miwake-cli/src/generated/options.rs",
            content: rustfmt(root, &cli.options_rs())?,
        },
        File {
            path: "docs/reference/cli.md",
            content: cli.reference(Lang::En),
        },
        File {
            path: "docs/reference/cli.ja.md",
            content: cli.reference(Lang::Ja),
        },
    ];
    // Python 拡張は、ほかの生成物を作ってから組み立てる (ほかの生成物でも失敗するなら、そちらを
    // 先に報告する)
    let py = python::Bindings::new(&ops, &enums)?;
    files.extend([
        File {
            path: python::OPS_PATH,
            content: rustfmt(root, &py.ops_rs())?,
        },
        File {
            path: python::STUB_PATH,
            content: py.stub(),
        },
    ]);
    Ok(files)
}

/// 生成した Rust を、`cargo fmt` と同じ版で整える。
fn rustfmt(root: &Path, code: &str) -> Result<String, String> {
    let mut child = Command::new("rustfmt")
        .args(["--edition", "2024", "--emit", "stdout"])
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run rustfmt (run through `mise exec --`?): {e}"))?;
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let input = code.to_string();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let out = child
        .wait_with_output()
        .map_err(|e| format!("rustfmt failed: {e}"))?;
    writer
        .join()
        .expect("the writer thread does not panic")
        .map_err(|e| format!("cannot write to rustfmt: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "rustfmt rejected the generated code:\n{}\n--- code ---\n{code}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    String::from_utf8(out.stdout).map_err(|e| format!("rustfmt wrote non-UTF-8: {e}"))
}

/// リファレンスの言語。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    En,
    Ja,
}

impl Lang {
    /// 言語の文を選ぶ。
    pub fn pick(self, d: crate::spec::Doc) -> &'static str {
        match self {
            Lang::En => d.en,
            Lang::Ja => d.ja,
        }
    }

    /// 英語と日本語の文を選ぶ。
    pub fn text(self, en: &'static str, ja: &'static str) -> &'static str {
        match self {
            Lang::En => en,
            Lang::Ja => ja,
        }
    }
}

/// facade のメソッドの引数の型。
pub fn facade_ty(ty: RustTy) -> String {
    match ty {
        RustTy::Copy(t) => t.to_string(),
        RustTy::CopyRef(t) | RustTy::Ref(t) => format!("&{t}"),
        RustTy::Slice(t) => format!("&[{t}]"),
        RustTy::OptSlice(t) => format!("Option<&[{t}]>"),
        RustTy::Path => "impl AsRef<std::path::Path>".to_string(),
    }
}

/// Pipeline の操作のフィールドの型 (引数を所有する型)。
pub fn field_ty(ty: RustTy) -> String {
    match ty {
        RustTy::Ref(_) | RustTy::Path => unreachable!("checked: not in a pipeline"),
        ty => Target::Declared.owned_ty(ty),
    }
}

/// 戻り値の型。
pub fn ret_ty(op: &OpSpec) -> String {
    if op.returns.fallible {
        format!("miwake_core::Result<{}>", op.returns.rust)
    } else {
        op.returns.rust.to_string()
    }
}

/// 省略した引数の Rust の式 (facade の引数の型)。数の列の既定値は、引数が列 (`&[T]`) なら借用する
/// 列で書く。
pub fn default_expr(arg: &Arg) -> String {
    if let Some(d) = arg.default {
        return d.to_string();
    }
    assert!(matches!(arg.build, Build::Single), "checked");
    let p = &arg.params[0];
    match p.presence {
        Presence::Default(Lit::FloatList(v)) if matches!(arg.ty, RustTy::Slice(_)) => {
            format!("&[{}]", float_list(v))
        }
        Presence::Default(lit) => lit_rust(lit, p.ty),
        Presence::Optional { .. } => "None".to_string(),
        Presence::TriState(t) => t.omitted_rust.to_string(),
        Presence::Required => unreachable!("checked: optional arguments have a default"),
    }
}

/// 既定値の Rust の式 (param の所有する値。数の列は `vec![..]`)。
pub fn lit_rust(lit: Lit, ty: Ty) -> String {
    match (lit, ty) {
        (Lit::Bool(b), _) => b.to_string(),
        (Lit::Int(n), _) => n.to_string(),
        (Lit::Float(f), _) => float(f),
        (Lit::Str(s), Ty::Enum(e)) => format!("{}::{}", e.rust, e.variant(s).rust),
        (Lit::Str(s), Ty::Channels) => format!("miwake_ops::Channels::{}", channels_variant(s)),
        (Lit::Str(s), Ty::Mask) => match s {
            "alpha" => "miwake_match::MaskMode::Alpha".to_string(),
            _ => "miwake_match::MaskMode::Off".to_string(),
        },
        (Lit::FloatList(v), _) => format!("vec![{}]", float_list(v)),
        (Lit::Str(s), _) => unreachable!("checked: string default {s:?}"),
    }
}

/// `channels` の既定値の Rust の値の名前。
pub fn channels_variant(s: &str) -> &'static str {
    match s {
        "color" => "Color",
        "all" => "All",
        "alpha" => "Alpha",
        _ => unreachable!("checked: channels default {s:?}"),
    }
}

/// `f64` の Rust と JSON の表記 (`0.0`、`0.3`)。
pub fn float(f: f64) -> String {
    let s = format!("{f:?}");
    if s.contains(['.', 'e', 'E']) || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

/// `f64` の列の要素を [`float`] で書き、`, ` で区切る (`0.0, 1.0`)。括弧は書く先で付ける。
pub fn float_list(v: &[f64]) -> String {
    v.iter().map(|&f| float(f)).collect::<Vec<_>>().join(", ")
}

/// 既定値の JSON の表記。
pub fn lit_json(lit: Lit) -> String {
    match lit {
        Lit::Bool(b) => b.to_string(),
        Lit::Int(n) => n.to_string(),
        Lit::Float(f) => float(f),
        Lit::Str(s) => format!("\"{s}\""),
        Lit::FloatList(v) => format!("[{}]", float_list(v)),
    }
}

/// 数を、整数ならそのまま、そうでなければ小数で書く (範囲の端)。
pub fn bound_number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// 整数の型と宣言の両方に入る範囲 (両端を含む)。JSON Schema と、Python・CLI の誤りの文で使う。
/// u64 と usize の型の上限は Schema には書かず、誤りの文では実行先の型の上限を使う。
fn int_bounds(ty: Ty, range: Option<Range>) -> Option<(i64, Option<i64>)> {
    let (min, max) = match ty {
        Ty::U8 => (0, Some(i64::from(u8::MAX))),
        Ty::U32 => (0, Some(i64::from(u32::MAX))),
        Ty::U64 | Ty::Usize => (0, None),
        Ty::I32 => (i64::from(i32::MIN), Some(i64::from(i32::MAX))),
        _ => return None,
    };
    let Some(r) = range else {
        return Some((min, max));
    };
    let lo = match r.min {
        Some(Bound::Incl(v)) => min.max(v.ceil() as i64),
        Some(Bound::Excl(v)) => min.max(v.floor() as i64 + 1),
        None => min,
    };
    let hi = match r.max {
        Some(Bound::Incl(v)) => Some(v.floor() as i64),
        Some(Bound::Excl(v)) => Some(v.ceil() as i64 - 1),
        None => None,
    };
    let hi = match (max, hi) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    Some((lo, hi))
}

/// 範囲を宣言した整数の引数だけに渡す、誤りの文のための両端。
fn int_range_rs(p: &Param, type_max: &str) -> Option<String> {
    let (lo, hi) = int_bounds(p.ty, Some(p.range?))?;
    let hi = hi.map_or_else(|| type_max.to_string(), |v| v.to_string());
    Some(format!("({lo}, {hi})"))
}

/// 範囲の説明 (操作のリファレンス、コマンドのリファレンスと `--help`)。
///
/// 両端を含む範囲は、英語では `a to b`、日本語では `a 以上 b 以下` と書く。そのほかは、英語は
/// 不等号を ` and ` でつなぎ、日本語は「以上」「より大きい」「以下」「未満」で書く。日本語で下の端の
/// 後に上の端が続くときは、「より大きく」でつなぐ。
pub fn range_label(r: Range, lang: Lang) -> String {
    let n = bound_number;
    let (low, high) = match lang {
        Lang::En => {
            if let (Some(Bound::Incl(a)), Some(Bound::Incl(b))) = (r.min, r.max) {
                return format!("{} to {}", n(a), n(b));
            }
            let low = r.min.map(|bound| match bound {
                Bound::Incl(a) => format!("≥ {}", n(a)),
                Bound::Excl(a) => format!("> {}", n(a)),
            });
            let high = r.max.map(|bound| match bound {
                Bound::Incl(b) => format!("≤ {}", n(b)),
                Bound::Excl(b) => format!("< {}", n(b)),
            });
            (low, high)
        }
        Lang::Ja => {
            let low = r.min.map(|bound| match bound {
                Bound::Incl(a) => format!("{} 以上", n(a)),
                Bound::Excl(a) if r.max.is_some() => format!("{} より大きく", n(a)),
                Bound::Excl(a) => format!("{} より大きい", n(a)),
            });
            let high = r.max.map(|bound| match bound {
                Bound::Incl(b) => format!("{} 以下", n(b)),
                Bound::Excl(b) => format!("{} 未満", n(b)),
            });
            (low, high)
        }
    };
    let parts: Vec<String> = low.into_iter().chain(high).collect();
    parts.join(lang.text(" and ", " "))
}

/// param の説明 `s` の後ろに、単位と範囲を足す。
pub fn append_unit_and_range(s: &mut String, p: &Param, lang: Lang) {
    if let Some(unit) = p.unit {
        match lang {
            Lang::En => write!(s, " Unit: {}.", unit.label().en).unwrap(),
            Lang::Ja => write!(s, "単位: {}。", unit.label().ja).unwrap(),
        }
    }
    if let Some(range) = p.range {
        match lang {
            Lang::En => write!(s, " Range: {}.", range_label(range, lang)).unwrap(),
            Lang::Ja => write!(s, "範囲: {}。", range_label(range, lang)).unwrap(),
        }
    }
}

/// 操作のリファレンスに載せる facade の引数の型。
fn signature_ty(ty: RustTy) -> String {
    short_type(&facade_ty(ty))
}

/// facade のメソッドの、読みやすい形の引数の列 (リファレンス用。型の道は落とす)。
pub fn signature_args(args: &[&Arg]) -> String {
    args.iter()
        .map(|a| format!("{}: {}", a.name, signature_ty(a.ty)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// 名前で操作を引く。無いときの誤りの文は、引く側 (生成先) が作る。
pub fn op_named<'a>(ops: &[&'a OpSpec], name: &str) -> Option<&'a OpSpec> {
    ops.iter().copied().find(|o| o.name == name)
}

/// 操作の param が列挙 `e` を使うか。列挙を絞り込む側は、`enums` を順に見てこれで選ぶ (並びは
/// 宣言の順のまま)。
pub fn uses_enum(op: &OpSpec, e: &EnumSpec) -> bool {
    op.params()
        .any(|p| matches!(p.ty, Ty::Enum(x) if x.name == e.name))
}

/// 宣言に現れる列挙のうち、Pipeline に載る操作の param が使うもの (並びは `enums` の順)。
pub fn pipeline_enums<'a>(ops: &[&OpSpec], enums: &[&'a EnumSpec]) -> Vec<&'a EnumSpec> {
    enums
        .iter()
        .copied()
        .filter(|e| ops.iter().filter(|o| o.pipeline).any(|o| uses_enum(o, e)))
        .collect()
}

/// 日本語の文を、最初の文とその後に分ける (rustdoc の要約を 1 文にするため)。括弧の中の
/// 句点では分けない。
pub fn split_first_sentence(text: &str) -> (&str, &str) {
    let mut depth = 0usize;
    for (i, c) in text.char_indices() {
        match c {
            '(' | '（' | '「' => depth += 1,
            ')' | '）' | '」' => depth = depth.saturating_sub(1),
            '。' if depth == 0 => {
                let end = i + c.len_utf8();
                return (&text[..end], text[end..].trim_start());
            }
            _ => {}
        }
    }
    (text, "")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::param;
    use crate::spec::{Unit, above, at_least, between, doc};

    #[test]
    fn integer_bounds_include_only_values_in_the_type_and_the_declaration() {
        assert_eq!(
            int_bounds(Ty::U8, between(-1.0, 300.0)),
            Some((0, Some(255)))
        );
        assert_eq!(
            int_bounds(Ty::U32, above(1.0)),
            Some((2, Some(i64::from(u32::MAX))))
        );
        assert_eq!(int_bounds(Ty::I32, between(-2.5, 1.5)), Some((-2, Some(1))));
        let range = Range {
            min: None,
            max: Some(Bound::Excl(5.0)),
        };
        assert_eq!(int_bounds(Ty::Usize, Some(range)), Some((0, Some(4))));
        assert_eq!(int_bounds(Ty::U64, at_least(1.0)), Some((1, None)));
        assert_eq!(int_bounds(Ty::F64, between(0.0, 1.0)), None);
    }

    #[test]
    fn ranges_name_whether_each_end_is_included() {
        use Bound::{Excl, Incl};
        let range = |min, max| Range { min, max };
        // (範囲, 英語, 日本語)
        let cases = [
            (
                range(Some(Incl(2.0)), Some(Incl(256.0))),
                "2 to 256",
                "2 以上 256 以下",
            ),
            (
                range(Some(Incl(-1.0)), Some(Incl(1.0))),
                "-1 to 1",
                "-1 以上 1 以下",
            ),
            (
                range(Some(Excl(0.0)), Some(Incl(1.0))),
                "> 0 and ≤ 1",
                "0 より大きく 1 以下",
            ),
            (
                range(Some(Incl(0.0)), Some(Excl(1.0))),
                "≥ 0 and < 1",
                "0 以上 1 未満",
            ),
            (
                range(Some(Excl(0.0)), Some(Excl(1.0))),
                "> 0 and < 1",
                "0 より大きく 1 未満",
            ),
            (range(Some(Incl(0.0)), None), "≥ 0", "0 以上"),
            (range(Some(Excl(0.0)), None), "> 0", "0 より大きい"),
            (range(None, Some(Incl(1.0))), "≤ 1", "1 以下"),
            (range(None, Some(Excl(0.5))), "< 0.5", "0.5 未満"),
        ];
        for (r, en, ja) in cases {
            assert_eq!(range_label(r, Lang::En), en);
            assert_eq!(range_label(r, Lang::Ja), ja);
        }
        // 宣言が使う 3 つの形 (`at_least`、`above`、`between`)
        let declared = [
            (at_least(1.0), "≥ 1", "1 以上"),
            (above(0.0), "> 0", "0 より大きい"),
            (between(0.0, 9.0), "0 to 9", "0 以上 9 以下"),
        ];
        for (r, en, ja) in declared {
            let r = r.expect("the helpers return a range");
            assert_eq!(range_label(r, Lang::En), en);
            assert_eq!(range_label(r, Lang::Ja), ja);
        }
    }

    #[test]
    fn the_unit_and_the_range_follow_the_description() {
        let described = |p: &Param, lang: Lang| {
            let mut s = lang.pick(p.doc).to_string();
            append_unit_and_range(&mut s, p, lang);
            s
        };
        let plain = param("p", Ty::F64, Presence::Required, doc("P.", "P。"));
        assert_eq!(described(&plain, Lang::En), "P.");
        assert_eq!(described(&plain, Lang::Ja), "P。");
        let both = Param {
            unit: Some(Unit::Pixel),
            range: between(1.0, 100.0),
            ..plain
        };
        assert_eq!(
            described(&both, Lang::En),
            "P. Unit: pixels. Range: 1 to 100."
        );
        assert_eq!(
            described(&both, Lang::Ja),
            "P。単位: 画素。範囲: 1 以上 100 以下。"
        );
        let unit = Param {
            unit: Some(Unit::Second),
            ..plain
        };
        assert_eq!(described(&unit, Lang::En), "P. Unit: seconds.");
        assert_eq!(described(&unit, Lang::Ja), "P。単位: 秒。");
        let range = Param {
            range: above(0.0),
            ..plain
        };
        assert_eq!(described(&range, Lang::En), "P. Range: > 0.");
        assert_eq!(described(&range, Lang::Ja), "P。範囲: 0 より大きい。");
    }
}
