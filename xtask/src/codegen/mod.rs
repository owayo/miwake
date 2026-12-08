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

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::spec::{Arg, Build, EnumSpec, Lit, OpSpec, Presence, RustTy, Ty, short_type};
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

/// facade のメソッドの、読みやすい形の引数の列 (リファレンス用。型の道は落とす)。
pub fn signature_args(args: &[&Arg]) -> String {
    args.iter()
        .map(|a| {
            let ty = match a.ty {
                RustTy::Path => "impl AsRef<Path>".to_string(),
                ty => short_type(&facade_ty(ty)),
            };
            format!("{}: {ty}", a.name)
        })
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
