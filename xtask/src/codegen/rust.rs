//! Rust の生成: facade のメソッド (`ImageExt`)、Pipeline の操作 (`Op`)、JSON 版 1 の型 (`OpV1`)、
//! 宣言の式を確かめる試験用のコード (`args_check.rs`)。
//!
//! 出力は rustfmt で整えるので、ここでは字下げを気にしない。

use std::fmt::Write as _;

use super::rust_types::Target;
use super::{
    MARK, default_expr, facade_ty, field_ty, lit_rust, pipeline_enums, ret_ty, split_first_sentence,
};
use crate::spec::{
    Arg, Build, Call, EnumSpec, Facade, IMAGE, Lit, OpSpec, Param, Presence, Receiver, RustTy, Ty,
    Variant, ident, short_type,
};

fn header(out: &mut String) {
    writeln!(out, "// {MARK}").unwrap();
    writeln!(out, "// 元は xtask/src/ops/ の操作の宣言。").unwrap();
    out.push('\n');
}

/// 段落を doc コメントにする。空の段落は飛ばす。
fn doc_block(out: &mut String, paragraphs: &[String]) {
    let mut first = true;
    for p in paragraphs.iter().filter(|p| !p.is_empty()) {
        if !first {
            out.push_str("///\n");
        }
        first = false;
        for line in p.lines() {
            if line.is_empty() {
                out.push_str("///\n");
            } else {
                writeln!(out, "/// {line}").unwrap();
            }
        }
    }
}

/// 操作の説明を、最初の文 (要約) と残りの段落にする。
fn op_paragraphs(op: &OpSpec) -> Vec<String> {
    let (first, rest) = split_first_sentence(op.doc.ja);
    vec![first.to_string(), rest.to_string()]
}

/// 引数の説明。
fn arg_doc(arg: &Arg) -> String {
    match arg.build {
        Build::Single => arg.params[0].doc.ja.to_string(),
        Build::Expr(_) => {
            let names: Vec<String> = arg.params.iter().map(|p| format!("`{}`", p.name)).collect();
            format!("{} をまとめた値。", names.join("、"))
        }
    }
}

/// 引数の説明の 1 行 (メソッドの doc の箇条書き)。
fn arg_line(arg: &Arg) -> String {
    format!("- `{}`: {}", arg.name, arg_doc(arg))
}

/// 戻り値の説明の段落 (画像と `()` は書かない)。
fn returns_paragraph(op: &OpSpec) -> String {
    if op.returns.rust == IMAGE || op.returns.rust == "()" {
        String::new()
    } else {
        format!("戻り値は{}", op.returns.doc.ja)
    }
}

/// `#[cfg(feature = "...")]`。
fn cfg(op: &OpSpec) -> String {
    match op.feature {
        Some(f) => format!("#[cfg(feature = \"{f}\")]\n"),
        None => String::new(),
    }
}

/// 呼ぶ関数への doc のリンク。
fn impl_link(op: &OpSpec) -> String {
    match op.call {
        Call::Function(f) => format!("実装は [`{f}`]。"),
        Call::Method(m) => format!("実装は [`Image::{m}`](miwake_core::Image::{m})。"),
    }
}

/// 省略した引数の既定値の説明。
fn defaults_line(op: &OpSpec) -> String {
    let items: Vec<String> = op
        .args
        .iter()
        .filter(|a| a.optional)
        .map(|a| format!("`{}` は `{}`", a.name, short_type(&default_expr(a))))
        .collect();
    format!(
        "省略した引数は既定値になる ({})。すべての引数を取る形は [`{}`](Self::{})。",
        items.join("、"),
        op.with_name(),
        op.with_name()
    )
}

/// メソッドの引数の宣言 (`, name: Type` の並び)。
fn params_decl(args: &[&Arg]) -> String {
    args.iter()
        .map(|a| format!(", {}: {}", ident(a.name), facade_ty(a.ty)))
        .collect()
}

/// 短い形から `_with` の形を呼ぶ引数 (省略した引数は既定値)。
fn with_args(op: &OpSpec) -> String {
    op.args
        .iter()
        .map(|a| {
            if a.optional {
                default_expr(a)
            } else {
                ident(a.name)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// 実装を呼ぶ式。関数には受け手 (`receiver`) を最初の引数に渡し、メソッドは受け手のメソッドとして
/// 呼ぶ。受け手の無い操作はメソッドで呼ばない (検査済み)。関数の道は宣言のまま書く (facade の
/// クレートに置く生成物の式)。
fn call_expr(call: Call, receiver: Option<&str>, args: &[String]) -> String {
    match call {
        Call::Function(f) => {
            let all: Vec<&str> = receiver
                .into_iter()
                .chain(args.iter().map(String::as_str))
                .collect();
            format!("{f}({})", all.join(", "))
        }
        Call::Method(m) => {
            let receiver = receiver.expect("checked: methods have an image receiver");
            format!("{receiver}.{m}({})", args.join(", "))
        }
    }
}

/// facade のメソッドの中で、実装の関数を呼ぶ式。
fn call_facade(op: &OpSpec) -> String {
    let args: Vec<String> = op.args.iter().map(|a| ident(a.name)).collect();
    call_expr(op.call, Some("self"), &args)
}

/// facade の `ImageExt`。
pub fn image_ext(ops: &[&OpSpec], aliases: &[(&str, &str)]) -> String {
    let mut decls = String::new();
    let mut impls = String::new();
    for op in ops.iter().filter(|o| o.facade == Facade::Ext) {
        let cfg = cfg(op);
        let ret = ret_ty(op);
        let required: Vec<&Arg> = op.required_args().collect();
        let all: Vec<&Arg> = op.args.iter().collect();

        // 短い形
        let mut paragraphs = op_paragraphs(op);
        paragraphs.push(
            required
                .iter()
                .map(|a| arg_line(a))
                .collect::<Vec<_>>()
                .join("\n"),
        );
        if op.has_with() {
            paragraphs.push(defaults_line(op));
        }
        paragraphs.push(returns_paragraph(op));
        paragraphs.push(impl_link(op));
        doc_block(&mut decls, &paragraphs);
        let sig = format!("fn {}(&self{})", op.name, params_decl(&required));
        writeln!(decls, "{cfg}{sig} -> {ret};\n").unwrap();
        let body = if op.has_with() {
            format!("self.{}({})", op.with_name(), with_args(op))
        } else {
            call_facade(op)
        };
        writeln!(impls, "{cfg}{sig} -> {ret} {{\n{body}\n}}\n").unwrap();

        // 保存の同期を選べるようになる前の呼び出しも受け付ける。
        if op.name == "save" {
            let legacy: Vec<_> = op
                .args
                .iter()
                .filter(|a| a.name != "sync_new_file")
                .collect();
            let parameters = params_decl(&legacy);
            writeln!(
                decls,
                "/// 形式と圧縮方法を指定して保存する。新規保存でも同期を待つ。\n{cfg}fn save_with(&self{parameters}) -> {ret} {{ self.save_with_sync(path, format, options, true) }}\n"
            )
            .unwrap();
        }

        // すべての引数を取る形
        if op.has_with() {
            let mut paragraphs = op_paragraphs(op);
            paragraphs.push(
                all.iter()
                    .map(|a| arg_line(a))
                    .collect::<Vec<_>>()
                    .join("\n"),
            );
            paragraphs.push(format!(
                "省略できる引数を既定値にする形は [`{}`](Self::{})。",
                op.name, op.name
            ));
            paragraphs.push(returns_paragraph(op));
            paragraphs.push(impl_link(op));
            doc_block(&mut decls, &paragraphs);
            let sig = format!("fn {}(&self{})", op.with_name(), params_decl(&all));
            writeln!(decls, "{cfg}{sig} -> {ret};\n").unwrap();
            writeln!(impls, "{cfg}{sig} -> {ret} {{\n{}\n}}\n", call_facade(op)).unwrap();
        }
        for &(old, current) in aliases {
            if op.name != current {
                continue;
            }
            let forms =
                std::iter::once(("", &required)).chain(op.has_with().then_some(("_with", &all)));
            for (suffix, args) in forms {
                let parameters = params_decl(args);
                let names = args
                    .iter()
                    .map(|a| ident(a.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(decls, "{cfg}#[doc(hidden)]\n#[deprecated(note = \"use {current}{suffix}\")]\nfn {old}{suffix}(&self{parameters}) -> {ret} {{ self.{current}{suffix}({names}) }}\n").unwrap();
            }
        }
    }

    let mut out = String::new();
    header(&mut out);
    doc_block(
        &mut out,
        &[
            "画像の操作のメソッド。`use miwake::prelude::*;` で使えるようになる。".to_string(),
            "`name(必須の引数)` は省略できる引数を既定値にした形、`name_with(すべての引数)` は\n\
             すべてを指定する形で、省略できる引数がある操作にだけある。\n\
             保存の全引数は `save_with_sync` で指定する。どのメソッドも実装の\n\
             クレートの関数をそのまま呼ぶ。miwake の外では実装できない。"
                .to_string(),
        ],
    );
    writeln!(
        out,
        "pub trait ImageExt: super::sealed::Sealed {{\n{decls}}}\n"
    )
    .unwrap();
    writeln!(out, "impl ImageExt for miwake_core::Image {{\n{impls}}}").unwrap();
    out
}

/// Pipeline の操作の変数の束縛 (` { a, b }`、引数が無ければ空)。
fn bind_pattern(op: &OpSpec) -> String {
    if op.args.is_empty() {
        String::new()
    } else {
        let names: Vec<String> = op.args.iter().map(|a| ident(a.name)).collect();
        format!(" {{ {} }}", names.join(", "))
    }
}

/// 操作を当てる式 (フィールドは参照で束縛してある)。
fn call_op(op: &OpSpec) -> String {
    let args: Vec<String> = op
        .args
        .iter()
        .map(|a| {
            let name = ident(a.name);
            match a.ty {
                RustTy::Copy(_) => format!("*{name}"),
                RustTy::CopyRef(_) | RustTy::Slice(_) => name,
                RustTy::OptSlice(_) => format!("{name}.as_deref()"),
                RustTy::Ref(_) | RustTy::Path => unreachable!("checked: not in a pipeline"),
            }
        })
        .collect();
    let call = call_expr(op.call, Some("img"), &args);
    if op.returns.fallible {
        call
    } else {
        format!("Ok({call})")
    }
}

/// Pipeline のメソッドの引数から操作のフィールドを作る式 (`name` だけなら省略形)。
fn field_init(arg: &Arg) -> String {
    let name = ident(arg.name);
    match arg.ty {
        RustTy::Copy(_) => name,
        RustTy::CopyRef(_) => format!("{name}: *{name}"),
        RustTy::Slice(_) => format!("{name}: {name}.to_vec()"),
        RustTy::OptSlice(_) => format!("{name}: {name}.map(<[_]>::to_vec)"),
        RustTy::Ref(_) | RustTy::Path => unreachable!("checked: not in a pipeline"),
    }
}

/// 即時のメソッドへの doc のリンク。
fn method_link(op: &OpSpec, name: &str) -> String {
    match op.facade {
        Facade::Inherent => format!("[`Image::{name}`](miwake_core::Image::{name})"),
        _ => format!("[`ImageExt::{name}`](crate::ImageExt::{name})"),
    }
}

/// Pipeline の操作 (`Op`) と、操作を足す Pipeline のメソッド。
pub fn pipeline_op(ops: &[&OpSpec]) -> String {
    let pops: Vec<&OpSpec> = ops.iter().copied().filter(|o| o.pipeline).collect();
    let mut variants = String::new();
    let mut names = String::new();
    let mut applies = String::new();
    let mut builders = String::new();
    for op in &pops {
        let v = op.variant();

        // 操作
        let (first, _) = split_first_sentence(op.doc.ja);
        doc_block(
            &mut variants,
            &[format!(
                "{} ({} と同じ)。",
                first.trim_end_matches('。'),
                method_link(op, op.name)
            )],
        );
        if op.args.is_empty() {
            writeln!(variants, "{v},").unwrap();
        } else {
            writeln!(variants, "{v} {{").unwrap();
            for a in op.args {
                doc_block(&mut variants, &[arg_doc(a)]);
                writeln!(variants, "{}: {},", ident(a.name), field_ty(a.ty)).unwrap();
            }
            writeln!(variants, "}},").unwrap();
        }

        let rest = if op.args.is_empty() { "" } else { " { .. }" };
        writeln!(names, "Op::{v}{rest} => \"{}\",", op.name).unwrap();
        writeln!(applies, "Op::{v}{} => {},", bind_pattern(op), call_op(op)).unwrap();

        // Pipeline のメソッド
        let required: Vec<&Arg> = op.required_args().collect();
        let all: Vec<&Arg> = op.args.iter().collect();
        doc_block(
            &mut builders,
            &[format!("{} の操作を足す。", method_link(op, op.name))],
        );
        let body = if op.has_with() {
            format!("self.{}({})", op.with_name(), with_args(op))
        } else {
            build_then(op)
        };
        writeln!(
            builders,
            "#[must_use]\npub fn {}(self{}) -> Pipeline {{\n{body}\n}}\n",
            op.name,
            params_decl(&required)
        )
        .unwrap();
        if op.has_with() {
            doc_block(
                &mut builders,
                &[format!(
                    "{} の操作を足す。",
                    method_link(op, &op.with_name())
                )],
            );
            writeln!(
                builders,
                "#[must_use]\npub fn {}(self{}) -> Pipeline {{\n{}\n}}\n",
                op.with_name(),
                params_decl(&all),
                build_then(op)
            )
            .unwrap();
        }
    }

    let mut out = String::new();
    header(&mut out);
    out.push_str("use super::Pipeline;\n\n");
    doc_block(
        &mut out,
        &[
            "Pipeline の 1 つの操作。".to_string(),
            "どの操作も、同じ名前の即時のメソッドと同じ関数を呼ぶ。フィールドの意味は、即時の\n\
             メソッドの引数と同じ。引数の検査は実行のとき ([`Op::apply`]) に行う。"
                .to_string(),
        ],
    );
    writeln!(
        out,
        "#[derive(Clone, Debug, PartialEq)]\n#[non_exhaustive]\npub enum Op {{\n{variants}}}\n"
    )
    .unwrap();
    writeln!(out, "impl Op {{").unwrap();
    doc_block(
        &mut out,
        &["操作の公開名 (JSON の `op`、即時のメソッドの名前)。".to_string()],
    );
    writeln!(
        out,
        "pub fn name(&self) -> &'static str {{\nmatch self {{\n{names}}}\n}}\n"
    )
    .unwrap();
    doc_block(
        &mut out,
        &["`img` に当てる。即時のメソッドと同じ関数を呼ぶ。".to_string()],
    );
    writeln!(
        out,
        "pub fn apply(&self, img: &miwake_core::Image) -> miwake_core::Result<miwake_core::Image> \
         {{\nmatch self {{\n{applies}}}\n}}\n}}\n"
    )
    .unwrap();
    writeln!(out, "impl Pipeline {{\n{builders}}}").unwrap();
    out
}

/// 操作を作って足す式。
fn build_then(op: &OpSpec) -> String {
    if op.args.is_empty() {
        format!("self.then(Op::{})", op.variant())
    } else {
        let fields: Vec<String> = op.args.iter().map(field_init).collect();
        format!(
            "self.then(Op::{} {{ {} }})",
            op.variant(),
            fields.join(", ")
        )
    }
}

/// param の JSON の型 (省略と null が同じ意味なら `Option`)。
fn wire_ty(p: &Param) -> String {
    let base = wire_base(p.ty);
    match p.presence {
        Presence::Optional { .. } => format!("Option<{base}>"),
        _ => base,
    }
}

fn wire_base(ty: Ty) -> String {
    match ty {
        Ty::Bool => "bool".into(),
        Ty::U8 => "u8".into(),
        Ty::U32 => "u32".into(),
        Ty::U64 => "u64".into(),
        Ty::I32 => "i32".into(),
        Ty::Usize => "usize".into(),
        Ty::F64 => "f64".into(),
        Ty::F64List => "Vec<f64>".into(),
        Ty::Points => "Vec<(f64, f64)>".into(),
        Ty::PixelPoint => "(u64, u64)".into(),
        Ty::Rect => "super::RectV1".into(),
        Ty::Channels => "super::ChannelsV1".into(),
        Ty::Enum(e) => e.wire.into(),
        _ => unreachable!("checked: not in a pipeline"),
    }
}

/// param の Rust の値の型 (JSON の型から変換が要るものだけ)。
fn converted_ty(ty: Ty) -> Option<String> {
    matches!(ty, Ty::Rect | Ty::Channels | Ty::Enum(_)).then(|| Target::Declared.value_ty(ty))
}

/// serde の属性。
fn field_attrs(op: &OpSpec, p: &Param) -> Vec<String> {
    let mut attrs = Vec::new();
    match p.presence {
        Presence::Default(_) => {
            attrs.push(format!("default = \"defaults::{}_{}\"", op.name, p.name))
        }
        Presence::Optional { .. } => {
            attrs.push("default".to_string());
            attrs.push("skip_serializing_if = \"Option::is_none\"".to_string());
        }
        _ => {}
    }
    let finite = match p.ty {
        Ty::F64 => Some("super::finite"),
        Ty::F64List => Some("super::finite_list"),
        Ty::Points => Some("super::finite_points"),
        _ => None,
    };
    if let Some(f) = finite {
        attrs.push(format!("serialize_with = \"{f}\""));
    }
    attrs
}

/// 既定値の JSON の型の式。列挙と `channels` は JSON の型の値で書き、ほか (数の列の `vec![..]`
/// も) は Rust の既定値の式と同じ。
fn wire_default(lit: Lit, ty: Ty) -> String {
    match (lit, ty) {
        (Lit::Str(s), Ty::Enum(e)) => format!("super::{}::{}", e.wire, e.variant(s).rust),
        (Lit::Str(s), Ty::Channels) => format!(
            "super::super::ChannelsV1(miwake_ops::Channels::{})",
            super::channels_variant(s)
        ),
        (lit, ty) => lit_rust(lit, ty),
    }
}

/// Pipeline の JSON 版 1 の型と、実行の操作との変換。操作、変換、既定値、列挙、例の節を、この
/// 順に書く。
pub fn wire_v1(ops: &[&OpSpec], enums: &[&EnumSpec]) -> String {
    let pops: Vec<&OpSpec> = ops.iter().copied().filter(|o| o.pipeline).collect();
    let mut out = String::new();
    header(&mut out);
    out.push_str("use serde::{Deserialize, Serialize};\n\nuse crate::pipeline::Op;\n\n");
    wire_ops(&mut out, &pops);
    wire_conversions(&mut out, &pops);
    wire_defaults(&mut out, &pops);
    wire_enums(&mut out, &pipeline_enums(ops, enums));
    wire_examples(&mut out, &pops);
    out
}

/// 版 1 の操作 (`OpV1`)。操作ごとに、param を JSON の型のフィールドにする。
fn wire_ops(out: &mut String, pops: &[&OpSpec]) {
    doc_block(
        out,
        &[
            "版 1 の操作。`op` で種類を選ぶ。".to_string(),
            "引数の無い操作も空の構造体にする (serde は値の無い variant の余分なキーを読み捨てる\n\
             ので、それでは未知のキーを拒めない)。"
                .to_string(),
        ],
    );
    out.push_str(
        "#[derive(Debug, Serialize, Deserialize)]\n#[serde(tag = \"op\", deny_unknown_fields)]\n\
         pub(crate) enum OpV1 {\n",
    );
    for op in pops {
        writeln!(
            out,
            "#[serde(rename = \"{}\")]\n{} {{",
            op.name,
            op.variant()
        )
        .unwrap();
        for p in op.params() {
            let attrs = field_attrs(op, p);
            if !attrs.is_empty() {
                writeln!(out, "#[serde({})]", attrs.join(", ")).unwrap();
            }
            writeln!(out, "{}: {},", ident(p.name), wire_ty(p)).unwrap();
        }
        out.push_str("},\n");
    }
    out.push_str("}\n\n");
}

/// 版 1 の操作の名前 (`OpV1::name`) と、実行の操作との変換 (`into_op`、`from_op`)。
fn wire_conversions(out: &mut String, pops: &[&OpSpec]) {
    let mut names = String::new();
    let mut into = String::new();
    let mut from = String::new();
    for op in pops {
        let v = op.variant();
        // 版 1 の操作は、引数が無くても構造体
        writeln!(names, "OpV1::{v} {{ .. }} => \"{}\",", op.name).unwrap();

        // JSON → 実行
        let params: Vec<String> = op.params().map(|p| ident(p.name)).collect();
        let mut lets = String::new();
        for p in op.params() {
            if let Some(vt) = converted_ty(p.ty) {
                let name = ident(p.name);
                let (ty, conv) = match p.presence {
                    Presence::Optional { .. } => {
                        (format!("Option<{vt}>"), format!("{name}.map(Into::into)"))
                    }
                    _ => (vt, format!("{name}.into()")),
                };
                writeln!(lets, "let {name}: {ty} = {conv};").unwrap();
            }
        }
        let built = if op.args.is_empty() {
            format!("Op::{v}")
        } else {
            let fields: Vec<String> = op
                .args
                .iter()
                .map(|a| {
                    let name = ident(a.name);
                    match a.build {
                        Build::Single => {
                            let p = ident(a.params[0].name);
                            if p == name {
                                name
                            } else {
                                format!("{name}: {p}")
                            }
                        }
                        Build::Expr(e) => format!("{name}: {e}"),
                    }
                })
                .collect();
            format!("Op::{v} {{ {} }}", fields.join(", "))
        };
        let pattern = format!("OpV1::{v} {{ {} }}", params.join(", "));
        if lets.is_empty() {
            writeln!(into, "{pattern} => {built},").unwrap();
        } else {
            writeln!(into, "{pattern} => {{\n{lets}{built}\n}}").unwrap();
        }

        // 実行 → JSON
        let fields: Vec<String> = op
            .args
            .iter()
            .flat_map(|a| a.params.iter().map(move |p| (a, p)))
            .map(|(a, p)| {
                let value = match p.get {
                    Some(get) => get.to_string(),
                    None => {
                        let name = ident(a.name);
                        match a.ty {
                            RustTy::Copy(_) | RustTy::CopyRef(_) => format!("*{name}"),
                            _ => format!("{name}.clone()"),
                        }
                    }
                };
                let wire = match (p.ty, p.presence) {
                    (Ty::Rect | Ty::Channels | Ty::Enum(_), Presence::Optional { .. }) => {
                        format!("{value}.map({}::from)", wire_base(p.ty))
                    }
                    (Ty::Rect | Ty::Channels | Ty::Enum(_), _) => {
                        format!("{}::from({value})", wire_base(p.ty))
                    }
                    _ => value,
                };
                let name = ident(p.name);
                if wire == name {
                    name
                } else {
                    format!("{name}: {wire}")
                }
            })
            .collect();
        writeln!(
            from,
            "Op::{v}{} => OpV1::{v} {{ {} }},",
            bind_pattern(op),
            fields.join(", ")
        )
        .unwrap();
    }
    out.push_str("impl OpV1 {\n");
    doc_block(out, &["操作の名前 (`op`)。".to_string()]);
    writeln!(
        out,
        "pub(crate) fn name(&self) -> &'static str {{\nmatch self {{\n{names}}}\n}}\n"
    )
    .unwrap();
    doc_block(
        out,
        &[
            "実行の操作にする。省略した値は版 1 の既定値 (`defaults`) になっている。".to_string(),
            "失敗するのは、操作を作るときの検査 (`resize` の大きさなど) だけ。".to_string(),
        ],
    );
    writeln!(
        out,
        "pub(crate) fn into_op(self) -> miwake_core::Result<Op> {{\nOk(match self {{\n{into}}})\n}}\n"
    )
    .unwrap();
    doc_block(out, &["実行の操作から作る。すべての値を持つ。".to_string()]);
    writeln!(
        out,
        "pub(crate) fn from_op(op: &Op) -> OpV1 {{\nmatch op {{\n{from}}}\n}}\n}}\n"
    )
    .unwrap();
}

/// 版 1 で固定した既定値 (`defaults`)。既定値のある param ごとに、JSON の型の値を返す関数。
fn wire_defaults(out: &mut String, pops: &[&OpSpec]) {
    doc_block(
        out,
        &["版 1 で固定した既定値。Rust の型の既定値とは独立に決めてある。".to_string()],
    );
    out.push_str("mod defaults {\n");
    for op in pops {
        for p in op.params() {
            if let Presence::Default(lit) = p.presence {
                let ty = match p.ty {
                    Ty::Enum(e) => format!("super::{}", e.wire),
                    Ty::Channels => "super::super::ChannelsV1".to_string(),
                    Ty::Rect => "super::super::RectV1".to_string(),
                    ty => wire_base(ty),
                };
                writeln!(
                    out,
                    "pub(super) fn {}_{}() -> {ty} {{\n{}\n}}\n",
                    op.name,
                    p.name,
                    wire_default(lit, p.ty)
                )
                .unwrap();
            }
        }
    }
    out.push_str("}\n\n");
}

/// Pipeline に載る操作が使う列挙の、JSON の型 (並びは `enums` の順) と、Rust の型との変換
/// (両方向)。
fn wire_enums(out: &mut String, enums: &[&EnumSpec]) {
    for e in enums {
        doc_block(out, &[e.doc.ja.to_string()]);
        writeln!(
            out,
            "#[derive(Clone, Copy, Debug, Serialize, Deserialize)]\npub(crate) enum {} {{",
            e.wire
        )
        .unwrap();
        for var in e.variants {
            doc_block(out, &[var.doc.ja.to_string()]);
            writeln!(out, "#[serde(rename = \"{}\")]\n{},", var.name, var.rust).unwrap();
        }
        out.push_str("}\n\n");
        from_impl(out, e.wire, e.rust, e.variants);
        from_impl(out, e.rust, e.wire, e.variants);
    }
}

/// 同じ値を持つ 2 つの列挙の型の変換 (`impl From<from> for to`)。値は同じ名前どうしで移す。
fn from_impl(out: &mut String, from: &str, to: &str, variants: &[Variant]) {
    let arms: Vec<String> = variants
        .iter()
        .map(|var| format!("{from}::{} => Self::{},", var.rust, var.rust))
        .collect();
    writeln!(
        out,
        "impl From<{from}> for {to} {{\nfn from(v: {from}) -> Self {{\nmatch v {{\n{}\n}}\n}}\n}}\n",
        arms.join("\n")
    )
    .unwrap();
}

/// リファレンスに載せる例 (試験だけで使う)。
fn wire_examples(out: &mut String, pops: &[&OpSpec]) {
    doc_block(
        out,
        &["リファレンスに載せる例。試験で読めることを確かめる。".to_string()],
    );
    out.push_str("#[cfg(test)]\npub(crate) const EXAMPLES: &[&str] = &[\n");
    for op in pops {
        writeln!(out, "r#\"{}\"#,", op.example.expect("checked")).unwrap();
    }
    out.push_str("];\n");
}

/// 3 つの状態を持つ param の、状態から Rust の値への対応 (省略は `None`、null は `Some(None)`、
/// 値は `Some(Some(v))`)。
fn tri_state_fn(p: &Param, t: &crate::spec::TriState) -> String {
    format!(
        "pub(super) fn {}_state(value: Option<Option<{}>>) -> {} {{\nmatch value {{\n\
         None => {},\nSome(None) => {},\nSome(Some(v)) => {},\n}}\n}}\n\n",
        p.name,
        Target::Declared.value_ty(p.ty),
        t.rust,
        t.omitted_rust,
        t.null_rust,
        t.value("v")
    )
}

/// 宣言の確かめ (試験だけで使う)。
///
/// 操作ごとに、param の値から Rust の引数を作る関数 (式は宣言の `Build`) と、Rust の引数から
/// param の値を取り出す関数 (宣言の `get`) を作る。式が 1 つの param をそのまま使う引数は、
/// param の値の型と引数の型が同じことを確かめる関数にする。Pipeline に載らない操作の式は
/// ほかの生成物では使わないので、ここでコンパイルして確かめる。既定値のある引数は、Rust の
/// 既定値から取り出した param の値が、宣言の既定値と同じことを試験で確かめる。
pub fn args_check(ops: &[&OpSpec]) -> String {
    let mut out = String::new();
    header(&mut out);
    out.push_str(
        "//! 操作の宣言の式が実装の型と合うこと、Rust の既定値が宣言の既定値と同じことを確かめる。\n\
         //!\n\
         //! 関数の中には、コンパイルで確かめるだけで呼ばないものもある。param の値は、宣言の\n\
         //! 並びのままタプルで返す。\n\
         #![allow(dead_code, clippy::type_complexity)]\n\n",
    );
    let mut checks = String::new();
    for op in ops {
        let cfg = cfg(op);
        let mut fns = String::new();
        for arg in op.args {
            let owned = Target::Declared.owned_ty(arg.ty);
            let name = ident(arg.name);
            for p in arg.params {
                if let Presence::TriState(t) = p.presence {
                    fns.push_str(&tri_state_fn(p, t));
                }
            }
            match arg.build {
                Build::Single => {
                    let p = &arg.params[0];
                    writeln!(
                        fns,
                        "pub(super) fn {name}(value: {}) -> {owned} {{\nvalue\n}}\n",
                        Target::Declared.param_ty(p)
                    )
                    .unwrap();
                }
                Build::Expr(expr) => {
                    let inputs: Vec<String> = arg
                        .params
                        .iter()
                        .map(|p| format!("{}: {}", ident(p.name), Target::Declared.param_ty(p)))
                        .collect();
                    writeln!(
                        fns,
                        "pub(super) fn {name}({}) -> miwake_core::Result<{owned}> {{\nOk({expr})\n}}\n",
                        inputs.join(", ")
                    )
                    .unwrap();
                    let types: Vec<String> = arg
                        .params
                        .iter()
                        .map(|p| Target::Declared.param_ty(p))
                        .collect();
                    let gets: Vec<String> = arg
                        .params
                        .iter()
                        .map(|p| p.get.expect("checked").to_string())
                        .collect();
                    writeln!(
                        fns,
                        "pub(super) fn {}_params({name}: &{owned}) -> ({},) {{\n({},)\n}}\n",
                        arg.name,
                        types.join(", "),
                        gets.join(", ")
                    )
                    .unwrap();
                    if let Some(default) = arg.default {
                        checks.push_str(&default_check(op, arg, default));
                    }
                }
            }
        }
        // ImageExt のメソッドは生成した転送コードのコンパイルで確かめる。それ以外 (Image の
        // メソッドと、facade に手で書いた関数) は、宣言の引数で呼べることをここで確かめる
        if op.facade != Facade::Ext {
            let receiver = (op.receiver == Receiver::Image).then_some("img");
            let mut inputs: Vec<String> = Vec::new();
            if receiver.is_some() {
                inputs.push("img: &miwake_core::Image".to_string());
            }
            let mut args: Vec<String> = Vec::new();
            for a in op.args {
                inputs.push(format!("{}: {}", ident(a.name), facade_ty(a.ty)));
                args.push(ident(a.name));
            }
            let call = call_expr(op.call, receiver, &args);
            writeln!(
                fns,
                "pub(super) fn call({}) -> {} {{\n{call}\n}}\n",
                inputs.join(", "),
                ret_ty(op)
            )
            .unwrap();
        }
        if !fns.is_empty() {
            writeln!(out, "{cfg}mod {} {{\n{fns}}}\n", ident(op.name)).unwrap();
        }
    }
    doc_block(
        &mut out,
        &["Rust の既定値から取り出した param の値が、宣言の既定値と同じ。".to_string()],
    );
    writeln!(
        out,
        "#[test]\nfn rust_defaults_are_the_declared_defaults() {{\n{checks}}}"
    )
    .unwrap();
    out
}

/// 既定値のある引数の確かめ (値は `Debug` の表記で比べる)。
fn default_check(op: &OpSpec, arg: &Arg, default: &str) -> String {
    let mut s = String::new();
    let names: Vec<String> = arg.params.iter().map(|p| ident(p.name)).collect();
    writeln!(s, "{}{{", cfg(op)).unwrap();
    let default = if matches!(arg.ty, RustTy::Copy(_)) {
        writeln!(s, "let default = {default};").unwrap();
        "&default"
    } else {
        default
    };
    writeln!(
        s,
        "let ({},) = {}::{}_params({default});",
        names.join(", "),
        ident(op.name),
        arg.name
    )
    .unwrap();
    for p in arg.params {
        let expected = match p.presence {
            Presence::Default(lit) => format!("format!(\"{{:?}}\", {})", lit_rust(lit, p.ty)),
            Presence::Optional { .. } => "\"None\"".to_string(),
            Presence::TriState(t) => format!("format!(\"{{:?}}\", {})", t.omitted_rust),
            Presence::Required => continue,
        };
        writeln!(
            s,
            "assert_eq!(format!(\"{{:?}}\", {}), {expected}, \"{}: {}\");",
            ident(p.name),
            op.name,
            p.name
        )
        .unwrap();
    }
    s.push_str("}\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_follow_the_available_methods() {
        let generated = image_ext(
            &crate::ops::all(),
            &[("flip_v", "flip_vertical"), ("search", "find")],
        );
        assert!(generated.contains("fn flip_v(&self)"));
        assert!(!generated.contains("flip_v_with"));
        for suffix in ["", "_with"] {
            assert!(generated.contains(&format!(
                "#[cfg(feature = \"match\")]\n#[doc(hidden)]\n#[deprecated(note = \"use find{suffix}\")]\nfn search{suffix}("
            )));
        }
    }
}
