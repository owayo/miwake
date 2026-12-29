//! コマンドのオプションの表 (`crates/miwake-cli/src/generated/options.rs`)。convert の操作と
//! 設定のオプションの表、`--help` の文、設定の値から操作の Rust の引数を作る関数。

use std::fmt::Write as _;

use super::{
    Cli, Form, OpOption, Setting, Slot, default_label, description, first_sentence, joined_name,
    lit_cli, positional, setting_value_name, type_label, value_name,
};
use crate::codegen::rust_types::Target;
use crate::codegen::{Lang, MARK, append_unit_and_range, int_range_rs, lit_rust};
use crate::spec::{Arg, Build, EnumSpec, Param, Presence, Ty, ident};

impl Cli {
    /// `crates/miwake-cli/src/generated/options.rs` (rustfmt にかける前)。
    pub fn options_rs(&self) -> String {
        let mut s = String::new();
        writeln!(s, "// {MARK}\n// 元は xtask/src/ops/ の操作の宣言。\n").unwrap();
        s.push_str("use crate::syntax::{Form, OpOption, Param, Setting, Slot, Ty};\n\n");

        s.push_str(
            "/// convert の操作のオプション。Pipeline に載る操作を、リファレンスの順に並べる。\n",
        );
        s.push_str("pub(crate) static OPS: &[OpOption] = &[\n");
        for o in &self.ops {
            let form = match o.form {
                Form::Bare => "Bare",
                Form::Flag => "Flag",
                Form::Value => "Value",
            };
            let params: Vec<String> = o.params.iter().map(|p| param_rs(p)).collect();
            let slots: Vec<String> = o
                .slots
                .iter()
                .map(|slot| match slot {
                    Slot::One(i) => format!("Slot::One({i})"),
                    Slot::Joined(ix, sep) => format!(
                        "Slot::Joined(&[{}], {sep:?})",
                        ix.iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                })
                .collect();
            writeln!(
                s,
                "OpOption {{ op: {:?}, long: {:?}, form: Form::{form}, params: &[{}], \
                 slots: &[{}], value_name: {:?}, help: {:?}, long_help: {:?} }},",
                o.spec.name,
                o.long,
                params.join(", "),
                slots.join(", "),
                value_name(&o.params, &o.slots),
                short_help(o.spec.doc.en),
                op_long_help(o),
            )
            .unwrap();
        }
        s.push_str("];\n\n");

        s.push_str(
            "/// find の設定のオプション。`find_all` の宣言から作り、find と共通の設定の後ろに、`--all` 専用の\n\
             /// 設定 (find_all にしか無いもの。`all_only` が true) を置く。各組の中は宣言の順。\n",
        );
        s.push_str("pub(crate) static FIND: &[Setting] = &[\n");
        for x in &self.find_settings {
            s.push_str(&setting_rs(x));
        }
        s.push_str("];\n\n");

        s.push_str("/// convert の出力の設定のオプション (save の param)。\n");
        s.push_str("pub(crate) static OUTPUT: &[Setting] = &[\n");
        for x in &self.output {
            s.push_str(&setting_rs(x));
        }
        s.push_str("];\n\n");

        s.push_str(&glue(
            &self.find_args,
            "find",
            "`find` の設定。値の無い設定は宣言の既定値にする。",
        ));
        s.push_str(&glue(
            &self.find_all_args,
            "find_all",
            "`find_all` (`--all`) の設定。値の無い設定は宣言の既定値にする。",
        ));
        s.push_str(&glue(
            &self.save_args,
            "save",
            "書き出しの形式と設定 (`save` の引数)。値の無い設定は宣言の既定値にする。",
        ));

        // 設定が使う列挙
        let mut enums: Vec<&'static EnumSpec> = Vec::new();
        for x in self.find_settings.iter().chain(&self.output) {
            if let Ty::Enum(e) = x.param.ty
                && !enums.iter().any(|f| f.name == e.name)
            {
                enums.push(e);
            }
        }
        for e in enums {
            let ty = Target::Cli.path(e.rust);
            writeln!(
                s,
                "impl crate::syntax::FromVal for {ty} {{\n\
                 fn from_val(v: &crate::syntax::Val) -> {ty} {{\nmatch v {{"
            )
            .unwrap();
            for v in e.variants {
                writeln!(
                    s,
                    "crate::syntax::Val::Name({:?}) => {ty}::{},",
                    v.name, v.rust
                )
                .unwrap();
            }
            writeln!(
                s,
                "other => unreachable!(\"the parser reads only {} values: {{other:?}}\"),\n}}\n}}\n}}\n",
                e.name
            )
            .unwrap();
        }

        s.push_str("/// 宣言の例 (Pipeline の JSON) と、同じ意味のオプション。\n#[cfg(test)]\n");
        s.push_str("pub(crate) static EXAMPLES: &[(&str, &[&str])] = &[\n");
        for o in &self.ops {
            let (json, args) = &o.example;
            let args: Vec<String> = args.iter().map(|a| format!("{a:?}")).collect();
            writeln!(s, "({json:?}, &[{}]),", args.join(", ")).unwrap();
        }
        s.push_str("];\n");
        s
    }
}

/// 表の param (`Param { .. }`)。
fn param_rs(p: &Param) -> String {
    format!(
        "Param {{ name: {:?}, ty: {}, required: {}, null: {} }}",
        p.name,
        ty_rs(p),
        matches!(p.presence, Presence::Required),
        matches!(p.presence, Presence::TriState(_)),
    )
}

/// 表の型 (`Ty::..`)。
fn ty_rs(p: &Param) -> String {
    let range = |max: &str| match int_range_rs(p, max) {
        Some(bounds) => format!("Some({bounds})"),
        None => "None".to_string(),
    };
    let uint = |max: &str| format!("Ty::UInt({max}, {})", range(max));
    match p.ty {
        Ty::Bool => "Ty::Bool".to_string(),
        Ty::U8 => uint("u8::MAX as u64"),
        Ty::U32 => uint("u32::MAX as u64"),
        Ty::U64 => uint("u64::MAX"),
        Ty::Usize => uint("usize::MAX as u64"),
        Ty::I32 => format!(
            "Ty::Int(i32::MIN as i64, i32::MAX as i64, {})",
            range("i32::MAX as i64")
        ),
        Ty::F64 => "Ty::F64".to_string(),
        Ty::F64List => "Ty::F64List".to_string(),
        Ty::Points => "Ty::Points".to_string(),
        Ty::Rect => "Ty::Rect".to_string(),
        Ty::PixelPoint => "Ty::PixelPoint".to_string(),
        Ty::Channels => "Ty::Channels".to_string(),
        Ty::Enum(e) => format!(
            "Ty::Enum(&[{}])",
            e.variants
                .iter()
                .map(|v| format!("{:?}", v.name))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Ty::Seconds => "Ty::Seconds".to_string(),
        Ty::Mask => "Ty::Mask".to_string(),
        Ty::Image
        | Ty::ImageList
        | Ty::Path
        | Ty::Bytes
        | Ty::Palette
        | Ty::ColorName
        | Ty::SampleRect
        | Ty::Rgb8 => {
            unreachable!("checked: not an option")
        }
    }
}

/// 表の設定 (`Setting { .. },`)。
fn setting_rs(x: &Setting) -> String {
    let p = x.param;
    let mut help = short_help(p.doc.en);
    if x.all_only {
        help.push_str(" (with --all)");
    }
    if let Presence::Default(lit) = p.presence {
        write!(help, " [default: {}]", lit_cli(lit)).unwrap();
    }
    format!(
        "Setting {{ param: {}, long: {:?}, all_only: {}, value_name: {:?}, help: {:?}, \
         long_help: {:?} }},\n",
        param_rs(p),
        x.long,
        x.all_only,
        setting_value_name(p),
        help,
        setting_long_help(x),
    )
}

/// 端末に出す文 (Markdown の `` ` `` を落とす)。
fn plain(text: &str) -> String {
    text.replace('`', "")
}

/// `-h` の一覧の 1 行。最初の文から末尾の `.` を落とす (clap の一覧の書き方に合わせる)。
fn short_help(doc: &str) -> String {
    let s = plain(first_sentence(doc));
    s.strip_suffix('.').map_or(s.clone(), str::to_string)
}

/// 単語の境で `width` 文字に折り返す。1 行目の前に `first`、2 行目からは `rest` を置く。
fn wrap(text: &str, width: usize, first: &str, rest: &str) -> String {
    let mut out = String::new();
    let mut line = first.to_string();
    let mut words = 0;
    for word in text.split_whitespace() {
        if words > 0 && line.chars().count() + 1 + word.chars().count() > width {
            out.push_str(&line);
            out.push('\n');
            line = rest.to_string();
            words = 0;
        }
        if words > 0 {
            line.push(' ');
        }
        line.push_str(word);
        words += 1;
    }
    out.push_str(&line);
    out
}

/// 操作のオプションの `--help` の文。
fn op_long_help(o: &OpOption) -> String {
    let mut s = wrap(&plain(o.spec.doc.en), 76, "", "");
    if !o.params.is_empty() {
        s.push_str("\n\n");
        s.push_str(match o.form {
            Form::Flag => {
                "Without a value every parameter takes its default. The value goes after = as \
                 items separated by commas, in this order, or as name=value:"
            }
            _ => "The value is items separated by commas, in this order, or name=value:",
        });
        for (i, p) in o.params.iter().enumerate() {
            let default = match p.presence {
                Presence::Required => "required".to_string(),
                _ => format!("default: {}", plain(&default_label(p, Lang::En))),
            };
            let mut line = format!(
                "{}: {}; {default}.",
                p.name,
                plain(&type_label(p.ty, Lang::En, "")),
            );
            if !positional(&o.slots, i) {
                line.push_str(" By name only.");
            }
            write!(line, " {}", plain(&description(p, Lang::En))).unwrap();
            s.push('\n');
            s.push_str(&wrap(&line, 76, "  ", "    "));
        }
        for slot in &o.slots {
            if let Slot::Joined(ix, sep) = slot {
                let names: Vec<&str> = ix.iter().map(|&i| o.params[i].name).collect();
                let meta = joined_name(&o.params, ix, *sep);
                s.push('\n');
                s.push_str(&wrap(
                    &format!(
                        "{} go in one item, {meta}; a part can be left empty.",
                        names.join(" and ")
                    ),
                    76,
                    "",
                    "",
                ));
            }
        }
    }
    write!(s, "\n\nExample: {}", o.example.1.join(" ")).unwrap();
    s
}

/// 設定の `--help` の文。
fn setting_long_help(x: &Setting) -> String {
    let p = x.param;
    let mut s = wrap(&plain(p.doc.en), 76, "", "");
    let mut value = format!("Value: {}", plain(&type_label(p.ty, Lang::En, "")));
    if matches!(p.presence, Presence::TriState(_)) {
        value.push_str(" or none");
    }
    write!(value, ". Default: {}.", plain(&default_label(p, Lang::En))).unwrap();
    append_unit_and_range(&mut value, p, Lang::En);
    if x.all_only {
        value.push_str(" Only with --all.");
    }
    s.push_str("\n\n");
    s.push_str(&wrap(&value, 76, "", ""));
    s
}

/// 設定から、操作の Rust の引数 (画像とファイル以外。[`super::setting_args`] で選んだもの) を
/// 宣言の式で作る関数。
fn glue(args: &[&Arg], name: &str, doc: &str) -> String {
    let mut body = String::new();
    let mut values: Vec<(String, String)> = Vec::new();
    for arg in args {
        for p in arg.params {
            writeln!(body, "let {} = {};", ident(p.name), param_expr(p)).unwrap();
        }
        let ty = Target::Cli.owned_ty(arg.ty);
        match arg.build {
            Build::Single => values.push((ident(arg.params[0].name), ty)),
            Build::Expr(e) => {
                writeln!(body, "let {} = {};", ident(arg.name), Target::Cli.path(e)).unwrap();
                values.push((ident(arg.name), ty));
            }
        }
    }
    let (ret, value) = match values.as_slice() {
        [(v, t)] => (t.clone(), v.clone()),
        _ => (
            format!(
                "({})",
                values
                    .iter()
                    .map(|(_, t)| t.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            format!(
                "({})",
                values
                    .iter()
                    .map(|(v, _)| v.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ),
    };
    format!(
        "/// {doc}\npub(crate) fn {name}(matches: &clap::ArgMatches) -> miwake::Result<{ret}> {{\n\
         {body}Ok({value})\n}}\n\n"
    )
}

/// 設定の値 (`&Val`) から param の Rust の値を作る式。
fn param_expr(p: &Param) -> String {
    let get = format!("crate::syntax::setting(matches, {:?})", p.name);
    // 値 1 つを変換する関数と、失敗しうるか
    let (f, fallible) = match p.ty {
        Ty::Mask => ("crate::input::mask".to_string(), true),
        Ty::Bool
        | Ty::U8
        | Ty::U32
        | Ty::U64
        | Ty::Usize
        | Ty::I32
        | Ty::F64
        | Ty::Rect
        | Ty::Seconds
        | Ty::Enum(_) => (
            format!(
                "<{} as crate::syntax::FromVal>::from_val",
                Target::Cli.value_ty(p.ty)
            ),
            false,
        ),
        _ => unreachable!("checked: not a setting"),
    };
    let call = if fallible {
        format!("{f}(v)?")
    } else {
        format!("{f}(v)")
    };
    match p.presence {
        Presence::Required => format!("{{ let v = {get}.expect(\"clap requires it\"); {call} }}"),
        Presence::Default(lit) => format!(
            "match {get} {{ Some(v) => {call}, None => {} }}",
            Target::Cli.path(&lit_rust(lit, p.ty))
        ),
        Presence::Optional { .. } if fallible => format!("{get}.map({f}).transpose()?"),
        Presence::Optional { .. } => format!("{get}.map({f})"),
        // 宣言の式の道だけを facade の道にしてから、値の式を入れる (`call` の `crate::` は
        // コマンドの道。`TriState::value` で入れてから道を変えると、`call` の道まで変わる)
        Presence::TriState(t) => format!(
            "match {get} {{ None => {}, Some(crate::syntax::Val::Null) => {}, Some(v) => {} }}",
            Target::Cli.path(t.omitted_rust),
            Target::Cli.path(t.null_rust),
            Target::Cli.path(t.value_rust).replace("{}", &call),
        ),
    }
}
