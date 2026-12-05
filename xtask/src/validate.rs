//! 宣言の検査。生成する前に、宣言どうしの食い違いを見つける。
//!
//! 宣言と Rust の関数の型の食い違いは、ここではなく生成したコードのコンパイルで見つける。

use std::collections::BTreeSet;

use crate::spec::{
    Build, Call, EnumSpec, Facade, IMAGE, Lit, OpSpec, Param, Presence, Receiver, RustTy, Ty,
};

/// facade の feature。
const FEATURES: [&str; 2] = ["codec", "match"];

/// 宣言を検査する。食い違いをすべて集めて返す。
pub fn check(ops: &[&OpSpec], enums: &[&EnumSpec]) -> Result<(), String> {
    let mut errors = Vec::new();
    let mut names = BTreeSet::new();
    for op in ops {
        if !names.insert(op.name) {
            errors.push(format!("{}: declared twice", op.name));
        }
        check_op(op, enums, &mut |msg| {
            errors.push(format!("{}: {msg}", op.name))
        });
    }
    let mut wire = BTreeSet::new();
    for e in enums {
        if !wire.insert(e.wire) {
            errors.push(format!(
                "enum {}: wire name {} is used twice",
                e.name, e.wire
            ));
        }
        let mut values = BTreeSet::new();
        for v in e.variants {
            if !values.insert(v.name) || !is_snake(v.name) {
                errors.push(format!(
                    "enum {}: bad or repeated value {:?}",
                    e.name, v.name
                ));
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the operation declarations are inconsistent:\n  {}",
            errors.join("\n  ")
        ))
    }
}

fn check_op(op: &OpSpec, enums: &[&EnumSpec], err: &mut dyn FnMut(String)) {
    if !is_snake(op.name) {
        err("the name must be snake_case".into());
    }
    match op.facade {
        Facade::Ext if op.receiver != Receiver::Image => {
            err("ImageExt methods need an image receiver".into());
        }
        Facade::Inherent if !matches!(op.call, Call::Method(_)) => {
            err("an inherent method must be called as a method".into());
        }
        _ => {}
    }
    if matches!(op.call, Call::Method(_)) && op.receiver != Receiver::Image {
        err("a method call needs an image receiver".into());
    }
    if let Some(f) = op.feature
        && !FEATURES.contains(&f)
    {
        err(format!("unknown feature {f:?}"));
    }

    // 引数
    let mut arg_names = BTreeSet::new();
    let mut param_names = BTreeSet::new();
    let mut seen_optional = false;
    for arg in op.args {
        if !arg_names.insert(arg.name) {
            err(format!("argument {} is declared twice", arg.name));
        }
        if arg.optional {
            seen_optional = true;
            if arg.default.is_none() && !derives_default(arg) {
                err(format!(
                    "optional argument {} needs a default (`default`, or a single param with a \
                     default)",
                    arg.name
                ));
            }
        } else if seen_optional {
            err(format!(
                "required argument {} comes after an optional one",
                arg.name
            ));
        }
        match arg.build {
            Build::Single => {
                if arg.params.len() != 1 {
                    err(format!(
                        "argument {} is Single but has {} params",
                        arg.name,
                        arg.params.len()
                    ));
                }
                if arg.params.iter().any(|p| p.get.is_some()) {
                    err(format!(
                        "the param of Single argument {} must not have `get`",
                        arg.name
                    ));
                }
            }
            Build::Expr(_) => {
                if arg.params.is_empty() {
                    err(format!("argument {} has no params", arg.name));
                }
                for p in arg.params {
                    if p.get.is_none() {
                        err(format!(
                            "param {} needs `get` (argument {} is built by an expression)",
                            p.name, arg.name
                        ));
                    }
                }
            }
        }
        for p in arg.params {
            if !param_names.insert(p.name) {
                err(format!("param {} is declared twice", p.name));
            }
            check_param(p, enums, err);
        }
    }

    for name in op.any_of {
        match op.params().find(|p| p.name == *name) {
            None => err(format!("any_of names unknown param {name}")),
            Some(p) if !matches!(p.presence, Presence::Optional { .. }) => {
                err(format!("any_of param {name} must be optional"));
            }
            Some(_) => {}
        }
    }

    // Pipeline
    if op.pipeline {
        if op.receiver != Receiver::Image || op.returns.rust != IMAGE {
            err("pipeline operations take one image and return one image".into());
        }
        for arg in op.args {
            if matches!(arg.ty, RustTy::Ref(_) | RustTy::Path) {
                err(format!(
                    "argument {} cannot be stored in a pipeline",
                    arg.name
                ));
            }
        }
        for p in op.params() {
            if !p.ty.is_wire() {
                err(format!(
                    "param {} cannot be written in pipeline JSON",
                    p.name
                ));
            }
            match p.presence {
                Presence::TriState(_) => {
                    err(format!(
                        "param {}: three-state params are not in pipeline v1",
                        p.name
                    ));
                }
                Presence::Optional { .. } if matches!(p.ty, Ty::F64 | Ty::F64List | Ty::Points) => {
                    err(format!(
                        "param {}: optional numbers are not supported in pipeline v1 yet",
                        p.name
                    ));
                }
                _ => {}
            }
        }
        match op.example {
            Some(ex) if ex.starts_with(&format!(r#"{{"op": "{}""#, op.name)) => {}
            _ => err(format!(
                r#"pipeline operations need an example starting with {{"op": "{}""#,
                op.name
            )),
        }
    } else if op.example.is_some() {
        err("only pipeline operations have a JSON example".into());
    }
}

/// 既定値を param から導けるか。
fn derives_default(arg: &crate::spec::Arg) -> bool {
    matches!(arg.build, Build::Single)
        && arg.params.len() == 1
        && !matches!(arg.params[0].presence, Presence::Required)
}

fn check_param(p: &Param, enums: &[&EnumSpec], err: &mut dyn FnMut(String)) {
    if !is_snake(p.name) {
        err(format!("param {} must be snake_case", p.name));
    }
    if let Ty::Enum(e) = p.ty
        && !enums.iter().any(|x| x.name == e.name)
    {
        err(format!(
            "param {}: enum {} is not listed in ops::enums()",
            p.name, e.name
        ));
    }
    if let Presence::TriState(t) = p.presence {
        let prefix = format!("{}::", t.rust);
        if ![t.omitted_rust, t.null_rust, t.value_rust]
            .iter()
            .all(|v| v.starts_with(&prefix))
        {
            err(format!(
                "param {}: the three states must be values of {}",
                p.name, t.rust
            ));
        }
        if t.value_rust.matches("{}").count() != 1 {
            err(format!(
                "param {}: value_rust needs one `{{}}` for the value",
                p.name
            ));
        }
    }
    if let Presence::Default(lit) = p.presence {
        let ok = match (lit, p.ty) {
            (Lit::Bool(_), Ty::Bool) => true,
            (Lit::Int(n), Ty::U8) => (0..=255).contains(&n),
            (Lit::Int(n), Ty::U32 | Ty::U64 | Ty::Usize) => n >= 0,
            (Lit::Int(_), Ty::I32) => true,
            (Lit::Float(_), Ty::F64) => true,
            (Lit::FloatList(_), Ty::F64List) => true,
            (Lit::Str(s), Ty::Enum(e)) => e.variants.iter().any(|v| v.name == s),
            (Lit::Str(s), Ty::Channels) => matches!(s, "color" | "all" | "alpha"),
            (Lit::Str(s), Ty::Mask) => matches!(s, "alpha" | "off"),
            _ => false,
        };
        if !ok {
            err(format!(
                "param {}: the default does not fit the type",
                p.name
            ));
        }
    }
}

fn is_snake(s: &str) -> bool {
    !s.is_empty()
        && s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}
