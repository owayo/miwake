//! 宣言の検査。生成する前に、宣言どうしの食い違いを見つける。
//!
//! 宣言と Rust の関数の型の食い違いは、ここではなく生成したコードのコンパイルで見つける。

use std::collections::BTreeSet;

use crate::spec::{
    Arg, Build, Call, EnumSpec, Facade, IMAGE, Lit, OpSpec, Param, Presence, Receiver, RustTy, Ty,
};

/// facade の feature。
const FEATURES: [&str; 2] = ["codec", "match"];

/// 宣言を検査する。食い違いをすべて集めて返す。
pub fn check(ops: &[&OpSpec], enums: &[&EnumSpec]) -> Result<(), String> {
    let mut errors = Vec::new();
    // 操作と列挙はリファレンスの見出しを共有する。
    let mut names = BTreeSet::from(["channels", "rect"]);
    for op in ops {
        if !names.insert(op.name) {
            errors.push(format!("{}: declared twice", op.name));
        }
        check_op(op, enums, &mut |msg| {
            errors.push(format!("{}: {msg}", op.name))
        });
    }
    // 列挙名はそのまま JSON Schema の $defs にも入る。
    let mut defs = BTreeSet::from([String::from("op")]);
    for op in ops.iter().filter(|op| op.pipeline) {
        defs.insert(format!("op_{}", op.name));
    }
    let mut wire = BTreeSet::new();
    for e in enums {
        if !names.insert(e.name) || defs.contains(e.name) {
            errors.push(format!("enum {}: public name is already used", e.name));
        }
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

/// 操作 1 つを検査する。名前と呼び方、引数、any_of、Pipeline の順に、見つけた食い違いを `err` に
/// 渡す。
fn check_op(op: &OpSpec, enums: &[&EnumSpec], err: &mut dyn FnMut(String)) {
    check_shape(op, err);
    check_args(op, enums, err);
    check_any_of(op, err);
    check_pipeline(op, err);
}

/// 名前と呼び方 (facade での形、受け手、呼ぶ関数、feature)。
fn check_shape(op: &OpSpec, err: &mut dyn FnMut(String)) {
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
}

/// Rust の引数と param。引数ごとに、名前の重なり、省略できる引数の並びと既定値、組み立て方、
/// param (名前の重なりと、param ごとの検査) の順に見る。
fn check_args(op: &OpSpec, enums: &[&EnumSpec], err: &mut dyn FnMut(String)) {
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
        if arg.default.is_some() && derives_default(arg) {
            err(format!(
                "Single argument {} must omit `default` when its param supplies one",
                arg.name
            ));
        }
        check_build(arg, err);
        for p in arg.params {
            if !param_names.insert(p.name) {
                err(format!("param {} is declared twice", p.name));
            }
            check_param(p, enums, err);
        }
    }
}

/// 引数の組み立て方 (`Build`) と param が合うか。`Single` は `get` の無い param 1 つ、`Expr` は
/// どれも `get` を持つ 1 つ以上の param から作る。
fn check_build(arg: &Arg, err: &mut dyn FnMut(String)) {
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
}

/// `any_of` の名前が、操作の省略できる param を指すか (並びの順に見る)。
fn check_any_of(op: &OpSpec, err: &mut dyn FnMut(String)) {
    for name in op.any_of {
        match op.param(name) {
            None => err(format!("any_of names unknown param {name}")),
            Some(p) if !matches!(p.presence, Presence::Optional { .. }) => {
                err(format!("any_of param {name} must be optional"));
            }
            Some(_) => {}
        }
    }
}

/// Pipeline に載る操作が、画像 1 枚を受けて画像 1 枚を返すか、引数を Pipeline の操作に持たせ
/// られるか、param を JSON (版 1) に書けるか、例を持つかを、この順に見る。Pipeline に載らない
/// 操作は、例を持たないか。
fn check_pipeline(op: &OpSpec, err: &mut dyn FnMut(String)) {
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
fn derives_default(arg: &Arg) -> bool {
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

#[cfg(test)]
mod tests {
    //! 誤った宣言を弾くことと、エラーの文と出る順を確かめる。生成物の突き合わせ
    //! (`cargo xtask codegen --check`) は正しい宣言しか通らないので、ここでしか確かめられない。

    use super::*;
    use crate::ops::{IMAGE_RESULT, param, single};
    use crate::spec::{Arg, Category, Doc, Returns, TriState, Variant, doc};

    /// 検査が読まない説明に置く、空の説明。
    const NO_DOC: Doc = doc("", "");

    /// `u32` の param。
    const fn int(name: &'static str, presence: Presence) -> Param {
        param(name, Ty::U32, presence, NO_DOC)
    }

    /// `u32` の param 1 つをそのまま使う引数。
    const fn int_arg(name: &'static str, optional: bool, params: &'static [Param]) -> Arg {
        single(name, RustTy::Copy("u32"), optional, params)
    }

    /// 式で作る必須の引数。
    const fn built(name: &'static str, params: &'static [Param]) -> Arg {
        Arg {
            name,
            ty: RustTy::Copy("(u32, u32)"),
            optional: false,
            default: None,
            build: Build::Expr("(a, b)"),
            params,
        }
    }

    /// 名前と値だけを決めた列挙 (Rust の型は検査が読まない)。
    const fn kind(
        name: &'static str,
        wire: &'static str,
        variants: &'static [Variant],
    ) -> EnumSpec {
        EnumSpec {
            name,
            rust: "x::Kind",
            wire,
            doc: NO_DOC,
            variants,
        }
    }

    /// 公開名だけを決めた列挙の値。
    const fn value(name: &'static str) -> Variant {
        Variant {
            name,
            rust: "One",
            doc: NO_DOC,
        }
    }

    /// 3 つの状態。省略したときの値は正しく、null のときの値と、値があるときの値を引数で決める。
    const fn states(null_rust: &'static str, value_rust: &'static str) -> TriState {
        TriState {
            rust: "x::Level",
            omitted: NO_DOC,
            omitted_rust: "x::Level::Default",
            null: NO_DOC,
            null_rust,
            value_rust,
        }
    }

    /// 必須の `u32` の param `amount` をそのまま使う引数。
    const AMOUNT: Arg = int_arg("amount", false, &[int("amount", Presence::Required)]);

    /// 正しい最小の宣言。画像を受けて画像を返し、Pipeline に載る。
    const BASE: OpSpec = OpSpec {
        name: "sample",
        category: Category::Geometry,
        doc: NO_DOC,
        receiver: Receiver::Image,
        args: &[AMOUNT],
        returns: IMAGE_RESULT,
        call: Call::Function("miwake_ops::sample"),
        facade: Facade::Ext,
        pipeline: true,
        feature: None,
        any_of: &[],
        example: Some(r#"{"op": "sample", "amount": 1}"#),
    };

    /// Pipeline に載らない形の、正しい最小の宣言。
    const PLAIN: OpSpec = OpSpec {
        pipeline: false,
        example: None,
        ..BASE
    };

    /// 試験で `ops::enums()` に並べるかどうかを決める列挙。
    const UNLISTED: EnumSpec = kind("unlisted", "UnlistedV1", &[value("one")]);

    /// 検査のエラーの行を、出た順に返す (食い違いが無ければ空)。頭の行と行の字下げも確かめる。
    fn errors(ops: &[&OpSpec], enums: &[&EnumSpec]) -> Vec<String> {
        let Err(text) = check(ops, enums) else {
            return Vec::new();
        };
        let mut lines = text.lines();
        assert_eq!(
            lines.next(),
            Some("the operation declarations are inconsistent:")
        );
        lines
            .map(|l| {
                l.strip_prefix("  ")
                    .expect("each error is indented by two spaces")
                    .to_string()
            })
            .collect()
    }

    /// 操作 1 つのエラーの行。
    fn errors_of(op: &OpSpec) -> Vec<String> {
        errors(&[op], &[])
    }

    #[test]
    fn the_minimal_declarations_are_consistent() {
        assert_eq!(check(&[&BASE], &[]), Ok(()));
        assert_eq!(check(&[&PLAIN], &[]), Ok(()));
    }

    #[test]
    fn the_real_declarations_are_consistent() {
        assert_eq!(check(&crate::ops::all(), &crate::ops::enums()), Ok(()));
    }

    #[test]
    fn public_names_are_unique_in_the_schema_and_reference() {
        const VALUES: &[Variant] = &[value("two")];
        for name in ["rect", "channels", "op", "op_sample", "sample", "unlisted"] {
            let other = kind(name, "OtherV1", VALUES);
            assert_eq!(
                errors(&[&BASE], &[&UNLISTED, &other]),
                [format!("enum {name}: public name is already used")]
            );
        }
        for name in ["rect", "channels"] {
            let op = OpSpec { name, ..PLAIN };
            assert_eq!(errors_of(&op), [format!("{name}: declared twice")]);
        }
    }

    #[test]
    fn the_name_and_the_call_are_checked() {
        const NAME: OpSpec = OpSpec {
            name: "Sample",
            example: Some(r#"{"op": "Sample", "amount": 1}"#),
            ..BASE
        };
        assert_eq!(errors_of(&NAME), ["Sample: the name must be snake_case"]);

        const EXT: OpSpec = OpSpec {
            receiver: Receiver::Module,
            ..PLAIN
        };
        assert_eq!(
            errors_of(&EXT),
            ["sample: ImageExt methods need an image receiver"]
        );

        const INHERENT: OpSpec = OpSpec {
            facade: Facade::Inherent,
            ..BASE
        };
        assert_eq!(
            errors_of(&INHERENT),
            ["sample: an inherent method must be called as a method"]
        );

        const METHOD: OpSpec = OpSpec {
            receiver: Receiver::Module,
            facade: Facade::Manual,
            call: Call::Method("sample"),
            ..PLAIN
        };
        assert_eq!(
            errors_of(&METHOD),
            ["sample: a method call needs an image receiver"]
        );

        const FEATURE: OpSpec = OpSpec {
            feature: Some("gpu"),
            ..BASE
        };
        assert_eq!(errors_of(&FEATURE), ["sample: unknown feature \"gpu\""]);
        const CODEC: OpSpec = OpSpec {
            feature: Some("codec"),
            ..BASE
        };
        assert_eq!(check(&[&CODEC], &[]), Ok(()));
    }

    #[test]
    fn the_arguments_are_checked() {
        // 名前の重なる引数
        const TWICE: OpSpec = OpSpec {
            args: &[
                AMOUNT,
                int_arg("amount", false, &[int("extra", Presence::Required)]),
            ],
            ..BASE
        };
        assert_eq!(
            errors_of(&TWICE),
            ["sample: argument amount is declared twice"]
        );

        // 省略できるのに、既定値を導けない引数
        const NO_DEFAULT: OpSpec = OpSpec {
            args: &[int_arg(
                "amount",
                true,
                &[int("amount", Presence::Required)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&NO_DEFAULT),
            [
                "sample: optional argument amount needs a default (`default`, or a single param \
                 with a default)"
            ]
        );
        // `default` を書けば、param が必須でも通る
        const WRITTEN_DEFAULT: OpSpec = OpSpec {
            args: &[Arg {
                default: Some("0"),
                ..int_arg("amount", true, &[int("amount", Presence::Required)])
            }],
            ..BASE
        };
        assert_eq!(check(&[&WRITTEN_DEFAULT], &[]), Ok(()));

        // 省略できる引数の後ろにある必須の引数
        const LATE: OpSpec = OpSpec {
            args: &[
                int_arg(
                    "first",
                    true,
                    &[int("first", Presence::Default(Lit::Int(0)))],
                ),
                int_arg("second", false, &[int("second", Presence::Required)]),
            ],
            ..BASE
        };
        assert_eq!(
            errors_of(&LATE),
            ["sample: required argument second comes after an optional one"]
        );
    }

    #[test]
    fn a_single_argument_must_not_repeat_or_override_its_param_default() {
        const ARG: Arg = int_arg(
            "amount",
            true,
            &[int("amount", Presence::Default(Lit::Int(1)))],
        );
        const DIFFERENT: OpSpec = OpSpec {
            args: &[Arg {
                default: Some("2"),
                ..ARG
            }],
            ..BASE
        };
        const SAME: OpSpec = OpSpec {
            args: &[Arg {
                default: Some("1"),
                ..ARG
            }],
            ..BASE
        };
        for op in [&DIFFERENT, &SAME] {
            assert_eq!(
                errors_of(op),
                ["sample: Single argument amount must omit `default` when its param supplies one"]
            );
        }
    }

    #[test]
    fn the_way_an_argument_is_built_is_checked() {
        // Single: param はちょうど 1 つで、`get` を持たない
        const PAIR: OpSpec = OpSpec {
            args: &[single(
                "pair",
                RustTy::Copy("(u32, u32)"),
                false,
                &[int("a", Presence::Required), int("b", Presence::Required)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&PAIR),
            ["sample: argument pair is Single but has 2 params"]
        );
        const NOTHING: OpSpec = OpSpec {
            args: &[int_arg("nothing", false, &[])],
            ..BASE
        };
        assert_eq!(
            errors_of(&NOTHING),
            ["sample: argument nothing is Single but has 0 params"]
        );
        const GET: OpSpec = OpSpec {
            args: &[int_arg(
                "amount",
                false,
                &[Param {
                    get: Some("amount"),
                    ..int("amount", Presence::Required)
                }],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&GET),
            ["sample: the param of Single argument amount must not have `get`"]
        );

        // Expr: param が 1 つ以上あり、どれも `get` を持つ
        const EMPTY: OpSpec = OpSpec {
            args: &[built("pair", &[])],
            ..BASE
        };
        assert_eq!(errors_of(&EMPTY), ["sample: argument pair has no params"]);
        const NO_GET: OpSpec = OpSpec {
            args: &[built(
                "pair",
                &[
                    Param {
                        get: Some("pair.0"),
                        ..int("a", Presence::Required)
                    },
                    int("b", Presence::Required),
                ],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&NO_GET),
            ["sample: param b needs `get` (argument pair is built by an expression)"]
        );
    }

    #[test]
    fn the_params_are_checked() {
        // 名前の重なる param (引数の名前は違う)
        const TWICE: OpSpec = OpSpec {
            args: &[
                AMOUNT,
                int_arg("other", false, &[int("amount", Presence::Required)]),
            ],
            ..BASE
        };
        assert_eq!(
            errors_of(&TWICE),
            ["sample: param amount is declared twice"]
        );

        const NAME: OpSpec = OpSpec {
            args: &[int_arg(
                "amount",
                false,
                &[int("Amount", Presence::Required)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&NAME),
            ["sample: param Amount must be snake_case"]
        );

        // `ops::enums()` に無い列挙
        const ENUM: OpSpec = OpSpec {
            args: &[single(
                "kind",
                RustTy::Copy("x::Kind"),
                false,
                &[param(
                    "kind",
                    Ty::Enum(&UNLISTED),
                    Presence::Required,
                    NO_DOC,
                )],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&ENUM),
            ["sample: param kind: enum unlisted is not listed in ops::enums()"]
        );
        assert_eq!(check(&[&ENUM], &[&UNLISTED]), Ok(()));
    }

    /// 3 つの状態を持つ param 1 つの、Pipeline に載らない操作のエラー。
    fn tri_state_errors(states: &'static TriState) -> Vec<String> {
        let params: &'static [Param] = Box::leak(Box::new([param(
            "level",
            Ty::F64,
            Presence::TriState(states),
            NO_DOC,
        )]));
        let args: &'static [Arg] = Box::leak(Box::new([single(
            "level",
            RustTy::Copy("x::Level"),
            true,
            params,
        )]));
        errors_of(&OpSpec { args, ..PLAIN })
    }

    #[test]
    fn the_three_states_are_values_of_one_type() {
        const GOOD: TriState = states("x::Level::Off", "x::Level::Value({})");
        assert_eq!(tri_state_errors(&GOOD), [] as [&str; 0]);

        const OTHER_TYPE: TriState = states("y::Level::Off", "x::Level::Value({})");
        assert_eq!(
            tri_state_errors(&OTHER_TYPE),
            ["sample: param level: the three states must be values of x::Level"]
        );

        const NO_VALUE: TriState = states("x::Level::Off", "x::Level::Value");
        assert_eq!(
            tri_state_errors(&NO_VALUE),
            ["sample: param level: value_rust needs one `{}` for the value"]
        );
        const TWO_VALUES: TriState = states("x::Level::Off", "x::Level::Value({}, {})");
        assert_eq!(
            tri_state_errors(&TWO_VALUES),
            ["sample: param level: value_rust needs one `{}` for the value"]
        );

        // 型の食い違いが先、`{}` の数が後
        const BOTH: TriState = states("x::Level::Off", "Value");
        assert_eq!(
            tri_state_errors(&BOTH),
            [
                "sample: param level: the three states must be values of x::Level",
                "sample: param level: value_rust needs one `{}` for the value"
            ]
        );
    }

    /// 既定値のある param 1 つの、Pipeline に載らない操作のエラー。
    fn default_errors(ty: Ty, lit: Lit) -> Vec<String> {
        let params: &'static [Param] = Box::leak(Box::new([param(
            "value",
            ty,
            Presence::Default(lit),
            NO_DOC,
        )]));
        let args: &'static [Arg] =
            Box::leak(Box::new([single("value", RustTy::Copy("T"), true, params)]));
        errors(&[&OpSpec { args, ..PLAIN }], &[&UNLISTED])
    }

    #[test]
    fn a_default_fits_the_type_of_its_param() {
        let fits = [
            (Ty::Bool, Lit::Bool(true)),
            (Ty::U8, Lit::Int(0)),
            (Ty::U8, Lit::Int(255)),
            (Ty::U32, Lit::Int(0)),
            (Ty::U64, Lit::Int(i64::MAX)),
            (Ty::Usize, Lit::Int(1)),
            (Ty::I32, Lit::Int(-1)),
            (Ty::F64, Lit::Float(0.5)),
            (Ty::F64List, Lit::FloatList(&[0.0])),
            (Ty::Enum(&UNLISTED), Lit::Str("one")),
            (Ty::Channels, Lit::Str("color")),
            (Ty::Channels, Lit::Str("all")),
            (Ty::Channels, Lit::Str("alpha")),
            (Ty::Mask, Lit::Str("alpha")),
            (Ty::Mask, Lit::Str("off")),
        ];
        for (ty, lit) in fits {
            assert_eq!(default_errors(ty, lit), [] as [&str; 0], "{ty:?} {lit:?}");
        }
        let misfits = [
            (Ty::Bool, Lit::Int(1)),
            (Ty::U8, Lit::Int(-1)),
            (Ty::U8, Lit::Int(256)),
            (Ty::U32, Lit::Int(-1)),
            (Ty::U32, Lit::Float(1.0)),
            (Ty::F64, Lit::Int(1)),
            (Ty::F64List, Lit::Float(0.0)),
            (Ty::Points, Lit::FloatList(&[])),
            (Ty::Rect, Lit::Int(0)),
            (Ty::Enum(&UNLISTED), Lit::Str("two")),
            (Ty::Channels, Lit::Str("gray")),
            (Ty::Mask, Lit::Str("on")),
            (Ty::Seconds, Lit::Float(1.0)),
        ];
        for (ty, lit) in misfits {
            assert_eq!(
                default_errors(ty, lit),
                ["sample: param value: the default does not fit the type"],
                "{ty:?} {lit:?}"
            );
        }
    }

    #[test]
    fn any_of_names_optional_params() {
        const UNKNOWN: OpSpec = OpSpec {
            any_of: &["missing"],
            ..BASE
        };
        assert_eq!(
            errors_of(&UNKNOWN),
            ["sample: any_of names unknown param missing"]
        );

        const REQUIRED: OpSpec = OpSpec {
            any_of: &["amount"],
            ..BASE
        };
        assert_eq!(
            errors_of(&REQUIRED),
            ["sample: any_of param amount must be optional"]
        );

        const OPTIONAL: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Copy("Option<u32>"),
                false,
                &[int("amount", Presence::Optional { absent: NO_DOC })],
            )],
            any_of: &["amount"],
            ..BASE
        };
        assert_eq!(check(&[&OPTIONAL], &[]), Ok(()));
    }

    #[test]
    fn pipeline_operations_take_and_return_one_image() {
        const MODULE: OpSpec = OpSpec {
            receiver: Receiver::Module,
            facade: Facade::Manual,
            ..BASE
        };
        assert_eq!(
            errors_of(&MODULE),
            ["sample: pipeline operations take one image and return one image"]
        );

        const NUMBER: OpSpec = OpSpec {
            returns: Returns {
                rust: "u32",
                fallible: true,
                doc: NO_DOC,
            },
            ..BASE
        };
        assert_eq!(
            errors_of(&NUMBER),
            ["sample: pipeline operations take one image and return one image"]
        );
    }

    #[test]
    fn pipeline_operations_store_their_arguments() {
        const BORROWED: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Ref("u32"),
                false,
                &[int("amount", Presence::Required)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&BORROWED),
            ["sample: argument amount cannot be stored in a pipeline"]
        );
        // Pipeline に載らなければ通る
        const BORROWED_PLAIN: OpSpec = OpSpec {
            pipeline: false,
            example: None,
            ..BORROWED
        };
        assert_eq!(check(&[&BORROWED_PLAIN], &[]), Ok(()));

        const PATH: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Path,
                false,
                &[int("amount", Presence::Required)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&PATH),
            ["sample: argument amount cannot be stored in a pipeline"]
        );
    }

    #[test]
    fn pipeline_params_are_written_in_json() {
        // JSON に書けない型
        const SECONDS: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Copy("std::time::Duration"),
                false,
                &[param("amount", Ty::Seconds, Presence::Required, NO_DOC)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&SECONDS),
            ["sample: param amount cannot be written in pipeline JSON"]
        );
        // 引数の型のエラーが先、param の型のエラーが後
        const IMAGE: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Ref("miwake_core::Image"),
                false,
                &[param("amount", Ty::Image, Presence::Required, NO_DOC)],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&IMAGE),
            [
                "sample: argument amount cannot be stored in a pipeline",
                "sample: param amount cannot be written in pipeline JSON"
            ]
        );

        // 3 つの状態を持つ param
        const STATES: TriState = states("x::Level::Off", "x::Level::Value({})");
        const TRI_STATE: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Copy("x::Level"),
                true,
                &[param(
                    "amount",
                    Ty::F64,
                    Presence::TriState(&STATES),
                    NO_DOC,
                )],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&TRI_STATE),
            ["sample: param amount: three-state params are not in pipeline v1"]
        );

        // 省略できる数。整数は通る
        const OPTIONAL_NUMBER: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Copy("Option<f64>"),
                true,
                &[param(
                    "amount",
                    Ty::F64,
                    Presence::Optional { absent: NO_DOC },
                    NO_DOC,
                )],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&OPTIONAL_NUMBER),
            ["sample: param amount: optional numbers are not supported in pipeline v1 yet"]
        );
        const OPTIONAL_LIST: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::OptSlice("f64"),
                true,
                &[param(
                    "amount",
                    Ty::F64List,
                    Presence::Optional { absent: NO_DOC },
                    NO_DOC,
                )],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&OPTIONAL_LIST),
            ["sample: param amount: optional numbers are not supported in pipeline v1 yet"]
        );
        const OPTIONAL_POINTS: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::OptSlice("(f64, f64)"),
                true,
                &[param(
                    "amount",
                    Ty::Points,
                    Presence::Optional { absent: NO_DOC },
                    NO_DOC,
                )],
            )],
            ..BASE
        };
        assert_eq!(
            errors_of(&OPTIONAL_POINTS),
            ["sample: param amount: optional numbers are not supported in pipeline v1 yet"]
        );
        const OPTIONAL_INTEGER: OpSpec = OpSpec {
            args: &[single(
                "amount",
                RustTy::Copy("Option<u32>"),
                true,
                &[int("amount", Presence::Optional { absent: NO_DOC })],
            )],
            ..BASE
        };
        assert_eq!(check(&[&OPTIONAL_INTEGER], &[]), Ok(()));
    }

    #[test]
    fn only_pipeline_operations_have_an_example() {
        const NO_EXAMPLE: OpSpec = OpSpec {
            example: None,
            ..BASE
        };
        assert_eq!(
            errors_of(&NO_EXAMPLE),
            [r#"sample: pipeline operations need an example starting with {"op": "sample""#]
        );

        // ほかの操作の例
        const OTHER_EXAMPLE: OpSpec = OpSpec {
            example: Some(r#"{"op": "samples", "amount": 1}"#),
            ..BASE
        };
        assert_eq!(
            errors_of(&OTHER_EXAMPLE),
            [r#"sample: pipeline operations need an example starting with {"op": "sample""#]
        );

        const STRAY_EXAMPLE: OpSpec = OpSpec {
            pipeline: false,
            ..BASE
        };
        assert_eq!(
            errors_of(&STRAY_EXAMPLE),
            ["sample: only pipeline operations have a JSON example"]
        );
    }

    /// どの段階の検査にも違反する宣言。名前は snake_case でなく、ImageExt のメソッドなのに受け手が
    /// 無く、メソッドで呼ぶのに受け手が無く、feature を知らない。
    const TANGLED: OpSpec = OpSpec {
        name: "Tangled",
        category: Category::Geometry,
        doc: NO_DOC,
        receiver: Receiver::Module,
        args: &[
            // 省略できるのに既定値を導けない。Single なのに param が 2 つあり、片方は `get` を持つ
            Arg {
                name: "size",
                ty: RustTy::Copy("(u32, u32)"),
                optional: true,
                default: None,
                build: Build::Single,
                params: &[
                    Param {
                        get: Some("size.0"),
                        ..int("width", Presence::Required)
                    },
                    int("Height", Presence::Default(Lit::Int(-1))),
                ],
            },
            // 名前が重なり、省略できる引数の後ろにある。式で作るのに `get` の無い param があり、
            // param の名前も前の引数と重なる
            Arg {
                name: "size",
                ty: RustTy::Ref("x::Options"),
                optional: false,
                default: None,
                build: Build::Expr("x::Options { width, level, kind }"),
                params: &[
                    param(
                        "width",
                        Ty::F64,
                        Presence::Optional { absent: NO_DOC },
                        NO_DOC,
                    ),
                    Param {
                        get: Some("size.level"),
                        ..param("level", Ty::Seconds, Presence::TriState(&LOOSE), NO_DOC)
                    },
                    Param {
                        get: Some("size.kind"),
                        ..param(
                            "kind",
                            Ty::Enum(&UNLISTED),
                            Presence::Default(Lit::Str("two")),
                            NO_DOC,
                        )
                    },
                ],
            },
            // 式で作るのに param が無い
            Arg {
                name: "empty",
                ty: RustTy::Path,
                optional: false,
                default: None,
                build: Build::Expr("unused"),
                params: &[],
            },
        ],
        returns: IMAGE_RESULT,
        call: Call::Method("tangled"),
        facade: Facade::Ext,
        pipeline: true,
        feature: Some("gpu"),
        any_of: &["missing", "width", "level"],
        example: Some(r#"{"op": "other"}"#),
    };

    /// 型の違う値と、`{}` の無い値を持つ 3 つの状態。
    const LOOSE: TriState = states("y::Level::Off", "x::Level::Value");

    /// [`TANGLED`] のエラー。名前と呼び方、引数 (引数ごとに、引数そのもの、組み立て方、param の
    /// 順)、any_of、Pipeline の順に出る。
    const TANGLED_ERRORS: [&str; 29] = [
        // 名前と呼び方
        "Tangled: the name must be snake_case",
        "Tangled: ImageExt methods need an image receiver",
        "Tangled: a method call needs an image receiver",
        "Tangled: unknown feature \"gpu\"",
        // 1 つ目の引数
        "Tangled: optional argument size needs a default (`default`, or a single param with a \
         default)",
        "Tangled: argument size is Single but has 2 params",
        "Tangled: the param of Single argument size must not have `get`",
        "Tangled: param Height must be snake_case",
        "Tangled: param Height: the default does not fit the type",
        // 2 つ目の引数
        "Tangled: argument size is declared twice",
        "Tangled: required argument size comes after an optional one",
        "Tangled: param width needs `get` (argument size is built by an expression)",
        "Tangled: param width is declared twice",
        "Tangled: param level: the three states must be values of x::Level",
        "Tangled: param level: value_rust needs one `{}` for the value",
        "Tangled: param kind: enum unlisted is not listed in ops::enums()",
        "Tangled: param kind: the default does not fit the type",
        // 3 つ目の引数
        "Tangled: required argument empty comes after an optional one",
        "Tangled: argument empty has no params",
        // any_of。名前の重なる param は、先に宣言した方 (必須の `width`) を見る
        "Tangled: any_of names unknown param missing",
        "Tangled: any_of param width must be optional",
        "Tangled: any_of param level must be optional",
        // Pipeline。引数、param、例の順
        "Tangled: pipeline operations take one image and return one image",
        "Tangled: argument size cannot be stored in a pipeline",
        "Tangled: argument empty cannot be stored in a pipeline",
        "Tangled: param width: optional numbers are not supported in pipeline v1 yet",
        "Tangled: param level cannot be written in pipeline JSON",
        "Tangled: param level: three-state params are not in pipeline v1",
        "Tangled: pipeline operations need an example starting with {\"op\": \"Tangled\"",
    ];

    /// 違反をすべて、検査の順に、頭の行の後に 1 行ずつ字下げして返す。
    #[test]
    fn violations_are_reported_in_the_order_of_the_checks() {
        assert_eq!(
            check(&[&TANGLED], &[]),
            Err(format!(
                "the operation declarations are inconsistent:\n  {}",
                TANGLED_ERRORS.join("\n  ")
            ))
        );
    }

    /// Pipeline に載らない操作でも、呼び方、引数、any_of、例の順に出る。[`TANGLED`] では出ない
    /// 2 つ (Image のメソッドの呼び方と、Pipeline に載らない操作の例) の位置を確かめる。
    #[test]
    fn violations_off_the_pipeline_are_reported_in_the_order_of_the_checks() {
        const ASTRAY: OpSpec = OpSpec {
            facade: Facade::Inherent,
            args: &[AMOUNT, AMOUNT],
            any_of: &["missing"],
            pipeline: false,
            ..BASE
        };
        assert_eq!(
            errors_of(&ASTRAY),
            [
                "sample: an inherent method must be called as a method",
                "sample: argument amount is declared twice",
                "sample: param amount is declared twice",
                "sample: any_of names unknown param missing",
                "sample: only pipeline operations have a JSON example",
            ]
        );
    }

    /// 操作は宣言の順に出て、重なる名前は、その操作のエラーの前に出る。正しい操作は何も出さない。
    /// 列挙は操作の後に、宣言の順に出る。
    #[test]
    fn operations_are_reported_in_order_and_enums_last() {
        const STRAY: OpSpec = OpSpec {
            name: "stray",
            pipeline: false,
            ..BASE
        };
        const FIRST: EnumSpec = kind(
            "first",
            "SharedV1",
            &[value("one"), value("one"), value("Two")],
        );
        const SECOND: EnumSpec = kind("second", "SharedV1", &[value("")]);
        let stray = "stray: only pipeline operations have a JSON example";
        let mut expected = vec![stray];
        expected.extend(TANGLED_ERRORS);
        expected.extend([
            "stray: declared twice",
            stray,
            "enum first: bad or repeated value \"one\"",
            "enum first: bad or repeated value \"Two\"",
            "enum second: wire name SharedV1 is used twice",
            "enum second: bad or repeated value \"\"",
        ]);
        assert_eq!(
            errors(&[&STRAY, &TANGLED, &BASE, &STRAY], &[&FIRST, &SECOND]),
            expected
        );
    }
}
