//! Pipeline の JSON 版 1 の JSON Schema (draft 2020-12)。

use super::json::J;
use super::{MARK, bound_number, float, pipeline_enums};
use crate::spec::{Bound, EnumSpec, Lit, OpSpec, Param, Presence, Range, Ty};

/// JSON Schema を作る。
pub fn pipeline_v1(ops: &[&OpSpec], enums: &[&EnumSpec]) -> String {
    let pops: Vec<&OpSpec> = ops.iter().copied().filter(|o| o.pipeline).collect();
    let uses = |f: fn(Ty) -> bool| pops.iter().flat_map(|o| o.params()).any(|p| f(p.ty));

    let mut defs = J::obj([(
        "op",
        J::obj([
            ("description", J::s("One operation, chosen by `op`.")),
            (
                "oneOf",
                J::Arr(
                    pops.iter()
                        .map(|o| reference(&format!("op_{}", o.name)))
                        .collect(),
                ),
            ),
        ]),
    )]);
    for op in &pops {
        defs.push(&format!("op_{}", op.name), op_schema(op));
    }
    if uses(|t| matches!(t, Ty::Channels)) {
        defs.push("channels", channels_schema());
    }
    if uses(|t| matches!(t, Ty::Rect)) {
        defs.push("rect", rect_schema());
    }
    for e in pipeline_enums(ops, enums) {
        defs.push(e.name, enum_schema(e));
    }

    J::obj([
        (
            "$schema",
            J::s("https://json-schema.org/draft/2020-12/schema"),
        ),
        ("$comment", J::s(MARK)),
        ("title", J::s("miwake pipeline, version 1")),
        (
            "description",
            J::s(
                "A list of image operations, each taking one image and returning one. Omitted \
                 values take the defaults given here, which are fixed for version 1.",
            ),
        ),
        ("type", J::s("object")),
        (
            "properties",
            J::obj([
                ("version", J::obj([("const", J::Int(1))])),
                (
                    "ops",
                    J::obj([("type", J::s("array")), ("items", reference("op"))]),
                ),
            ]),
        ),
        ("required", J::Arr(vec![J::s("version"), J::s("ops")])),
        ("additionalProperties", J::Bool(false)),
        ("$defs", defs),
    ])
    .pretty()
}

fn reference(def: &str) -> J {
    J::obj([("$ref", J::s(format!("#/$defs/{def}")))])
}

fn op_schema(op: &OpSpec) -> J {
    let mut props = J::obj([("op", J::obj([("const", J::s(op.name))]))]);
    let mut required = vec![J::s("op")];
    for p in op.params() {
        props.push(p.name, param_schema(p));
        if matches!(p.presence, Presence::Required) {
            required.push(J::s(p.name));
        }
    }
    let mut s = J::obj([
        ("description", J::s(op.doc.en)),
        ("type", J::s("object")),
        ("properties", props),
        ("required", J::Arr(required)),
        ("additionalProperties", J::Bool(false)),
    ]);
    if !op.any_of.is_empty() {
        let alternatives = op
            .any_of
            .iter()
            .map(|name| {
                let p = op.param(name).expect("checked");
                J::obj([
                    ("properties", J::obj([(*name, value_schema(p.ty, p.range))])),
                    ("required", J::Arr(vec![J::s(*name)])),
                ])
            })
            .collect();
        s.push("anyOf", J::Arr(alternatives));
    }
    s
}

fn param_schema(p: &Param) -> J {
    let mut s = value_schema(p.ty, p.range);
    let mut description = p.doc.en.to_string();
    if let Some(unit) = p.unit {
        description.push_str(&format!(" Unit: {}.", unit.label().en));
    }
    match p.presence {
        Presence::Optional { absent } => {
            description.push_str(&format!(" Omitted or null: {}.", absent.en));
            s = nullable(s);
        }
        Presence::TriState(_) => unreachable!("checked: not in a pipeline"),
        _ => {}
    }
    let mut out = J::obj([("description", J::s(description))]);
    if let J::Obj(entries) = s {
        for (k, v) in entries {
            out.push(&k, v);
        }
    }
    if let Presence::Default(lit) = p.presence {
        out.push("default", lit_value(lit));
    }
    out
}

/// null も許す。`type` があればそこに足し、無ければ `anyOf` で包む。
fn nullable(s: J) -> J {
    let J::Obj(mut entries) = s else {
        unreachable!("schemas are objects")
    };
    if let Some((_, ty)) = entries.iter_mut().find(|(k, _)| k == "type") {
        let J::Str(t) = ty.clone() else {
            unreachable!("types are strings here")
        };
        *ty = J::Arr(vec![J::Str(t), J::s("null")]);
        J::Obj(entries)
    } else {
        J::obj([(
            "anyOf",
            J::Arr(vec![J::Obj(entries), J::obj([("type", J::s("null"))])]),
        )])
    }
}

fn lit_value(lit: Lit) -> J {
    match lit {
        Lit::Bool(b) => J::Bool(b),
        Lit::Int(n) => J::Int(n),
        Lit::Float(f) => J::Num(float(f)),
        Lit::Str(s) => J::s(s),
        Lit::FloatList(v) => J::Arr(v.iter().map(|&f| J::Num(float(f))).collect()),
    }
}

/// 型の範囲 (整数の型の端) と、宣言の範囲を合わせた Schema。
fn value_schema(ty: Ty, range: Option<Range>) -> J {
    let int = |min: Option<i64>, max: Option<i64>| {
        let mut s = J::obj([("type", J::s("integer"))]);
        let (lo, hi) = int_bounds(min, max, range);
        if let Some(lo) = lo {
            s.push("minimum", J::Int(lo));
        }
        if let Some(hi) = hi {
            s.push("maximum", J::Int(hi));
        }
        s
    };
    let number = || {
        let mut s = J::obj([("type", J::s("number"))]);
        if let Some(r) = range {
            match r.min {
                Some(Bound::Incl(v)) => s.push("minimum", J::Num(bound_number(v))),
                Some(Bound::Excl(v)) => s.push("exclusiveMinimum", J::Num(bound_number(v))),
                None => {}
            }
            match r.max {
                Some(Bound::Incl(v)) => s.push("maximum", J::Num(bound_number(v))),
                Some(Bound::Excl(v)) => s.push("exclusiveMaximum", J::Num(bound_number(v))),
                None => {}
            }
        }
        s
    };
    match ty {
        Ty::Bool => J::obj([("type", J::s("boolean"))]),
        Ty::U8 => int(Some(0), Some(255)),
        Ty::U32 => int(Some(0), Some(i64::from(u32::MAX))),
        Ty::U64 | Ty::Usize => int(Some(0), None),
        Ty::I32 => int(Some(i64::from(i32::MIN)), Some(i64::from(i32::MAX))),
        Ty::F64 => number(),
        Ty::F64List => J::obj([("type", J::s("array")), ("items", number())]),
        Ty::Points => J::obj([
            ("type", J::s("array")),
            (
                "items",
                J::obj([
                    ("type", J::s("array")),
                    ("prefixItems", J::Arr(vec![number(), number()])),
                    ("items", J::Bool(false)),
                    ("minItems", J::Int(2)),
                ]),
            ),
        ]),
        Ty::PixelPoint => J::obj([
            ("type", J::s("array")),
            (
                "items",
                J::obj([
                    ("type", J::s("integer")),
                    ("minimum", J::Int(0)),
                    ("maximum", J::Num(u64::MAX.to_string())),
                ]),
            ),
            ("minItems", J::Int(2)),
            ("maxItems", J::Int(2)),
        ]),
        Ty::Rect => reference("rect"),
        Ty::Channels => reference("channels"),
        Ty::Enum(e) => reference(e.name),
        _ => unreachable!("checked: not in a pipeline"),
    }
}

/// 整数の型の端と宣言の範囲の、きつい方。
fn int_bounds(
    min: Option<i64>,
    max: Option<i64>,
    range: Option<Range>,
) -> (Option<i64>, Option<i64>) {
    let Some(r) = range else {
        return (min, max);
    };
    let lo = match r.min {
        Some(Bound::Incl(v)) => Some(v.ceil() as i64),
        Some(Bound::Excl(v)) => Some(v.floor() as i64 + 1),
        None => None,
    };
    let hi = match r.max {
        Some(Bound::Incl(v)) => Some(v.floor() as i64),
        Some(Bound::Excl(v)) => Some(v.ceil() as i64 - 1),
        None => None,
    };
    let tighter = |a: Option<i64>, b: Option<i64>, pick: fn(i64, i64) -> i64| match (a, b) {
        (Some(a), Some(b)) => Some(pick(a, b)),
        (a, b) => a.or(b),
    };
    (tighter(min, lo, i64::max), tighter(max, hi, i64::min))
}

fn channels_schema() -> J {
    J::obj([
        (
            "description",
            J::s(
                "Channels to change: \"color\" (the color channels, not alpha), \"all\", \
                 \"alpha\", \"gray\", letters from r, g, b, a and y (\"r\" is red whatever the \
                 layout; \"gray\" is a word, not letters), or a bit mask of channel indices in \
                 memory order. Channels the image does not have, and selecting nothing, are \
                 errors when the pipeline runs.",
            ),
        ),
        (
            "anyOf",
            J::Arr(vec![
                J::obj([
                    ("type", J::s("string")),
                    ("pattern", J::s("^(color|all|alpha|gray|[rgbay]+)$")),
                ]),
                J::obj([
                    ("type", J::s("integer")),
                    ("minimum", J::Int(0)),
                    ("maximum", J::Int(255)),
                ]),
            ]),
        ),
    ])
}

fn rect_schema() -> J {
    let side = |d: &str| {
        J::obj([
            ("description", J::s(d)),
            ("type", J::s("integer")),
            ("minimum", J::Int(0)),
            ("maximum", J::Int(i64::from(u32::MAX))),
        ])
    };
    J::obj([
        (
            "description",
            J::s("Rectangle in pixels; the origin is the top-left corner."),
        ),
        ("type", J::s("object")),
        (
            "properties",
            J::obj([
                ("x", side("Left edge.")),
                ("y", side("Top edge.")),
                ("width", side("Width.")),
                ("height", side("Height.")),
            ]),
        ),
        (
            "required",
            J::Arr(vec![J::s("x"), J::s("y"), J::s("width"), J::s("height")]),
        ),
        ("additionalProperties", J::Bool(false)),
    ])
}

fn enum_schema(e: &EnumSpec) -> J {
    J::obj([
        ("description", J::s(e.doc.en)),
        (
            "oneOf",
            J::Arr(
                e.variants
                    .iter()
                    .map(|v| J::obj([("const", J::s(v.name)), ("description", J::s(v.doc.en))]))
                    .collect(),
            ),
        ),
    ])
}
