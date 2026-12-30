//! Python 拡張の生成。操作の宣言から、Python のメソッドと関数 (引数の名前、既定値、省略と None
//! の扱い、docstring) を PyO3 の転送コード (`bindings/python/src/generated/ops.rs`) にし、型
//! スタブ (`bindings/python/python/miwake/_miwake.pyi`) を作る。どちらも、宣言から 1 度だけ
//! 組み立てた [`Bindings`] から書く。
//!
//! 作るもの:
//!
//! - 受け手が画像の操作は `Image` のメソッド、受け手の無い操作はモジュールの関数。
//! - Pipeline に載る操作は、操作を足した新しい `Pipeline` を返す `Pipeline` のメソッド。
//! - `Template` と `Matcher` のコンストラクタと、`Matcher.find` / `Matcher.find_all`。キーワード
//!   引数は `find` と `find_all` の宣言の param から作る。
//! - 列挙の名前の変換 (`enums`) と、宣言の式 (`Build::Expr`) で Rust の引数を作る関数 (`build`)。
//!
//! 引数の並びと省略の扱い (param の `Presence`):
//!
//! - `Required`: 位置でもキーワードでも渡せる。None は TypeError。
//! - `Default`: キーワード専用。省略すると宣言の既定値。None は TypeError。
//! - `Optional`: キーワード専用。省略と None は同じ (宣言の `absent` の意味)。
//! - `TriState`: キーワード専用。省略、None、値がそれぞれ別の意味。シグネチャでは省略を `...`
//!   で表す。
//!
//! 型スタブには、生成するメソッドのほかに、手で書くクラスの部分 (`bindings/python/src/` の
//! `image.rs` など) の宣言を、ひな形 (`python_stub.pyi`。[`STUB`]) に書いて入れる。docstring は
//! 実装と同じにする (Python の試験で、スタブと実装のシグネチャと docstring を突き合わせる)。

use std::fmt::Write as _;

use super::rust_types::Target;
use super::{MARK, bound_number, float, float_list, int_range_rs, lit_rust, op_named, uses_enum};
use crate::spec::{
    Arg, Build, Call, EnumSpec, Lit, OpSpec, Param, Presence, Range, Receiver, RustTy, Ty, camel,
    ident,
};

/// Python の値を Rust の `parse` で読む (別名も受ける) 列挙。それ以外の列挙は公開名だけを受ける。
const ALIASED: [&str; 1] = ["metric"];

/// 操作の param に現れなくても変換を作る列挙 (手で書いたコードが使う)。
const HAND_WRITTEN_ENUMS: [&str; 2] = ["layout", "sample_type"];

/// `Image` の、手で書いたメンバー。生成するメソッドと名前が重ならないことを確かめる。
const IMAGE_MEMBERS: [&str; 18] = [
    "from_buffer",
    "from_pil",
    "to_pil",
    "width",
    "height",
    "shape",
    "layout",
    "sample_type",
    "channels",
    "color_space",
    "premultiplied",
    "icc_profile",
    "to_bytes",
    "same_pixels",
    "relabel",
    "with_color_space",
    "with_premultiplied",
    "with_icc_profile",
];

/// `Pipeline` の、手で書いたメンバー。
const PIPELINE_MEMBERS: [&str; 5] = ["from_json", "to_json", "run", "ops", "JSON_SCHEMA_V1"];

/// `Matcher` の探索で、キーワード引数にせず Matcher が持つ値を使う param と、その式。
const MATCHER_FIXED: [(&str, &str); 2] = [
    ("metric", "self.metric()"),
    ("tolerance", "self.tolerance()"),
];

/// `Matcher` の探索で使わない param (テンプレートごとの値で、`Template` が持つ)。宣言の既定値を
/// 渡す。
const MATCHER_UNUSED: [&str; 1] = ["mask"];

/// 生成物の道。
pub const OPS_PATH: &str = "bindings/python/src/generated/ops.rs";
pub const STUB_PATH: &str = "bindings/python/python/miwake/_miwake.pyi";

/// 宣言に無い、Python だけの引数。
struct Extra {
    name: &'static str,
    /// 必須なら位置でも渡せる。そうでなければキーワード専用で、既定は None。
    required: bool,
    /// 型スタブの型。
    stub: &'static str,
    doc: &'static str,
}

const TEMPLATE_IMAGE: Extra = Extra {
    name: "image",
    required: true,
    stub: "Image",
    doc: "The template image.",
};

const TEMPLATE_NAME: Extra = Extra {
    name: "name",
    required: false,
    stub: "str | None",
    doc: "Name reported as Match.template.",
};

const MATCHER_TEMPLATES: Extra = Extra {
    name: "templates",
    required: true,
    stub: "Sequence[Template | Image]",
    doc: "Templates, or images with the default mask.",
};

const SEARCH_IMAGE: Extra = Extra {
    name: "image",
    required: true,
    stub: "Image | Buffer",
    doc: "Image to search: a miwake.Image, or a buffer such as a numpy array of shape (H, W) or \
          (H, W, C) with uint8, uint16 or float32 elements. Mutable buffers are copied before the search.",
};

const SEARCH_LAYOUT: Extra = Extra {
    name: "layout",
    required: false,
    stub: "_Layout | None",
    doc: "Channel layout of a buffer image. Omitted or None: gray, graya, rgb or rgba by the \
          number of channels; give \"bgr\" or \"bgra\" for OpenCV arrays. A miwake.Image keeps \
          its own layout.",
};

/// Matcher の探索のメソッドの説明。
const MATCHER_FIND_DOC: &str = "Find the best match among the templates. Among equal scores, the \
     smaller mean squared difference wins for the pixel and pixel_rms metrics, then the topmost \
     position, then the leftmost, then the lower template index. Matches of other metrics count \
     as a mean squared difference of 0: when metric=\"auto\" picks pixel for one template and \
     zncc for another, a zncc match comes before a pixel match of the same score unless that \
     match is exact. Returns None when no position reaches the threshold; with threshold=None, \
     the best position is always returned.";

const MATCHER_FIND_ALL_DOC: &str = "Find every match of every template that reaches the \
     threshold, remove overlaps across the templates with non-maximum suppression, and return \
     them best first.";

/// 宣言の英語の説明を、Python の言い方にする (JSON の null と「無し」は None、エラーの種類は
/// 例外の名前)。
fn py_text(s: &str) -> String {
    s.replace("(null)", "(None)")
        .replace("Returns nothing", "Returns None")
        .replace("is a TimeLimit error", "raises TimeLimitError")
}

/// 英語の説明を、最初の文とその後に分ける。括弧と `` ` `` の中の句点では分けない。
fn split_sentence(text: &str) -> (&str, &str) {
    let mut depth = 0usize;
    let mut code = false;
    let bytes = text.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        match c {
            b'`' => code = !code,
            b'(' if !code => depth += 1,
            b')' if !code => depth = depth.saturating_sub(1),
            b'.' if !code && depth == 0 && bytes.get(i + 1) == Some(&b' ') => {
                return (&text[..=i], text[i + 1..].trim_start());
            }
            _ => {}
        }
    }
    (text, "")
}

/// 単語の境で `width` 文字以内に折り返す (`indent` を各行の頭に付ける。2 行目からは
/// `hanging` を足す)。
fn wrap(text: &str, width: usize, indent: &str, hanging: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = indent.to_string();
    let mut empty = true;
    for word in text.split_whitespace() {
        let len = line.chars().count() + word.chars().count() + usize::from(!empty);
        if !empty && len > width {
            lines.push(line);
            line = format!("{indent}{hanging}");
            empty = true;
        }
        if !empty {
            line.push(' ');
        }
        line.push_str(word);
        empty = false;
    }
    if !empty {
        lines.push(line);
    }
    lines
}

/// docstring の幅。
const DOC_WIDTH: usize = 79;

/// Python の文字列の表記。
fn py_str(s: &str, quote: char) -> String {
    format!("{quote}{s}{quote}")
}

/// 既定値の Python の表記 (`quote` は文字列の引用符)。
fn py_lit(lit: Lit, quote: char) -> String {
    match lit {
        Lit::Bool(true) => "True".to_string(),
        Lit::Bool(false) => "False".to_string(),
        Lit::Int(n) => n.to_string(),
        Lit::Float(f) => float(f),
        Lit::Str(s) => py_str(s, quote),
        // リストで書く。Python 3.11 の inspect は、拡張の関数のシグネチャ (`text_signature`) に
        // ある要素 1 つのタプルから、コンマを落とす
        Lit::FloatList(v) => format!("[{}]", float_list(v)),
    }
}

/// 範囲の説明。
fn range_text(r: &Range) -> Option<String> {
    use crate::spec::Bound::{Excl, Incl};
    Some(match (r.min, r.max) {
        (Some(Incl(a)), Some(Incl(b))) => format!("{} to {}", bound_number(a), bound_number(b)),
        (Some(Incl(a)), None) => format!("at least {}", bound_number(a)),
        (Some(Excl(a)), None) => format!("greater than {}", bound_number(a)),
        (None, Some(Incl(b))) => format!("at most {}", bound_number(b)),
        (None, Some(Excl(b))) => format!("less than {}", bound_number(b)),
        (None, None) => return None,
        (Some(a), Some(b)) => {
            let low = match a {
                Incl(v) => format!("at least {}", bound_number(v)),
                Excl(v) => format!("greater than {}", bound_number(v)),
            };
            let high = match b {
                Incl(v) => format!("at most {}", bound_number(v)),
                Excl(v) => format!("less than {}", bound_number(v)),
            };
            format!("{low} and {high}")
        }
    })
}

/// 列挙の型スタブの名前 (`_Layout`)。
fn enum_alias(e: &EnumSpec) -> String {
    format!("_{}", camel(e.name))
}

/// param の値 1 つの型スタブの型。
fn stub_base(ty: Ty) -> String {
    match ty {
        Ty::Bool => "bool".into(),
        Ty::U8 | Ty::U32 | Ty::U64 | Ty::I32 | Ty::Usize => "SupportsIndex".into(),
        Ty::F64 => "_Number".into(),
        Ty::F64List => "Sequence[_Number]".into(),
        Ty::Points => "Sequence[tuple[_Number, _Number]]".into(),
        Ty::PixelPoint => "tuple[SupportsIndex, SupportsIndex]".into(),
        Ty::Rect => "_RectLike".into(),
        Ty::Channels => "_Channels".into(),
        Ty::Enum(e) if ALIASED.contains(&e.name) => format!("{} | str", enum_alias(e)),
        Ty::Enum(e) => enum_alias(e),
        Ty::Seconds => "_Seconds".into(),
        Ty::Image => "Image".into(),
        Ty::ImageList => "Sequence[Image]".into(),
        Ty::Mask => "_Mask".into(),
        Ty::Path => "_StrPath".into(),
        Ty::Bytes => "Buffer".into(),
        Ty::Palette => "dict[str, _PaletteValue]".into(),
        Ty::ColorName => "str".into(),
        Ty::SampleRect => "_RectLike".into(),
        Ty::Rgb8 => "_Rgb8".into(),
    }
}

/// param の変換の関数 (Python 拡張の `convert` モジュールと、生成した `enums`)。
fn converter(p: &Param) -> String {
    let ty = Target::Python.value_ty(p.ty);
    if let Some(range) = int_range_rs(p, &format!("{ty}::MAX")) {
        return format!("convert::integer::<{ty}>{range}");
    }
    match p.ty {
        Ty::Bool => "convert::boolean".into(),
        Ty::U8 => "convert::u8".into(),
        Ty::U32 => "convert::u32".into(),
        Ty::U64 => "convert::u64".into(),
        Ty::I32 => "convert::i32".into(),
        Ty::Usize => "convert::usize".into(),
        Ty::F64 => "convert::f64".into(),
        Ty::F64List => "convert::f64_list".into(),
        Ty::Points => "convert::points".into(),
        Ty::PixelPoint => "convert::pixel_point".into(),
        Ty::Rect => "convert::rect".into(),
        Ty::Channels => "convert::channels".into(),
        Ty::Enum(e) => format!("enums::{}", e.name),
        Ty::Seconds => "convert::seconds".into(),
        Ty::Image => "convert::image".into(),
        Ty::ImageList => "convert::image_list".into(),
        Ty::Mask => "convert::mask".into(),
        Ty::Path => "convert::path".into(),
        Ty::Bytes => "convert::bytes".into(),
        Ty::Palette => "convert::palette".into(),
        Ty::ColorName => "convert::color_name".into(),
        Ty::SampleRect => "convert::sample_rect".into(),
        Ty::Rgb8 => "convert::rgb8".into(),
    }
}

/// Python の引数 1 つ。宣言の param か、Python だけの引数。
#[derive(Clone, Copy)]
enum PyArg<'a> {
    Param(&'a Param),
    Extra(&'a Extra),
}

impl PyArg<'_> {
    fn name(&self) -> &str {
        match self {
            PyArg::Param(p) => p.name,
            PyArg::Extra(e) => e.name,
        }
    }

    /// 位置でも渡せる (必須の) 引数か。
    fn required(&self) -> bool {
        match self {
            PyArg::Param(p) => matches!(p.presence, Presence::Required),
            PyArg::Extra(e) => e.required,
        }
    }

    /// Rust の関数の引数の型。
    fn rust_ty(&self) -> &'static str {
        match self {
            _ if self.required() => "&Bound<'py, PyAny>",
            PyArg::Param(_) => "Kw<'py>",
            PyArg::Extra(_) => "Option<&Bound<'py, PyAny>>",
        }
    }

    /// PyO3 のシグネチャの既定値。
    fn rust_default(&self) -> &'static str {
        match self {
            PyArg::Param(_) => "Kw::omitted()",
            PyArg::Extra(_) => "None",
        }
    }

    /// Python のシグネチャの既定値 (`quote` は文字列の引用符)。
    fn py_default(&self, quote: char) -> String {
        match self {
            PyArg::Param(p) => match p.presence {
                Presence::Default(lit) => py_lit(lit, quote),
                Presence::Optional { .. } => "None".to_string(),
                Presence::TriState(_) => "...".to_string(),
                Presence::Required => unreachable!("required arguments have no default"),
            },
            PyArg::Extra(_) => "None".to_string(),
        }
    }

    /// 型スタブの型。
    fn stub_ty(&self) -> String {
        match self {
            PyArg::Param(p) => {
                let base = stub_base(p.ty);
                match p.presence {
                    Presence::Optional { .. } | Presence::TriState(_) => format!("{base} | None"),
                    _ => base,
                }
            }
            PyArg::Extra(e) => e.stub.to_string(),
        }
    }

    /// docstring の説明。
    fn doc(&self) -> String {
        let p = match self {
            PyArg::Extra(e) => return e.doc.to_string(),
            PyArg::Param(p) => p,
        };
        let mut parts = vec![py_text(p.doc.en)];
        match p.ty {
            Ty::Rect => parts.push("A Rect or an (x, y, width, height) tuple.".to_string()),
            Ty::Seconds => parts.push("A number of seconds or a datetime.timedelta.".to_string()),
            _ => {}
        }
        // 説明が単位を言っていれば (「Pixels to add ...」) 繰り返さない。秒は上で言った
        let said = |u: &crate::spec::Unit| {
            let doc = p.doc.en.to_lowercase();
            doc.contains(&u.label().en.to_lowercase()) || matches!(p.ty, Ty::Seconds)
        };
        if let Some(unit) = p.unit.filter(|u| !said(u)) {
            parts.push(format!("Unit: {}.", unit.label().en));
        }
        if let Some(range) = p.range.as_ref().and_then(range_text) {
            parts.push(format!("Range: {range}."));
        }
        if let Ty::Enum(e) = p.ty {
            let names: Vec<String> = e.variants.iter().map(|v| py_str(v.name, '"')).collect();
            let (last, rest) = names.split_last().expect("an enum has values");
            let mut values = format!("One of {} or {last}.", rest.join(", "));
            if ALIASED.contains(&e.name) {
                values.push_str(" OpenCV names such as \"TM_CCOEFF_NORMED\" are accepted too.");
            }
            parts.push(values);
        }
        match p.presence {
            Presence::Required => {}
            Presence::Default(lit) => parts.push(format!("Defaults to {}.", py_lit(lit, '"'))),
            Presence::Optional { absent } => {
                parts.push(format!("Omitted or None: {}.", py_text(absent.en)));
            }
            Presence::TriState(t) => {
                parts.push(format!("Omitted: {}.", py_text(t.omitted.en)));
                parts.push(format!("None: {}.", py_text(t.null.en)));
            }
        }
        parts.join(" ")
    }
}

/// 関数の種類 (シグネチャの頭)。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// インスタンスのメソッド (`$self`)。
    Method,
    /// コンストラクタとモジュールの関数。
    Plain,
}

/// 引数を、必須 (位置でも渡せる) を先に、キーワード専用を後に並べる。
fn arrange(args: Vec<PyArg<'_>>) -> Vec<PyArg<'_>> {
    let (mut required, keyword): (Vec<_>, Vec<_>) = args.into_iter().partition(PyArg::required);
    required.extend(keyword);
    required
}

/// PyO3 の `signature` と `text_signature`。
fn signature_attr(args: &[PyArg<'_>], kind: Kind) -> String {
    let mut sig = Vec::new();
    let mut text = Vec::new();
    if kind == Kind::Method {
        text.push("$self".to_string());
    }
    let mut star = false;
    for a in args {
        if !a.required() && !star {
            sig.push("*".to_string());
            text.push("*".to_string());
            star = true;
        }
        let name = ident(a.name());
        if a.required() {
            sig.push(name);
            text.push(a.name().to_string());
        } else {
            sig.push(format!("{name} = {}", a.rust_default()));
            text.push(format!("{}={}", a.name(), a.py_default('\'')));
        }
    }
    format!(
        "#[pyo3(signature = ({}), text_signature = \"({})\")]",
        sig.join(", "),
        text.join(", ")
    )
}

/// Rust の関数の引数の宣言 (`, name: Type` の並び)。
fn rust_params(args: &[PyArg<'_>]) -> String {
    args.iter()
        .map(|a| format!(", {}: {}", ident(a.name()), a.rust_ty()))
        .collect()
}

/// 型スタブの引数の並び。
fn stub_params(args: &[PyArg<'_>], kind: Kind) -> Vec<String> {
    let mut out = Vec::new();
    if kind == Kind::Method {
        out.push("self".to_string());
    }
    let mut star = false;
    for a in args {
        if !a.required() && !star {
            out.push("*".to_string());
            star = true;
        }
        if a.required() {
            out.push(format!("{}: {}", a.name(), a.stub_ty()));
        } else {
            out.push(format!(
                "{}: {} = {}",
                a.name(),
                a.stub_ty(),
                a.py_default('"')
            ));
        }
    }
    out
}

/// 型スタブの行の幅 (black と ruff の既定)。
const STUB_WIDTH: usize = 88;

/// 型スタブの関数の宣言。1 行に収まらなければ、引数を 1 行に 1 つずつ並べる。`tail` は `:` の
/// 後ろ (本体を docstring にするなら空、省くなら ` ...`)。
fn stub_def(out: &mut String, indent: &str, name: &str, params: &[String], ret: &str, tail: &str) {
    let line = format!("{indent}def {name}({}) -> {ret}:{tail}", params.join(", "));
    if line.chars().count() <= STUB_WIDTH {
        writeln!(out, "{line}").unwrap();
        return;
    }
    writeln!(out, "{indent}def {name}(").unwrap();
    for p in params {
        writeln!(out, "{indent}    {p},").unwrap();
    }
    writeln!(out, "{indent}) -> {ret}:{tail}").unwrap();
}

/// docstring の行。`text` は段落 (最初の文を要約の段落に分ける)。
fn docstring(text: &str, args: &[PyArg<'_>], returns: Option<&str>) -> Vec<String> {
    let (first, rest) = split_sentence(text);
    let mut lines = wrap(first, DOC_WIDTH, "", "");
    if !rest.is_empty() {
        lines.push(String::new());
        lines.extend(wrap(rest, DOC_WIDTH, "", ""));
    }
    if !args.is_empty() {
        lines.push(String::new());
        lines.push("Args:".to_string());
        for a in args {
            let item = format!("{}: {}", a.name(), a.doc());
            lines.extend(wrap(&item, DOC_WIDTH, "    ", "    "));
        }
    }
    if let Some(r) = returns {
        lines.push(String::new());
        lines.push("Returns:".to_string());
        lines.extend(wrap(r, DOC_WIDTH, "    ", "    "));
    }
    lines
}

/// docstring を Rust の doc コメントにする。
fn doc_comment(out: &mut String, lines: &[String]) {
    for line in lines {
        if line.is_empty() {
            out.push_str("///\n");
        } else {
            writeln!(out, "/// {line}").unwrap();
        }
    }
}

/// docstring を型スタブに書く (`indent` は docstring の字下げ)。
fn stub_docstring(out: &mut String, lines: &[String], indent: &str) {
    let escape = |s: &str| s.replace('\\', "\\\\");
    if lines.len() == 1 && !lines[0].ends_with('"') {
        writeln!(out, "{indent}\"\"\"{}\"\"\"", escape(&lines[0])).unwrap();
        return;
    }
    writeln!(out, "{indent}\"\"\"{}", escape(&lines[0])).unwrap();
    for line in &lines[1..] {
        if line.is_empty() {
            out.push('\n');
        } else {
            writeln!(out, "{indent}{}", escape(line)).unwrap();
        }
    }
    writeln!(out, "{indent}\"\"\"").unwrap();
}

/// 型スタブの関数 1 つ: 宣言と、本体にする docstring。`indent` は `def` の字下げで、docstring は
/// それより 1 段 (4 文字) 深く書く。
fn stub_fn(
    out: &mut String,
    indent: &str,
    name: &str,
    args: &[PyArg<'_>],
    kind: Kind,
    ret: &str,
    doc: &[String],
) {
    stub_def(out, indent, name, &stub_params(args, kind), ret, "");
    stub_docstring(out, doc, &format!("{indent}    "));
}

/// 戻り値の変換。
struct Ret {
    /// Rust の関数の戻り値の型 (`PyResult` の中身)。
    rust: &'static str,
    /// 型スタブの型。
    stub: &'static str,
    /// 計算の結果 (`result`) を Python の値にする式。
    conv: &'static str,
}

fn ret(op: &OpSpec) -> Result<Ret, String> {
    let (rust, stub, conv) = match op.returns.rust {
        "miwake_core::Image" => (
            "crate::image::PyImage",
            "Image",
            "crate::image::PyImage::new(result)",
        ),
        "()" => ("()", "None", "result"),
        "String" => ("String", "str", "result"),
        "u32" => ("u32", "int", "result"),
        "u64" => ("u64", "int", "result"),
        "Vec<u8>" => (
            "Bound<'py, pyo3::types::PyBytes>",
            "bytes",
            "pyo3::types::PyBytes::new(py, &result)",
        ),
        "(miwake_core::Image, miwake_core::Rect)" => (
            "(crate::image::PyImage, crate::types::PyRect)",
            "tuple[Image, Rect]",
            "(crate::image::PyImage::new(result.0), crate::types::PyRect::new(result.1))",
        ),
        "Vec<miwake_core::Image>" => (
            "Vec<crate::image::PyImage>",
            "list[Image]",
            "result.into_iter().map(crate::image::PyImage::new).collect()",
        ),
        "miwake_ops::stats::Histogram" => (
            "crate::types::PyHistogram",
            "Histogram",
            "crate::types::PyHistogram::new(result)",
        ),
        "Vec<miwake_ops::stats::ChannelStats>" => (
            "Vec<crate::types::PyChannelStats>",
            "list[ChannelStats]",
            "result.into_iter().map(crate::types::PyChannelStats::new).collect()",
        ),
        "Option<miwake_match::Match>" => (
            "Option<crate::types::PyMatch>",
            "Match | None",
            "result.map(crate::types::PyMatch::single)",
        ),
        "Vec<miwake_match::Match>" => (
            "Vec<crate::types::PyMatch>",
            "list[Match]",
            "result.into_iter().map(crate::types::PyMatch::single).collect()",
        ),
        other => {
            return Err(format!(
                "{}: no Python conversion for the return type {other} (add it to \
                 xtask/src/codegen/python.rs)",
                op.name
            ));
        }
    };
    Ok(Ret { rust, stub, conv })
}

/// 戻り値の docstring (画像の操作の `()` は書かない)。
fn returns_doc(op: &OpSpec) -> Option<String> {
    if op.returns.rust == "()" {
        None
    } else {
        Some(py_text(op.returns.doc.en))
    }
}

/// param を Python の値から Rust の値にする文。
fn convert_stmt(p: &Param) -> String {
    let var = ident(p.name);
    let conv = converter(p);
    let name = p.name;
    match p.presence {
        Presence::Required => format!("let {var} = {conv}({var}, \"{name}\")?;\n"),
        Presence::Default(lit) => format!(
            "let {var} = convert::or_default({var}, \"{name}\", || {}, {conv})?;\n",
            Target::Python.path(&lit_rust(lit, p.ty))
        ),
        Presence::Optional { .. } => {
            format!("let {var} = convert::optional({var}, \"{name}\", {conv})?;\n")
        }
        Presence::TriState(t) => format!(
            "let {var} = match convert::tri_state({var}, \"{name}\", {conv})? {{\nNone => {},\n\
             Some(None) => {},\nSome(Some(given)) => {},\n}};\n",
            Target::Python.path(t.omitted_rust),
            Target::Python.path(t.null_rust),
            Target::Python.path(&t.value("given"))
        ),
    }
}

/// 宣言の式で Rust の引数を作る関数の名前。
fn build_fn(op: &OpSpec, arg: &Arg) -> String {
    format!("{}_{}", op.name, arg.name)
}

/// Rust の引数を作る文 (式の引数だけ。`mutable` なら `let mut`)。
fn build_stmt(op: &OpSpec, arg: &Arg, mutable: bool) -> String {
    let inputs: Vec<String> = arg.params.iter().map(|p| ident(p.name)).collect();
    format!(
        "let {}{} = build::{}({}).map_err(|e| errors::to_py(py, e))?;\n",
        if mutable { "mut " } else { "" },
        ident(arg.name),
        build_fn(op, arg),
        inputs.join(", ")
    )
}

/// Rust の引数の値を持つ変数。
fn arg_var(arg: &Arg) -> String {
    match arg.build {
        Build::Single => ident(arg.params[0].name),
        Build::Expr(_) => ident(arg.name),
    }
}

/// 探索の設定 (`MatchOptions`) の引数か。中断の合図を付けて計算する。
fn is_match_options(arg: &Arg) -> bool {
    matches!(arg.ty, RustTy::Ref(t) if t == "miwake_match::MatchOptions")
}

/// 実装の関数を呼ぶ式。`receiver` は受け手の画像の変数。
fn call_expr(op: &OpSpec, receiver: Option<&str>) -> String {
    let args: Vec<String> = op
        .args
        .iter()
        .map(|a| {
            let v = arg_var(a);
            match a.ty {
                RustTy::Copy(_) => v,
                RustTy::CopyRef(_) | RustTy::Ref(_) | RustTy::Slice(_) | RustTy::Path => {
                    format!("&{v}")
                }
                RustTy::OptSlice(_) => format!("{v}.as_deref()"),
            }
        })
        .collect();
    match op.call {
        Call::Function(f) => {
            let mut all: Vec<String> = receiver.map(str::to_string).into_iter().collect();
            all.extend(args);
            format!("{}({})", Target::Python.path(f), all.join(", "))
        }
        Call::Method(m) => format!(
            "{}.{m}({})",
            receiver.expect("checked: a method has a receiver"),
            args.join(", ")
        ),
    }
}

/// 生成したメソッドと型スタブの断片。
#[derive(Default)]
struct Parts {
    /// `Image` のメソッド。
    image: String,
    image_stub: String,
    /// `Pipeline` のメソッド。
    pipeline: String,
    pipeline_stub: String,
    /// モジュールの関数と、その登録。
    functions: String,
    functions_stub: String,
    register: String,
}

/// 操作の Python の引数 (宣言の並び。必須を先に並べ直す)。
fn op_args(op: &OpSpec) -> Vec<PyArg<'_>> {
    arrange(op.params().map(PyArg::Param).collect())
}

/// 操作の計算 (変換、引数の組み立て、呼び出し、戻り値の変換) の本体。
fn op_body(op: &OpSpec, receiver: Option<&str>) -> Result<String, String> {
    let ret = ret(op)?;
    let mut body = String::new();
    for p in op.params() {
        body.push_str(&convert_stmt(p));
    }
    let cancellable = op.args.iter().find(|a| is_match_options(a));
    for a in op.args.iter().filter(|a| matches!(a.build, Build::Expr(_))) {
        body.push_str(&build_stmt(
            op,
            a,
            cancellable.is_some_and(|c| c.name == a.name),
        ));
    }
    if let Some(r) = receiver {
        writeln!(body, "let {r} = self.image();").unwrap();
    }
    let call = call_expr(op, receiver);
    let call = if op.returns.fallible {
        call
    } else {
        format!("Ok({call})")
    };
    let run = match cancellable {
        // 中断の合図と制限時間は run::Call が持つ。設定は閉じ込みが参照で使い、計算のあと GIL を
        // 持つ側で手放す
        Some(a) => {
            let search = match op.name {
                "find" => Some("Best"),
                "find_all" => Some("All"),
                _ => None,
            };
            let runner = if let Some(kind) = search {
                let image =
                    receiver.ok_or_else(|| format!("{} needs an image receiver", op.name))?;
                let template = ident(param_named(op, "template")?.name);
                let options = ident(a.name);
                format!(
                    "run::search(py, run::Call::start(), run::Search::{kind}, {image}, {options}.roi, [&{template}]"
                )
            } else {
                "run::cancellable(py, run::Call::start()".to_string()
            };
            format!(
                "{runner}, |call| {{\ncall.limit(&mut {});\n{call}\n}})",
                ident(a.name)
            )
        }
        None => format!("run::compute(py, || {call})"),
    };
    if ret.rust == "()" {
        writeln!(body, "{run}").unwrap();
    } else {
        writeln!(body, "let result = {run}?;\nOk({})", ret.conv).unwrap();
    }
    Ok(body)
}

/// `Image` のメソッド。
fn image_method(parts: &mut Parts, op: &OpSpec) -> Result<(), String> {
    if IMAGE_MEMBERS.contains(&op.name) {
        return Err(format!(
            "{}: the name is taken by a hand-written member of Image",
            op.name
        ));
    }
    let args = op_args(op);
    let ret = ret(op)?;
    let doc = docstring(&py_text(op.doc.en), &args, returns_doc(op).as_deref());
    let out = &mut parts.image;
    doc_comment(out, &doc);
    writeln!(out, "{}", signature_attr(&args, Kind::Method)).unwrap();
    writeln!(
        out,
        "fn {}<'py>(&self, py: Python<'py>{}) -> PyResult<{}> {{\n{}}}\n",
        ident(op.name),
        rust_params(&args),
        ret.rust,
        op_body(op, Some("receiver"))?
    )
    .unwrap();

    let stub = &mut parts.image_stub;
    stub_fn(stub, "    ", op.name, &args, Kind::Method, ret.stub, &doc);
    Ok(())
}

/// モジュールの関数。
fn module_function(parts: &mut Parts, op: &OpSpec) -> Result<(), String> {
    let args = op_args(op);
    let ret = ret(op)?;
    let doc = docstring(&py_text(op.doc.en), &args, returns_doc(op).as_deref());
    let out = &mut parts.functions;
    doc_comment(out, &doc);
    writeln!(out, "#[pyfunction]\n{}", signature_attr(&args, Kind::Plain)).unwrap();
    writeln!(
        out,
        "fn {}<'py>(py: Python<'py>{}) -> PyResult<{}> {{\n{}}}\n",
        ident(op.name),
        rust_params(&args),
        ret.rust,
        op_body(op, None)?
    )
    .unwrap();
    writeln!(
        parts.register,
        "m.add_function(wrap_pyfunction!({}, m)?)?;",
        ident(op.name)
    )
    .unwrap();

    let stub = &mut parts.functions_stub;
    stub_fn(stub, "", op.name, &args, Kind::Plain, ret.stub, &doc);
    stub.push('\n');
    Ok(())
}

/// `Pipeline` の、操作を足すメソッド。
fn pipeline_method(parts: &mut Parts, op: &OpSpec) -> Result<(), String> {
    if PIPELINE_MEMBERS.contains(&op.name) {
        return Err(format!(
            "{}: the name is taken by a hand-written member of Pipeline",
            op.name
        ));
    }
    let args = op_args(op);
    let doc = docstring(
        &py_text(op.doc.en),
        &args,
        Some("A new Pipeline with the operation appended."),
    );
    let needs_py = op.args.iter().any(|a| matches!(a.build, Build::Expr(_)));
    let mut body = String::new();
    for p in op.params() {
        body.push_str(&convert_stmt(p));
    }
    for a in op.args.iter().filter(|a| matches!(a.build, Build::Expr(_))) {
        body.push_str(&build_stmt(op, a, false));
    }
    let variant = format!("miwake::Op::{}", op.variant());
    let built = if op.args.is_empty() {
        variant
    } else {
        let fields: Vec<String> = op
            .args
            .iter()
            .map(|a| {
                let field = ident(a.name);
                let value = arg_var(a);
                if field == value {
                    field
                } else {
                    format!("{field}: {value}")
                }
            })
            .collect();
        format!("{variant} {{ {} }}", fields.join(", "))
    };
    writeln!(body, "Ok(self.then({built}))").unwrap();

    let out = &mut parts.pipeline;
    doc_comment(out, &doc);
    writeln!(out, "{}", signature_attr(&args, Kind::Method)).unwrap();
    let lifetime = if args.is_empty() && !needs_py {
        ""
    } else {
        "<'py>"
    };
    let py = if needs_py { ", py: Python<'py>" } else { "" };
    writeln!(
        out,
        "fn {}{lifetime}(&self{py}{}) -> PyResult<crate::pipeline::PyPipeline> {{\n{body}}}\n",
        ident(op.name),
        rust_params(&args),
    )
    .unwrap();

    let stub = &mut parts.pipeline_stub;
    stub_fn(stub, "    ", op.name, &args, Kind::Method, "Pipeline", &doc);
    Ok(())
}

/// Python 拡張が名指しで使う操作を引く。
fn needed_op<'a>(ops: &[&'a OpSpec], name: &str) -> Result<&'a OpSpec, String> {
    op_named(ops, name).ok_or_else(|| format!("the Python bindings need the operation {name}"))
}

/// 操作の、探索の設定の引数。
fn options_arg(op: &OpSpec) -> Result<&Arg, String> {
    op.args
        .iter()
        .find(|a| is_match_options(a) && matches!(a.build, Build::Expr(_)))
        .ok_or_else(|| format!("{}: no MatchOptions argument built from params", op.name))
}

/// 名前で param を引く。
fn param_named<'a>(op: &'a OpSpec, name: &str) -> Result<&'a Param, String> {
    op.param(name)
        .ok_or_else(|| format!("{}: no param {name}", op.name))
}

/// `Template` と `Matcher` のコンストラクタと、`Matcher` の探索のメソッド。
struct Matching {
    template: String,
    matcher: String,
    template_stub: String,
    matcher_init_stub: String,
    matcher_stub: String,
}

fn matching(ops: &[&OpSpec]) -> Result<Matching, String> {
    let find = needed_op(ops, "find")?;
    let find_all = needed_op(ops, "find_all")?;
    let mask = param_named(find, "mask")?;
    let metric = param_named(find, "metric")?;
    let tolerance = param_named(find, "tolerance")?;

    // Template(image, *, name=None, mask="alpha")
    let args = vec![
        PyArg::Extra(&TEMPLATE_IMAGE),
        PyArg::Extra(&TEMPLATE_NAME),
        PyArg::Param(mask),
    ];
    let mut template = String::new();
    writeln!(
        template,
        "#[new]\n{}\nfn py_new<'py>({}) -> PyResult<Self> {{\n{}Self::create(image, name, {})\n}}",
        signature_attr(&args, Kind::Plain),
        rust_params(&args).trim_start_matches(", "),
        convert_stmt(mask),
        ident(mask.name)
    )
    .unwrap();
    let mut template_stub = String::new();
    let params = stub_params(&args, Kind::Method);
    stub_def(
        &mut template_stub,
        "    ",
        "__init__",
        &params,
        "None",
        " ...",
    );

    // Matcher(templates, *, metric="auto", tolerance=0.0)
    let args = vec![
        PyArg::Extra(&MATCHER_TEMPLATES),
        PyArg::Param(metric),
        PyArg::Param(tolerance),
    ];
    let mut matcher = String::new();
    writeln!(
        matcher,
        "#[new]\n{}\nfn py_new<'py>({}) -> PyResult<Self> {{\n{}{}Self::create(templates, {}, {})\n}}\n",
        signature_attr(&args, Kind::Plain),
        rust_params(&args).trim_start_matches(", "),
        convert_stmt(metric),
        convert_stmt(tolerance),
        ident(metric.name),
        ident(tolerance.name)
    )
    .unwrap();
    let mut matcher_init_stub = String::new();
    let params = stub_params(&args, Kind::Method);
    stub_def(
        &mut matcher_init_stub,
        "    ",
        "__init__",
        &params,
        "None",
        " ...",
    );

    // Matcher.find / Matcher.find_all
    let mut matcher_stub = String::new();
    for (op, doc, search) in [
        (find, MATCHER_FIND_DOC, "search_best"),
        (find_all, MATCHER_FIND_ALL_DOC, "search_all"),
    ] {
        let options = options_arg(op)?;
        let mut args = vec![PyArg::Extra(&SEARCH_IMAGE)];
        for p in options.params {
            let fixed = MATCHER_FIXED.iter().any(|(n, _)| *n == p.name);
            if !fixed && !MATCHER_UNUSED.contains(&p.name) {
                args.push(PyArg::Param(p));
            }
        }
        args.push(PyArg::Extra(&SEARCH_LAYOUT));
        let args = arrange(args);
        let ret = ret(op)?;
        let lines = docstring(doc, &args, returns_doc(op).as_deref());
        let mut body = String::new();
        for p in options.params {
            if let Some((_, expr)) = MATCHER_FIXED.iter().find(|(n, _)| *n == p.name) {
                writeln!(body, "let {} = {expr};", ident(p.name)).unwrap();
            } else if MATCHER_UNUSED.contains(&p.name) {
                let Presence::Default(lit) = p.presence else {
                    return Err(format!("{}: {} needs a default", op.name, p.name));
                };
                writeln!(
                    body,
                    "let {} = {};",
                    ident(p.name),
                    Target::Python.path(&lit_rust(lit, p.ty))
                )
                .unwrap();
            } else {
                body.push_str(&convert_stmt(p));
            }
        }
        body.push_str(&build_stmt(op, options, false));
        writeln!(
            body,
            "self.{search}(py, image, layout, {})",
            ident(options.name)
        )
        .unwrap();
        doc_comment(&mut matcher, &lines);
        writeln!(matcher, "{}", signature_attr(&args, Kind::Method)).unwrap();
        writeln!(
            matcher,
            "fn {}<'py>(&self, py: Python<'py>{}) -> PyResult<{}> {{\n{body}}}\n",
            ident(op.name),
            rust_params(&args),
            ret.rust
        )
        .unwrap();
        stub_fn(
            &mut matcher_stub,
            "    ",
            op.name,
            &args,
            Kind::Method,
            ret.stub,
            &lines,
        );
    }
    Ok(Matching {
        template,
        matcher,
        template_stub,
        matcher_init_stub,
        matcher_stub,
    })
}

/// Python 拡張で変換を作る列挙 (宣言の並び)。手で書いたコードが使う列挙と、どれかの操作の param
/// が使う列挙 (Pipeline に載らない操作も見る)。
fn used_enums<'a>(ops: &[&OpSpec], enums: &[&'a EnumSpec]) -> Vec<&'a EnumSpec> {
    enums
        .iter()
        .copied()
        .filter(|e| HAND_WRITTEN_ENUMS.contains(&e.name) || ops.iter().any(|o| uses_enum(o, e)))
        .collect()
}

/// 列挙の名前の変換。
fn enum_fns(enums: &[&EnumSpec]) -> String {
    let mut out = String::new();
    for e in enums {
        let names: Vec<String> = e
            .variants
            .iter()
            .map(|v| format!("\"{}\"", v.name))
            .collect();
        let ty = Target::Python.path(e.rust);
        writeln!(
            out,
            "/// `{}` の値を読む ({})。",
            e.name,
            if ALIASED.contains(&e.name) {
                "別名も受ける"
            } else {
                "公開名だけを受ける"
            }
        )
        .unwrap();
        writeln!(
            out,
            "pub(crate) fn {}(v: &Bound<'_, PyAny>, name: &str) -> PyResult<{ty}> {{",
            e.name
        )
        .unwrap();
        writeln!(out, "let s = convert::choice(v, name)?;").unwrap();
        if ALIASED.contains(&e.name) {
            writeln!(
                out,
                "{ty}::parse(&s).map_err(|_| convert::unknown_choice(v.py(), name, &s, &[{}]))",
                names.join(", ")
            )
            .unwrap();
        } else {
            writeln!(out, "match &*s {{").unwrap();
            for var in e.variants {
                writeln!(out, "\"{}\" => Ok({ty}::{}),", var.name, var.rust).unwrap();
            }
            writeln!(
                out,
                "other => Err(convert::unknown_choice(v.py(), name, other, &[{}])),\n}}",
                names.join(", ")
            )
            .unwrap();
        }
        out.push_str("}\n\n");
    }
    out
}

/// 宣言の式で Rust の引数を作る関数。
fn build_fns(ops: &[&OpSpec]) -> String {
    let mut out = String::new();
    for op in ops {
        for arg in op.args {
            let Build::Expr(expr) = arg.build else {
                continue;
            };
            let inputs: Vec<String> = arg
                .params
                .iter()
                .map(|p| format!("{}: {}", ident(p.name), Target::Python.param_ty(p)))
                .collect();
            writeln!(
                out,
                "/// `{}` の `{}`。\npub(super) fn {}({}) -> miwake_core::Result<{}> {{\nOk({})\n}}\n",
                op.name,
                arg.name,
                build_fn(op, arg),
                inputs.join(", "),
                Target::Python.owned_ty(arg.ty),
                Target::Python.path(expr)
            )
            .unwrap();
        }
    }
    out
}

/// 生成するメソッドと関数をすべて作る。
fn parts(ops: &[&OpSpec]) -> Result<Parts, String> {
    let mut parts = Parts::default();
    for op in ops {
        match op.receiver {
            Receiver::Image => image_method(&mut parts, op)?,
            Receiver::Module => module_function(&mut parts, op)?,
        }
        if op.pipeline {
            pipeline_method(&mut parts, op)?;
        }
    }
    parts
        .register
        .push_str("let image = m.py().get_type::<crate::image::PyImage>();\n");
    for &(old, current) in crate::ops::IMAGE_ALIASES {
        needed_op(ops, current)?;
        writeln!(
            parts.register,
            "image.setattr({old:?}, image.getattr({current:?})?)?;"
        )
        .unwrap();
        writeln!(parts.image_stub, "    {old} = {current}").unwrap();
    }
    Ok(parts)
}

/// 型スタブの、列挙の値の型の別名 (`Literal`)。1 行に収まらなければ、値を 1 行に 1 つずつ並べる。
fn enum_aliases(enums: &[&EnumSpec]) -> String {
    let mut aliases = String::new();
    for e in enums {
        let names: Vec<String> = e.variants.iter().map(|v| py_str(v.name, '"')).collect();
        let line = format!(
            "{}: TypeAlias = Literal[{}]",
            enum_alias(e),
            names.join(", ")
        );
        if line.chars().count() <= STUB_WIDTH {
            writeln!(aliases, "{line}").unwrap();
        } else {
            writeln!(aliases, "{}: TypeAlias = Literal[", enum_alias(e)).unwrap();
            for n in &names {
                writeln!(aliases, "    {n},").unwrap();
            }
            aliases.push_str("]\n");
        }
    }
    aliases
}

/// Python 拡張の生成物。宣言から 1 度だけ組み立て、転送コード ([`Bindings::ops_rs`]) と型スタブ
/// ([`Bindings::stub`]) に書く。
pub struct Bindings {
    parts: Parts,
    matching: Matching,
    /// 列挙の名前の変換 (転送コードの `enums` の中身)。
    enum_fns: String,
    /// 宣言の式で Rust の引数を作る関数 (転送コードの `build` の中身)。
    build_fns: String,
    /// 列挙の値の型の別名 (型スタブの `#@ENUMS@` に入る)。
    enum_aliases: String,
}

impl Bindings {
    /// 操作のメソッドと関数を作り、次に `Template` と `Matcher` を作る。宣言が Python 拡張に
    /// 合わなければ、最初に見つけた食い違いを返す。
    pub fn new(ops: &[&OpSpec], enums: &[&EnumSpec]) -> Result<Bindings, String> {
        Ok(Bindings {
            parts: parts(ops)?,
            matching: matching(ops)?,
            enum_fns: enum_fns(&used_enums(ops, enums)),
            build_fns: build_fns(ops),
            enum_aliases: enum_aliases(enums),
        })
    }

    /// `bindings/python/src/generated/ops.rs`。
    pub fn ops_rs(&self) -> String {
        let (parts, matching) = (&self.parts, &self.matching);
        let mut out = String::new();
        writeln!(out, "// {MARK}").unwrap();
        out.push_str("// 元は xtask/src/ops/ の操作の宣言と、xtask/src/codegen/python.rs。\n\n");
        out.push_str(
            "//! 操作のメソッドと関数。引数の変換、宣言の式による Rust の引数の組み立て、GIL を\n\
             //! 離した計算、戻り値の変換を行う。\n\n",
        );
        out.push_str(
            "use pyo3::prelude::*;\n\nuse crate::convert::{self, Kw};\nuse crate::{errors, run};\n\n",
        );
        out.push_str("/// 列挙の名前の変換。\npub(crate) mod enums {\nuse pyo3::prelude::*;\n\n");
        out.push_str("use crate::convert;\n\n");
        out.push_str(&self.enum_fns);
        out.push_str("}\n\n");
        out.push_str("/// 宣言の式 (`Build::Expr`) で Rust の引数を作る。\nmod build {\n");
        out.push_str(&self.build_fns);
        out.push_str("}\n\n");
        writeln!(
            out,
            "#[pymethods]\nimpl crate::image::PyImage {{\n{}}}\n",
            parts.image
        )
        .unwrap();
        writeln!(
            out,
            "#[pymethods]\nimpl crate::pipeline::PyPipeline {{\n{}}}\n",
            parts.pipeline
        )
        .unwrap();
        writeln!(
            out,
            "#[pymethods]\nimpl crate::matching::PyTemplate {{\n{}}}\n",
            matching.template
        )
        .unwrap();
        writeln!(
            out,
            "#[pymethods]\nimpl crate::matching::PyMatcher {{\n{}}}\n",
            matching.matcher
        )
        .unwrap();
        out.push_str(&parts.functions);
        writeln!(
            out,
            "/// モジュールの関数を登録する。\npub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {{\n{}Ok(())\n}}",
            parts.register
        )
        .unwrap();
        out
    }

    /// `bindings/python/python/miwake/_miwake.pyi`。ひな形 [`STUB`] の `#@...@` の行に、生成した
    /// 部分を入れる。
    pub fn stub(&self) -> String {
        let (parts, matching) = (&self.parts, &self.matching);
        let mut out = String::new();
        for line in STUB.lines() {
            match line.trim() {
                "#@MARK@" => writeln!(out, "# {MARK}").unwrap(),
                "#@ENUMS@" => out.push_str(&self.enum_aliases),
                "#@IMAGE_OPS@" => out.push_str(&parts.image_stub),
                "#@TEMPLATE_INIT@" => out.push_str(&matching.template_stub),
                "#@MATCHER_INIT@" => out.push_str(&matching.matcher_init_stub),
                "#@MATCHER_OPS@" => out.push_str(&matching.matcher_stub),
                "#@PIPELINE_OPS@" => out.push_str(&parts.pipeline_stub),
                "#@FUNCTIONS@" => out.push_str(&parts.functions_stub),
                _ => {
                    out.push_str(line);
                    out.push('\n');
                }
            }
        }
        out
    }
}

/// 型スタブのひな形 (`python_stub.pyi`)。`#@...@` の行に生成した部分が入る。手で書くクラスの部分の
/// docstring は、実装 (`bindings/python/src/`) の doc コメントと同じにする。
///
/// ひな形は Python の型スタブとして読める (`#@...@` の行はコメント)。手で書く部分を直すときは、
/// `python_stub.pyi` を書き換えて `cargo xtask codegen` を実行する。
const STUB: &str = include_str!("python_stub.pyi");
