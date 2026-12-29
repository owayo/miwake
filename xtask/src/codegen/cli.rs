//! コマンド `miwake` のオプションの表 (`crates/miwake-cli/src/generated/options.rs`) と、
//! コマンドのリファレンス (`docs/reference/cli.md`、`cli.ja.md`)。
//!
//! - `convert` の操作のオプションは、Pipeline に載る操作ごとに 1 つ作る (`--crop`、`--gray`)。
//!   値の書き方は param の型で決まり、例外 (resize の `WIDTHxHEIGHT`) は
//!   [`CliForm`] で宣言する。
//! - `find` の設定のオプションは `find` と `find_all` の param から、`convert` の出力の設定は
//!   `save` の param から作る。Rust の値は宣言の式 ([`Build::Expr`]) で作る。
//!
//! 値の読み方 (表の型の意味) はコマンドの `syntax.rs` にある。
//!
//! ここには、宣言から 1 度だけ作るオプションのモデル ([`Cli::new`]) と、その検査、両方の出力が
//! 使う表記 (値の名前、型・既定値・範囲の説明) を置く。表は [`options`]、リファレンスは
//! [`mod@reference`] が、検査の済んだモデルから書く (どちらも失敗しない)。
//!
//! [`Build::Expr`]: crate::spec::Build::Expr

mod options;
mod reference;

use std::collections::HashSet;

use super::{Lang, append_unit_and_range, bound_number, op_named};
use crate::spec::{Arg, CliForm, Doc, Lit, OpSpec, Param, Presence, RustTy, TriState, Ty};

/// convert の操作のオプションの形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// 値を取らない (param の無い操作)。`--flip-vertical`。
    Bare,
    /// 値は `=` でつないだときだけ取る (Rust の引数をすべて省略できる操作)。`--gray`、
    /// `--gray=bt709`。値を空白で離して書くと、入出力のパスと紛れるため。
    Flag,
    /// 値が要る (空白か `=` の後)。`--crop 100,80,640,360`。
    Value,
}

/// 位置で渡す項目。
#[derive(Clone, Debug)]
enum Slot {
    /// param 1 つ。矩形は 4 項目、数の列と点の列は次の名前つきの項目までの項目すべてを取る。
    One(usize),
    /// `sep` でつないだ 1 項目に書く param の組。
    Joined(Vec<usize>, char),
}

/// convert の操作のオプション。
struct OpOption {
    spec: &'static OpSpec,
    long: String,
    form: Form,
    params: Vec<&'static Param>,
    slots: Vec<Slot>,
    /// 宣言の例の JSON と、同じ意味のオプション (`["--crop", "100,80,640,360"]`)。Pipeline に
    /// 載る操作は例を必ず持つ (宣言の検査で確かめてある)。
    example: (&'static str, Vec<String>),
}

/// 設定のオプション (find の設定と、convert の出力の設定)。
#[derive(Clone)]
struct Setting {
    param: &'static Param,
    long: String,
    /// `--all` (find_all) のときだけ使える。
    all_only: bool,
    /// 共通の設定で `--all` を付けたときの `none` の説明。
    all_null: Option<Doc>,
}

impl Setting {
    /// `none` の説明だけは find と find_all で変わる。Rust の値を含め、ほかは同じか確かめる。
    fn merge_find(&mut self, find: &'static Param) -> Result<(), String> {
        let mismatch = || format!("find and find_all declare `{}` differently", find.name);
        let mut shared = Param { ..*self.param };
        if let (Presence::TriState(one), Presence::TriState(all)) = (find.presence, shared.presence)
        {
            let states = TriState {
                null: one.null,
                ..*all
            };
            if format!("{states:?}") != format!("{one:?}") {
                return Err(mismatch());
            }
            shared.presence = find.presence;
            self.all_null = Some(all.null);
        }
        if format!("{shared:?}") != format!("{find:?}") {
            return Err(mismatch());
        }
        self.param = find;
        Ok(())
    }

    fn default_label(&self, lang: Lang) -> String {
        let mut label = default_label(self.param, lang);
        if let Some(null) = self.all_null {
            let option = format!("`--{} none`", self.long);
            label.push_str(&match lang {
                Lang::En => format!(". With `--all` and {option}, "),
                Lang::Ja => format!("。`--all` と {option} を併用すると、"),
            });
            label.push_str(&lang.pick(null).replace("`limit`", "`--limit`"));
        }
        label
    }
}

/// コマンドのオプション。宣言から作り、表とリファレンスを書く。
pub struct Cli {
    ops: Vec<OpOption>,
    find_settings: Vec<Setting>,
    output: Vec<Setting>,
    /// 設定から作る、`find`、`find_all`、`save` の Rust の引数 ([`setting_args`])。
    find_args: Vec<&'static Arg>,
    find_all_args: Vec<&'static Arg>,
    save_args: Vec<&'static Arg>,
}

/// convert で、操作と出力の設定のほかに使う名前 (clap の id とオプションの名前)。
const CONVERT_RESERVED: [&str; 6] = ["input", "output", "pipeline", "json", "help", "version"];

/// find で、設定のほかに使う名前。
const FIND_RESERVED: [&str; 6] = ["image", "template", "all", "json", "help", "version"];

impl Cli {
    /// 宣言からオプションを作り、名前の重なりなどを確かめる。
    pub fn new(
        ops: &[&'static OpSpec],
        forms: &[(&'static OpSpec, &'static CliForm)],
    ) -> Result<Cli, String> {
        for (op, _) in forms {
            if !ops.iter().any(|o| o.name == op.name && o.pipeline) {
                return Err(format!(
                    "cli_forms: {} is not an operation in the pipeline",
                    op.name
                ));
            }
        }
        let options = ops
            .iter()
            .filter(|o| o.pipeline)
            .map(|op| {
                let form = forms
                    .iter()
                    .find(|(o, _)| o.name == op.name)
                    .map(|&(_, f)| f);
                op_option(op, form)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let find = lookup(ops, "find")?;
        let find_all = lookup(ops, "find_all")?;
        let save = lookup(ops, "save")?;
        // --all は設定を足すだけ (find の設定は find_all にもある)
        let in_find = settings(find)?;
        let mut find_settings = settings(find_all)?;
        for s in &in_find {
            match find_settings
                .iter_mut()
                .find(|a| a.param.name == s.param.name)
            {
                Some(a) => a.merge_find(s.param)?,
                None => {
                    return Err(format!(
                        "`{}` of find is not a parameter of find_all",
                        s.param.name
                    ));
                }
            }
        }
        for s in &mut find_settings {
            s.all_only = !in_find.iter().any(|f| f.param.name == s.param.name);
        }
        // `--all` のときだけの設定を後ろに (並びは宣言の順のまま)
        find_settings.sort_by_key(|s| s.all_only);
        let output = settings(save)?;

        unique(
            "convert",
            options
                .iter()
                .map(|o| (o.spec.name, o.long.as_str()))
                .chain(output.iter().map(|s| (s.param.name, s.long.as_str()))),
            &CONVERT_RESERVED,
        )?;
        unique(
            "find",
            find_settings
                .iter()
                .map(|s| (s.param.name, s.long.as_str())),
            &FIND_RESERVED,
        )?;
        // 設定から作る引数は、設定と名前を確かめた後で見る (誤りが重なっていれば、設定と名前の
        // 誤りを先に報告する)
        let find_args = setting_args(find)?;
        let find_all_args = setting_args(find_all)?;
        let save_args = setting_args(save)?;

        Ok(Cli {
            ops: options,
            find_settings,
            output,
            find_args,
            find_all_args,
            save_args,
        })
    }
}

/// コマンドが名指しで使う操作を引く。
fn lookup(ops: &[&'static OpSpec], name: &str) -> Result<&'static OpSpec, String> {
    op_named(ops, name).ok_or_else(|| format!("the command needs the operation `{name}`"))
}

/// 名前が重ならないことを確かめる。
fn unique<'a>(
    command: &str,
    options: impl Iterator<Item = (&'a str, &'a str)>,
    reserved: &[&str],
) -> Result<(), String> {
    let mut seen = HashSet::new();
    for (id, long) in options {
        for name in std::iter::once(id).chain((id != long).then_some(long)) {
            if reserved.contains(&name) {
                return Err(format!(
                    "{command}: the option name `{name}` is used by the command itself"
                ));
            }
            if !seen.insert(name) {
                return Err(format!("{command}: two options are named `{name}`"));
            }
        }
    }
    Ok(())
}

/// 操作のオプションを作る。
fn op_option(op: &'static OpSpec, form: Option<&'static CliForm>) -> Result<OpOption, String> {
    let params: Vec<&'static Param> = op.params().collect();
    let kind = if params.is_empty() {
        Form::Bare
    } else if op.args.iter().all(|a| a.optional) {
        Form::Flag
    } else {
        Form::Value
    };
    for p in &params {
        if external(p.ty) || matches!(p.ty, Ty::Mask) {
            return Err(format!(
                "{}: `{}` cannot be written on the command line",
                op.name, p.name
            ));
        }
    }

    let joined = form.map_or(&[][..], |f| f.joined);
    let mut slots = Vec::new();
    let mut i = 0;
    while i < params.len() {
        if let Some(j) = joined
            .iter()
            .find(|j| j.params.first() == Some(&params[i].name))
        {
            let end = i + j.params.len();
            if end > params.len()
                || params[i..end]
                    .iter()
                    .zip(j.params)
                    .any(|(p, n)| p.name != *n)
            {
                return Err(format!(
                    "{}: the joined parameters {:?} are not declared one after another",
                    op.name, j.params
                ));
            }
            if let Some(p) = params[i..end].iter().find(|p| !integer(p.ty)) {
                return Err(format!(
                    "{}: `{}` cannot be joined (only integers can)",
                    op.name, p.name
                ));
            }
            if j.sep.is_ascii_digit()
                || j.sep.is_whitespace()
                || matches!(j.sep, ',' | '=' | ':' | '-' | '+' | '.')
            {
                return Err(format!("{}: {:?} cannot join parameters", op.name, j.sep));
            }
            slots.push(Slot::Joined((i..end).collect(), j.sep));
            i = end;
        } else {
            slots.push(Slot::One(i));
            let list = matches!(params[i].ty, Ty::F64List | Ty::Points);
            i += 1;
            // 列は残りの位置の項目をすべて取るので、後の param は名前でだけ渡す
            if list {
                break;
            }
        }
    }
    for j in joined {
        let used = slots.iter().any(|s| match s {
            Slot::Joined(ix, _) => params[ix[0]].name == j.params[0],
            Slot::One(_) => false,
        });
        if !used {
            return Err(format!(
                "{}: the joined parameters {:?} are not positional parameters of the operation",
                op.name, j.params
            ));
        }
    }

    let long = op.name.replace('_', "-");
    let json = op
        .example
        .expect("checked: pipeline operations have an example");
    let args = example_args(&long, kind, &params, &slots, json)
        .map_err(|e| format!("{}: example {json}: {e}", op.name))?;
    Ok(OpOption {
        spec: op,
        long,
        form: kind,
        params,
        slots,
        example: (json, args),
    })
}

/// 宣言の例 (JSON) を、同じ意味のオプションにする。値は位置の項目で書けるところまで位置で、
/// 残りを名前つきで書く。
fn example_args(
    long: &str,
    form: Form,
    params: &[&Param],
    slots: &[Slot],
    json: &str,
) -> Result<Vec<String>, String> {
    let value: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let obj = value.as_object().ok_or("not a JSON object")?;
    for key in obj.keys() {
        if key != "op" && !params.iter().any(|p| p.name == key) {
            return Err(format!("unknown key `{key}`"));
        }
    }
    let given: Vec<Option<&serde_json::Value>> = params.iter().map(|p| obj.get(p.name)).collect();
    let mut items = Vec::new();
    let mut done = vec![false; params.len()];
    for slot in slots {
        match slot {
            Slot::One(i) => {
                let Some(v) = given[*i] else {
                    break;
                };
                items.push(cli_value(params[*i], v)?);
                done[*i] = true;
            }
            Slot::Joined(ix, sep) => {
                if ix.iter().all(|&i| given[i].is_none()) {
                    break;
                }
                let mut parts = Vec::new();
                for &i in ix {
                    parts.push(match given[i] {
                        Some(v) => cli_value(params[i], v)?,
                        None => String::new(),
                    });
                    done[i] = true;
                }
                items.push(parts.join(&sep.to_string()));
            }
        }
    }
    for (i, p) in params.iter().enumerate() {
        if let (false, Some(v)) = (done[i], given[i]) {
            items.push(format!("{}={}", p.name, cli_value(p, v)?));
        }
    }
    let value = items.join(",");
    Ok(match form {
        Form::Bare if value.is_empty() => vec![format!("--{long}")],
        Form::Bare => return Err("an operation without parameters has a value".to_string()),
        Form::Flag if value.is_empty() => vec![format!("--{long}")],
        Form::Flag => vec![format!("--{long}={value}")],
        Form::Value if value.is_empty() => {
            return Err("the option needs a value, but the example gives none".to_string());
        }
        Form::Value => vec![format!("--{long}"), value],
    })
}

/// JSON の値を、コマンドラインの項目にする。
fn cli_value(p: &Param, v: &serde_json::Value) -> Result<String, String> {
    use serde_json::Value as J;
    let number = |v: &J| {
        v.as_number()
            .map(ToString::to_string)
            .ok_or_else(|| format!("`{}`: expected a number, got {v}", p.name))
    };
    let join = |items: Result<Vec<String>, String>| items.map(|v| v.join(","));
    match (p.ty, v) {
        (Ty::Rect, J::Object(m)) => join(
            ["x", "y", "width", "height"]
                .iter()
                .map(|k| {
                    m.get(*k)
                        .ok_or_else(|| format!("`{}`: no `{k}`", p.name))
                        .and_then(number)
                })
                .collect(),
        ),
        (Ty::Points, J::Array(a)) => join(
            a.iter()
                .map(|pt| match pt.as_array().map(Vec::as_slice) {
                    Some([x, y]) => Ok(format!("{}:{}", number(x)?, number(y)?)),
                    _ => Err(format!("`{}`: a point is not [x, y]", p.name)),
                })
                .collect(),
        ),
        (Ty::F64List | Ty::PixelPoint, J::Array(a)) => join(a.iter().map(number).collect()),
        (_, J::String(s)) => Ok(s.clone()),
        (_, J::Number(n)) => Ok(n.to_string()),
        (_, J::Bool(b)) => Ok(b.to_string()),
        _ => Err(format!("`{}`: {v} cannot be written as an item", p.name)),
    }
}

/// 宣言の param を、設定のオプションにする。画像やファイルの param (テンプレートや書き出す
/// パス) は、コマンドの位置引数で渡すので外す。
fn settings(op: &'static OpSpec) -> Result<Vec<Setting>, String> {
    let mut out = Vec::new();
    for arg in op.args {
        let external = arg.params.iter().filter(|p| external(p.ty)).count();
        if external == arg.params.len() {
            continue;
        }
        if external > 0 {
            return Err(format!(
                "{}: the argument `{}` mixes files or images with settings",
                op.name, arg.name
            ));
        }
        for p in arg.params {
            let supported = integer(p.ty)
                || matches!(
                    p.ty,
                    Ty::Bool | Ty::F64 | Ty::Rect | Ty::Enum(_) | Ty::Seconds | Ty::Mask
                );
            if !supported {
                return Err(format!(
                    "{}: the command cannot take `{}` as an option yet (extend \
                     xtask/src/codegen/cli.rs and the command's syntax.rs)",
                    op.name, p.name
                ));
            }
            out.push(Setting {
                param: p,
                long: p.name.replace('_', "-"),
                all_only: false,
                all_null: None,
            });
        }
    }
    Ok(out)
}

/// 設定から作る、操作の Rust の引数 (宣言の順)。画像とファイルだけの引数は、コマンドの位置引数で
/// 渡すので外す。パスの引数は設定からは作らない (`Target::owned_ty` はパスにも型を返すので、
/// 生成する前にここで弾く)。
fn setting_args(op: &'static OpSpec) -> Result<Vec<&'static Arg>, String> {
    let mut out = Vec::new();
    for arg in op.args {
        if arg.params.iter().all(|p| external(p.ty)) {
            continue;
        }
        if matches!(arg.ty, RustTy::Path) {
            return Err(format!("{}: `{}` is a path", op.name, arg.name));
        }
        out.push(arg);
    }
    Ok(out)
}

/// 画像とファイルはコマンドの位置引数で渡す。色の取得に固有の型はコマンドでは渡せない。
fn external(ty: Ty) -> bool {
    matches!(
        ty,
        Ty::Image
            | Ty::ImageList
            | Ty::Path
            | Ty::Bytes
            | Ty::Palette
            | Ty::ColorName
            | Ty::SampleRect
            | Ty::Rgb8
    )
}

fn integer(ty: Ty) -> bool {
    matches!(ty, Ty::U8 | Ty::U32 | Ty::U64 | Ty::Usize | Ty::I32)
}

/// `i` 番の param を位置で渡せるか。
fn positional(slots: &[Slot], i: usize) -> bool {
    slots.iter().any(|s| match s {
        Slot::One(j) => *j == i,
        Slot::Joined(ix, _) => ix.contains(&i),
    })
}

fn upper(name: &str) -> String {
    name.to_ascii_uppercase()
}

/// 1 項目に結合する param の名前を、`sep` でつないだもの (`WIDTHxHEIGHT`)。
fn joined_name(params: &[&Param], ix: &[usize], sep: char) -> String {
    ix.iter()
        .map(|&i| upper(params[i].name))
        .collect::<Vec<_>>()
        .join(&sep.to_string())
}

/// 位置の項目の並び (`X,Y,WIDTH,HEIGHT`、`WIDTHxHEIGHT,FIT,FILTER,LINEAR`)。
fn value_name(params: &[&Param], slots: &[Slot]) -> String {
    slots
        .iter()
        .map(|s| match s {
            Slot::One(i) => match params[*i].ty {
                Ty::Rect => "X,Y,WIDTH,HEIGHT".to_string(),
                Ty::PixelPoint => "X,Y".to_string(),
                Ty::Points => "X:Y...".to_string(),
                Ty::F64List => format!("{}...", upper(params[*i].name)),
                _ => upper(params[*i].name),
            },
            Slot::Joined(ix, sep) => joined_name(params, ix, *sep),
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// 設定の値の名前。
fn setting_value_name(p: &Param) -> String {
    match p.ty {
        Ty::Rect => "X,Y,WIDTH,HEIGHT".to_string(),
        Ty::Seconds => "SECONDS".to_string(),
        _ => upper(p.name),
    }
}

/// 英語の最初の文。括弧の中の `.` では切らない。
fn first_sentence(text: &str) -> &str {
    let mut depth = 0usize;
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b'.' if depth == 0 && bytes.get(i + 1).is_none_or(|&c| c == b' ') => {
                return &text[..=i];
            }
            _ => {}
        }
    }
    text
}

/// 型の説明 (リファレンスと `--help`)。`ops_doc` は列挙の説明へのリンク先 (空ならリンクしない)。
fn type_label(ty: Ty, lang: Lang, ops_doc: &str) -> String {
    let t = |en: &'static str, ja: &'static str| lang.text(en, ja).to_string();
    match ty {
        Ty::Bool => t("`true` or `false`", "`true` か `false`"),
        Ty::U8 | Ty::U32 | Ty::U64 | Ty::Usize | Ty::I32 => t("integer", "整数"),
        Ty::F64 => t("number", "数"),
        Ty::Seconds => t("seconds", "秒"),
        Ty::F64List => t("numbers", "数の列"),
        Ty::Points => t("points `x:y`", "点 `x:y` の列"),
        Ty::Rect => t("`x,y,width,height`", "`x,y,width,height`"),
        Ty::PixelPoint => t("`x,y`", "`x,y`"),
        Ty::Channels if ops_doc.is_empty() => t("channels", "チャネル"),
        Ty::Channels => t("[channels](#channels)", "[チャネル](#channels)"),
        Ty::Enum(e) => {
            let names: Vec<String> = e.variants.iter().map(|v| format!("`{}`", v.name)).collect();
            let list = match lang {
                Lang::En => match names.split_last() {
                    Some((last, rest)) if !rest.is_empty() => {
                        format!("{} or {last}", rest.join(", "))
                    }
                    _ => names.join(""),
                },
                Lang::Ja => names.join("、"),
            };
            if ops_doc.is_empty() {
                list
            } else {
                format!("{list} ([`{}`]({ops_doc}#{}))", e.name, e.name)
            }
        }
        Ty::Mask => t(
            "`alpha`, `off` or an image file",
            "`alpha`、`off`、または画像ファイル",
        ),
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

/// 既定値の説明。
fn default_label(p: &Param, lang: Lang) -> String {
    match p.presence {
        Presence::Required => lang.text("required", "必須").to_string(),
        Presence::Default(lit) => format!("`{}`", lit_cli(lit)),
        Presence::Optional { absent } => lang.pick(absent).to_string(),
        Presence::TriState(s) => match lang {
            Lang::En => format!("{}; `none`: {}", s.omitted.en, s.null.en),
            Lang::Ja => format!("{}。`none`: {}", s.omitted.ja, s.null.ja),
        },
    }
}

/// 既定値をコマンドラインの書き方で。
fn lit_cli(lit: Lit) -> String {
    match lit {
        Lit::Bool(b) => b.to_string(),
        Lit::Int(n) => n.to_string(),
        Lit::Float(f) => bound_number(f),
        Lit::Str(s) => s.to_string(),
        Lit::FloatList(v) => v
            .iter()
            .map(|&f| bound_number(f))
            .collect::<Vec<_>>()
            .join(","),
    }
}

/// param の説明に、単位と範囲を足したもの。
fn description(p: &Param, lang: Lang) -> String {
    let mut s = lang.pick(p.doc).to_string();
    append_unit_and_range(&mut s, p, lang);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{IMAGE_RESULT, param, single};
    use crate::spec::{Build, Call, Category, Doc, Facade, Receiver, doc};

    #[test]
    fn option_names_may_only_repeat_within_one_option() {
        let valid = [("gray", "gray"), ("flip_vertical", "flip-vertical")];
        assert!(unique("convert", valid.into_iter(), &[]).is_ok());
        for names in [
            vec![("gray", "gray"), ("gray", "gray")],
            vec![("a", "gray"), ("gray", "b")],
            vec![("gray", "a"), ("b", "gray")],
            vec![("a", "gray"), ("b", "b"), ("c", "gray")],
        ] {
            assert_eq!(
                unique("convert", names.into_iter(), &[]).unwrap_err(),
                "convert: two options are named `gray`"
            );
        }
        for option in [("gray", "other"), ("other", "gray")] {
            assert!(unique("convert", [option].into_iter(), &["gray"]).is_err());
        }
    }

    #[test]
    fn first_sentences() {
        assert_eq!(
            first_sentence("Levels (ImageMagick's -level). With t = 1.5, more."),
            "Levels (ImageMagick's -level)."
        );
        assert_eq!(first_sentence("Flip upside down."), "Flip upside down.");
        assert_eq!(first_sentence("No period"), "No period");
    }

    #[test]
    fn threshold_none_explains_both_find_modes() {
        let cli = Cli::new(&crate::ops::all(), &crate::ops::cli_forms()).unwrap();
        for (lang, best, all) in [
            (Lang::En, "the best position", "every position"),
            (Lang::Ja, "最良の位置", "すべての位置"),
        ] {
            let reference = cli.reference(lang);
            let row = reference
                .lines()
                .find(|line| line.starts_with("| `--threshold THRESHOLD`"))
                .unwrap();
            let (single, multiple) = row.split_once("`--all`").unwrap();
            assert!(single.contains(best));
            assert!(multiple.contains("`--threshold none`"));
            assert!(multiple.contains(all));
            assert!(multiple.contains("`--limit`"));
        }
    }

    #[test]
    fn options_follow_the_declarations() {
        let ops = crate::ops::all();
        let cli = Cli::new(&ops, &crate::ops::cli_forms()).expect("the declarations are valid");
        let get = |name: &str| cli.ops.iter().find(|o| o.spec.name == name).unwrap();
        assert_eq!(get("flip_vertical").form, Form::Bare);
        assert_eq!(get("gray").form, Form::Flag);
        assert_eq!(get("levels").form, Form::Value);
        assert_eq!(get("rotate90").form, Form::Value);
        assert_eq!(
            value_name(&get("resize").params, &get("resize").slots),
            "WIDTHxHEIGHT,FIT,FILTER,LINEAR"
        );
        assert_eq!(
            value_name(&get("draw_rect").params, &get("draw_rect").slots),
            "X,Y,WIDTH,HEIGHT,COLOR..."
        );
        // 列の後の param は名前でだけ
        assert!(!positional(&get("lut").slots, 1));
        let args = |name: &str| get(name).example.1.join(" ");
        assert_eq!(args("crop"), "--crop 100,80,640,360");
        assert_eq!(args("resize"), "--resize 320x");
        assert_eq!(args("gray"), "--gray=bt709");
        assert_eq!(args("auto_level"), "--auto-level");
        assert_eq!(args("curves"), "--curves 0:0,0.5:0.6,1:1");
        assert_eq!(
            args("draw_circle"),
            "--draw-circle 30,20,12,1,0,0,thickness=3"
        );
        assert_eq!(
            args("draw_rect"),
            "--draw-rect 10,10,50,30,1,0,0,thickness=2"
        );
        let all_only: Vec<&str> = cli
            .find_settings
            .iter()
            .filter(|s| s.all_only)
            .map(|s| s.param.name)
            .collect();
        assert_eq!(all_only, ["max_overlap", "limit"]);
    }

    /// 試験の宣言の説明 (コマンドのオプションを作るときには読まない)。
    const NO_DOC: Doc = doc("", "");

    /// 必須の `u32` の param。
    const fn int(name: &'static str) -> Param {
        param(name, Ty::U32, Presence::Required, NO_DOC)
    }

    /// `u32` の param 1 つをそのまま使う引数。
    const fn int_arg(name: &'static str, params: &'static [Param]) -> Arg {
        single(name, RustTy::Copy("u32"), false, params)
    }

    /// ファイル (コマンドの位置引数で渡す) と設定を混ぜた引数。
    const MIXED: Arg = Arg {
        name: "source",
        ty: RustTy::Ref("x::Source"),
        optional: false,
        default: None,
        build: Build::Expr("x::Source::new(file, level)"),
        params: &[
            param("file", Ty::Path, Presence::Required, NO_DOC),
            int("level"),
        ],
    };

    /// 設定から作る、パスの引数。
    const PATH: Arg = single("target", RustTy::Path, false, &[int("target")]);

    const LIMIT: Arg = int_arg("limit", &[int("limit")]);
    const OTHER: Arg = int_arg("other", &[int("other")]);

    /// 名前と引数だけを決めた、Pipeline に載らない操作。
    const fn op(name: &'static str, args: &'static [Arg]) -> OpSpec {
        OpSpec {
            name,
            category: Category::Matching,
            doc: NO_DOC,
            receiver: Receiver::Image,
            args,
            returns: IMAGE_RESULT,
            call: Call::Function("x::op"),
            facade: Facade::Ext,
            pipeline: false,
            feature: None,
            any_of: &[],
            example: None,
        }
    }

    static FIND: OpSpec = op("find", &[]);
    static SAVE: OpSpec = op("save", &[]);

    /// `find_all` を差し替えて、コマンドのオプションを作ったときに出る誤り (最初の 1 つ)。
    fn first_error(find_all: &'static OpSpec) -> String {
        Cli::new(&[&FIND, find_all, &SAVE], &[])
            .err()
            .expect("the declaration has an error")
    }

    /// 設定の誤り (ファイルと設定を混ぜた引数)、名前の重なり、設定から作れない引数 (パス) が
    /// 重なっていれば、この順に先のものを報告する。パスの引数の検査は表を書く前に済ませるが、
    /// ほかの誤りより先には出さない。
    #[test]
    fn errors_of_the_settings_are_reported_in_order() {
        // パスの引数を宣言の先頭に置いても、混ぜた引数が先に出る
        static ALL_WRONG: OpSpec = op("find_all", &[PATH, LIMIT, OTHER, LIMIT, MIXED]);
        assert_eq!(
            first_error(&ALL_WRONG),
            "find_all: the argument `source` mixes files or images with settings"
        );
        // 混ぜた引数を除くと、名前の重なり (離れた 2 つの `limit`) が、パスの引数より先に出る
        static PATH_AND_TWICE: OpSpec = op("find_all", &[PATH, LIMIT, OTHER, LIMIT]);
        assert_eq!(
            first_error(&PATH_AND_TWICE),
            "find: two options are named `limit`"
        );
        static PATH_ONLY: OpSpec = op("find_all", &[PATH]);
        assert_eq!(first_error(&PATH_ONLY), "find_all: `target` is a path");
    }
}
