//! オプションの値の書き方。
//!
//! オプションの表 (`generated/options.rs`) は操作の宣言から生成する。ここでは表の型に従って
//! 値を読む。
//!
//! - 操作のオプションの値は `,` で区切った項目の列。項目は位置 (param の宣言の順) か名前つき
//!   (`name=value`) で、名前つきの項目の後に位置の項目は置けない。矩形は 4 項目、数の列と点
//!   (`x:y`) の列は次の名前つきの項目までの項目をすべて取る。[`Slot::Joined`] の param の組は
//!   1 項目にまとめて書く (resize の `320x240`)。
//! - 設定のオプション (`--threshold` など) の値は param 1 つ。3 状態の param は `none` が null。
//! - 値は `-` で始まってもよい (`--rotate90 -1`、`--threshold -1e-3`)。`--` で始まる値は、
//!   値の代わりに次のオプションを取ったものとして拒む。空の値も拒む (シェルの変数が空のときに
//!   既定値で黙って進まないように)。
//!
//! 書き方の誤りは clap のエラー (種類 usage) にする。値の意味の検査 (resize の 0 など) は、
//! 即時のメソッドと同じ関数がする。

use std::ffi::OsStr;
use std::time::Duration;

use clap::builder::TypedValueParser;
use clap::error::ErrorKind;
use clap::{Arg, ArgAction, ArgMatches, Command};

/// param の型。
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ty {
    /// `true` か `false`。
    Bool,
    /// 0 以上、型の最大値以下の整数。宣言の範囲は誤りの文にだけ使う。
    UInt(u64, Option<(u64, u64)>),
    /// 型の最小値以上、最大値以下の整数。宣言の範囲は誤りの文にだけ使う。
    Int(i64, i64, Option<(i64, i64)>),
    /// 有限の数。
    F64,
    /// 数の列。
    F64List,
    /// 点 `x:y` の列。
    Points,
    /// 画素の座標 `x,y`。
    PixelPoint,
    /// 矩形 `x,y,width,height`。
    Rect,
    /// チャネルの指定 (Pipeline の JSON と同じ書き方)。
    Channels,
    /// 列挙。値はどれかの公開名。
    Enum(&'static [&'static str]),
    /// 0 以上の秒。
    Seconds,
    /// テンプレートのマスク。`alpha`、`off`、または画像ファイルのパス。
    Mask,
}

/// 言語によらない平らな引数。
#[derive(Debug)]
pub(crate) struct Param {
    /// 公開名 (Pipeline の JSON のキー)。
    pub(crate) name: &'static str,
    pub(crate) ty: Ty,
    pub(crate) required: bool,
    /// `none` (null) を取る (3 状態の param)。
    pub(crate) null: bool,
}

/// 操作のオプションの形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// 値を取らない (`--flip-vertical`)。
    Bare,
    /// 値は `=` でつないだときだけ取る (`--gray`、`--gray=bt709`)。
    Flag,
    /// 値が要る (`--crop 100,80,640,360`)。
    Value,
}

/// 値を書かなかった回 (`--gray`) に clap が渡す値 (`default_missing_value`)。コマンドラインには
/// NUL を書けないので、書いた値 (`--gray=` の空の値など) と紛れない。
const NO_VALUE: &str = "\0";

/// 位置の項目。
#[derive(Clone, Copy, Debug)]
pub(crate) enum Slot {
    /// param 1 つ。
    One(usize),
    /// 文字でつないで 1 項目に書く param の組。
    Joined(&'static [usize], char),
}

/// convert の操作のオプション (Pipeline の操作 1 つ)。
#[derive(Debug)]
pub(crate) struct OpOption {
    /// 操作の名前 (Pipeline の `op`。clap の id にも使う)。
    pub(crate) op: &'static str,
    pub(crate) long: &'static str,
    pub(crate) form: Form,
    pub(crate) params: &'static [Param],
    pub(crate) slots: &'static [Slot],
    pub(crate) value_name: &'static str,
    pub(crate) help: &'static str,
    pub(crate) long_help: &'static str,
}

/// 設定のオプション (param 1 つ)。
#[derive(Debug)]
pub(crate) struct Setting {
    /// param。名前は clap の id にも使う。
    pub(crate) param: Param,
    pub(crate) long: &'static str,
    /// `--all` のときだけ使える。
    pub(crate) all_only: bool,
    pub(crate) value_name: &'static str,
    pub(crate) help: &'static str,
    pub(crate) long_help: &'static str,
}

/// 読んだ値。型は param の型に従う。
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Val {
    /// `none` (3 状態の param の null)。
    Null,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Float(f64),
    Floats(Vec<f64>),
    Points(Vec<(f64, f64)>),
    PixelPoint(u64, u64),
    Rect(miwake::Rect),
    Seconds(Duration),
    Channels(Channels),
    /// 列挙の値の公開名。
    Name(&'static str),
    /// 文字列 (マスク)。
    Text(String),
}

/// チャネルの指定。
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Channels {
    /// `color`、`all`、`alpha`、`gray`、または文字の組み合わせ。
    Name(String),
    /// チャネル番号のビットマスク。
    Mask(u8),
}

impl Val {
    /// Pipeline の JSON (版 1) の値。
    pub(crate) fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Val::Null => J::Null,
            Val::Bool(b) => J::from(*b),
            Val::UInt(n) => J::from(*n),
            Val::Int(n) => J::from(*n),
            Val::Float(f) => J::from(*f),
            Val::Floats(v) => v.iter().copied().map(J::from).collect(),
            Val::Points(v) => v.iter().map(|&(x, y)| J::from(vec![x, y])).collect(),
            Val::PixelPoint(x, y) => serde_json::json!([x, y]),
            Val::Rect(r) => serde_json::json!({
                "x": r.x, "y": r.y, "width": r.width, "height": r.height
            }),
            Val::Seconds(d) => J::from(d.as_secs_f64()),
            Val::Channels(Channels::Name(s)) => J::from(s.as_str()),
            Val::Channels(Channels::Mask(m)) => J::from(*m),
            Val::Name(s) => J::from(*s),
            Val::Text(s) => J::from(s.as_str()),
        }
    }
}

/// 読んだ値を Rust の値にする (生成した `options.rs` が使う)。値は param の型に合わせて
/// 読んであるので、型の違いは内部の不具合。
pub(crate) trait FromVal: Sized {
    fn from_val(v: &Val) -> Self;
}

/// 型の違う値 (内部の不具合)。
fn mismatch(v: &Val, ty: &str) -> ! {
    unreachable!("the parser makes a {ty}, not {v:?}")
}

macro_rules! from_uint {
    ($($t:ty),*) => {$(
        impl FromVal for $t {
            fn from_val(v: &Val) -> $t {
                match v {
                    Val::UInt(n) => <$t>::try_from(*n).unwrap_or_else(|_| mismatch(v, stringify!($t))),
                    _ => mismatch(v, stringify!($t)),
                }
            }
        }
    )*};
}

from_uint!(u8, u32, usize);

impl FromVal for u64 {
    fn from_val(v: &Val) -> u64 {
        match v {
            Val::UInt(n) => *n,
            _ => mismatch(v, "u64"),
        }
    }
}

impl FromVal for i32 {
    fn from_val(v: &Val) -> i32 {
        match v {
            Val::Int(n) => i32::try_from(*n).unwrap_or_else(|_| mismatch(v, "i32")),
            _ => mismatch(v, "i32"),
        }
    }
}

impl FromVal for bool {
    fn from_val(v: &Val) -> bool {
        match v {
            Val::Bool(b) => *b,
            _ => mismatch(v, "bool"),
        }
    }
}

impl FromVal for f64 {
    fn from_val(v: &Val) -> f64 {
        match v {
            Val::Float(f) => *f,
            _ => mismatch(v, "number"),
        }
    }
}

impl FromVal for miwake::Rect {
    fn from_val(v: &Val) -> miwake::Rect {
        match v {
            Val::Rect(r) => *r,
            _ => mismatch(v, "rectangle"),
        }
    }
}

impl FromVal for Duration {
    fn from_val(v: &Val) -> Duration {
        match v {
            Val::Seconds(d) => *d,
            _ => mismatch(v, "duration"),
        }
    }
}

/// 設定の値 (指定が無ければ `None`)。
pub(crate) fn setting<'a>(matches: &'a ArgMatches, name: &str) -> Option<&'a Val> {
    matches.get_one::<Val>(name)
}

/// 操作のオプションの値。
#[derive(Clone, Debug)]
pub(crate) struct OpValue {
    /// 書かれた値 (値の無い `--gray` なら空)。
    pub(crate) text: String,
    /// param ごとの値 (省略したものは `None`)。
    pub(crate) values: Vec<Option<Val>>,
}

impl OpOption {
    /// clap の引数。どのオプションも何度でも書け、出てきた位置 (`ArgMatches::indices_of`) で
    /// 順を決める。
    pub(crate) fn arg(&'static self) -> Arg {
        let arg = Arg::new(self.op)
            .long(self.long)
            .action(ArgAction::Append)
            .value_parser(OpParser(self))
            .help(self.help)
            .long_help(self.long_help);
        match self.form {
            Form::Bare => arg.num_args(0).default_missing_value(NO_VALUE),
            Form::Flag => arg
                .num_args(0..=1)
                .require_equals(true)
                .default_missing_value(NO_VALUE)
                .value_name(self.value_name),
            Form::Value => arg
                .num_args(1)
                .value_name(self.value_name)
                .allow_hyphen_values(true),
        }
    }

    /// 空の値を拒む理由。
    fn empty_value(&self) -> String {
        match self.form {
            Form::Value => format!("the value is empty (the items are {})", self.value_name),
            Form::Bare | Form::Flag => format!(
                "the value is empty; write --{} without = to use the defaults",
                self.long
            ),
        }
    }

    /// オプションを書かれたとおりに示す (`--resize 320x`、`--gray=bt709`、`--invert`)。
    pub(crate) fn label(&self, text: &str) -> String {
        match self.form {
            _ if text.is_empty() => format!("--{}", self.long),
            Form::Value => format!("--{} {text}", self.long),
            Form::Bare | Form::Flag => format!("--{}={text}", self.long),
        }
    }

    /// 値を読む。param ごとの値 (省略したものは `None`) を返す。`text` が [`NO_VALUE`] なら
    /// 値を書かなかった回 (`--gray`) で、どの param も既定値。誤りは、空の値と空の項目、前の
    /// 項目から順に項目ごと、必須の param の順に調べ、最初の 1 つを返す。
    pub(crate) fn parse(&self, text: &str) -> Result<Vec<Option<Val>>, String> {
        let items: Vec<&str> = if text == NO_VALUE {
            Vec::new()
        } else if text.trim().is_empty() {
            return Err(self.empty_value());
        } else {
            split_items(text)?
        };
        let mut values: Vec<Option<Val>> = vec![None; self.params.len()];
        let mut slot = 0;
        let mut named = false;
        let mut i = 0;
        while i < items.len() {
            let item = items[i];
            // 続く項目 (次の名前つきの項目まで)。矩形と列が使う
            let rest = &items[i + 1..];
            let rest = &rest[..rest.iter().take_while(|s| !s.contains('=')).count()];
            if let Some((name, first)) = item.split_once('=') {
                named = true;
                i += 1 + self.read_named(name, first, rest, &mut values)?;
                continue;
            }
            if named {
                return Err(format!(
                    "`{item}` comes after a named value; give it by name (name=value)"
                ));
            }
            match self.slots.get(slot) {
                None if self.params.is_empty() => {
                    return Err(format!("--{} takes no value", self.long));
                }
                None => {
                    return Err(format!(
                        "too many values (the items are {})",
                        self.value_name
                    ));
                }
                Some(&Slot::One(p)) => {
                    let (val, used) = read(&self.params[p], item, rest)?;
                    values[p] = Some(val);
                    i += 1 + used;
                }
                Some(&Slot::Joined(ps, sep)) => {
                    self.read_joined(item, ps, sep, &mut values)?;
                    i += 1;
                }
            }
            slot += 1;
        }
        self.check_required(&values)?;
        Ok(values)
    }

    /// 名前つきの項目 `name=first` を読み、`values` に入れる。名前と値は前後の空白を除いて
    /// 読む。矩形と列は続く項目 `rest` も取るので、使った続く項目の数を返す。
    fn read_named(
        &self,
        name: &str,
        first: &str,
        rest: &[&str],
        values: &mut [Option<Val>],
    ) -> Result<usize, String> {
        let name = name.trim();
        let Some(p) = self.params.iter().position(|p| p.name == name) else {
            return Err(if self.params.is_empty() {
                format!(
                    "unknown parameter `{name}` (--{} takes no value)",
                    self.long
                )
            } else {
                let names: Vec<&str> = self.params.iter().map(|p| p.name).collect();
                format!(
                    "unknown parameter `{name}` (expected one of {})",
                    names.join(", ")
                )
            });
        };
        if values[p].is_some() {
            return Err(format!("`{name}` is given twice"));
        }
        let first = first.trim();
        if first.is_empty() {
            return Err(format!("`{name}` has no value"));
        }
        let (val, used) = read(&self.params[p], first, rest)?;
        values[p] = Some(val);
        Ok(used)
    }

    /// 文字 `sep` でつないだ 1 項目 (resize の `320x240`) を、param の組 `params` に読む。
    /// 空の部分は省略のまま残す。
    fn read_joined(
        &self,
        item: &str,
        params: &[usize],
        sep: char,
        values: &mut [Option<Val>],
    ) -> Result<(), String> {
        let parts: Vec<&str> = item.split(sep).collect();
        if parts.len() != params.len() {
            let meta: Vec<String> = params
                .iter()
                .map(|&p| self.params[p].name.to_ascii_uppercase())
                .collect();
            return Err(format!(
                "`{item}` is not {}; a part can be left empty, but `{sep}` cannot",
                meta.join(&sep.to_string())
            ));
        }
        for (&p, part) in params.iter().zip(parts) {
            let part = part.trim();
            if !part.is_empty() {
                values[p] = Some(scalar(&self.params[p], part)?);
            }
        }
        Ok(())
    }

    /// 必須の param がすべてあるか。無ければ、宣言の順で最初のものを示す。
    fn check_required(&self, values: &[Option<Val>]) -> Result<(), String> {
        for (p, v) in self.params.iter().zip(values) {
            if p.required && v.is_none() {
                return Err(format!(
                    "`{}` is missing (the items are {})",
                    p.name, self.value_name
                ));
            }
        }
        Ok(())
    }
}

/// 値を `,` で項目に分け、項目の前後の空白を除く。空の項目があれば、その番号 (1 から) を
/// 示す誤りにする。
fn split_items(text: &str) -> Result<Vec<&str>, String> {
    let items: Vec<&str> = text.split(',').map(str::trim).collect();
    if let Some(i) = items.iter().position(|s| s.is_empty()) {
        return Err(format!("item {} is empty", i + 1));
    }
    Ok(items)
}

impl Setting {
    /// clap の引数。
    pub(crate) fn arg(&'static self) -> Arg {
        Arg::new(self.param.name)
            .long(self.long)
            .value_name(self.value_name)
            .num_args(1)
            .action(ArgAction::Set)
            .required(self.param.required)
            .allow_hyphen_values(true)
            .value_parser(SettingParser(self))
            .help(self.help)
            .long_help(self.long_help)
    }

    /// 値を読む。
    pub(crate) fn parse(&self, text: &str) -> Result<Val, String> {
        let p = &self.param;
        match p.ty {
            Ty::Rect | Ty::PixelPoint | Ty::F64List | Ty::Points => {
                let items = split_items(text)?;
                let (val, used) = read(p, items[0], &items[1..])?;
                if used + 1 != items.len() {
                    return Err(format!("too many items for `{}`", p.name));
                }
                Ok(val)
            }
            // パスは空白も含めてそのまま
            Ty::Mask if !text.is_empty() => scalar(p, text),
            _ if text.trim().is_empty() => Err("the value is empty".to_string()),
            _ => scalar(p, text.trim()),
        }
    }
}

/// param の値を、項目 `first` (と、座標・矩形・列なら続く項目 `rest`) から読む。使った続く項目の数も
/// 返す。
fn read(p: &Param, first: &str, rest: &[&str]) -> Result<(Val, usize), String> {
    match p.ty {
        Ty::PixelPoint => {
            let second = rest
                .first()
                .ok_or_else(|| format!("`{}` needs 2 items, x,y", p.name))?;
            let coordinate = |s: &str| {
                s.parse::<u64>().map_err(|_| {
                    format!(
                        "`{}` must be two nonnegative integers x,y (got `{s}`)",
                        p.name
                    )
                })
            };
            Ok((Val::PixelPoint(coordinate(first)?, coordinate(second)?), 1))
        }
        Ty::Rect => {
            if rest.len() < 3 {
                return Err(format!(
                    "`{}` needs 4 items, x,y,width,height (got {})",
                    p.name,
                    1 + rest.len()
                ));
            }
            let mut v = [0u32; 4];
            for (slot, s) in v.iter_mut().zip(std::iter::once(&first).chain(&rest[..3])) {
                *slot = s.parse::<u32>().map_err(|_| {
                    format!(
                        "`{}` must be 4 integers x,y,width,height from 0 to {} (got `{s}`)",
                        p.name,
                        u32::MAX
                    )
                })?;
            }
            Ok((Val::Rect(miwake::Rect::new(v[0], v[1], v[2], v[3])), 3))
        }
        Ty::F64List => {
            let v = std::iter::once(&first)
                .chain(rest)
                .map(|s| {
                    number(s)
                        .ok_or_else(|| format!("`{}` must be finite numbers (got `{s}`)", p.name))
                })
                .collect::<Result<Vec<f64>, String>>()?;
            Ok((Val::Floats(v), rest.len()))
        }
        Ty::Points => {
            let v = std::iter::once(&first)
                .chain(rest)
                .map(|s| {
                    s.split_once(':')
                        .and_then(|(x, y)| Some((number(x.trim())?, number(y.trim())?)))
                        .ok_or_else(|| {
                            format!(
                                "`{}` must be points x:y of finite numbers, e.g. 0:0,0.5:0.6,1:1 \
                                 (got `{s}`)",
                                p.name
                            )
                        })
                })
                .collect::<Result<Vec<(f64, f64)>, String>>()?;
            Ok((Val::Points(v), rest.len()))
        }
        _ => Ok((scalar(p, first)?, 0)),
    }
}

/// 1 項目の値を読む。
fn scalar(p: &Param, s: &str) -> Result<Val, String> {
    if p.null && s == "none" {
        return Ok(Val::Null);
    }
    let bad = |what: String| format!("`{}` must be {what} (got `{s}`)", p.name);
    match p.ty {
        Ty::Bool => match s {
            "true" => Ok(Val::Bool(true)),
            "false" => Ok(Val::Bool(false)),
            _ => Err(bad("true or false".to_string())),
        },
        Ty::UInt(max, range) => s
            .parse::<u64>()
            .ok()
            .filter(|&n| n <= max)
            .map(Val::UInt)
            .ok_or_else(|| {
                let (lo, hi) = range.unwrap_or((0, max));
                bad(format!("an integer from {lo} to {hi}"))
            }),
        Ty::Int(min, max, range) => s
            .parse::<i64>()
            .ok()
            .filter(|n| (min..=max).contains(n))
            .map(Val::Int)
            .ok_or_else(|| {
                let (lo, hi) = range.unwrap_or((min, max));
                bad(format!("an integer from {lo} to {hi}"))
            }),
        Ty::F64 => number(s).map(Val::Float).ok_or_else(|| {
            bad(if p.null {
                "a finite number or none".to_string()
            } else {
                "a finite number".to_string()
            })
        }),
        Ty::Seconds => number(s)
            .and_then(|v| Duration::try_from_secs_f64(v).ok())
            .map(Val::Seconds)
            .ok_or_else(|| bad("a number of seconds, 0 or more".to_string())),
        Ty::Enum(names) => names
            .iter()
            .find(|&&n| n == s)
            .map(|&n| Val::Name(n))
            .ok_or_else(|| bad(format!("one of {}", names.join(", ")))),
        Ty::Channels => channels(s).ok_or_else(|| {
            bad(
                "color, all, alpha, gray, letters from r, g, b, a and y, or a bit mask from 0 \
                 to 255"
                    .to_string(),
            )
        }),
        Ty::Mask => Ok(Val::Text(s.to_string())),
        Ty::Rect | Ty::PixelPoint | Ty::F64List | Ty::Points => unreachable!("read by `read`"),
    }
}

/// 有限の数。
fn number(s: &str) -> Option<f64> {
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// チャネルの指定 (Pipeline の JSON の版 1 と同じ)。名前は [`miwake::Channels::parse_exact`] が
/// 読める形だけを受け、読んだ文字列のまま持つ。
fn channels(s: &str) -> Option<Val> {
    if s.starts_with(|c: char| c.is_ascii_digit()) {
        return s
            .parse::<u8>()
            .ok()
            .map(|m| Val::Channels(Channels::Mask(m)));
    }
    miwake::Channels::parse_exact(s).map(|_| Val::Channels(Channels::Name(s.to_string())))
}

/// 操作のオプションの値を読む clap の値の読み手。
#[derive(Clone)]
struct OpParser(&'static OpOption);

impl TypedValueParser for OpParser {
    type Value = OpValue;

    fn parse_ref(
        &self,
        cmd: &Command,
        arg: Option<&Arg>,
        value: &OsStr,
    ) -> Result<OpValue, clap::Error> {
        let text = utf8(cmd, arg, value)?;
        let values = self
            .0
            .parse(text)
            .map_err(|reason| invalid(cmd, arg, text, &reason))?;
        let text = if text == NO_VALUE { "" } else { text };
        Ok(OpValue {
            text: text.to_string(),
            values,
        })
    }
}

/// 設定のオプションの値を読む clap の値の読み手。
#[derive(Clone)]
struct SettingParser(&'static Setting);

impl TypedValueParser for SettingParser {
    type Value = Val;

    fn parse_ref(
        &self,
        cmd: &Command,
        arg: Option<&Arg>,
        value: &OsStr,
    ) -> Result<Val, clap::Error> {
        let text = utf8(cmd, arg, value)?;
        self.0
            .parse(text)
            .map_err(|reason| invalid(cmd, arg, text, &reason))
    }
}

/// 値を UTF-8 の文字列にする。`--` で始まる値 (`-` で始まる値を取るオプションが、次の
/// オプションを値として取ったもの) は、値が無いものとして拒む。
fn utf8<'a>(cmd: &Command, arg: Option<&Arg>, value: &'a OsStr) -> Result<&'a str, clap::Error> {
    let text = value
        .to_str()
        .ok_or_else(|| invalid(cmd, arg, &value.to_string_lossy(), "the value is not UTF-8"))?;
    if text.starts_with("--") {
        return Err(usage(
            cmd,
            format!(
                "a value is required for '{}' but none was supplied (the next argument '{text}' \
                 is an option)",
                arg_name(arg)
            ),
        ));
    }
    Ok(text)
}

fn invalid(cmd: &Command, arg: Option<&Arg>, value: &str, reason: &str) -> clap::Error {
    usage(
        cmd,
        format!("invalid value '{value}' for '{}': {reason}", arg_name(arg)),
    )
}

/// clap の形のエラー (使い方と `--help` の案内つき)。
fn usage(cmd: &Command, message: String) -> clap::Error {
    clap::Error::raw(ErrorKind::ValueValidation, message).format(&mut cmd.clone())
}

fn arg_name(arg: Option<&Arg>) -> String {
    arg.map_or_else(|| "the value".to_string(), ToString::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{FIND, OPS};

    fn op(name: &str) -> &'static OpOption {
        OPS.iter().find(|o| o.op == name).expect("an operation")
    }

    fn values(name: &str, text: &str) -> Vec<Option<Val>> {
        op(name)
            .parse(text)
            .unwrap_or_else(|e| panic!("--{name} {text}: {e}"))
    }

    fn error(name: &str, text: &str) -> String {
        op(name)
            .parse(text)
            .expect_err(&format!("--{name} {text} is an error"))
    }

    #[test]
    fn positional_items_follow_the_declaration() {
        assert_eq!(
            values("crop", "100,80,640,360"),
            [100, 80, 640, 360].map(|n| Some(Val::UInt(n)))
        );
        assert_eq!(
            values("levels", "0.05, 0.95, 1.2"),
            [
                Some(Val::Float(0.05)),
                Some(Val::Float(0.95)),
                Some(Val::Float(1.2)),
                None,
                None,
                None
            ]
        );
        assert_eq!(values("rotate90", "-1"), [Some(Val::Int(-1))]);
    }

    #[test]
    fn named_items() {
        let v = values("levels", "0.1,gamma=1.2,channels=r");
        assert_eq!(v[0], Some(Val::Float(0.1)));
        assert_eq!(v[1], None);
        assert_eq!(v[2], Some(Val::Float(1.2)));
        assert_eq!(v[5], Some(Val::Channels(Channels::Name("r".to_string()))));
        assert!(error("levels", "0.1,black=0.2").contains("given twice"));
        assert!(error("levels", "gamma=1.2,0.1").contains("comes after a named value"));
        assert!(error("levels", "gama=1.2").contains("unknown parameter `gama`"));
        assert!(error("levels", "black=").contains("has no value"));
    }

    #[test]
    fn circle_center_takes_two_coordinates() {
        let v = values("draw_circle", "30,20,12,1,0,0,thickness=3");
        assert_eq!(v[0], Some(Val::PixelPoint(30, 20)));
        assert_eq!(v[1], Some(Val::UInt(12)));
        assert_eq!(v[2], Some(Val::Floats(vec![1.0, 0.0, 0.0])));
        assert_eq!(v[3], Some(Val::UInt(3)));
        assert_eq!(
            v,
            values(
                "draw_circle",
                "center=30,20,radius=12,color=1,0,0,thickness=3"
            )
        );
        assert!(error("draw_circle", "1").contains("needs 2 items"));
        assert!(error("draw_circle", "1,-2,3,1").contains("nonnegative"));
    }

    #[test]
    fn rectangles_and_lists() {
        let v = values("draw_rect", "10,10,50,30,1,0,0,thickness=2");
        assert_eq!(v[0], Some(Val::Rect(miwake::Rect::new(10, 10, 50, 30))));
        assert_eq!(v[1], Some(Val::Floats(vec![1.0, 0.0, 0.0])));
        assert_eq!(v[2], Some(Val::UInt(2)));
        let v = values("draw_rect", "rect=1,2,3,4,color=0.5");
        assert_eq!(v[0], Some(Val::Rect(miwake::Rect::new(1, 2, 3, 4))));
        assert_eq!(v[1], Some(Val::Floats(vec![0.5])));
        assert!(error("draw_rect", "1,2,3").contains("needs 4 items"));
        // 列は残りの位置の項目をすべて取る
        let v = values("lut", "0,0.2,1,channels=r");
        assert_eq!(v[0], Some(Val::Floats(vec![0.0, 0.2, 1.0])));
        assert!(error("lut", "0,0.2,x").contains("finite numbers"));
        let v = values("curves", "0:0, 0.5:0.6 ,1:1");
        assert_eq!(
            v[0],
            Some(Val::Points(vec![(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)]))
        );
        assert!(error("curves", "0,0,1,1").contains("points x:y"));
    }

    #[test]
    fn joined_items() {
        assert_eq!(values("resize", "320x")[..2], [Some(Val::UInt(320)), None]);
        assert_eq!(values("resize", "x240")[..2], [None, Some(Val::UInt(240))]);
        assert_eq!(
            values("resize", "320x240,contain")[..3],
            [
                Some(Val::UInt(320)),
                Some(Val::UInt(240)),
                Some(Val::Name("contain"))
            ]
        );
        assert_eq!(
            values("resize", "width=320")[..2],
            [Some(Val::UInt(320)), None]
        );
        // 意味の誤り (0) は読み、ライブラリが拒む
        assert_eq!(values("resize", "0x")[0], Some(Val::UInt(0)));
        assert!(error("resize", "320").contains("is not WIDTHxHEIGHT"));
        assert!(error("resize", "320X240").contains("is not WIDTHxHEIGHT"));
        assert!(error("resize", "-1x").contains("an integer from 1"));
    }

    #[test]
    fn integer_ranges_do_not_change_which_values_the_parser_accepts() {
        let quality = crate::options::OUTPUT
            .iter()
            .find(|s| s.param.name == "quality")
            .unwrap();
        assert_eq!(quality.parse("101"), Ok(Val::UInt(101)));
        assert_eq!(values("posterize", "1")[0], Some(Val::UInt(1)));
    }

    #[test]
    fn values_by_form() {
        // 値を書かなかった回
        assert_eq!(values("gray", NO_VALUE), [None]);
        assert!(values("flip_vertical", NO_VALUE).is_empty());
        assert!(error("flip_vertical", "1").contains("takes no value"));
        // 書いた空の値は、既定値で黙って進まずにエラー
        assert!(error("gray", "").contains("write --gray without = to use the defaults"));
        assert!(error("levels", "").contains("the value is empty"));
        assert!(error("levels", " ").contains("the value is empty"));
        assert_eq!(values("gray", "bt709"), [Some(Val::Name("bt709"))]);
        assert!(error("gray", "bt2020").contains("one of bt601, bt709, average"));
        assert!(error("crop", "1,2,3").contains("`height` is missing"));
        assert!(error("crop", "1,2,3,4,5").contains("too many values"));
        assert!(error("crop", "1,,3,4").contains("item 2 is empty"));
        assert!(error("rotate90", "1.5").contains("an integer from -2147483648"));
        assert!(error("gamma", "inf").contains("a finite number"));
        assert_eq!(
            values("invert", "7")[0],
            Some(Val::Channels(Channels::Mask(7)))
        );
        assert!(error("invert", "256").contains("bit mask"));
        assert!(error("invert", "rgbx").contains("bit mask"));
        assert!(error("resize", "320x,linear=yes").contains("true or false"));
    }

    #[test]
    fn settings() {
        let setting = |name: &str| FIND.iter().find(|s| s.param.name == name).unwrap();
        assert_eq!(setting("threshold").parse("none"), Ok(Val::Null));
        assert_eq!(setting("threshold").parse("-0.5"), Ok(Val::Float(-0.5)));
        assert_eq!(setting("threshold").parse("-1e-3"), Ok(Val::Float(-0.001)));
        assert!(setting("threshold").parse("high").is_err());
        assert!(setting("threshold").parse(" ").is_err());
        assert!(setting("mask").parse("").is_err());
        assert!(setting("tolerance").parse("none").is_err());
        assert_eq!(
            setting("roi").parse("1,2,3,4"),
            Ok(Val::Rect(miwake::Rect::new(1, 2, 3, 4)))
        );
        assert!(setting("roi").parse("1,2,3,4,5").is_err());
        assert_eq!(
            setting("deadline").parse("1.5"),
            Ok(Val::Seconds(Duration::from_millis(1500)))
        );
        assert!(setting("deadline").parse("-1").is_err());
        assert_eq!(
            setting("mask").parse("my mask.png"),
            Ok(Val::Text("my mask.png".to_string()))
        );
        assert_eq!(setting("metric").parse("ssd"), Ok(Val::Name("ssd")));
    }

    /// find の設定のオプション。
    fn find_setting(name: &str) -> &'static Setting {
        FIND.iter()
            .find(|s| s.param.name == name)
            .expect("a setting")
    }

    /// 空の値と空の項目。空の項目は、値を読む前に (読めない項目より先に) 1 から数えた番号で示す。
    #[test]
    fn empty_values_and_items() {
        assert_eq!(
            error("levels", " \t"),
            "the value is empty (the items are BLACK,WHITE,GAMMA,OUT_BLACK,OUT_WHITE,CHANNELS)"
        );
        assert_eq!(
            error("gray", " "),
            "the value is empty; write --gray without = to use the defaults"
        );
        assert_eq!(
            error("flip_vertical", ""),
            "the value is empty; write --flip-vertical without = to use the defaults"
        );
        assert_eq!(error("crop", ",2,3,4"), "item 1 is empty");
        assert_eq!(error("crop", "1,2,3,4,"), "item 5 is empty");
        assert_eq!(error("crop", "1, \t,3,4"), "item 2 is empty");
        assert_eq!(error("crop", "x,,3,4"), "item 2 is empty");
        assert_eq!(error("levels", "black=,,"), "item 2 is empty");
        assert_eq!(error("draw_rect", "1,2,3,4,,1"), "item 5 is empty");
        // 設定の値
        assert_eq!(
            find_setting("threshold").parse(" "),
            Err("the value is empty".to_string())
        );
        assert_eq!(
            find_setting("roi").parse(" "),
            Err("item 1 is empty".to_string())
        );
        assert_eq!(
            find_setting("roi").parse("1,2,3,4,"),
            Err("item 5 is empty".to_string())
        );
    }

    /// 結合した項目 (`WIDTHxHEIGHT`) の部分は空にでき、空の部分は省略になる。区切りの数は
    /// 変えられない。
    #[test]
    fn joined_parts_can_be_empty() {
        assert_eq!(values("resize", "x"), [None, None, None, None, None]);
        assert_eq!(
            values("resize", " 16 x 9 , contain")[..3],
            [
                Some(Val::UInt(16)),
                Some(Val::UInt(9)),
                Some(Val::Name("contain"))
            ]
        );
        // 空にした部分は、後から名前で書ける
        assert_eq!(
            values("resize", "x,width=5")[..2],
            [Some(Val::UInt(5)), None]
        );
        assert_eq!(
            error("resize", "320"),
            "`320` is not WIDTHxHEIGHT; a part can be left empty, but `x` cannot"
        );
        assert_eq!(
            error("resize", "320x240x1"),
            "`320x240x1` is not WIDTHxHEIGHT; a part can be left empty, but `x` cannot"
        );
        assert_eq!(
            error("resize", "ax-1"),
            "`width` must be an integer from 1 to 4294967295 (got `a`)"
        );
        assert_eq!(
            error("resize", "x-1"),
            "`height` must be an integer from 1 to 4294967295 (got `-1`)"
        );
    }

    /// 名前つきの項目は、名前、重複、空の値の順に調べる。名前つきの項目の後ろには位置の項目を
    /// 置けない。
    #[test]
    fn named_item_errors() {
        assert_eq!(
            values("levels", " black = 0.1 , white= 0.9 ")[..3],
            [Some(Val::Float(0.1)), Some(Val::Float(0.9)), None]
        );
        assert_eq!(
            error("levels", "gama=1,gama=2"),
            "unknown parameter `gama` (expected one of black, white, gamma, out_black, out_white, \
             channels)"
        );
        assert_eq!(
            error("levels", " = 1"),
            "unknown parameter `` (expected one of black, white, gamma, out_black, out_white, \
             channels)"
        );
        assert_eq!(
            error("flip_vertical", "a=1"),
            "unknown parameter `a` (--flip-vertical takes no value)"
        );
        assert_eq!(
            error("flip_vertical", "1"),
            "--flip-vertical takes no value"
        );
        assert_eq!(error("levels", "gamma=1,gamma=2"), "`gamma` is given twice");
        assert_eq!(error("crop", "1,2,3,4,x=5"), "`x` is given twice");
        assert_eq!(error("resize", "320x,width=5"), "`width` is given twice");
        assert_eq!(
            error("levels", "black=0.1,black="),
            "`black` is given twice"
        );
        assert_eq!(error("levels", "black= ,white=1"), "`black` has no value");
        // 名前つきの項目より後ろの位置の項目
        assert_eq!(
            error("levels", "gamma=1.2,0.1"),
            "`0.1` comes after a named value; give it by name (name=value)"
        );
        assert_eq!(
            error("resize", "width=5,x240"),
            "`x240` comes after a named value; give it by name (name=value)"
        );
        assert_eq!(
            error("lut", "channels=r,0,1"),
            "`0` comes after a named value; give it by name (name=value)"
        );
    }

    /// 矩形は続く 3 項目を取り、数と点の列は次の名前つきの項目までをすべて取る。取らなかった
    /// 項目は次の param に進む。
    #[test]
    fn items_taken_by_rectangles_and_lists() {
        let rect = |x, y, w, h| Some(Val::Rect(miwake::Rect::new(x, y, w, h)));
        assert_eq!(
            values("draw_rect", "1,2,3,4,5"),
            [rect(1, 2, 3, 4), Some(Val::Floats(vec![5.0])), None]
        );
        assert_eq!(
            values("draw_rect", "color=1,0,0,rect=5,6,7,8,thickness=3"),
            [
                rect(5, 6, 7, 8),
                Some(Val::Floats(vec![1.0, 0.0, 0.0])),
                Some(Val::UInt(3))
            ]
        );
        let v = values("pad", "fill=0.1,0.2,0.3,left=1");
        assert_eq!(v[0], Some(Val::UInt(1)));
        assert_eq!(v[5], Some(Val::Floats(vec![0.1, 0.2, 0.3])));
        assert_eq!(
            values("pad", "1,2,3,4,constant,0.1,0.2,0.3")[4..],
            [
                Some(Val::Name("constant")),
                Some(Val::Floats(vec![0.1, 0.2, 0.3]))
            ]
        );
        assert_eq!(
            values("curves", "points=0:0"),
            [Some(Val::Points(vec![(0.0, 0.0)])), None]
        );
        assert_eq!(
            error("draw_rect", "1,2,3,color=1"),
            "`rect` needs 4 items, x,y,width,height (got 3)"
        );
        assert_eq!(
            error("draw_rect", "rect=1,2,color=1"),
            "`rect` needs 4 items, x,y,width,height (got 2)"
        );
        assert_eq!(
            error("draw_rect", "rect=1,2,3,4,1,0,0"),
            "`1` comes after a named value; give it by name (name=value)"
        );
        assert_eq!(
            error("draw_rect", "1,2,3,4"),
            "`color` is missing (the items are X,Y,WIDTH,HEIGHT,COLOR...)"
        );
        assert_eq!(
            error("draw_rect", "1,2,x,4,1"),
            "`rect` must be 4 integers x,y,width,height from 0 to 4294967295 (got `x`)"
        );
        assert_eq!(
            error("pad", "1,2,3,4,edge,0.5,mode=reflect"),
            "`mode` is given twice"
        );
        assert_eq!(
            error("lut", "table=0,1,foo=2"),
            "unknown parameter `foo` (expected one of table, channels)"
        );
        assert_eq!(
            error("levels", "0,1,1,0,1,color,7"),
            "too many values (the items are BLACK,WHITE,GAMMA,OUT_BLACK,OUT_WHITE,CHANNELS)"
        );
        // 設定の矩形は、ちょうど 4 項目
        assert_eq!(
            find_setting("roi").parse(" 10, 5 ,40,30"),
            Ok(Val::Rect(miwake::Rect::new(10, 5, 40, 30)))
        );
        assert_eq!(
            find_setting("roi").parse("1,2,3"),
            Err("`roi` needs 4 items, x,y,width,height (got 3)".to_string())
        );
        assert_eq!(
            find_setting("roi").parse("1,2,3,4,5"),
            Err("too many items for `roi`".to_string())
        );
    }

    /// マスクの値はパスとして空白も含めてそのまま持ち、空の値だけを拒む。`alpha` と `off` は
    /// 空白の無いものだけ。ほかの設定の値は前後の空白を除いて読む。
    #[test]
    fn mask_paths_keep_their_spaces() {
        let mask = find_setting("mask");
        assert_eq!(
            mask.parse(" my mask.png "),
            Ok(Val::Text(" my mask.png ".to_string()))
        );
        assert_eq!(mask.parse(" "), Ok(Val::Text(" ".to_string())));
        assert_eq!(mask.parse(""), Err("the value is empty".to_string()));
        let text = |s: &str| Val::Text(s.to_string());
        assert_eq!(
            crate::input::mask_path(&text("alpha ")),
            Some(std::path::Path::new("alpha "))
        );
        assert_eq!(crate::input::mask_path(&text("alpha")), None);
        assert_eq!(crate::input::mask_path(&text("off")), None);
        assert_eq!(
            find_setting("threshold").parse(" 0.5 "),
            Ok(Val::Float(0.5))
        );
    }
}
