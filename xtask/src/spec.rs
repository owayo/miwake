//! 操作の定義の型 (OpSpec)。
//!
//! 1 つの操作は、言語によらない平らな引数 ([`Param`]: JSON のキー、Python のキーワード
//! 引数、CLI のオプション) と、Rust の引数 ([`Arg`]: facade のメソッドの引数と Pipeline の操作の
//! フィールド) の 2 層で表す。Rust の引数 1 つは 1 つ以上の param から作る (`Levels` は black、
//! white、gamma、out_black、out_white から作る)。
//!
//! Rust の型や式は文字列で持つ。xtask は miwake のクレートに依存しないので、生成物が壊れていても
//! 動く。宣言と関数の型の食い違いは、生成したコード (facade の転送コード、Pipeline の操作と
//! JSON の変換、試験用の `args_check.rs`) のコンパイルで見つける。

/// 英語と日本語の説明。
#[derive(Clone, Copy, Debug)]
pub struct Doc {
    pub en: &'static str,
    pub ja: &'static str,
}

/// [`Doc`] を作る。
pub const fn doc(en: &'static str, ja: &'static str) -> Doc {
    Doc { en, ja }
}

/// リファレンスの節。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Category {
    Io,
    Geometry,
    Color,
    Tone,
    Draw,
    Stats,
    Matching,
}

impl Category {
    pub const ALL: [Category; 7] = [
        Category::Io,
        Category::Geometry,
        Category::Color,
        Category::Tone,
        Category::Draw,
        Category::Stats,
        Category::Matching,
    ];

    pub fn title(self) -> Doc {
        match self {
            Category::Io => doc("Input and output", "入出力"),
            Category::Geometry => doc("Geometry", "幾何"),
            Category::Color => doc("Pixel format and color", "画素の形式と色"),
            Category::Tone => doc("Tone", "階調"),
            Category::Draw => doc("Drawing", "描画"),
            Category::Stats => doc("Statistics", "統計"),
            Category::Matching => doc("Template matching", "テンプレートマッチング"),
        }
    }
}

/// 操作。
#[derive(Debug)]
pub struct OpSpec {
    /// 公開名 (snake_case)。Rust のメソッド、Pipeline の `op`、Python のメソッドの名前。
    pub name: &'static str,
    pub category: Category,
    /// 説明。最初の文は 1 行の要約にする。
    pub doc: Doc,
    pub receiver: Receiver,
    /// Rust の引数。必須のものを先に並べる。
    pub args: &'static [Arg],
    pub returns: Returns,
    /// 呼ぶ Rust の関数。
    pub call: Call,
    /// facade での形。
    pub facade: Facade,
    /// Pipeline v1 に載るかどうか。
    pub pipeline: bool,
    /// facade で要る feature。
    pub feature: Option<&'static str>,
    /// 少なくとも 1 つは値 (null でない) を渡す param の組 (resize の width と height)。
    pub any_of: &'static [&'static str],
    /// Pipeline v1 の JSON の例 (Pipeline に載る操作だけ)。試験で読めることを確かめる。
    pub example: Option<&'static str>,
}

/// 操作の受け手。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receiver {
    /// 画像のメソッド (`img.name(...)`)。
    Image,
    /// モジュールの関数 (`miwake::name(...)`)。
    Module,
}

/// facade での形。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facade {
    /// `ImageExt` のメソッドを生成する。
    Ext,
    /// `Image` がすでに持つメソッド (miwake-core の `crop` など)。生成しない。
    Inherent,
    /// facade に手で書いた関数 (`open` など)。生成しない。
    Manual,
}

/// 呼ぶ Rust の関数。
#[derive(Clone, Copy, Debug)]
pub enum Call {
    /// 自由関数。受け手があれば最初の引数に渡す (`f(img, arg...)`)。
    Function(&'static str),
    /// `Image` のメソッド (`img.method(arg...)`)。
    Method(&'static str),
}

/// 戻り値。
#[derive(Clone, Copy, Debug)]
pub struct Returns {
    /// Rust の型 (`Result` の中身)。完全な道で書く。
    pub rust: &'static str,
    /// `Result` で包むかどうか。
    pub fallible: bool,
    pub doc: Doc,
}

/// 戻り値が画像 1 枚であることを表す Rust の型。
pub const IMAGE: &str = "miwake_core::Image";

/// Rust の引数。
#[derive(Debug)]
pub struct Arg {
    /// Rust の引数の名前 (facade のメソッドの引数、Pipeline の操作のフィールド)。
    pub name: &'static str,
    pub ty: RustTy,
    /// Rust で省略できるか。省略できる引数は `_with` のメソッドにだけ現れる。
    pub optional: bool,
    /// 省略したときの Rust の式 (facade の引数の型)。`None` なら param の既定値から導く
    /// ([`Build::Single`] の param で、既定値があるか、省略できるとき)。
    pub default: Option<&'static str>,
    pub build: Build,
    /// この引数を作る param。
    pub params: &'static [Param],
}

/// Rust の引数の型と、受け渡しの形。
#[derive(Clone, Copy, Debug)]
pub enum RustTy {
    /// `Copy` の値。facade は値で受け取り、Pipeline の操作も値で持つ。
    Copy(&'static str),
    /// `Copy` の構造体。facade は `&T` で受け取り、Pipeline の操作は `T` で持つ。
    CopyRef(&'static str),
    /// 列。facade は `&[T]` で受け取り、Pipeline の操作は `Vec<T>` で持つ。
    Slice(&'static str),
    /// 省略できる列。facade は `Option<&[T]>` で受け取り、Pipeline の操作は `Option<Vec<T>>` で持つ。
    OptSlice(&'static str),
    /// 参照で受け取る値。Pipeline には載らない (`&Image`、`&MatchOptions` など)。
    Ref(&'static str),
    /// ファイルのパス (`impl AsRef<Path>`)。Pipeline には載らない。
    Path,
}

/// param から Rust の引数を作る式。
#[derive(Clone, Copy, Debug)]
pub enum Build {
    /// param が 1 つで、その値をそのまま使う。
    Single,
    /// 式。param の名前をそのままの変数 (変換した Rust の値) として使い、`?` を含んでよい
    /// (`miwake_core::Result` を返す文脈で評価する)。
    Expr(&'static str),
}

/// 言語によらない平らな引数。
#[derive(Debug)]
pub struct Param {
    /// 公開名 (JSON のキー、キーワード引数、CLI のオプション)。
    pub name: &'static str,
    pub ty: Ty,
    pub presence: Presence,
    pub unit: Option<Unit>,
    pub range: Option<Range>,
    pub doc: Doc,
    /// Rust の引数から、この param の Rust の値 (所有する値) を取り出す式。引数の名前を、その値への
    /// 参照の変数として使う。Pipeline の操作から JSON を書くときと、宣言の式を確かめる試験用の
    /// コード (`args_check.rs`) が引数を param に分け直すときに使う。[`Build::Expr`] の引数の param
    /// には、Pipeline に載らない操作でも必ず要る。[`Build::Single`] では `None` (引数そのもの)。
    pub get: Option<&'static str>,
}

/// param の型。
#[derive(Clone, Copy, Debug)]
pub enum Ty {
    Bool,
    U8,
    U32,
    U64,
    I32,
    /// Rust では `usize`。JSON では 0 以上の整数。
    Usize,
    F64,
    /// `f64` の列。
    F64List,
    /// `(x, y)` の列。JSON では `[[x, y], ...]`。
    Points,
    /// 画素の座標。JSON では `[x, y]`。
    PixelPoint,
    /// 矩形。JSON では `{"x": .., "y": .., "width": .., "height": ..}`。
    Rect,
    /// 操作を当てるチャネル (`miwake_ops::Channels`)。
    Channels,
    /// 列挙。
    Enum(&'static EnumSpec),
    /// 秒 (`std::time::Duration`)。Pipeline には載らない。
    Seconds,
    /// 画像。Pipeline には載らない。
    Image,
    /// 画像の列。Pipeline には載らない。
    ImageList,
    /// テンプレートのマスク: `"alpha"`、`"off"`、または画像。Pipeline には載らない。
    Mask,
    /// ファイルのパス。Pipeline には載らない。
    Path,
    /// バイト列。Pipeline には載らない。
    Bytes,
    /// 優先順を保つ色名と 8 bit RGB の組。Pipeline には載らない。
    Palette,
    /// パレット内の色と照合する名前。Pipeline には載らない。
    ColorName,
    /// 色の取得に使う符号付きの (x, y, width, height)。
    SampleRect,
    /// RGB 各 8 bit の組。
    Rgb8,
}

impl Ty {
    /// Pipeline の JSON に書けるかどうか。
    pub fn is_wire(self) -> bool {
        !matches!(
            self,
            Ty::Image
                | Ty::ImageList
                | Ty::Mask
                | Ty::Path
                | Ty::Bytes
                | Ty::Seconds
                | Ty::Palette
                | Ty::ColorName
                | Ty::SampleRect
                | Ty::Rgb8
        )
    }
}

/// 列挙の型。
#[derive(Debug)]
pub struct EnumSpec {
    /// リファレンスと JSON Schema での名前 (snake_case)。
    pub name: &'static str,
    /// Rust の型 (完全な道)。
    pub rust: &'static str,
    /// Pipeline v1 の JSON で使う型の名前。
    pub wire: &'static str,
    pub doc: Doc,
    pub variants: &'static [Variant],
}

/// 列挙の値。
#[derive(Debug)]
pub struct Variant {
    /// 公開名 (JSON の文字列)。
    pub name: &'static str,
    /// Rust の値の名前。
    pub rust: &'static str,
    pub doc: Doc,
}

impl EnumSpec {
    /// 公開名から値を引く。
    pub fn variant(&self, name: &str) -> &Variant {
        self.variants
            .iter()
            .find(|v| v.name == name)
            .unwrap_or_else(|| panic!("{} has no value {name:?}", self.name))
    }
}

/// param を省略できるか、省略と null が何を意味するか。
#[derive(Clone, Copy, Debug)]
pub enum Presence {
    /// 必須。null は誤り。
    Required,
    /// 省略できる。省略すると v1 で固定した既定値になる。null は誤り。
    Default(Lit),
    /// 省略できる。省略と null は同じで、Rust では `None`。`absent` はそのときの意味。
    Optional { absent: Doc },
    /// 省略、null、値がそれぞれ別の意味を持つ (`find` の `threshold`)。
    TriState(&'static TriState),
}

/// 3 つの状態を持つ param の、状態ごとの意味と Rust の値。
#[derive(Debug)]
pub struct TriState {
    /// 3 つの状態をまとめた Rust の型。
    pub rust: &'static str,
    pub omitted: Doc,
    /// 省略したときの Rust の値。
    pub omitted_rust: &'static str,
    pub null: Doc,
    /// null のときの Rust の値。
    pub null_rust: &'static str,
    /// 値があるときの Rust の値。`{}` に値が入る。
    pub value_rust: &'static str,
}

impl TriState {
    /// 値があるときの Rust の値の式 (`value_rust` の `{}` に、値の式 `v` を入れたもの)。
    pub fn value(&self, v: &str) -> String {
        self.value_rust.replace("{}", v)
    }
}

/// 既定値。
#[derive(Clone, Copy, Debug)]
pub enum Lit {
    Bool(bool),
    Int(i64),
    Float(f64),
    /// 列挙の公開名、`channels` の文字列、またはマスクの文字列 (`"alpha"`、`"off"`)。
    Str(&'static str),
    FloatList(&'static [f64]),
}

/// 単位。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// 画素。
    Pixel,
    /// 0〜1 に正規化した値 (整数の画像は値 / 最大値)。
    Normalized,
    /// 画素の数の割合 (0〜1)。
    Fraction,
    /// IoU (重なりの面積 / 和集合の面積)。
    Iou,
    /// 時計回りの 90 度の回数。
    QuarterTurn,
    /// 秒。
    Second,
}

impl Unit {
    pub fn label(self) -> Doc {
        match self {
            Unit::Pixel => doc("pixels", "画素"),
            Unit::Normalized => doc("normalized (0 to 1)", "正規化した値 (0〜1)"),
            Unit::Fraction => doc("fraction of pixels", "画素の割合"),
            Unit::Iou => doc("IoU", "IoU"),
            Unit::QuarterTurn => doc("quarter turns clockwise", "時計回りの 90 度の回数"),
            Unit::Second => doc("seconds", "秒"),
        }
    }
}

/// 値の範囲。リファレンス、JSON Schema、整数の変換エラーに使う。検査は実装の関数が行う。
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub min: Option<Bound>,
    pub max: Option<Bound>,
}

/// 範囲の端。
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    Incl(f64),
    Excl(f64),
}

/// `min` 以上。
pub const fn at_least(min: f64) -> Option<Range> {
    Some(Range {
        min: Some(Bound::Incl(min)),
        max: None,
    })
}

/// `min` より大きい。
pub const fn above(min: f64) -> Option<Range> {
    Some(Range {
        min: Some(Bound::Excl(min)),
        max: None,
    })
}

/// `min` 以上 `max` 以下。
pub const fn between(min: f64, max: f64) -> Option<Range> {
    Some(Range {
        min: Some(Bound::Incl(min)),
        max: Some(Bound::Incl(max)),
    })
}

/// コマンド (`miwake convert`) での操作の値の書き方の例外。
///
/// 既定では、値は param を宣言の順に `,` で区切って並べる (`--crop 100,80,640,360`)。ここに
/// 書いた param の組は、`,` ではなく `sep` でつないだ 1 つの項目にする (resize の
/// `--resize 320x240`)。操作との対応は `ops::cli_forms` に書き、載っていない操作は既定の書き方
/// になる。
#[derive(Debug)]
pub struct CliForm {
    /// 1 つの項目にまとめる param の組。
    pub joined: &'static [Joined],
}

/// 1 つの項目にまとめる param の組。どの param も省略でき、省略した側は空にする (`320x`)。
#[derive(Debug)]
pub struct Joined {
    /// param の名前。宣言で続けて並ぶ整数の param。
    pub params: &'static [&'static str],
    /// つなぐ文字。
    pub sep: char,
}

impl OpSpec {
    /// 必須の Rust の引数。
    pub fn required_args(&self) -> impl Iterator<Item = &Arg> {
        self.args.iter().filter(|a| !a.optional)
    }

    /// `_with` のメソッドがあるかどうか (省略できる Rust の引数があるか)。
    pub fn has_with(&self) -> bool {
        self.args.iter().any(|a| a.optional)
    }

    /// `_with` のメソッドの名前。
    pub fn with_name(&self) -> String {
        // save_with は同期を待つ従来の引数のまま残す。
        if self.name == "save" {
            return "save_with_sync".into();
        }
        format!("{}_with", self.name)
    }

    /// すべての param を順に。
    pub fn params(&self) -> impl Iterator<Item = &Param> {
        self.args.iter().flat_map(|a| a.params.iter())
    }

    /// 名前で param を引く (同じ名前が 2 つあれば、先に宣言した方)。
    pub fn param(&self, name: &str) -> Option<&Param> {
        self.params().find(|p| p.name == name)
    }

    /// Pipeline の操作の名前 (CamelCase)。
    pub fn variant(&self) -> String {
        camel(self.name)
    }
}

/// snake_case を CamelCase にする。
pub fn camel(name: &str) -> String {
    name.split('_')
        .map(|w| {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_ascii_uppercase().to_string() + c.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

/// Rust の予約語なら `r#` を付ける。
pub fn ident(name: &str) -> String {
    const KEYWORDS: [&str; 39] = [
        "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum",
        "extern", "false", "fn", "for", "gen", "if", "impl", "in", "let", "loop", "match", "mod",
        "move", "mut", "pub", "ref", "return", "static", "struct", "trait", "true", "type",
        "unsafe", "use", "where", "while", "abstract", "become", "box",
    ];
    if KEYWORDS.contains(&name) {
        format!("r#{name}")
    } else {
        name.to_string()
    }
}

/// 型や式の中のモジュールの道を落とす (リファレンス用)。
///
/// 道ごとに、大文字で始まる最初の部分から後を残す。`miwake_ops::resize::ResizeOptions` は
/// `ResizeOptions`、`miwake_ops::geometry::PadMode::Constant` は `PadMode::Constant` になる。
/// 大文字で始まる部分が無ければ最後の部分を残す。
pub fn short_type(ty: &str) -> String {
    fn flush(path: &mut String, out: &mut String) {
        if path.is_empty() {
            return;
        }
        let segments: Vec<&str> = path.split("::").collect();
        let keep = segments
            .iter()
            .position(|s| s.starts_with(|c: char| c.is_ascii_uppercase()))
            .unwrap_or(segments.len() - 1);
        out.push_str(&segments[keep..].join("::"));
        path.clear();
    }
    let mut out = String::new();
    let mut path = String::new();
    for c in ty.chars() {
        if c.is_alphanumeric() || c == '_' || c == ':' {
            path.push(c);
        } else {
            flush(&mut path, &mut out);
            out.push(c);
        }
    }
    flush(&mut path, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::short_type;

    #[test]
    fn short_type_keeps_the_type_and_its_variant() {
        assert_eq!(
            short_type("miwake_ops::resize::ResizeOptions"),
            "ResizeOptions"
        );
        assert_eq!(
            short_type("miwake_ops::geometry::PadMode::Constant"),
            "PadMode::Constant"
        );
        assert_eq!(
            short_type("miwake_core::Result<Option<miwake_match::Match>>"),
            "Result<Option<Match>>"
        );
        assert_eq!(short_type("&[(f64, f64)]"), "&[(f64, f64)]");
        assert_eq!(short_type("std::time::Duration"), "Duration");
        assert_eq!(
            short_type("miwake_match::Threshold::Value(0.8)"),
            "Threshold::Value(0.8)"
        );
    }
}
