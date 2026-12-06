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

use std::fmt::Write as _;

use super::{Lang, MARK, bound_number, lit_rust};
use crate::spec::{
    Bound, Build, CliForm, EnumSpec, Lit, OpSpec, Param, Presence, Range, RustTy, Ty, ident,
};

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
    /// 宣言の例の JSON と、同じ意味のオプション (`["--crop", "100,80,640,360"]`)。
    example: Option<(&'static str, Vec<String>)>,
}

/// 設定のオプション (find の設定と、convert の出力の設定)。
#[derive(Clone)]
struct Setting {
    param: &'static Param,
    long: String,
    /// `--all` (find_all) のときだけ使える。
    all_only: bool,
}

/// コマンドのオプション。宣言から作り、表とリファレンスを書く。
pub struct Cli {
    ops: Vec<OpOption>,
    find: &'static OpSpec,
    find_all: &'static OpSpec,
    save: &'static OpSpec,
    find_settings: Vec<Setting>,
    output: Vec<Setting>,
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
            match find_settings.iter().find(|a| a.param.name == s.param.name) {
                Some(a) if format!("{:?}", a.param) == format!("{:?}", s.param) => {}
                Some(_) => {
                    return Err(format!(
                        "find and find_all declare `{}` differently",
                        s.param.name
                    ));
                }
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
                .flat_map(|o| [o.spec.name.to_string(), o.long.clone()])
                .chain(
                    output
                        .iter()
                        .flat_map(|s| [s.param.name.to_string(), s.long.clone()]),
                ),
            &CONVERT_RESERVED,
        )?;
        unique(
            "find",
            find_settings
                .iter()
                .flat_map(|s| [s.param.name.to_string(), s.long.clone()]),
            &FIND_RESERVED,
        )?;

        Ok(Cli {
            ops: options,
            find,
            find_all,
            save,
            find_settings,
            output,
        })
    }

    /// `crates/miwake-cli/src/generated/options.rs` (rustfmt にかける前)。
    pub fn options_rs(&self) -> Result<String, String> {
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
            self.find,
            "find",
            "`find` の設定。値の無い設定は宣言の既定値にする。",
        )?);
        s.push_str(&glue(
            self.find_all,
            "find_all",
            "`find_all` (`--all`) の設定。値の無い設定は宣言の既定値にする。",
        )?);
        s.push_str(&glue(
            self.save,
            "save",
            "書き出しの形式と設定 (`save` の引数)。値の無い設定は宣言の既定値にする。",
        )?);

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
            let ty = facade_path(e.rust);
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
            if let Some((json, args)) = &o.example {
                let args: Vec<String> = args.iter().map(|a| format!("{a:?}")).collect();
                writeln!(s, "({json:?}, &[{}]),", args.join(", ")).unwrap();
            }
        }
        s.push_str("];\n");
        Ok(s)
    }

    /// コマンドのリファレンス (Markdown)。
    pub fn reference(&self, lang: Lang) -> String {
        let t = |en, ja| lang.text(en, ja);
        let ops_doc = t("operations.md", "operations.ja.md");
        let mut out = String::new();
        writeln!(out, "<!-- {MARK} -->\n").unwrap();
        writeln!(out, "# {}\n", t("Command line", "コマンドのリファレンス")).unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "This reference is generated by `cargo xtask codegen` from the operation \
                 declarations in `xtask/src/ops/` and the conventions of the command in \
                 `xtask/src/codegen/cli.rs`. Edit those, not this file. [日本語](cli.ja.md)",
                "このリファレンスは、`xtask/src/ops/` の操作の宣言と、`xtask/src/codegen/cli.rs` \
                 にあるコマンドの決まりから、`cargo xtask codegen` が生成したもの。直すときは\
                 このファイルではなくそれらを直す。[English](cli.md)",
            )
        )
        .unwrap();

        // コマンド
        writeln!(out, "## {}\n", t("Commands", "コマンド")).unwrap();
        writeln!(
            out,
            "| {} | {} |\n|---|---|",
            t("Command", "コマンド"),
            t("Description", "説明")
        )
        .unwrap();
        for (usage, anchor, en, ja) in [
            (
                "miwake convert INPUT OUTPUT [OPTIONS]",
                "convert",
                "Apply operations in the order they are given, and write the image.",
                "操作をオプションの順に当てて、画像を書き出す。",
            ),
            (
                "miwake find IMAGE TEMPLATE [OPTIONS]",
                "find",
                "Find a template in an image.",
                "画像からテンプレートを探す。",
            ),
            (
                "miwake recognize IMAGE",
                "recognize",
                "Read text from an image.",
                "画像の文字を認識する。",
            ),
            (
                "miwake info FILE...",
                "info",
                "Show the format, size and channel layout of image files.",
                "画像ファイルの形式、大きさ、チャネルの並びを表示する。",
            ),
        ] {
            writeln!(out, "| [`{usage}`](#{anchor}) | {} |", t(en, ja)).unwrap();
        }
        writeln!(
            out,
            "\n{}\n",
            t(
                "`miwake --help` and `miwake COMMAND --help` list the options, and \
                 `miwake --version` shows the version.",
                "`miwake --help` と `miwake COMMAND --help` でオプションの一覧を、\
                 `miwake --version` で版を表示する。",
            )
        )
        .unwrap();

        // 共通の決まり
        writeln!(out, "## {}\n", t("Common rules", "共通の決まり")).unwrap();
        for item in [
            t(
                "**Output** is text for people by default. With `--json` (anywhere on the command \
                 line), the result is written to standard output as one line of JSON.",
                "**出力** は既定で人が読む形。`--json` (コマンドラインのどこに置いてもよい) を付けると、\
                 結果を 1 行の JSON で標準出力に書く。",
            ),
            t(
                "**`-` as a file name** reads standard input or writes standard output. Only one \
                 input can be `-`. Writing an image to standard output needs `--format`, is \
                 refused when standard output is a terminal, and cannot be combined with `--json`.",
                "**ファイル名の `-`** は、標準入力から読むか、標準出力に書く。`-` にできる入力は 1 つ\
                 だけ。画像を標準出力に書くときは `--format` が要り、標準出力が端末なら書かず、\
                 `--json` とは併用できない。",
            ),
            t(
                "**Option values** may start with `-`, so negative numbers can follow the option: \
                 `--rotate90 -1`, `--brightness-contrast -0.2,0.1`, `--threshold -1e-3`. A value \
                 that starts with `--` is an error (the value is missing), and so is an empty \
                 value such as `--levels=` or `--gray=`.",
                "**オプションの値** は `-` で始まってもよく、負の数はオプションの直後に書ける。\
                 `--rotate90 -1`、`--brightness-contrast -0.2,0.1`、`--threshold -1e-3`。\
                 `--` で始まる値は、値が無いものとしてエラーにする。`--levels=` や `--gray=` の\
                 ような空の値もエラー。",
            ),
            t(
                "**Images are read** as `miwake::open` reads them: the format is decided by the \
                 contents, not the file name, and the EXIF orientation is applied to the pixels.",
                "**画像の読み込み** は `miwake::open` と同じ。形式はファイル名ではなく中身で判定し、\
                 EXIF の向きを画素に反映する。",
            ),
            t(
                "**Errors** are written to standard error as `error[KIND]: MESSAGE`, or with \
                 `--json` as `{\"error\":{\"kind\":\"KIND\",\"message\":\"MESSAGE\"}}`. The kinds \
                 are listed under [Errors](#errors).",
                "**エラー** は標準エラーに `error[KIND]: MESSAGE` の形で書く。`--json` のときは \
                 `{\"error\":{\"kind\":\"KIND\",\"message\":\"MESSAGE\"}}`。種類は\
                 [エラー](#エラー) にある。",
            ),
        ] {
            writeln!(out, "- {item}").unwrap();
        }
        writeln!(
            out,
            "\n| {} | {} |\n|---|---|",
            t("Exit code", "終了コード"),
            t("Meaning", "意味")
        )
        .unwrap();
        writeln!(
            out,
            "| 0 | {} |",
            t("Success (`find`: found)", "成功 (`find` は見つかった)")
        )
        .unwrap();
        writeln!(
            out,
            "| 1 | {} |",
            t("`find`: nothing found", "`find` で見つからなかった")
        )
        .unwrap();
        writeln!(
            out,
            "| 2 | {} |\n",
            t("Error (every command)", "エラー (どのコマンドでも)")
        )
        .unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "If the reader of standard output closes early (`| head`), the command stops \
                 without an error message, and the exit code follows the table for what was done \
                 until then.",
                "標準出力の読み手が先に閉じたとき (`| head`) は、エラーを書かずに終わる。終了コードは、\
                 それまでの結果から上の表のとおりに決まる。",
            )
        )
        .unwrap();

        self.value_rules(&mut out, lang);
        self.convert_section(&mut out, lang, ops_doc);
        self.find_section(&mut out, lang, ops_doc);
        info_section(&mut out, lang);
        writeln!(out, "## recognize\n").unwrap();
        writeln!(out, "`miwake recognize IMAGE [--model-dir DIR] [--format text|json] [--mode auto|accurate] [--charset full|jis] [--ruby] [--threads N]`\n").unwrap();
        writeln!(out, "{}\n", t(
            "Read a file or standard input (`-`). The model directory contains `miwake-ocr-ja.mwk`. It defaults to `MIWAKE_MODEL_DIR` or the platform's user data directory under `miwake/models`. Plain text has one recognized line per output line. With `--format json` or `--json`, `pages[0]` contains the image width, height and ordered lines with text, bounding box, direction, confidence and ruby boxes. Page dimensions and line coordinates are measured after applying EXIF orientation.",
            "画像ファイルまたは標準入力 (`-`) の文字を読む。モデルは指定ディレクトリの `miwake-ocr-ja.mwk`。省略時は `MIWAKE_MODEL_DIR`、次いで OS のユーザーデータディレクトリ下の `miwake/models` を使う。テキストは認識行ごとに改行する。`--format json` または `--json` では `pages[0]` に画像の幅・高さと読み順の行を返す。各行に文字列・矩形・方向・確信度・ルビの矩形が入る。ページの寸法と行の座標は EXIF の向きを反映した後の画像を基準にする。"
        )).unwrap();
        errors_section(&mut out, lang);

        // 末尾の空行を 1 つの改行にする
        let trimmed = out.trim_end().len();
        out.truncate(trimmed);
        out.push('\n');
        out
    }

    /// 操作のオプションの値の決まり。
    fn value_rules(&self, out: &mut String, lang: Lang) {
        let t = |en, ja| lang.text(en, ja);
        writeln!(
            out,
            "## {}\n",
            t("Values of operation options", "操作のオプションの値")
        )
        .unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "The operation options of `convert` are generated from the operation \
                 declarations, and their values follow the same rules.",
                "`convert` の操作のオプションは操作の宣言から生成していて、値はどれも同じ規則で書く。",
            )
        )
        .unwrap();
        let mut rules: Vec<String> = [
            t(
                "An operation without parameters takes no value: `--flip-vertical`.",
                "引数の無い操作は値を取らない。`--flip-vertical`。",
            ),
            t(
                "An operation shown as `--gray[=WEIGHTS]` can be given without a value, and takes a \
                 value only after `=`: `--gray` uses the defaults and `--gray=bt709` sets the \
                 weights. (In `--gray bt709`, `bt709` would be a file name.) These are the \
                 operations whose method in the library can be called without arguments.",
                "`--gray[=WEIGHTS]` と示す操作は値を省略でき、値は `=` でつないだときだけ取る。\
                 `--gray` は既定値で、`--gray=bt709` は重みを指定する (`--gray bt709` の `bt709` は\
                 ファイル名になる)。ライブラリのメソッドを引数なしで呼べる操作がこの形になる。",
            ),
            t(
                "The other operations need a value, after a space or `=`: \
                 `--crop 100,80,640,360`, `--rotate90=1`.",
                "ほかの操作は値が要る。値は空白か `=` の後に書く。`--crop 100,80,640,360`、\
                 `--rotate90=1`。",
            ),
            t(
                "A value is a list of items separated by `,`. The items fill the parameters in \
                 the order of the operation's table below, and parameters left out at the end \
                 take their defaults: `--levels 0.05,0.95,1.2`.",
                "値は `,` で区切った項目の列。項目は下の操作ごとの表の順に引数に当たり、末尾の省略した\
                 引数は既定値になる。`--levels 0.05,0.95,1.2`。",
            ),
            t(
                "An item `name=value` gives a parameter by name (the names are the keys of \
                 pipeline JSON): `--levels gamma=1.2`. After a named item every item must be \
                 named, and a parameter cannot be given twice.",
                "`name=value` の項目は名前で引数を指定する (名前は Pipeline の JSON のキーと同じ)。\
                 `--levels gamma=1.2`。名前つきの項目の後はすべて名前つきにする。同じ引数を 2 度\
                 指定するとエラー。",
            ),
            t(
                "A rectangle is four items, `x,y,width,height`. A list of numbers takes every item \
                 up to the next named item, so parameters after a list can only be given by name: \
                 `--lut 0,0.2,1,channels=r`, `--draw-rect 10,10,50,30,1,0,0,thickness=2`.",
                "矩形は `x,y,width,height` の 4 項目。数の列は次の名前つきの項目までの項目をすべて\
                 取るので、列より後の引数は名前でしか指定できない。`--lut 0,0.2,1,channels=r`、\
                 `--draw-rect 10,10,50,30,1,0,0,thickness=2`。",
            ),
            t(
                "A point is written `x:y`: `--curves 0:0,0.5:0.6,1:1`.",
                "点は `x:y` と書く。`--curves 0:0,0.5:0.6,1:1`。",
            ),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        // 宣言した例外
        for o in &self.ops {
            for slot in &o.slots {
                let Slot::Joined(ix, sep) = slot else {
                    continue;
                };
                let names: Vec<String> = ix
                    .iter()
                    .map(|&i| format!("`{}`", o.params[i].name))
                    .collect();
                let meta = ix
                    .iter()
                    .map(|&i| upper(o.params[i].name))
                    .collect::<Vec<_>>()
                    .join(&sep.to_string());
                let example = o
                    .example
                    .as_ref()
                    .map(|(_, args)| format!(" `{}`", args.join(" ")))
                    .unwrap_or_default();
                rules.push(match lang {
                    Lang::En => format!(
                        "`{}` writes {} as one item, `{meta}`; a part can be left empty:{example}.",
                        o.spec.name,
                        names.join(" and ")
                    ),
                    Lang::Ja => format!(
                        "`{}` は {} を `{meta}` の 1 項目に書き、一部を空にできる。{example}。",
                        o.spec.name,
                        names.join(" と ")
                    )
                    .replace("。 `", "。`"),
                });
            }
        }
        rules.push(
            t(
                "Item values are integers; numbers (finite: `0.5`, `-1`, `1e-3`); `true` or \
                 `false`; the names of enumerations as in pipeline JSON (`bt709`); and \
                 [channels](#channels).",
                "項目の値は、整数、数 (有限の値。`0.5`、`-1`、`1e-3`)、`true` か `false`、Pipeline の \
                 JSON と同じ列挙の名前 (`bt709`)、[チャネル](#channels)。",
            )
            .to_string(),
        );
        for (i, rule) in rules.iter().enumerate() {
            writeln!(out, "{}. {rule}", i + 1).unwrap();
        }
        out.push('\n');

        writeln!(out, "### `channels`\n").unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "Channels an operation changes: `color` (the color channels; alpha is left as is; \
                 the default), `all`, `alpha`, `gray`, letters from `r`, `g`, `b`, `a` and `y` \
                 (`r` is red for both RGB and BGR), or a bit mask of channel indices in memory \
                 order, from 0 to 255. The same as `channels` in pipeline JSON.",
                "操作が変えるチャネル。`color` (色のチャネル。アルファは変えない。既定)、`all`、\
                 `alpha`、`gray`、`r`・`g`・`b`・`a`・`y` の組み合わせ (`r` は RGB でも BGR でも赤)、\
                 またはメモリ上のチャネル番号のビットマスク (0〜255)。Pipeline の JSON の \
                 `channels` と同じ。",
            )
        )
        .unwrap();
    }

    /// convert の節。
    fn convert_section(&self, out: &mut String, lang: Lang, ops_doc: &str) {
        let t = |en, ja| lang.text(en, ja);
        writeln!(out, "## convert\n").unwrap();
        writeln!(out, "`miwake convert INPUT OUTPUT [OPTIONS]`\n").unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "Reads `INPUT`, applies the operation options in the order they appear on the \
                 command line, and writes `OUTPUT`. Each operation option is one operation of \
                 pipeline JSON version 1 with the same defaults, and the result is pixel-for-pixel \
                 the same as calling the methods of `miwake::ImageExt` in the same order. \
                 `--pipeline FILE` applies the operations of a pipeline JSON file at its place in \
                 that order; it can be given more than once and mixed with operation options.",
                "`INPUT` を読み、操作のオプションをコマンドラインに出てきた順に当てて、`OUTPUT` に\
                 書き出す。操作のオプション 1 つは Pipeline の JSON (版 1) の操作 1 つで、既定値も\
                 同じ。結果は、`miwake::ImageExt` のメソッドを同じ順に呼んだものと画素まで同じになる。\
                 `--pipeline FILE` は、Pipeline の JSON ファイルの操作を、その位置で当てる。何度でも\
                 指定でき、操作のオプションと混ぜてよい。",
            )
        )
        .unwrap();
        writeln!(
            out,
            "```sh\nmiwake convert in.jpg out.png --crop 100,80,640,360 --levels 0.05,0.95,1.2 \
             --resize 320x\nmiwake convert in.png out.webp --pipeline recipe.json --gray\n```\n"
        )
        .unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "The output format is decided by the extension of `OUTPUT` (`.png`, `.jpg` or \
                 `.jpeg`, `.webp`, `.bmp`) unless `--format` is given.",
                "出力の形式は、`--format` が無ければ `OUTPUT` の拡張子 (`.png`、`.jpg` か `.jpeg`、\
                 `.webp`、`.bmp`) で決める。",
            )
        )
        .unwrap();

        // 一覧
        writeln!(out, "### {}\n", t("Operations", "操作")).unwrap();
        writeln!(
            out,
            "| {} | {} | {} |\n|---|---|---|",
            t("Option", "オプション"),
            t("Value", "値"),
            t("Description", "説明")
        )
        .unwrap();
        for o in &self.ops {
            let value = match o.form {
                Form::Bare => String::new(),
                Form::Flag => format!("`[={}]`", value_name(&o.params, &o.slots)),
                Form::Value => format!("`{}`", value_name(&o.params, &o.slots)),
            };
            let summary = match lang {
                Lang::En => first_sentence(o.spec.doc.en),
                Lang::Ja => super::split_first_sentence(o.spec.doc.ja).0,
            };
            writeln!(
                out,
                "| [`--{}`](#--{}) | {value} | {summary} |",
                o.long, o.long
            )
            .unwrap();
        }
        writeln!(
            out,
            "| `--pipeline` | `FILE` | {} |\n",
            t(
                "Apply the operations of a pipeline JSON file (version 1).",
                "Pipeline の JSON ファイル (版 1) の操作を当てる。",
            )
        )
        .unwrap();

        for o in &self.ops {
            self.op_section(out, o, lang, ops_doc);
        }

        // 出力の設定
        writeln!(out, "### {}\n", t("Output options", "出力の設定")).unwrap();
        settings_table(out, &self.output, lang, ops_doc);

        // 出力
        writeln!(out, "### {}\n", t("Output", "出力")).unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "Nothing is written on success. With `--json`:",
                "成功したときは何も出さない。`--json` のときは次の形:",
            )
        )
        .unwrap();
        writeln!(
            out,
            "```json\n{{\"input\":\"in.jpg\",\"output\":\"out.png\",\"format\":\"png\",\
             \"width\":320,\"height\":180,\"layout\":\"rgb\",\"sample\":\"u8\",\
             \"pipeline\":{{\"version\":1,\"ops\":[{{\"op\":\"crop\",\"x\":100,\"y\":80,\
             \"width\":640,\"height\":360}},{{\"op\":\"resize\",\"width\":320,\
             \"fit\":\"stretch\",\"filter\":\"lanczos3\",\"linear\":false}}]}}}}\n```\n"
        )
        .unwrap();
        writeln!(
            out,
            "| {} | {} |\n|---|---|",
            t("Field", "項目"),
            t("Description", "説明")
        )
        .unwrap();
        for (field, en, ja) in [
            (
                "`input`, `output`",
                "The file names as given (`-` for standard input).",
                "指定したファイル名 (標準入力は `-`)。",
            ),
            (
                "`format`",
                "The format written: `png`, `jpeg`, `webp` or `bmp`.",
                "書き出した形式。`png`、`jpeg`、`webp`、`bmp`。",
            ),
            (
                "`width`, `height`",
                "The size of the written image in pixels.",
                "書き出した画像の大きさ (画素)。",
            ),
            (
                "`layout`, `sample`",
                "The channel layout (`gray`, `graya`, `rgb`, `rgba`, `bgr`, `bgra`) and the sample \
                 type (`u8`, `u16`, `f32`) of the image before it is encoded.",
                "符号化する前の画像のチャネルの並び (`gray`、`graya`、`rgb`、`rgba`、`bgr`、\
                 `bgra`) とサンプルの型 (`u8`、`u16`、`f32`)。",
            ),
            (
                "`pipeline`",
                "Every operation applied, in order, as pipeline JSON version 1 with all values. It \
                 can be saved and given to `--pipeline`.",
                "当てたすべての操作を、順に、すべての値を書いた Pipeline の JSON (版 1) で表したもの。\
                 保存して `--pipeline` に渡せる。",
            ),
        ] {
            writeln!(out, "| {} | {} |", field_names(field, lang), t(en, ja)).unwrap();
        }
        out.push('\n');
    }

    /// 操作のオプションの節。
    fn op_section(&self, out: &mut String, o: &OpOption, lang: Lang, ops_doc: &str) {
        let t = |en, ja| lang.text(en, ja);
        writeln!(out, "#### `--{}`\n", o.long).unwrap();
        writeln!(
            out,
            "{}{}[{}]({ops_doc}#{})\n",
            lang.pick(o.spec.doc),
            t(" ", ""),
            t("Reference", "リファレンス"),
            o.spec.name
        )
        .unwrap();
        let meta = value_name(&o.params, &o.slots);
        let usage = match o.form {
            Form::Bare => format!("`--{}`", o.long),
            Form::Flag => format!("`--{}`, `--{}={meta}`", o.long, o.long),
            Form::Value => format!("`--{} {meta}`", o.long),
        };
        writeln!(out, "{usage}\n").unwrap();
        if !o.params.is_empty() {
            writeln!(
                out,
                "| {} | {} | {} | {} |\n|---|---|---|---|",
                t("Parameter", "引数"),
                t("Value", "値"),
                t("Default", "既定"),
                t("Description", "説明")
            )
            .unwrap();
            for (i, p) in o.params.iter().enumerate() {
                let named = if positional(&o.slots, i) {
                    String::new()
                } else {
                    t(" (by name only)", " (名前でだけ)").to_string()
                };
                writeln!(
                    out,
                    "| `{}`{named} | {} | {} | {} |",
                    p.name,
                    type_label(p.ty, lang, ops_doc),
                    default_label(p, lang),
                    description(p, lang)
                )
                .unwrap();
            }
            out.push('\n');
        }
        if let Some((json, args)) = &o.example {
            writeln!(
                out,
                "{}\n",
                match lang {
                    Lang::En => format!("Example: `{}` is `{json}`.", args.join(" ")),
                    Lang::Ja => format!("例: `{}` は `{json}` と同じ。", args.join(" ")),
                }
            )
            .unwrap();
        }
    }

    /// find の節。
    fn find_section(&self, out: &mut String, lang: Lang, ops_doc: &str) {
        let t = |en, ja| lang.text(en, ja);
        writeln!(out, "## find\n").unwrap();
        writeln!(out, "`miwake find IMAGE TEMPLATE [OPTIONS]`\n").unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "Finds `TEMPLATE` in `IMAGE`: the best match (`find`), or with `--all` every \
                 match, best first (`find_all`).",
                "`IMAGE` から `TEMPLATE` を探す。最良の 1 件 (`find`)、`--all` なら良い順のすべての\
                 一致 (`find_all`) を返す。",
            )
        )
        .unwrap();
        writeln!(
            out,
            "```sh\nmiwake find screen.png icon.png --threshold 0.9 --all --json\n```\n"
        )
        .unwrap();
        settings_table(out, &self.find_settings, lang, ops_doc);
        writeln!(
            out,
            "{}\n",
            t(
                "`--all` returns every match (`find_all`). The options marked \"only with \
                 `--all`\" need it.",
                "`--all` はすべての一致を返す (`find_all`)。「`--all` のときだけ」の設定は \
                 `--all` と一緒に使う。",
            )
        )
        .unwrap();

        writeln!(out, "### {}\n", t("Output", "出力")).unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "One line per match, best first, and nothing when no match is found:",
                "一致ごとに 1 行を良い順に書く。見つからなければ何も出さない。",
            )
        )
        .unwrap();
        writeln!(
            out,
            "```text\nx=120 y=48 width=32 height=32 score=0.9931\n```\n"
        )
        .unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "With `--json`, one object whose `matches` holds the matches (at most one \
                 without `--all`, and an empty list when no match is found):",
                "`--json` のときは、`matches` に一致を並べたオブジェクトを 1 つ書く (`--all` が無ければ\
                 多くて 1 件、見つからなければ空の列):",
            )
        )
        .unwrap();
        writeln!(
            out,
            "```json\n{{\"matches\":[{{\"x\":120,\"y\":48,\"width\":32,\"height\":32,\
             \"score\":0.9931}}]}}\n```\n"
        )
        .unwrap();
        writeln!(
            out,
            "{}\n",
            t(
                "`x` and `y` are the top-left corner of the match in the image (also with \
                 `--roi`), `width` and `height` the size of the template, and `score` the value of \
                 the metric, written in full in both forms. The exit code is 0 when a match is \
                 found, 1 when none is found, and 2 on errors.",
                "`x` と `y` は画像の座標での一致の左上 (`--roi` があっても画像全体が基準)、`width` と \
                 `height` はテンプレートの大きさ、`score` は指標の値で、どちらの形でも省略せずに書く。\
                 終了コードは、見つかれば 0、見つからなければ 1、エラーなら 2。",
            )
        )
        .unwrap();
    }
}

/// info の節。
fn info_section(out: &mut String, lang: Lang) {
    let t = |en, ja| lang.text(en, ja);
    writeln!(out, "## info\n").unwrap();
    writeln!(out, "`miwake info FILE...`\n").unwrap();
    writeln!(
        out,
        "{}\n",
        t(
            "Inspects the files without decoding the pixels (each file is read whole) and writes \
             one line per file:",
            "ファイルを丸ごと読んで調べ (画素は復号しない)、ファイルごとに 1 行を書く:",
        )
    )
    .unwrap();
    writeln!(
        out,
        "```text\nphoto.jpg: format=jpeg width=4032 height=3024 layout=rgb sample=u8 \
         orientation=6 icc=true\n```\n"
    )
    .unwrap();
    writeln!(
        out,
        "{}\n",
        t(
            "With `--json`, one list with an object for each file that could be read, in the \
             order given:",
            "`--json` のときは、読めたファイルごとのオブジェクトを指定の順に並べた列を 1 つ書く:",
        )
    )
    .unwrap();
    writeln!(
        out,
        "```json\n[{{\"path\":\"photo.jpg\",\"format\":\"jpeg\",\"width\":4032,\"height\":3024,\
         \"layout\":\"rgb\",\"sample\":\"u8\",\"orientation\":6,\"icc\":true}}]\n```\n"
    )
    .unwrap();
    writeln!(
        out,
        "| {} | {} |\n|---|---|",
        t("Field", "項目"),
        t("Description", "説明")
    )
    .unwrap();
    for (field, en, ja) in [
        (
            "`path`",
            "The file name as given (`-` for standard input).",
            "指定したファイル名 (標準入力は `-`)。",
        ),
        (
            "`format`",
            "`png`, `jpeg`, `webp` or `bmp`, decided by the contents.",
            "`png`、`jpeg`、`webp`、`bmp`。中身で判定する。",
        ),
        (
            "`width`, `height`",
            "The size stored in the file, before the EXIF orientation is applied. With \
             orientation 5 to 8, `convert`, `find` and `recognize` see an image of height × width.",
            "ファイルに書かれた大きさで、EXIF の向きを反映する前のもの。向きが 5〜8 なら、\
             `convert`・`find`・`recognize` が読む画像は高さ × 幅になる。",
        ),
        (
            "`layout`, `sample`",
            "The channel layout and the sample type that reading the file gives.",
            "読み込んだときのチャネルの並びとサンプルの型。",
        ),
        (
            "`orientation`",
            "The EXIF orientation, 1 to 8 (1 when the file has none).",
            "EXIF の向き (1〜8。無ければ 1)。",
        ),
        (
            "`icc`",
            "Whether the file has an ICC profile.",
            "ICC プロファイルを持つかどうか。",
        ),
    ] {
        writeln!(out, "| {} | {} |", field_names(field, lang), t(en, ja)).unwrap();
    }
    writeln!(
        out,
        "\n{}\n",
        t(
            "A file that cannot be read is reported on standard error and the other files are \
             still shown; the exit code is then 2. With `--json`, the error carries the file \
             name: `{\"error\":{\"kind\":\"decode\",\"path\":\"bad.png\",\"message\":\"...\"}}`.",
            "読めないファイルは標準エラーに書き、残りのファイルは続けて表示する。そのときの終了\
             コードは 2。`--json` のときは、エラーにファイル名を添える: \
             `{\"error\":{\"kind\":\"decode\",\"path\":\"bad.png\",\"message\":\"...\"}}`。",
        )
    )
    .unwrap();
}

/// エラーの節。
fn errors_section(out: &mut String, lang: Lang) {
    let t = |en, ja| lang.text(en, ja);
    writeln!(out, "## {}\n", t("Errors", "エラー")).unwrap();
    writeln!(
        out,
        "| {} | {} |\n|---|---|",
        t("Kind", "種類"),
        t("Meaning", "意味")
    )
    .unwrap();
    for (kind, en, ja) in [
        (
            "usage",
            "The command line is not valid: a missing command, an unknown option, a missing, \
             empty or malformed value, or options that cannot be used together.",
            "コマンドラインが正しくない。サブコマンドが無い、未知のオプション、値の欠け・空の値・\
             書き方の誤り、併用できないオプションなど。",
        ),
        (
            "invalid_argument",
            "A value is out of range or does not fit the image (`--resize 0x`, a template larger \
             than the image, a broken pipeline file).",
            "値が範囲外か、画像に合わない (`--resize 0x`、画像より大きいテンプレート、壊れた \
             Pipeline のファイルなど)。",
        ),
        (
            "unsupported_format",
            "The file format or the pixel format is not supported.",
            "対応していないファイルの形式や画素の形式。",
        ),
        ("decode", "A broken image file.", "壊れた画像ファイル。"),
        (
            "encode",
            "The image cannot be written in that format.",
            "その形式では書き出せない画像。",
        ),
        (
            "limit_exceeded",
            "The image has more pixels than the limit.",
            "画素数が上限を超えた。",
        ),
        (
            "io",
            "A file cannot be read or written.",
            "ファイルが読めない、書けない。",
        ),
        (
            "time_limit",
            "`find` ran past `--deadline`.",
            "`find` が `--deadline` を超えた。",
        ),
        ("internal", "A bug in miwake.", "miwake の不具合。"),
    ] {
        writeln!(out, "| `{kind}` | {} |", t(en, ja)).unwrap();
    }
    writeln!(
        out,
        "\n{}\n",
        t(
            "The message says where the error happened: the option \
             (`--resize 0x: resize width and height must be positive (got 0xauto)`), the pipeline \
             file and the operation in it (`--pipeline recipe.json: ops[1].levels: ...`), or the \
             file (`in.png: ...`).",
            "文には起きた場所を添える。オプション \
             (`--resize 0x: resize width and height must be positive (got 0xauto)`)、Pipeline の\
             ファイルとその中の操作 (`--pipeline recipe.json: ops[1].levels: ...`)、ファイル \
             (`in.png: ...`) など。",
        )
    )
    .unwrap();
}

/// 項目の名前の並び (`` `input`, `output` ``)。日本語では `、` で区切る。
fn field_names(names: &str, lang: Lang) -> String {
    match lang {
        Lang::En => names.to_string(),
        Lang::Ja => names.replace(", ", "、"),
    }
}

/// 設定の表。
fn settings_table(out: &mut String, settings: &[Setting], lang: Lang, ops_doc: &str) {
    let t = |en, ja| lang.text(en, ja);
    writeln!(
        out,
        "| {} | {} | {} | {} |\n|---|---|---|---|",
        t("Option", "オプション"),
        t("Value", "値"),
        t("Default", "既定"),
        t("Description", "説明")
    )
    .unwrap();
    for s in settings {
        let p = s.param;
        let mut ty = type_label(p.ty, lang, ops_doc);
        if matches!(p.presence, Presence::TriState(_)) {
            ty.push_str(t(" or `none`", "か `none`"));
        }
        let mut desc = description(p, lang);
        if s.all_only {
            desc.push_str(t(" Only with `--all`.", "`--all` のときだけ。"));
        }
        writeln!(
            out,
            "| `--{} {}` | {ty} | {} | {desc} |",
            s.long,
            setting_value_name(p),
            default_label(p, lang)
        )
        .unwrap();
    }
    out.push('\n');
}

/// 名前で操作を引く。
fn lookup(ops: &[&'static OpSpec], name: &str) -> Result<&'static OpSpec, String> {
    ops.iter()
        .copied()
        .find(|o| o.name == name)
        .ok_or_else(|| format!("the command needs the operation `{name}`"))
}

/// 名前が重ならないことを確かめる。
fn unique(
    command: &str,
    names: impl Iterator<Item = String>,
    reserved: &[&str],
) -> Result<(), String> {
    let mut seen: Vec<String> = Vec::new();
    for name in names {
        if reserved.contains(&name.as_str()) {
            return Err(format!(
                "{command}: the option name `{name}` is used by the command itself"
            ));
        }
        // id とオプションの名前が同じもの (`crop`) は 1 度だけ数える
        if seen.last() == Some(&name) {
            continue;
        }
        if seen.contains(&name) {
            return Err(format!("{command}: two options are named `{name}`"));
        }
        seen.push(name);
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
        if matches!(
            p.ty,
            Ty::Image
                | Ty::ImageList
                | Ty::Mask
                | Ty::Path
                | Ty::Bytes
                | Ty::Palette
                | Ty::ColorName
        ) {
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
    let example = match op.example {
        Some(json) => Some((
            json,
            example_args(&long, kind, &params, &slots, json)
                .map_err(|e| format!("{}: example {json}: {e}", op.name))?,
        )),
        None => None,
    };
    Ok(OpOption {
        spec: op,
        long,
        form: kind,
        params,
        slots,
        example,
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
        (Ty::F64List, J::Array(a)) => join(a.iter().map(number).collect()),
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
            });
        }
    }
    Ok(out)
}

/// 設定のオプションにしない型。画像とファイルはコマンドの位置引数で渡し、パレットと色名は
/// コマンドでは渡せない。
fn external(ty: Ty) -> bool {
    matches!(
        ty,
        Ty::Image | Ty::ImageList | Ty::Path | Ty::Bytes | Ty::Palette | Ty::ColorName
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

/// 位置の項目の並び (`X,Y,WIDTH,HEIGHT`、`WIDTHxHEIGHT,FIT,FILTER,LINEAR`)。
fn value_name(params: &[&Param], slots: &[Slot]) -> String {
    slots
        .iter()
        .map(|s| match s {
            Slot::One(i) => match params[*i].ty {
                Ty::Rect => "X,Y,WIDTH,HEIGHT".to_string(),
                Ty::Points => "X:Y...".to_string(),
                Ty::F64List => format!("{}...", upper(params[*i].name)),
                _ => upper(params[*i].name),
            },
            Slot::Joined(ix, sep) => ix
                .iter()
                .map(|&i| upper(params[i].name))
                .collect::<Vec<_>>()
                .join(&sep.to_string()),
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
                let meta = names
                    .iter()
                    .map(|n| upper(n))
                    .collect::<Vec<_>>()
                    .join(&sep.to_string());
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
    if let Some((_, args)) = &o.example {
        write!(s, "\n\nExample: {}", args.join(" ")).unwrap();
    }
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
    if let Some(unit) = p.unit {
        write!(value, " Unit: {}.", unit.label().en).unwrap();
    }
    if let Some(range) = p.range {
        write!(value, " Range: {}.", range_label(range, Lang::En)).unwrap();
    }
    if x.all_only {
        value.push_str(" Only with --all.");
    }
    s.push_str("\n\n");
    s.push_str(&wrap(&value, 76, "", ""));
    s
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
        Ty::Image | Ty::ImageList | Ty::Path | Ty::Bytes | Ty::Palette | Ty::ColorName => {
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
    if let Some(unit) = p.unit {
        match lang {
            Lang::En => write!(s, " Unit: {}.", unit.label().en).unwrap(),
            Lang::Ja => write!(s, "単位: {}。", unit.label().ja).unwrap(),
        }
    }
    if let Some(range) = p.range {
        match lang {
            Lang::En => write!(s, " Range: {}.", range_label(range, lang)).unwrap(),
            Lang::Ja => write!(s, "範囲: {}。", range_label(range, lang)).unwrap(),
        }
    }
    s
}

/// 範囲の説明。
fn range_label(r: Range, lang: Lang) -> String {
    let n = bound_number;
    let part = |b: Bound, upper: bool| match (lang, b, upper) {
        (Lang::En, Bound::Incl(v), false) => format!("≥ {}", n(v)),
        (Lang::En, Bound::Excl(v), false) => format!("> {}", n(v)),
        (Lang::En, Bound::Incl(v), true) => format!("≤ {}", n(v)),
        (Lang::En, Bound::Excl(v), true) => format!("< {}", n(v)),
        (Lang::Ja, Bound::Incl(v), false) => format!("{} 以上", n(v)),
        (Lang::Ja, Bound::Excl(v), false) => format!("{} より大きい", n(v)),
        (Lang::Ja, Bound::Incl(v), true) => format!("{} 以下", n(v)),
        (Lang::Ja, Bound::Excl(v), true) => format!("{} 未満", n(v)),
    };
    match (r.min, r.max) {
        (Some(Bound::Incl(a)), Some(Bound::Incl(b))) => match lang {
            Lang::En => format!("{} to {}", n(a), n(b)),
            Lang::Ja => format!("{}〜{}", n(a), n(b)),
        },
        (min, max) => {
            let parts: Vec<String> = min
                .map(|b| part(b, false))
                .into_iter()
                .chain(max.map(|b| part(b, true)))
                .collect();
            parts.join(lang.text(" and ", "、"))
        }
    }
}

/// 表の param (`Param { .. }`)。
fn param_rs(p: &Param) -> String {
    format!(
        "Param {{ name: {:?}, ty: {}, required: {}, null: {} }}",
        p.name,
        ty_rs(p.ty),
        matches!(p.presence, Presence::Required),
        matches!(p.presence, Presence::TriState(_)),
    )
}

/// 表の型 (`Ty::..`)。
fn ty_rs(ty: Ty) -> String {
    match ty {
        Ty::Bool => "Ty::Bool".to_string(),
        Ty::U8 => "Ty::UInt(u8::MAX as u64)".to_string(),
        Ty::U32 => "Ty::UInt(u32::MAX as u64)".to_string(),
        Ty::U64 => "Ty::UInt(u64::MAX)".to_string(),
        Ty::Usize => "Ty::UInt(usize::MAX as u64)".to_string(),
        Ty::I32 => "Ty::Int(i32::MIN as i64, i32::MAX as i64)".to_string(),
        Ty::F64 => "Ty::F64".to_string(),
        Ty::F64List => "Ty::F64List".to_string(),
        Ty::Points => "Ty::Points".to_string(),
        Ty::Rect => "Ty::Rect".to_string(),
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
        Ty::Image | Ty::ImageList | Ty::Path | Ty::Bytes | Ty::Palette | Ty::ColorName => {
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

/// 設定から、操作の Rust の引数 (画像とファイル以外) を宣言の式で作る関数。
fn glue(op: &'static OpSpec, name: &str, doc: &str) -> Result<String, String> {
    let mut body = String::new();
    let mut values: Vec<(String, String)> = Vec::new();
    for arg in op.args {
        if arg.params.iter().all(|p| external(p.ty)) {
            continue;
        }
        for p in arg.params {
            writeln!(body, "let {} = {};", ident(p.name), param_expr(p, arg.ty)).unwrap();
        }
        let ty = match arg.ty {
            RustTy::Copy(t) | RustTy::CopyRef(t) | RustTy::Ref(t) => facade_path(t),
            RustTy::Slice(t) => format!("Vec<{}>", facade_path(t)),
            RustTy::OptSlice(t) => format!("Option<Vec<{}>>", facade_path(t)),
            RustTy::Path => return Err(format!("{}: `{}` is a path", op.name, arg.name)),
        };
        match arg.build {
            Build::Single => values.push((ident(arg.params[0].name), ty)),
            Build::Expr(e) => {
                writeln!(body, "let {} = {};", ident(arg.name), facade_path(e)).unwrap();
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
    Ok(format!(
        "/// {doc}\npub(crate) fn {name}(matches: &clap::ArgMatches) -> miwake::Result<{ret}> {{\n\
         {body}Ok({value})\n}}\n\n"
    ))
}

/// 設定の値 (`&Val`) から param の Rust の値を作る式。
fn param_expr(p: &Param, arg_ty: RustTy) -> String {
    let get = format!("crate::syntax::setting(matches, {:?})", p.name);
    // 値 1 つを変換する関数と、失敗しうるか
    let (f, fallible) = match p.ty {
        Ty::Mask => ("crate::input::mask".to_string(), true),
        ty => (
            format!("<{} as crate::syntax::FromVal>::from_val", value_ty(ty)),
            false,
        ),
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
            facade_path(&lit_rust(lit, p.ty, arg_ty))
        ),
        Presence::Optional { .. } if fallible => format!("{get}.map({f}).transpose()?"),
        Presence::Optional { .. } => format!("{get}.map({f})"),
        // 宣言の式の道だけを facade の道にする (`call` の `crate::` はコマンドの道)
        Presence::TriState(t) => format!(
            "match {get} {{ None => {}, Some(crate::syntax::Val::Null) => {}, Some(v) => {} }}",
            facade_path(t.omitted_rust),
            facade_path(t.null_rust),
            facade_path(t.value_rust).replace("{}", &call),
        ),
    }
}

/// 設定の値の Rust の型。
fn value_ty(ty: Ty) -> String {
    match ty {
        Ty::Bool => "bool".to_string(),
        Ty::U8 => "u8".to_string(),
        Ty::U32 => "u32".to_string(),
        Ty::U64 => "u64".to_string(),
        Ty::Usize => "usize".to_string(),
        Ty::I32 => "i32".to_string(),
        Ty::F64 => "f64".to_string(),
        Ty::Rect => "miwake::Rect".to_string(),
        Ty::Seconds => "std::time::Duration".to_string(),
        Ty::Enum(e) => facade_path(e.rust),
        _ => unreachable!("checked: not a setting"),
    }
}

/// 宣言の Rust の道 (実装のクレート) を、コマンドから見た facade の道にする。
fn facade_path(code: &str) -> String {
    const MAP: [(&str, &str); 5] = [
        ("miwake_core::", "miwake::"),
        ("miwake_ops::", "miwake::ops::"),
        ("miwake_codec::", "miwake::codec::"),
        ("miwake_match::", "miwake::matching::"),
        ("crate::", "miwake::"),
    ];
    let mut out = String::new();
    let mut rest = code;
    'scan: while let Some(c) = rest.chars().next() {
        let boundary = out
            .chars()
            .last()
            .is_none_or(|p| !(p.is_alphanumeric() || p == '_' || p == ':'));
        if boundary {
            for (from, to) in MAP {
                if let Some(r) = rest.strip_prefix(from) {
                    out.push_str(to);
                    rest = r;
                    continue 'scan;
                }
            }
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_paths() {
        assert_eq!(
            facade_path(
                "miwake_match::MatchOptions { metric, ..miwake_match::MatchOptions::default() }"
            ),
            "miwake::matching::MatchOptions { metric, ..miwake::matching::MatchOptions::default() }"
        );
        assert_eq!(
            facade_path("Option<miwake_codec::FileFormat>"),
            "Option<miwake::codec::FileFormat>"
        );
        assert_eq!(facade_path("miwake_core::Rect"), "miwake::Rect");
        assert_eq!(
            facade_path("crate::OpenOptions::default()"),
            "miwake::OpenOptions::default()"
        );
        // 道の途中は置き換えない
        assert_eq!(facade_path("x::miwake_core::Rect"), "x::miwake_core::Rect");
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
        let args = |name: &str| get(name).example.as_ref().unwrap().1.join(" ");
        assert_eq!(args("crop"), "--crop 100,80,640,360");
        assert_eq!(args("resize"), "--resize 320x");
        assert_eq!(args("gray"), "--gray=bt709");
        assert_eq!(args("auto_level"), "--auto-level");
        assert_eq!(args("curves"), "--curves 0:0,0.5:0.6,1:1");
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
}
