//! 入力の読み込み。ファイル名の `-` は標準入出力。

use std::io::Read as _;
use std::path::Path;

use clap::error::ErrorKind as ClapKind;
use miwake::matching::MaskMode;
use miwake::{Error, Image, Result};

use crate::report::Failure;
use crate::syntax::Val;

/// 標準入出力を表すファイル名か。
pub(crate) fn is_std(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// エラーの文に添える入力の名前。
pub(crate) fn input_name(path: &Path) -> String {
    if is_std(path) {
        "standard input".to_string()
    } else {
        path.display().to_string()
    }
}

/// 入力の中身を読む。エラーに名前は添えない。
pub(crate) fn read_raw(path: &Path) -> std::io::Result<Vec<u8>> {
    if is_std(path) {
        let mut bytes = Vec::new();
        std::io::stdin().lock().read_to_end(&mut bytes)?;
        Ok(bytes)
    } else {
        std::fs::read(path)
    }
}

/// JSON 入力の先頭の BOM を調べる。UTF-8 なら読み飛ばし、UTF-16 なら保存し直すように伝える。
pub(crate) fn json_bytes(bytes: &[u8]) -> Result<&[u8]> {
    match bytes {
        [0xef, 0xbb, 0xbf, rest @ ..] => Ok(rest),
        [0xff, 0xfe, ..] | [0xfe, 0xff, ..] => Err(Error::invalid(
            "the JSON input is encoded as UTF-16. Save it as UTF-8",
        )),
        _ => Ok(bytes),
    }
}

/// 画像を読む。`miwake::open` と同じく、形式は中身で判定し、EXIF の向きを画素に反映する。
/// エラーには入力の名前を添える。
pub(crate) fn image(path: &Path) -> Result<Image> {
    let bytes = read_raw(path).map_err(|e| Error::from(e).with_context(input_name(path)))?;
    miwake::decode(&bytes).map_err(|e| e.with_context(input_name(path)))
}

/// マスクの値 (`alpha`、`off`、または画像ファイル) のうち、ファイルのもの。
pub(crate) fn mask_path(v: &Val) -> Option<&Path> {
    match v {
        Val::Text(s) if s != "alpha" && s != "off" => Some(Path::new(s)),
        _ => None,
    }
}

/// マスクの値を読む。画像ファイルはテンプレートと同じく読む。
pub(crate) fn mask(v: &Val) -> Result<MaskMode> {
    match (v, mask_path(v)) {
        (_, Some(path)) => image(path).map(MaskMode::Image),
        (Val::Text(s), None) if s == "alpha" => Ok(MaskMode::Alpha),
        (Val::Text(s), None) if s == "off" => Ok(MaskMode::Off),
        (other, _) => unreachable!("the parser reads a mask as text, not {other:?}"),
    }
}

/// 入力のパスのうち 2 つ以上が標準入力 (`-`) なら、コマンドラインの誤り (clap の
/// `ArgumentConflict`) にする。入出力の前に、入力のパスだけを渡して呼ぶ (出力の `-` は標準出力)。
pub(crate) fn only_one_stdin<'a>(
    subcommand: &str,
    paths: impl IntoIterator<Item = &'a Path>,
) -> std::result::Result<(), Failure> {
    if paths.into_iter().filter(|p| is_std(p)).count() > 1 {
        return Err(crate::report::usage_error(
            subcommand,
            ClapKind::ArgumentConflict,
            "only one input can be - (standard input)",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::ExitCode;

    use clap::error::ErrorKind as ClapKind;

    use crate::report::Failure;

    /// 標準入力に数えるのは `-` だけ。誤りには、渡したサブコマンドの使い方を添える。
    #[test]
    fn only_a_dash_is_standard_input() {
        let check = |names: &[&str]| super::only_one_stdin("info", names.iter().map(Path::new));
        assert!(check(&[]).is_ok());
        assert!(check(&["-", "a.png", "./-", "--"]).is_ok());
        match check(&["a.png", "-", "-"]) {
            Err(Failure::Usage(e)) => {
                assert_eq!(e.kind(), ClapKind::ArgumentConflict);
                assert_eq!(
                    e.render().to_string(),
                    "error: only one input can be - (standard input)\n\n\
                     Usage: miwake info [OPTIONS] <FILE>...\n\n\
                     For more information, try '--help'.\n"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    /// コマンドラインを読んで、convert か find を実行する。
    fn run(args: &[&str]) -> Result<ExitCode, Failure> {
        let m = crate::command()
            .try_get_matches_from(["miwake"].iter().chain(args).copied())
            .unwrap_or_else(|e| panic!("{args:?}: {e}"));
        match m.subcommand() {
            Some(("convert", sub)) => crate::convert::run(sub, false),
            Some(("find", sub)) => crate::find::run(sub, false),
            other => unreachable!("{other:?}"),
        }
    }

    /// 標準入力を 2 度読もうとするコマンドラインは、clap の種類 ArgumentConflict の誤り。入出力
    /// より前に見つける (先に読めば、無いファイル missing.* のエラーになる)。
    #[test]
    fn standard_input_twice_is_an_argument_conflict() {
        for args in [
            &[
                "convert",
                "-",
                "out.png",
                "--pipeline",
                "missing.json",
                "--pipeline",
                "-",
            ][..],
            &[
                "convert",
                "in.png",
                "out.png",
                "--pipeline",
                "missing.json",
                "--pipeline",
                "-",
                "--pipeline",
                "-",
            ],
            &["find", "missing.png", "-", "--mask", "-"],
        ] {
            match run(args) {
                Err(Failure::Usage(e)) => {
                    assert_eq!(e.kind(), ClapKind::ArgumentConflict, "{args:?}");
                    let text = e.render().to_string();
                    assert!(
                        text.starts_with("error: only one input can be - (standard input)\n"),
                        "{args:?}: {text}"
                    );
                }
                other => panic!("{args:?}: {other:?}"),
            }
        }
    }
}
