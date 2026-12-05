//! 入力の読み込みと、出力の書き出し。ファイル名の `-` は標準入出力。

use std::io::Read as _;
use std::path::Path;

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

/// エラーの文に添える出力の名前。
pub(crate) fn output_name(path: &Path) -> String {
    if is_std(path) {
        "standard output".to_string()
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

/// 標準入力を 2 度以上読もうとしているか。
pub(crate) fn stdin_twice<'a>(paths: impl IntoIterator<Item = &'a Path>) -> bool {
    paths.into_iter().filter(|p| is_std(p)).count() > 1
}

/// 書き出す。`-` なら標準出力。エラーには出力の名前を添える。
pub(crate) fn write(path: &Path, bytes: &[u8]) -> std::result::Result<(), Failure> {
    if is_std(path) {
        crate::report::print_bytes(bytes)
    } else {
        std::fs::write(path, bytes)
            .map_err(|e| Failure::Error(Error::from(e).with_context(output_name(path))))
    }
}
