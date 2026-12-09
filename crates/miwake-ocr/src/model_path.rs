//! 認識モデルの配置と、モデルのディレクトリの既定の組。環境変数が指定された場合、その場所だけを使う。

use miwake_core::{Error, Result};
use std::path::{Path, PathBuf};

/// 従来のインストーラが配置する認識モデルのファイル名。
///
/// [`Engine::load_default`](crate::Engine::load_default) は、`MIWAKE_MODEL_DIR` のディレクトリ、または
/// OS のユーザーデータディレクトリの下の `miwake/models` で、既定の組の設定も選択済みのモデルもなければ
/// この名前を使う。
pub const DEFAULT_MODEL_FILE: &str = "miwake-ocr-ja.mwk";

/// DB 行検出モデルの配布名。
pub const DEFAULT_DETECTOR_FILE: &str = "miwake-det-db-small.mwk";

/// モデルのディレクトリに置く、既定の組 (認識モデル・検出モデル・検出の倍率) の設定のファイル名。
///
/// インストーラが、リリースの組をこの名前で置く。UTF-8 のテキストで、1 行に `キー = 値` を 1 つ書く。
/// `#` で始まる行と空行は読まない。
///
/// ```text
/// format = 1
/// recognition = miwake-ocr-ja-current.mwk
/// detector = miwake-det-db-small.mwk
/// detector-scale = 1
/// ```
///
/// - `format`: 形式の版。この版が読むのは 1。
/// - `recognition`: 認識モデルのファイル名。
/// - `detector`: 検出モデルのファイル名。省いた組は、古典的な検出で読む。
/// - `detector-scale`: 検出の入力の倍率 (正の有限の数)。省けば 1。`detector` があるときだけ書ける。
///
/// ファイル名は、このディレクトリの中の名前だけ (区切りの `/`・`\`・`:` を含まない)。知らないキー、
/// 同じキーの重複、値の誤りは、どれもエラーにする。
pub const DEFAULT_SET_FILE: &str = "miwake-ocr-default.txt";

/// インストーラが選択した認識モデルを置く名前。
const SELECTED_MODEL_FILE: &str = "miwake-ocr-ja-current.mwk";

/// モデルのディレクトリの既定の組。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DefaultSet {
    /// 認識モデルのファイル名。
    pub recognition: String,
    /// 検出モデルのファイル名と、入力の倍率。`None` は古典的な検出。
    pub detector: Option<(String, f64)>,
}

impl DefaultSet {
    /// ディレクトリ `dir` の設定を読む。設定のファイルが無ければ `None`。
    ///
    /// 読めないファイルと、中身の誤りはエラー (既定の動きには戻さない)。文には設定のパスを添える。
    pub(crate) fn read(dir: &Path) -> Result<Option<DefaultSet>> {
        let path = dir.join(DEFAULT_SET_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::from(e).with_context(path.display().to_string())),
        };
        std::str::from_utf8(&bytes)
            .map_err(|_| Error::decode("the default OCR set is not UTF-8 text"))
            .and_then(DefaultSet::parse)
            .map(Some)
            .map_err(|e| e.with_context(path.display().to_string()))
    }

    /// 設定の文を読む。
    ///
    /// 形式の版を先に確かめる。新しい版の設定には、この版が知らないキーがありうるので、版が違えば
    /// ほかの行を調べずに [`Error::UnsupportedFormat`] にする。
    fn parse(text: &str) -> Result<DefaultSet> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut entries: Vec<(usize, &str, &str)> = Vec::new();
        for (index, line) in text.lines().enumerate() {
            let number = index + 1;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(Error::decode(format!(
                    "line {number}: expected `key = value`"
                )));
            };
            let (key, value) = (key.trim(), value.trim());
            if entries.iter().any(|&(_, seen, _)| seen == key) {
                return Err(Error::decode(format!(
                    "line {number}: `{key}` is given twice"
                )));
            }
            entries.push((number, key, value));
        }
        let Some(&(number, _, format)) = entries.iter().find(|entry| entry.1 == "format") else {
            return Err(Error::decode("`format` is missing"));
        };
        match format.parse::<u32>() {
            Ok(1) => {}
            Ok(newer) => {
                return Err(Error::unsupported(format!(
                    "line {number}: format {newer} of the default OCR set is not supported \
                     (this version of miwake reads format 1; update miwake)"
                )));
            }
            Err(_) => {
                return Err(Error::decode(format!(
                    "line {number}: `format` must be a number (got {format:?})"
                )));
            }
        }
        let (mut recognition, mut detector, mut scale) = (None, None, None);
        for &(number, key, value) in &entries {
            match key {
                "format" => {}
                "recognition" => recognition = Some(file_name(number, key, value)?),
                "detector" => detector = Some(file_name(number, key, value)?),
                "detector-scale" => {
                    let factor = value
                        .parse::<f64>()
                        .ok()
                        .filter(|f| f.is_finite() && *f > 0.0);
                    let Some(factor) = factor else {
                        return Err(Error::decode(format!(
                            "line {number}: `detector-scale` must be a positive finite number \
                             (got {value:?})"
                        )));
                    };
                    scale = Some((number, factor));
                }
                _ => {
                    return Err(Error::decode(format!("line {number}: unknown key `{key}`")));
                }
            }
        }
        let Some(recognition) = recognition else {
            return Err(Error::decode("`recognition` is missing"));
        };
        let detector = match (detector, scale) {
            (Some(file), scale) => Some((file, scale.map_or(1.0, |(_, factor)| factor))),
            (None, Some((number, _))) => {
                return Err(Error::decode(format!(
                    "line {number}: `detector-scale` needs `detector`"
                )));
            }
            (None, None) => None,
        };
        Ok(DefaultSet {
            recognition,
            detector,
        })
    }
}

/// モデルのディレクトリの中のファイル名。区切りやドライブを含む値は、ほかの場所を指せるので拒む。
fn file_name(number: usize, key: &str, value: &str) -> Result<String> {
    let plain = !value.is_empty()
        && value != "."
        && value != ".."
        && !value
            .chars()
            .any(|c| matches!(c, '/' | '\\' | ':') || c.is_control());
    if plain {
        Ok(value.to_owned())
    } else {
        Err(Error::decode(format!(
            "line {number}: `{key}` must be the name of a file in the model directory \
             (got {value:?})"
        )))
    }
}

/// 既定の組の設定が無いディレクトリの認識モデル。インストーラが選択したモデルか、従来の名前。
pub(crate) fn installed_model(dir: &Path) -> Result<PathBuf> {
    let selected = dir.join(SELECTED_MODEL_FILE);
    Ok(if selected.try_exists()? {
        selected
    } else {
        dir.join(DEFAULT_MODEL_FILE)
    })
}

/// モデルをインストールするディレクトリ。
pub fn default_model_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("MIWAKE_MODEL_DIR") {
        if dir.is_empty() {
            return Err(Error::invalid("MIWAKE_MODEL_DIR is empty"));
        }
        return Ok(PathBuf::from(dir));
    }
    let data = user_data_dir().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "cannot locate user data directory; set MIWAKE_MODEL_DIR to the directory containing {DEFAULT_MODEL_FILE}"
            ),
        )
    })?;
    Ok(data.join("miwake").join("models"))
}

#[cfg(windows)]
fn user_data_dir() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
}

#[cfg(target_os = "macos")]
fn user_data_dir() -> Option<PathBuf> {
    std::env::home_dir().map(|home| home.join("Library/Application Support"))
}

#[cfg(not(any(windows, target_os = "macos")))]
fn user_data_dir() -> Option<PathBuf> {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::home_dir().map(|home| home.join(".local/share")))
}

#[cfg(test)]
mod tests {
    use miwake_core::ErrorKind;

    use super::*;

    fn set(recognition: &str, detector: Option<(&str, f64)>) -> DefaultSet {
        DefaultSet {
            recognition: recognition.into(),
            detector: detector.map(|(file, scale)| (file.into(), scale)),
        }
    }

    /// 誤りの種類と文。
    fn error(text: &str) -> (ErrorKind, String) {
        let e = DefaultSet::parse(text).unwrap_err();
        (e.kind(), e.to_string())
    }

    #[test]
    fn the_released_set_names_the_installed_files() {
        // リリースが配る組。インストーラは、この中身をそのままモデルのディレクトリに置く
        let released = include_str!("../../../.github/model-inputs/OCR-DEFAULT-SET.txt");
        assert_eq!(
            DefaultSet::parse(released).unwrap(),
            set(SELECTED_MODEL_FILE, Some((DEFAULT_DETECTOR_FILE, 1.0)))
        );
    }

    #[test]
    fn a_set_is_lines_of_keys_and_values() {
        let text =
            "# comment\r\n\r\nformat=1\r\n  recognition =  rec.mwk  \r\ndetector = det.mwk\r\n";
        assert_eq!(
            DefaultSet::parse(text).unwrap(),
            set("rec.mwk", Some(("det.mwk", 1.0)))
        );
        // 行の順は問わない。先頭の BOM は読み飛ばす
        let text =
            "\u{feff}detector-scale = 1.5\ndetector = det.mwk\nrecognition = rec.mwk\nformat = 1";
        assert_eq!(
            DefaultSet::parse(text).unwrap(),
            set("rec.mwk", Some(("det.mwk", 1.5)))
        );
        // 検出モデルを省いた組は、古典的な検出
        assert_eq!(
            DefaultSet::parse("format = 1\nrecognition = rec.mwk\n").unwrap(),
            set("rec.mwk", None)
        );
    }

    #[test]
    fn a_newer_format_is_reported_before_its_unknown_keys() {
        let (kind, message) = error("regions = 4\nformat = 2\nrecognition = rec.mwk\n");
        assert_eq!(kind, ErrorKind::UnsupportedFormat);
        assert!(message.contains("line 2: format 2"), "{message}");
        assert!(message.contains("update miwake"), "{message}");
        for (text, expected) in [
            ("recognition = rec.mwk\n", "`format` is missing"),
            (
                "format = one\nrecognition = rec.mwk\n",
                "line 1: `format` must be a number",
            ),
            ("format = 1\n", "`recognition` is missing"),
        ] {
            let (kind, message) = error(text);
            assert_eq!(kind, ErrorKind::Decode, "{text:?}");
            assert!(message.contains(expected), "{text:?}: {message}");
        }
    }

    #[test]
    fn unknown_keys_duplicates_and_bad_values_are_errors() {
        for (line, expected) in [
            ("detecotr = det.mwk", "line 3: unknown key `detecotr`"),
            (
                "recognition = other.mwk",
                "line 3: `recognition` is given twice",
            ),
            ("detector", "line 3: expected `key = value`"),
            (
                "detector-scale = 2",
                "line 3: `detector-scale` needs `detector`",
            ),
            (
                "detector = ",
                "line 3: `detector` must be the name of a file",
            ),
            (
                "detector = sub/det.mwk",
                "line 3: `detector` must be the name of a file",
            ),
            (
                "detector = ..\\det.mwk",
                "line 3: `detector` must be the name of a file",
            ),
            (
                "detector = C:det.mwk",
                "line 3: `detector` must be the name of a file",
            ),
            (
                "detector = ..",
                "line 3: `detector` must be the name of a file",
            ),
        ] {
            let text = format!("format = 1\nrecognition = rec.mwk\n{line}\n");
            let (kind, message) = error(&text);
            assert_eq!(kind, ErrorKind::Decode, "{line}");
            assert!(message.contains(expected), "{line}: {message}");
        }
        for scale in ["0", "-1", "nan", "inf", "x", ""] {
            let text = format!(
                "format = 1\nrecognition = rec.mwk\ndetector = det.mwk\ndetector-scale = {scale}\n"
            );
            let (kind, message) = error(&text);
            assert_eq!(kind, ErrorKind::Decode, "{scale}");
            assert!(
                message.contains("line 4: `detector-scale` must be a positive finite number"),
                "{scale}: {message}"
            );
        }
        assert_eq!(
            error("format = 1\nrecognition = /etc/rec.mwk\n").0,
            ErrorKind::Decode
        );
    }
}
