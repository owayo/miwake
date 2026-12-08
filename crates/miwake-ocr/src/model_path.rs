//! 認識モデルの配置。環境変数が指定された場合、その場所だけを使う。

use miwake_core::{Error, Result};
use std::path::{Path, PathBuf};

/// 従来のインストーラが配置する認識モデルのファイル名。
///
/// [`Engine::load_default`](crate::Engine::load_default) は、`MIWAKE_MODEL_DIR` のディレクトリ、または
/// OS のユーザーデータディレクトリの下の `miwake/models` で、選択済みのモデルがなければこの名前を使う。
pub const DEFAULT_MODEL_FILE: &str = "miwake-ocr-ja.mwk";

/// 任意で使う DB 行検出モデルの配布名。
pub const DEFAULT_DETECTOR_FILE: &str = "miwake-det-db-small.mwk";

pub(crate) fn installed_model(dir: &Path) -> Result<PathBuf> {
    let selected = dir.join("miwake-ocr-ja-current.mwk");
    Ok(if selected.try_exists()? {
        selected
    } else {
        dir.join(DEFAULT_MODEL_FILE)
    })
}

/// 既定の認識モデルの場所。
pub(crate) fn default_model_path() -> Result<PathBuf> {
    installed_model(&default_model_dir()?)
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
