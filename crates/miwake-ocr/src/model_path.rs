//! 認識モデルの配置。環境変数が指定された場合、その場所だけを使う。

use miwake_core::{Error, Result};
use std::path::PathBuf;

pub(crate) fn default_model_path() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("MIWAKE_MODEL_DIR") {
        if dir.is_empty() {
            return Err(Error::invalid("MIWAKE_MODEL_DIR is empty"));
        }
        return Ok(PathBuf::from(dir).join("miwake-ocr-ja.mwk"));
    }
    let data = user_data_dir().ok_or_else(|| std::io::Error::new(
        std::io::ErrorKind::NotFound,
        "cannot locate user data directory; set MIWAKE_MODEL_DIR to the directory containing miwake-ocr-ja.mwk",
    ))?;
    Ok(data.join("miwake").join("models").join("miwake-ocr-ja.mwk"))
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
