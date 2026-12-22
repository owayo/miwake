//! CLI と Python で共通の、リリースの OCR モデルのインストール。

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use miwake_core::{Error, Result};
use sha2::{Digest, Sha256};

use crate::model_path::{
    DEFAULT_DETECTOR_FILE, DEFAULT_MODEL_FILE, DEFAULT_SET_FILE, DefaultSet, default_model_dir,
};

const RELEASE: &str = concat!(
    env!("CARGO_PKG_REPOSITORY"),
    "/releases/download/v",
    env!("CARGO_PKG_VERSION")
);
const SET_ASSET: &str = "OCR-DEFAULT-SET.txt";
const TEXT_LIMIT: u64 = 1024 * 1024;
const MODEL_LIMIT: u64 = 512 * 1024 * 1024;

/// この版の認識モデル、行検出モデルと既定の組をインストールし、配置先を返す。
///
/// `None` なら [`default_model_dir`] を使う。通常は GitHub Release から取得し、
/// `MIWAKE_OCR_RELEASE_URL` があればその配布元 (HTTPS またはローカルの `file:///`)
/// を使う。配布元の SHA-256 と一致するファイルは再取得しない。
/// [`crate::Engine::load_default`] などの読み込みがこの関数を呼ぶことはない。
pub fn install_models(directory: Option<&Path>) -> Result<PathBuf> {
    let dir = match directory {
        Some(path) if path.as_os_str().is_empty() => {
            return Err(Error::invalid("empty model directory"));
        }
        Some(path) => path.to_owned(),
        None => default_model_dir()?,
    };
    let base = match std::env::var("MIWAKE_OCR_RELEASE_URL") {
        Ok(url) if !url.is_empty() => url,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(Error::invalid("MIWAKE_OCR_RELEASE_URL must be UTF-8"));
        }
        _ => RELEASE.to_owned(),
    };
    install(&dir, &base).map_err(|e| e.with_context(dir.display().to_string()))?;
    Ok(dir)
}

fn install(dir: &Path, base: &str) -> Result<()> {
    let source = Source::new(base)?;
    fs::create_dir_all(dir)?;
    // 同じファイルシステム内で、検証したファイルを最後に rename で移す。
    let stage = tempfile::Builder::new()
        .prefix(".miwake-install-")
        .tempdir_in(dir)?;
    let sums = stage.path().join("SHA256SUMS");
    // タグ付きのミラーではその版、それ以外ではこのライブラリの版を探す。
    // 旧形式を試すのは、版入りの一覧が存在しない場合だけ。
    let version = release_version(base).unwrap_or(env!("CARGO_PKG_VERSION"));
    let versioned = source
        .try_fetch(&format!("SHA256SUMS-{version}.txt"), &sums, TEXT_LIMIT)?
        .is_some();
    if !versioned {
        source.fetch("SHA256SUMS", &sums, TEXT_LIMIT)?;
    }
    let sums = fs::read_to_string(sums)?;
    let mut changes = Vec::new();
    for (asset, name, limit) in [
        (SET_ASSET, DEFAULT_SET_FILE, TEXT_LIMIT),
        (DEFAULT_MODEL_FILE, DEFAULT_MODEL_FILE, MODEL_LIMIT),
        (DEFAULT_DETECTOR_FILE, DEFAULT_DETECTOR_FILE, MODEL_LIMIT),
    ] {
        let remote;
        let asset = if versioned {
            let (stem, extension) = asset.rsplit_once('.').unwrap();
            remote = format!("{stem}-{version}.{extension}");
            remote.as_str()
        } else {
            asset
        };
        let expected = checksum(&sums, asset)?;
        let target = dir.join(name);
        let current =
            matches_file(&target, expected).map_err(|e| Error::from(e).with_context(name))?;
        if !current {
            let new = stage.path().join(name);
            let actual = source.fetch(asset, &new, limit)?;
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(Error::decode(format!("SHA-256 mismatch for {asset}")));
            }
            changes.push(name);
        }
        if name == DEFAULT_SET_FILE {
            // 読み込み側と同じ規則で設定を確かめてから、大きなモデルを取りに行く。
            let set = DefaultSet::read(if current { dir } else { stage.path() })?
                .ok_or_else(|| Error::decode("missing default OCR set"))?;
            if set.recognition != DEFAULT_MODEL_FILE
                || set.detector.as_ref().map(|(file, _)| file.as_str())
                    != Some(DEFAULT_DETECTOR_FILE)
            {
                return Err(Error::unsupported(format!(
                    "{asset} must name {DEFAULT_MODEL_FILE} and {DEFAULT_DETECTOR_FILE}"
                )));
            }
        }
    }
    // 組の設定は最後に切り替える。
    changes.reverse();
    replace(dir, stage, &changes)
}

fn release_version(base: &str) -> Option<&str> {
    let tag = base
        .trim_end_matches('/')
        .rsplit('/')
        .next()?
        .strip_prefix('v')?;
    let mut parts = tag.split('.');
    for _ in 0..3 {
        let part = parts.next()?;
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
    }
    parts.next().is_none().then_some(tag)
}

/// 同じファイルの行が複数あると、どちらを採用しても誤った版を入れるおそれがある。
fn checksum<'a>(sums: &'a str, asset: &str) -> Result<&'a str> {
    let mut matches = sums.lines().filter_map(|line| {
        let (hash, name) = line.split_once("  ")?;
        (name == asset).then_some(hash)
    });
    match matches.next() {
        Some(hash)
            if matches.next().is_none()
                && hash.len() == 64
                && hash.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            Ok(hash)
        }
        _ => Err(Error::decode(format!(
            "expected one SHA-256 for {asset} in SHA256SUMS"
        ))),
    }
}

fn matches_file(path: &Path, expected: &str) -> io::Result<bool> {
    match path.symlink_metadata() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
        Ok(meta) if !meta.is_file() => return Err(io::Error::other("not a regular file")),
        Ok(_) => {}
    }
    let hash = copy_and_hash(File::open(path)?, io::sink(), u64::MAX)?;
    Ok(hash.eq_ignore_ascii_case(expected))
}

/// 大きなモデルはメモリに載せず、書きながらハッシュを取る。
fn copy_and_hash(
    mut input: impl Read,
    mut output: impl Write,
    mut remaining: u64,
) -> io::Result<String> {
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let n = input.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        remaining = remaining
            .checked_sub(n as u64)
            .ok_or_else(|| io::Error::other("release file too large"))?;
        hash.update(&buffer[..n]);
        output.write_all(&buffer[..n])?;
    }
    let mut hex = String::with_capacity(64);
    for byte in hash.finalize() {
        write!(hex, "{byte:02x}").unwrap();
    }
    Ok(hex)
}

enum Source {
    Local(PathBuf),
    Https { base: String, agent: ureq::Agent },
}

impl Source {
    fn new(base: &str) -> Result<Self> {
        let invalid =
            || Error::invalid("MIWAKE_OCR_RELEASE_URL must be an HTTPS or local file URL");
        let url = url::Url::parse(base).map_err(|_| invalid())?;
        match url.scheme() {
            "file" if url.host().is_none() => {
                Ok(Self::Local(url.to_file_path().map_err(|_| invalid())?))
            }
            "https" => Ok(Self::Https {
                base: base.trim_end_matches('/').to_owned(),
                agent: ureq::Agent::config_builder()
                    .https_only(true)
                    .timeout_connect(Some(Duration::from_secs(20)))
                    .timeout_per_read(Some(Duration::from_secs(60)))
                    .build()
                    .into(),
            }),
            _ => Err(invalid()),
        }
    }

    fn fetch(&self, asset: &str, dest: &Path, limit: u64) -> Result<String> {
        self.try_fetch(asset, dest, limit)?.ok_or_else(|| {
            Error::from(io::Error::new(
                io::ErrorKind::NotFound,
                format!("cannot fetch {asset}"),
            ))
        })
    }

    fn try_fetch(&self, asset: &str, dest: &Path, limit: u64) -> Result<Option<String>> {
        let read = || -> io::Result<Option<String>> {
            match self {
                Self::Local(dir) => match File::open(dir.join(asset)) {
                    Ok(file) => copy_and_hash(file, File::create_new(dest)?, limit).map(Some),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                    Err(e) => Err(e),
                },
                Self::Https { base, agent } => {
                    let response = match agent.get(format!("{base}/{asset}")).call() {
                        Ok(response) => response,
                        Err(ureq::Error::StatusCode(404)) => return Ok(None),
                        Err(e) => return Err(io::Error::other(e)),
                    };
                    copy_and_hash(
                        response.into_body().into_reader(),
                        File::create_new(dest)?,
                        limit,
                    )
                    .map(Some)
                }
            }
        };
        read().map_err(|e| Error::from(e).with_context(format!("cannot fetch {asset}")))
    }
}

/// 置き換えの途中で失敗したら、退避したファイルを戻し、新規のファイルは消す。
fn replace(dir: &Path, stage: tempfile::TempDir, names: &[&str]) -> Result<()> {
    let mut backups = Vec::new();
    for name in names {
        let dest = dir.join(name);
        let backup = stage.path().join(format!("old-{name}"));
        let place = || -> io::Result<()> {
            let previous = match fs::rename(&dest, &backup) {
                Ok(()) => Some(backup),
                Err(e) if e.kind() == io::ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            };
            let result = fs::rename(stage.path().join(name), &dest);
            if previous.is_some() || result.is_ok() {
                backups.push((dest, previous));
            }
            result
        };
        if let Err(e) = place() {
            for (path, previous) in backups.into_iter().rev() {
                let restore = match previous {
                    Some(old) => fs::rename(old, &path),
                    None => fs::remove_file(&path),
                };
                if let Err(failed) = restore {
                    return Err(Error::from(e).with_context(format!(
                        "cannot restore {} ({failed}), backups in {}",
                        path.display(),
                        stage.keep().display()
                    )));
                }
            }
            return Err(Error::from(e).with_context(*name));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksum_requires_one_valid_entry_for_the_exact_asset() {
        let hash = "a".repeat(64);
        let line = format!("{hash}  {SET_ASSET}\r\n");
        assert_eq!(checksum(&line, SET_ASSET).unwrap(), hash);
        for bad in [
            line.repeat(2),
            format!("{hash}  {SET_ASSET}.other"),
            format!("{}  {SET_ASSET}", "z".repeat(64)),
            format!("invalid  {SET_ASSET}"),
        ] {
            assert!(checksum(&bad, SET_ASSET).is_err(), "{bad}");
        }
    }

    #[test]
    fn failed_replacement_restores_old_files_and_removes_new_ones() {
        let dir = tempfile::tempdir().unwrap();
        let stage = tempfile::tempdir_in(dir.path()).unwrap();
        for name in ["first", "last"] {
            fs::write(dir.path().join(name), "old").unwrap();
        }
        // 3 つ目の移動で失敗させる。
        for name in ["first", "second"] {
            fs::write(stage.path().join(name), "new").unwrap();
        }
        assert!(replace(dir.path(), stage, &["first", "second", "last"]).is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
        for name in ["first", "last"] {
            assert_eq!(fs::read(dir.path().join(name)).unwrap(), b"old");
        }
    }
}
