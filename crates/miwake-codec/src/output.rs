//! 画像ファイルの保存。

use std::fs::{self, File};
use std::io::{self, Write as _};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

pub(super) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    replace(path, |file| file.write_all(bytes))
}

fn replace(path: &Path, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
    let target = path.is_symlink().then(|| path.canonicalize()).transpose()?;
    let path = target.as_deref().unwrap_or(path);
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    let mut permissions = None;
    match fs::metadata(path) {
        Ok(meta) => {
            // ディレクトリへの書き込み権限だけで読み取り専用の画像を置換しない。
            let mut existing = File::options().write(true).open(path)?;
            if !meta.is_file() {
                // 名前付きパイプやデバイスは入れ替えない。
                return write(&mut existing);
            }
            #[cfg(unix)]
            {
                // 途中の画像は本人だけが読める。元の通常の許可ビットは umask で
                // 削られないよう、書き終えた後で設定する。
                options.mode(0o600);
                permissions = Some(fs::Permissions::from_mode(
                    meta.permissions().mode() & 0o777,
                ));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let (tmp, mut file) = create_temp(path, &options)?;
    // 容量不足が同期まで分からない場合も、保存先を入れ替える前に検出する。
    let result = write(&mut file).and_then(|()| {
        #[cfg(unix)]
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        file.sync_all()
    });
    drop(file);
    let result = result.and_then(|()| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// 同じディレクトリで排他作成する。別の書き出しや中断した保存の一時ファイルは触らない。
fn create_temp(path: &Path, options: &fs::OpenOptions) -> io::Result<(PathBuf, File)> {
    let pid = std::process::id();
    for n in 0..100 {
        let name = format!(".miwake-{pid}-{n}.tmp");
        if path
            .file_name()
            .is_some_and(|f| f.eq_ignore_ascii_case(std::ffi::OsStr::new(&name)))
        {
            continue;
        }
        let tmp = path.with_file_name(name);
        match options.open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::ErrorKind::AlreadyExists.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_write_keeps_the_previous_image_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("miwake-output-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("image.png");
        fs::write(&path, b"original").unwrap();
        let error = replace(&path, |file| {
            file.write_all(b"partial")?;
            Err(io::ErrorKind::StorageFull.into())
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        assert_eq!(fs::read(&path).unwrap(), b"original");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        // 既存の一時ファイルに衝突しても上書きせず、別の名前を選ぶ。
        let other = dir.join(format!(".miwake-{}-0.tmp", std::process::id()));
        fs::write(&other, b"other").unwrap();
        write(&path, b"complete").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete");
        assert_eq!(fs::read(&other).unwrap(), b"other");
        fs::remove_file(other).unwrap();
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
