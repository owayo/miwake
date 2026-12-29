//! 画像ファイルの保存。

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn write(path: &Path, bytes: &[u8], sync_new_file: bool) -> io::Result<()> {
    replace(
        path,
        sync_new_file,
        |file, _| file.write_all(bytes),
        File::sync_all,
    )
}

/// 一時ファイルには行をまとめて書く。パイプやデバイスにはエンコードが成功してから送る。
pub(super) fn write_buffered(
    path: &Path,
    size: usize,
    sync_new_file: bool,
    encode: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    replace(
        path,
        sync_new_file,
        |file, temporary| encode_to(file, temporary, size, encode),
        File::sync_all,
    )
}

fn encode_to(
    mut file: impl Write,
    temporary: bool,
    size: usize,
    encode: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    if !temporary {
        let mut bytes = Vec::with_capacity(size);
        encode(&mut bytes)?;
        return file.write_all(&bytes);
    }
    let mut out = BufWriter::with_capacity(size.min(256 * 1024), file);
    encode(&mut out)?;
    // Drop はエラーを返さないので、同期と置換に進む前に書き切る。
    out.flush()
}

fn replace(
    path: &Path,
    sync_new_file: bool,
    write: impl FnOnce(&mut File, bool) -> io::Result<()>,
    sync: impl FnOnce(&File) -> io::Result<()>,
) -> io::Result<()> {
    let target = path.is_symlink().then(|| path.canonicalize()).transpose()?;
    let path = target.as_deref().unwrap_or(path);
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    let mut permissions = None;
    let new_file = match fs::metadata(path) {
        Ok(meta) => {
            // ディレクトリへの書き込み権限だけで読み取り専用の画像を置換しない。
            let mut existing = File::options().write(true).open(path)?;
            if !meta.is_file() {
                // 名前付きパイプやデバイスは入れ替えない。
                return write(&mut existing, false);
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
            false
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Err(e) => return Err(e),
    };

    let (mut tmp, mut file) = create_temp(path, &options)?;
    write(&mut file, true)?;
    #[cfg(unix)]
    if let Some(permissions) = permissions {
        file.set_permissions(permissions)?;
    }
    // 書き込み中に別の保存が先に終わっても、ハードリンクなら上書きしない。
    // 競合した場合やリンクを作れない環境では、従来どおり同期してから入れ替える。
    if new_file && !sync_new_file && fs::hard_link(&tmp.path, path).is_ok() {
        // TempPath が一時ファイルの名前だけを削除する。
        return Ok(());
    }
    // 容量不足が同期まで分からない場合も、保存先を入れ替える前に検出する。
    sync(&file)?;
    drop(file);
    fs::rename(&tmp.path, path)?;
    tmp.renamed = true;
    Ok(())
}

/// エンコーダがパニックした場合も、一時ファイルを閉じた後で削除する。
struct TempPath {
    path: PathBuf,
    renamed: bool,
}

impl Drop for TempPath {
    fn drop(&mut self) {
        if !self.renamed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// 同じディレクトリで排他作成する。別の書き出しや中断した保存の一時ファイルは触らない。
fn create_temp(path: &Path, options: &fs::OpenOptions) -> io::Result<(TempPath, File)> {
    // 同時に保存するときも別々の番号を使い、同じ PID の古いファイルは飛ばす。
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!(".miwake-{pid}-{n}.tmp");
        if path
            .file_name()
            .is_some_and(|f| f.eq_ignore_ascii_case(std::ffi::OsStr::new(&name)))
        {
            continue;
        }
        let tmp = path.with_file_name(name);
        match options.open(&tmp) {
            Ok(file) => {
                return Ok((
                    TempPath {
                        path: tmp,
                        renamed: false,
                    },
                    file,
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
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
        let error = write_buffered(&path, 16, false, |file| {
            file.write_all(b"partial")?;
            file.flush()?;
            Err(io::ErrorKind::StorageFull.into())
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        assert_eq!(fs::read(&path).unwrap(), b"original");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        // 画像の置換時も、別の保存の一時ファイルを残す。
        let other = dir.join(format!(".miwake-{}-0.tmp", std::process::id()));
        fs::write(&other, b"other").unwrap();
        write(&path, b"complete", false).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete");
        assert_eq!(fs::read(&other).unwrap(), b"other");
        fs::remove_file(other).unwrap();
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn only_new_files_can_skip_sync() {
        let dir = std::env::temp_dir().join(format!("miwake-sync-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("image.png");
        let write = |file: &mut File, _| file.write_all(b"complete");
        let fail_sync = |_: &File| Err(io::ErrorKind::StorageFull.into());

        let err = replace(&path, true, write, fail_sync).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);

        // 保存先を調べた後、書き込み中に同じ名前のファイルができても同期する。
        let err = replace(
            &path,
            false,
            |file, _| {
                file.write_all(b"complete")?;
                fs::write(&path, b"other")
            },
            fail_sync,
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::StorageFull);
        assert_eq!(fs::read(&path).unwrap(), b"other");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);

        let link = dir.join("link");
        let can_link = fs::hard_link(&path, &link).is_ok();
        if can_link {
            fs::remove_file(link).unwrap();
        }
        fs::remove_file(&path).unwrap();
        let result = replace(&path, false, write, fail_sync);
        if can_link {
            result.unwrap();
            assert_eq!(fs::read(&path).unwrap(), b"complete");
            fs::remove_file(path).unwrap();
        } else {
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn save_preserves_a_hundred_stale_temp_files() {
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("miwake-stale-{pid}"));
        fs::create_dir(&dir).unwrap();
        let stale = |n| dir.join(format!(".miwake-{pid}-{n}.tmp"));
        for n in 0..100 {
            fs::write(stale(n), b"other").unwrap();
        }

        let path = dir.join("new.png");
        write(&path, b"complete", true).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete");
        for n in 0..100 {
            assert_eq!(fs::read(stale(n)).unwrap(), b"other");
            fs::remove_file(stale(n)).unwrap();
        }
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn flush_sync_and_encoder_failures_keep_the_file_and_permissions() {
        struct FailFlush<'a>(&'a mut File);
        impl Write for FailFlush<'_> {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.write(bytes)
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::ErrorKind::StorageFull.into())
            }
        }

        let dir = std::env::temp_dir().join(format!("miwake-buffered-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("image.bmp");
        fs::write(&path, b"original").unwrap();
        #[cfg(unix)]
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        let unchanged = || {
            assert_eq!(fs::read(&path).unwrap(), b"original");
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
            #[cfg(unix)]
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o640
            );
        };
        let error = replace(
            &path,
            true,
            |file, temporary| {
                encode_to(FailFlush(file), temporary, 32, |out| out.write_all(b"new"))
            },
            File::sync_all,
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        unchanged();
        let error = replace(
            &path,
            false,
            |file, _| file.write_all(b"new"),
            |_| Err(io::ErrorKind::StorageFull.into()),
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        unchanged();
        let error = crate::guard_encode(crate::FileFormat::Bmp, || {
            write_buffered(&path, 32, false, |out| {
                out.write_all(b"partial")?;
                panic!("encoder failed")
            })?;
            Ok(())
        })
        .unwrap_err();
        assert_eq!(error.kind(), miwake_core::ErrorKind::Internal);
        unchanged();
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn regular_files_combine_rows_without_buffering_the_whole_image() {
        #[derive(Default)]
        struct Sink {
            bytes: usize,
            writes: usize,
        }
        impl Write for Sink {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.bytes += bytes.len();
                self.writes += 1;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        // 3840×2160、24 ビット BMP のヘッダと行。複数行をまとめ、最終行を待たずに書き出す。
        let row = [0; 3840 * 3];
        let size = 54 + row.len() * 2160;
        let mut sink = Sink::default();
        encode_to(&mut sink, true, size, |out| {
            out.write_all(&[0; 54])?;
            for _ in 0..2160 {
                out.write_all(&row)?;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(sink.bytes, size);
        assert!((2..2160).contains(&sink.writes), "{} writes", sink.writes);
    }

    #[test]
    fn pipes_receive_no_bytes_until_encoding_succeeds() {
        let mut pipe = Vec::new();
        let error = encode_to(&mut pipe, false, 16, |out| {
            out.write_all(b"partial")?;
            Err(io::ErrorKind::InvalidData.into())
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(pipe.is_empty());
        encode_to(&mut pipe, false, 16, |out| out.write_all(b"complete")).unwrap();
        assert_eq!(pipe, b"complete");
    }
}
