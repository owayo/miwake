//! miwake の開発用の処理。
//!
//! `cargo xtask codegen` は、`xtask/src/ops/` の操作の宣言から、facade のメソッド、Pipeline の
//! 操作、JSON (版 1) の型と JSON Schema、操作のリファレンス、コマンド `miwake` のオプションの表と
//! リファレンス、Python の拡張のメソッドと型スタブを生成して書き込む。
//! `cargo xtask codegen --check` は書き込まずに、生成物が宣言と合っているかを確かめる。足りない
//! ファイル、中身の違うファイル、生成物の置き場にある余分なファイルがあれば、終了コード 1 で終わる。

mod codegen;
mod ops;
mod spec;
mod validate;

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use codegen::{File, OWNED_DIRS};

const USAGE: &str = "usage: cargo xtask codegen [--check]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let check = match args.as_slice() {
        ["codegen"] => false,
        ["codegen", "--check"] => true,
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match codegen_command(check) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn codegen_command(check: bool) -> Result<ExitCode, String> {
    let root = repo_root();
    let files = codegen::generate(&root)?;
    let changes = compare(&root, &files).map_err(|e| format!("cannot read the files: {e}"))?;
    if check {
        if changes.is_empty() {
            println!("{} generated files are up to date", files.len());
            return Ok(ExitCode::SUCCESS);
        }
        for c in &changes {
            eprintln!("{c}");
        }
        eprintln!("the generated files are out of date; run `cargo xtask codegen`");
        return Ok(ExitCode::FAILURE);
    }
    apply(&root, &files, &changes).map_err(|e| format!("cannot write the files: {e}"))?;
    for c in &changes {
        println!("{c}");
    }
    println!("{} generated files, {} changed", files.len(), changes.len());
    Ok(ExitCode::SUCCESS)
}

/// リポジトリの根。
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask is in the repository")
        .to_path_buf()
}

/// 生成物と、ディスクにあるものの違い。
#[derive(Debug, PartialEq, Eq)]
enum Change {
    /// 生成物がディスクに無い。
    Missing(String),
    /// 中身が違う。
    Differs(String),
    /// 生成物の置き場にあるが、生成物ではない。
    Extra(String),
}

impl fmt::Display for Change {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Change::Missing(p) => write!(f, "missing: {p}"),
            Change::Differs(p) => write!(f, "differs: {p}"),
            Change::Extra(p) => write!(f, "extra:   {p}"),
        }
    }
}

/// 改行を LF にそろえる (Windows の checkout は CRLF になりうる)。
fn normalize(s: &str) -> String {
    s.replace("\r\n", "\n")
}

/// 生成物とディスクを比べる。
fn compare(root: &Path, files: &[File]) -> io::Result<Vec<Change>> {
    let mut changes = Vec::new();
    for f in files {
        match std::fs::read(root.join(f.path)) {
            Ok(bytes) => {
                let same = String::from_utf8(bytes)
                    .map(|s| normalize(&s) == normalize(&f.content))
                    .unwrap_or(false);
                if !same {
                    changes.push(Change::Differs(f.path.to_string()));
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                changes.push(Change::Missing(f.path.to_string()));
            }
            Err(e) => return Err(e),
        }
    }
    for dir in OWNED_DIRS {
        let mut found = Vec::new();
        walk(&root.join(dir), dir, &mut found)?;
        found.sort();
        for path in found {
            if !files.iter().any(|f| f.path == path) {
                changes.push(Change::Extra(path));
            }
        }
    }
    Ok(changes)
}

/// ディレクトリの下のファイルを、根からの道 (`/` 区切り) で集める。
fn walk(dir: &Path, rel: &str, out: &mut Vec<String>) -> io::Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = format!("{rel}/{name}");
        if entry.file_type()?.is_dir() {
            walk(&entry.path(), &path, out)?;
        } else {
            out.push(path);
        }
    }
    Ok(())
}

/// 違いを直す。生成物は LF で書き、余分なファイルは消す。
fn apply(root: &Path, files: &[File], changes: &[Change]) -> io::Result<()> {
    for c in changes {
        match c {
            Change::Missing(p) | Change::Differs(p) => {
                let f = files
                    .iter()
                    .find(|f| f.path == p)
                    .expect("a generated file");
                let path = root.join(f.path);
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, normalize(&f.content))?;
            }
            Change::Extra(p) => std::fs::remove_file(root.join(p))?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo xtask codegen --check` と同じ確認。宣言を変えたら `cargo xtask codegen` を実行する。
    #[test]
    fn generated_files_are_up_to_date() {
        let root = repo_root();
        let files = codegen::generate(&root).expect("the declarations generate");
        let changes = compare(&root, &files).expect("the files are readable");
        assert!(
            changes.is_empty(),
            "the generated files are out of date; run `cargo xtask codegen`: {changes:?}"
        );
    }

    #[test]
    fn compare_reports_missing_differing_and_extra_files() {
        let dir = std::env::temp_dir().join(format!("miwake-xtask-compare-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let owned = dir.join(OWNED_DIRS[0]);
        std::fs::create_dir_all(&owned).unwrap();
        std::fs::write(owned.join("same.rs"), "a\r\nb\n").unwrap();
        std::fs::write(owned.join("old.rs"), "old\n").unwrap();
        std::fs::write(owned.join("stray.rs"), "stray\n").unwrap();
        let path = |name: &str| -> &'static str {
            Box::leak(format!("{}/{name}", OWNED_DIRS[0]).into_boxed_str())
        };
        let files = vec![
            File {
                path: path("same.rs"),
                content: "a\nb\n".to_string(),
            },
            File {
                path: path("old.rs"),
                content: "new\n".to_string(),
            },
            File {
                path: path("new.rs"),
                content: "new\n".to_string(),
            },
        ];
        let changes = compare(&dir, &files).unwrap();
        assert_eq!(
            changes,
            vec![
                Change::Differs(path("old.rs").to_string()),
                Change::Missing(path("new.rs").to_string()),
                Change::Extra(path("stray.rs").to_string()),
            ]
        );
        apply(&dir, &files, &changes).unwrap();
        assert!(compare(&dir, &files).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
