//! コマンド `miwake` を実行して、結果、出力の形、終了コード、エラーを確かめる。
//!
//! 入力の画像は試験ごとの一時ディレクトリに作り、コマンドはそのディレクトリで実行する
//! (ファイル名を短い相対パスで渡し、エラーの文をそのまま比べられるように)。

mod convert;
mod errors;
mod find;
mod info;
mod models;
mod recognize;

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use miwake::prelude::*;

/// 試験ごとの一時ディレクトリ。終わったら消す。
pub struct Dir(tempfile::TempDir);

impl Dir {
    /// 名前が `miwake-cli-<試験の名前>-` で始まる空のディレクトリを、ビルドの一時ディレクトリ
    /// (`CARGO_TARGET_TMPDIR`) に作る。
    pub fn new(name: &str) -> Dir {
        let dir = tempfile::Builder::new()
            .prefix(&format!("miwake-cli-{name}-"))
            .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
            .unwrap();
        Dir(dir)
    }

    /// ディレクトリの中のファイル。
    pub fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    /// 画像を書き出す (形式は拡張子で決まる)。
    pub fn image(&self, name: &str, img: &Image) {
        img.save(self.path(name)).unwrap();
    }

    /// ファイルを書く。
    pub fn file(&self, name: &str, bytes: impl AsRef<[u8]>) {
        std::fs::write(self.path(name), bytes).unwrap();
    }

    /// 画像を読む。
    pub fn open(&self, name: &str) -> Image {
        miwake::open(self.path(name)).unwrap()
    }

    /// コマンドを実行する。
    pub fn run(&self, args: &[&str]) -> Run {
        self.run_with_input(args, &[])
    }

    /// 標準入力に `input` を渡して、コマンドを実行する。
    pub fn run_with_input(&self, args: &[&str], input: &[u8]) -> Run {
        self.spawn(args, input, false, &[])
    }

    /// 環境変数 `env` を足して、コマンドを実行する。
    pub fn run_with_env(&self, args: &[&str], env: &[(&str, &str)]) -> Run {
        self.spawn(args, &[], false, env)
    }

    /// 標準出力の読み手が先に閉じたときの実行 (`| head` で読み手が先に終わったときと同じ)。
    /// 読み手は標準入力を渡す前に閉じるので、標準入力を読み終えてから書くコマンドなら、書く
    /// ときには必ず閉じている。
    pub fn run_closed(&self, args: &[&str], input: &[u8]) -> Run {
        self.spawn(args, input, true, &[])
    }

    fn spawn(&self, args: &[&str], input: &[u8], close_stdout: bool, env: &[(&str, &str)]) -> Run {
        let mut child = Command::new(env!("CARGO_BIN_EXE_miwake"))
            .args(args)
            .envs(env.iter().copied())
            .current_dir(self.0.path())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        if close_stdout {
            drop(child.stdout.take());
        }
        let mut stdin = child.stdin.take().unwrap();
        let input = input.to_vec();
        // 読み手が先に閉じても (入力を読まないコマンドでも) 構わない
        let writer = std::thread::spawn(move || {
            let _ = stdin.write_all(&input);
        });
        let out = child.wait_with_output().unwrap();
        writer.join().unwrap();
        Run {
            code: out.status.code().expect("the command exits normally"),
            stdout: out.stdout,
            stderr: String::from_utf8(out.stderr).expect("errors are UTF-8"),
        }
    }
}

/// コマンドの結果。
#[derive(Debug)]
pub struct Run {
    pub code: i32,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

impl Run {
    /// 標準出力 (文字列)。
    pub fn stdout(&self) -> String {
        String::from_utf8(self.stdout.clone()).expect("the output is UTF-8")
    }

    /// 標準出力の JSON。1 行であること。
    pub fn json(&self) -> serde_json::Value {
        let text = self.stdout();
        assert_eq!(text.lines().count(), 1, "one line of JSON: {text:?}");
        assert!(text.ends_with('\n'), "{text:?}");
        serde_json::from_str(&text).unwrap()
    }

    /// 成功したことを確かめる。
    #[track_caller]
    pub fn success(&self) -> &Run {
        assert_eq!(self.code, 0, "{self:?}");
        assert_eq!(self.stderr, "", "{self:?}");
        self
    }

    /// 失敗 (終了コード 2) したことを確かめ、標準エラーの 1 行目を返す。
    #[track_caller]
    pub fn failure(&self) -> &str {
        assert_eq!(self.code, 2, "{self:?}");
        assert!(self.stdout.is_empty(), "{self:?}");
        self.stderr.lines().next().unwrap_or_default()
    }

    /// JSON のエラー (`--json` か、recognize の `--format json`。標準エラーの 1 行)。
    #[track_caller]
    pub fn error_json(&self) -> serde_json::Value {
        assert_eq!(self.code, 2, "{self:?}");
        assert_eq!(self.stderr.lines().count(), 1, "{self:?}");
        serde_json::from_str(&self.stderr).unwrap()
    }
}

/// 位置ごとに違う値を持つ画像 (テンプレートが 1 か所にしか合わないように)。
pub fn pattern(width: u32, height: u32, seed: u32) -> Image {
    Image::from_fn_u8(width, height, Layout::Rgb, |x, y, c| {
        let mut v = x.wrapping_mul(73_856_093)
            ^ y.wrapping_mul(19_349_663)
            ^ (c as u32 + seed).wrapping_mul(83_492_791);
        v ^= v >> 13;
        v = v.wrapping_mul(0x5bd1_e995);
        (v >> 24) as u8
    })
    .unwrap()
}

/// 入力の画像 `in.png` (64x48、RGB) を置いたディレクトリ。
pub fn with_input(name: &str) -> (Dir, Image) {
    let dir = Dir::new(name);
    let img = pattern(64, 48, 0);
    dir.image("in.png", &img);
    (dir, img)
}

/// [`with_input`] の `in.png` に、その (20, 10) から切り出したテンプレート `tpl.png` (12x9) と、
/// どこにも無いテンプレート `other.png` (12x9) を足したディレクトリ。
pub fn with_templates(name: &str) -> (Dir, Image) {
    let (dir, img) = with_input(name);
    dir.image("tpl.png", &img.crop(Rect::new(20, 10, 12, 9)).unwrap());
    dir.image("other.png", &pattern(12, 9, 7));
    (dir, img)
}
