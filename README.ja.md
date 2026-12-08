<p align="center">
  <img src="docs/images/app.png" alt="miwake" width="128" height="128">
</p>

<h1 align="center">miwake</h1>

<p align="center">Rust 製の画像処理・テンプレート照合・日本語 OCR ライブラリ。CLI と Python からも使えます。</p>

<!-- standard:badges:start -->
<h3 align="center">対応プラットフォーム</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Linux-FCC624?logo=linux&amp;logoColor=black" alt="Linux">
  <img src="https://img.shields.io/badge/macOS-000000?logo=apple&amp;logoColor=white" alt="macOS">
  <img src="https://img.shields.io/badge/Windows-0078D6" alt="Windows">
</p>

<p align="center">
  <a href="https://github.com/owayo/miwake/actions/workflows/ci.yml"><img src="https://github.com/owayo/miwake/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/owayo/miwake/releases/latest"><img src="https://img.shields.io/github/v/release/owayo/miwake" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="MIT OR Apache-2.0"></a>
</p>
<!-- standard:badges:end -->

---

[English](README.md)

## 機能

- **テンプレート照合**　画像内からテンプレートを探し、一致位置・中心座標・スコアを取得します。複数の候補を列挙したり、全位置のスコアマップを求めたりできます。
- **画像処理**　切り抜き、色の階調変換、リサイズなどの操作を順番に適用します。一連の操作を JSON に保存し、別の画像にも適用できます。
- **文字認識**　ローカルの `miwake-ocr-ja.mwk` で画像を読み取り、テキストまたは行ごとの位置と確信度を含む JSON を返します。CLI、Rust、Python ともに、英数字・空白・半角形のある記号は半角、カタカナは全角で返します。たとえば `￥９，０００　ﾎﾟｲﾝﾄ` は `¥9,000 ポイント` になります。

## インストール

GitHub Releases から、OS と CPU に合うアーカイブをダウンロードして展開します。中の `miwake`（Windows は `miwake.exe`）をパスの通ったディレクトリに置くと、ターミナルから使えます。[GitHub Releases](https://github.com/owayo/miwake/releases/latest)

| 環境 | CLI のアーカイブ |
|---|---|
| Linux x86-64 / ARM64 | `miwake-{x86_64,aarch64}-unknown-linux-gnu.tar.gz` |
| macOS Intel / Apple シリコン | `miwake-{x86_64,aarch64}-apple-darwin.tar.gz` |
| Windows x64 | `miwake-x86_64-pc-windows-msvc.zip` |

Python では、同じリリースの環境に合う `.whl` をダウンロードし、`python -m pip install <wheelのファイル名>` でインストールします。通常版の CPython 3.11 以降に対応しています。Linux の wheel は Ubuntu 24.04 でビルドしており、互換性のある glibc 環境が必要です。

Windows の OCR モデルの既定の配置先は `%LOCALAPPDATA%\miwake\models`（通常は `C:\Users\<ユーザー名>\AppData\Local\miwake\models`）です。ディレクトリがなければ作成し、同じリリースの `miwake-ocr-ja.mwk` をその中に保存してください。`miwake recognize` が自動で読み込みます。[日本語 OCR モデルをダウンロード](https://github.com/owayo/miwake/releases/latest/download/miwake-ocr-ja.mwk) · [SHA256SUMS](https://github.com/owayo/miwake/releases/latest/download/SHA256SUMS)

現在のリリースでは PP-OCRv5 を配布しています。インストーラはリリースごとの既定モデルを取得します。PP-OCRv6 small を同梱した版では、環境変数 `MIWAKE_OCR_MODEL=v6` または `MIWAKE_OCR_MODEL=v5` で使うモデルを選べます。更新済みのエンジンはインストーラが配置した `miwake-ocr-ja-current.mwk` を優先します。旧エンジンは従来のファイルを使います。23画面の正解矩形602行で測った v6 small の文字誤り率は、日本語の中黒をそろえる前で 2.06% でした。[モデル形式](docs/model-format.ja.md)

画面の行を学習済みモデルで検出するには、`miwake recognize page.png --detector` を実行します。インストーラは、リリースに付属する検出モデル `miwake-det-db-small.mwk` のハッシュを照合して配置します。ファイルを指定するには `--detector=FILE` または Python の `OcrEngine(detector=path)` を使います。既定の検出は射影と連結成分を使います。学習済み検出の入力は元の解像度を32の倍数に丸め、最大1920×1088に収めます。小さな文字には `--detector-scale 1.5` を指定できます。

別のディレクトリを使う場合は、環境変数 `MIWAKE_MODEL_DIR` に設定するか、実行時に `--model-dir` で指定します。

Windows は [install_ocr_model.bat](install_ocr_model.bat)、macOS はリポジトリ直下で `sh install_ocr_model.sh` を実行すると、最新リリースのモデルをダウンロードして SHA-256 を照合します。macOS の既定の配置先は `~/Library/Application Support/miwake/models` です。どちらも `MIWAKE_MODEL_DIR` が設定されていれば、そのディレクトリを使います。[macOS 用スクリプト](install_ocr_model.sh)

## 使い方

### コマンドライン

```sh
miwake info photo.jpg
miwake convert in.jpg out.png --crop 100,80,640,360 --resize 320x
miwake find screen.png icon.png --threshold 0.9
miwake find screen.png icon.png --all --json
miwake recognize page.png --format json
```

`find` は一致すれば終了コード 0、候補がなければ 1 を返します。`recognize` は既定でテキストを出力します。[コマンドラインリファレンス](docs/reference/cli.ja.md)

### Python

```python
import miwake as mw

screen = mw.open("screen.png")
hit = screen.find(mw.open("icon.png"), threshold=0.9)
if hit:
    print(hit.center_pixel, hit.score)

screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320).save("out.png")
```

`center_pixel` はクリック位置などに使える整数座標です。NumPy 配列や Pillow の画像との受け渡し、複数テンプレートの検索、OCR エンジンの再利用は Python ガイドで説明しています。[Python ガイド](docs/python.ja.md)

### Rust

```rust
use miwake::prelude::*;

fn main() -> miwake::Result<()> {
    let img = miwake::open("photo.jpg")?;
    img.crop(Rect::new(0, 0, 640, 480))?.gray()?.save("out.png")?;
    Ok(())
}
```

`ImageExt` をインポートすると、切り抜き・階調補正などをメソッドとして呼び出せます。[画像操作リファレンス](docs/reference/operations.ja.md)

### パイプライン

`Pipeline` に操作を順番に追加して `to_json` で保存します。`Pipeline::from_json` または CLI の `--pipeline` で、同じ順序とパラメータを再利用できます。エラーには操作の位置と名前が含まれます。[JSON Schema](crates/miwake/src/generated/pipeline_v1.schema.json)

### Cargo の feature

| feature | 既定 | 内容 |
|---|---|---|
| `codec` | 有効 | 画像ファイルの読み書き |
| `match` | 有効 | テンプレート照合、スコアマップ |
| `json` | 有効 | パイプラインの JSON への保存と読み込み |
| `ocr` | 無効 | ローカルのモデルによる文字認識。CLI と Python では有効 |

## 開発

`mise.toml` に Rust・Python・uv のバージョンを固定しています。Rust、Python、CLI で共有する画像操作は `xtask/src/ops/` で定義し、メソッド、CLI オプション、リファレンスをまとめて生成します。[共通の適合試験](conformance/README.md)

```sh
cargo fmt --check
cargo xtask codegen --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

x86_64 では、[`.cargo/config.toml`](.cargo/config.toml) でループの先頭を 64 バイト境界にそろえています (`-C llvm-args=-align-loops=64`)。そろえないと、画素ごとの狭いループの速さが実行ファイルの中の位置で変わり (Zen 3 の CPU で測定)、関係のない変更で速くも遅くもなります ([#28](https://github.com/owayo/miwake/issues/28))。環境変数 `RUSTFLAGS` を設定するとこのフラグは外れるので、フラグを足すときは `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` を使います。miwake に依存するプロジェクトのビルドには引き継がれません。同じにするには、この表をそのプロジェクトの Cargo の設定に書きます。

**Release** ワークフローを main から実行すると、日本時間の年月と 100 から始まる月内連番で版を決めます。CLI と wheel をビルドし、固定した上流ファイルの SHA-256 を照合します。v5 は追加学習した分類層を復元し、v6 は公式 ONNX と同じ版の設定から文字表を取り出して、評価済みの MWK 全体と SHA-256 が一致することを確かめます。両モデルの推論を Rust で照合します。v5 の材料を指定したリリースは v5 のみを配布し、v6 の材料を指定すると v6 small も配布して既定にします。配布版の CLI と Python パッケージは、この MWK モデルを Rust で実行します。全配布物が揃うと、版の更新とタグを push して Release を公開します。`dry_run` ではビルド・照合・チェックサム作成までを試せます。`use_manifest_version` を選ぶと、版を更新済みのコミットに直接タグを付けます。[Release ワークフロー](https://github.com/owayo/miwake/actions/workflows/release.yml) · [モデル形式](docs/model-format.ja.md)

## ライセンス

miwake は MIT または Apache-2.0 を選んで利用できます。配布する OCR モデルのライセンスは Apache-2.0 です。[MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [モデルの出典](MODEL-NOTICE.txt)
