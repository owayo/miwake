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
- **文字認識**　ローカルに置いたモデルで画像を読み取り、テキストまたは行ごとの位置と確信度を含む JSON を返します。CLI、Rust、Python ともに、英数字・空白・半角形のある記号は半角、カタカナは全角で返します。たとえば `￥９，０００　ﾎﾟｲﾝﾄ` は `¥9,000 ポイント` になります。

## インストール

| パッケージ | インストール |
|---|---|
| Python ライブラリ（通常版の CPython 3.11 以降） | `python -m pip install miwake` |
| 日本語 OCR を含む Rust ライブラリ | `cargo add miwake --features ocr` |
| コマンドラインツール | `cargo install miwake-cli --locked` |

### OCR モデルのダウンロードと配置

**OCR を使う場合は、モデルを別途ダウンロードしてください。** Rust のクレート、Python パッケージ、CLI にモデルは含まれていません。画像処理とテンプレートマッチングだけなら、この手順は不要です。

Rust では、ライブラリと同じ版の CLI を入れ、モデルを一度インストールします。

```sh
cargo install miwake-cli --locked
miwake models install
```

Python では、`miwake` を入れた環境で次のコマンドを実行します。CLI を別途入れる必要はありません。

```sh
python -m miwake models install
```

どちらのコマンドも、インストールした版に対応する [GitHub Release](https://github.com/owayo/miwake/releases) から認識モデル、行検出モデル、設定を取得します。`SHA256SUMS` と照合し、一致するファイルは再取得しません。Rust の `miwake::ocr::Engine::load_default()`、Python の `miwake.OcrEngine()`、CLI の `miwake recognize` は同じファイルを使い、オフラインで動作します。

| OS | 既定の配置先 |
|---|---|
| Windows | `%LOCALAPPDATA%\miwake\models` |
| macOS | `~/Library/Application Support/miwake/models` |
| Linux | `$XDG_DATA_HOME/miwake/models`（未設定なら `~/.local/share/miwake/models`） |

配置先を変える場合は、インストール時と OCR 実行時の両方で `MIWAKE_MODEL_DIR` を設定します。コマンドごとに `--model-dir DIR` で指定することもできます。

**手動で配置する場合**は、上のディレクトリを作成し、[対応するリリース](https://github.com/owayo/miwake/releases) から次の 3 ファイルをダウンロードします。`SHA256SUMS` と照合し、設定ファイルだけ名前を変えて、同じディレクトリに保存してください。

| 配布ファイル | 保存名 |
|---|---|
| `miwake-ocr-ja.mwk` | `miwake-ocr-ja.mwk` |
| `miwake-det-db-small.mwk` | `miwake-det-db-small.mwk` |
| `OCR-DEFAULT-SET.txt` | `miwake-ocr-default.txt` |

### ビルド済みパッケージ

[GitHub Releases](https://github.com/owayo/miwake/releases/latest) から、OS と CPU に合うアーカイブをダウンロードして展開します。中の `miwake`（Windows は `miwake.exe`）をパスの通ったディレクトリに置くと、ターミナルから使えます。各環境用の Python wheel も取得できます。Linux の wheel は glibc 環境用です。

| 環境 | CLI のアーカイブ |
|---|---|
| Linux x86-64 / ARM64 | `miwake-{x86_64,aarch64}-unknown-linux-gnu.tar.gz` |
| macOS Intel / Apple シリコン | `miwake-{x86_64,aarch64}-apple-darwin.tar.gz` |
| Windows x64 | `miwake-x86_64-pc-windows-msvc.zip` |

### 日本語 OCR

2 つのモデルは MWK v2.0 形式です。PP-OCRv6 small（`miwake-det-db-small.mwk`）が行を検出し、漢字の分類層を追加学習した PP-OCRv6 medium（`miwake-ocr-ja.mwk`）が各行を読みます。23画面605行で正解の行位置を指定し、文字幅をそろえて空白を除くと、文字誤り率は追加学習前の 1.56% から 1.50% に下がりました。[評価条件と結果](docs/model-format-design.ja.md#pp-ocrv6-medium-の追加学習)・[モデル形式](docs/model-format.ja.md)

既定の組 (`miwake-ocr-default.txt`) があるディレクトリでは、ページの行を学習済みモデル (`miwake-det-db-small.mwk`、入力の倍率 1) で検出します。CLI の無指定と `--model-dir`、Rust の `Engine::load_default()` と `Engine::open_dir()`、Python の `OcrEngine()` が、同じ組を読みます。短い辺が 64 px 以下、または長い辺が 96 px 以下の画像は、射影と連結成分で検出します。`--no-detector`（Python は `OcrEngine(detector=False)`）を付けると、ページも射影と連結成分で検出します。暗いページに幅の広い明るい面があるときは、この検出で面の上にある明るい文字の行も探します。縦長でない画像でも、この検出で縦罫に沿った縦書きを判別できます。枠の中に本文が複数列あり、罫線が文字から離れているときは、各列を右から左に順に返します。検出モデルのファイルを指定するには `--detector=FILE` または `OcrEngine(detector=path)` を使います。学習済み検出の入力は元の解像度を32の倍数に丸め、最大1920×1088に収めます。小さな文字には `--detector-scale 1.5` を指定できます。`--format json` の出力には、読み込んだモデル (`models`) と、その画像で使った検出の方式と倍率 (`pages[0].detection`) が入ります。

一様に暗い背景に明るい字がある JPEG は、圧縮で字の周りに浅い暗いにじみが出た場合も、明暗を反転して読めます。

各行に付いたルビの座標は `miwake recognize page.png --ruby --format json` で取得できます。学習した検出では、明るいページの中の暗いパネルや、暗いページの中の明るいパネルでも、ルビを本文の行に付けられます。 学習済みの検出で縦書きの列と行末の句読点に別々の枠が付いたときは、輪郭と読みが一致した句読点を列にまとめます。判別できない印は独立した行に残します。

古典的な検出では、縦書きのページに明暗が逆の面があるとき、その面の中の本文も列ごとに読めます。

組の設定が無いディレクトリは、検出モデルのファイルがあっても、射影と連結成分で検出します。射影による検出では、本文から離れた長い実線の罫を読み飛ばします。設定が指すモデルが無い、または壊れているときは、ほかの組に切り替えずにエラーにします。

学習済みの検出は、射影と連結成分より時間とメモリを使います。1,280×720 が中心の画面 23 枚では、1 枚あたりの時間の中央値が 0.26 秒から 0.79 秒に、最大のワーキングセットが 97 MiB から 259 MiB になりました (Ryzen 7 5700X、4 スレッド、PP-OCRv6 small)。

従来の [Windows 用スクリプト](install_ocr_model.bat) と [macOS 用スクリプト](install_ocr_model.sh) は、既定で最新リリースを取得します。スクリプトや `models install` で特定の版を指定する場合は、`MIWAKE_OCR_RELEASE_URL` に `https://github.com/owayo/miwake/releases/download/<タグ>` を設定してください。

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

行の位置が分かっているとき (字幕の領域、UI のラベル、ほかの検出の結果) は、行を検出せずに読めます。`miwake recognize page.png --regions regions.json` は一覧の領域を 1 つずつ 1 行として読み、`miwake recognize line.png --line` は画像の全体を 1 行として読みます (縦書きは `--line=vertical`)。出力には、渡した順に、領域ごとの 1 行が入ります。Rust では `engine.recognize_lines(&image, &regions, &options)` と `engine.recognize_line(&image, direction, &options)`、Python では `engine.recognize_lines(image, regions)` と `engine.recognize_line(image)` を使います。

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
| `model-install` | 無効 | `ocr` に加え、Rust から `miwake::ocr::install_models(None)` でモデルを取得・配置 |

## 開発

`mise.toml` に Rust・Python・uv のバージョンを固定しています。Rust、Python、CLI で共有する画像操作は `xtask/src/ops/` で定義し、メソッド、CLI オプション、リファレンスをまとめて生成します。[共通の適合試験](conformance/README.md)

```sh
cargo fmt --all --check
cargo xtask codegen --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
uv run --locked --project tools/model-convert pytest tools/model-convert/tests
python -m unittest discover -s .github/scripts/tests
```

モデル変換器の試験には `mise.toml` で指定した Python 3.14 系を使います。
整数画像のヒストグラムは `cargo run --locked --profile test -p miwake-ops --example bench_histogram` で計測できます。
入力は毎回同じ RGB 画像で、スレッド数は 1 です。画像の生成と初回の呼び出しを除き、一定回数の平均時間を 1 回あたりのマイクロ秒で CSV に出力します。入力ごとに 7 回分の中央値を比較します。

x86_64 では、[`.cargo/config.toml`](.cargo/config.toml) でループの先頭を 64 バイト境界にそろえています (`-C llvm-args=-align-loops=64`)。そろえないと、画素ごとの狭いループの速さが実行ファイルの中の位置で変わり (Zen 3 の CPU で測定)、関係のない変更で速くも遅くもなります ([#28](https://github.com/owayo/miwake/issues/28))。環境変数 `RUSTFLAGS` を設定するとこのフラグは外れるので、フラグを足すときは `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` を使います。miwake に依存するプロジェクトのビルドには引き継がれません。同じにするには、この表をそのプロジェクトの Cargo の設定に書きます。

**Release** ワークフローを main から実行すると、日本時間の年月と 100 から始まる月内連番で版を決めます。CLI と wheel をビルドし、固定した上流ファイルの SHA-256 を照合します。認識用の medium は、公式 ONNX に特定のコミットで固定した漢字分類層の差分を適用し、公式 ONNX と同じ版の設定から文字表を取り出します。差分、復元した ONNX、変換後の重みと MWK 全体の SHA-256 を照合し、ONNX Runtime で推論結果を検証します。Rust で認識と検出を試験し、リリースには認識用と行検出用を1つずつ添付します。既定の組 (`.github/model-inputs/OCR-DEFAULT-SET.txt`) は `OCR-DEFAULT-SET.txt` として配布します。配布版の CLI と Python パッケージは、この MWK モデルを Rust で実行します。全配布物が揃うと、版の更新とタグを push して Release を公開します。`dry_run` ではビルド・照合・チェックサム作成までを試せます。`use_manifest_version` を選ぶと、版を更新済みのコミットに直接タグを付けます。[Release ワークフロー](https://github.com/owayo/miwake/actions/workflows/release.yml) · [モデル形式](docs/model-format.ja.md)

GitHub Release の公開後、同じ wheel を PyPI にアップロードし、タグの Rust クレートを依存順に crates.io に公開します。PyPI の公開元には `release.yml` の環境 `PyPI` を登録します。crates.io の初回公開では、対象を絞ったトークンを GitHub の環境 `crates-io` の Secret `CARGO_REGISTRY_TOKEN` に設定します。初回公開後は各クレートに同じワークフローと環境 `crates-io` を公開元として登録し、初回用 Secret を削除できます。公開が途中で止まった場合は、同じ Release の失敗したジョブを再実行できます。

## ライセンス

miwake は MIT または Apache-2.0 を選んで利用できます。配布する OCR モデルのライセンスは Apache-2.0 です。[MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [モデルの出典](MODEL-NOTICE.txt)
