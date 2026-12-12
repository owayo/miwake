<p align="center">
  <img src="docs/images/app.png" alt="miwake" width="128" height="128">
</p>

<h1 align="center">miwake</h1>

<p align="center">Rust 製の画像処理・テンプレート照合・日本語 OCR ライブラリ。CLI と Python からも使えます。</p>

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
  <a href="https://pypi.org/project/miwake/"><img src="https://img.shields.io/pypi/v/miwake" alt="PyPI"></a>
  <a href="https://crates.io/crates/miwake"><img src="https://img.shields.io/crates/v/miwake" alt="crates.io"></a>
</p>

<p align="center">
  <a href="README.en.md">English</a> |
  <a href="README.md">日本語</a>
</p>

---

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

**OCR を使う場合は、モデルを別途ダウンロードしてください。** CLI、Python パッケージ、Rust のクレートにモデルは含まれていません。画像処理とテンプレートマッチングだけなら、この手順は不要です。

CLI でモデルを一度だけインストールします。ライブラリを Rust から使う場合は、そのライブラリと同じ版の CLI を選んでください。

```bash
miwake models install
```

Python では、`miwake` を入れた環境で次のコマンドを実行します。CLI を別途入れる必要はありません。

```bash
python -m miwake models install
```

どちらのコマンドも、インストールした版に対応する [GitHub Release](https://github.com/owayo/miwake/releases) から認識モデル、行検出モデル、設定を取得します。`SHA256SUMS` と照合し、一致するファイルは再取得しません。インストール後は、CLI の `miwake recognize`、Python の `miwake.OcrEngine()`、Rust の `miwake::ocr::Engine::load_default()` が同じファイルを使い、オフラインで動作します。

| OS | 既定の配置先 |
|---|---|
| Windows | `%LOCALAPPDATA%\miwake\models` |
| macOS | `~/Library/Application Support/miwake/models` |
| Linux | `$XDG_DATA_HOME/miwake/models`（未設定なら `~/.local/share/miwake/models`） |

配置先を変える場合は、インストール時と OCR 実行時の両方で `MIWAKE_MODEL_DIR` を設定します。コマンドごとに `--model-dir DIR` で指定することもできます。

**手動で配置する場合**は、上のディレクトリを作成し、[対応するリリース](https://github.com/owayo/miwake/releases) から次の 3 ファイルをダウンロードします。`SHA256SUMS` と照合し、設定ファイルだけ名前を変えて、同じディレクトリに保存してください。

| 配布ファイル | 保存名 | 用途 |
|---|---|---|
| `miwake-ocr-ja.mwk` | `miwake-ocr-ja.mwk` | 各行の画像から日本語の文字を読み取る認識モデル |
| `miwake-det-db-small.mwk` | `miwake-det-db-small.mwk` | 画像内で文字が並ぶ行の位置を特定する行検出モデル |
| `OCR-DEFAULT-SET.txt` | `miwake-ocr-default.txt` | 既定で使う認識モデルと行検出モデル、行検出時の画像の倍率を指定する設定ファイル |

### ビルド済みパッケージ

[GitHub Releases](https://github.com/owayo/miwake/releases/latest) から、OS と CPU に合うアーカイブをダウンロードし、`SHA256SUMS` と照合してから展開します。中の `miwake`（Windows は `miwake.exe`）をパスの通ったディレクトリに置くと、ターミナルから使えます。各環境用の Python wheel も取得できます。Linux の wheel は glibc 環境用です。

| 環境 | CLI のアーカイブ |
|---|---|
| Linux x86-64 / ARM64 | `miwake-{x86_64,aarch64}-unknown-linux-gnu.tar.gz` |
| macOS Intel / Apple シリコン | `miwake-{x86_64,aarch64}-apple-darwin.tar.gz` |
| Windows x64 | `miwake-x86_64-pc-windows-msvc.zip` |

[Windows 用スクリプト](install_ocr_model.bat) と [macOS 用スクリプト](install_ocr_model.sh) は、既定で最新リリースを取得します。スクリプトや `models install` で特定の版を指定する場合は、`MIWAKE_OCR_RELEASE_URL` に `https://github.com/owayo/miwake/releases/download/<タグ>` を設定してください。

## 使い方

### コマンドライン

```bash
miwake info photo.jpg
miwake convert in.jpg out.png --crop 100,80,640,360 --resize 320x
miwake convert in.jpg out.png --pipeline recipe.json --gray
miwake find screen.png icon.png --threshold 0.9
miwake find screen.png icon.png --all --json
miwake recognize page.png --format json
```

画像操作のオプションは Rust のメソッドと同じ定義から生成します。指定した順番にメソッドを呼んだ場合と、画素単位で同じ結果になります。`find` は一致すれば終了コード 0、候補がなければ 1 を返します。[コマンドラインリファレンス](docs/reference/cli.ja.md)

### 日本語 OCR

`miwake recognize page.png` はプレーンテキストを出力します。行の座標と確信度も取得するには `--format json` を付けてください。Rust では `miwake::ocr::Engine::load_default()` で一度モデルを読み込めば、`engine.recognize(&image, &options)` を繰り返し呼べます。認識モデルだけを指定する場合は `Engine::open(path)` を使います。

行の位置が分かっているとき (字幕の領域、UI のラベル、ほかの検出の結果) は、行を検出せずに読めます。`miwake recognize page.png --regions regions.json` は一覧の領域を 1 つずつ 1 行として読み、`miwake recognize line.png --line` は画像の全体を 1 行として読みます (縦書きは `--line=vertical`)。出力には、渡した順に、領域ごとの 1 行が入ります。Rust では `engine.recognize_lines(&image, &regions, &options)` と `engine.recognize_line(&image, direction, &options)`、Python では `engine.recognize_lines(image, regions)` と `engine.recognize_line(image)` を使います。

### 行検出とモデルの選択

2 つのモデルは MWK v2.0 形式です。PP-OCRv6 small（`miwake-det-db-small.mwk`）が行を検出し、漢字の分類層を追加学習した PP-OCRv6 medium（`miwake-ocr-ja.mwk`）が各行を読みます。23 画面の 605 行で正解の行位置を指定し、文字幅をそろえて空白を除くと、文字誤り率は追加学習前の 1.56% から 1.50% に下がりました。[評価条件と結果](docs/model-format-design.ja.md#pp-ocrv6-medium-の追加学習)・[モデル形式](docs/model-format.ja.md)

CLI の既定の動作と `--model-dir`、Rust の `Engine::load_default()` と `Engine::open_dir()`、Python の `OcrEngine()` は、モデルのディレクトリにある `miwake-ocr-default.txt` を参照します。

| 条件 | 行の検出方法 |
|---|---|
| 既定の設定があるページ | PP-OCRv6 small。入力の倍率は 1 |
| 短辺が 64 px 以下、または長辺が 96 px 以下 | 射影と連結成分 |
| 設定ファイルがない場合 | 検出モデルのファイルがあっても射影と連結成分 |
| `--no-detector` または Python の `OcrEngine(detector=False)` | ページ全体にも射影と連結成分を使う |

設定ファイルで指定したモデルが見つからない場合や、ファイルが壊れている場合はエラーになります。別のモデルに切り替わることはありません。

検出モデルを指定するときは `--detector=FILE` または `OcrEngine(detector=path)` を使います。モデルに渡す画像は、元の解像度を 32 の倍数に丸め、最大 1920×1088 に収めます。小さい文字を読む場合は `--detector-scale 1.5` で拡大できます。`--format json` の出力では、`models` に読み込んだモデル、`pages[0].detection` に実際の検出方法と倍率が入ります。

`miwake recognize page.png --ruby --format json` で、各行のルビの座標を取得できます。学習済みモデルは背景と明暗が逆のパネル内でも、ルビを本文に対応付けます。縦書きの列と行末の句読点に別々の枠が付いた場合、輪郭と読みが一致すれば句読点を列にまとめ、判別できない印は独立した行に残します。

射影と連結成分を使う場合、本文から離れた長い実線の罫を読み飛ばします。横長の画像でも縦罫に沿った縦書きを判別できます。枠内の複数列は、罫線が文字から離れていれば右から左へ順に返します。縦書きのページに明暗が逆の面がある場合も、面の中の本文を列ごとに読めます。暗いページに幅の広い明るい面があるときは、その面の上にある明るい文字の行も探します。

一様に暗い背景に明るい字がある JPEG は、圧縮で字の周りに浅い暗いにじみが出た場合も、明暗を反転して読めます。

1,280×720 を中心に画面 23 枚で検出方法を比較しました（Ryzen 7 5700X、4 スレッド）。学習済みモデルは射影と連結成分より時間とメモリを使います。

| 検出方法 | 1 枚あたりの時間の中央値 | 最大ワーキングセット |
|---|---|---|
| 射影と連結成分 | 0.26 秒 | 97 MiB |
| PP-OCRv6 small | 0.79 秒 | 259 MiB |

### Python

```python
import miwake as mw

screen = mw.open("screen.png")
hit = screen.find(mw.open("icon.png"), threshold=0.9)
if hit:
    print(hit.x, hit.y, hit.center_pixel, hit.score)

screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320).save("out.png")
```

`center_pixel` はクリック位置などに使える整数座標です。NumPy 配列や Pillow の画像との受け渡し、複数テンプレートの検索、OCR エンジンの再利用は Python ガイドで説明しています。[Python ガイド](docs/python.ja.md)

### Rust

```rust
use miwake::prelude::*;
use miwake::{Levels, ResizeOptions};

fn main() -> miwake::Result<()> {
    // 読み込み時に EXIF の向きに合わせて画素を並べ替える。
    let img = miwake::open("photo.jpg")?;
    let levels = Levels { black: 0.1, white: 0.9, ..Levels::default() };
    let out = img
        .crop(Rect::new(0, 0, 640, 480))?
        .gray()?
        .levels(&levels)?
        .resize(&ResizeOptions::width(320)?)?;
    out.save("out.png")?;
    Ok(())
}
```

`use miwake::prelude::*` で `ImageExt` を取り込むと、切り抜きや階調補正などの操作をメソッドとして呼べます。省略可能な引数には既定値を使い、値を指定する場合は `gray_with(weights)` のように `_with` を付けます。各メソッドは `miwake-ops`、`miwake-codec`、`miwake-match` の処理を直接呼びます。[画像操作リファレンス](docs/reference/operations.ja.md)

### パイプライン

`Pipeline` に操作を順番に追加して `to_json` で保存します。`Pipeline::from_json` または CLI の `--pipeline` で、同じ順序とパラメータを再利用できます。

```rust
use miwake::prelude::*;
use miwake::ResizeOptions;

fn main() -> miwake::Result<()> {
    let img = miwake::open("photo.jpg")?;
    let recipe = Pipeline::new().gray().resize(&ResizeOptions::width(320)?);
    // {"version":1,"ops":[{"op":"gray","weights":"bt601"},
    //   {"op":"resize","width":320,"fit":"stretch","filter":"lanczos3","linear":false}]}
    let json = recipe.to_json()?;
    let out = Pipeline::from_json(&json)?.run(&img)?;
    assert!(out.same_pixels(&img.gray()?.resize(&ResizeOptions::width(320)?)?));
    Ok(())
}
```

- 各操作は個別にメソッドを呼んだ場合と同じ関数を使うため、結果は画素単位で一致します。
- エラーは元の種類を保ち、`ops[2].resize` のように操作の位置と名前を示します。
- JSON のバージョン 1 では、省略した値に適用する既定値が決まっています。未知のバージョン、操作、キーはエラーになります。[JSON Schema](crates/miwake/src/generated/pipeline_v1.schema.json)

### OCR のサンプル

`cargo build --release -p miwake-cli --examples` で OCR のサンプルをビルドできます。

`recognize_batch MODEL_DIR THREADS` は標準入力から画像パスの JSON 配列を受け取り、同じ順序で認識結果の配列を返します。

`prepare_inputs PATHS.json OUTPUT_DIR` は既定のモデルを使い、行ごとにリトルエンディアンの float32 テンソルを書き出します。モデルの場所は `MIWAKE_MODEL_DIR` で指定できます。出力先に作る目録には、ファイル名、NCHW 形式の形状、文字の向き、内容の幅、矩形 `[left, top, right, bottom]` が入ります。右端と下端は含みません。`PATHS.json` の各要素には、行を検出する画像のパスか、`recognize --regions` と同じ形式で領域を指定した `{"image": PATH, "regions": [...]}` を渡します。

### Cargo の feature

| feature | 既定 | 内容 |
|---|---|---|
| `codec` | 有効 | 画像ファイルの読み書き |
| `match` | 有効 | テンプレート照合、スコアマップ |
| `json` | 有効 | パイプラインの JSON への保存と読み込み |
| `ocr` | 無効 | ローカルのモデルによる文字認識。CLI と Python では有効 |
| `model-install` | 無効 | `ocr` に加え、Rust から `miwake::ocr::install_models(None)` でモデルを取得・配置 |

## 開発

[mise](https://mise.jdx.dev/) を有効にし、リポジトリのルートで次のコマンドを実行します。GNU Make を含む開発ツールの版は [mise.toml](mise.toml) に固定しています。

```bash
mise install
make setup
make ci
```

`make` でコマンドの一覧を表示します。`make install` の既定のインストール先は Linux と macOS では `/usr/local/bin`、Windows では `%USERPROFILE%\.local\bin` です。

| コマンド | 説明 |
|---|---|
| `make setup` | ツールチェーン (mise) と依存を取得する |
| `make build` | デバッグ版をビルドする |
| `make release` | リリース版をビルドする |
| `make run` | デバッグ版を実行する (引数は ARGS="...") |
| `make test` | テストを実行する |
| `make lint` | clippy を警告ゼロで通す |
| `make fmt` | コードを整形する (書き換える) |
| `make fmt-check` | 整形済みかを確かめる (書き換えない) |
| `make codegen-check` | 生成した API とリファレンスが最新かを確かめる |
| `make check` | 整形と静的検査 (書き換えない) |
| `make ci` | CI と同じ検査 (書き換えない) |
| `make install` | リリース版を INSTALL_PATH に入れる |
| `make uninstall` | INSTALL_PATH から取り除く |
| `make clean` | ビルド成果物を消す |
| `make help` | このヘルプを表示する |

画像操作は [xtask/src/ops/](xtask/src/ops) で定義します。定義を変えたら `cargo xtask codegen` を実行し、生成物の差分もコミットしてください。生成したファイルは直接編集しません。

| 生成するもの | 出力先 |
|---|---|
| `ImageExt`、パイプラインの操作、JSON の型とスキーマ | `crates/miwake/src/generated/` |
| CLI のオプション | `crates/miwake-cli/src/generated/` |
| Python のメソッドと型スタブ | `bindings/python/src/generated/`、`bindings/python/python/miwake/_miwake.pyi` |
| 画像操作と CLI のリファレンス | `docs/reference/` |

`make test` は Rust、モデル変換器、配布用スクリプトを試験します。モデル変換器には `mise.toml` で指定した Python 3.14 系を使います。[適合試験](conformance/README.md)の入力と期待値は Rust と Python で共通です。Python 拡張のビルドと試験は [Python ガイド](docs/python.ja.md#開発) の手順で別途実行します。

### ヒストグラムの計測

整数画像のヒストグラムは `cargo run --locked --profile test -p miwake-ops --example bench_histogram` で計測できます。入力は毎回同じ RGB 画像で、スレッド数は 1 です。画像の生成と初回の呼び出しを除き、一定回数の平均時間を 1 回あたりのマイクロ秒で CSV に出力します。入力ごとに 7 回分の中央値を比較します。

x86_64 では、[`.cargo/config.toml`](.cargo/config.toml) でループの先頭を 64 バイト境界にそろえています (`-C llvm-args=-align-loops=64`)。そろえないと、画素ごとの狭いループの速さが実行ファイルの中の位置で変わり (Zen 3 の CPU で測定)、関係のない変更で速くも遅くもなります ([#28](https://github.com/owayo/miwake/issues/28))。環境変数 `RUSTFLAGS` を設定するとこのフラグは外れるので、フラグを足すときは `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` を使います。miwake に依存するプロジェクトのビルドには引き継がれません。同じにするには、この表をそのプロジェクトの Cargo の設定に書きます。

配布する場合は [GitHub Actions の Release](https://github.com/owayo/miwake/actions/workflows/release.yml) で **Run workflow** を選びます。[モデルの検証とパッケージの公開手順](docs/release.ja.md)

## ライセンス

miwake は MIT または Apache-2.0 を選んで利用できます。配布する OCR モデルのライセンスは Apache-2.0 です。[MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [モデルの出典](MODEL-NOTICE.txt)
