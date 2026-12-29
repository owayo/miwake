<p align="center">
  <img src="docs/images/app.png" width="128" alt="miwake">
</p>

<h1 align="center">miwake</h1>

<p align="center">
  Rust 製の画像処理・テンプレート照合・日本語 OCR ライブラリ。CLI と Python からも使えます
</p>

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
  <a href="LICENSE"><img src="https://img.shields.io/github/license/owayo/miwake" alt="License"></a>
  <a href="https://crates.io/crates/miwake-cli"><img src="https://img.shields.io/crates/v/miwake-cli" alt="crates.io"></a>
</p>

<p align="center">
  <a href="README.md">日本語</a> |
  <a href="README.en.md">English</a>
</p>
<!-- standard:badges:end -->

---

スクリーンショットからボタンの位置を探したり、指定した領域の日本語を読み取ったりできます。画像処理と文字認識は手元の CPU で実行します。OCR モデルを一度用意すれば、オフラインで使えます。

[CLI リファレンス](docs/reference/cli.ja.md) · [Python ガイド](docs/python.ja.md) · [Rust API](https://docs.rs/miwake)

## 機能

| 操作 | できること |
|---|---|
| テンプレート照合 | 画像内でテンプレートが一致する位置、中心座標、スコアを取得します。複数の候補や全位置のスコアマップも返せます。 |
| 画像処理 | 切り抜き、階調補正、リサイズなどを順番に適用します。操作を JSON に保存して別の画像にも使えます。 |
| 日本語 OCR | 縦書きや横書きの文字を読み、テキストまたは行の位置や確信度を含む JSON を返します。ルビの位置も取得できます。 |

## 性能比較

Ryzen 7 5700X で各ライブラリの Python API を測りました。表は 2 巡目の 1 件あたりの処理時間の中央値です。

| 処理 | 入力数 | [miwake 26.12.128](https://github.com/owayo/miwake/releases/tag/v26.12.128) | 比較先 |
|---|---:|---:|---|
| 画面全体の日本語 OCR | 23 枚 | 0.68 s | PaddleOCR 3.8.0 (2.42 s) |
| 切り出した 1 行の文字認識 | 605 行 | 16.2 ms | PaddleOCR 3.8.0 (59.5 ms) |
| 全画面での照合 | 128 件 | 3.16 ms | OpenCV 4.14.0 (39.66 ms) / OpenCV 5.1.0 (26.67 ms) |
| 小さなテンプレートの照合 | 6,410 件 | 4.3 µs | OpenCV 4.14.0 (287.6 µs) / OpenCV 5.1.0 (275.3 µs) |

OCR と全画面の照合は 4 スレッド、小さなテンプレートの照合は 1 スレッドです。小さなテンプレートでは miwake の `auto` と OpenCV の二乗差を比べました。

miwake の画面 OCR は、3 回の計測で 1 枚あたりの中央値が 0.68〜0.77 秒でした。切り出した行の文字誤り率は **1.73%**、照合の正解率は全画面で **91.4%**、小さなテンプレートで **99.67%** でした。[精度の内訳と計測条件](docs/benchmarks.ja.md)

## 動作環境

| 環境 | 対応する CPU・ライブラリ |
|---|---|
| Linux | x86_64、ARM64。CLI は GNU と musl、Python wheel は glibc 2.28 以降（Debian 10、Ubuntu 20.04、RHEL 8 以降）向け |
| macOS | Apple Silicon（ARM64） |
| Windows | x64（MSVC） |

Rust から使う場合は Rust 1.100 以上、[Python パッケージ](https://pypi.org/project/miwake/)には通常版の CPython 3.11 以上が必要です。

## インストール

<!-- standard:install:start -->
### Cargo

```bash
cargo install miwake-cli --bin miwake --locked
```

### PyPI

```bash
pip install miwake
```

### GitHub Releases から

[Releases](https://github.com/owayo/miwake/releases/latest) から自分の環境のアーカイブを取得して展開し、`miwake` を `PATH` の通った場所に置きます。各リリースには、取得したファイルを確かめるための `SHA256SUMS-<バージョン>.txt` も添付しています。

| プラットフォーム | ファイル |
|---|---|
| Linux (x86_64, GNU) | `miwake-<バージョン>-x86_64-unknown-linux-gnu.tar.gz` |
| Linux (x86_64, musl) | `miwake-<バージョン>-x86_64-unknown-linux-musl.tar.gz` |
| Linux (ARM64, GNU) | `miwake-<バージョン>-aarch64-unknown-linux-gnu.tar.gz` |
| Linux (ARM64, musl) | `miwake-<バージョン>-aarch64-unknown-linux-musl.tar.gz` |
| macOS (Apple Silicon) | `miwake-<バージョン>-aarch64-apple-darwin.tar.gz` |
| Windows (x86_64) | `miwake-<バージョン>-x86_64-pc-windows-msvc.zip` |

macOS でブラウザから取得した場合は、実行の前に隔離属性を外します: `xattr -d com.apple.quarantine miwake`。

### ソースから

[mise](https://mise.jdx.dev/) が必要です (Rust のツールチェーンは `mise.toml` で固定しています)。

```bash
git clone https://github.com/owayo/miwake.git
cd miwake
make install
```

`make install` は `/usr/local/bin` に入れます。場所を変えるときは `INSTALL_PATH` を指定します (例: `make install INSTALL_PATH="$HOME/.local/bin"`)。
<!-- standard:install:end -->

Windows で `make install` を使う場合の既定の配置先は `%USERPROFILE%\.local\bin` です。

### Rust ライブラリ

Rust プロジェクトからは [miwake クレート](https://crates.io/crates/miwake)を使います。画像処理とテンプレート照合だけなら `--features ocr` を省けます。

```bash
cargo add miwake --features ocr
```

## クイックスタート

手元の画像を `screen.png` として用意します。次の例では、画像の情報を表示した後、グレースケールに変換し、幅 320 ピクセルで保存します。

```bash
miwake info screen.png
miwake convert screen.png preview.png --gray --resize 320x
```

### OCR モデルのダウンロードと配置

OCR を使う場合だけ、認識モデル、行検出モデル、設定ファイルを別途取得してください。CLI と Rust では次のコマンドを使います。Rust ではライブラリと同じ版の CLI を選んでください。

```bash
miwake models install
miwake recognize screen.png
```

Python では `miwake` をインストールした環境で次のコマンドを実行します。

```bash
python -m miwake models install
```

CLI、Python、Rust は同じモデルを使います。インストーラーは取得したファイルの SHA-256 を照合し、一致するファイルの再取得を省きます。[既定の保存先と手動での配置](docs/ocr.ja.md#ocr-モデルのダウンロードと配置)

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

```bash
miwake recognize page.png
miwake recognize page.png --ruby --format json
miwake recognize line.png --line --trim-line-margins
miwake recognize page.png --regions regions.json
```

行の位置が分かっているときは、`--line` で画像全体を 1 行として読むか、`--regions` で領域を指定します。横書きの上下に広い余白がある場合は `--trim-line-margins` を併用できます。

英数字、空白、半角形がある記号は半角、カタカナは全角で返します。たとえば `￥９，０００　ﾎﾟｲﾝﾄ` は `¥9,000 ポイント` になります。旧字体を含む人名を読むときは `--charset full` を試してください。[日本語 OCR の文字種と行検出](docs/ocr.ja.md)

### Python

```python
import miwake as mw

screen = mw.open("screen.png")
icon = mw.open("icon.png")
hit = screen.find(icon, threshold=0.9)
if hit:
    print(hit.x, hit.y, hit.center_pixel, hit.score)
    marked = screen.draw_circle(hit.center_pixel, 12, (1.0, 0.0, 0.0), thickness=3)
    marked.save("marked.png")

screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320).save("out.png")
```

全位置のスコアを調べるには `screen.score_map(icon, metric="pixel_rms")` を使います。戻り値は 32 ビット浮動小数点のグレースケール画像で、各画素の値はその位置にアイコンの左上を置いたときのスコアです。

赤い画素が点在する通知マークは、`screen.count_color((10, 20, 5, 5), lower=(220, 0, 0), upper=(255, 60, 60))` で調べられます。指定した 5×5 画素のうち、RGB の各値が範囲に入る画素数を返します。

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

### Cargo の feature

| feature | 既定 | 内容 |
|---|---|---|
| `codec` | 有効 | 画像ファイルの読み書き |
| `match` | 有効 | テンプレート照合、スコアマップ |
| `json` | 有効 | パイプラインの JSON への保存と読み込み |
| `ocr` | 無効 | ローカルのモデルによる文字認識。CLI と Python では有効 |
| `model-install` | 無効 | `ocr` に加え、Rust から `miwake::ocr::install_models(None)` でモデルを取得・配置 |

## 関連文書

[開発ガイド](docs/development.ja.md) · [モデル形式](docs/model-format.ja.md) · [モデルの選択と評価](docs/ocr.ja.md#行検出とモデルの選択)

## ライセンス

<!-- standard:license:start -->
[MIT](LICENSE)
<!-- standard:license:end -->

miwake は MIT または [Apache-2.0](LICENSE-APACHE-2.0) を選んで利用できます。配布する OCR モデルは Apache-2.0 です。[モデルの出典](MODEL-NOTICE.txt)
