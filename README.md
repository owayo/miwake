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

## 性能比較

### 日本語 OCR の速度

同じ画面 23 枚を 1 枚ずつ読む場合と、そこから切り出した 605 行を 1 行ずつ読む場合を比較しました。表は CPU 4 スレッドでの処理時間の中央値です。

| 処理 | miwake 26.12.118 | PaddleOCR 3.8.0 |
|---|---:|---:|
| 画面全体の行検出と文字認識 | 0.73 秒/枚 | 2.40 秒/枚 |
| 切り出した行の文字認識 | 17.6 ms/行 | 59.2 ms/行 |

両者とも行検出に PP-OCRv6 small、文字認識に PP-OCRv6 medium を使いました。miwake の認識モデルでは漢字の分類層を追加学習しています。画面全体で返した行数は miwake が計 786 行、PaddleOCR が計 757 行でした。認識だけの計測では両者に同じ行画像を渡しました。

### 全画面でのテンプレート照合

1,280×720 の画面 19 枚からテンプレートを切り出し、JPEG 圧縮後の画面全体から探しました。正規化相関のしきい値を 0.8 にそろえ、最高スコアの位置が元の座標と完全に一致した場合を正解としました。表の時間は CPU 4 スレッドでの 1 回あたりの中央値です。

| テンプレート | 正解数（3 者共通） | miwake 26.12.118 | OpenCV 4.14.0 | OpenCV 5.1.0 |
|---|---:|---:|---:|---:|
| 32×32 | 54 / 59 | 3.14 ms | 33.23 ms | 23.68 ms |
| 64×64 | 63 / 69 | 3.82 ms | 39.95 ms | 27.22 ms |
| 全件 | 117 / 128（91.4%） | 3.58 ms | 39.42 ms | 26.57 ms |

### 小さなテンプレートの照合精度と速度

実画面 336 枚から取った 96×96 の RGB 領域で、1、2、4、8、16 px 角のテンプレートを探しました。6,410 件のうち 5,608 件は位置を当てる試験です。残りの 802 件は領域の明るさを変え、許容色差内に候補がないときに「該当なし」と判定できるかを調べました。各 1 スレッドで計測しました。

| 照合方法 | 正しい位置を検出 | 該当なしを正しく判定 | 全体の正解率 | 探索時間の中央値 |
|---|---:|---:|---:|---:|
| miwake 26.12.118 `auto` | 5,587 / 5,608 | 802 / 802 | 99.67% | 0.022 ms |
| OpenCV 4.14.0 `TM_CCOEFF_NORMED` | 3,979 / 5,608 | 0 / 802 | 62.07% | 0.245 ms |
| OpenCV 5.1.0 `TM_CCOEFF_NORMED` | 3,979 / 5,608 | 0 / 802 | 62.07% | 0.251 ms |
| OpenCV 4.14.0 `TM_SQDIFF` | 5,587 / 5,608 | 768 / 802 | 99.14% | 0.288 ms |
| OpenCV 5.1.0 `TM_SQDIFF` | 5,587 / 5,608 | 768 / 802 | 99.14% | 0.275 ms |

このサイズでは miwake の `auto` は最大色差を使い、同点なら色差の二乗平均が小さい位置を選びます。正規化相関は明るさが変わっても高いスコアを返すため、色の変化を不一致とする条件では不利です。[しきい値と条件別の正解数](docs/python.ja.md#小さいテンプレートの照合例)

<details>
<summary>計測環境と手順</summary>

- 2026 年 12 月 20 日に、Windows 11 x64、Ryzen 7 5700X、Python 3.12.14 で miwake 26.12.118 の PyPI 配布版と比較先を測りました。どの実装でも、計測プロセスが使える論理 CPU を物理コアごとに 1 つに制限しました。
- 各入力を 1 回処理してから 3 回測り、中央の値をその入力の処理時間としました。表には全入力の中央値を載せています。同じ条件で 2 巡し、表に載せた 1 巡目と 2 巡目の差は各項目で 2% 以内でした。モデルや画像の読み込み、入力の切り出しと形式変換は計測外です。
- OCR には 1,280×720 の画面 19 枚と、1,136×640、960×640 の画面を各 2 枚使いました。エンジンを再利用し、画面は `OcrEngine.recognize` と `PaddleOCR.predict`、正解の矩形を上下左右に 2 px 広げた行画像は `recognize_line` と `TextRecognition.predict` に渡しました。
- PaddleOCR は PaddlePaddle 3.2.2（oneDNN 有効）で実行しました。検出時の長辺の上限は 1,280 px、画面内の認識バッチサイズは 6 です。文書と行の向きの判定、文書の歪み補正は無効にしました。
- 全画面照合では画面の中心と 4 分割した各領域の中心からテンプレートを取りました。元画像内で重複するものと、RGB 各色の分散を平均して平方根を取った値が 2 以下のものは除きました。探索先は Pillow 13.0.0 で JPEG（品質 80、4:2:0）に変換した画像です。
- 照合は miwake の `find` と OpenCV の `matchTemplate` ＋ `minMaxLoc` で、最良位置または「該当なし」を返すまでを測りました。全画面の正規化相関にはそれぞれ `zncc` と `TM_CCOEFF_NORMED` を指定しました。

</details>

<details>
<summary>CPU 最適化の前後で処理時間はどう変わったか</summary>

スレッドの再利用、照合候補の絞り込み、畳み込みの一時領域の削減をまとめて検証しました。[変更前のコード](https://github.com/owayo/miwake/commit/8a329dc001e99a6dc0fb95194480690aa3d430bf)と最適化後のコードをそれぞれリリースビルドし、同じ入力を使って Python から交互に実行しました。表の短縮率は、変更前後の処理時間の中央値から求めています。

| 処理 | 入力数 | 変更前 | 変更後 | 短縮率 |
|---|---:|---:|---:|---:|
| 画面全体の行検出と文字認識 | 23 枚 | 1,355.1 ms | 1,235.4 ms | 8.8% |
| 切り出した行の文字認識 | 605 行 | 35.47 ms | 32.80 ms | 7.5% |
| 全画面照合（正規化相関） | 128 件 | 4.218 ms | 3.929 ms | 6.9% |
| 小画像の照合（最大色差） | 1,427 件 | 0.2504 ms | 0.0300 ms | 88.0% |

全件で OCR の文字列・矩形・方向・信頼度、照合の座標・スコア・該当なしの判定が一致しました。CPU、スレッド数、反復回数は上の表と同じです。小画像は同じ条件で抽出し直したため、OpenCV との比較に使った入力とは一部異なります。

26.12.114 の後に、推論の一時領域の割り当てと行列の積の並べ方、depthwise の畳み込み・GELU・プーリングなどの計算、短い行をまとめて読む処理を見直しました。[26.12.114](https://github.com/owayo/miwake/commit/ee56ec0661a8ed2c0d2f381a393b25a8bb743974) と見直し後のコードを、同じ手順で比べた結果です。この表の短縮率は、入力ごとに求めた短縮率の中央値です。

| 処理 | 入力数 | 変更前 | 変更後 | 短縮率 |
|---|---:|---:|---:|---:|
| 画面全体の行検出と文字認識 | 23 枚 | 1,288.6 ms | 831.7 ms | 31.0% |
| 切り出した行の文字認識 | 605 行 | 31.94 ms | 21.48 ms | 31.9% |

どちらも全件で文字列・矩形・方向・信頼度が一致しました。画面全体の行は、文字の無い領域から支持の小さい 1 文字を返さない修正と、何も読めなかった行を結果に入れない変更を除いたコードで測りました。この 2 つを入れると、23 枚の結果は 789 行から 786 行に減ります (1 文字だけの行が 3 つ無くなり、残りの 786 行は変わりません)。テンプレート照合は変えていません。

26.12.116 の後に、認識モデルの作業領域を行の間で使い回す、AVX2 の行列の積を帯ごとに 1 回の呼び出しで計算する、検出モデルの入力を正規化の表を引いて並列に作る、行を 1 つ読み終えるたびに次の行を始める、の 4 つを入れました (26.12.117 で配布)。[変更前のコード](https://github.com/owayo/miwake/commit/06c26e9738ca56a269b19764b229ee4ee2d8f17f)と[変更後のコード](https://github.com/owayo/miwake/commit/8d7cafd05f6e2e9f6bc7a8c72f33efffa7ce1acb)を、同じ手順で比べた結果です。この表の短縮率も、入力ごとに求めた短縮率の中央値です。

| 処理 | 入力数 | 変更前 | 変更後 | 短縮率 |
|---|---:|---:|---:|---:|
| 画面全体の行検出と文字認識 | 23 枚 | 822.6 ms | 730.3 ms | 10.6% |
| 切り出した行の文字認識 | 605 行 | 21.39 ms | 18.11 ms | 12.4% |

どちらも全件で文字列・矩形・方向・信頼度が一致しました。テンプレート照合は変えていません。

#### 26.12.119 での OCR とテンプレート照合の高速化

OCR では行列積で一度に扱う行数を増やし、畳み込みと文字候補の比較を効率化しました。照合では全画面を探すときに隣り合う位置の画素和をまとめて計算し、小さな領域では完全一致を先に探します。Python の `find` は、1 スレッドで比較する画素数が少ない場合に、呼び出し元で探索します。

2026 年 12 月 20 日に [26.12.118 のソース](https://github.com/owayo/miwake/commit/57cb5ee352f345a990e07750243e5e8dde83948d)と[高速化後のソース](https://github.com/owayo/miwake/commit/ea7ed0bb0f893d28f09577cbf09df6ca2ab6f6f8)を同じ設定でリリースビルドし、上の比較表と同じ入力・スレッド数で Python から交互に実行しました。2 巡のうち 1 巡目の処理時間の中央値と、入力ごとに求めた短縮率の中央値を示します。

| 処理 | 入力数 | 26.12.118 | 変更後 | 短縮率 |
|---|---:|---:|---:|---:|
| 画面全体の行検出と文字認識 | 23 枚 | 728.4 ms | 686.2 ms | 5.7% |
| 切り出した行の文字認識 | 605 行 | 18.29 ms | 16.25 ms | 10.7% |
| 全画面の照合（`zncc`） | 128 件 | 3.62 ms | 3.10 ms | 12.9% |
| 小さなテンプレートの照合（`auto`） | 6,410 件 | 22.7 µs | 4.3 µs | 82.5% |

2 巡とも全件で OCR の文字列・矩形・方向・信頼度・ルビの位置と、照合の位置・スコア・該当なしの判定が一致しました。別に用意した入力でも結果は一致し、画面 OCR は 11 枚で 5.7%、全画面の照合は 96 件で 12.8%、小さなテンプレートの照合は 298 枚から取った 5,445 件で 82.5% 短縮しました。

</details>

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

既定の `--charset ja` は、日本語の漢字 (JIS X 0213 と Windows の拡張)、仮名、ローマ字、数字、記号、空白を候補に残します。「縮」を「缩」と読むような誤りを減らし、日本語と中国語で共通の漢字は引き続き読めます。人名などで文字表にない漢字も候補にするには、`--charset full` (Python は `charset="full"`、Rust は `Charset::Full`) を指定してください。

`ja` は、常用漢字表が新字体に添えている旧字体の一部 (「戰」「步」「學」など 95 字) も候補から外します。小さい文字の「戦」を「戰」と読む誤りを防ぐためです。外すのは、新字体の画像と取り違えやすい旧字体と、外しても新字体として読める旧字体です。新字体と形が大きく違う旧字体 (「龍」「澤」「國」など) は、`ja` でも候補に残します。外した旧字体 ([一覧](crates/miwake-ocr/src/ja_old_forms.txt)) で書かれた字は、新字体として読めることが多いものの、別の字になったり、欠けたりすることがあります。旧字体も候補に残すには、`--charset full` を指定してください。

ダイアログの範囲だけが分かるときは、Python の `engine.recognize(image, roi=(120, 80, 360, 180))` や Rust の `engine.recognize_in(&image, roi, &options)` で、その中の行を検出して読めます。画像と重なる部分を切り出したときと同じ方式で検出し、行とルビの枠は入力画像の座標で返します。結果の幅と高さも入力画像のものです。重なる画素がない場合はエラーになります。

行の位置が分かっているとき (字幕の領域、UI のラベル、ほかの検出の結果) は、行を検出せずに読めます。`miwake recognize page.png --regions regions.json` は一覧の領域を 1 つずつ 1 行として読み、`miwake recognize line.png --line` は画像の全体を 1 行として読みます (縦書きは `--line=vertical`)。出力には、渡した順に、領域ごとの 1 行が入ります。Rust では `engine.recognize_lines(&image, &regions, &options)` と `engine.recognize_line(&image, direction, &options)`、Python では `engine.recognize_lines(image, regions)` と `engine.recognize_line(image)` を使います。

横書きのラベルで上下の余白が広く、字が小さくなりすぎるときは、`--line` または `--regions` に `--trim-line-margins` を加えてください。上下の背景がほぼ一様な行だけ余白を少し詰めて読みます。出力の矩形は変わりません。Rust では `engine.with_trimmed_line_margins()` で有効にできます。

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

`miwake recognize page.png --ruby --format json` で、各行のルビの座標を取得できます。学習済みモデルは背景と明暗が逆のパネル内でも、ルビを本文に対応付けます。縦書きの列と行末の句読点に別々の枠が付いた場合、輪郭と読みが一致すれば句読点を列にまとめ、判別できない印は独立した行に残します。横書きの行の先頭や行末の「一」「ー」が検出の枠から外れた場合は、棒まで延ばした枠でも読み、延ばした先が横棒の字と読めて、ほかの読みが変わらないときだけ、延ばした枠を使います。

射影と連結成分を使う場合、横書きの行のうち、高さが 8 px 以上で、インクの外接矩形の幅が高さの 1.5 倍を超える行は、枠の上下に、インクのない走査線を同じ数ずつ含めます。片側の上限は通常、広げる前の枠の高さの 1/8 を切り上げた数です。二値化した字の画が枠の上下端に届く場合は、高さ 6〜7 px でも字形があれば上下に 1 px まで含めます。高さ 10〜12 px で字形が 2 つ以上あり、インクが外接矩形の半分以上を占める場合は、上下に 4 px まで含めます。字が 1 つの行とみなす行 (インクの幅が高さの 1.5 倍まで)、上下のどちらかにインクのない走査線がない行、ページと明暗が逆の面の帯、専用の入力画像を持つ行 (色面から取り出したラベルなど) は広げません。字のインクぎりぎりの枠は、小さい字を形の近い字に読み違えやすいためです。この方法では、本文から離れた長い実線の罫を読み飛ばします。横長の画像でも縦罫に沿った縦書きを判別できます。枠内の複数列は、罫線が文字から離れていれば右から左へ順に返します。縦書きのページに明暗が逆の面がある場合も、面の中の本文を列ごとに読めます。暗いページに幅の広い明るい面があるときは、その面の上にある明るい文字の行も探します。行の上 (縦書きは列の右) の小さい行をルビとして外すのは、行に、その小さい行のかからない字があるとき、行が長いとき、小さい行のインクが字の形をしているとき (仮名の並ぶルビ、値の上の小さい見出し) だけです。上下に分かれる字だけの画像 (1 字の「岩」、2 字の「草花」) では、字の上の部分が小さい行になるので、ルビにせず、行に含めます。このため、短い行の全部の字にかかるルビのうち、字が触れ合うほど小さいものと、2 字以上の本文の上の 1 字だけのものは、ルビを分けず、`--ruby` でもルビの座標を返しません。

一様に暗い背景に明るい字がある JPEG は、圧縮で字の周りに浅い暗いにじみが出た場合も、明暗を反転して読めます。

参考に、旧版の miwake 26.12.105 で認識モデルを PP-OCRv6 small に固定し、画面 23 枚で検出方法を比較した結果を示します（Ryzen 7 5700X、4 スレッド）。この表の時間には CLI の起動とモデルの読み込みを含みます。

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
    marked = screen.draw_circle(hit.center_pixel, 12, (1.0, 0.0, 0.0), thickness=3)
    marked.save("marked.png")

screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320).save("out.png")
```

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

`cargo run --locked --profile test -p miwake-ops --example bench_histogram` でヒストグラムの集計時間を測れます。整数の RGB 画像ではサイズとビン数を変え、512×256 の画像では `u8`、`u16`、`f32` のそれぞれでグレースケール、アルファ付きグレースケール、RGB、RGBA を比較します。

毎回同じ入力を使い、1 スレッドで実行します。画像の生成と初回の呼び出しを除き、CSV の `us_per_call` に 1 回あたりの平均時間をマイクロ秒で出力します。サンプル型、画像サイズ、ビン数、`layout` が同じ行をまとめ、7 回分の中央値を比較してください。

x86_64 では、[`.cargo/config.toml`](.cargo/config.toml) でループの先頭を 64 バイト境界にそろえています (`-C llvm-args=-align-loops=64`)。そろえないと、画素ごとの狭いループの速さが実行ファイルの中の位置で変わり (Zen 3 の CPU で測定)、関係のない変更で速くも遅くもなります ([#28](https://github.com/owayo/miwake/issues/28))。環境変数 `RUSTFLAGS` を設定するとこのフラグは外れるので、フラグを足すときは `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` を使います。miwake に依存するプロジェクトのビルドには引き継がれません。同じにするには、この表をそのプロジェクトの Cargo の設定に書きます。

配布する場合は [GitHub Actions の Release](https://github.com/owayo/miwake/actions/workflows/release.yml) で **Run workflow** を選びます。[モデルの検証とパッケージの公開手順](docs/release.ja.md)

## ライセンス

miwake は MIT または Apache-2.0 を選んで利用できます。配布する OCR モデルのライセンスは Apache-2.0 です。[MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [モデルの出典](MODEL-NOTICE.txt)
