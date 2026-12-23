# 日本語 OCR

[README](../README.md) · [English](ocr.md) · [CLI リファレンス](reference/cli.ja.md) · [Python ガイド](python.ja.md)

## OCR モデルのダウンロードと配置

**OCR を使う場合は、モデルを別途ダウンロードしてください。** CLI、Python パッケージ、Rust のクレートにモデルは含まれていません。画像処理とテンプレートマッチングだけなら、この手順は不要です。

CLI でモデルを一度だけインストールします。ライブラリを Rust から使う場合は、そのライブラリと同じ版の CLI を選んでください。

```bash
miwake models install
```

Python では、`miwake` を入れた環境で次のコマンドを実行します。CLI を別途入れる必要はありません。

```bash
python -m miwake models install
```

どちらのコマンドも、インストールした版に対応する [GitHub Release](https://github.com/owayo/miwake/releases) から認識モデル、行検出モデル、設定を取得します。`SHA256SUMS-<バージョン>.txt` と照合し、一致するファイルは再取得しません。インストール後は、CLI の `miwake recognize`、Python の `miwake.OcrEngine()`、Rust の `miwake::ocr::Engine::load_default()` が同じファイルを使い、オフラインで動作します。

| OS | 既定の配置先 |
|---|---|
| Windows | `%LOCALAPPDATA%\miwake\models` |
| macOS | `~/Library/Application Support/miwake/models` |
| Linux | `$XDG_DATA_HOME/miwake/models`（未設定なら `~/.local/share/miwake/models`） |

配置先を変える場合は、インストール時と OCR 実行時の両方で `MIWAKE_MODEL_DIR` を設定します。コマンドごとに `--model-dir DIR` で指定することもできます。

**手動で配置する場合**は、上のディレクトリを作成し、[対応するリリース](https://github.com/owayo/miwake/releases) から次の 3 ファイルをダウンロードします。`SHA256SUMS-<バージョン>.txt` と照合し、表の保存名に変えて同じディレクトリに置いてください。

| 配布ファイル | 保存名 | 用途 |
|---|---|---|
| `miwake-ocr-ja-<バージョン>.mwk` | `miwake-ocr-ja.mwk` | 各行の画像から日本語の文字を読み取る認識モデル |
| `miwake-det-db-small-<バージョン>.mwk` | `miwake-det-db-small.mwk` | 画像内で文字が並ぶ行の位置を特定する行検出モデル |
| `OCR-DEFAULT-SET-<バージョン>.txt` | `miwake-ocr-default.txt` | 既定で使う認識モデルと行検出モデル、行検出時の画像の倍率を指定する設定ファイル |

[Windows 用スクリプト](../install_ocr_model.bat) と [macOS 用スクリプト](../install_ocr_model.sh) は、既定で最新リリースを取得します。スクリプトや `models install` で特定の版を指定する場合は、`MIWAKE_OCR_RELEASE_URL` に `https://github.com/owayo/miwake/releases/download/<タグ>` を設定してください。

版の付かないファイルを配布しているリリースでは `SHA256SUMS` を使います。モデルの保存名は配布名と同じです。設定ファイル `OCR-DEFAULT-SET.txt` は `miwake-ocr-default.txt` に変更してください。

## 文字の読み取り

`miwake recognize page.png` はプレーンテキストを出力します。行の座標と確信度も取得するには `--format json` を付けてください。Rust では `miwake::ocr::Engine::load_default()` で一度モデルを読み込めば、`engine.recognize(&image, &options)` を繰り返し呼べます。認識モデルだけを指定する場合は `Engine::open(path)` を使います。

既定の `--charset ja` は、日本語の漢字 (JIS X 0213 と Windows の拡張)、仮名、ローマ字、数字、記号、空白を候補に残します。「縮」を「缩」と読むような誤りを減らし、日本語と中国語で共通の漢字は引き続き読めます。人名などで文字表にない漢字も候補にするには、`--charset full` (Python は `charset="full"`、Rust は `Charset::Full`) を指定してください。

`ja` は、常用漢字表が新字体に添えている旧字体の一部 (「戰」「步」「學」など 95 字) も候補から外します。小さい文字の「戦」を「戰」と読む誤りを防ぐためです。外すのは、新字体の画像と取り違えやすい旧字体と、外しても新字体として読める旧字体です。新字体と形が大きく違う旧字体 (「龍」「澤」「國」など) は、`ja` でも候補に残します。外した旧字体 ([一覧](../crates/miwake-ocr/src/ja_old_forms.txt)) で書かれた字は、新字体として読めることが多いものの、別の字になったり、欠けたりすることがあります。旧字体も候補に残すには、`--charset full` を指定してください。

## 範囲や行を指定する

ダイアログの範囲だけが分かるときは、Python の `engine.recognize(image, roi=(120, 80, 360, 180))` や Rust の `engine.recognize_in(&image, roi, &options)` で、その中の行を検出して読めます。画像と重なる部分を切り出したときと同じ方式で検出し、行とルビの枠は入力画像の座標で返します。結果の幅と高さも入力画像のものです。重なる画素がない場合はエラーになります。

行の位置が分かっているとき (字幕の領域、UI のラベル、ほかの検出の結果) は、行を検出せずに読めます。`miwake recognize page.png --regions regions.json` は一覧の領域を 1 つずつ 1 行として読み、`miwake recognize line.png --line` は画像の全体を 1 行として読みます (縦書きは `--line=vertical`)。出力には、渡した順に、領域ごとの 1 行が入ります。Rust では `engine.recognize_lines(&image, &regions, &options)` と `engine.recognize_line(&image, direction, &options)`、Python では `engine.recognize_lines(image, regions)` と `engine.recognize_line(image)` を使います。

横書きのラベルで上下の余白が広く、字が小さくなりすぎるときは、`--line` または `--regions` に `--trim-line-margins` を加えてください。上下の背景がほぼ一様な行だけ余白を少し詰めて読みます。出力の矩形は変わりません。Rust では `engine.with_trimmed_line_margins()` で有効にできます。

## 行検出とモデルの選択

2 つのモデルは MWK v2.0 形式です。PP-OCRv6 small（`miwake-det-db-small.mwk`）が行を検出し、漢字の分類層を追加学習した PP-OCRv6 medium（`miwake-ocr-ja.mwk`）が各行を読みます。23 画面の 605 行で正解の行位置を指定し、文字幅をそろえて空白を除くと、文字誤り率は追加学習前の 1.56% から 1.50% に下がりました。[評価条件と結果](model-format-design.ja.md#pp-ocrv6-medium-の追加学習)・[モデル形式](model-format.ja.md)

CLI の既定の動作と `--model-dir`、Rust の `Engine::load_default()` と `Engine::open_dir()`、Python の `OcrEngine()` は、モデルのディレクトリにある `miwake-ocr-default.txt` を参照します。

| 条件 | 行の検出方法 |
|---|---|
| 既定の設定があるページ | PP-OCRv6 small。入力の倍率は 1 |
| 短辺が 64 px 以下、または長辺が 96 px 以下 | 射影と連結成分 |
| 設定ファイルがない場合 | 検出モデルのファイルがあっても射影と連結成分 |
| `--no-detector` または Python の `OcrEngine(detector=False)` | ページ全体にも射影と連結成分を使う |

設定ファイルで指定したモデルが見つからない場合や、ファイルが壊れている場合はエラーになります。別のモデルに切り替わることはありません。

検出モデルを指定するときは `--detector=FILE` または `OcrEngine(detector=path)` を使います。モデルに渡す画像は、元の解像度を 32 の倍数に丸め、最大 1920×1088 に収めます。小さい文字を読む場合は `--detector-scale 1.5` で拡大できます。`--format json` の出力では、`models` に読み込んだモデル、`pages[0].detection` に実際の検出方法と倍率が入ります。

## ルビと行の端の扱い

`miwake recognize page.png --ruby --format json` で、各行のルビの座標を取得できます。学習済みモデルは背景と明暗が逆のパネル内でも、ルビを本文に対応付けます。縦書きの列と行末の句読点に別々の枠が付いた場合、輪郭と読みが一致すれば句読点を列にまとめ、判別できない印は独立した行に残します。横書きの行の先頭や行末の「一」「ー」が検出の枠から外れた場合は、棒まで延ばした枠でも読み、延ばした先が横棒の字と読めて、ほかの読みが変わらないときだけ、延ばした枠を使います。その横棒だけに別の枠が付いた場合も同じように読みます。延ばした枠を使うときで、棒の枠だけを読んだ結果が 1 字以下なら、棒の枠の行を返しません。そうでなければ、延ばす前の行と、棒の枠の行の両方を返します。語の中の「ー」の所で枠が切れた場合 (「リーダー」が「リ」と「ダ」の枠になる、「サーバー」が「サ」の枠だけになる) は、横棒の先の字にも検出の反応があれば、1 つの行にまとめて読みます。

## 射影と連結成分による検出

射影と連結成分を使う場合、横書きの行のうち、高さが 8 px 以上で、インクの外接矩形の幅が高さの 1.5 倍を超える行は、枠の上下に、インクのない走査線を同じ数ずつ含めます。片側の上限は通常、広げる前の枠の高さの 1/8 を切り上げた数です。

二値化した字の画が枠の上下端に届く場合は、高さ 6〜7 px でも字形があれば上下に 1 px まで含めます。高さ 10〜12 px で字形が 2 つ以上あり、インクが外接矩形の半分以上を占める場合は、上下に 4 px まで含めます。

字が 1 つの行とみなす行 (インクの幅が高さの 1.5 倍まで)、上下のどちらかにインクのない走査線がない行、ページと明暗が逆の面の帯、専用の入力画像を持つ行 (色面から取り出したラベルなど) は広げません。字のインクぎりぎりの枠は、小さい字を形の近い字に読み違えやすいためです。

この方法では、本文から離れた長い実線の罫を読み飛ばします。横長の画像でも縦罫に沿った縦書きを判別できます。枠内の複数列は、罫線が文字から離れていれば右から左へ順に返します。縦書きのページに明暗が逆の面がある場合も、面の中の本文を列ごとに読めます。暗いページに幅の広い明るい面があるときは、その面の上にある明るい文字の行も探します。

行の上 (縦書きは列の右) の小さい行をルビとして外すのは、行に、その小さい行のかからない字があるとき、行が長いとき、小さい行のインクが字の形をしているとき (仮名の並ぶルビ、値の上の小さい見出し) だけです。

上下に分かれる字だけの画像 (1 字の「岩」、2 字の「草花」) では、字の上の部分が小さい行になるので、ルビにせず、行に含めます。このため、短い行の全部の字にかかるルビのうち、字が触れ合うほど小さいものと、2 字以上の本文の上の 1 字だけのものは、ルビを分けず、`--ruby` でもルビの座標を返しません。

一様に暗い背景に明るい字がある JPEG は、圧縮で字の周りに浅い暗いにじみが出た場合も、明暗を反転して読めます。

## 検出方法別の処理時間

参考に、旧版の miwake 26.12.105 で認識モデルを PP-OCRv6 small に固定し、画面 23 枚で検出方法を比較した結果を示します（Ryzen 7 5700X、4 スレッド）。この表の時間には CLI の起動とモデルの読み込みを含みます。

| 検出方法 | 1 枚あたりの時間の中央値 | 最大ワーキングセット |
|---|---|---|
| 射影と連結成分 | 0.26 秒 | 97 MiB |
| PP-OCRv6 small | 0.79 秒 | 259 MiB |
