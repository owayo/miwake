# Python

Python のパッケージ `miwake` (`import miwake as mw`) は、Rust のライブラリを
[PyO3](https://pyo3.rs) で包んだもの。操作の名前、引数、既定値は Rust と Pipeline の JSON と同じで、
[操作のリファレンス](reference/operations.ja.md) にある。[English](python.md)

CPython 3.11 以降は、同じ `abi3` ビルドを使える。実行時に必須の依存はなく、NumPy と Pillow は各ライブラリのオブジェクトを渡したときだけ使う。

パッケージには型スタブ (`.pyi`) と docstring を同梱し、型情報があることを `py.typed` で示す。

```bash
python -m pip install miwake
```

ソースからビルドする場合は、Rust を用意し、リポジトリのルートで `python -m pip install ./bindings/python` を実行します。

## 使い方

```python
import miwake as mw

screen = mw.open("screen.png")
icon = mw.open("icon.png")

hit = screen.find(icon, threshold=0.9)          # Match または None
if hit:
    print(hit.x, hit.y, hit.score)

for m in screen.find_all(icon, threshold=0.9, limit=20):
    print(m.rect, m.score)

# 複数のテンプレートをまとめて探す
matcher = mw.Matcher(
    [mw.Template(mw.open("ok.png"), name="ok"),
     mw.Template(mw.open("cancel.png"), name="cancel")],
    metric="auto",
)
for frame in frames:                             # numpy.ndarray (H, W, 4)、BGRA
    for m in matcher.find_all(frame, threshold=0.9, layout="bgra"):
        print(m.template, m.x, m.y)

# 加工
out = (screen.crop(x=100, y=80, width=640, height=360)
             .gray()
             .levels(black=0.05, white=0.95, gamma=1.2)
             .resize(width=320))
out.save("out.png")
```

既定の `auto` は、有効画素が256個以下のテンプレートやコントラストのごく低いテンプレートでは、全画素・全チャネルの最大色差を使います。既定しきい値は0.95で、8ビット画像では各チャネルの差を12まで許容します。最大色差が同じ位置が複数あるときは、差の二乗の平均が小さい位置を選びます。それ以外ではゼロ平均正規化相互相関を使い、既定しきい値は0.8です。`metric="zncc"` で相関を明示できます。

`metric="pixel_rms"` は、最大色差と、色差の二乗平均平方根 (RMS) の 3 倍の、小さいほうでスコアを決めます。既定しきい値は同じ 0.95 です。8 ビット画像では、各チャネルの差が 12 以内の位置に加えて、差の RMS が 4.25 以内の位置も一致になります。画面の描き直しで輪郭の数画素だけが少し動いた、というように、少数の画素だけが許容差を超える位置も見つけたいときに指定します。図柄や数字が違う位置は、差の大きい画素がまとまるので一致になりません。`auto` はこの指標を選びません。

### 小さいテンプレートの照合例

実画面 336 枚（175 組）から取った 96×96 の RGB 領域で、1、2、4、8、16 px 角のテンプレートを探しました。表は条件ごとの正解件数です。OpenCV 4.14.0 と 5.1.0 はどの条件でも正解件数が同じでした。

| 条件 | 件数 | miwake 26.12.128 `auto` | OpenCV 正規化相関 | OpenCV 二乗差 |
|---|---:|---:|---:|---:|
| 同一画像で位置が一意 | 2,803 | 2,803 | 2,613 | 2,803 |
| 同一画像で同じ絵柄が複数（いずれも正解） | 2,377 | 2,377 | 986 | 2,377 |
| 別フレームで絵柄が同一 | 306 | 306 | 284 | 306 |
| 別フレームで絵柄が変化 | 122 | 101 | 96 | 101 |
| 明るさを変えた領域で「該当なし」と判定 | 802 | 802 | 0 | 768 |

別フレームの正解位置はテンプレートの外側の画素で一意に特定しました。「該当なし」の試験では各色の値を 50 増減し、全画素の全チャネルで差が 12 以下になる候補がないことを確認しました。

miwake の `auto` は最大色差が 12 以下、OpenCV の `TM_CCOEFF_NORMED` は相関が 0.8 以上、`TM_SQDIFF` は全画素・全チャネルで計算した RMS 色差が 12.75 以下なら一致としました。[各版の探索時間](benchmarks.ja.md#小さなテンプレートの照合精度と速度)・[スコアマップを含む以前の計測](https://github.com/owayo/miwake/blob/v26.12.112/docs/python.ja.md#小さいテンプレートの照合例)

## 画像と操作

`mw.Image` は不変で、どの操作も新しい画像を返す。複製は画素を共有する (`crop` はコピーせずに
ビューを返す)。作るのは `mw.open(path)`、`mw.decode(bytes)`、`mw.Image.from_buffer(data)`、
`mw.Image.from_pil(im)`。

| メンバー | 意味 |
|---|---|
| `width`、`height`、`shape` | 大きさ。`shape` はグレーなら `(height, width)`、ほかは `(height, width, channels)` |
| `layout`、`sample_type`、`channels` | `"gray"`、`"graya"`、`"rgb"`、`"rgba"`、`"bgr"`、`"bgra"`。`"u8"`、`"u16"`、`"f32"` |
| `color_space`、`premultiplied`、`icc_profile` | 画素を変えない印 |
| `to_bytes()`、`same_pixels(other)` | 詰めて並べた画素。大きさ、形式、画素の比較 |
| `relabel(layout)`、`with_color_space(...)`、`with_premultiplied(...)`、`with_icc_profile(...)` | 同じ画素に別の印を付けた画像 |
| `save(path)`、`encode(format)` | ファイルか、その中身のバイト列に書く (PNG、JPEG、WebP、BMP) |

リファレンスで説明する各操作は、同名のメソッドとして呼び出せる。必須の引数は位置でもキーワードでも渡せる。ほかの引数はキーワード専用で、省略するとリファレンスの既定値を使う。`None` を渡した場合は null の説明に従う。null を受け付けない引数に `None` を渡すと `TypeError` になる。

`find` と `find_all` の `threshold` には 3 通りの指定方法がある。

| `threshold` | しきい値 |
|---|---|
| 省略 | 指標の既定値 (zncc なら 0.8)。既定値がなければ指定が必要 |
| `None` | しきい値なし。`find` は最良の位置を返す。`find_all` は全位置を候補にし、重なりの除去と `limit` だけで絞る |
| 数値 | `ssd`、`ssd_normed`、`sad` はスコアの上限、その他の指標は下限。例えば `metric="ssd", threshold=0` は完全一致だけを返す |

`find` と `find_all` にマスク画像を渡すと、グレーかいずれかの色チャネルが正の画素を照合する。
マスク画像のアルファは無視する。`mask="alpha"` ならテンプレートのアルファが正の画素を使い、
アルファがなければ全画素を使う。

矩形 (`roi`、`rect`) には `mw.Rect` か `(x, y, width, height)` のタプルを、`deadline` には秒数か `datetime.timedelta` を渡す。

操作は実行の間 GIL を離すので、複数のスレッドで同時に画像を処理できる。メインスレッドの
テンプレートマッチングと文字認識は Ctrl-C (`KeyboardInterrupt`) で中断できる。
短い `find` と `find_all` は探索の直前と直後に、長い探索は途中でもシグナルを確認する。
ほかのスレッドが長い計算をしている間も、テンプレートマッチングは順番を待たずに始まり、`deadline` は
呼び出した時点から数える。使えるスレッドが少ない間は、そのぶん時間がかかる。

### 画面の色を判定する

`color_at` は色を大文字の `#RRGGBB` で返す。矩形を指定すると、画像と重なる画素の
RGB を平均し、チャネルごとに小数部を切り捨てる。アルファは平均から除く。重なりがなければ
空文字を返す。`color_name_at` は平均色に最も近い色名を RGB 距離で選ぶ。

```python
screen = mw.open("screen.png")
rgb = screen.color_at(20, 30, width=3, height=3)
label = screen.color_name_at(20, 30)
coarse = screen.color_at(20, 30, levels=4)  # 各チャネルは 0、85、170、255
state = screen.color_name_at(20, 30, palette={"消灯": (64, 64, 64), "点灯": (0, 200, 80)})
```

旧版の `get_pixel_color` と `get_pixel_color_label` も、それぞれ `color_at` と `color_name_at` の別名として使えます。

既定は各チャネル256階調で、色名は次の19色。同距離なら先にある色を選ぶ。
white、olive、yellow、fuchsia、silver、aqua、lime、red、gray、blue、green、purple、
black、navy、teal、maroon、orange、lightcoral、limegreen。
`levels` に2〜256を指定すると、矩形の平均をその階調数に丸めてから比較する。
`palette` を渡すと、指定した色名と RGB が候補になり、辞書の挿入順が同距離時の優先順になる。

`screen.color_run_length(20, 30, 100, "lime")` は、右方向に最大100画素を調べ、先頭から
lime が続いた画素数を返す。最初の gray の手前まで数えるときは
`screen.color_run_length(20, 30, 100, "gray", invert=True)` とする。
どちらも `levels` と `palette` を指定できる。
Pillow 画像なら `from miwake.pil import color_run_length` として
`color_run_length(im, 20, 30, 100, "lime")` と呼べる。画面全体をコピーせず、必要な行だけを読む。

点在する赤い画素を数えるには、次のように矩形と RGB の上下限を指定する。

```python
count = screen.count_color((10, 20, 5, 5), lower=(220, 0, 0), upper=(255, 60, 60))
```

各画素を `color_at` と同じ非乗算の 8 bit RGB に変換し、3 成分とも下限以上かつ上限以下なら
1 個と数える。矩形は `Rect` または `(x, y, 幅, 高さ)` で、負の座標も組で渡せる。
画像と重なる画素がなければ 0 を返す。Pillow の `miwake.pil.count_color(im, rect, lower, upper)`
は画像と重なる部分だけを切り出して変換する。

## テンプレートマッチング

| 呼び出し | 返すもの |
|---|---|
| `img.find(template, ...)` | 最良の `Match`。しきい値に届く位置が無ければ `None` |
| `img.find_all(template, ...)` | 重なりを除いた全件、良い順 |
| `img.score_map(template, ...)` | 全位置のスコアを f32 のグレーの画像で |
| `mw.Template(image, name=None, mask="alpha")` | Matcher に渡すテンプレート |
| `mw.Matcher(templates, metric="auto", tolerance=0.0)` | 複数のテンプレートをまとめて探す (`find`、`find_all`) |

`Match` は `x`、`y`、`width`、`height`、`score`、`rect`、`center`、`template` (テンプレートの名前。
名前が無ければ番号)、`index` を持つ。`Match` を自分で作るときは、`template` を名前か番号で渡す。
番号はそのまま `index` でもあるので、一緒に渡す `index` は同じ番号にする (違えば
`InvalidArgumentError`)。`Matcher.find` と `Matcher.find_all` は、画像の代わりに
NumPy の配列 (や任意のバッファ) も受け取る。OpenCV のフレームには `layout="bgr"`
か `layout="bgra"` を付ける。

テンプレートが大きいとき、`auto` は通常 `zncc` を選ぶ。
相関の指標 (`zncc` など) で 8 ビットの画像を探すとき、`find` と `find_all` は
スコアの上限が低い位置を先に捨てられる。対象はテンプレートがカラーで約 21 万画素 (463×463)、
グレーで約 37 万画素 (610×610) まで。透過やマスクのあるテンプレートでは 65,536 画素 (256×256) まで。

これより大きいテンプレートと 16 ビットの画像では、すべての位置を計算する。8 ビットの画像では、
捨てられる位置が少ないときや `score_map` で全位置の値を求めるときに、高速フーリエ変換 (FFT) で
多くの位置の積和をまとめて求めることがある。探す範囲を `roi` で絞ったり、テンプレートから
特徴のある部分だけを切り出したりすると計算量を減らせる。

クリック用の整数座標は `hit.center_pixel` で取得できる。値は
`(hit.x + hit.width // 2, hit.y + hit.height // 2)`。検索時に `roi` を指定した場合も、
元画像の左上を原点とした座標が返る。

照合位置を示すには、RGB 画像に次のように円を描く。

```python
hit = screen.find(template, threshold=0.95)
if hit is not None:
    marked = screen.draw_circle(hit.center_pixel, 12, (1.0, 0.0, 0.0), thickness=3)
    marked.save("marked.png")
```

元の画像は変わらない。例では中心からの距離が 9 画素より大きく 12 画素以下の部分だけが赤くなる。
半径と線幅は正の整数で、線幅の既定値は 1。線幅が半径以上なら円を塗りつぶす。
色と画素の置き換え方は `draw_rect` と同じ。画像端では中心を動かさず、はみ出した部分だけを切り落とす。

## 文字認識

wheel に OCR モデルは含まれていません。次のコマンドを同じ Python 環境で一度実行すると、パッケージの版に合うモデルをダウンロードし、`OcrEngine()` が読み込む場所に配置します。

```bash
python -m miwake models install
```

配置先を変えるには、インストール時と Python の実行時に `MIWAKE_MODEL_DIR` を設定します。インストール時だけ `--model-dir DIR` で指定することもできます。[手動での配置と既定のパス](ocr.ja.md#ocr-モデルのダウンロードと配置)

| 操作 | CLI | Python | Rust |
|---|---|---|---|
| 検出範囲 | `--roi X,Y,幅,高さ` | `recognize(roi=...)` | `Engine::recognize_in` |
| 読む字の制限 | `--allowed-chars TEXT` | `allowed_chars` | `Options::allowed_chars` |
| モデルの場所 | `--model-dir DIR` | `OcrEngine(model_dir=...)` | `Engine::open_dir` |
| 指定した横書きの行の上下の余白を減らす | `--trim-line-margins` | `OcrEngine(trim_line_margins=True)` | `Engine::with_trimmed_line_margins` |
| 補正辞書 | 非対応 | 非対応 | `Engine::with_dictionary` |

`mw.OcrEngine(model_dir="models")` はこのエンジンだけに使うディレクトリを指定する。ファイルを渡す `model` とは併用できない。`trim_line_margins=True` をエンジンに指定すると、`recognize_lines` と `recognize_line` に渡した横書きの行の上下に広い均一な余白があるときに少し減らす。返す矩形は変わらない。

モデルは一度読み込み、複数の画像で使い回せる。`OcrEngine()` は `MIWAKE_MODEL_DIR`、省略時は OS のユーザーデータディレクトリ下の `miwake/models` から、インストーラが置いた既定の組 (認識モデル・行の検出モデル・検出の倍率) を読む。組の設定 (`miwake-ocr-default.txt`) が無いディレクトリでは、認識モデルだけを読み、行は射影と連結成分で検出する。

```python
engine = mw.OcrEngine()
page = engine.recognize(mw.open("page.png"))
for line in page.lines:
    print(line.text, line.bbox, line.confidence)
print(page.detection, engine.model_path, engine.detector_path)
```

`beam_width` (0〜100、既定 5) と `beam_threshold` (0〜1、既定 0.5) は廃止予定。通常の読みの確信度がしきい値を下回った行だけ、指定した幅でビーム探索を行う。幅を 0 か 1 にしたとき、`charset="jis"` または `allowed_chars` を指定したときは探索しない。現行の配布モデルでは、幅やしきい値を上げても読みはほとんど変わらず、時間がかかる。幅が 100 を超えると `InvalidArgumentError` になる。

各行を 1 回読む既定の `mode="auto"` を使う。廃止予定の `mode="accurate"` は元の画像、画を太くした画像、細くした画像の読みで多数決を取る。[605 行での比較](https://github.com/owayo/miwake/issues/298) では所要時間が約 4 倍になり、誤った字が 33 字から 40 字に増えた。

`detector` で行の検出を選ぶ。倍率は `detector_scale` で変える (既定は組の倍率、検出モデルを指定したときは 1)。指定がなく倍率が 1 のとき、画面の一部ほどの大きさの画像 (853×480 や 1000×200 など) は 1.5 倍に広げて検出する ([条件](ocr.ja.md#行検出とモデルの選択))。検出モデルを使わない組み合わせで倍率を渡すとエラーになる。

| 指定 | 行の検出 |
|---|---|
| `OcrEngine()` | 既定の組に従う。組が無ければ射影と連結成分 |
| `OcrEngine(detector=False)` | 射影と連結成分。検出モデルは読み込まない |
| `OcrEngine(detector=True)` | モデルのディレクトリの `miwake-det-db-small.mwk` |
| `OcrEngine(detector="det.mwk")` | 指定の検出モデル |
| `OcrEngine("rec.mwk")` | 認識モデルを 1 つだけ読む。組は読まず、射影と連結成分 (`detector=True` は同じディレクトリの検出モデル) |

短い辺が 64 px 以下、または長い辺が 96 px 以下の画像は、検出モデルがあっても射影と連結成分で行を決め、文字の有無と範囲だけを検出モデルで確かめる。`page.detection` は、その画像で使った方式 (`"learned"` か `"classic"`)、`page.detector_scale` は学習済みの検出に指定した倍率。`page.effective_detector_scale` は、画像または画像内に収めた ROI を 1.5 倍に広げるか検出モデルの上限に収めた後の、各辺を 32 の倍数に丸める前の倍率。射影と連結成分を使うときや行を指定したときはどちらも `None` になる。[大きな画像や縦長の画像](ocr.ja.md#範囲や行を指定する) は領域に分けて読むと縮小を避けられる。

ダイアログ内だけを検出するには `engine.recognize(image, roi=(120, 80, 360, 180))` のように指定する。
`roi` は `Rect` または 0 以上の整数の組 `(x, y, 幅, 高さ)`。右端と下端は画像内に収め、重なりが空なら `InvalidArgumentError` になる。空白だけなら 0 行になる。
検出方法と倍率は画像に収めた範囲で決まる。ページの幅・高さと行・ルビの矩形は元の画像を基準にする。例では切り出し内の (8, 12) は (128, 92) になる。省略時と `None` では画像全体を読む。

`OcrResult` と `TextLine` は値で比較でき、`repr` でルビの矩形を含む各項目を確認できる。コピーや `pickle` での保存と復元にモデルの読み込みは要らない。

`recognize` の `page.lines` は、どれも文字を持つ。検出した枠から何も読めなかったとき (アイコンや枠線に出た枠など) は、その行を返さない。領域を渡す `recognize_lines` は、下のとおり、領域ごとに 1 行を返す。

`recognize`、`recognize_lines`、`recognize_line` は `charset` で復号の候補を選べる。
既定の `"ja"` は日本語の漢字 (JIS X 0213 と Windows の拡張)、仮名、英字、数字、記号、空白を残す。
ギリシャ文字は、単位や記号に使い、英字と見分けの付くもの (α β γ δ θ λ μ π σ φ ω Γ Δ Θ Λ Π Σ Φ Ω) だけを残す。
人名などで文字表にない漢字を読むときは `charset="full"` でモデルの全候補を使う。
従来の `"jis"` は別の文字表を使い、空白や一部の記号を候補から外す。ビーム探索も行わない。

`"ja"` は、常用漢字表が新字体に添えている旧字体の一部 (「戰」「步」「學」など 95 字) も候補から外す。小さい字の「戦」を「戰」と読まないようにするため。
外すのは、新字体の画像と取り違えやすい旧字体と、外しても新字体として読める旧字体。新字体と形が大きく違う旧字体 (「龍」「澤」「國」など) は、`"ja"` でも候補に残す。
外した旧字体 ([一覧](../crates/miwake-ocr/src/ja_old_forms.txt)) で書かれた字は、新字体として読めることが多いが、別の字になったり、欠けたりすることがある。旧字体も候補に残すには `charset="full"` を使う。`"jis"` は旧字体を外さない。

数字やカウンターには `engine.recognize(image, allowed_chars="0123456789/")` を使う。
指定した文字のうち `charset` に含まれるものと CTC の blank だけを復号候補に残し、自動の空白挿入と小書きの仮名の補正を省く。
指定から外した区切り記号 (`,`、`.`、`:`、`/`、全角も含む) は飛ばす。数字だけを指定すると `1,000` は `1000`、`2/2` は `22` になる。
区切りを残すときは、その記号も指定する。ほかの字は、形の近い指定の字として読むことがある (数字だけを指定したときの `o` を `0`)。
見た目で見分けの付かない記号は、どの符号位置で指定してもよい (「・」と「·」、「〜」と「～」、「−」と「-」、「µ」と「μ」)。「–」「—」「ー」は別の字として扱う。読みは、指定とは別の符号位置で返ることがある (「・」を指定して読んだ `10・20` は `10·20`)。
文字の幅の統一 (英数字と記号は半角、カタカナは全角) は、このときも行う。
`"ja"` が外す旧字体は、`allowed_chars` に書いても候補にならない。旧字体も候補にするときは `engine.recognize(image, charset="full", allowed_chars="挑戦戰")` のように `charset="full"` と合わせる。

### 領域を渡して読む

行の位置が分かっているとき (字幕の領域、UI のラベル、ほかの検出の結果) は、`recognize_lines` に領域を渡す。行を検出せずに、1 つの領域を 1 行として読む。

```python
regions = [
    mw.LineRegion((40, 600, 1200, 48)),
    mw.LineRegion(mw.Rect(1180, 80, 40, 400), direction="vertical"),
]
page = engine.recognize_lines(mw.open("page.png"), regions)
for region, line in zip(regions, page.lines):
    print(region.rect, repr(line.text))

# 1 行を切り出した画像は、全体を 1 行として読む
line = engine.recognize_line(mw.open("line.png"))
print(line.text, line.confidence)
```

- `page.lines` は、領域と同じ順に 1 つずつ。何も読めなかった領域の行は `text` が空になる。`page.detection` は `"given"`。
- `LineRegion(rect, direction="horizontal")` の `rect` は `Rect` か `(x, y, width, height)`。向きを省くと横書き。読んだ行を読み直すなら `mw.LineRegion(line.bbox, direction=line.direction)`。
- 矩形は渡したまま切り出す。字が 2 つ以上並ぶ横書きの領域は、字の上下に、行の高さの 1/8 ほどの地を含めるとよい (字のインクぎりぎりの矩形は、小さい字を形の近い字に読み違えやすい。`recognize` が返す行の矩形は、検出のときに含めた余白も含む)。縦書きの領域は、検出した縦書きの行と同じに整える (縦書き用の字形の句読点とかぎかっこを認識用の字形に直し、列の左右に地の色の余白を足す。矩形の外の画素は写さない) ので、矩形は字のインクぎりぎりでよい。空の矩形と、画像の外に出る矩形は `InvalidArgumentError` (`regions[2] ...` のように、何番目かを添える)。
- 読み方は `recognize` と同じで、`mode`・`charset`・`beam_width`・`beam_threshold`・`allowed_chars` が効く。ルビは分けず (`ruby_separation` は無い)、1 文字の仮名を位置から小書きに直すこともしない。
- `recognize_line(image, direction="horizontal")` は、画像の全体を 1 つの領域として渡すのと同じで、`TextLine` を返す。`recognize` は、1 行を切り出した画像の中でも行を探すので、縁の枠線や隣の行の端を行として読むことがある。

## Pipeline

```python
recipe = mw.Pipeline().gray().resize(width=320)
text = recipe.to_json()                  # JSON の版 1。既定値も書き、None は省く
out = mw.Pipeline.from_json(text).run(img)
```

`Pipeline` のメソッドは `Image` のメソッドと同じ引数を受け、新しい Pipeline を返す。操作を足す
ときに、名前、型、操作を作るときの検査 (大きさを指定しない resize など) を確かめ、それ以外の値
(`posterize` の段数など) は実行のときに確かめる。`from_json` も同じことを同じ時点で確かめ、版が
1 でなければ `UnsupportedFormatError` を送出する。`to_json` は、JSON に書けない NaN と無限大で
`InvalidArgumentError` を送出する。`mw.Pipeline.JSON_SCHEMA_V1` が JSON Schema。

## NumPy とほかのバッファ

`np.asarray(img)` は、コピーせずに画素を見せる読み取り専用の配列になる。書き込みたいときは
`np.array(img)` でコピーする。入力は buffer protocol を持つオブジェクト (`bytes`、`bytearray`、
`memoryview`、`numpy.ndarray` など) で、要素はこのマシンのバイト順の uint8 / uint16 / float32、
形は (H, W) か (H, W, C)。

画像の取り込み・照合・デコードでは、処理を始める前に書き換え可能な入力をコピーする。

| 入力 | `Image.from_buffer` (持ち続ける) | `Matcher.find_all` など (1 回の呼び出し) |
|---|---|---|
| `bytes`、`bytes` の上の読み取り専用の `memoryview`、`mw.Image` | 共有 (コピーなし) | コピーなし |
| `bytearray`、書き込める `memoryview` | コピー | コピー |
| `numpy.ndarray` (読み取り専用のものも) | コピー | コピー |

`Matcher.find` と `Matcher.find_all` に `roi` を指定すると、コピーが必要な入力では
その範囲だけを取り込む。結果の座標は元の画像の左上を基準にする。

- `copy=True` は常にコピーする。`copy=False` はコピーしない。後から書き換えられうる入力や、
  並びの詰め直しが要る入力では `InvalidArgumentError` になる。読み取り専用の NumPy の配列も、
  書き込める別のビューから書き換えられることがあるので、コピーする。
- 別スレッドから配列や外部メモリに書き込む場合は、入力をコピーする間、呼び出し側で書き込みを同期する。
- 負のストライドの配列、転置した配列など、詰まっていない配列はコピーして受け取る。
- 1 次元の生の画素列は `layout`、`width`、`height` が要り、`stride` (行の間のバイト数) と
  `sample_type` も受ける。
- ほかの次元の数のバッファ (0 次元、4 次元以上) は `InvalidArgumentError`、buffer protocol を
  持たない値は `TypeError` になる。
- `decode` と `icc_profile` は、C の順に連続なバッファなら、次元の数によらず (0 次元も) メモリの
  順のバイト列として読む。

## Pillow

`mw.Image.from_pil(im)` と `img.to_pil()` は、画素を変えずに行き来する。モード `L`、`LA`、`RGB`、
`RGBA` (`La` と `RGBa` はアルファを掛けた色)、`I;16`、`F` はそのまま対応し、`1`、`P`、`PA`、
`RGBX` は先に広げる。ほかのモードは `UnsupportedFormatError`。BGR の画像は Pillow 向けに RGB に
並べ替える。ICC プロファイルは保つ。
PNG の `tRNS` などで透明色が指定されていれば、`from_pil` は `1` と `L` をアルファ付きの
グレーに、`RGB` と `P` を RGBA に広げる。すでにアルファがあればそちらを使う。

## OpenCV との互換

`miwake.compat` に、`cv2.matchTemplate` と `cv2.minMaxLoc` と同じ引数で同じ結果を返す関数がある
(NumPy が要る)。

```python
from miwake import compat as cv2

result = cv2.matchTemplate(frame, icon, cv2.TM_CCOEFF_NORMED)
_, score, _, (x, y) = cv2.minMaxLoc(result)
```

`match_template` と `min_max_loc` の名前でも同じ関数を呼べる。

`result` を省略すると、`matchTemplate` はスコアの格納領域を直接参照する書き込み可能な
`float32` 配列を返す。配列の `OWNDATA` は偽で、ビューが残っている間も領域は有効である。
入力や別の呼び出しの結果とは共有しない。`result` を指定すると、計算後にその配列に書き込む。

`Image` と 3 チャネルの配列を組み合わせると、配列を `Image` と同じ並びで読む。
例えば OpenCV の BGR フレームと使うテンプレートは `layout="bgr"` で取り込む。
配列どうしは並びをそろえて渡す。`Image` どうしは各画像の並びを使って色を比べる。

2 チャネルと 4 チャネルの入力は `UnsupportedFormatError` になる。miwake はアルファを色のチャネル
として照合しないので、先に落とす。マスクは 0 と 0 以外 (uint8) か、0 と 1 (float32) で、重みは
受けない。値が 1 種類だけのテンプレートを `TM_CCOEFF_NORMED` で探すと、スコアが定まらないので
`InvalidArgumentError` になる (マスクを省略した OpenCV は全位置で 1 を返す)。

`TM_SQDIFF_NORMED` はマスクを省くとスコアの上限が 1.0 になる。マスクを渡した場合は
全画素を選んでも 1.0 を超えることがある。通常の `Image.score_map` で
`metric="ssd_normed"` を使うときは、マスクの有無にかかわらずこの上限はない。

## 例外

miwake のエラーは、どれも `mw.Error` のサブクラスで、種類ごとに 1 つのクラスがある。組み込みの
例外を捕まえるコードがそのまま動くよう、対応する組み込みの例外も継承する。型の誤った引数は、
組み込みの `TypeError` になる。整数の引数は `int` と NumPy の整数 (`__index__` を持つ値) を受け、
`bool` は受けない。範囲の外の整数は、どんな大きさでも `InvalidArgumentError` になる。数の引数は
`int`、`float`、NumPy の数を受け、`bool` は受けない。表せないほど大きな数も
`InvalidArgumentError` になる。

| クラス | 継承する組み込みの例外 | 起きるとき |
|---|---|---|
| `InvalidArgumentError` | `ValueError` | 値が範囲の外か、画像に合わない |
| `UnsupportedFormatError` | `ValueError` | ファイルの形式や、画素の形式の組み合わせに対応していない |
| `DecodeError` | `ValueError` | 画像のファイルが壊れている |
| `EncodeError` | `ValueError` | 指定の形式で書けない |
| `LimitExceededError` | `ValueError` | 画像が画素数の上限より大きい |
| `IoError` | `OSError` | ファイルを読み書きできない (`errno` が入る) |
| `IoError.FileNotFoundError` など | `FileNotFoundError` など | ファイルが無い、アクセスが拒まれた、など |
| `TimeLimitError` | `TimeoutError` | 探索の `deadline` を過ぎた |
| `CancelledError` | | 操作が中断された |
| `InternalError` | `RuntimeError` | miwake の不具合 (Rust のパニックを含む) |

## 開発

操作のメソッド (`bindings/python/src/generated/ops.rs`) と型スタブ
(`bindings/python/python/miwake/_miwake.pyi`) は、`cargo xtask codegen` が操作の宣言から生成する。
手で書き換えない。型スタブのうち、手で書くクラス (`Image` の属性、`Rect`、`Match` など) の宣言は、
ひな形の `xtask/src/codegen/python_stub.pyi` に書き、docstring を `bindings/python/src/` の doc
コメントと同じにする。試験は共有の [適合試験](../conformance/README.md) を回し、スタブと拡張の
食い違いも確かめる。

[mise](https://mise.jdx.dev) を使う場合 (Python、uv、maturin、mypy の版は `mise.toml` で固定している):

```bash
cd bindings/python
mise exec -- uv sync                       # 試験の依存を .venv に入れる
mise exec -- maturin develop --uv          # 拡張をビルドして .venv に入れる
mise exec -- uv run --no-sync pytest
mise exec -- mypy --strict --python-executable .venv/bin/python typechecks/numeric_inputs.py
```

Windows では `.venv/bin/python` を `.venv/Scripts/python.exe` に置き換える。型検査では NumPy の数値を受ける例、不正な引数を拒む例、戻り値の型を確かめる。
