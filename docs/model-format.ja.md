# `.mwk` モデル形式

`.mwk` は、miwake が動かすニューラルネットのモデルのファイル形式。1 つのファイルに、計算のグラフ、重み、入力の作り方と出力の読み方、自己検査の記録 (golden)、モデルの出自を入れる。読み込みと実行は `crates/miwake-nn`、ONNX からの変換は `tools/model-convert` が行う。配布・変換の既定は v2.0。エンジンは同じリリースの v2 モデルを使用する。[English](model-format.md)

## 目次

- [ファイルの配置](#ファイルの配置)
- [版](#版)
- [メタデータ](#メタデータ)
- [演算](#演算)
- [上限](#上限)
- [文字認識のモデル](#文字認識のモデル)
- [golden](#golden)
- [出自](#出自)
- [Rust から使う](#rust-から使う)
- [ONNX からの変換](#onnx-からの変換)

## ファイルの配置

### v2

認識用の PP-OCRv6 medium（`miwake-ocr-ja.mwk`）と行検出用の PP-OCRv6 small（`miwake-det-db-small.mwk`）を1つずつ、この形式で配布する。`OCR-DEFAULT-SET-<バージョン>.txt` に既定の組 (認識モデル・行の検出モデル・検出の倍率) を記録する。インストーラは、組をモデルのディレクトリの `miwake-ocr-default.txt` に置く。エンジンを更新してからモデルを配置する。64バイトのヘッダーに続けて40バイトのディレクトリエントリを並べ、各セクションを64バイト境界に置く。GRAPH、TENSORS、WEIGHTS は必須で、WEIGHTS は最後に置く。OCR、GOLDEN、PROVENANCE はそれぞれ独立した JSON セクションで、以下のメタデータと同じ型を使う。テンソルのオフセットは WEIGHTS の先頭が基準。ヘッダー、ディレクトリ、各セクションを個別の CRC-32 で検証する。フィールドの配置と制限は[英語の仕様](model-format.md#version-2)、比較条件と実測値は[設計記録](model-format-design.ja.md)を参照。

## 版

- **major** は、古い読み手が正しく読めない変更で上げる。読み手は自分の major だけを読む (このクレートは 2)。
- **minor** は、古い読み手が無視してよいものを足すときに上げる。読み手は自分の major のどの minor も読む。minor で足すものは、知らないキーを無視する場所 (メタデータの最上位と `provenance`) にだけ置く。
- **`required_features`** は、ファイルを使うために読み手が実装していなければならない機能の一覧。読み手は、実装していない機能があるファイルを、メタデータのほかの検査より先に拒む (`UnsupportedFormat`)。`gelu`、`hard_sigmoid`、`global_avg_pool2d`、`relu`、`resize_nearest2d` を使うモデルは、その演算と同じ名前を列挙する。検出モデルは `ocr.detection.db` も指定する。基本の演算だけのモデルは `[]` でよい。

## メタデータ

メタデータは JSON のオブジェクト。JSON の各セクションは BOM のない UTF-8 で、RFC 8259 のとおりに書く (コメント、末尾のカンマ、エスケープしない制御文字は書けない)。入れ子は 127 段まで。

数は、-2^63 〜 2^64 - 1 の整数なら整数として、それ以外は、書かれた 10 進の数に最も近い `f64` として読む (`f32` の項目は、その `f64` を最も近い `f32` に丸める)。`-0` は `f64` の -0.0 なので、整数ではない。`f64` の範囲を出る数と、対にならないサロゲートの `\u` エスケープは、無視するキーの中にあってもファイルの誤りになる。

重複したキーは、どの階層でも拒む。キーはエスケープを解いてから比べる。

この文書のキーは、省略可と書いたもの以外すべて必須。既定値はない。

知らないキーは、最上位と `provenance` の中 (情報だけの節) では無視する。それ以外の場所では `UnsupportedFormat` にして、意味を変えるキーを古い読み手が読み飛ばさないようにする。知らない名前 (種類、型、演算、活性化、色の変換、縮尺の規則、出力の値) も `UnsupportedFormat`。検出モデルの `detection.color`、`detection.normalize`、`detection.resize`、`detection.output` に知らない文字列を指定した場合も同じ。型が違う場合は `Decode`。

`f32` の値を表す数は、最も近い `f32` に丸めて読み、有限でなければならない。JSON には NaN も無限大もない。

ID は `symbols`、`values`、`tensors`、`classes` の 0 始まりの番号。個数と大きさは 0 以上の整数。

ほかの食い違いは `Decode`。

最上位のキー:

| キー | 型 | 意味 |
|---|---|---|
| `required_features` | 文字列の配列 | 使用する拡張演算の名前 |
| `kind` | 文字列 | 行の文字認識は `"ocr.recognition.ctc"`、ページの行検出は `"ocr.detection.db"` |
| `symbols` | 配列 | 入力の幅のように、実行するまで決まらない大きさ |
| `values` | 配列 | グラフの値 (活性値) |
| `tensors` | 配列 | payload に入れた定数のテンソル |
| `nodes` | 配列 | 演算。実行する順に並べる |
| `inputs` | 値の ID 1 つの配列 | グラフの入力 |
| `outputs` | 値の ID 1 つの配列 | グラフの出力 |
| `recognition` | オブジェクト | 入力の作り方と出力の読み方。`ocr.recognition.ctc` では必須 |
| `detection` | オブジェクト | `ocr.detection.db` の BGR 入力と確率マップの仕様 |
| `golden` | オブジェクト | 自己検査の記録 |
| `provenance` | オブジェクト | モデルの出自 |

### 記号

```json
{"name": "W", "min": 8, "max": 2048, "multiple_of": 8}
```

記号は、実行するまで決まらない大きさ。`min <= v <= max` で `multiple_of` の倍数の整数 `v` を受ける。名前は空でなく、`1 <= min <= max <= 2^20`、`1 <= multiple_of <= 2^20` で、受ける値が 1 つ以上あること。

### 次元

次元は、0 〜 2^28 の整数か、記号 1 つの式。

```json
{"sym": 0, "mul": 1, "add": 0, "div": 8}
```

これは `floor((S * mul + add) / div)` を表す。`S` は記号 `sym` の値。`mul >= 0`、`div >= 1` で、`add` は 64 bit の任意の整数。`mul` が 1、`add` が 0、`div` が 1 なら、記号そのもの (素の記号) になる。例は、基本の文字認識モデルのフレーム数 `W / 8`。

### 値

```json
{"name": "x", "shape": [1, 3, 48, {"sym": 0, "mul": 1, "add": 0, "div": 1}]}
```

値は、グラフの入力かノードの結果。形は 8 個以下の次元の配列で、名前はメッセージにだけ使う。グラフの入力の次元は定数か素の記号で、どの記号もグラフの入力に現れる。そのため、入力の形からすべての記号の値が決まる。

### テンソル

```json
{"name": "conv2d_0.w_0", "dtype": "f16", "shape": [32, 3, 3, 3], "offset": 0, "length": 1728}
```

テンソルは payload に入れた定数で、`f16` (IEEE 754 binary16) か `f32` (binary32) を、リトルエンディアンの行優先の順に並べる。`offset` は payload の先頭からの位置、`length` はバイト数 (要素の数の 2 倍か 4 倍)。形は 8 個以下の次元。

テンソルは ID 順に配置する。最初の位置は 0。以降は直前のテンソルが終わる位置を 64 の倍数に切り上げ、隙間を 0 で埋める。最後のテンソルの直後で payload が終わる。要素はすべて有限。`f16` の要素は、使う前に `f32` へ広げる (誤差は出ない)。

### ノード

```json
{"name": "Conv.0", "op": "conv2d",
 "inputs": [{"value": 0}, {"tensor": 0}, {"tensor": 1}],
 "output": 1,
 "params": {"stride": [2, 2], "pad": [1, 1, 1, 1], "groups": 1, "activation": "relu"}}
```

ノードは演算を 1 つ実行する。入力はそれぞれ `{"value": ID}` か `{"tensor": ID}` で、`output` は書き込む値の ID。`params` には演算のキーをちょうど入れる (引数のない演算は `{}`)。名前はメッセージにだけ使う。

ノードは配列の順に実行する。ノードが読むのは、グラフの入力と、前のノードが書いた値だけ。どの値も 1 回だけ書く (グラフの入力は呼び出し側が、ほかの値はどれか 1 つのノードが書く)。

グラフの出力以外の値はどれかのノードが読み、テンソルもすべて読まれ、出力は入力と違う。

`conv2d` の重みとバイアス、`layer_norm` の係数とバイアスはテンソル。

読み手は、モデルを読み込むときに、記号が取りうる値をすべて組み合わせて宣言された形を求め、[演算](#演算) の規則で推論した各ノードの出力の形と一致することを確かめる。メモリの量もすべての組で確かめる ([上限](#上限) を参照)。そのため、受け付けた入力での実行が失敗するのは、中断されたときと期限を過ぎたときだけになる。

## 演算

計算は `f32` で行う。積と和はそれぞれ丸め (積和演算 (FMA) は使わない)、和は下に書く順に取るので、結果はスレッドの数や SIMD によらない。`exp` には各プラットフォームの数学ライブラリが提供する `f32` の指数関数を使うため、環境によって最後のビットが変わりうる。2 次元の演算は NCHW の並び。

| 演算 | 入力 | `params` |
|---|---|---|
| `conv2d` | x、重み (テンソル)、バイアス (テンソル、省略可) | `stride`、`pad`、`groups`、`activation` |
| `max_pool2d`、`avg_pool2d` | x | `kernel`、`stride`、`pad` |
| `matmul` | a、b | なし |
| `layer_norm` | x、係数 (テンソル)、バイアス (テンソル) | `axis`、`epsilon` |
| `softmax` | x | `axis` |
| `reshape` | x | なし |
| `transpose` | x | `perm` |
| `concat` | 1 つ以上 | `axis` |
| `slice` | x | `axis`、`start`、`end`、`step` |
| `add`、`mul` | a、b | なし |
| `sigmoid` | x | なし |
| `gelu` | x | なし |
| `hard_sigmoid` | x | `alpha`、`beta` (有限の f32) |
| `global_avg_pool2d` | x | なし |

`conv2d` とプーリングの窓では、`kernel` と `stride` は `[縦, 横]` で 1 以上、`pad` は `[上, 左, 下, 右]`。軸ごとの出力の大きさは `(大きさ + 前の埋め草 + 後の埋め草 - kernel) / stride + 1` (切り捨て)。埋め草を足した大きさは kernel 以上でなければならない。

### `conv2d`

x は `[N, C, H, W]`、重みは `[M, C / groups, kh, kw]`、バイアスは `[M]`。`groups` は 1 か、C と M の両方に等しく重みが `[C, 1, kh, kw]` (depthwise の畳み込み)。`activation` は `"none"` か `"relu"`。出力は `[N, M, oh, ow]`。

各出力は、バイアス (無ければ 0) から始めて、`x[n][c][oy * sh + ky - top][ox * sw + kx - left] * w[m][c][ky][kx]` を `(c, ky, kx)` の順に足す。`groups` が 1 なら、埋め草の位置は 0 との積を足す。depthwise (`c = m`) では、埋め草の位置を飛ばす。2 つのやり方の違いは、厳密な 0 の符号だけ。`relu` は、`y > 0` なら `y`、それ以外 (`-0` と NaN も) は `+0` にする。

### `max_pool2d`、`avg_pool2d`

x は `[N, C, H, W]` で、`pad` はそれぞれ、その軸の kernel より小さい。出力は `[N, C, oh, ow]`。埋め草の位置は窓に含めない。最大値は負の無限大から始め、窓を `(ky, kx)` の順に見て、より大きい値のときだけ置き換える。平均は、同じ順に足した和を、入力の中にある位置の数で割る。平均が NaN になるとき (窓に NaN があるか、正と負の無限大がある) は、符号ビットが 0 で仮数部の最上位ビットだけが 1 の NaN (`0x7fc00000`) を出す。

### `global_avg_pool2d`

入力は `[N, C, H, W]` で、高さと幅はともに正。各面を +0 から行優先で f32 のまま足し、`H * W` で割る。入力の右に加えた埋め草も平均に含める。平均が NaN になるときは、`avg_pool2d` と同じ NaN (`0x7fc00000`) を出す。出力は `[N, C, 1, 1]`。

### `matmul`

a は `[..., m, k]`。b は、バッチのすべてで共通の `[k, n]` か、a と前の次元が同じ `[..., k, n]`。出力は `[..., m, n]` で、各要素は 0 に積 `a[..., i, p] * b[..., p, j]` を `p` の小さい順に足したもの。

### `layer_norm`

x を、`axis` から最後までの軸をまとめた `inner` 個 (それらの次元の積) の行ごとに正規化する。係数とバイアスはそれぞれ `inner` 個の要素で、形は問わず、行優先の順に読む。`epsilon` は正。行ごとに、平均と母分散を `f64` の Welford 法で求め (`i = 1, 2, ...` について `d = x_i - mean`、`mean += d / i`、`m2 += d * (x_i - mean)`。最後に `var = m2 / inner`)、`inv = 1 / sqrt(var + epsilon)` として `y_i = f32((x_i - mean) * inv * scale_i + bias_i)` を、すべて `f64` で計算する。

### `softmax`

ほかの軸の位置ごとに、`axis` に沿って、最大値 `mx`、`e_a = exp(x_a - mx)`、`e_a` の順の和、`y_a = e_a * (1 / 和)` を求める。

### `reshape`、`transpose`、`concat`、`slice`

値を動かすだけなので、ビット列は変わらない。

- `reshape`: 出力は、その値に宣言された形で、要素の数は同じ。
- `transpose`: `perm` は軸の並べ替え。出力の軸 `i` は入力の軸 `perm[i]`。
- `concat`: 入力は軸の数が同じで、`axis` 以外の次元も同じ。`axis` に沿って入力の順につなぐ。
- `slice`: `start` と `end` は次元 (記号によってもよい) で `0 <= start <= end <=` `axis` の大きさ、`step` は 1 以上。出力は `end` 未満の `start`、`start + step`、... の位置で、`ceil((end - start) / step)` 個。

### `add`、`mul`、`sigmoid`

`add` と `mul` は要素ごとの `a + b` と `a * b` で、NumPy の規則で形を広げる (最後の軸でそろえ、1 か、ない次元を繰り返す)。`sigmoid` は `1 / (1 + exp(-x))`。

### `gelu`、`hard_sigmoid`

どちらも入力の形を保つ。GELU は標準正規分布の累積分布関数 Φ を使う `x Φ(x)`。Rust では Φ を f64 で計算する。−6 から 6 は 1/32 刻みの最も近い点を中心に、libm で求めた係数を使って 5 次までテイラー展開する。−6 未満は `0.5 * x * erfc(-x / √2)` を直接計算し、6 より大きければ f32 に丸めた結果は入力と等しい。こうすると負の小さな結果とゼロの符号が残る。負の無限大は −0 にする。HardSigmoid は `clamp(alpha * x + beta, 0, 1)` で、積と和を別々に f32 に丸める。どちらも NaN を伝える。同じ環境なら経路やスレッド数を変えてもビット列は一致する。NaN のペイロードはプラットフォームによって変わりうる。

## 上限

| 項目 | 上限 |
|---|---|
| メタデータ | 64 MiB |
| payload | 4 GiB |
| 値とテンソルの軸の数 | 8 |
| 1 つの値の要素の数と、1 つのノードの作業領域の要素の数 | 2^28 |
| 同時に生きている要素の数 | 2^30 |
| 記号の値 | 2^20 |
| 記号の値の組の数 | 4096 |
| 組の数 × (ノードの数 + 値の数) | 2^26 |
| 窓の大きさ、ストライド、埋め草、文字認識の入力のチャネル数と高さ | 2^16 |

メモリは要素の数で、記号の値の組ごとに数える。入力が生きている状態から始めてノードを順にたどり、各ノードでの `生きている要素 + 出力 + 作業領域 + 広げる量` の最大をピークとする。ノードの後に、その出力を生きている要素に足し、そのノードが最後に読んだ値を引く。作業領域は、`groups` が 1 の `conv2d` で `k * ceil(n / 16) * 16` (`k = C * kh * kw`、`n = oh * ow`)、`matmul` では積の `k` と `n` で同じ式に、b が行列でなければバッチの数を掛けたもの、ほかの演算は 0。広げる量は、4096 要素以上の `f16` のテンソルが対象で、メモリでも `f16` のまま持ち、読むノードが動くあいだ `f32` に広げる分 (それより小さい `f16` のテンソルは読み込むときに `f32` にするので 0)。そのテンソルを読む入力の枠ごとに足す。`groups` が 1 の `conv2d` の重みは `max(K, M * min(K, 256) * ceil(P / 16))` (`M` は出力のチャネル、`K = C * kh * kw`、`P = oh * ow`)、depthwise の `conv2d` の重みは要素の数 × `N`、ほかの枠はテンソルの要素の数。上限を超えると `LimitExceeded`。

## 文字認識のモデル

種類 `ocr.recognition.ctc` のモデルは、文字の行を 1 つ読む。入力は `[1, C, H, W]` (`W` は素の記号)、出力は `[1, T, K]` で、`T` 個のフレームのそれぞれに `K` 個のクラスの値がある。`recognition` には入力の作り方と出力の読み方を書く。次の値は基本のモデルのもので、クラスの表だけ短くしてある。

```json
"recognition": {
  "input": {
    "channels": 3,
    "height": 48,
    "color": "gray_bt601_q8",
    "resize": "bilinear_asymmetric",
    "normalize": {"scale": 0.007843137718737125, "offset": -1.0},
    "pad_value": -1.0
  },
  "output": {"values": "probabilities", "blank": 0},
  "classes": [null, "a", "b", "c", " "]
}
```

`channels` と `height` はグラフの入力と同じ (2^16 以下)。幅の記号の最小値と最大値は `multiple_of` の倍数にして、下で求める入力の幅がいつも受け付けられるようにする。`classes` は `K` 個。blank は `null` で、`null` は blank だけ。ほかは空でない文字列。

### 入力の作り方

行画像 (幅 `crop_w`、高さ `crop_h` の切り出し。どちらも 1 以上) から作る。計算は `f32` で、積と和はそれぞれ丸める。`height`、`channels` などは `recognition.input` の値、`min_width`、`max_width`、`multiple` は幅の記号の値。

#### 濃淡への変換

`gray_bt601_q8` では、8 bit の RGB から整数演算で `p = (77 * R + 150 * G + 29 * B) >> 8` を求める。グレーの画像はそのまま使う (`R = G = B` なら値が変わらない)。アルファ付きのページでは、OCR エンジンがこの濃淡を白地に合成してから行を検出して切り出す。

#### 内容の幅と入力の幅

行の縦横比を保って高さを `height` にそろえると、内容の幅は `cw = round(crop_w * (height / crop_h))` になる。ちょうど半分は 0 から遠い方へ丸める。`InputSpec::content_width` はこの値を `1..=max_width` に収める。miwake の文字認識は、収まらない行を縮めずに、`max_width` 以下の窓に分けて実行し、出力をつなぐ ([OCR のガイド](ocr.ja.md#範囲や行を指定する))。高さ 48 のモデルなら、幅 100、高さ 32 の行は幅 150 になる。

次に、`InputSpec::input_width` でモデルが受け付ける入力の幅 `W = max(min_width, ceil(cw / multiple) * multiple)` を求める。フレームを増やしたいときは `cw` より大きい幅を渡し、増えた列を `pad_value` で埋める。

#### 拡大縮小と正規化

`bilinear_asymmetric` で高さ `height`、幅 `cw` にする。行 `y`、列 `x` の画素は、座標を求めてから横、縦の順に補間する。座標の計算では掛けてから割り、補間した値 `v` は整数に丸めない。

```text
sy = y * crop_h / height
sx = x * crop_w / cw
y0 = min(floor(sy), crop_h - 1)
y1 = min(y0 + 1, crop_h - 1)
x0 = min(floor(sx), crop_w - 1)
x1 = min(x0 + 1, crop_w - 1)
fy = sy - y0
fx = sx - x0
top = p[y0][x0] + (p[y0][x1] - p[y0][x0]) * fx
bottom = p[y1][x0] + (p[y1][x1] - p[y1][x0]) * fx
v = top + (bottom - top) * fy
```

`v * scale + offset` で正規化する。上の例では `scale` は `f32(1 / 127.5)` で、結果は `[-1, 1]` に入る。

テンソルは行優先の `[1, channels, height, W]`。すべてのチャネルに同じ値を入れ、`cw` 〜 `W - 1` の列は `pad_value` にする。

画素のない切り出しには内容の幅がない (`content_width` は `None` を返す)。どう扱うかは呼び出し側が決める。

### 出力の読み方

`output.values` は `probabilities` (softmax の後)、`logits` (softmax の前)、`log_probabilities` (確率の自然対数) のどれか。変換器は `probabilities` を書く。`output.blank` は CTC の blank のクラス ID。

CTC の貪欲な復号は、フレームごとに値が最大のクラス (同じ値なら小さい ID) を取り、同じ ID の連続をまとめ、blank を除き、残った ID を `classes` で文字列にする。たとえば、フレームが `a a blank a` なら `aa`、`a a a` なら `a` になる。比べるのは文字列ではなく ID にする。同じ文字列が複数の ID にあることもある。

### 文字表からクラスの表を作る

変換器は、PaddleOCR の文字表 (1 行 1 クラス) から `classes` を一度だけ作り、読み手は表をそのまま使う。

1. ファイルを UTF-8 として読む。先頭の BOM は取り除く。
2. `\n` で行に分け、各行の末尾の `\r` を 1 つ取り除く。最後の `\n` の後ろは、空でなければ行にする。
3. 2 文字以上の行も含め、1 行を 1 つのクラスにする (国旗の絵文字は地域指示記号 2 文字)。空の行は空白 (U+0020)。PaddleOCR ではここが空の文字列になるが、クラスは空にできない。
4. 行の前に blank (`null`、ID 0)、後ろに空白を足す。

たとえば `a\r\nあ\n\nxy\n` は `[null, "a", "あ", " ", "xy", " "]` になる。変換器は、2 文字以上の行の一覧を注記として表示する。基本のモデルでは、国旗の絵文字の 10 行がそれにあたる。

## DB による行検出

必須機能 `ocr.detection.db` を宣言したモデルは、ページの入力 `[1,3,H,W]` から確率マップ `[1,1,H,W]` を返す。記号は高さ H、幅 W の順で、どちらも32の倍数。変換器は高さ32〜1,088、幅32〜1,920を受け付け、全組み合わせでグラフを検査する。

`detection` には `color="bgr"`、`normalize="imagenet_255"`、`resize="bilinear_half_pixel_round32"`、`output="probability_map"` を指定する。モデルに収まる倍率で縦横を拡縮し、各辺を最寄りの許容寸法に丸める (ちょうど中間なら 32 で割った商が偶数になる側を選ぶ)。

1. 8 ビットの BGR 画像に、画素中心を合わせた双線形補間を使う。画像の外では端の画素を使う。縦横それぞれで、拡縮後の位置 `i` に対応する元画像の座標 `p = (i + 0.5) * 元の長さ / 拡縮後の長さ - 0.5` を `f64` で求める。`p` を `0` から `元の長さ - 1` の範囲に収め、小数部を `f32` に変換して補間の係数 `f` とする。
2. 各チャネルで横、縦の順に、隣り合う値 `a`、`b` とその軸の係数を使って `(1 - f) * a + f * b` を `f32` で計算する。縦の補間を終えてから、画素値を最も近い整数に丸める。ちょうど中間なら切り上げる (たとえば `100.5` は `101` になる)。
3. 丸めた画素値を使って `(画素値 / 255 - 平均) / 標準偏差` を `f32` で計算する。平均は BGR の順に `[0.485,0.456,0.406]`、標準偏差は同じ順に `[0.229,0.224,0.225]`。

出力の各画素は同じ入力位置が文字領域である確率を表す。矩形の辺は、元画像とモデル入力の辺の実寸比を縦横別に掛けて戻す。

`resize_nearest2d` は正の整数倍率 `[sy,sx]` を受け、出力位置 `(y,x)` に入力位置 `(y / sy,x / sx)` の値をそのまま写す（整数除算）。`relu` は各要素に `max(x,0)` を適用する。両演算は名前を `required_features` に列挙する。埋め草のない2×2・ストライド2の転置畳み込みは、1×1の畳み込み、reshape、transpose、reshape の順に変換する。

検出の golden は `seed`、`symbols: [H,W]`、`output_shape: [1,1,H,W]`、行優先に並べた `probabilities` を持つ。変換時に縦横を入れ替えた2件を記録し、全画素を元の ONNX と指定の絶対・相対許容誤差で照合する。

```bash
miwake-model-convert convert-detection inference.onnx --license Apache-2.0 -o detector.mwk
miwake-model-convert verify detector.mwk --onnx inference.onnx
cargo run --release -p miwake-nn --example model_check -- detector.mwk --threads 4 --bench 1280x736,1920x1088
```

## golden

変換器は、変換したモデルをいくつかの入力で ONNX Runtime で実行し、フレームごとに値が大きい 2 つのクラスを記録する。読み手は `Model::verify_golden` で、自分の結果をこの記録と照らす。

```json
"golden": {
  "tolerance": {"abs": 0.0001, "rel": 0.001},
  "records": [
    {"seed": 12345, "width": 8, "output_shape": [1, 1, 18710],
     "top2": [[[0, 0.5945010781288147], [76, 0.005537169519811869]]]}
  ]
}
```

認識の記録では入力の幅を、検出の記録では前節の高さと幅を指定する。どちらのモデルも少なくとも1件の記録を持つ。

記録した値 `v` の許容幅は `abs + rel * |v|` (`f32` で計算)。`abs >= 0`、`0 <= rel < 1`。

記録は、32 bit の種、モデルが受け付ける幅、その幅での出力の形 (`[1, T, K]`)、フレームごとの `[[c1, v1], [c2, v2]]` からなる。`c1` は値が最大のクラス (同じ値なら小さい ID)、`c2` はそれ以外で値が最大のクラス。`c1` と `c2` は違い、`v1 - v2` は `band(v1) + band(v2)` より大きい。そのため、許容幅の中の誤差で 2 つが入れ替わることはない。

記録の入力は線形合同法で作る。`state = seed` から始めて、行優先 (NCHW) の順の要素ごとに `state = (state * 1664525 + 1013904223) mod 2^32` と進め、要素を `(state >> 8) / 2^24 * 2 - 1` にする。値は `[-1, 1)` に入り、`f32` で正確に表せる。種 12345 の最初の 4 つの要素は -0.95919466 (`0xbf758dc8`)、-0.9669044 (`0xbf77870c`)、0.08631158 (`0x3db0c420`)、0.26980805 (`0x3e8a2448`)。

フレームは、値が最大のクラス (同じ値なら小さい ID) が `c1` で、`c1` と `c2` の値がそれぞれ記録した値の許容幅に収まれば一致とする。

## 出自

```json
"provenance": {
  "repository": "huggingface:monkt/paddleocr-onnx",
  "revision": "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65",
  "model": {"path": "languages/chinese/rec.onnx", "sha256": "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a"},
  "charset": {"path": "languages/chinese/dict.txt", "sha256": "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"},
  "license": "Apache-2.0",
  "converter": {"name": "miwake-model-convert", "version": "0.1.0", "options": {"dtype": "f16", "...": "..."}}
}
```

| キー | 意味 |
|---|---|
| `repository` | 省略可。上流の公開 ID (例: `huggingface:org/name`) |
| `revision` | 省略可。上流の revision |
| `model` | 元の重み。上流での `path` と `sha256` (小文字の 16 進 64 桁) |
| `charset` | 省略可。元の文字表。形は `model` と同じ |
| `license` | モデルのライセンスの SPDX 識別子 |
| `converter` | 変換器の `name` と `version`、結果に効く `options` (オブジェクト) |

パスは上流の中の場所で、ローカルのパスは書かない。`provenance` の中では、どこでも知らないキーを無視する。

ONNX のテンソルが外部データを使うときは、`provenance.external_data` に `{"path":"weights/conv.data","sha256":"..."}` のようなオブジェクトの配列を入れる。`path` は ONNX 本体からの相対パス (`location`) で、重複を除き、パスの昇順に並べる。`sha256` は未使用の部分を含むファイル全体の SHA-256 を小文字の 16 進数 64 桁で表す。`model.sha256` は引き続き ONNX 本体を対象にする。外部データがなければ `external_data` は書かない。

`verify --onnx` はこの一覧と各ファイルの SHA-256 を照合する。出力のクラスが同じでも相違があれば検証は失敗する。一覧がない従来のファイルは、照合先の ONNX が外部データを使う場合に限り、外部データを照合できないと警告し、ほかの検査を続ける。Rust の読み手が変換後のファイルを実行する際は元データを必要としない。

## Rust から使う

```rust
use miwake_nn::{Model, RunOptions, Tensor};

let model = Model::open("miwake-ocr-ja.mwk")?;
let rec = model.meta().recognition().ok_or("not a recognition model")?;

// 幅 crop_w、高さ crop_h の切り出しの入力の幅
let cw = rec.input.content_width(crop_w, crop_h).ok_or("empty crop")?;
let width = rec.input.input_width(cw);
let shape = rec.input.shape(width);
let mut data = vec![rec.input.pad_value; shape.iter().product()];
// ... 各チャネルの 0..cw の列を「入力の作り方」のとおりに埋める

let output = model.run(&Tensor::new(shape.to_vec(), data)?, &RunOptions::default())?;
// output.shape() は [1, T, K]。「出力の読み方」のとおりに rec.classes で復号する
```

`Model::open` と `Model::from_bytes` は、ここまでに書いたことをすべて確かめ、重みをファイルから写し取る。大きい `f16` のテンソルは `f16` のまま持ち、読むノードが動くときに `f32` へ広げる (行列の積の右辺にだけ使う 2 次元のものは、積が読む 16 列の帯の順に並べ替えて持ち、使う帯だけを広げる。ただし、詰めた形を共有する 1 枚は行優先のまま持ち、速い経路の最初の実行で、帯の順の `f32` に詰める)。ほかのテンソルは `f32` で持つ。読み込んだ後はバイト列を捨ててよい。

`Model::meta` は、種類、記号、入出力、`recognition` (`InputSpec`、`OutputSpec`、`ClassTable`)、出自、golden を返す。

`Model::run` は宣言どおりの形の入力 (違えば `InvalidArgument`) を受けて、出力を返す。途中の値の領域は実行の中で使い回し、同時に持つ量は「上限」の節の数え方のピークを超えない (ほかに、行列の積を計算するスレッドが、それぞれ 1 MiB あまりまでの作業領域を持ち続ける。1 帯がそれより大きい積の帯は、数え方に入っている作業領域に並べる)。同じモデルを続けて実行するときは、`Model::run_with` に `Workspace` を渡すと、領域を実行の間でも使い回す (結果は同じ。読み終えた出力は `Workspace::recycle` で返せる)。`RunOptions` は `path` と `execution` (`miwake_core::Execution`) を持つ。`execution` の `cancel` は `Cancelled` に、`deadline` は `TimeLimit` になり、計算の前、ノードの境目、大きな演算の途中、成功を返す直前に確かめる。期限は時刻なので、同じ `execution` を複数の実行に渡すと 1 つの期限を共有する。

`Path::Auto` は CPU が対応していれば AVX2 を使い、`Path::Reference` は素朴なスカラの実装を 1 スレッドで動かす。`Path::Auto` では、`execution.parallelism` でスレッドプール (`Parallelism::Auto`) か呼んだスレッドだけ (`Parallelism::Serial`) かを選ぶ。どの組み合わせでも結果のビット列は同じ。

計算は `miwake_core::parallel` のスレッドプール (`MIWAKE_THREADS` か `set_threads`) で行い、`MIWAKE_SIMD` で SIMD の水準を下げられる。`&Model` は複数のスレッドから同時に実行してよい。

`Model::run_profiled` はノードごとの実行時間も返し、`Model::verify_golden` は golden と照らす。

## ONNX からの変換

`tools/model-convert` は Python のパッケージ。Python と uv の版は `mise.toml`、ライブラリ (ONNX Runtime 1.32.0 を含む) の版は `pyproject.toml` と `uv.lock` で固定する。

```bash
cd tools/model-convert
mise exec -- uv run miwake-model-convert convert rec.onnx --charset dict.txt -o miwake-ocr-ja.mwk \
    --license Apache-2.0 \
    --upstream-repo huggingface:monkt/paddleocr-onnx \
    --upstream-revision 7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65 \
    --upstream-model-path languages/chinese/rec.onnx \
    --upstream-charset-path languages/chinese/dict.txt
mise exec -- uv run miwake-model-convert verify miwake-ocr-ja.mwk --onnx rec.onnx --charset dict.txt
mise exec -- uv run miwake-model-convert inspect miwake-ocr-ja.mwk
```

`convert` はファイルを書く。`verify` と `inspect` は、まず Rust の読み手と同じ規則でファイルを検査する (コンテナ、[メタデータ](#メタデータ) のキー・型・値、受け付けるすべての幅でのグラフ)。規則に合わないファイルは、`invalid metadata: meta: the key "golden" is required` のように項目を名指しするエラーで止まる。そのうえで `verify` は golden を ONNX Runtime で照らし (`--onnx` と `--charset` を付けると、ファイルがそれらから作られたことと、元のモデルでも argmax が同じことも確かめる)、`inspect` は概要を表示する。`inspect --json` は、この検査をせずに、保存されたままのメタデータを表示する。項目が欠けていたり規則に合わなかったりするメタデータも、コンテナが正しければ調べられる。コンテナが正しいとは、ヘッダー、セクションと CRC が正しく、読み手が読める JSON であること ([メタデータ](#メタデータ) を参照)。数は読み手と同じ値で表示する (`-0` は `-0.0`)。出力を受け取る側が先にパイプを閉じた場合は表示を打ち切る。`verify` は検査を続け、`convert` と `convert-detection` はファイルを書き終えるまで処理を続ける。終了時の書き出しでパイプの切断が分かった場合も、終了コードは処理の結果に従う。終了コードは、成功が 0、検証の不一致が 1、エラーが 2。エラーは、どのファイルの何が失敗したかを、標準エラーに `error: ...` の 1 行で書く。読めない・書けないファイル (`cannot read rec.onnx: No such file or directory`)、ONNX のモデルとして読めないファイル、ONNX Runtime が受け付けないか実行に失敗するモデル、規則に合わないファイルがエラーになる。

`convert` のオプション:

| オプション | 既定値 | 意味 |
|---|---|---|
| `--charset FILE` | 必須 | 文字表 (1 行 1 クラス) |
| `-o`、`--output FILE` | 必須 | 書き出すファイル |
| `--license ID` | 必須 | モデルのライセンスの SPDX 識別子 |
| `--dtype` | `f16` | 重みの保存の型。`f16` か `f32` |
| `--min-width`、`--max-width`、`--width-multiple` | 8、2048、8 | モデルが受け付ける入力の幅。最小値と最大値は `--width-multiple` の倍数にする |
| `--probe-widths` | 8,16,24,32,48,64,104,160,320 | 形と定数を測るために ONNX Runtime でモデルを動かす幅 |
| `--golden-widths` | 8,104,320,2048 | golden を記録する幅 |
| `--seed`、`--seed-tries` | 12345、64 | golden の入力の種。上位 2 クラスの差が小さすぎるフレームがあれば、次の種を試す |
| `--abs-tol`、`--rel-tol` | 0.0001、0.001 | golden の許容誤差 |
| `--upstream-repo`、`--upstream-revision` | なし | `provenance.repository` と `revision` |
| `--upstream-model-path`、`--upstream-charset-path` | ファイル名 | `provenance` のパス |

### `convert` の処理

1. ONNX のモデルを読む。ファイルは protobuf のバイナリで、拡張子は問わない (テキスト形式の ONNX は読まない)。外部データは、モデルと同じディレクトリから読む。ONNX Runtime がモデルを受け付けることも、ここで確かめる。入力は C と H が決まった NCHW の 1 つ、出力も 1 つで、演算は既定のドメインだけ。`Constant` ノードは定数にする。
2. 測る幅で ONNX Runtime を動かし、すべての中間値を記録する。
3. 入力がすべて定数のノードを、どの幅でも結果が同じなら定数に畳む。
4. `Shape` から始まる形の計算 (`Shape`、`Gather`、`Concat`、`Unsqueeze`、`Squeeze`、`Slice`、`Cast`、`Add`、`Sub`、`Mul`、`Div`) を、測った値に合う次元 `floor((W * mul + add) / div)` に畳む。畳むのは、入力がすべて形から決まる値か定数のノードだけ。
5. `Conv` の後の `BatchNormalization` を `float32` で重みに畳む (`factor = scale / sqrt(var + eps)`、`W' = W * factor`、`b' = (b - mean) * factor + beta`)。`Conv` の後の `Relu` は活性化に取り込む。
6. 最後の軸についての `ReduceMean`、`Sub`、`Pow` (2)、`ReduceMean`、`Add` (epsilon)、`Sqrt`、`Div`、`Mul` (係数)、`Add` (バイアス) で書いた LayerNorm を `layer_norm` にまとめる。
7. 残った演算を置き換え (下の表)、すべての値の形を次元に当てはめる。
8. 受け付けるすべての幅で、読み手と同じ規則でグラフを確かめる。最後の軸の softmax で `[1, T, K]` を出すことを求め、`K` 個のクラスの表を作る。
9. golden を記録する。golden の幅ごとに、変換したグラフと保存した重みから組み立て直した ONNX のグラフを ONNX Runtime で動かす (opset 20、`CPUExecutionProvider`、グラフの最適化なし、1 スレッド)。同じ入力で元の ONNX のモデルも動かし、どのフレームも argmax が変わらないことを確かめる。
10. ファイルを書き、`verify` と同じ検査を通して読み直し、テンソルが変わらないことを確かめる。

変換器は、推測で通さずにエラーで止まる。同じモデル、文字表、オプションからは、バイト単位で同じファイルができる。ファイルには時刻もローカルのパスも入らない。

| ONNX | `.mwk` | 条件 |
|---|---|---|
| `Conv` | `conv2d` | 2 次元、重みとバイアスは定数、dilation なし、`group` は 1 か depthwise。`auto_pad` は `NOTSET`、`VALID`、`SAME_UPPER`、`SAME_LOWER`。`SAME_*` は、受け付けるすべての幅で埋め草が同じこと |
| `MaxPool`、`AveragePool` | `max_pool2d`、`avg_pool2d` | 2 次元、dilation なし。`ceil_mode` 1 は、受け付けるどの幅でも出力の大きさが変わらないときだけ。`count_include_pad` 1 は埋め草がないときだけ |
| `MatMul` | `matmul` | b は前の次元が同じか、行列 |
| `LayerNormalization` | `layer_norm` | 係数とバイアスは定数 |
| `Softmax` | `softmax` | opset 13 より前は最後の軸だけ |
| `Reshape`、`Squeeze`、`Unsqueeze` | `reshape` | 目標の形がデータによらないこと |
| `Transpose`、`Concat` | `transpose`、`concat` | |
| `Slice` | `slice` | opset 10 以降、軸 1 つ、正の step、端は定数か形から決まる値で、切り詰めた後も、受けるどの大きさでも 1 つの次元の式で表せるもの (`min(400, W)` のように途中で折れ曲がる端は受けない)。軸と step は、定数か、形から決まってどの幅でも同じ値 |
| `Add`、`Mul`、`Sigmoid` | `add`、`mul`、`sigmoid` | |
| `BatchNormalization`、`Relu` | 畳み込みに取り込む | `Conv` の直後だけ |
| `Identity` | 入力を引き継ぐ | 連なる場合とグラフの出力にも対応 |
| `Conv` の直後の `Add` | 畳み込みのバイアス | バイアスのない畳み込みで、結果の読み手が一つ、定数の形が `[1, C_out, 1, 1]` |
| `Gelu` または erf 演算の並び | `gelu` | √2 で割り、erf、1 の加算、元の入力との積、0.5 倍を順に行う。途中の値の読み手はそれぞれ一つ |
| `HardSigmoid` | `hard_sigmoid` | 有限の alpha と beta |
| `GlobalAveragePool` または `ReduceMean` | `global_avg_pool2d` | NCHW の空間2軸の平均で次元を保持 |

### PP-OCRv6 の認識モデル

公式の small と medium は、ONNX と同じリビジョンの `inference.yml` から PyYAML で文字表を取り出す。順序を保って UTF-8 で保存し、`--charset` に渡す。CTC の blank と最後の空白は変換器が追加する。

```python
from pathlib import Path
import yaml

settings = yaml.safe_load(Path("inference.yml").read_text(encoding="utf-8"))
chars = settings["PostProcess"]["character_dict"]
Path("charset.txt").write_text("".join(f"{c}\n" for c in chars), encoding="utf-8", newline="\n")
```

### 試験

```bash
cd tools/model-convert
mise exec -- uv run pytest
```

Rust の試験は `crates/miwake-nn/tests/data/tiny.mwk` を読む。これは、`tests/tiny.py` で組み立てた小さな ONNX のモデルから、変換器の試験が作る。変換器や形式を変えたら、`MIWAKE_UPDATE_FIXTURE=1 mise exec -- uv run pytest tests/test_fixture.py` で作り直す。

Rust の試験と変換器の試験は、どちらも `crates/miwake-nn/tests/data/metadata-cases.json` を読む。各行は `tiny.mwk` のメタデータに当てる変更 (JSON Patch の `add`・`remove`・`replace`) と、そのファイルを受け付けるかどうか。これで 2 つの読み手が同じファイルを受け付けることを確かめる。規則を変えたら、ここに行を足す。隣の `metadata-json-cases.json` は、値の変更では表せないもの (数の書き方、エスケープ、UTF-8 として読めないバイト列) を、保存されている JSON の文字列で同じように確かめる。各行は、保存されている JSON のセクションでちょうど 1 か所に当たる文字列の置き換え。

変換したモデルを Rust の読み手で確かめる:

```bash
mise exec -- cargo run --release -p miwake-nn --example model_check -- miwake-ocr-ja.mwk --bench 104,320
MIWAKE_MODEL_DIR=<miwake-ocr-ja.mwk のあるディレクトリ> mise exec -- cargo test --release -p miwake-nn --test real_model -- --ignored
```
