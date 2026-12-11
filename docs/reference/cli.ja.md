<!-- `cargo xtask codegen` が生成した。手で書き換えない。 -->

# コマンドのリファレンス

このリファレンスは、`xtask/src/ops/` の操作の宣言と、`xtask/src/codegen/cli.rs` にあるコマンドの決まりから、`cargo xtask codegen` が生成したもの。直すときはこのファイルではなくそれらを直す。[English](cli.md)

## コマンド

| コマンド | 説明 |
|---|---|
| [`miwake convert INPUT OUTPUT [OPTIONS]`](#convert) | 操作をオプションの順に当てて、画像を書き出す。 |
| [`miwake find IMAGE TEMPLATE [OPTIONS]`](#find) | 画像からテンプレートを探す。 |
| [`miwake recognize IMAGE`](#recognize) | 画像の文字を認識する。 |
| [`miwake info FILE...`](#info) | 画像ファイルの形式、大きさ、チャネルの並びを表示する。 |

`miwake --help` と `miwake COMMAND --help` でオプションの一覧を、`miwake --version` で版を表示する。

## 共通の決まり

- **出力** は既定で人が読む形。`--json` (コマンドラインのどこに置いてもよい) を付けると、結果を 1 行の JSON で標準出力に書く。
- **ファイル名の `-`** は、標準入力から読むか、標準出力に書く。`-` にできる入力は 1 つだけ。画像を標準出力に書くときは `--format` が要り、標準出力が端末なら書かず、`--json` とは併用できない。
- **オプションの値** は `-` で始まってもよく、負の数はオプションの直後に書ける。`--rotate90 -1`、`--brightness-contrast -0.2,0.1`、`--threshold -1e-3`。`--` で始まる値は、値が無いものとしてエラーにする。`--levels=` や `--gray=` のような空の値もエラー。
- **画像の読み込み** は `miwake::open` と同じ。形式はファイル名ではなく中身で判定し、EXIF の向きを画素に反映する。
- **エラー** は標準エラーに `error[KIND]: MESSAGE` の形で書く。`--json` と `recognize --format json` のときは、コマンドラインの誤りも含めて `{"error":{"kind":"KIND","message":"MESSAGE"}}` の形で書く。種類は[エラー](#エラー) にある。

| 終了コード | 意味 |
|---|---|
| 0 | 成功 (`find` は見つかった) |
| 1 | `find` で見つからなかった |
| 2 | エラー (どのコマンドでも) |

標準出力の読み手が先に閉じたとき (`| head`) は、エラーを書かずに終わる。終了コードは、それまでの結果から上の表のとおりに決まる。

## 操作のオプションの値

`convert` の操作のオプションは操作の宣言から生成していて、値はどれも同じ規則で書く。

1. 引数の無い操作は値を取らない。`--flip-vertical`。
2. `--gray[=WEIGHTS]` と示す操作は値を省略でき、値は `=` でつないだときだけ取る。`--gray` は既定値で、`--gray=bt709` は重みを指定する (`--gray bt709` の `bt709` はファイル名になる)。ライブラリのメソッドを引数なしで呼べる操作がこの形になる。
3. ほかの操作は値が要る。値は空白か `=` の後に書く。`--crop 100,80,640,360`、`--rotate90=1`。
4. 値は `,` で区切った項目の列。項目は下の操作ごとの表の順に引数に当たり、末尾の省略した引数は既定値になる。`--levels 0.05,0.95,1.2`。
5. `name=value` の項目は名前で引数を指定する (名前は Pipeline の JSON のキーと同じ)。`--levels gamma=1.2`。名前つきの項目の後はすべて名前つきにする。同じ引数を 2 度指定するとエラー。
6. 矩形は `x,y,width,height` の 4 項目。数の列は次の名前つきの項目までの項目をすべて取るので、列より後の引数は名前でしか指定できない。`--lut 0,0.2,1,channels=r`、`--draw-rect 10,10,50,30,1,0,0,thickness=2`。
7. 点は `x:y` と書く。`--curves 0:0,0.5:0.6,1:1`。
8. `resize` は `width` と `height` を `WIDTHxHEIGHT` の 1 項目に書き、一部を空にできる。`--resize 320x`。
9. 項目の値は、整数、数 (有限の値。`0.5`、`-1`、`1e-3`)、`true` か `false`、Pipeline の JSON と同じ列挙の名前 (`bt709`)、[チャネル](#channels)。

### `channels`

操作が変えるチャネル。`color` (色のチャネル。アルファは変えない。既定)、`all`、`alpha`、`gray`、`r`・`g`・`b`・`a`・`y` の組み合わせ (`r` は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク (0〜255)。Pipeline の JSON の `channels` と同じ。

## convert

`miwake convert INPUT OUTPUT [OPTIONS]`

`INPUT` を読み、操作のオプションをコマンドラインに出てきた順に当てて、`OUTPUT` に書き出す。操作のオプション 1 つは Pipeline の JSON (版 1) の操作 1 つで、既定値も同じ。結果は、`miwake::ImageExt` のメソッドを同じ順に呼んだものと画素まで同じになる。`--pipeline FILE` は、Pipeline の JSON ファイルの操作を、その位置で当てる。何度でも指定でき、操作のオプションと混ぜてよい。

```sh
miwake convert in.jpg out.png --crop 100,80,640,360 --levels 0.05,0.95,1.2 --resize 320x
miwake convert in.png out.webp --pipeline recipe.json --gray
```

出力の形式は、`--format` が無ければ `OUTPUT` の拡張子 (`.png`、`.jpg` か `.jpeg`、`.webp`、`.bmp`) で決める。

### 操作

| オプション | 値 | 説明 |
|---|---|---|
| [`--crop`](#--crop) | `X,Y,WIDTH,HEIGHT` | 矩形を切り出す。 |
| [`--pad`](#--pad) | `LEFT,TOP,RIGHT,BOTTOM,MODE,FILL...` | 余白を足す。 |
| [`--flip-vertical`](#--flip-vertical) |  | 上下を反転する。 |
| [`--flip-horizontal`](#--flip-horizontal) |  | 左右を反転する。 |
| [`--rotate90`](#--rotate90) | `TURNS` | 90 度単位で回す。 |
| [`--resize`](#--resize) | `WIDTHxHEIGHT,FIT,FILTER,LINEAR` | 拡大・縮小する。 |
| [`--gray`](#--gray) | `[=WEIGHTS]` | グレーにする。 |
| [`--to`](#--to) | `LAYOUT` | チャネルの並びを変える。 |
| [`--premultiply`](#--premultiply) |  | 色にアルファを掛けて、乗算済みにする。 |
| [`--unpremultiply`](#--unpremultiply) |  | 乗算済みの色をアルファで割って、非乗算に戻す。 |
| [`--depth`](#--depth) | `TYPE` | サンプルの型を変える。 |
| [`--channel`](#--channel) | `I` | 1 つのチャネルを Gray の画像として取り出す。 |
| [`--levels`](#--levels) | `BLACK,WHITE,GAMMA,OUT_BLACK,OUT_WHITE,CHANNELS` | レベル補正 (ImageMagick の -level に出力の範囲を足したもの)。 |
| [`--gamma`](#--gamma) | `G,CHANNELS` | ガンマ補正。 |
| [`--brightness-contrast`](#--brightness-contrast) | `BRIGHTNESS,CONTRAST,CHANNELS` | 明るさとコントラスト。 |
| [`--curves`](#--curves) | `X:Y...` | 点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる。 |
| [`--auto-level`](#--auto-level) | `[=CHANNELS]` | 対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす。 |
| [`--contrast-stretch`](#--contrast-stretch) | `BLACK,WHITE,CHANNELS` | コントラストを引き伸ばす (ImageMagick の -contrast-stretch)。 |
| [`--normalize`](#--normalize) | `[=CHANNELS]` | black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ)。 |
| [`--invert`](#--invert) | `[=CHANNELS]` | 反転する。 |
| [`--threshold`](#--threshold) | `VALUE,CHANNELS` | 2 値化する。 |
| [`--posterize`](#--posterize) | `LEVELS,CHANNELS` | 各チャネルを levels 段に減らす。 |
| [`--lut`](#--lut) | `TABLE...` | 0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間)。 |
| [`--draw-rect`](#--draw-rect) | `X,Y,WIDTH,HEIGHT,COLOR...` | 矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす)。 |
| `--pipeline` | `FILE` | Pipeline の JSON ファイル (版 1) の操作を当てる。 |

#### `--crop`

矩形を切り出す。結果は元のバッファを共有するビューで、画素はコピーしない。空の矩形と、画像からはみ出す矩形はエラー。[リファレンス](operations.ja.md#crop)

`--crop X,Y,WIDTH,HEIGHT`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `x` | 整数 | 必須 | 左端。単位: 画素。 |
| `y` | 整数 | 必須 | 上端。単位: 画素。 |
| `width` | 整数 | 必須 | 幅。単位: 画素。 |
| `height` | 整数 | 必須 | 高さ。単位: 画素。 |

例: `--crop 100,80,640,360` は `{"op": "crop", "x": 100, "y": 80, "width": 640, "height": 360}` と同じ。

#### `--pad`

余白を足す。埋め方は mode で選ぶ (指定した色、端の画素、折り返し)。余白が無ければ入力をそのまま返す。[リファレンス](operations.ja.md#pad)

`--pad LEFT,TOP,RIGHT,BOTTOM,MODE,FILL...`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `left` | 整数 | `0` | 左に足す画素数。単位: 画素。 |
| `top` | 整数 | `0` | 上に足す画素数。単位: 画素。 |
| `right` | 整数 | `0` | 右に足す画素数。単位: 画素。 |
| `bottom` | 整数 | `0` | 下に足す画素数。単位: 画素。 |
| `mode` | `constant`、`edge`、`reflect` ([`pad_mode`](operations.ja.md#pad_mode)) | `constant` | 余白の埋め方。 |
| `fill` | 数の列 | `0` | constant のときの余白の色。既定は不透明の黒。1 つなら色のチャネルすべてに同じ値を置き、アルファは不透明にする。それ以外はチャネルごとにメモリ上の順 (BGR なら B、G、R) で渡す。ほかの埋め方では使わない。単位: 正規化した値 (0〜1)。 |

例: `--pad 8,8,8,8,edge` は `{"op": "pad", "left": 8, "top": 8, "right": 8, "bottom": 8, "mode": "edge"}` と同じ。

#### `--flip-vertical`

上下を反転する。[リファレンス](operations.ja.md#flip_vertical)

`--flip-vertical`

例: `--flip-vertical` は `{"op": "flip_vertical"}` と同じ。

#### `--flip-horizontal`

左右を反転する。[リファレンス](operations.ja.md#flip_horizontal)

`--flip-horizontal`

例: `--flip-horizontal` は `{"op": "flip_horizontal"}` と同じ。

#### `--rotate90`

90 度単位で回す。正の回数は時計回り、負は反時計回りで、4 で割った余りで決まる。[リファレンス](operations.ja.md#rotate90)

`--rotate90 TURNS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `turns` | 整数 | `1` | 時計回りに 90 度回す回数。単位: 時計回りの 90 度の回数。 |

例: `--rotate90 3` は `{"op": "rotate90", "turns": 3}` と同じ。

#### `--resize`

拡大・縮小する。width と height の片方だけなら、もう片方は縦横比を保つ。両方なら fit に従う。少なくとも片方が要り、0 はエラー。非乗算のアルファを持つ画像は、色にアルファを掛けた値で再標本化する。[リファレンス](operations.ja.md#resize)

`--resize WIDTHxHEIGHT,FIT,FILTER,LINEAR`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `width` | 整数 | height から縦横比を保って決める | 出力の幅。単位: 画素。範囲: 1 以上。 |
| `height` | 整数 | width から縦横比を保って決める | 出力の高さ。単位: 画素。範囲: 1 以上。 |
| `fit` | `stretch`、`contain`、`cover` ([`fit`](operations.ja.md#fit)) | `stretch` | 幅と高さの両方を指定したときの合わせ方。 |
| `filter` | `nearest`、`box`、`bilinear`、`bicubic`、`mitchell`、`lanczos3` ([`filter`](operations.ja.md#filter)) | `lanczos3` | 再標本化のフィルタ。 |
| `linear` | `true` か `false` | `false` | sRGB の値をリニアに直してから計算し、sRGB に戻す。 |

例: `--resize 320x` は `{"op": "resize", "width": 320}` と同じ。

#### `--gray`

グレーにする。アルファがあれば残す (結果は GrayA)。グレーの入力はそのまま返す。[リファレンス](operations.ja.md#gray)

`--gray`, `--gray=WEIGHTS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `weights` | `bt601`、`bt709`、`average` ([`gray_weights`](operations.ja.md#gray_weights)) | `bt601` | R、G、B の重み。 |

例: `--gray=bt709` は `{"op": "gray", "weights": "bt709"}` と同じ。

#### `--to`

チャネルの並びを変える。RGB と BGR の入れ替え、アルファの追加 (不透明) と削除、グレー (BT.601) とカラーの変換を行う。同じ並びならそのまま返す。[リファレンス](operations.ja.md#to)

`--to LAYOUT`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `layout` | `gray`、`graya`、`rgb`、`rgba`、`bgr`、`bgra` ([`layout`](operations.ja.md#layout)) | 必須 | 変換先の並び。 |

例: `--to bgra` は `{"op": "to", "layout": "bgra"}` と同じ。

#### `--premultiply`

色にアルファを掛けて、乗算済みにする。アルファの無い画像と、すでに乗算済みの画像はそのまま返す。[リファレンス](operations.ja.md#premultiply)

`--premultiply`

例: `--premultiply` は `{"op": "premultiply"}` と同じ。

#### `--unpremultiply`

乗算済みの色をアルファで割って、非乗算に戻す。アルファが 0 の画素の色は 0 にする。アルファの無い画像と、乗算済みでない画像はそのまま返す。[リファレンス](operations.ja.md#unpremultiply)

`--unpremultiply`

例: `--unpremultiply` は `{"op": "unpremultiply"}` と同じ。

#### `--depth`

サンプルの型を変える。u8 → u16 は v × 257、u16 → u8 は round(v / 257)、整数 → f32 は最大値で割り、f32 → 整数は 0〜1 に収めて丸める (ちょうど半分は切り上げ)。[リファレンス](operations.ja.md#depth)

`--depth TYPE`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `type` | `u8`、`u16`、`f32` ([`sample_type`](operations.ja.md#sample_type)) | 必須 | 変換先のサンプルの型。 |

例: `--depth f32` は `{"op": "depth", "type": "f32"}` と同じ。

#### `--channel`

1 つのチャネルを Gray の画像として取り出す。番号はメモリ上の順 (BGR の 0 番は青)。[リファレンス](operations.ja.md#channel)

`--channel I`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `i` | 整数 | 必須 | メモリ上のチャネルの番号。 |

例: `--channel 3` は `{"op": "channel", "i": 3}` と同じ。

#### `--levels`

レベル補正 (ImageMagick の -level に出力の範囲を足したもの)。t = clamp((v - black) / (white - black), 0, 1)、s = t^(1/gamma) として、out_black × (1 - s) + out_white × s にする。white は black より大きく、gamma は正であること。[リファレンス](operations.ja.md#levels)

`--levels BLACK,WHITE,GAMMA,OUT_BLACK,OUT_WHITE,CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `black` | 数 | `0` | 入力の黒点。これ以下は out_black になる。単位: 正規化した値 (0〜1)。 |
| `white` | 数 | `1` | 入力の白点。これ以上は out_white になる。単位: 正規化した値 (0〜1)。 |
| `gamma` | 数 | `1` | ガンマ。1 より大きいと中間調が明るくなる。範囲: 0 より大きい。 |
| `out_black` | 数 | `0` | 出力の黒点。単位: 正規化した値 (0〜1)。 |
| `out_white` | 数 | `1` | 出力の白点。out_black より小さくてもよい (反転する)。単位: 正規化した値 (0〜1)。 |
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--levels 0.1,0.9,1.2` は `{"op": "levels", "black": 0.1, "white": 0.9, "gamma": 1.2}` と同じ。

#### `--gamma`

ガンマ補正。v' = v^(1/g)。1 より大きいと明るくなる。[リファレンス](operations.ja.md#gamma)

`--gamma G,CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `g` | 数 | 必須 | ガンマ。範囲: 0 より大きい。 |
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--gamma 2.2` は `{"op": "gamma", "g": 2.2}` と同じ。

#### `--brightness-contrast`

明るさとコントラスト。式は ImageMagick 7.1.2-36 の -brightness-contrast (BrightnessContrastImage) と同じ (引数はその百分率を 100 で割ったもの)。傾きは contrast が負なら 1 + contrast、それ以外は 1 / (1 - contrast) (1 では 1e14) で、v' = 傾き × (v - 0.5 + brightness) + 0.5。明るさにも傾きが掛かる。contrast が 0 なら、明るさを足すだけ。整数の画像は最近接 (ちょうど半分は切り上げ) に丸めて範囲に収め、f32 の画像は収めない。[リファレンス](operations.ja.md#brightness_contrast)

`--brightness-contrast BRIGHTNESS,CONTRAST,CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `brightness` | 数 | `0` | 明るさ。範囲: -1〜1。 |
| `contrast` | 数 | `0` | コントラスト。範囲: -1〜1。 |
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--brightness-contrast 0.1,0.2` は `{"op": "brightness_contrast", "brightness": 0.1, "contrast": 0.2}` と同じ。

#### `--curves`

点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる。点は x で並べ替える。2 点以上が要り、x は重複できない。最初の点より左と最後の点より右は平らに延ばす。[リファレンス](operations.ja.md#curves)

`--curves X:Y...`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `points` | 点 `x:y` の列 | 必須 | 制御点 (x, y)。単位: 正規化した値 (0〜1)。 |
| `channels` (名前でだけ) | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--curves 0:0,0.5:0.6,1:1` は `{"op": "curves", "points": [[0, 0], [0.5, 0.6], [1, 1]]}` と同じ。

#### `--auto-level`

対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす。チャネル間の釣り合いは保つ。一様な画像はそのまま返す。[リファレンス](operations.ja.md#auto_level)

`--auto-level`, `--auto-level=CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--auto-level` は `{"op": "auto_level"}` と同じ。

#### `--contrast-stretch`

コントラストを引き伸ばす (ImageMagick の -contrast-stretch)。暗い側と明るい側から指定の割合の画素を飽和させ、残りを 0〜1 に引き伸ばす。black + white は 1 未満であること。[リファレンス](operations.ja.md#contrast_stretch)

`--contrast-stretch BLACK,WHITE,CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `black` | 数 | `0` | 黒に飽和させる画素の割合。単位: 画素の割合。範囲: 0 以上。 |
| `white` | 数 | `0` | 白に飽和させる画素の割合。単位: 画素の割合。範囲: 0 以上。 |
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--contrast-stretch 0.01,0.01` は `{"op": "contrast_stretch", "black": 0.01, "white": 0.01}` と同じ。

#### `--normalize`

black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ)。この割合は Pipeline の v1 で固定する。[リファレンス](operations.ja.md#normalize)

`--normalize`, `--normalize=CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--normalize` は `{"op": "normalize"}` と同じ。

#### `--invert`

反転する。v' = 1 - v (整数は最大値 - v)。[リファレンス](operations.ja.md#invert)

`--invert`, `--invert=CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--invert` は `{"op": "invert"}` と同じ。

#### `--threshold`

2 値化する。value より大きい値は最大値 (f32 は 1)、それ以外は 0 にする。[リファレンス](operations.ja.md#threshold)

`--threshold VALUE,CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `value` | 数 | 必須 | しきい値。単位: 正規化した値 (0〜1)。 |
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--threshold 0.5` は `{"op": "threshold", "value": 0.5}` と同じ。

#### `--posterize`

各チャネルを levels 段に減らす。round(v × (L - 1)) / (L - 1)。[リファレンス](operations.ja.md#posterize)

`--posterize LEVELS,CHANNELS`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `levels` | 整数 | 必須 | 段の数。範囲: 2 以上。 |
| `channels` | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--posterize 4` は `{"op": "posterize", "levels": 4}` と同じ。

#### `--lut`

0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間)。0 より小さい入力と 1 より大きい入力は端の値になる。表は対象のチャネルすべてに共通。[リファレンス](operations.ja.md#lut)

`--lut TABLE...`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `table` | 数の列 | 必須 | 出力の値。単位: 正規化した値 (0〜1)。 |
| `channels` (名前でだけ) | [チャネル](#channels) | `color` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

例: `--lut 0,0.2,1` は `{"op": "lut", "table": [0, 0.2, 1]}` と同じ。

#### `--draw-rect`

矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす)。画像の外にはみ出す部分は切り捨てる。画素は混ぜずに置き換える。[リファレンス](operations.ja.md#draw_rect)

`--draw-rect X,Y,WIDTH,HEIGHT,COLOR...`

| 引数 | 値 | 既定 | 説明 |
|---|---|---|---|
| `rect` | `x,y,width,height` | 必須 | 描く矩形。空の矩形はエラー。 |
| `color` | 数の列 | 必須 | 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。単位: 正規化した値 (0〜1)。 |
| `thickness` (名前でだけ) | 整数 | `1` | 線の太さ。単位: 画素。範囲: 1 以上。 |

例: `--draw-rect 10,10,50,30,1,0,0,thickness=2` は `{"op": "draw_rect", "rect": {"x": 10, "y": 10, "width": 50, "height": 30}, "color": [1, 0, 0], "thickness": 2}` と同じ。

### 出力の設定

| オプション | 値 | 既定 | 説明 |
|---|---|---|---|
| `--format FORMAT` | `png`、`jpeg`、`webp`、`bmp` ([`file_format`](operations.ja.md#file_format)) | ファイルの拡張子から決める | ファイルの形式。 |
| `--quality QUALITY` | 整数 | 90 | JPEG の品質。ほかの形式では使わない。範囲: 1〜100。 |
| `--compression COMPRESSION` | 整数 | 符号化器の既定 (6 相当) | PNG の圧縮の強さ。大きいほど小さく遅い。ほかの形式では使わない。範囲: 0〜9。 |

### 出力

成功したときは何も出さない。`--json` のときは次の形:

```json
{"input":"in.jpg","output":"out.png","format":"png","width":320,"height":180,"layout":"rgb","sample":"u8","pipeline":{"version":1,"ops":[{"op":"crop","x":100,"y":80,"width":640,"height":360},{"op":"resize","width":320,"fit":"stretch","filter":"lanczos3","linear":false}]}}
```

| 項目 | 説明 |
|---|---|
| `input`、`output` | 指定したファイル名 (標準入力は `-`)。 |
| `format` | 書き出した形式。`png`、`jpeg`、`webp`、`bmp`。 |
| `width`、`height` | 書き出した画像の大きさ (画素)。 |
| `layout`、`sample` | 符号化する前の画像のチャネルの並び (`gray`、`graya`、`rgb`、`rgba`、`bgr`、`bgra`) とサンプルの型 (`u8`、`u16`、`f32`)。 |
| `pipeline` | 当てたすべての操作を、順に、すべての値を書いた Pipeline の JSON (版 1) で表したもの。保存して `--pipeline` に渡せる。 |

## find

`miwake find IMAGE TEMPLATE [OPTIONS]`

`IMAGE` から `TEMPLATE` を探す。最良の 1 件 (`find`)、`--all` なら良い順のすべての一致 (`find_all`) を返す。

```sh
miwake find screen.png icon.png --threshold 0.9 --all --json
```

| オプション | 値 | 既定 | 説明 |
|---|---|---|---|
| `--metric METRIC` | `auto`、`pixel`、`zncc`、`ncc`、`ssd`、`ssd_normed`、`ccorr`、`ccoeff`、`sad`、`sad_normed`、`exact` ([`metric`](operations.ja.md#metric)) | `auto` | 指標。 |
| `--threshold THRESHOLD` | 数か `none` | 指標の既定。zncc、ncc、sad_normed は 0.8、pixel は 0.95、exact は 1、auto は選んだ指標の値、ほかの指標は指定が要る。`none`: しきい値なし。スコアによらず最良の位置を返す | 一致とみなすスコアの境 (大きいほど良い指標では以上、小さいほど良い指標では以下)。 |
| `--tolerance TOLERANCE` | 数 | `0` | exact で許す、要素ごとの差 (最大値に対する比。最大値は u8 が 255、u16 が 65535、f32 が 1)。差 / 最大値 ≤ tolerance なら一致 (tolerance × 最大値 を丸めない)。単位: 正規化した値 (0〜1)。範囲: 0 以上。 |
| `--roi X,Y,WIDTH,HEIGHT` | `x,y,width,height` | 画像全体 | 探す範囲。結果の座標は画像全体が基準。 |
| `--mask MASK` | `alpha`、`off`、または画像ファイル | `alpha` | 照合に使うテンプレートの画素。"alpha" (アルファが 0 でない画素)、"off" (すべての画素)、またはテンプレートと同じ大きさのグレーの画像 (0 でない画素)。 |
| `--deadline SECONDS` | 秒 | 制限なし | 制限時間。呼び出した時点から数える。超えたらどの段階でも止めて TimeLimit のエラーにし、途中までの結果は返さない。中止の合図が立っていればそちらが先。単位: 秒。範囲: 0 以上。 |
| `--max-overlap MAX_OVERLAP` | 数 | `0.3` | NMS で残す重なりの上限。1 以上なら NMS をかけない。単位: IoU。範囲: 0 以上。`--all` のときだけ。 |
| `--limit LIMIT` | 整数 | 無制限 | 返す件数の上限 (良い順)。`--all` のときだけ。 |

`--all` はすべての一致を返す (`find_all`)。「`--all` のときだけ」の設定は `--all` と一緒に使う。

### 出力

一致ごとに 1 行を良い順に書く。見つからなければ何も出さない。

```text
x=120 y=48 width=32 height=32 score=0.9931
```

`--json` のときは、`matches` に一致を並べたオブジェクトを 1 つ書く (`--all` が無ければ多くて 1 件、見つからなければ空の列):

```json
{"matches":[{"x":120,"y":48,"width":32,"height":32,"score":0.9931}]}
```

`x` と `y` は画像の座標での一致の左上 (`--roi` があっても画像全体が基準)、`width` と `height` はテンプレートの大きさ、`score` は指標の値で、どちらの形でも省略せずに書く。終了コードは、見つかれば 0、見つからなければ 1、エラーなら 2。

## info

`miwake info FILE...`

ファイルを丸ごと読んで調べ (画素は復号しない)、ファイルごとに 1 行を書く:

```text
photo.jpg: format=jpeg width=4032 height=3024 layout=rgb sample=u8 orientation=6 icc=true
```

`--json` のときは、読めたファイルごとのオブジェクトを指定の順に並べた列を 1 つ書く:

```json
[{"path":"photo.jpg","format":"jpeg","width":4032,"height":3024,"layout":"rgb","sample":"u8","orientation":6,"icc":true}]
```

| 項目 | 説明 |
|---|---|
| `path` | 指定したファイル名 (標準入力は `-`)。 |
| `format` | `png`、`jpeg`、`webp`、`bmp`。中身で判定する。 |
| `width`、`height` | ファイルに書かれた大きさで、EXIF の向きを反映する前のもの。向きが 5〜8 なら、`convert`・`find`・`recognize` が読む画像は高さ × 幅になる。 |
| `layout`、`sample` | 読み込んだときのチャネルの並びとサンプルの型。 |
| `orientation` | EXIF の向き (1〜8。無ければ 1)。 |
| `icc` | ICC プロファイルを持つかどうか。 |

読めないファイルは標準エラーに書き、残りのファイルは続けて表示する。そのときの終了コードは 2。`--json` のときは、エラーにファイル名を添える: `{"error":{"kind":"decode","path":"bad.png","message":"..."}}`。

## recognize

`miwake recognize IMAGE [--model-dir DIR] [--detector[=FILE] | --no-detector] [--detector-scale FACTOR] [--regions FILE | --line[=horizontal|vertical]] [--format text|json] [--mode auto|accurate] [--charset full|jis] [--ruby] [--threads N]`

画像ファイルまたは標準入力 (`-`) の文字を読む。モデルは `--model-dir`、省略時は `MIWAKE_MODEL_DIR`、次いで OS のユーザーデータディレクトリ下の `miwake/models` から読む。ディレクトリに既定の組 (`miwake-ocr-default.txt`。モデルのインストーラが書く) があれば、その認識モデル・行の検出モデル・検出の倍率を使う。組が無ければ、認識モデルは `miwake-ocr-ja-current.mwk` を優先し、未配置なら `miwake-ocr-ja.mwk` を使い、行は射影と連結成分で検出する (検出モデルのファイルがあっても使わない)。読めない設定と、設定が指すモデルが無い・壊れているときはエラーにする。

| オプション | 行の検出 |
|---|---|
| (指定なし) | 既定の組の検出モデル。組が無ければ射影と連結成分。 |
| `--detector` | モデルのディレクトリの `miwake-det-db-small.mwk`。組が無くても使う。 |
| `--detector=FILE` | 指定の検出モデル。 |
| `--no-detector` | 射影と連結成分。検出モデルは読み込まない。 |

`--detector-scale FACTOR` は検出モデルの入力の倍率 (既定は組の倍率、`--detector` では 1)。検出モデルを使わない指定に付けるとエラーになる。`--no-detector` は `--detector`・`--detector-scale` と同時には書けない。短い辺が 64 px 以下、または長い辺が 96 px 以下の画像は、どの指定でも射影と連結成分で検出する。

暗い地に明るい字の画像は、明暗を反転してから読む。画像の縁と大半が暗く、明るい画素が字に見える (左右の余白の合計が画像の高さの 2 倍より広い、明るい字の行が複数ある、明るい画素が字の画の形をしている) ときに反転する。字の画の形だけで決まるときは、灰色の紙の中の字のように、まわりの地より暗い字があるとき、または、厚さ 5 px 以上の明るい部分 (ボタン・帯・太い枠) の範囲に暗い画があるときは、反転しない。画の太さが 5 px 以上の明るい字も、この明るい部分に当たる。字のまわりの暗い縁が、その範囲の暗い画に数えられると、字の画の形では反転せず、余白や行の数で決まるときだけ反転する。射影と連結成分の検出では、縁の暗い画像が、明るい面 (幅が画像の半分以上で、中に暗い字があるもの) が大きいために反転されないとき、両方の明暗で読む。その面の上の暗い地の明るい字の行は、明るい画を字として探し、面の中の行は、明るい地の暗い字として読む。面の下の暗い地は、これまでどおりに読む。

テキストは認識行ごとに改行する。`--format json` または `--json` では `pages[0]` に画像の幅・高さ、`detection`、読み順の `lines` を返す。各行に文字列・矩形・方向・確信度・ルビの矩形が入る。`detection.method` は、その画像で使った検出の方式 (`learned` か `classic`。`--regions` か `--line` で行を渡したときは `given`)。`detection.scale` は指定した検出の倍率で、`learned` のときだけ入る。`models.recognition` と `models.detector` には、読み込んだモデルのファイル (`path`) と、変換元の重み (`source.path` と `source.sha256`) が入る。検出モデルを読み込んでいなければ `models.detector` は `null`。ページの寸法と行の座標は EXIF の向きを反映した後の画像を基準にする。`--format json` のときも、`--json` と同じく、コマンドラインの誤りを含めてエラーを JSON で書く。

射影と連結成分の検出は、縦長でないページでも、どの字の列の右にも本文の半分ほどの大きさの字 (ルビ) の列が付いていれば、縦書きとして読む。1 字のラベルの右に小さい値を行の上下の中央か上端にそろえて置いた横書きの表は、1 字ずつルビの付いた縦書きと同じ形なので、縦書きとして読むことがある。縦長でないページは、ページと明暗が逆の面の列 (高さが幅の 2 倍を超える塗りの帯) を除くと、字が詰めて列に並び、列の間に広い余白があるときも、縦書きとして読む。列の間は、面の両側の空白で測り、面の幅は数えない。

古典的な検出は、縦書きのページに明暗が逆の矩形の面があるとき、面の内外で字が縦に並んでいることを確かめ、面とページの地の明暗をそろえて本文を列ごとに読む。面の境をはさんだ列はルビの親子にしない。

射影による検出では、本文から離れた下線・罫線・枠の辺が、近くの本文に沿ってその字高の 5 倍を超えて途切れずに続き、太さが字高以下なら、出力から外す。点列やルビは字高の見本にしない。縦書きでは列の向きに同じ判定をする。線だけのページは、太さを比べる本文がないので、線を残す。

親が1行に決まる独立したルビは本文から外し、`--ruby` を付けると親の行に矩形を返す。親を決められない小さな行は本文に残す。射影と連結成分の検出では、ページと明暗が逆の面 (明るいページの中の暗い面、暗いページの中の明るい面) をルビの親にもルビにもしないので、面のすぐ上の横書きの行と、面のすぐ右の縦書きの列は、その面のルビとしては外さない。その面の中のルビは、同じ面の行から親を決める。ページの行と同じく、面をページとして二値にしたときのインクの行 (字でない罫線や印も含む。色のついた印や、面の辺まで届く罫や印も) の単位で見るので、行に本文の大きさの字や罫線・印がある小さなラベルや、行が下の行の幅の外まで延びる小さなラベルは、本文に残る。面の 2 つの辺に届く角の印は、角の丸みの外のページと見分けられないので、数えない。また、線だけの枠で囲まれた行 (縦書きは列) のルビは、枠の中の字に対してもルビの大きさであることを求めるので、枠の中の字と同じほどの大きさの行は、枠のすぐ上 (縦書きは右) にあっても、枠の行のルビとしては外さない。学習済みの検出では、検出がルビに独立した枠を出したときと、本文と同じ枠にまとめたとき (16 px の本文に付いた 8 px のルビなど) に、この決まりを当てる。同じ枠にまとまったルビは、枠の中の、本文から離れたルビの側 (横書きは上、縦書きは右) にあるインクの帯から取り出す。帯を、帯の太さより短いすき間でつないだインクの連なりに分け (枠の外へはみ出した字を丸ごと取るため、帯の太さだけ枠の外まで探す)、その行の本文の上 (縦書きは右) にかかる連なりをルビとする。ただし、並ぶ別の行の本文の上の連なり (その行のルビやアクセント)、ほかの枠の行のインクにかかる連なり、独立した枠のルビにかかる連なりは、その枠のものとして除く。長さが帯の太さに満たず、インクの太さが帯の 3/5 に満たない連なり (アクセント、点) も、ルビの字にしない。ルビは、太さが本文の 2/5 以上 3/5 以下かつ 5 px 以上で、字が 2 つ並んだ長さ (帯の太さの 2 倍) 以上の連なりを持つこと。また、行に、ルビの無い本文の字があること (帯の連なりのかからない字が、本文の太さの 1/4 以内まで、ルビの側の端に届くこと)。1 字・2 字の漢字の行では、どの字の上の部分 (艹、宀 など。縦書きは右の 刂 など) も帯になり、形ではルビと見分けられないので、行に残す。行の全部の字にルビがかかる行も、切らない。そのルビを行の枠から切り、`--ruby` を付けると、ルビのインクの外接矩形を、そのインクにつながる薄い画まで (ルビの太さの半分まで) 広げて、その行に返す。枠の端から始まる帯は、枠の外まで測る。それより細い帯 (i の点、ウムラウト) と、短い画が離れて並ぶ帯 (アクセント。1 字だけのルビは、これと見分けられない) は、行に残す。2 つの枠の本文のどちらにも付きうるルビと、ルビの字の間にルビの字でない画を挟むルビと、切るとほかの行にもルビにも入らない画 (インク、薄い画、地とも本文とも違う色の画。帯の中の、ルビの横の画もこれに当たる) を落とすルビも、帯からは取らない。色のあるページで、本文の色が決まらない枠 (色を変えた字が混じる行など) は、色を確かめられないので、切らない。そのルビがかかるほかの枠は、切ってもルビとほかの行の本文しか落とさないときだけ切る。学習済みの検出では、ページと明暗が逆の面にあり、面の地が枠の四辺を囲む行の枠のインクを、枠の中の明暗で測る。位置から親の行が 1 つに決まる小さいルビの枠は、その行の明暗を借りる。その面では、小さい行と、その下 (縦書きは左) の行の間に、罫線 (点線や短い罫も) や下線があれば、小さい行をルビにしない。面の境をまたぐ枠のルビは、行として残す。

学習済みの検出では、縦書きの列の枠を、どの検出の枠にも入らなかった行末の小さい字 (句読点) まで延ばす。横書きの字形を上から積んだ列では、行末の句読点が升目の左下にあって前の字から離れるので、検出の枠から外れやすい。列の字の並びから升目の周期を求め (字の幅の 1.4 倍までの範囲で探す)、本文の次の升目のインク (本文の最後の字と同じ升目に残る、離れた小さい画を含む) が小さい字 1 つぶんに収まれば、その字までを同じ行にする。延ばす範囲にほかの検出の枠が重なるとき (検出がその字に独立した枠を出したとき、その字から別の行が続くとき、2 つの列が同じ字まで延びるとき) は、延ばさない。独立した枠の付いた字は、その枠の行のまま残る。周期が決まらない列 (字が 1 つの列など) と、本文とその字の間や横にほかの画 (別のラベルやルビ。地と同じ明るさの色の字を含む) がある列も、延ばさない。その字が本文と違う色のとき、ほかの画 (罫の端など) につながっているときも、延ばさない。画素からは、句読点と、同じ大きさの印を見分けられないので、行末の字まで延ばした列は、延ばす前の枠でも読み、延ばした枠の読みが、延ばす前の枠の読みの行末に句読点を 1 字足したものになるときだけ、延ばした枠を採る (延ばす前の枠が行末の字を切っていた列では、その読みの行末の記号 1 字が、句読点に替わるときも採る)。そうでなければ、延ばす前の枠の行を返す。行頭と横書きの行には、この延長を当てない。

学習済みの検出が、字が 2〜3 つの列や字送りの広い列に、字ごとの枠 (2 字以上をまとめた縦長の枠や、縦に伸びた 1 字の縦長の枠が混じることもある) を出したときは、それらを 1 つの縦書きの行にまとめ、まとめた列の行末の字を探すときは、枠の並びから測った字送りも升目の周期の候補にする。大きさがそろい、そろった間隔で並ぶ 3 つ以上の 1 字の枠は、字送りが字の枠の高さの 1.5 倍以内ならまとめ、同じ字幅の縦長の枠に続く 1 字の枠は、境の字送りが縦長の枠の中の字送りの 4/3 倍以内ならまとめ (列の真下のアイコンやラベル、真上の見出しは分ける。4/3 倍で切るのは、縦長の枠の中の字送りをインクから測れたときだけ)、2 つだけの 1 字の枠は、近くに同じ字幅の縦長の枠 (ほかの列) か、まとめた列があるときだけまとめる (1 字の横書きの行が 2 つ縦に並んだものと同じ形なので)。表や一覧の行の字に見える枠は、まとめない。横の、字送りの 1.5 倍以内に幅のそろう枠がある字 (横に並ぶ字、升目、それより近くに並ぶ縦の列)、どれかの字の横か、真上か真下 (左端か右端がそろう) に横書きの行がある並び (メニュー)、どの字の同じ側にも別の枠があるか、2 つ以上の字の同じ側に、始まりか終わりか中心のそろった別の枠か枠の無い印 (アイコン、ゲージ。同じ側の次の枠かページの端まで探し、枠線のような縦に長い線は印に数えない) がある並び (表。値の一部が空欄の表も。字幅のほぼ同じ近くの縦の列の字は、値に数えない)、2 つ以上の字の同じ側でいちばん近い枠が、縦長でなく行をまたぐ 1 つの枠である並び (検出が、いくつもの行の値やゲージを 1 つの枠にまとめたもの)、どの字も四角の線で囲んだ並び (ボタン)、2 つ以上の行のルビになりうる位置の枠、間にほかの枠かインク (本文や罫線) がある枠である。横に何も無い 1 字のラベルが 3 つ以上縦に並ぶ表は、縦書きの列と同じ形なので、1 つの縦書きの行として読む。

### 領域を渡して読む

`--regions FILE` は、行を検出する代わりに、FILE (`-` は標準入力) に並べた領域を読む。1 つの領域を 1 行として、一覧の順に読み、出力には領域ごとに 1 行が入る (何も読めなかった領域は、文字列が空の行になる)。`--line` は画像の全体を横書きの 1 行として、`--line=vertical` は縦書きの 1 行として読む。行の位置が分かっているとき (字幕の領域、UI のラベル、ほかの検出の結果) と、1 行を切り出した画像を読むときに使う (指定しないと、切り出しの中でもう一度 行を検出する)。

```json
[{"bbox": {"x": 40, "y": 600, "width": 1200, "height": 48}},
 {"bbox": {"x": 1180, "y": 80, "width": 40, "height": 400}, "direction": "vertical"}]
```

一覧は、領域の配列か、1 枚の画像を読んだ `recognize` の JSON の出力 (その `pages[0].lines`)。領域は `bbox` (`x`・`y`・`width`・`height`。EXIF の向きを反映した後の画像の画素) と `direction` (`horizontal` か `vertical`。省くと `horizontal`) を持つ。ほかのキーは読まない。空の矩形、画像の外に出る矩形、形の違う一覧は、何番目の領域かを添えたエラーになる (`regions[2]`)。

領域は渡した矩形のまま切り出し、検出した行と同じに読む (`--mode`・`--charset`・`--threads` が効く)。ルビは分けず、1 文字の仮名を位置から小書きに直すこともしない。`recognize` が検出した行の矩形と向きを渡すと、同じ入力を読む (色面から取り出したラベルの行を除く)。縦書きの領域は、検出した縦書きの行と同じに整える。縦書き用の字形の句読点とかぎかっこを認識用の字形に直し、列の左右に地の色の余白を足す (矩形の外の画素は写さない) ので、矩形は字のインクぎりぎりでよい。ページと明暗が逆の面 (明るいページの中の暗い面、暗いページの中の明るい面) の縦書きの領域をこのように整えるには、矩形の高さを幅の 2 倍より大きくし、矩形の中で字のまわりに面の地を 2 画素以上残す。これは目安で、字が 1〜2 つの列や、字どうし・字と枠が触れている列は、整えないことがある。`--regions` と `--line` は、互いに、また `--detector`・`--no-detector`・`--detector-scale`・`--ruby` と同時には書けない。検出モデルは読み込まない。

## エラー

| 種類 | 意味 |
|---|---|
| `usage` | コマンドラインが正しくない。サブコマンドが無い、未知のオプション、値の欠け・空の値・書き方の誤り、併用できないオプションなど。 |
| `invalid_argument` | 値が範囲外か、画像に合わない (`--resize 0x`、画像より大きいテンプレート、壊れた Pipeline のファイルなど)。 |
| `unsupported_format` | 対応していないファイルの形式や画素の形式。 |
| `decode` | 壊れた画像ファイル。 |
| `encode` | その形式では書き出せない画像。 |
| `limit_exceeded` | 画素数が上限を超えた。 |
| `io` | ファイルが読めない、書けない。 |
| `time_limit` | `find` が `--deadline` を超えた。 |
| `internal` | miwake の不具合。 |

文には起きた場所を添える。オプション (`--resize 0x: resize width and height must be positive (got 0xauto)`)、Pipeline のファイルとその中の操作 (`--pipeline recipe.json: ops[1].levels: ...`)、ファイル (`in.png: ...`) など。
