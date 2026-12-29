<!-- `cargo xtask codegen` が生成した。手で書き換えない。 -->

# 操作のリファレンス

このリファレンスは、`xtask/src/ops/` の操作の宣言から `cargo xtask codegen` が生成したもの。直すときはこのファイルではなく宣言を直す。[English](operations.md)

## 決まり

- **Rust**: 操作は `miwake::ImageExt` のメソッド (`use miwake::prelude::*;`)。`name(必須の引数)` は省略できる引数を既定値にした形、`name_with(すべての引数)` は省略できる引数がある操作にだけある。どのメソッドも実装の関数をそのまま呼ぶので、結果は同じになる。
- **Pipeline**: 「Pipeline: 可」の操作は `miwake::Pipeline` に載せ、JSON の版 1 (`{"version": 1, "ops": [{"op": "gray"}, {"op": "resize", "width": 320}]}`) で保存できる。実行は、操作を順にメソッドと同じ関数で当てる。JSON Schema は `crates/miwake/src/generated/pipeline_v1.schema.json`。
- **引数** (param) は言語によらない引数で、JSON のキーと Python のキーワード引数になる。Rust では、いくつかをまとめて 1 つの引数にするものがある (操作ごとに書く)。
- **省略した値** は表の既定値になる。既定値は Pipeline の版 1 で固定するので、保存したレシピの意味は変わらない。null は、表に書いたものだけ省略と同じ意味で、ほかはエラー。未知の版・操作・キーはエラー。
- **値** は、単位の指定が無ければ 0〜1 に正規化した値 (整数のサンプルは値 / 最大値)。チャネルの番号はメモリ上の順 (BGR なら B、G、R)。

### `channels`

操作が変えるチャネル。文字列は `"color"` (色のチャネル。アルファは変えない。既定)、`"all"`、`"alpha"`、`"gray"`、または `r`、`g`、`b`、`a`、`y` の組み合わせ (`"r"` は RGB でも BGR でも赤)。語を先に読むので、`"gray"` は g、r、a、y の文字ではなくグレーのチャネル。整数はメモリ上のチャネル番号のビットマスク (ビット 0 が最初のチャネル)。画像に無いチャネルと、何も選ばない指定は、実行のときにエラーになる。

### `rect`

画素を単位とする矩形。`{"x": 10, "y": 20, "width": 30, "height": 40}`。原点は左上。

## 目次

- 入出力: [`open`](#open), [`decode`](#decode), [`save`](#save), [`encode`](#encode)
- 幾何: [`crop`](#crop), [`copy`](#copy), [`pad`](#pad), [`trim`](#trim), [`flip_vertical`](#flip_vertical), [`flip_horizontal`](#flip_horizontal), [`rotate90`](#rotate90), [`resize`](#resize), [`vertical_join`](#vertical_join)
- 画素の形式と色: [`gray`](#gray), [`to`](#to), [`premultiply`](#premultiply), [`unpremultiply`](#unpremultiply), [`depth`](#depth), [`channel`](#channel), [`split`](#split), [`merge`](#merge), [`color_at`](#color_at), [`color_name_at`](#color_name_at), [`count_color`](#count_color), [`color_run_length`](#color_run_length)
- 階調: [`levels`](#levels), [`gamma`](#gamma), [`brightness_contrast`](#brightness_contrast), [`curves`](#curves), [`auto_level`](#auto_level), [`contrast_stretch`](#contrast_stretch), [`normalize`](#normalize), [`invert`](#invert), [`threshold`](#threshold), [`posterize`](#posterize), [`lut`](#lut)
- 描画: [`draw_rect`](#draw_rect), [`draw_circle`](#draw_circle)
- 統計: [`histogram`](#histogram), [`stats`](#stats)
- テンプレートマッチング: [`find`](#find), [`find_all`](#find_all), [`score_map`](#score_map)
- 列挙: [`layout`](#layout), [`sample_type`](#sample_type), [`gray_weights`](#gray_weights), [`pad_mode`](#pad_mode), [`fit`](#fit), [`filter`](#filter), [`metric`](#metric), [`file_format`](#file_format)

## 入出力

### `open`

画像ファイルを読む。形式はファイル名ではなく中身で判定する。

| | |
|---|---|
| Rust | `miwake::open(path: impl AsRef<Path>) -> Result<Image>`<br>`miwake::open_with(path: impl AsRef<Path>, options: &OpenOptions) -> Result<Image>` |
| Pipeline | 不可 |
| feature | `codec` |

Rust では `gray`、`orient`、`limit_pixels` をまとめて `options` (`&OpenOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `path` | パス | 必須 | 読むファイル。 |
| `gray` | 真偽値 | `false` | グレーで読む (BT.601。アルファは残す)。JPEG は輝度だけを復号する。 |
| `orient` | 真偽値 | `true` | EXIF の向きを画素に反映する。 |
| `limit_pixels` | 整数 | 省略か null: 全体の上限 (MIWAKE_LIMIT_PIXELS、既定 2^28) だけ | 画素数の上限。超える画像は復号せずにエラーにする。全体の上限より緩めることはできない。 |

### `decode`

ファイルの中身のバイト列から画像を読む。形式は中身で判定する。

| | |
|---|---|
| Rust | `miwake::decode(bytes: &[u8]) -> Result<Image>`<br>`miwake::decode_with(bytes: &[u8], options: &OpenOptions) -> Result<Image>` |
| Pipeline | 不可 |
| feature | `codec` |

Rust では `gray`、`orient`、`limit_pixels` をまとめて `options` (`&OpenOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `bytes` | バイト列 | 必須 | 画像ファイルの中身。 |
| `gray` | 真偽値 | `false` | グレーで読む (BT.601。アルファは残す)。JPEG は輝度だけを復号する。 |
| `orient` | 真偽値 | `true` | EXIF の向きを画素に反映する。 |
| `limit_pixels` | 整数 | 省略か null: 全体の上限 (MIWAKE_LIMIT_PIXELS、既定 2^28) だけ | 画素数の上限。超える画像は復号せずにエラーにする。全体の上限より緩めることはできない。 |

### `save`

画像をファイルに書き出す。ICC プロファイルは埋め込む。

| | |
|---|---|
| Rust | `img.save(path: impl AsRef<Path>) -> Result<()>`<br>`img.save_with_sync(path: impl AsRef<Path>, format: Option<FileFormat>, options: &EncodeOptions, sync_new_file: bool) -> Result<()>` |
| Pipeline | 不可 |
| feature | `codec` |

Rust では `quality`、`compression` をまとめて `options` (`&EncodeOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `path` | パス | 必須 | 書き出すファイル。 |
| `format` | [`file_format`](#file_format) | 省略か null: ファイルの拡張子から決める | ファイルの形式。 |
| `quality` | 整数 | 省略か null: 90 | JPEG の品質。90 未満では、色の情報を縦横とも半分の解像度で持つ (4:2:0)。ほかの形式では使わない。範囲: 1 以上 100 以下。 |
| `compression` | 整数 | 省略か null: 符号化器の既定 (6 相当) | PNG の圧縮の強さ。0 は無圧縮、1〜2 は速度優先。3〜9 は zlib-rs で圧縮する。従来の miniz_oxide と比べて写真は速く保存できることが多い。単色の面が多い画像では、3〜6 で容量が増えたり、9 で容量が減る代わりに保存に時間がかかったりする。ほかの形式では使わない。範囲: 0 以上 9 以下。 |
| `sync_new_file` | 真偽値 | `true` | 新規保存時にディスクへの同期を待つ。false ならハードリンクを作れる場合に同期を省く。電源断で画像が欠けたり、遅れて分かる容量不足を検出できなかったりする。置換時は必ず同期する。 |

### `encode`

画像を、指定した形式のファイルの中身 (バイト列) にする。ICC プロファイルは埋め込む。

| | |
|---|---|
| Rust | `img.encode(format: FileFormat) -> Result<Vec<u8>>`<br>`img.encode_with(format: FileFormat, options: &EncodeOptions) -> Result<Vec<u8>>` |
| Pipeline | 不可 |
| feature | `codec` |

Rust では `quality`、`compression` をまとめて `options` (`&EncodeOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `format` | [`file_format`](#file_format) | 必須 | ファイルの形式。 |
| `quality` | 整数 | 省略か null: 90 | JPEG の品質。90 未満では、色の情報を縦横とも半分の解像度で持つ (4:2:0)。ほかの形式では使わない。範囲: 1 以上 100 以下。 |
| `compression` | 整数 | 省略か null: 符号化器の既定 (6 相当) | PNG の圧縮の強さ。0 は無圧縮、1〜2 は速度優先。3〜9 は zlib-rs で圧縮する。従来の miniz_oxide と比べて写真は速く保存できることが多い。単色の面が多い画像では、3〜6 で容量が増えたり、9 で容量が減る代わりに保存に時間がかかったりする。ほかの形式では使わない。範囲: 0 以上 9 以下。 |

## 幾何

### `crop`

矩形を切り出す。結果は元のバッファを共有するビューで、画素はコピーしない。空の矩形と、画像からはみ出す矩形はエラー。

| | |
|---|---|
| Rust | `img.crop(rect: Rect) -> Result<Image>` |
| | `Image` (miwake-core) がもともと持つメソッド。 |
| Pipeline | 可 |

Rust では `x`、`y`、`width`、`height` をまとめて `rect` (`Rect`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `x` | 整数 | 必須 | 左端。単位: 画素。 |
| `y` | 整数 | 必須 | 上端。単位: 画素。 |
| `width` | 整数 | 必須 | 幅。単位: 画素。 |
| `height` | 整数 | 必須 | 高さ。単位: 画素。 |

```json
{"op": "crop", "x": 100, "y": 80, "width": 640, "height": 360}
```

### `copy`

画素を、詰めて並べた新しいバッファにコピーする。小さな切り出しが大きな元画像を抱え続けないようにするときに使う。

| | |
|---|---|
| Rust | `img.copy() -> Image` |
| | `Image` (miwake-core) がもともと持つメソッド。 |
| Pipeline | 不可 |

### `pad`

余白を足す。埋め方は mode で選ぶ (指定した色、端の画素、折り返し)。余白が無ければ入力をそのまま返す。

| | |
|---|---|
| Rust | `img.pad(left: u32, top: u32, right: u32, bottom: u32) -> Result<Image>`<br>`img.pad_with(left: u32, top: u32, right: u32, bottom: u32, mode: PadMode, fill: &[f64]) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `left` | 整数 | `0` | 左に足す画素数。単位: 画素。 |
| `top` | 整数 | `0` | 上に足す画素数。単位: 画素。 |
| `right` | 整数 | `0` | 右に足す画素数。単位: 画素。 |
| `bottom` | 整数 | `0` | 下に足す画素数。単位: 画素。 |
| `mode` | [`pad_mode`](#pad_mode) | `"constant"` | 余白の埋め方。 |
| `fill` | 数の列 | `[0.0]` | constant のときの余白の色。既定は不透明の黒。1 つなら色のチャネルすべてに同じ値を置き、アルファは不透明にする。それ以外はチャネルごとにメモリ上の順 (BGR なら B、G、R) で渡す。ほかの埋め方では使わない。単位: 正規化した値 (0〜1)。 |

```json
{"op": "pad", "left": 8, "top": 8, "right": 8, "bottom": 8, "mode": "edge"}
```

### `trim`

一様な縁を切り落とす。すべてのチャネル (アルファを含む) で背景の色との差が fuzz 以下の画素を背景とみなす。切り出したビューと、入力の座標での矩形を返す。すべてが背景なら左上の 1×1 を返す。

| | |
|---|---|
| Rust | `img.trim() -> Result<(Image, Rect)>`<br>`img.trim_with(fuzz: f64, background: Option<&[f64]>) -> Result<(Image, Rect)>` |
| Pipeline | 不可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `fuzz` | 数 | `0.0` | 背景とみなす、背景の色との差の上限。単位: 正規化した値 (0〜1)。範囲: 0 以上。 |
| `background` | 数の列 | 省略か null: 左上の画素の色 | 背景の色。規則は pad の fill と同じ。単位: 正規化した値 (0〜1)。 |

### `flip_vertical`

上下を反転する。

| | |
|---|---|
| Rust | `img.flip_vertical() -> Image` |
| Pipeline | 可 |

```json
{"op": "flip_vertical"}
```

### `flip_horizontal`

左右を反転する。

| | |
|---|---|
| Rust | `img.flip_horizontal() -> Image` |
| Pipeline | 可 |

```json
{"op": "flip_horizontal"}
```

### `rotate90`

90 度単位で回す。正の回数は時計回り、負は反時計回りで、4 で割った余りで決まる。

| | |
|---|---|
| Rust | `img.rotate90(turns: i32) -> Image` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `turns` | 整数 | `1` | 時計回りに 90 度回す回数。単位: 時計回りの 90 度の回数。 |

```json
{"op": "rotate90", "turns": 3}
```

### `resize`

拡大・縮小する。width と height の片方だけなら、もう片方は縦横比を保つ。両方なら fit に従う。少なくとも片方が要り、0 はエラー。非乗算のアルファを持つ画像は、色にアルファを掛けた値で再標本化する。

| | |
|---|---|
| Rust | `img.resize(options: &ResizeOptions) -> Result<Image>` |
| Pipeline | 可 |

Rust では `width`、`height`、`fit`、`filter`、`linear` をまとめて `options` (`&ResizeOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `width` | 整数 | 省略か null: height から縦横比を保って決める | 出力の幅。単位: 画素。範囲: 1 以上。 |
| `height` | 整数 | 省略か null: width から縦横比を保って決める | 出力の高さ。単位: 画素。範囲: 1 以上。 |
| `fit` | [`fit`](#fit) | `"stretch"` | 幅と高さの両方を指定したときの合わせ方。 |
| `filter` | [`filter`](#filter) | `"lanczos3"` | 再標本化のフィルタ。 |
| `linear` | 真偽値 | `false` | sRGB の値をリニアに直してから計算し、sRGB に戻す。 |

`width` と `height` の少なくとも 1 つが要る。

```json
{"op": "resize", "width": 320}
```

### `vertical_join`

画像を左端にそろえて上から順に連結する。出力は最も広い入力と同じ幅の8 bit RGB。幅の短い行の右側は黒で埋める。

| | |
|---|---|
| Rust | `miwake::vertical_join(images: &[Image]) -> Result<Image>` |
| Pipeline | 不可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `images` | 画像の列 | 必須 | 表示する順に並べた1枚以上の画像。 |

## 画素の形式と色

### `gray`

グレーにする。アルファがあれば残す (結果は GrayA)。グレーの入力はそのまま返す。

| | |
|---|---|
| Rust | `img.gray() -> Result<Image>`<br>`img.gray_with(weights: GrayWeights) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `weights` | [`gray_weights`](#gray_weights) | `"bt601"` | R、G、B の重み。 |

```json
{"op": "gray", "weights": "bt709"}
```

### `to`

チャネルの並びを変える。RGB と BGR の入れ替え、アルファの追加 (不透明) と削除、グレー (BT.601) とカラーの変換を行う。同じ並びならそのまま返す。

| | |
|---|---|
| Rust | `img.to(layout: Layout) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `layout` | [`layout`](#layout) | 必須 | 変換先の並び。 |

```json
{"op": "to", "layout": "bgra"}
```

### `premultiply`

色にアルファを掛けて、乗算済みにする。アルファの無い画像と、すでに乗算済みの画像はそのまま返す。

| | |
|---|---|
| Rust | `img.premultiply() -> Result<Image>` |
| Pipeline | 可 |

```json
{"op": "premultiply"}
```

### `unpremultiply`

乗算済みの色をアルファで割って、非乗算に戻す。アルファが 0 の画素の色は 0 にする。アルファの無い画像と、乗算済みでない画像はそのまま返す。

| | |
|---|---|
| Rust | `img.unpremultiply() -> Result<Image>` |
| Pipeline | 可 |

```json
{"op": "unpremultiply"}
```

### `depth`

サンプルの型を変える。u8 → u16 は v × 257、u16 → u8 は round(v / 257)、整数 → f32 は最大値で割り、f32 → 整数は 0〜1 に収めて丸める (ちょうど半分は切り上げ)。

| | |
|---|---|
| Rust | `img.depth(sample: SampleType) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `type` | [`sample_type`](#sample_type) | 必須 | 変換先のサンプルの型。 |

```json
{"op": "depth", "type": "f32"}
```

### `channel`

1 つのチャネルを Gray の画像として取り出す。番号はメモリ上の順 (BGR の 0 番は青)。

| | |
|---|---|
| Rust | `img.channel(index: usize) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `i` | 整数 | 必須 | メモリ上のチャネルの番号。 |

```json
{"op": "channel", "i": 3}
```

### `split`

チャネルごとの Gray の画像に分ける (メモリ上の順)。

| | |
|---|---|
| Rust | `img.split() -> Vec<Image>` |
| Pipeline | 不可 |

### `merge`

Gray の画像をチャネルごとにメモリ上の順に並べて、1 枚の画像にする (split の逆)。結果は非乗算。

| | |
|---|---|
| Rust | `miwake::merge(planes: &[Image], layout: Layout) -> Result<Image>` |
| Pipeline | 不可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `planes` | 画像の列 | 必須 | 同じ大きさ、同じサンプルの型の Gray の画像。数は layout のチャネル数。 |
| `layout` | [`layout`](#layout) | 必須 | 結果の並び。 |

### `color_at`

点または矩形の平均色を読む。画像と重なる部分を非乗算の8 bit RGBとして読み、チャネルごとの平均の小数部を切り捨てる。アルファは平均から除く。

| | |
|---|---|
| Rust | `img.color_at(x: i32, y: i32) -> Result<String>`<br>`img.color_at_with(x: i32, y: i32, size: (i32, i32), levels: u32) -> Result<String>` |
| Pipeline | 不可 |

Rust では `width`、`height` をまとめて `size` (`(i32, i32)`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `x` | 整数 | 必須 | 左端。 |
| `y` | 整数 | 必須 | 上端。 |
| `width` | 整数 | `1` | 幅 (画素)。 |
| `height` | 整数 | `1` | 高さ (画素)。 |
| `levels` | 整数 | `256` | RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。範囲: 2 以上 256 以下。 |

### `color_name_at`

color_at と同じ平均色に最も近い色名を RGB のユークリッド距離で選ぶ。同距離ならパレットの先頭側を採る。

| | |
|---|---|
| Rust | `img.color_name_at(x: i32, y: i32) -> Result<String>`<br>`img.color_name_at_with(x: i32, y: i32, size: (i32, i32), levels: u32, palette: Option<&[(String, [u8; 3])]>, quiet: bool) -> Result<String>` |
| Pipeline | 不可 |

Rust では `width`、`height` をまとめて `size` (`(i32, i32)`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `x` | 整数 | 必須 | 左端。 |
| `y` | 整数 | 必須 | 上端。 |
| `width` | 整数 | `1` | 幅 (画素)。 |
| `height` | 整数 | `1` | 高さ (画素)。 |
| `levels` | 整数 | `256` | RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。範囲: 2 以上 256 以下。 |
| `palette` | 色名から RGB への順序付き辞書 | 省略か null: 既定の19色 | 色名と RGB 値 (0〜255) の組を優先順に指定する。 |
| `quiet` | 真偽値 | `false` | 色を取得できなかった場合は空文字を返す。 |

### `count_color`

R、G、B のすべてが下限以上かつ上限以下の画素を数える。color_at と同じ非乗算の 8 bit RGB に変換し、アルファは比較しない。各成分の下限は上限以下にする。

| | |
|---|---|
| Rust | `img.count_color(rect: (i32, i32, i32, i32), lower: [u8; 3], upper: [u8; 3]) -> Result<u64>` |
| Pipeline | 不可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `rect` | 符号付きの矩形 | 必須 | (x, y, 幅, 高さ)。各値は符号付き 32 bit の画素数。画像と重なる部分だけを調べる。Python では Rect も使える。 |
| `lower` | 8 bit RGB の組 | 必須 | 下限 (R, G, B)。各値は 0〜255。 |
| `upper` | 8 bit RGB の組 | 必須 | 上限 (R, G, B)。各値は 0〜255。 |

### `color_run_length`

横一列を右に走査し、指定した色名が先頭から何画素続くか返す。不一致の画素か指定した長さで止まる。invert を有効にすると指定色が初めて現れるまでを数える。画像外の画素の色名は空文字。

| | |
|---|---|
| Rust | `img.color_run_length(start: (i32, i32), length: u32, color: &str) -> Result<u32>`<br>`img.color_run_length_with(start: (i32, i32), length: u32, color: &str, invert: bool, levels: u32, palette: Option<&[(String, [u8; 3])]>) -> Result<u32>` |
| Pipeline | 不可 |

Rust では `x`、`y` をまとめて `start` (`(i32, i32)`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `x` | 整数 | 必須 | 左端。 |
| `y` | 整数 | 必須 | 上端。 |
| `length` | 整数 | 必須 | 走査する最大画素数。 |
| `color` | 色名 | 必須 | 比較する色名。 |
| `invert` | 真偽値 | `false` | 指定色と異なる画素が続く間を数える。 |
| `levels` | 整数 | `256` | RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。範囲: 2 以上 256 以下。 |
| `palette` | 色名から RGB への順序付き辞書 | 省略か null: 既定の19色 | 色名と RGB 値 (0〜255) の組を優先順に指定する。 |

## 階調

### `levels`

レベル補正 (ImageMagick の -level に出力の範囲を足したもの)。t = clamp((v - black) / (white - black), 0, 1)、s = t^(1/gamma) として、out_black × (1 - s) + out_white × s にする。white は black より大きく、gamma は正であること。

| | |
|---|---|
| Rust | `img.levels(levels: &Levels) -> Result<Image>`<br>`img.levels_with(levels: &Levels, channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

Rust では `black`、`white`、`gamma`、`out_black`、`out_white` をまとめて `levels` (`&Levels`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `black` | 数 | `0.0` | 入力の黒点。これ以下は out_black になる。単位: 正規化した値 (0〜1)。 |
| `white` | 数 | `1.0` | 入力の白点。これ以上は out_white になる。単位: 正規化した値 (0〜1)。 |
| `gamma` | 数 | `1.0` | ガンマ。1 より大きいと中間調が明るくなる。範囲: 0 より大きい。 |
| `out_black` | 数 | `0.0` | 出力の黒点。単位: 正規化した値 (0〜1)。 |
| `out_white` | 数 | `1.0` | 出力の白点。out_black より小さくてもよい (反転する)。単位: 正規化した値 (0〜1)。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "levels", "black": 0.1, "white": 0.9, "gamma": 1.2}
```

### `gamma`

ガンマ補正。v' = v^(1/g)。g が 1 より大きいと中間調が明るくなる。f32 の画像では、1 を超える値もそのまま式に通す。負の値は符号を保って v' = -(-v)^(1/g) とする。

| | |
|---|---|
| Rust | `img.gamma(g: f64) -> Result<Image>`<br>`img.gamma_with(g: f64, channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `g` | 数 | 必須 | ガンマ。範囲: 0 より大きい。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "gamma", "g": 2.2}
```

### `brightness_contrast`

明るさとコントラスト。式は ImageMagick 7.1.2-36 の -brightness-contrast (BrightnessContrastImage) と同じ (引数はその百分率を 100 で割ったもの)。傾きは contrast が負なら 1 + contrast、それ以外は 1 / (1 - contrast) (1 では 1e14) で、v' = 傾き × (v - 0.5 + brightness) + 0.5。明るさにも傾きが掛かる。contrast が 0 なら、明るさを足すだけ。整数の画像は最近接 (ちょうど半分は切り上げ) に丸めて範囲に収め、f32 の画像は収めない。

| | |
|---|---|
| Rust | `img.brightness_contrast(brightness: f64, contrast: f64) -> Result<Image>`<br>`img.brightness_contrast_with(brightness: f64, contrast: f64, channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `brightness` | 数 | `0.0` | 明るさ。範囲: -1 以上 1 以下。 |
| `contrast` | 数 | `0.0` | コントラスト。範囲: -1 以上 1 以下。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "brightness_contrast", "brightness": 0.1, "contrast": 0.2}
```

### `curves`

点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる。点は x で並べ替える。2 点以上が要り、x は重複できない。最初の点より左と最後の点より右は平らに延ばす。

| | |
|---|---|
| Rust | `img.curves(points: &[(f64, f64)]) -> Result<Image>`<br>`img.curves_with(points: &[(f64, f64)], channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `points` | `[x, y]` の列 | 必須 | 制御点 (x, y)。単位: 正規化した値 (0〜1)。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "curves", "points": [[0, 0], [0.5, 0.6], [1, 1]]}
```

### `auto_level`

対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす。チャネル間の釣り合いは保つ。一様な画像はそのまま返す。

| | |
|---|---|
| Rust | `img.auto_level() -> Result<Image>`<br>`img.auto_level_with(channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "auto_level"}
```

### `contrast_stretch`

コントラストを引き伸ばす (ImageMagick の -contrast-stretch)。暗い側と明るい側から指定の割合の画素を飽和させ、残りを 0〜1 に引き伸ばす。black + white は 1 未満であること。

| | |
|---|---|
| Rust | `img.contrast_stretch(black: f64, white: f64) -> Result<Image>`<br>`img.contrast_stretch_with(black: f64, white: f64, channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `black` | 数 | `0.0` | 黒に飽和させる画素の割合。単位: 画素の割合。範囲: 0 以上。 |
| `white` | 数 | `0.0` | 白に飽和させる画素の割合。単位: 画素の割合。範囲: 0 以上。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "contrast_stretch", "black": 0.01, "white": 0.01}
```

### `normalize`

black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ)。この割合は Pipeline の v1 で固定する。

| | |
|---|---|
| Rust | `img.normalize() -> Result<Image>`<br>`img.normalize_with(channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "normalize"}
```

### `invert`

反転する。v' = 1 - v (整数は最大値 - v)。

| | |
|---|---|
| Rust | `img.invert() -> Result<Image>`<br>`img.invert_with(channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "invert"}
```

### `threshold`

2 値化する。value より大きい値は最大値 (f32 は 1)、それ以外は 0 にする。

| | |
|---|---|
| Rust | `img.threshold(value: f64) -> Result<Image>`<br>`img.threshold_with(value: f64, channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `value` | 数 | 必須 | しきい値。単位: 正規化した値 (0〜1)。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "threshold", "value": 0.5}
```

### `posterize`

各チャネルを levels 段に減らす。L = levels として round(v × (L - 1)) / (L - 1) を求める。f32 の画像では、計算の前に v を 0〜1 に収める。

| | |
|---|---|
| Rust | `img.posterize(levels: u32) -> Result<Image>`<br>`img.posterize_with(levels: u32, channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `levels` | 整数 | 必須 | 段の数。範囲: 2 以上。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "posterize", "levels": 4}
```

### `lut`

0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間)。0 より小さい入力と 1 より大きい入力は端の値になる。表は対象のチャネルすべてに共通。

| | |
|---|---|
| Rust | `img.lut(table: &[f64]) -> Result<Image>`<br>`img.lut_with(table: &[f64], channels: Channels) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `table` | 数の列 | 必須 | 出力の値。単位: 正規化した値 (0〜1)。 |
| `channels` | [`channels`](#channels) | `"color"` | 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。 |

```json
{"op": "lut", "table": [0, 0.2, 1]}
```

## 描画

### `draw_rect`

矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす)。画像の外にはみ出す部分は切り捨てる。画素は混ぜずに置き換える。

| | |
|---|---|
| Rust | `img.draw_rect(rect: Rect, color: &[f64]) -> Result<Image>`<br>`img.draw_rect_with(rect: Rect, color: &[f64], thickness: u32) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `rect` | [`rect`](#rect) | 必須 | 描く矩形。空の矩形はエラー。 |
| `color` | 数の列 | 必須 | 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。単位: 正規化した値 (0〜1)。 |
| `thickness` | 整数 | `1` | 線の太さ。単位: 画素。範囲: 1 以上。 |

```json
{"op": "draw_rect", "rect": {"x": 10, "y": 10, "width": 50, "height": 30}, "color": [1, 0, 0], "thickness": 2}
```

### `draw_circle`

円の輪郭を半径の内側に描く。中心からの距離が「半径から線幅を引いた値」より大きく半径以下の画素を置き換える。線幅が半径以上なら円を塗りつぶす。中心を動かさず、画像の外にはみ出す部分だけを切り捨てる。

| | |
|---|---|
| Rust | `img.draw_circle(center: (u64, u64), radius: u32, color: &[f64]) -> Result<Image>`<br>`img.draw_circle_with(center: (u64, u64), radius: u32, color: &[f64], thickness: u32) -> Result<Image>` |
| Pipeline | 可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `center` | 画素の座標 `[x, y]` | 必須 | 中心の画素の座標 (x, y)。どちらも非負の整数。照合結果の center_pixel をそのまま使える。 |
| `radius` | 整数 | 必須 | 外側の半径。単位: 画素。範囲: 1 以上。 |
| `color` | 数の列 | 必須 | 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。単位: 正規化した値 (0〜1)。 |
| `thickness` | 整数 | `1` | 線の太さ。単位: 画素。範囲: 1 以上。 |

```json
{"op": "draw_circle", "center": [30, 20], "radius": 12, "color": [1, 0, 0], "thickness": 3}
```

## 統計

### `histogram`

チャネルごとのヒストグラムを数える。0〜1 (正規化した値) を bins 等分する。u8 で 256 ビンなら値がそのままビンの番号になる。NaN は数えない。

| | |
|---|---|
| Rust | `img.histogram() -> Result<Histogram>`<br>`img.histogram_with(bins: usize) -> Result<Histogram>` |
| Pipeline | 不可 |

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `bins` | 整数 | `256` | ビンの数。範囲: 1 以上 1048576 以下。 |

### `stats`

チャネルごとの最小値、最大値、平均、標準偏差、中央値。整数の画像は 0〜1 に正規化した値、f32 の画像は生の値で、NaN を除いて数える。

| | |
|---|---|
| Rust | `img.stats() -> Result<Vec<ChannelStats>>` |
| Pipeline | 不可 |

## テンプレートマッチング

### `find`

テンプレートの最良の 1 件を探す。しきい値を満たす位置が無ければ無し。しきい値なし (null) なら最良の位置を必ず返す。

| | |
|---|---|
| Rust | `img.find(template: &Image) -> Result<Option<Match>>`<br>`img.find_with(template: &Image, options: &MatchOptions) -> Result<Option<Match>>` |
| Pipeline | 不可 |
| feature | `match` |

Rust では `metric`、`threshold`、`tolerance`、`roi`、`mask`、`deadline` をまとめて `options` (`&MatchOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `template` | 画像 | 必須 | 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。 |
| `metric` | [`metric`](#metric) | `"auto"` | 指標。 |
| `threshold` | 数 | 省略: 指標の既定。zncc、ncc、sad_normed は 0.8、pixel と pixel_rms は 0.95、exact は 1、auto は選んだ指標の値、ほかの指標は指定が要る。null: しきい値なし。スコアによらず最良の位置を返す | 一致とみなすスコアの境 (大きいほど良い指標では以上、小さいほど良い指標では以下)。Rust では `Threshold` で、省略は `Threshold::Default`、null は `Threshold::Off`、値は `Threshold::Value(v)`。 |
| `tolerance` | 数 | `0.0` | exact で許す、要素ごとの差 (最大値に対する比。最大値は u8 が 255、u16 が 65535、f32 が 1)。差 / 最大値 ≤ tolerance なら一致 (tolerance × 最大値 を丸めない)。単位: 正規化した値 (0〜1)。範囲: 0 以上。 |
| `roi` | [`rect`](#rect) | 省略か null: 画像全体 | 探す範囲。結果の座標は画像全体が基準。 |
| `mask` | マスク | `"alpha"` | "alpha" ではテンプレートのアルファが正の画素 (アルファがなければ全画素)、"off" では全画素を使う。マスク画像はテンプレートと同じ大きさにし、グレーかいずれかの色チャネルが正の画素を使う。マスク画像のアルファは無視する。f32 の負の値と NaN は条件を満たさない。 |
| `deadline` | 秒 (数) | 省略か null: 制限なし | 制限時間。呼び出した時点から数える。超えたらどの段階でも止めて TimeLimit のエラーにし、途中までの結果は返さない。中止の合図が立っていればそちらが先。単位: 秒。範囲: 0 以上。 |

### `find_all`

しきい値を満たす全件を NMS で重なりを除き、良い順に並べて返す。

| | |
|---|---|
| Rust | `img.find_all(template: &Image) -> Result<Vec<Match>>`<br>`img.find_all_with(template: &Image, options: &MatchOptions) -> Result<Vec<Match>>` |
| Pipeline | 不可 |
| feature | `match` |

Rust では `metric`、`threshold`、`tolerance`、`roi`、`mask`、`max_overlap`、`limit`、`deadline` をまとめて `options` (`&MatchOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `template` | 画像 | 必須 | 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。 |
| `metric` | [`metric`](#metric) | `"auto"` | 指標。 |
| `threshold` | 数 | 省略: 指標の既定。zncc、ncc、sad_normed は 0.8、pixel と pixel_rms は 0.95、exact は 1、auto は選んだ指標の値、ほかの指標は指定が要る。null: スコアによらずすべての位置を候補にし、重なりの除去と `limit` だけで絞る | 一致とみなすスコアの境 (大きいほど良い指標では以上、小さいほど良い指標では以下)。Rust では `Threshold` で、省略は `Threshold::Default`、null は `Threshold::Off`、値は `Threshold::Value(v)`。 |
| `tolerance` | 数 | `0.0` | exact で許す、要素ごとの差 (最大値に対する比。最大値は u8 が 255、u16 が 65535、f32 が 1)。差 / 最大値 ≤ tolerance なら一致 (tolerance × 最大値 を丸めない)。単位: 正規化した値 (0〜1)。範囲: 0 以上。 |
| `roi` | [`rect`](#rect) | 省略か null: 画像全体 | 探す範囲。結果の座標は画像全体が基準。 |
| `mask` | マスク | `"alpha"` | "alpha" ではテンプレートのアルファが正の画素 (アルファがなければ全画素)、"off" では全画素を使う。マスク画像はテンプレートと同じ大きさにし、グレーかいずれかの色チャネルが正の画素を使う。マスク画像のアルファは無視する。f32 の負の値と NaN は条件を満たさない。 |
| `max_overlap` | 数 | `0.3` | NMS で残す重なりの上限。1 以上なら NMS をかけない。単位: IoU。範囲: 0 以上。 |
| `limit` | 整数 | 省略か null: 無制限 | 返す件数の上限 (良い順)。 |
| `deadline` | 秒 (数) | 省略か null: 制限なし | 制限時間。呼び出した時点から数える。超えたらどの段階でも止めて TimeLimit のエラーにし、途中までの結果は返さない。中止の合図が立っていればそちらが先。単位: 秒。範囲: 0 以上。 |

### `score_map`

全位置のスコアを (W - w + 1) × (H - h + 1) の Gray の f32 画像で返す (roi があればその範囲の大きさ)。

| | |
|---|---|
| Rust | `img.score_map(template: &Image) -> Result<Image>`<br>`img.score_map_with(template: &Image, options: &MatchOptions) -> Result<Image>` |
| Pipeline | 不可 |
| feature | `match` |

Rust では `metric`、`tolerance`、`roi`、`mask`、`deadline` をまとめて `options` (`&MatchOptions`) で渡す。

| 引数 | 型 | 既定 | 説明 |
|---|---|---|---|
| `template` | 画像 | 必須 | 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。 |
| `metric` | [`metric`](#metric) | `"auto"` | 指標。 |
| `tolerance` | 数 | `0.0` | exact で許す、要素ごとの差 (最大値に対する比。最大値は u8 が 255、u16 が 65535、f32 が 1)。差 / 最大値 ≤ tolerance なら一致 (tolerance × 最大値 を丸めない)。単位: 正規化した値 (0〜1)。範囲: 0 以上。 |
| `roi` | [`rect`](#rect) | 省略か null: 画像全体 | 探す範囲。結果の座標は画像全体が基準。 |
| `mask` | マスク | `"alpha"` | "alpha" ではテンプレートのアルファが正の画素 (アルファがなければ全画素)、"off" では全画素を使う。マスク画像はテンプレートと同じ大きさにし、グレーかいずれかの色チャネルが正の画素を使う。マスク画像のアルファは無視する。f32 の負の値と NaN は条件を満たさない。 |
| `deadline` | 秒 (数) | 省略か null: 制限なし | 制限時間。呼び出した時点から数える。超えたらどの段階でも止めて TimeLimit のエラーにし、途中までの結果は返さない。中止の合図が立っていればそちらが先。単位: 秒。範囲: 0 以上。 |

## 列挙

### `layout`

チャネルの並び。メモリはインターリーブ。

| 値 | 説明 |
|---|---|
| `gray` | グレー。 |
| `graya` | グレーとアルファ。 |
| `rgb` | 赤、緑、青。 |
| `rgba` | 赤、緑、青、アルファ。 |
| `bgr` | 青、緑、赤 (OpenCV)。 |
| `bgra` | 青、緑、赤、アルファ。 |

### `sample_type`

サンプルの型。

| 値 | 説明 |
|---|---|
| `u8` | 0〜255。 |
| `u16` | 0〜65535。 |
| `f32` | 公称の範囲は 0.0〜1.0。範囲外の値も保持する。 |

### `gray_weights`

グレー化の重み。

| 値 | 説明 |
|---|---|
| `bt601` | ITU-R BT.601 (0.299, 0.587, 0.114)。u8 と u16 の結果は OpenCV の COLOR_RGB2GRAY と一致する。 |
| `bt709` | ITU-R BT.709 (0.2126, 0.7152, 0.0722)。 |
| `average` | R、G、B の平均。 |

### `pad_mode`

pad の余白の埋め方。

| 値 | 説明 |
|---|---|
| `constant` | 指定した色 (fill)。 |
| `edge` | 端の画素を延ばす (OpenCV の BORDER_REPLICATE)。 |
| `reflect` | 端の画素を軸に折り返す。端の画素は繰り返さない (OpenCV の BORDER_REFLECT_101)。 |

### `fit`

resize で幅と高さの両方を指定したときの合わせ方。

| 値 | 説明 |
|---|---|
| `stretch` | 指定した大きさにそのまま引き伸ばす (縦横比は保たない)。 |
| `contain` | 縦横比を保ち、枠に収まる最大の大きさにする。 |
| `cover` | 縦横比を保ち、枠を覆う最小の大きさにしてから、中央を枠の大きさで切り出す。 |

### `filter`

再標本化のフィルタ。

| 値 | 説明 |
|---|---|
| `nearest` | 最近傍。 |
| `box` | 箱 (台 0.5)。縮小では、出力画素と重なる面積に応じて入力画素を加重平均する。 |
| `bilinear` | 双線形 (三角、台 1)。 |
| `bicubic` | 双 3 次 (Catmull-Rom、a = -0.5、台 2)。 |
| `mitchell` | Mitchell-Netravali (B = C = 1/3、台 2)。 |
| `lanczos3` | Lanczos (3 ローブ、台 3)。 |

### `metric`

照合の指標。複数のチャネルでは全チャネルの和で 1 つのスコアを出す。

| 値 | 説明 |
|---|---|
| `auto` | 有効画素が256個以下、またはチャネル内の RMS コントラストが 2/255 以下なら pixel、それ以外は zncc。 |
| `pixel` | 全画素・全色成分の最大絶対差を公称最大値で割り、1 から引いた値。スコアが同じ位置は、差の二乗の平均が小さいほうを先にする。 |
| `pixel_rms` | 最大絶対差と、差の二乗平均平方根 (RMS) の 3 倍の、小さいほうを公称最大値で割り、1 から引いた値。少数の要素に差が集中していても、窓全体の二乗誤差が小さければ高いスコアになる。pixel より低くなることはなく、スコアが同じ位置の順は pixel と同じ。 |
| `zncc` | 平均を引いた正規化相互相関 (OpenCV の TM_CCOEFF_NORMED)。-1〜1、大きいほど良い。 |
| `ncc` | 正規化相互相関 (TM_CCORR_NORMED)。0〜1 (f32 の画像に負の値があれば -1〜1)、大きいほど良い。 |
| `ssd` | 差の二乗和 (TM_SQDIFF)。小さいほど良い。 |
| `ssd_normed` | 正規化した差の二乗和 (TM_SQDIFF_NORMED)。0 以上で上限なし (分母が 0 なら 1)、小さいほど良い。 |
| `ccorr` | 相互相関 (TM_CCORR)。0 以上 (f32 の画像に負の値があれば負にもなる)、大きいほど良い。 |
| `ccoeff` | 平均を引いた相互相関 (TM_CCOEFF)。大きいほど良い。 |
| `sad` | 差の絶対値の和。小さいほど良い。 |
| `sad_normed` | 1 - SAD / (最大値 × 要素数)。最大値は u8 が 255、u16 が 65535、f32 が 1。0〜1 (f32 の画像に 0〜1 の外の値があれば 0 より小さくもなる)、大きいほど良い。 |
| `exact` | すべての要素で 差 / 最大値 ≤ tolerance なら 1 (最大値は sad_normed と同じ)、そうでなければ 0。 |

### `file_format`

画像ファイルの形式。

| 値 | 説明 |
|---|---|
| `png` | PNG はアルファとグレーを保つ。16 ビットでも保存できる。 |
| `jpeg` | JPEG はグレーを保ち、背景に合成せずにアルファを捨てる。Python で黒い背景に合成するには `img.premultiply().to("rgb")` を保存する。8 ビットのみ。 |
| `webp` | WebP は可逆で書き出し、アルファを保つ。グレーは読み直すと RGB または RGBA になる。8 ビットのみ。 |
| `bmp` | BMP はアルファを保つ。グレーは読み直すと RGB または RGBA になる。8 ビットのみ。 |
