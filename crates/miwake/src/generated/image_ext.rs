// `cargo xtask codegen` が生成した。手で書き換えない。
// 元は xtask/src/ops/ の操作の宣言。

/// 画像の操作のメソッド。`use miwake::prelude::*;` で使えるようになる。
///
/// `name(必須の引数)` は省略できる引数を既定値にした形、`name_with(すべての引数)` は
/// すべてを指定する形で、省略できる引数がある操作にだけある。
/// 保存の全引数は `save_with_sync` で指定する。どのメソッドも実装の
/// クレートの関数をそのまま呼ぶ。miwake の外では実装できない。
pub trait ImageExt: super::sealed::Sealed {
    /// 画像をファイルに書き出す。
    ///
    /// ICC プロファイルは埋め込む。
    ///
    /// - `path`: 書き出すファイル。
    ///
    /// 省略した引数は既定値になる (`format` は `None`、`options` は `&EncodeOptions::default()`、`sync_new_file` は `true`)。すべての引数を取る形は [`save_with_sync`](Self::save_with_sync)。
    ///
    /// 実装は [`miwake_codec::write_file_with_sync`]。
    #[cfg(feature = "codec")]
    fn save(&self, path: impl AsRef<std::path::Path>) -> miwake_core::Result<()>;

    /// 形式と圧縮方法を指定して保存する。新規保存でも同期を待つ。
    #[cfg(feature = "codec")]
    fn save_with(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<miwake_codec::FileFormat>,
        options: &miwake_codec::EncodeOptions,
    ) -> miwake_core::Result<()> {
        self.save_with_sync(path, format, options, true)
    }

    /// 画像をファイルに書き出す。
    ///
    /// ICC プロファイルは埋め込む。
    ///
    /// - `path`: 書き出すファイル。
    /// - `format`: ファイルの形式。
    /// - `options`: `quality`、`compression` をまとめた値。
    /// - `sync_new_file`: 新規保存時にディスクへの同期を待つ。false ならハードリンクを作れる場合に同期を省く。電源断で画像が欠けたり、遅れて分かる容量不足を検出できなかったりする。置換時は必ず同期する。
    ///
    /// 省略できる引数を既定値にする形は [`save`](Self::save)。
    ///
    /// 実装は [`miwake_codec::write_file_with_sync`]。
    #[cfg(feature = "codec")]
    fn save_with_sync(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<miwake_codec::FileFormat>,
        options: &miwake_codec::EncodeOptions,
        sync_new_file: bool,
    ) -> miwake_core::Result<()>;

    /// 画像を、指定した形式のファイルの中身 (バイト列) にする。
    ///
    /// ICC プロファイルは埋め込む。
    ///
    /// - `format`: ファイルの形式。
    ///
    /// 省略した引数は既定値になる (`options` は `&EncodeOptions::default()`)。すべての引数を取る形は [`encode_with`](Self::encode_with)。
    ///
    /// 戻り値はファイルの中身。
    ///
    /// 実装は [`miwake_codec::encode`]。
    #[cfg(feature = "codec")]
    fn encode(&self, format: miwake_codec::FileFormat) -> miwake_core::Result<Vec<u8>>;

    /// 画像を、指定した形式のファイルの中身 (バイト列) にする。
    ///
    /// ICC プロファイルは埋め込む。
    ///
    /// - `format`: ファイルの形式。
    /// - `options`: `quality`、`compression` をまとめた値。
    ///
    /// 省略できる引数を既定値にする形は [`encode`](Self::encode)。
    ///
    /// 戻り値はファイルの中身。
    ///
    /// 実装は [`miwake_codec::encode`]。
    #[cfg(feature = "codec")]
    fn encode_with(
        &self,
        format: miwake_codec::FileFormat,
        options: &miwake_codec::EncodeOptions,
    ) -> miwake_core::Result<Vec<u8>>;

    /// 余白を足す。
    ///
    /// 埋め方は mode で選ぶ (指定した色、端の画素、折り返し)。余白が無ければ入力をそのまま返す。
    ///
    /// - `left`: 左に足す画素数。
    /// - `top`: 上に足す画素数。
    /// - `right`: 右に足す画素数。
    /// - `bottom`: 下に足す画素数。
    ///
    /// 省略した引数は既定値になる (`mode` は `PadMode::Constant`、`fill` は `&[0.0]`)。すべての引数を取る形は [`pad_with`](Self::pad_with)。
    ///
    /// 実装は [`miwake_ops::geometry::pad`]。
    fn pad(
        &self,
        left: u32,
        top: u32,
        right: u32,
        bottom: u32,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 余白を足す。
    ///
    /// 埋め方は mode で選ぶ (指定した色、端の画素、折り返し)。余白が無ければ入力をそのまま返す。
    ///
    /// - `left`: 左に足す画素数。
    /// - `top`: 上に足す画素数。
    /// - `right`: 右に足す画素数。
    /// - `bottom`: 下に足す画素数。
    /// - `mode`: 余白の埋め方。
    /// - `fill`: constant のときの余白の色。既定は不透明の黒。1 つなら色のチャネルすべてに同じ値を置き、アルファは不透明にする。それ以外はチャネルごとにメモリ上の順 (BGR なら B、G、R) で渡す。ほかの埋め方では使わない。
    ///
    /// 省略できる引数を既定値にする形は [`pad`](Self::pad)。
    ///
    /// 実装は [`miwake_ops::geometry::pad`]。
    fn pad_with(
        &self,
        left: u32,
        top: u32,
        right: u32,
        bottom: u32,
        mode: miwake_ops::geometry::PadMode,
        fill: &[f64],
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 一様な縁を切り落とす。
    ///
    /// すべてのチャネル (アルファを含む) で背景の色との差が fuzz 以下の画素を背景とみなす。切り出したビューと、入力の座標での矩形を返す。すべてが背景なら左上の 1×1 を返す。
    ///
    /// 省略した引数は既定値になる (`fuzz` は `0.0`、`background` は `None`)。すべての引数を取る形は [`trim_with`](Self::trim_with)。
    ///
    /// 戻り値は切り出したビューと、入力の座標での矩形。
    ///
    /// 実装は [`miwake_ops::geometry::trim`]。
    fn trim(&self) -> miwake_core::Result<(miwake_core::Image, miwake_core::Rect)>;

    /// 一様な縁を切り落とす。
    ///
    /// すべてのチャネル (アルファを含む) で背景の色との差が fuzz 以下の画素を背景とみなす。切り出したビューと、入力の座標での矩形を返す。すべてが背景なら左上の 1×1 を返す。
    ///
    /// - `fuzz`: 背景とみなす、背景の色との差の上限。
    /// - `background`: 背景の色。規則は pad の fill と同じ。
    ///
    /// 省略できる引数を既定値にする形は [`trim`](Self::trim)。
    ///
    /// 戻り値は切り出したビューと、入力の座標での矩形。
    ///
    /// 実装は [`miwake_ops::geometry::trim`]。
    fn trim_with(
        &self,
        fuzz: f64,
        background: Option<&[f64]>,
    ) -> miwake_core::Result<(miwake_core::Image, miwake_core::Rect)>;

    /// 上下を反転する。
    ///
    /// 実装は [`miwake_ops::geometry::flip_vertical`]。
    fn flip_vertical(&self) -> miwake_core::Image;

    /// 左右を反転する。
    ///
    /// 実装は [`miwake_ops::geometry::flip_horizontal`]。
    fn flip_horizontal(&self) -> miwake_core::Image;

    /// 90 度単位で回す。
    ///
    /// 正の回数は時計回り、負は反時計回りで、4 で割った余りで決まる。
    ///
    /// - `turns`: 時計回りに 90 度回す回数。
    ///
    /// 実装は [`miwake_ops::geometry::rotate90`]。
    fn rotate90(&self, turns: i32) -> miwake_core::Image;

    /// 拡大・縮小する。
    ///
    /// width と height の片方だけなら、もう片方は縦横比を保つ。両方なら fit に従う。少なくとも片方が要り、0 はエラー。非乗算のアルファを持つ画像は、色にアルファを掛けた値で再標本化する。
    ///
    /// - `options`: `width`、`height`、`fit`、`filter`、`linear` をまとめた値。
    ///
    /// 実装は [`miwake_ops::resize::resize`]。
    fn resize(
        &self,
        options: &miwake_ops::resize::ResizeOptions,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// グレーにする。
    ///
    /// アルファがあれば残す (結果は GrayA)。グレーの入力はそのまま返す。
    ///
    /// 省略した引数は既定値になる (`weights` は `GrayWeights::Bt601`)。すべての引数を取る形は [`gray_with`](Self::gray_with)。
    ///
    /// 実装は [`miwake_ops::color::gray`]。
    fn gray(&self) -> miwake_core::Result<miwake_core::Image>;

    /// グレーにする。
    ///
    /// アルファがあれば残す (結果は GrayA)。グレーの入力はそのまま返す。
    ///
    /// - `weights`: R、G、B の重み。
    ///
    /// 省略できる引数を既定値にする形は [`gray`](Self::gray)。
    ///
    /// 実装は [`miwake_ops::color::gray`]。
    fn gray_with(
        &self,
        weights: miwake_ops::color::GrayWeights,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// チャネルの並びを変える。
    ///
    /// RGB と BGR の入れ替え、アルファの追加 (不透明) と削除、グレー (BT.601) とカラーの変換を行う。同じ並びならそのまま返す。
    ///
    /// - `layout`: 変換先の並び。
    ///
    /// 実装は [`miwake_ops::color::to_layout`]。
    fn to(&self, layout: miwake_core::Layout) -> miwake_core::Result<miwake_core::Image>;

    /// 色にアルファを掛けて、乗算済みにする。
    ///
    /// アルファの無い画像と、すでに乗算済みの画像はそのまま返す。
    ///
    /// 実装は [`miwake_ops::color::premultiply`]。
    fn premultiply(&self) -> miwake_core::Result<miwake_core::Image>;

    /// 乗算済みの色をアルファで割って、非乗算に戻す。
    ///
    /// アルファが 0 の画素の色は 0 にする。アルファの無い画像と、乗算済みでない画像はそのまま返す。
    ///
    /// 実装は [`miwake_ops::color::unpremultiply`]。
    fn unpremultiply(&self) -> miwake_core::Result<miwake_core::Image>;

    /// サンプルの型を変える。
    ///
    /// u8 → u16 は v × 257、u16 → u8 は round(v / 257)、整数 → f32 は最大値で割り、f32 → 整数は 0〜1 に収めて丸める (ちょうど半分は切り上げ)。
    ///
    /// - `sample`: 変換先のサンプルの型。
    ///
    /// 実装は [`miwake_ops::color::depth`]。
    fn depth(&self, sample: miwake_core::SampleType) -> miwake_core::Result<miwake_core::Image>;

    /// 1 つのチャネルを Gray の画像として取り出す。
    ///
    /// 番号はメモリ上の順 (BGR の 0 番は青)。
    ///
    /// - `index`: メモリ上のチャネルの番号。
    ///
    /// 実装は [`miwake_ops::color::channel`]。
    fn channel(&self, index: usize) -> miwake_core::Result<miwake_core::Image>;

    /// チャネルごとの Gray の画像に分ける (メモリ上の順)。
    ///
    /// 戻り値はチャネルごとの Gray の画像。
    ///
    /// 実装は [`miwake_ops::color::split`]。
    fn split(&self) -> Vec<miwake_core::Image>;

    /// 点または矩形の平均色を読む。
    ///
    /// 画像と重なる部分を非乗算の8 bit RGBとして読み、チャネルごとの平均の小数部を切り捨てる。アルファは平均から除く。
    ///
    /// - `x`: 左端。
    /// - `y`: 上端。
    ///
    /// 省略した引数は既定値になる (`size` は `(1, 1)`、`levels` は `256`)。すべての引数を取る形は [`color_at_with`](Self::color_at_with)。
    ///
    /// 戻り値は大文字の #RRGGBB。画像と重なる画素がなければ空文字。
    ///
    /// 実装は [`miwake_ops::sample_color::color_at`]。
    fn color_at(&self, x: i32, y: i32) -> miwake_core::Result<String>;

    /// 点または矩形の平均色を読む。
    ///
    /// 画像と重なる部分を非乗算の8 bit RGBとして読み、チャネルごとの平均の小数部を切り捨てる。アルファは平均から除く。
    ///
    /// - `x`: 左端。
    /// - `y`: 上端。
    /// - `size`: `width`、`height` をまとめた値。
    /// - `levels`: RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。
    ///
    /// 省略できる引数を既定値にする形は [`color_at`](Self::color_at)。
    ///
    /// 戻り値は大文字の #RRGGBB。画像と重なる画素がなければ空文字。
    ///
    /// 実装は [`miwake_ops::sample_color::color_at`]。
    fn color_at_with(
        &self,
        x: i32,
        y: i32,
        size: (i32, i32),
        levels: u32,
    ) -> miwake_core::Result<String>;

    #[doc(hidden)]
    #[deprecated(note = "use color_at")]
    fn get_pixel_color(&self, x: i32, y: i32) -> miwake_core::Result<String> {
        self.color_at(x, y)
    }

    #[doc(hidden)]
    #[deprecated(note = "use color_at_with")]
    fn get_pixel_color_with(
        &self,
        x: i32,
        y: i32,
        size: (i32, i32),
        levels: u32,
    ) -> miwake_core::Result<String> {
        self.color_at_with(x, y, size, levels)
    }

    /// color_at と同じ平均色に最も近い色名を RGB のユークリッド距離で選ぶ。
    ///
    /// 同距離ならパレットの先頭側を採る。
    ///
    /// - `x`: 左端。
    /// - `y`: 上端。
    ///
    /// 省略した引数は既定値になる (`size` は `(1, 1)`、`levels` は `256`、`palette` は `None`、`quiet` は `false`)。すべての引数を取る形は [`color_name_at_with`](Self::color_name_at_with)。
    ///
    /// 戻り値は色名。空の領域は空文字。
    ///
    /// 実装は [`miwake_ops::sample_color::color_name_at`]。
    fn color_name_at(&self, x: i32, y: i32) -> miwake_core::Result<String>;

    /// color_at と同じ平均色に最も近い色名を RGB のユークリッド距離で選ぶ。
    ///
    /// 同距離ならパレットの先頭側を採る。
    ///
    /// - `x`: 左端。
    /// - `y`: 上端。
    /// - `size`: `width`、`height` をまとめた値。
    /// - `levels`: RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。
    /// - `palette`: 色名と RGB 値 (0〜255) の組を優先順に指定する。
    /// - `quiet`: 色を取得できなかった場合は空文字を返す。
    ///
    /// 省略できる引数を既定値にする形は [`color_name_at`](Self::color_name_at)。
    ///
    /// 戻り値は色名。空の領域は空文字。
    ///
    /// 実装は [`miwake_ops::sample_color::color_name_at`]。
    fn color_name_at_with(
        &self,
        x: i32,
        y: i32,
        size: (i32, i32),
        levels: u32,
        palette: Option<&[(String, [u8; 3])]>,
        quiet: bool,
    ) -> miwake_core::Result<String>;

    #[doc(hidden)]
    #[deprecated(note = "use color_name_at")]
    fn get_pixel_color_label(&self, x: i32, y: i32) -> miwake_core::Result<String> {
        self.color_name_at(x, y)
    }

    #[doc(hidden)]
    #[deprecated(note = "use color_name_at_with")]
    fn get_pixel_color_label_with(
        &self,
        x: i32,
        y: i32,
        size: (i32, i32),
        levels: u32,
        palette: Option<&[(String, [u8; 3])]>,
        quiet: bool,
    ) -> miwake_core::Result<String> {
        self.color_name_at_with(x, y, size, levels, palette, quiet)
    }

    /// R、G、B のすべてが下限以上かつ上限以下の画素を数える。
    ///
    /// color_at と同じ非乗算の 8 bit RGB に変換し、アルファは比較しない。各成分の下限は上限以下にする。
    ///
    /// - `rect`: (x, y, 幅, 高さ)。各値は符号付き 32 bit の画素数。画像と重なる部分だけを調べる。Python では Rect も使える。
    /// - `lower`: 下限 (R, G, B)。各値は 0〜255。
    /// - `upper`: 上限 (R, G, B)。各値は 0〜255。
    ///
    /// 戻り値は条件に合う画素数。画像と重なる画素がなければ 0。
    ///
    /// 実装は [`miwake_ops::sample_color::count_color`]。
    fn count_color(
        &self,
        rect: (i32, i32, i32, i32),
        lower: [u8; 3],
        upper: [u8; 3],
    ) -> miwake_core::Result<u64>;

    /// 横一列を右に走査し、指定した色名が先頭から何画素続くか返す。
    ///
    /// 不一致の画素か指定した長さで止まる。invert を有効にすると指定色が初めて現れるまでを数える。画像外の画素の色名は空文字。
    ///
    /// - `start`: `x`、`y` をまとめた値。
    /// - `length`: 走査する最大画素数。
    /// - `color`: 比較する色名。
    ///
    /// 省略した引数は既定値になる (`invert` は `false`、`levels` は `256`、`palette` は `None`)。すべての引数を取る形は [`color_run_length_with`](Self::color_run_length_with)。
    ///
    /// 戻り値は連続した画素数 (0 から length まで)。
    ///
    /// 実装は [`miwake_ops::sample_color::color_run_length`]。
    fn color_run_length(
        &self,
        start: (i32, i32),
        length: u32,
        color: &str,
    ) -> miwake_core::Result<u32>;

    /// 横一列を右に走査し、指定した色名が先頭から何画素続くか返す。
    ///
    /// 不一致の画素か指定した長さで止まる。invert を有効にすると指定色が初めて現れるまでを数える。画像外の画素の色名は空文字。
    ///
    /// - `start`: `x`、`y` をまとめた値。
    /// - `length`: 走査する最大画素数。
    /// - `color`: 比較する色名。
    /// - `invert`: 指定色と異なる画素が続く間を数える。
    /// - `levels`: RGB 各チャネルの階調数 (2〜256)。平均を求めてから最も近い等間隔の階調値に丸める。
    /// - `palette`: 色名と RGB 値 (0〜255) の組を優先順に指定する。
    ///
    /// 省略できる引数を既定値にする形は [`color_run_length`](Self::color_run_length)。
    ///
    /// 戻り値は連続した画素数 (0 から length まで)。
    ///
    /// 実装は [`miwake_ops::sample_color::color_run_length`]。
    fn color_run_length_with(
        &self,
        start: (i32, i32),
        length: u32,
        color: &str,
        invert: bool,
        levels: u32,
        palette: Option<&[(String, [u8; 3])]>,
    ) -> miwake_core::Result<u32>;

    /// レベル補正 (ImageMagick の -level に出力の範囲を足したもの)。
    ///
    /// t = clamp((v - black) / (white - black), 0, 1)、s = t^(1/gamma) として、out_black × (1 - s) + out_white × s にする。white は black より大きく、gamma は正であること。
    ///
    /// - `levels`: `black`、`white`、`gamma`、`out_black`、`out_white` をまとめた値。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`levels_with`](Self::levels_with)。
    ///
    /// 実装は [`miwake_ops::tone::levels`]。
    fn levels(&self, levels: &miwake_ops::tone::Levels) -> miwake_core::Result<miwake_core::Image>;

    /// レベル補正 (ImageMagick の -level に出力の範囲を足したもの)。
    ///
    /// t = clamp((v - black) / (white - black), 0, 1)、s = t^(1/gamma) として、out_black × (1 - s) + out_white × s にする。white は black より大きく、gamma は正であること。
    ///
    /// - `levels`: `black`、`white`、`gamma`、`out_black`、`out_white` をまとめた値。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`levels`](Self::levels)。
    ///
    /// 実装は [`miwake_ops::tone::levels`]。
    fn levels_with(
        &self,
        levels: &miwake_ops::tone::Levels,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// ガンマ補正。
    ///
    /// v' = v^(1/g)。g が 1 より大きいと中間調が明るくなる。f32 の画像では、1 を超える値もそのまま式に通す。負の値は符号を保って v' = -(-v)^(1/g) とする。
    ///
    /// - `g`: ガンマ。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`gamma_with`](Self::gamma_with)。
    ///
    /// 実装は [`miwake_ops::tone::gamma`]。
    fn gamma(&self, g: f64) -> miwake_core::Result<miwake_core::Image>;

    /// ガンマ補正。
    ///
    /// v' = v^(1/g)。g が 1 より大きいと中間調が明るくなる。f32 の画像では、1 を超える値もそのまま式に通す。負の値は符号を保って v' = -(-v)^(1/g) とする。
    ///
    /// - `g`: ガンマ。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`gamma`](Self::gamma)。
    ///
    /// 実装は [`miwake_ops::tone::gamma`]。
    fn gamma_with(
        &self,
        g: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 明るさとコントラスト。
    ///
    /// 式は ImageMagick 7.1.2-36 の -brightness-contrast (BrightnessContrastImage) と同じ (引数はその百分率を 100 で割ったもの)。傾きは contrast が負なら 1 + contrast、それ以外は 1 / (1 - contrast) (1 では 1e14) で、v' = 傾き × (v - 0.5 + brightness) + 0.5。明るさにも傾きが掛かる。contrast が 0 なら、明るさを足すだけ。整数の画像は最近接 (ちょうど半分は切り上げ) に丸めて範囲に収め、f32 の画像は収めない。
    ///
    /// - `brightness`: 明るさ。
    /// - `contrast`: コントラスト。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`brightness_contrast_with`](Self::brightness_contrast_with)。
    ///
    /// 実装は [`miwake_ops::tone::brightness_contrast`]。
    fn brightness_contrast(
        &self,
        brightness: f64,
        contrast: f64,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 明るさとコントラスト。
    ///
    /// 式は ImageMagick 7.1.2-36 の -brightness-contrast (BrightnessContrastImage) と同じ (引数はその百分率を 100 で割ったもの)。傾きは contrast が負なら 1 + contrast、それ以外は 1 / (1 - contrast) (1 では 1e14) で、v' = 傾き × (v - 0.5 + brightness) + 0.5。明るさにも傾きが掛かる。contrast が 0 なら、明るさを足すだけ。整数の画像は最近接 (ちょうど半分は切り上げ) に丸めて範囲に収め、f32 の画像は収めない。
    ///
    /// - `brightness`: 明るさ。
    /// - `contrast`: コントラスト。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`brightness_contrast`](Self::brightness_contrast)。
    ///
    /// 実装は [`miwake_ops::tone::brightness_contrast`]。
    fn brightness_contrast_with(
        &self,
        brightness: f64,
        contrast: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる。
    ///
    /// 点は x で並べ替える。2 点以上が要り、x は重複できない。最初の点より左と最後の点より右は平らに延ばす。
    ///
    /// - `points`: 制御点 (x, y)。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`curves_with`](Self::curves_with)。
    ///
    /// 実装は [`miwake_ops::tone::curves`]。
    fn curves(&self, points: &[(f64, f64)]) -> miwake_core::Result<miwake_core::Image>;

    /// 点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる。
    ///
    /// 点は x で並べ替える。2 点以上が要り、x は重複できない。最初の点より左と最後の点より右は平らに延ばす。
    ///
    /// - `points`: 制御点 (x, y)。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`curves`](Self::curves)。
    ///
    /// 実装は [`miwake_ops::tone::curves`]。
    fn curves_with(
        &self,
        points: &[(f64, f64)],
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす。
    ///
    /// チャネル間の釣り合いは保つ。一様な画像はそのまま返す。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`auto_level_with`](Self::auto_level_with)。
    ///
    /// 実装は [`miwake_ops::tone::auto_level`]。
    fn auto_level(&self) -> miwake_core::Result<miwake_core::Image>;

    /// 対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす。
    ///
    /// チャネル間の釣り合いは保つ。一様な画像はそのまま返す。
    ///
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`auto_level`](Self::auto_level)。
    ///
    /// 実装は [`miwake_ops::tone::auto_level`]。
    fn auto_level_with(
        &self,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// コントラストを引き伸ばす (ImageMagick の -contrast-stretch)。
    ///
    /// 暗い側と明るい側から指定の割合の画素を飽和させ、残りを 0〜1 に引き伸ばす。black + white は 1 未満であること。
    ///
    /// - `black`: 黒に飽和させる画素の割合。
    /// - `white`: 白に飽和させる画素の割合。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`contrast_stretch_with`](Self::contrast_stretch_with)。
    ///
    /// 実装は [`miwake_ops::tone::contrast_stretch`]。
    fn contrast_stretch(&self, black: f64, white: f64) -> miwake_core::Result<miwake_core::Image>;

    /// コントラストを引き伸ばす (ImageMagick の -contrast-stretch)。
    ///
    /// 暗い側と明るい側から指定の割合の画素を飽和させ、残りを 0〜1 に引き伸ばす。black + white は 1 未満であること。
    ///
    /// - `black`: 黒に飽和させる画素の割合。
    /// - `white`: 白に飽和させる画素の割合。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`contrast_stretch`](Self::contrast_stretch)。
    ///
    /// 実装は [`miwake_ops::tone::contrast_stretch`]。
    fn contrast_stretch_with(
        &self,
        black: f64,
        white: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ)。
    ///
    /// この割合は Pipeline の v1 で固定する。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`normalize_with`](Self::normalize_with)。
    ///
    /// 実装は [`miwake_ops::tone::normalize`]。
    fn normalize(&self) -> miwake_core::Result<miwake_core::Image>;

    /// black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ)。
    ///
    /// この割合は Pipeline の v1 で固定する。
    ///
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`normalize`](Self::normalize)。
    ///
    /// 実装は [`miwake_ops::tone::normalize`]。
    fn normalize_with(
        &self,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 反転する。
    ///
    /// v' = 1 - v (整数は最大値 - v)。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`invert_with`](Self::invert_with)。
    ///
    /// 実装は [`miwake_ops::tone::invert`]。
    fn invert(&self) -> miwake_core::Result<miwake_core::Image>;

    /// 反転する。
    ///
    /// v' = 1 - v (整数は最大値 - v)。
    ///
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`invert`](Self::invert)。
    ///
    /// 実装は [`miwake_ops::tone::invert`]。
    fn invert_with(
        &self,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 2 値化する。
    ///
    /// value より大きい値は最大値 (f32 は 1)、それ以外は 0 にする。
    ///
    /// - `value`: しきい値。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`threshold_with`](Self::threshold_with)。
    ///
    /// 実装は [`miwake_ops::tone::threshold`]。
    fn threshold(&self, value: f64) -> miwake_core::Result<miwake_core::Image>;

    /// 2 値化する。
    ///
    /// value より大きい値は最大値 (f32 は 1)、それ以外は 0 にする。
    ///
    /// - `value`: しきい値。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`threshold`](Self::threshold)。
    ///
    /// 実装は [`miwake_ops::tone::threshold`]。
    fn threshold_with(
        &self,
        value: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 各チャネルを levels 段に減らす。
    ///
    /// L = levels として round(v × (L - 1)) / (L - 1) を求める。f32 の画像では、計算の前に v を 0〜1 に収める。
    ///
    /// - `levels`: 段の数。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`posterize_with`](Self::posterize_with)。
    ///
    /// 実装は [`miwake_ops::tone::posterize`]。
    fn posterize(&self, levels: u32) -> miwake_core::Result<miwake_core::Image>;

    /// 各チャネルを levels 段に減らす。
    ///
    /// L = levels として round(v × (L - 1)) / (L - 1) を求める。f32 の画像では、計算の前に v を 0〜1 に収める。
    ///
    /// - `levels`: 段の数。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`posterize`](Self::posterize)。
    ///
    /// 実装は [`miwake_ops::tone::posterize`]。
    fn posterize_with(
        &self,
        levels: u32,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間)。
    ///
    /// 0 より小さい入力と 1 より大きい入力は端の値になる。表は対象のチャネルすべてに共通。
    ///
    /// - `table`: 出力の値。
    ///
    /// 省略した引数は既定値になる (`channels` は `Channels::Color`)。すべての引数を取る形は [`lut_with`](Self::lut_with)。
    ///
    /// 実装は [`miwake_ops::tone::lut`]。
    fn lut(&self, table: &[f64]) -> miwake_core::Result<miwake_core::Image>;

    /// 0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間)。
    ///
    /// 0 より小さい入力と 1 より大きい入力は端の値になる。表は対象のチャネルすべてに共通。
    ///
    /// - `table`: 出力の値。
    /// - `channels`: 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
    ///
    /// 省略できる引数を既定値にする形は [`lut`](Self::lut)。
    ///
    /// 実装は [`miwake_ops::tone::lut`]。
    fn lut_with(
        &self,
        table: &[f64],
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす)。
    ///
    /// 画像の外にはみ出す部分は切り捨てる。画素は混ぜずに置き換える。
    ///
    /// - `rect`: 描く矩形。空の矩形はエラー。
    /// - `color`: 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。
    ///
    /// 省略した引数は既定値になる (`thickness` は `1`)。すべての引数を取る形は [`draw_rect_with`](Self::draw_rect_with)。
    ///
    /// 実装は [`miwake_ops::draw::draw_rect`]。
    fn draw_rect(
        &self,
        rect: miwake_core::Rect,
        color: &[f64],
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす)。
    ///
    /// 画像の外にはみ出す部分は切り捨てる。画素は混ぜずに置き換える。
    ///
    /// - `rect`: 描く矩形。空の矩形はエラー。
    /// - `color`: 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。
    /// - `thickness`: 線の太さ。
    ///
    /// 省略できる引数を既定値にする形は [`draw_rect`](Self::draw_rect)。
    ///
    /// 実装は [`miwake_ops::draw::draw_rect`]。
    fn draw_rect_with(
        &self,
        rect: miwake_core::Rect,
        color: &[f64],
        thickness: u32,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 円の輪郭を半径の内側に描く。
    ///
    /// 中心からの距離が「半径から線幅を引いた値」より大きく半径以下の画素を置き換える。線幅が半径以上なら円を塗りつぶす。中心を動かさず、画像の外にはみ出す部分だけを切り捨てる。
    ///
    /// - `center`: 中心の画素の座標 (x, y)。どちらも非負の整数。照合結果の center_pixel をそのまま使える。
    /// - `radius`: 外側の半径。
    /// - `color`: 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。
    ///
    /// 省略した引数は既定値になる (`thickness` は `1`)。すべての引数を取る形は [`draw_circle_with`](Self::draw_circle_with)。
    ///
    /// 実装は [`miwake_ops::draw::draw_circle`]。
    fn draw_circle(
        &self,
        center: (u64, u64),
        radius: u32,
        color: &[f64],
    ) -> miwake_core::Result<miwake_core::Image>;

    /// 円の輪郭を半径の内側に描く。
    ///
    /// 中心からの距離が「半径から線幅を引いた値」より大きく半径以下の画素を置き換える。線幅が半径以上なら円を塗りつぶす。中心を動かさず、画像の外にはみ出す部分だけを切り捨てる。
    ///
    /// - `center`: 中心の画素の座標 (x, y)。どちらも非負の整数。照合結果の center_pixel をそのまま使える。
    /// - `radius`: 外側の半径。
    /// - `color`: 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。
    /// - `thickness`: 線の太さ。
    ///
    /// 省略できる引数を既定値にする形は [`draw_circle`](Self::draw_circle)。
    ///
    /// 実装は [`miwake_ops::draw::draw_circle`]。
    fn draw_circle_with(
        &self,
        center: (u64, u64),
        radius: u32,
        color: &[f64],
        thickness: u32,
    ) -> miwake_core::Result<miwake_core::Image>;

    /// チャネルごとのヒストグラムを数える。
    ///
    /// 0〜1 (正規化した値) を bins 等分する。u8 で 256 ビンなら値がそのままビンの番号になる。NaN は数えない。
    ///
    /// 省略した引数は既定値になる (`bins` は `256`)。すべての引数を取る形は [`histogram_with`](Self::histogram_with)。
    ///
    /// 戻り値はチャネルごと (メモリ上の順) の度数。
    ///
    /// 実装は [`miwake_ops::stats::histogram`]。
    fn histogram(&self) -> miwake_core::Result<miwake_ops::stats::Histogram>;

    /// チャネルごとのヒストグラムを数える。
    ///
    /// 0〜1 (正規化した値) を bins 等分する。u8 で 256 ビンなら値がそのままビンの番号になる。NaN は数えない。
    ///
    /// - `bins`: ビンの数。
    ///
    /// 省略できる引数を既定値にする形は [`histogram`](Self::histogram)。
    ///
    /// 戻り値はチャネルごと (メモリ上の順) の度数。
    ///
    /// 実装は [`miwake_ops::stats::histogram`]。
    fn histogram_with(&self, bins: usize) -> miwake_core::Result<miwake_ops::stats::Histogram>;

    /// チャネルごとの最小値、最大値、平均、標準偏差、中央値。
    ///
    /// 整数の画像は 0〜1 に正規化した値、f32 の画像は生の値で、NaN を除いて数える。
    ///
    /// 戻り値はチャネルごと (メモリ上の順) の統計。
    ///
    /// 実装は [`miwake_ops::stats::stats`]。
    fn stats(&self) -> miwake_core::Result<Vec<miwake_ops::stats::ChannelStats>>;

    /// テンプレートの最良の 1 件を探す。
    ///
    /// しきい値を満たす位置が無ければ無し。しきい値なし (null) なら最良の位置を必ず返す。
    ///
    /// - `template`: 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。
    ///
    /// 省略した引数は既定値になる (`options` は `&MatchOptions::default()`)。すべての引数を取る形は [`find_with`](Self::find_with)。
    ///
    /// 戻り値は最良の 1 件 (無ければ無し)。
    ///
    /// 実装は [`miwake_match::find`]。
    #[cfg(feature = "match")]
    fn find(
        &self,
        template: &miwake_core::Image,
    ) -> miwake_core::Result<Option<miwake_match::Match>>;

    /// テンプレートの最良の 1 件を探す。
    ///
    /// しきい値を満たす位置が無ければ無し。しきい値なし (null) なら最良の位置を必ず返す。
    ///
    /// - `template`: 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。
    /// - `options`: `metric`、`threshold`、`tolerance`、`roi`、`mask`、`deadline` をまとめた値。
    ///
    /// 省略できる引数を既定値にする形は [`find`](Self::find)。
    ///
    /// 戻り値は最良の 1 件 (無ければ無し)。
    ///
    /// 実装は [`miwake_match::find`]。
    #[cfg(feature = "match")]
    fn find_with(
        &self,
        template: &miwake_core::Image,
        options: &miwake_match::MatchOptions,
    ) -> miwake_core::Result<Option<miwake_match::Match>>;

    /// しきい値を満たす全件を NMS で重なりを除き、良い順に並べて返す。
    ///
    /// - `template`: 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。
    ///
    /// 省略した引数は既定値になる (`options` は `&MatchOptions::default()`)。すべての引数を取る形は [`find_all_with`](Self::find_all_with)。
    ///
    /// 戻り値は良い順の一致。
    ///
    /// 実装は [`miwake_match::find_all`]。
    #[cfg(feature = "match")]
    fn find_all(
        &self,
        template: &miwake_core::Image,
    ) -> miwake_core::Result<Vec<miwake_match::Match>>;

    /// しきい値を満たす全件を NMS で重なりを除き、良い順に並べて返す。
    ///
    /// - `template`: 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。
    /// - `options`: `metric`、`threshold`、`tolerance`、`roi`、`mask`、`max_overlap`、`limit`、`deadline` をまとめた値。
    ///
    /// 省略できる引数を既定値にする形は [`find_all`](Self::find_all)。
    ///
    /// 戻り値は良い順の一致。
    ///
    /// 実装は [`miwake_match::find_all`]。
    #[cfg(feature = "match")]
    fn find_all_with(
        &self,
        template: &miwake_core::Image,
        options: &miwake_match::MatchOptions,
    ) -> miwake_core::Result<Vec<miwake_match::Match>>;

    /// 全位置のスコアを (W - w + 1) × (H - h + 1) の Gray の f32 画像で返す (roi があればその範囲の大きさ)。
    ///
    /// - `template`: 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。
    ///
    /// 省略した引数は既定値になる (`options` は `&MatchOptions::default()`)。すべての引数を取る形は [`score_map_with`](Self::score_map_with)。
    ///
    /// 実装は [`miwake_match::score_map`]。
    #[cfg(feature = "match")]
    fn score_map(&self, template: &miwake_core::Image) -> miwake_core::Result<miwake_core::Image>;

    /// 全位置のスコアを (W - w + 1) × (H - h + 1) の Gray の f32 画像で返す (roi があればその範囲の大きさ)。
    ///
    /// - `template`: 探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。
    /// - `options`: `metric`、`tolerance`、`roi`、`mask`、`deadline` をまとめた値。
    ///
    /// 省略できる引数を既定値にする形は [`score_map`](Self::score_map)。
    ///
    /// 実装は [`miwake_match::score_map`]。
    #[cfg(feature = "match")]
    fn score_map_with(
        &self,
        template: &miwake_core::Image,
        options: &miwake_match::MatchOptions,
    ) -> miwake_core::Result<miwake_core::Image>;
}

impl ImageExt for miwake_core::Image {
    #[cfg(feature = "codec")]
    fn save(&self, path: impl AsRef<std::path::Path>) -> miwake_core::Result<()> {
        self.save_with_sync(path, None, &miwake_codec::EncodeOptions::default(), true)
    }

    #[cfg(feature = "codec")]
    fn save_with_sync(
        &self,
        path: impl AsRef<std::path::Path>,
        format: Option<miwake_codec::FileFormat>,
        options: &miwake_codec::EncodeOptions,
        sync_new_file: bool,
    ) -> miwake_core::Result<()> {
        miwake_codec::write_file_with_sync(self, path, format, options, sync_new_file)
    }

    #[cfg(feature = "codec")]
    fn encode(&self, format: miwake_codec::FileFormat) -> miwake_core::Result<Vec<u8>> {
        self.encode_with(format, &miwake_codec::EncodeOptions::default())
    }

    #[cfg(feature = "codec")]
    fn encode_with(
        &self,
        format: miwake_codec::FileFormat,
        options: &miwake_codec::EncodeOptions,
    ) -> miwake_core::Result<Vec<u8>> {
        miwake_codec::encode(self, format, options)
    }

    fn pad(
        &self,
        left: u32,
        top: u32,
        right: u32,
        bottom: u32,
    ) -> miwake_core::Result<miwake_core::Image> {
        self.pad_with(
            left,
            top,
            right,
            bottom,
            miwake_ops::geometry::PadMode::Constant,
            &[0.0],
        )
    }

    fn pad_with(
        &self,
        left: u32,
        top: u32,
        right: u32,
        bottom: u32,
        mode: miwake_ops::geometry::PadMode,
        fill: &[f64],
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::geometry::pad(self, left, top, right, bottom, mode, fill)
    }

    fn trim(&self) -> miwake_core::Result<(miwake_core::Image, miwake_core::Rect)> {
        self.trim_with(0.0, None)
    }

    fn trim_with(
        &self,
        fuzz: f64,
        background: Option<&[f64]>,
    ) -> miwake_core::Result<(miwake_core::Image, miwake_core::Rect)> {
        miwake_ops::geometry::trim(self, fuzz, background)
    }

    fn flip_vertical(&self) -> miwake_core::Image {
        miwake_ops::geometry::flip_vertical(self)
    }

    fn flip_horizontal(&self) -> miwake_core::Image {
        miwake_ops::geometry::flip_horizontal(self)
    }

    fn rotate90(&self, turns: i32) -> miwake_core::Image {
        miwake_ops::geometry::rotate90(self, turns)
    }

    fn resize(
        &self,
        options: &miwake_ops::resize::ResizeOptions,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::resize::resize(self, options)
    }

    fn gray(&self) -> miwake_core::Result<miwake_core::Image> {
        self.gray_with(miwake_ops::color::GrayWeights::Bt601)
    }

    fn gray_with(
        &self,
        weights: miwake_ops::color::GrayWeights,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::gray(self, weights)
    }

    fn to(&self, layout: miwake_core::Layout) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::to_layout(self, layout)
    }

    fn premultiply(&self) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::premultiply(self)
    }

    fn unpremultiply(&self) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::unpremultiply(self)
    }

    fn depth(&self, sample: miwake_core::SampleType) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::depth(self, sample)
    }

    fn channel(&self, index: usize) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::channel(self, index)
    }

    fn split(&self) -> Vec<miwake_core::Image> {
        miwake_ops::color::split(self)
    }

    fn color_at(&self, x: i32, y: i32) -> miwake_core::Result<String> {
        self.color_at_with(x, y, (1, 1), 256)
    }

    fn color_at_with(
        &self,
        x: i32,
        y: i32,
        size: (i32, i32),
        levels: u32,
    ) -> miwake_core::Result<String> {
        miwake_ops::sample_color::color_at(self, x, y, size, levels)
    }

    fn color_name_at(&self, x: i32, y: i32) -> miwake_core::Result<String> {
        self.color_name_at_with(x, y, (1, 1), 256, None, false)
    }

    fn color_name_at_with(
        &self,
        x: i32,
        y: i32,
        size: (i32, i32),
        levels: u32,
        palette: Option<&[(String, [u8; 3])]>,
        quiet: bool,
    ) -> miwake_core::Result<String> {
        miwake_ops::sample_color::color_name_at(self, x, y, size, levels, palette, quiet)
    }

    fn count_color(
        &self,
        rect: (i32, i32, i32, i32),
        lower: [u8; 3],
        upper: [u8; 3],
    ) -> miwake_core::Result<u64> {
        miwake_ops::sample_color::count_color(self, rect, lower, upper)
    }

    fn color_run_length(
        &self,
        start: (i32, i32),
        length: u32,
        color: &str,
    ) -> miwake_core::Result<u32> {
        self.color_run_length_with(start, length, color, false, 256, None)
    }

    fn color_run_length_with(
        &self,
        start: (i32, i32),
        length: u32,
        color: &str,
        invert: bool,
        levels: u32,
        palette: Option<&[(String, [u8; 3])]>,
    ) -> miwake_core::Result<u32> {
        miwake_ops::sample_color::color_run_length(
            self, start, length, color, invert, levels, palette,
        )
    }

    fn levels(&self, levels: &miwake_ops::tone::Levels) -> miwake_core::Result<miwake_core::Image> {
        self.levels_with(levels, miwake_ops::Channels::Color)
    }

    fn levels_with(
        &self,
        levels: &miwake_ops::tone::Levels,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::levels(self, levels, channels)
    }

    fn gamma(&self, g: f64) -> miwake_core::Result<miwake_core::Image> {
        self.gamma_with(g, miwake_ops::Channels::Color)
    }

    fn gamma_with(
        &self,
        g: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::gamma(self, g, channels)
    }

    fn brightness_contrast(
        &self,
        brightness: f64,
        contrast: f64,
    ) -> miwake_core::Result<miwake_core::Image> {
        self.brightness_contrast_with(brightness, contrast, miwake_ops::Channels::Color)
    }

    fn brightness_contrast_with(
        &self,
        brightness: f64,
        contrast: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::brightness_contrast(self, brightness, contrast, channels)
    }

    fn curves(&self, points: &[(f64, f64)]) -> miwake_core::Result<miwake_core::Image> {
        self.curves_with(points, miwake_ops::Channels::Color)
    }

    fn curves_with(
        &self,
        points: &[(f64, f64)],
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::curves(self, points, channels)
    }

    fn auto_level(&self) -> miwake_core::Result<miwake_core::Image> {
        self.auto_level_with(miwake_ops::Channels::Color)
    }

    fn auto_level_with(
        &self,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::auto_level(self, channels)
    }

    fn contrast_stretch(&self, black: f64, white: f64) -> miwake_core::Result<miwake_core::Image> {
        self.contrast_stretch_with(black, white, miwake_ops::Channels::Color)
    }

    fn contrast_stretch_with(
        &self,
        black: f64,
        white: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::contrast_stretch(self, black, white, channels)
    }

    fn normalize(&self) -> miwake_core::Result<miwake_core::Image> {
        self.normalize_with(miwake_ops::Channels::Color)
    }

    fn normalize_with(
        &self,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::normalize(self, channels)
    }

    fn invert(&self) -> miwake_core::Result<miwake_core::Image> {
        self.invert_with(miwake_ops::Channels::Color)
    }

    fn invert_with(
        &self,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::invert(self, channels)
    }

    fn threshold(&self, value: f64) -> miwake_core::Result<miwake_core::Image> {
        self.threshold_with(value, miwake_ops::Channels::Color)
    }

    fn threshold_with(
        &self,
        value: f64,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::threshold(self, value, channels)
    }

    fn posterize(&self, levels: u32) -> miwake_core::Result<miwake_core::Image> {
        self.posterize_with(levels, miwake_ops::Channels::Color)
    }

    fn posterize_with(
        &self,
        levels: u32,
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::posterize(self, levels, channels)
    }

    fn lut(&self, table: &[f64]) -> miwake_core::Result<miwake_core::Image> {
        self.lut_with(table, miwake_ops::Channels::Color)
    }

    fn lut_with(
        &self,
        table: &[f64],
        channels: miwake_ops::Channels,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::tone::lut(self, table, channels)
    }

    fn draw_rect(
        &self,
        rect: miwake_core::Rect,
        color: &[f64],
    ) -> miwake_core::Result<miwake_core::Image> {
        self.draw_rect_with(rect, color, 1)
    }

    fn draw_rect_with(
        &self,
        rect: miwake_core::Rect,
        color: &[f64],
        thickness: u32,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::draw::draw_rect(self, rect, color, thickness)
    }

    fn draw_circle(
        &self,
        center: (u64, u64),
        radius: u32,
        color: &[f64],
    ) -> miwake_core::Result<miwake_core::Image> {
        self.draw_circle_with(center, radius, color, 1)
    }

    fn draw_circle_with(
        &self,
        center: (u64, u64),
        radius: u32,
        color: &[f64],
        thickness: u32,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::draw::draw_circle(self, center, radius, color, thickness)
    }

    fn histogram(&self) -> miwake_core::Result<miwake_ops::stats::Histogram> {
        self.histogram_with(256)
    }

    fn histogram_with(&self, bins: usize) -> miwake_core::Result<miwake_ops::stats::Histogram> {
        miwake_ops::stats::histogram(self, bins)
    }

    fn stats(&self) -> miwake_core::Result<Vec<miwake_ops::stats::ChannelStats>> {
        miwake_ops::stats::stats(self)
    }

    #[cfg(feature = "match")]
    fn find(
        &self,
        template: &miwake_core::Image,
    ) -> miwake_core::Result<Option<miwake_match::Match>> {
        self.find_with(template, &miwake_match::MatchOptions::default())
    }

    #[cfg(feature = "match")]
    fn find_with(
        &self,
        template: &miwake_core::Image,
        options: &miwake_match::MatchOptions,
    ) -> miwake_core::Result<Option<miwake_match::Match>> {
        miwake_match::find(self, template, options)
    }

    #[cfg(feature = "match")]
    fn find_all(
        &self,
        template: &miwake_core::Image,
    ) -> miwake_core::Result<Vec<miwake_match::Match>> {
        self.find_all_with(template, &miwake_match::MatchOptions::default())
    }

    #[cfg(feature = "match")]
    fn find_all_with(
        &self,
        template: &miwake_core::Image,
        options: &miwake_match::MatchOptions,
    ) -> miwake_core::Result<Vec<miwake_match::Match>> {
        miwake_match::find_all(self, template, options)
    }

    #[cfg(feature = "match")]
    fn score_map(&self, template: &miwake_core::Image) -> miwake_core::Result<miwake_core::Image> {
        self.score_map_with(template, &miwake_match::MatchOptions::default())
    }

    #[cfg(feature = "match")]
    fn score_map_with(
        &self,
        template: &miwake_core::Image,
        options: &miwake_match::MatchOptions,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_match::score_map(self, template, options)
    }
}
