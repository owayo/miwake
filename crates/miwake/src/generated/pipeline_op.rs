// `cargo xtask codegen` が生成した。手で書き換えない。
// 元は xtask/src/ops/ の操作の宣言。

use super::Pipeline;

/// Pipeline の 1 つの操作。
///
/// どの操作も、同じ名前の即時のメソッドと同じ関数を呼ぶ。フィールドの意味は、即時の
/// メソッドの引数と同じ。引数の検査は実行のとき ([`Op::apply`]) に行う。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Op {
    /// 矩形を切り出す ([`Image::crop`](miwake_core::Image::crop) と同じ)。
    Crop {
        /// `x`、`y`、`width`、`height` をまとめた値。
        rect: miwake_core::Rect,
    },
    /// 余白を足す ([`ImageExt::pad`](crate::ImageExt::pad) と同じ)。
    Pad {
        /// 左に足す画素数。
        left: u32,
        /// 上に足す画素数。
        top: u32,
        /// 右に足す画素数。
        right: u32,
        /// 下に足す画素数。
        bottom: u32,
        /// 余白の埋め方。
        mode: miwake_ops::geometry::PadMode,
        /// constant のときの余白の色。既定は不透明の黒。1 つなら色のチャネルすべてに同じ値を置き、アルファは不透明にする。それ以外はチャネルごとにメモリ上の順 (BGR なら B、G、R) で渡す。ほかの埋め方では使わない。
        fill: Vec<f64>,
    },
    /// 上下を反転する ([`ImageExt::flip_vertical`](crate::ImageExt::flip_vertical) と同じ)。
    FlipVertical,
    /// 左右を反転する ([`ImageExt::flip_horizontal`](crate::ImageExt::flip_horizontal) と同じ)。
    FlipHorizontal,
    /// 90 度単位で回す ([`ImageExt::rotate90`](crate::ImageExt::rotate90) と同じ)。
    Rotate90 {
        /// 時計回りに 90 度回す回数。
        turns: i32,
    },
    /// 拡大・縮小する ([`ImageExt::resize`](crate::ImageExt::resize) と同じ)。
    Resize {
        /// `width`、`height`、`fit`、`filter`、`linear` をまとめた値。
        options: miwake_ops::resize::ResizeOptions,
    },
    /// グレーにする ([`ImageExt::gray`](crate::ImageExt::gray) と同じ)。
    Gray {
        /// R、G、B の重み。
        weights: miwake_ops::color::GrayWeights,
    },
    /// チャネルの並びを変える ([`ImageExt::to`](crate::ImageExt::to) と同じ)。
    To {
        /// 変換先の並び。
        layout: miwake_core::Layout,
    },
    /// 色にアルファを掛けて、乗算済みにする ([`ImageExt::premultiply`](crate::ImageExt::premultiply) と同じ)。
    Premultiply,
    /// 乗算済みの色をアルファで割って、非乗算に戻す ([`ImageExt::unpremultiply`](crate::ImageExt::unpremultiply) と同じ)。
    Unpremultiply,
    /// サンプルの型を変える ([`ImageExt::depth`](crate::ImageExt::depth) と同じ)。
    Depth {
        /// 変換先のサンプルの型。
        sample: miwake_core::SampleType,
    },
    /// 1 つのチャネルを Gray の画像として取り出す ([`ImageExt::channel`](crate::ImageExt::channel) と同じ)。
    Channel {
        /// メモリ上のチャネルの番号。
        index: usize,
    },
    /// レベル補正 (ImageMagick の -level に出力の範囲を足したもの) ([`ImageExt::levels`](crate::ImageExt::levels) と同じ)。
    Levels {
        /// `black`、`white`、`gamma`、`out_black`、`out_white` をまとめた値。
        levels: miwake_ops::tone::Levels,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// ガンマ補正 ([`ImageExt::gamma`](crate::ImageExt::gamma) と同じ)。
    Gamma {
        /// ガンマ。
        g: f64,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 明るさとコントラスト ([`ImageExt::brightness_contrast`](crate::ImageExt::brightness_contrast) と同じ)。
    BrightnessContrast {
        /// 明るさ。
        brightness: f64,
        /// コントラスト。
        contrast: f64,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 点を通るトーンカーブ (単調 3 次補間、Fritsch–Carlson) を当てる ([`ImageExt::curves`](crate::ImageExt::curves) と同じ)。
    Curves {
        /// 制御点 (x, y)。
        points: Vec<(f64, f64)>,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす ([`ImageExt::auto_level`](crate::ImageExt::auto_level) と同じ)。
    AutoLevel {
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// コントラストを引き伸ばす (ImageMagick の -contrast-stretch) ([`ImageExt::contrast_stretch`](crate::ImageExt::contrast_stretch) と同じ)。
    ContrastStretch {
        /// 黒に飽和させる画素の割合。
        black: f64,
        /// 白に飽和させる画素の割合。
        white: f64,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// black = 0.02、white = 0.01 の contrast_stretch (ImageMagick の -normalize と同じ) ([`ImageExt::normalize`](crate::ImageExt::normalize) と同じ)。
    Normalize {
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 反転する ([`ImageExt::invert`](crate::ImageExt::invert) と同じ)。
    Invert {
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 2 値化する ([`ImageExt::threshold`](crate::ImageExt::threshold) と同じ)。
    Threshold {
        /// しきい値。
        value: f64,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 各チャネルを levels 段に減らす ([`ImageExt::posterize`](crate::ImageExt::posterize) と同じ)。
    Posterize {
        /// 段の数。
        levels: u32,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 0〜1 を等間隔に標本化した対応表を当てる (2 項目以上。間は線形補間) ([`ImageExt::lut`](crate::ImageExt::lut) と同じ)。
    Lut {
        /// 出力の値。
        table: Vec<f64>,
        /// 変える対象のチャネル。"color" (色のチャネル。アルファは変えない)、"all"、"alpha"、"gray"、r・g・b・a・y の組み合わせ ("r" は RGB でも BGR でも赤)、またはメモリ上のチャネル番号のビットマスク。
        channels: miwake_ops::Channels,
    },
    /// 矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす) ([`ImageExt::draw_rect`](crate::ImageExt::draw_rect) と同じ)。
    DrawRect {
        /// 描く矩形。空の矩形はエラー。
        rect: miwake_core::Rect,
        /// 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。
        color: Vec<f64>,
        /// 線の太さ。
        thickness: u32,
    },
    /// 円の輪郭を半径の内側に描く ([`ImageExt::draw_circle`](crate::ImageExt::draw_circle) と同じ)。
    DrawCircle {
        /// 中心の画素の座標 (x, y)。どちらも非負の整数。照合結果の center_pixel をそのまま使える。
        center: (u64, u64),
        /// 外側の半径。
        radius: u32,
        /// 色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。
        color: Vec<f64>,
        /// 線の太さ。
        thickness: u32,
    },
}

impl Op {
    /// 操作の公開名 (JSON の `op`、即時のメソッドの名前)。
    pub fn name(&self) -> &'static str {
        match self {
            Op::Crop { .. } => "crop",
            Op::Pad { .. } => "pad",
            Op::FlipVertical => "flip_vertical",
            Op::FlipHorizontal => "flip_horizontal",
            Op::Rotate90 { .. } => "rotate90",
            Op::Resize { .. } => "resize",
            Op::Gray { .. } => "gray",
            Op::To { .. } => "to",
            Op::Premultiply => "premultiply",
            Op::Unpremultiply => "unpremultiply",
            Op::Depth { .. } => "depth",
            Op::Channel { .. } => "channel",
            Op::Levels { .. } => "levels",
            Op::Gamma { .. } => "gamma",
            Op::BrightnessContrast { .. } => "brightness_contrast",
            Op::Curves { .. } => "curves",
            Op::AutoLevel { .. } => "auto_level",
            Op::ContrastStretch { .. } => "contrast_stretch",
            Op::Normalize { .. } => "normalize",
            Op::Invert { .. } => "invert",
            Op::Threshold { .. } => "threshold",
            Op::Posterize { .. } => "posterize",
            Op::Lut { .. } => "lut",
            Op::DrawRect { .. } => "draw_rect",
            Op::DrawCircle { .. } => "draw_circle",
        }
    }

    /// `img` に当てる。即時のメソッドと同じ関数を呼ぶ。
    pub fn apply(&self, img: &miwake_core::Image) -> miwake_core::Result<miwake_core::Image> {
        match self {
            Op::Crop { rect } => img.crop(*rect),
            Op::Pad {
                left,
                top,
                right,
                bottom,
                mode,
                fill,
            } => miwake_ops::geometry::pad(img, *left, *top, *right, *bottom, *mode, fill),
            Op::FlipVertical => Ok(miwake_ops::geometry::flip_vertical(img)),
            Op::FlipHorizontal => Ok(miwake_ops::geometry::flip_horizontal(img)),
            Op::Rotate90 { turns } => Ok(miwake_ops::geometry::rotate90(img, *turns)),
            Op::Resize { options } => miwake_ops::resize::resize(img, options),
            Op::Gray { weights } => miwake_ops::color::gray(img, *weights),
            Op::To { layout } => miwake_ops::color::to_layout(img, *layout),
            Op::Premultiply => miwake_ops::color::premultiply(img),
            Op::Unpremultiply => miwake_ops::color::unpremultiply(img),
            Op::Depth { sample } => miwake_ops::color::depth(img, *sample),
            Op::Channel { index } => miwake_ops::color::channel(img, *index),
            Op::Levels { levels, channels } => miwake_ops::tone::levels(img, levels, *channels),
            Op::Gamma { g, channels } => miwake_ops::tone::gamma(img, *g, *channels),
            Op::BrightnessContrast {
                brightness,
                contrast,
                channels,
            } => miwake_ops::tone::brightness_contrast(img, *brightness, *contrast, *channels),
            Op::Curves { points, channels } => miwake_ops::tone::curves(img, points, *channels),
            Op::AutoLevel { channels } => miwake_ops::tone::auto_level(img, *channels),
            Op::ContrastStretch {
                black,
                white,
                channels,
            } => miwake_ops::tone::contrast_stretch(img, *black, *white, *channels),
            Op::Normalize { channels } => miwake_ops::tone::normalize(img, *channels),
            Op::Invert { channels } => miwake_ops::tone::invert(img, *channels),
            Op::Threshold { value, channels } => {
                miwake_ops::tone::threshold(img, *value, *channels)
            }
            Op::Posterize { levels, channels } => {
                miwake_ops::tone::posterize(img, *levels, *channels)
            }
            Op::Lut { table, channels } => miwake_ops::tone::lut(img, table, *channels),
            Op::DrawRect {
                rect,
                color,
                thickness,
            } => miwake_ops::draw::draw_rect(img, *rect, color, *thickness),
            Op::DrawCircle {
                center,
                radius,
                color,
                thickness,
            } => miwake_ops::draw::draw_circle(img, *center, *radius, color, *thickness),
        }
    }
}

impl Pipeline {
    /// [`Image::crop`](miwake_core::Image::crop) の操作を足す。
    #[must_use]
    pub fn crop(self, rect: miwake_core::Rect) -> Pipeline {
        self.then(Op::Crop { rect })
    }

    /// [`ImageExt::pad`](crate::ImageExt::pad) の操作を足す。
    #[must_use]
    pub fn pad(self, left: u32, top: u32, right: u32, bottom: u32) -> Pipeline {
        self.pad_with(
            left,
            top,
            right,
            bottom,
            miwake_ops::geometry::PadMode::Constant,
            &[0.0],
        )
    }

    /// [`ImageExt::pad_with`](crate::ImageExt::pad_with) の操作を足す。
    #[must_use]
    pub fn pad_with(
        self,
        left: u32,
        top: u32,
        right: u32,
        bottom: u32,
        mode: miwake_ops::geometry::PadMode,
        fill: &[f64],
    ) -> Pipeline {
        self.then(Op::Pad {
            left,
            top,
            right,
            bottom,
            mode,
            fill: fill.to_vec(),
        })
    }

    /// [`ImageExt::flip_vertical`](crate::ImageExt::flip_vertical) の操作を足す。
    #[must_use]
    pub fn flip_vertical(self) -> Pipeline {
        self.then(Op::FlipVertical)
    }

    /// [`ImageExt::flip_horizontal`](crate::ImageExt::flip_horizontal) の操作を足す。
    #[must_use]
    pub fn flip_horizontal(self) -> Pipeline {
        self.then(Op::FlipHorizontal)
    }

    /// [`ImageExt::rotate90`](crate::ImageExt::rotate90) の操作を足す。
    #[must_use]
    pub fn rotate90(self, turns: i32) -> Pipeline {
        self.then(Op::Rotate90 { turns })
    }

    /// [`ImageExt::resize`](crate::ImageExt::resize) の操作を足す。
    #[must_use]
    pub fn resize(self, options: &miwake_ops::resize::ResizeOptions) -> Pipeline {
        self.then(Op::Resize { options: *options })
    }

    /// [`ImageExt::gray`](crate::ImageExt::gray) の操作を足す。
    #[must_use]
    pub fn gray(self) -> Pipeline {
        self.gray_with(miwake_ops::color::GrayWeights::Bt601)
    }

    /// [`ImageExt::gray_with`](crate::ImageExt::gray_with) の操作を足す。
    #[must_use]
    pub fn gray_with(self, weights: miwake_ops::color::GrayWeights) -> Pipeline {
        self.then(Op::Gray { weights })
    }

    /// [`ImageExt::to`](crate::ImageExt::to) の操作を足す。
    #[must_use]
    pub fn to(self, layout: miwake_core::Layout) -> Pipeline {
        self.then(Op::To { layout })
    }

    /// [`ImageExt::premultiply`](crate::ImageExt::premultiply) の操作を足す。
    #[must_use]
    pub fn premultiply(self) -> Pipeline {
        self.then(Op::Premultiply)
    }

    /// [`ImageExt::unpremultiply`](crate::ImageExt::unpremultiply) の操作を足す。
    #[must_use]
    pub fn unpremultiply(self) -> Pipeline {
        self.then(Op::Unpremultiply)
    }

    /// [`ImageExt::depth`](crate::ImageExt::depth) の操作を足す。
    #[must_use]
    pub fn depth(self, sample: miwake_core::SampleType) -> Pipeline {
        self.then(Op::Depth { sample })
    }

    /// [`ImageExt::channel`](crate::ImageExt::channel) の操作を足す。
    #[must_use]
    pub fn channel(self, index: usize) -> Pipeline {
        self.then(Op::Channel { index })
    }

    /// [`ImageExt::levels`](crate::ImageExt::levels) の操作を足す。
    #[must_use]
    pub fn levels(self, levels: &miwake_ops::tone::Levels) -> Pipeline {
        self.levels_with(levels, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::levels_with`](crate::ImageExt::levels_with) の操作を足す。
    #[must_use]
    pub fn levels_with(
        self,
        levels: &miwake_ops::tone::Levels,
        channels: miwake_ops::Channels,
    ) -> Pipeline {
        self.then(Op::Levels {
            levels: *levels,
            channels,
        })
    }

    /// [`ImageExt::gamma`](crate::ImageExt::gamma) の操作を足す。
    #[must_use]
    pub fn gamma(self, g: f64) -> Pipeline {
        self.gamma_with(g, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::gamma_with`](crate::ImageExt::gamma_with) の操作を足す。
    #[must_use]
    pub fn gamma_with(self, g: f64, channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Gamma { g, channels })
    }

    /// [`ImageExt::brightness_contrast`](crate::ImageExt::brightness_contrast) の操作を足す。
    #[must_use]
    pub fn brightness_contrast(self, brightness: f64, contrast: f64) -> Pipeline {
        self.brightness_contrast_with(brightness, contrast, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::brightness_contrast_with`](crate::ImageExt::brightness_contrast_with) の操作を足す。
    #[must_use]
    pub fn brightness_contrast_with(
        self,
        brightness: f64,
        contrast: f64,
        channels: miwake_ops::Channels,
    ) -> Pipeline {
        self.then(Op::BrightnessContrast {
            brightness,
            contrast,
            channels,
        })
    }

    /// [`ImageExt::curves`](crate::ImageExt::curves) の操作を足す。
    #[must_use]
    pub fn curves(self, points: &[(f64, f64)]) -> Pipeline {
        self.curves_with(points, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::curves_with`](crate::ImageExt::curves_with) の操作を足す。
    #[must_use]
    pub fn curves_with(self, points: &[(f64, f64)], channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Curves {
            points: points.to_vec(),
            channels,
        })
    }

    /// [`ImageExt::auto_level`](crate::ImageExt::auto_level) の操作を足す。
    #[must_use]
    pub fn auto_level(self) -> Pipeline {
        self.auto_level_with(miwake_ops::Channels::Color)
    }

    /// [`ImageExt::auto_level_with`](crate::ImageExt::auto_level_with) の操作を足す。
    #[must_use]
    pub fn auto_level_with(self, channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::AutoLevel { channels })
    }

    /// [`ImageExt::contrast_stretch`](crate::ImageExt::contrast_stretch) の操作を足す。
    #[must_use]
    pub fn contrast_stretch(self, black: f64, white: f64) -> Pipeline {
        self.contrast_stretch_with(black, white, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::contrast_stretch_with`](crate::ImageExt::contrast_stretch_with) の操作を足す。
    #[must_use]
    pub fn contrast_stretch_with(
        self,
        black: f64,
        white: f64,
        channels: miwake_ops::Channels,
    ) -> Pipeline {
        self.then(Op::ContrastStretch {
            black,
            white,
            channels,
        })
    }

    /// [`ImageExt::normalize`](crate::ImageExt::normalize) の操作を足す。
    #[must_use]
    pub fn normalize(self) -> Pipeline {
        self.normalize_with(miwake_ops::Channels::Color)
    }

    /// [`ImageExt::normalize_with`](crate::ImageExt::normalize_with) の操作を足す。
    #[must_use]
    pub fn normalize_with(self, channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Normalize { channels })
    }

    /// [`ImageExt::invert`](crate::ImageExt::invert) の操作を足す。
    #[must_use]
    pub fn invert(self) -> Pipeline {
        self.invert_with(miwake_ops::Channels::Color)
    }

    /// [`ImageExt::invert_with`](crate::ImageExt::invert_with) の操作を足す。
    #[must_use]
    pub fn invert_with(self, channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Invert { channels })
    }

    /// [`ImageExt::threshold`](crate::ImageExt::threshold) の操作を足す。
    #[must_use]
    pub fn threshold(self, value: f64) -> Pipeline {
        self.threshold_with(value, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::threshold_with`](crate::ImageExt::threshold_with) の操作を足す。
    #[must_use]
    pub fn threshold_with(self, value: f64, channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Threshold { value, channels })
    }

    /// [`ImageExt::posterize`](crate::ImageExt::posterize) の操作を足す。
    #[must_use]
    pub fn posterize(self, levels: u32) -> Pipeline {
        self.posterize_with(levels, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::posterize_with`](crate::ImageExt::posterize_with) の操作を足す。
    #[must_use]
    pub fn posterize_with(self, levels: u32, channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Posterize { levels, channels })
    }

    /// [`ImageExt::lut`](crate::ImageExt::lut) の操作を足す。
    #[must_use]
    pub fn lut(self, table: &[f64]) -> Pipeline {
        self.lut_with(table, miwake_ops::Channels::Color)
    }

    /// [`ImageExt::lut_with`](crate::ImageExt::lut_with) の操作を足す。
    #[must_use]
    pub fn lut_with(self, table: &[f64], channels: miwake_ops::Channels) -> Pipeline {
        self.then(Op::Lut {
            table: table.to_vec(),
            channels,
        })
    }

    /// [`ImageExt::draw_rect`](crate::ImageExt::draw_rect) の操作を足す。
    #[must_use]
    pub fn draw_rect(self, rect: miwake_core::Rect, color: &[f64]) -> Pipeline {
        self.draw_rect_with(rect, color, 1)
    }

    /// [`ImageExt::draw_rect_with`](crate::ImageExt::draw_rect_with) の操作を足す。
    #[must_use]
    pub fn draw_rect_with(
        self,
        rect: miwake_core::Rect,
        color: &[f64],
        thickness: u32,
    ) -> Pipeline {
        self.then(Op::DrawRect {
            rect,
            color: color.to_vec(),
            thickness,
        })
    }

    /// [`ImageExt::draw_circle`](crate::ImageExt::draw_circle) の操作を足す。
    #[must_use]
    pub fn draw_circle(self, center: (u64, u64), radius: u32, color: &[f64]) -> Pipeline {
        self.draw_circle_with(center, radius, color, 1)
    }

    /// [`ImageExt::draw_circle_with`](crate::ImageExt::draw_circle_with) の操作を足す。
    #[must_use]
    pub fn draw_circle_with(
        self,
        center: (u64, u64),
        radius: u32,
        color: &[f64],
        thickness: u32,
    ) -> Pipeline {
        self.then(Op::DrawCircle {
            center,
            radius,
            color: color.to_vec(),
            thickness,
        })
    }
}
