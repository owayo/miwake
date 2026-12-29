// `cargo xtask codegen` が生成した。手で書き換えない。
// 元は xtask/src/ops/ の操作の宣言。

use serde::{Deserialize, Serialize};

use crate::pipeline::Op;

/// 版 1 の操作。`op` で種類を選ぶ。
///
/// 引数の無い操作も空の構造体にする (serde は値の無い variant の余分なキーを読み捨てる
/// ので、それでは未知のキーを拒めない)。
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub(crate) enum OpV1 {
    #[serde(rename = "crop")]
    Crop {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    #[serde(rename = "pad")]
    Pad {
        #[serde(default = "defaults::pad_left")]
        left: u32,
        #[serde(default = "defaults::pad_top")]
        top: u32,
        #[serde(default = "defaults::pad_right")]
        right: u32,
        #[serde(default = "defaults::pad_bottom")]
        bottom: u32,
        #[serde(default = "defaults::pad_mode")]
        mode: PadModeV1,
        #[serde(default = "defaults::pad_fill", serialize_with = "super::finite_list")]
        fill: Vec<f64>,
    },
    #[serde(rename = "flip_vertical")]
    FlipVertical {},
    #[serde(rename = "flip_horizontal")]
    FlipHorizontal {},
    #[serde(rename = "rotate90")]
    Rotate90 {
        #[serde(default = "defaults::rotate90_turns")]
        turns: i32,
    },
    #[serde(rename = "resize")]
    Resize {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        height: Option<u32>,
        #[serde(default = "defaults::resize_fit")]
        fit: FitV1,
        #[serde(default = "defaults::resize_filter")]
        filter: FilterV1,
        #[serde(default = "defaults::resize_linear")]
        linear: bool,
    },
    #[serde(rename = "gray")]
    Gray {
        #[serde(default = "defaults::gray_weights")]
        weights: GrayWeightsV1,
    },
    #[serde(rename = "to")]
    To { layout: LayoutV1 },
    #[serde(rename = "premultiply")]
    Premultiply {},
    #[serde(rename = "unpremultiply")]
    Unpremultiply {},
    #[serde(rename = "depth")]
    Depth { r#type: SampleTypeV1 },
    #[serde(rename = "channel")]
    Channel { i: usize },
    #[serde(rename = "levels")]
    Levels {
        #[serde(default = "defaults::levels_black", serialize_with = "super::finite")]
        black: f64,
        #[serde(default = "defaults::levels_white", serialize_with = "super::finite")]
        white: f64,
        #[serde(default = "defaults::levels_gamma", serialize_with = "super::finite")]
        gamma: f64,
        #[serde(
            default = "defaults::levels_out_black",
            serialize_with = "super::finite"
        )]
        out_black: f64,
        #[serde(
            default = "defaults::levels_out_white",
            serialize_with = "super::finite"
        )]
        out_white: f64,
        #[serde(default = "defaults::levels_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "gamma")]
    Gamma {
        #[serde(serialize_with = "super::finite")]
        g: f64,
        #[serde(default = "defaults::gamma_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "brightness_contrast")]
    BrightnessContrast {
        #[serde(
            default = "defaults::brightness_contrast_brightness",
            serialize_with = "super::finite"
        )]
        brightness: f64,
        #[serde(
            default = "defaults::brightness_contrast_contrast",
            serialize_with = "super::finite"
        )]
        contrast: f64,
        #[serde(default = "defaults::brightness_contrast_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "curves")]
    Curves {
        #[serde(serialize_with = "super::finite_points")]
        points: Vec<(f64, f64)>,
        #[serde(default = "defaults::curves_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "auto_level")]
    AutoLevel {
        #[serde(default = "defaults::auto_level_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "contrast_stretch")]
    ContrastStretch {
        #[serde(
            default = "defaults::contrast_stretch_black",
            serialize_with = "super::finite"
        )]
        black: f64,
        #[serde(
            default = "defaults::contrast_stretch_white",
            serialize_with = "super::finite"
        )]
        white: f64,
        #[serde(default = "defaults::contrast_stretch_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "normalize")]
    Normalize {
        #[serde(default = "defaults::normalize_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "invert")]
    Invert {
        #[serde(default = "defaults::invert_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "threshold")]
    Threshold {
        #[serde(serialize_with = "super::finite")]
        value: f64,
        #[serde(default = "defaults::threshold_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "posterize")]
    Posterize {
        levels: u32,
        #[serde(default = "defaults::posterize_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "lut")]
    Lut {
        #[serde(serialize_with = "super::finite_list")]
        table: Vec<f64>,
        #[serde(default = "defaults::lut_channels")]
        channels: super::ChannelsV1,
    },
    #[serde(rename = "draw_rect")]
    DrawRect {
        rect: super::RectV1,
        #[serde(serialize_with = "super::finite_list")]
        color: Vec<f64>,
        #[serde(default = "defaults::draw_rect_thickness")]
        thickness: u32,
    },
    #[serde(rename = "draw_circle")]
    DrawCircle {
        center: (u64, u64),
        radius: u32,
        #[serde(serialize_with = "super::finite_list")]
        color: Vec<f64>,
        #[serde(default = "defaults::draw_circle_thickness")]
        thickness: u32,
    },
}

impl OpV1 {
    /// 操作の名前 (`op`)。
    pub(crate) fn name(&self) -> &'static str {
        match self {
            OpV1::Crop { .. } => "crop",
            OpV1::Pad { .. } => "pad",
            OpV1::FlipVertical { .. } => "flip_vertical",
            OpV1::FlipHorizontal { .. } => "flip_horizontal",
            OpV1::Rotate90 { .. } => "rotate90",
            OpV1::Resize { .. } => "resize",
            OpV1::Gray { .. } => "gray",
            OpV1::To { .. } => "to",
            OpV1::Premultiply { .. } => "premultiply",
            OpV1::Unpremultiply { .. } => "unpremultiply",
            OpV1::Depth { .. } => "depth",
            OpV1::Channel { .. } => "channel",
            OpV1::Levels { .. } => "levels",
            OpV1::Gamma { .. } => "gamma",
            OpV1::BrightnessContrast { .. } => "brightness_contrast",
            OpV1::Curves { .. } => "curves",
            OpV1::AutoLevel { .. } => "auto_level",
            OpV1::ContrastStretch { .. } => "contrast_stretch",
            OpV1::Normalize { .. } => "normalize",
            OpV1::Invert { .. } => "invert",
            OpV1::Threshold { .. } => "threshold",
            OpV1::Posterize { .. } => "posterize",
            OpV1::Lut { .. } => "lut",
            OpV1::DrawRect { .. } => "draw_rect",
            OpV1::DrawCircle { .. } => "draw_circle",
        }
    }

    /// 実行の操作にする。省略した値は版 1 の既定値 (`defaults`) になっている。
    ///
    /// 失敗するのは、操作を作るときの検査 (`resize` の大きさなど) だけ。
    pub(crate) fn into_op(self) -> miwake_core::Result<Op> {
        Ok(match self {
            OpV1::Crop {
                x,
                y,
                width,
                height,
            } => Op::Crop {
                rect: miwake_core::Rect::new(x, y, width, height),
            },
            OpV1::Pad {
                left,
                top,
                right,
                bottom,
                mode,
                fill,
            } => {
                let mode: miwake_ops::geometry::PadMode = mode.into();
                Op::Pad {
                    left,
                    top,
                    right,
                    bottom,
                    mode,
                    fill,
                }
            }
            OpV1::FlipVertical {} => Op::FlipVertical,
            OpV1::FlipHorizontal {} => Op::FlipHorizontal,
            OpV1::Rotate90 { turns } => Op::Rotate90 { turns },
            OpV1::Resize {
                width,
                height,
                fit,
                filter,
                linear,
            } => {
                let fit: miwake_ops::resize::Fit = fit.into();
                let filter: miwake_ops::resize::Filter = filter.into();
                Op::Resize {
                    options: miwake_ops::resize::ResizeOptions::new(
                        miwake_ops::resize::TargetSize::from_sides(width, height)?,
                    )
                    .with_fit(fit)
                    .with_filter(filter)
                    .with_linear(linear),
                }
            }
            OpV1::Gray { weights } => {
                let weights: miwake_ops::color::GrayWeights = weights.into();
                Op::Gray { weights }
            }
            OpV1::To { layout } => {
                let layout: miwake_core::Layout = layout.into();
                Op::To { layout }
            }
            OpV1::Premultiply {} => Op::Premultiply,
            OpV1::Unpremultiply {} => Op::Unpremultiply,
            OpV1::Depth { r#type } => {
                let r#type: miwake_core::SampleType = r#type.into();
                Op::Depth { sample: r#type }
            }
            OpV1::Channel { i } => Op::Channel { index: i },
            OpV1::Levels {
                black,
                white,
                gamma,
                out_black,
                out_white,
                channels,
            } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Levels {
                    levels: miwake_ops::tone::Levels {
                        black,
                        white,
                        gamma,
                        out_black,
                        out_white,
                    },
                    channels,
                }
            }
            OpV1::Gamma { g, channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Gamma { g, channels }
            }
            OpV1::BrightnessContrast {
                brightness,
                contrast,
                channels,
            } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::BrightnessContrast {
                    brightness,
                    contrast,
                    channels,
                }
            }
            OpV1::Curves { points, channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Curves { points, channels }
            }
            OpV1::AutoLevel { channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::AutoLevel { channels }
            }
            OpV1::ContrastStretch {
                black,
                white,
                channels,
            } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::ContrastStretch {
                    black,
                    white,
                    channels,
                }
            }
            OpV1::Normalize { channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Normalize { channels }
            }
            OpV1::Invert { channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Invert { channels }
            }
            OpV1::Threshold { value, channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Threshold { value, channels }
            }
            OpV1::Posterize { levels, channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Posterize { levels, channels }
            }
            OpV1::Lut { table, channels } => {
                let channels: miwake_ops::Channels = channels.into();
                Op::Lut { table, channels }
            }
            OpV1::DrawRect {
                rect,
                color,
                thickness,
            } => {
                let rect: miwake_core::Rect = rect.into();
                Op::DrawRect {
                    rect,
                    color,
                    thickness,
                }
            }
            OpV1::DrawCircle {
                center,
                radius,
                color,
                thickness,
            } => Op::DrawCircle {
                center,
                radius,
                color,
                thickness,
            },
        })
    }

    /// 実行の操作から作る。すべての値を持つ。
    pub(crate) fn from_op(op: &Op) -> OpV1 {
        match op {
            Op::Crop { rect } => OpV1::Crop {
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
            },
            Op::Pad {
                left,
                top,
                right,
                bottom,
                mode,
                fill,
            } => OpV1::Pad {
                left: *left,
                top: *top,
                right: *right,
                bottom: *bottom,
                mode: PadModeV1::from(*mode),
                fill: fill.clone(),
            },
            Op::FlipVertical => OpV1::FlipVertical {},
            Op::FlipHorizontal => OpV1::FlipHorizontal {},
            Op::Rotate90 { turns } => OpV1::Rotate90 { turns: *turns },
            Op::Resize { options } => OpV1::Resize {
                width: options.target.width(),
                height: options.target.height(),
                fit: FitV1::from(options.fit),
                filter: FilterV1::from(options.filter),
                linear: options.linear,
            },
            Op::Gray { weights } => OpV1::Gray {
                weights: GrayWeightsV1::from(*weights),
            },
            Op::To { layout } => OpV1::To {
                layout: LayoutV1::from(*layout),
            },
            Op::Premultiply => OpV1::Premultiply {},
            Op::Unpremultiply => OpV1::Unpremultiply {},
            Op::Depth { sample } => OpV1::Depth {
                r#type: SampleTypeV1::from(*sample),
            },
            Op::Channel { index } => OpV1::Channel { i: *index },
            Op::Levels { levels, channels } => OpV1::Levels {
                black: levels.black,
                white: levels.white,
                gamma: levels.gamma,
                out_black: levels.out_black,
                out_white: levels.out_white,
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Gamma { g, channels } => OpV1::Gamma {
                g: *g,
                channels: super::ChannelsV1::from(*channels),
            },
            Op::BrightnessContrast {
                brightness,
                contrast,
                channels,
            } => OpV1::BrightnessContrast {
                brightness: *brightness,
                contrast: *contrast,
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Curves { points, channels } => OpV1::Curves {
                points: points.clone(),
                channels: super::ChannelsV1::from(*channels),
            },
            Op::AutoLevel { channels } => OpV1::AutoLevel {
                channels: super::ChannelsV1::from(*channels),
            },
            Op::ContrastStretch {
                black,
                white,
                channels,
            } => OpV1::ContrastStretch {
                black: *black,
                white: *white,
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Normalize { channels } => OpV1::Normalize {
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Invert { channels } => OpV1::Invert {
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Threshold { value, channels } => OpV1::Threshold {
                value: *value,
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Posterize { levels, channels } => OpV1::Posterize {
                levels: *levels,
                channels: super::ChannelsV1::from(*channels),
            },
            Op::Lut { table, channels } => OpV1::Lut {
                table: table.clone(),
                channels: super::ChannelsV1::from(*channels),
            },
            Op::DrawRect {
                rect,
                color,
                thickness,
            } => OpV1::DrawRect {
                rect: super::RectV1::from(*rect),
                color: color.clone(),
                thickness: *thickness,
            },
            Op::DrawCircle {
                center,
                radius,
                color,
                thickness,
            } => OpV1::DrawCircle {
                center: *center,
                radius: *radius,
                color: color.clone(),
                thickness: *thickness,
            },
        }
    }
}

/// 版 1 で固定した既定値。Rust の型の既定値とは独立に決めてある。
mod defaults {
    pub(super) fn pad_left() -> u32 {
        0
    }

    pub(super) fn pad_top() -> u32 {
        0
    }

    pub(super) fn pad_right() -> u32 {
        0
    }

    pub(super) fn pad_bottom() -> u32 {
        0
    }

    pub(super) fn pad_mode() -> super::PadModeV1 {
        super::PadModeV1::Constant
    }

    pub(super) fn pad_fill() -> Vec<f64> {
        vec![0.0]
    }

    pub(super) fn rotate90_turns() -> i32 {
        1
    }

    pub(super) fn resize_fit() -> super::FitV1 {
        super::FitV1::Stretch
    }

    pub(super) fn resize_filter() -> super::FilterV1 {
        super::FilterV1::Lanczos3
    }

    pub(super) fn resize_linear() -> bool {
        false
    }

    pub(super) fn gray_weights() -> super::GrayWeightsV1 {
        super::GrayWeightsV1::Bt601
    }

    pub(super) fn levels_black() -> f64 {
        0.0
    }

    pub(super) fn levels_white() -> f64 {
        1.0
    }

    pub(super) fn levels_gamma() -> f64 {
        1.0
    }

    pub(super) fn levels_out_black() -> f64 {
        0.0
    }

    pub(super) fn levels_out_white() -> f64 {
        1.0
    }

    pub(super) fn levels_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn gamma_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn brightness_contrast_brightness() -> f64 {
        0.0
    }

    pub(super) fn brightness_contrast_contrast() -> f64 {
        0.0
    }

    pub(super) fn brightness_contrast_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn curves_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn auto_level_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn contrast_stretch_black() -> f64 {
        0.0
    }

    pub(super) fn contrast_stretch_white() -> f64 {
        0.0
    }

    pub(super) fn contrast_stretch_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn normalize_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn invert_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn threshold_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn posterize_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn lut_channels() -> super::super::ChannelsV1 {
        super::super::ChannelsV1(miwake_ops::Channels::Color)
    }

    pub(super) fn draw_rect_thickness() -> u32 {
        1
    }

    pub(super) fn draw_circle_thickness() -> u32 {
        1
    }
}

/// チャネルの並び。メモリはインターリーブ。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum LayoutV1 {
    /// グレー。
    #[serde(rename = "gray")]
    Gray,
    /// グレーとアルファ。
    #[serde(rename = "graya")]
    GrayA,
    /// 赤、緑、青。
    #[serde(rename = "rgb")]
    Rgb,
    /// 赤、緑、青、アルファ。
    #[serde(rename = "rgba")]
    Rgba,
    /// 青、緑、赤 (OpenCV)。
    #[serde(rename = "bgr")]
    Bgr,
    /// 青、緑、赤、アルファ。
    #[serde(rename = "bgra")]
    Bgra,
}

impl From<LayoutV1> for miwake_core::Layout {
    fn from(v: LayoutV1) -> Self {
        match v {
            LayoutV1::Gray => Self::Gray,
            LayoutV1::GrayA => Self::GrayA,
            LayoutV1::Rgb => Self::Rgb,
            LayoutV1::Rgba => Self::Rgba,
            LayoutV1::Bgr => Self::Bgr,
            LayoutV1::Bgra => Self::Bgra,
        }
    }
}

impl From<miwake_core::Layout> for LayoutV1 {
    fn from(v: miwake_core::Layout) -> Self {
        match v {
            miwake_core::Layout::Gray => Self::Gray,
            miwake_core::Layout::GrayA => Self::GrayA,
            miwake_core::Layout::Rgb => Self::Rgb,
            miwake_core::Layout::Rgba => Self::Rgba,
            miwake_core::Layout::Bgr => Self::Bgr,
            miwake_core::Layout::Bgra => Self::Bgra,
        }
    }
}

/// サンプルの型。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum SampleTypeV1 {
    /// 0〜255。
    #[serde(rename = "u8")]
    U8,
    /// 0〜65535。
    #[serde(rename = "u16")]
    U16,
    /// 公称の範囲は 0.0〜1.0。範囲外の値も保持する。
    #[serde(rename = "f32")]
    F32,
}

impl From<SampleTypeV1> for miwake_core::SampleType {
    fn from(v: SampleTypeV1) -> Self {
        match v {
            SampleTypeV1::U8 => Self::U8,
            SampleTypeV1::U16 => Self::U16,
            SampleTypeV1::F32 => Self::F32,
        }
    }
}

impl From<miwake_core::SampleType> for SampleTypeV1 {
    fn from(v: miwake_core::SampleType) -> Self {
        match v {
            miwake_core::SampleType::U8 => Self::U8,
            miwake_core::SampleType::U16 => Self::U16,
            miwake_core::SampleType::F32 => Self::F32,
        }
    }
}

/// グレー化の重み。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum GrayWeightsV1 {
    /// ITU-R BT.601 (0.299, 0.587, 0.114)。u8 と u16 の結果は OpenCV の COLOR_RGB2GRAY と一致する。
    #[serde(rename = "bt601")]
    Bt601,
    /// ITU-R BT.709 (0.2126, 0.7152, 0.0722)。
    #[serde(rename = "bt709")]
    Bt709,
    /// R、G、B の平均。
    #[serde(rename = "average")]
    Average,
}

impl From<GrayWeightsV1> for miwake_ops::color::GrayWeights {
    fn from(v: GrayWeightsV1) -> Self {
        match v {
            GrayWeightsV1::Bt601 => Self::Bt601,
            GrayWeightsV1::Bt709 => Self::Bt709,
            GrayWeightsV1::Average => Self::Average,
        }
    }
}

impl From<miwake_ops::color::GrayWeights> for GrayWeightsV1 {
    fn from(v: miwake_ops::color::GrayWeights) -> Self {
        match v {
            miwake_ops::color::GrayWeights::Bt601 => Self::Bt601,
            miwake_ops::color::GrayWeights::Bt709 => Self::Bt709,
            miwake_ops::color::GrayWeights::Average => Self::Average,
        }
    }
}

/// pad の余白の埋め方。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum PadModeV1 {
    /// 指定した色 (fill)。
    #[serde(rename = "constant")]
    Constant,
    /// 端の画素を延ばす (OpenCV の BORDER_REPLICATE)。
    #[serde(rename = "edge")]
    Edge,
    /// 端の画素を軸に折り返す。端の画素は繰り返さない (OpenCV の BORDER_REFLECT_101)。
    #[serde(rename = "reflect")]
    Reflect,
}

impl From<PadModeV1> for miwake_ops::geometry::PadMode {
    fn from(v: PadModeV1) -> Self {
        match v {
            PadModeV1::Constant => Self::Constant,
            PadModeV1::Edge => Self::Edge,
            PadModeV1::Reflect => Self::Reflect,
        }
    }
}

impl From<miwake_ops::geometry::PadMode> for PadModeV1 {
    fn from(v: miwake_ops::geometry::PadMode) -> Self {
        match v {
            miwake_ops::geometry::PadMode::Constant => Self::Constant,
            miwake_ops::geometry::PadMode::Edge => Self::Edge,
            miwake_ops::geometry::PadMode::Reflect => Self::Reflect,
        }
    }
}

/// resize で幅と高さの両方を指定したときの合わせ方。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum FitV1 {
    /// 指定した大きさにそのまま引き伸ばす (縦横比は保たない)。
    #[serde(rename = "stretch")]
    Stretch,
    /// 縦横比を保ち、枠に収まる最大の大きさにする。
    #[serde(rename = "contain")]
    Contain,
    /// 縦横比を保ち、枠を覆う最小の大きさにしてから、中央を枠の大きさで切り出す。
    #[serde(rename = "cover")]
    Cover,
}

impl From<FitV1> for miwake_ops::resize::Fit {
    fn from(v: FitV1) -> Self {
        match v {
            FitV1::Stretch => Self::Stretch,
            FitV1::Contain => Self::Contain,
            FitV1::Cover => Self::Cover,
        }
    }
}

impl From<miwake_ops::resize::Fit> for FitV1 {
    fn from(v: miwake_ops::resize::Fit) -> Self {
        match v {
            miwake_ops::resize::Fit::Stretch => Self::Stretch,
            miwake_ops::resize::Fit::Contain => Self::Contain,
            miwake_ops::resize::Fit::Cover => Self::Cover,
        }
    }
}

/// 再標本化のフィルタ。
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum FilterV1 {
    /// 最近傍。
    #[serde(rename = "nearest")]
    Nearest,
    /// 箱 (台 0.5)。縮小では、出力画素と重なる面積に応じて入力画素を加重平均する。
    #[serde(rename = "box")]
    Box,
    /// 双線形 (三角、台 1)。
    #[serde(rename = "bilinear")]
    Bilinear,
    /// 双 3 次 (Catmull-Rom、a = -0.5、台 2)。
    #[serde(rename = "bicubic")]
    Bicubic,
    /// Mitchell-Netravali (B = C = 1/3、台 2)。
    #[serde(rename = "mitchell")]
    Mitchell,
    /// Lanczos (3 ローブ、台 3)。
    #[serde(rename = "lanczos3")]
    Lanczos3,
}

impl From<FilterV1> for miwake_ops::resize::Filter {
    fn from(v: FilterV1) -> Self {
        match v {
            FilterV1::Nearest => Self::Nearest,
            FilterV1::Box => Self::Box,
            FilterV1::Bilinear => Self::Bilinear,
            FilterV1::Bicubic => Self::Bicubic,
            FilterV1::Mitchell => Self::Mitchell,
            FilterV1::Lanczos3 => Self::Lanczos3,
        }
    }
}

impl From<miwake_ops::resize::Filter> for FilterV1 {
    fn from(v: miwake_ops::resize::Filter) -> Self {
        match v {
            miwake_ops::resize::Filter::Nearest => Self::Nearest,
            miwake_ops::resize::Filter::Box => Self::Box,
            miwake_ops::resize::Filter::Bilinear => Self::Bilinear,
            miwake_ops::resize::Filter::Bicubic => Self::Bicubic,
            miwake_ops::resize::Filter::Mitchell => Self::Mitchell,
            miwake_ops::resize::Filter::Lanczos3 => Self::Lanczos3,
        }
    }
}

/// リファレンスに載せる例。試験で読めることを確かめる。
#[cfg(test)]
pub(crate) const EXAMPLES: &[&str] = &[
    r#"{"op": "crop", "x": 100, "y": 80, "width": 640, "height": 360}"#,
    r#"{"op": "pad", "left": 8, "top": 8, "right": 8, "bottom": 8, "mode": "edge"}"#,
    r#"{"op": "flip_vertical"}"#,
    r#"{"op": "flip_horizontal"}"#,
    r#"{"op": "rotate90", "turns": 3}"#,
    r#"{"op": "resize", "width": 320}"#,
    r#"{"op": "gray", "weights": "bt709"}"#,
    r#"{"op": "to", "layout": "bgra"}"#,
    r#"{"op": "premultiply"}"#,
    r#"{"op": "unpremultiply"}"#,
    r#"{"op": "depth", "type": "f32"}"#,
    r#"{"op": "channel", "i": 3}"#,
    r#"{"op": "levels", "black": 0.1, "white": 0.9, "gamma": 1.2}"#,
    r#"{"op": "gamma", "g": 2.2}"#,
    r#"{"op": "brightness_contrast", "brightness": 0.1, "contrast": 0.2}"#,
    r#"{"op": "curves", "points": [[0, 0], [0.5, 0.6], [1, 1]]}"#,
    r#"{"op": "auto_level"}"#,
    r#"{"op": "contrast_stretch", "black": 0.01, "white": 0.01}"#,
    r#"{"op": "normalize"}"#,
    r#"{"op": "invert"}"#,
    r#"{"op": "threshold", "value": 0.5}"#,
    r#"{"op": "posterize", "levels": 4}"#,
    r#"{"op": "lut", "table": [0, 0.2, 1]}"#,
    r#"{"op": "draw_rect", "rect": {"x": 10, "y": 10, "width": 50, "height": 30}, "color": [1, 0, 0], "thickness": 2}"#,
    r#"{"op": "draw_circle", "center": [30, 20], "radius": 12, "color": [1, 0, 0], "thickness": 3}"#,
];
