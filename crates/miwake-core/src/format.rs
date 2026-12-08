use crate::{Error, Result};

/// 1 サンプル (1 チャネルの値) の型。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleType {
    /// 0〜255。
    U8,
    /// 0〜65535。
    U16,
    /// 0.0〜1.0 を公称の範囲とする。範囲外の値も保持する。
    F32,
}

impl SampleType {
    /// 1 サンプルのバイト数。
    pub const fn size(self) -> usize {
        match self {
            SampleType::U8 => 1,
            SampleType::U16 => 2,
            SampleType::F32 => 4,
        }
    }

    /// 公称の最大値。`u8` は 255、`u16` は 65535、`f32` は 1。
    pub const fn max_value(self) -> f64 {
        match self {
            SampleType::U8 => 255.0,
            SampleType::U16 => 65535.0,
            SampleType::F32 => 1.0,
        }
    }

    /// 整数の型かどうか。
    pub const fn is_integer(self) -> bool {
        matches!(self, SampleType::U8 | SampleType::U16)
    }

    /// 名前 (`u8` / `u16` / `f32`)。
    pub const fn name(self) -> &'static str {
        match self {
            SampleType::U8 => "u8",
            SampleType::U16 => "u16",
            SampleType::F32 => "f32",
        }
    }

    /// 名前から作る。`uint8` などの別名も受け付ける。
    pub fn parse(name: &str) -> Result<SampleType> {
        match name.to_ascii_lowercase().as_str() {
            "u8" | "uint8" => Ok(SampleType::U8),
            "u16" | "uint16" => Ok(SampleType::U16),
            "f32" | "float32" => Ok(SampleType::F32),
            other => Err(Error::invalid(format!(
                "unknown sample type {other:?} (expected u8, u16 or f32)"
            ))),
        }
    }
}

/// チャネルの並び。メモリはインターリーブ (画素ごとにチャネルが並ぶ)。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    Gray,
    GrayA,
    Rgb,
    Rgba,
    Bgr,
    Bgra,
}

impl Layout {
    /// すべての並び。
    pub const ALL: [Layout; 6] = [
        Layout::Gray,
        Layout::GrayA,
        Layout::Rgb,
        Layout::Rgba,
        Layout::Bgr,
        Layout::Bgra,
    ];

    /// 1 画素のチャネル数 (アルファを含む)。
    pub const fn channels(self) -> usize {
        match self {
            Layout::Gray => 1,
            Layout::GrayA => 2,
            Layout::Rgb | Layout::Bgr => 3,
            Layout::Rgba | Layout::Bgra => 4,
        }
    }

    /// 色のチャネル数 (アルファを除く)。
    pub const fn color_channels(self) -> usize {
        match self {
            Layout::Gray | Layout::GrayA => 1,
            _ => 3,
        }
    }

    /// アルファを持つかどうか。
    pub const fn has_alpha(self) -> bool {
        matches!(self, Layout::GrayA | Layout::Rgba | Layout::Bgra)
    }

    /// アルファのチャネルの位置。
    pub const fn alpha_index(self) -> Option<usize> {
        match self {
            Layout::GrayA => Some(1),
            Layout::Rgba | Layout::Bgra => Some(3),
            _ => None,
        }
    }

    /// グレーかどうか。
    pub const fn is_gray(self) -> bool {
        matches!(self, Layout::Gray | Layout::GrayA)
    }

    /// R、G、B のチャネルの位置。グレーでは `None`。
    pub const fn rgb_indices(self) -> Option<[usize; 3]> {
        match self {
            Layout::Rgb | Layout::Rgba => Some([0, 1, 2]),
            Layout::Bgr | Layout::Bgra => Some([2, 1, 0]),
            _ => None,
        }
    }

    /// 同じ色の並びで、アルファを足した (または保った) 並び。
    pub const fn with_alpha(self) -> Layout {
        match self {
            Layout::Gray | Layout::GrayA => Layout::GrayA,
            Layout::Rgb | Layout::Rgba => Layout::Rgba,
            Layout::Bgr | Layout::Bgra => Layout::Bgra,
        }
    }

    /// 同じ色の並びで、アルファを落とした並び。
    pub const fn without_alpha(self) -> Layout {
        match self {
            Layout::Gray | Layout::GrayA => Layout::Gray,
            Layout::Rgb | Layout::Rgba => Layout::Rgb,
            Layout::Bgr | Layout::Bgra => Layout::Bgr,
        }
    }

    /// 名前 (`gray` / `graya` / `rgb` / `rgba` / `bgr` / `bgra`)。
    pub const fn name(self) -> &'static str {
        match self {
            Layout::Gray => "gray",
            Layout::GrayA => "graya",
            Layout::Rgb => "rgb",
            Layout::Rgba => "rgba",
            Layout::Bgr => "bgr",
            Layout::Bgra => "bgra",
        }
    }

    /// 名前から作る。大文字と小文字は区別しない。
    pub fn parse(name: &str) -> Result<Layout> {
        match name.to_ascii_lowercase().as_str() {
            "gray" | "grey" | "l" => Ok(Layout::Gray),
            "graya" | "greya" | "la" => Ok(Layout::GrayA),
            "rgb" => Ok(Layout::Rgb),
            "rgba" => Ok(Layout::Rgba),
            "bgr" => Ok(Layout::Bgr),
            "bgra" => Ok(Layout::Bgra),
            other => Err(Error::invalid(format!(
                "unknown layout {other:?} (expected gray, graya, rgb, rgba, bgr or bgra)"
            ))),
        }
    }
}

/// 色空間。計算は既定で入力の値のまま行う。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ColorSpace {
    #[default]
    Srgb,
    Linear,
    Unknown,
}

/// 画素の形式。サンプルの型、チャネルの並び、アルファの乗算の有無、色空間。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PixelFormat {
    pub sample: SampleType,
    pub layout: Layout,
    /// アルファを乗算済みかどうか。既定は非乗算 (straight)。
    pub premultiplied: bool,
    pub color_space: ColorSpace,
}

impl PixelFormat {
    /// 非乗算、sRGB の形式を作る。
    pub const fn new(sample: SampleType, layout: Layout) -> PixelFormat {
        PixelFormat {
            sample,
            layout,
            premultiplied: false,
            color_space: ColorSpace::Srgb,
        }
    }

    /// 1 画素のバイト数。
    pub const fn bytes_per_pixel(&self) -> usize {
        self.sample.size() * self.layout.channels()
    }

    /// 1 画素のチャネル数。
    pub const fn channels(&self) -> usize {
        self.layout.channels()
    }

    /// アルファのある並びに限って、乗算済みの印を付ける。
    pub const fn with_premultiplied(self, value: bool) -> PixelFormat {
        PixelFormat {
            premultiplied: value && self.layout.has_alpha(),
            ..self
        }
    }

    /// 乗算済みの印を、元と先の両方にアルファがあるときだけ引き継ぐ。
    pub const fn with_layout(self, layout: Layout) -> PixelFormat {
        PixelFormat { layout, ..self }
            .with_premultiplied(self.premultiplied && self.layout.has_alpha())
    }

    /// サンプルの型だけを差し替えた形式。
    pub const fn with_sample(self, sample: SampleType) -> PixelFormat {
        PixelFormat { sample, ..self }
    }
}
