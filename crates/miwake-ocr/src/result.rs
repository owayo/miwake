//! 認識の結果。

use miwake_core::{Error, Rect, Result};

/// 1 枚の画像の認識の結果。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct OcrResult {
    /// 入力の画像の幅。
    pub width: u32,
    /// 入力の画像の高さ。
    pub height: u32,
    /// この画像の行を見つけるのに使った方式。
    pub detection: Detection,
    /// 小さい画像を広げるか、大きい画像を検出モデルの入力の上限に収めた後の、幅と高さをそれぞれ丸める
    /// 前の倍率。
    /// [`Engine::recognize_in`](crate::Engine::recognize_in) では切り出した範囲に対する倍率。
    /// 検出モデルを使わなかったときは `None`。
    pub effective_detector_scale: Option<f64>,
    /// 読む順の行。文字が見つからなければ空。行を検出して読んだときは、何も読めなかった枠の行を
    /// 含まない。領域を渡して読んだとき
    /// ([`Engine::recognize_lines`](crate::Engine::recognize_lines)) は、領域と同じ順に 1 つずつ
    /// (何も読めなかった領域の行は、文字列が空。読みが空白だけのときも空にする)。
    pub lines: Vec<TextLine>,
}

/// 行の検出の方式。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Detection {
    /// 古典的な検出 (射影と連結成分)。検出モデルを付けたエンジンでも、小さい画像の行はこの方式で決め、
    /// 検出モデルは字の有無と範囲を確かめるのに使う。
    Classic,
    /// 学習した検出 (DB の検出モデル)。
    Learned {
        /// 指定した入力の倍率。画像の大きさに合わせて変える前の値。実際に使った倍率は
        /// [`OcrResult::effective_detector_scale`]。
        scale: f64,
    },
    /// 行の検出をしていない。呼ぶ側が渡した領域を読んだ
    /// ([`Engine::recognize_lines`](crate::Engine::recognize_lines))。
    Given,
}

impl Detection {
    /// 名前 (`classic` / `learned` / `given`)。
    pub const fn name(self) -> &'static str {
        match self {
            Detection::Classic => "classic",
            Detection::Learned { .. } => "learned",
            Detection::Given => "given",
        }
    }
}

/// 読む領域。1 つの領域を 1 行として読む
/// ([`Engine::recognize_lines`](crate::Engine::recognize_lines))。
///
/// ```
/// use miwake_core::{Error, Rect, Result};
/// use miwake_ocr::{Direction, LineRegion};
///
/// let caption = LineRegion::new(Rect::new(40, 600, 1200, 48));
/// assert_eq!(caption.direction, Direction::Horizontal);
/// let column = LineRegion::new(Rect::new(900, 80, 40, 400)).direction(Direction::Vertical);
/// assert_eq!(column.rect.height, 400);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LineRegion {
    /// 行の矩形 (渡す画像の座標、半開区間)。そのまま切り出して読む。
    pub rect: Rect,
    /// 書字方向。
    pub direction: Direction,
}

impl LineRegion {
    /// 横書きの領域。
    pub const fn new(rect: Rect) -> LineRegion {
        LineRegion {
            rect,
            direction: Direction::Horizontal,
        }
    }

    /// 書字方向を指定する。
    pub const fn direction(mut self, direction: Direction) -> LineRegion {
        self.direction = direction;
        self
    }
}

/// 読んだ行の矩形と書字方向の領域。ルビは引き継がない。
impl From<&TextLine> for LineRegion {
    fn from(line: &TextLine) -> LineRegion {
        LineRegion::new(line.bbox).direction(line.direction)
    }
}

impl OcrResult {
    /// 画像の大きさ、検出の方式と入力の上限を反映した倍率、読む順に並べた行から認識の結果を作る。
    pub fn new(
        width: u32,
        height: u32,
        detection: Detection,
        effective_detector_scale: Option<f64>,
        lines: Vec<TextLine>,
    ) -> Self {
        Self {
            width,
            height,
            detection,
            effective_detector_scale,
            lines,
        }
    }

    /// 行の文字列を読む順に改行 (LF) でつないだもの。
    pub fn full_text(&self) -> String {
        let mut text = String::new();
        for (i, line) in self.lines.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            text.push_str(&line.text);
        }
        text
    }
}

/// 認識した 1 行。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TextLine {
    /// 辞書補正後の文字列。英数字と幅違いのある記号は半角、カタカナは全角。
    pub text: String,
    /// 行の矩形 (入力の画像の座標、半開区間)。検出した行は、検出のときに含めた余白も矩形に含む。
    /// 認識用の入力面で足した余白 (縦書きの列の左右など) は含まない。領域を渡して読んだ行は、
    /// 渡した矩形。
    pub bbox: Rect,
    /// 読んだ方向。
    pub direction: Direction,
    /// 確信度 (0〜1)。補正の辞書で置き換える前の認識の値。
    pub confidence: f32,
    /// ルビ (ふりがな) の矩形。[`Options::ruby_separation`](crate::Options::ruby_separation)
    /// が偽なら空。領域を渡して読んだ行でも空。ルビの文字はまだ読まない。
    pub ruby: Vec<Rect>,
}

impl TextLine {
    /// 認識した文字列と位置、書字方向、確信度、ルビの矩形から 1 行を作る。
    pub fn new(
        text: String,
        bbox: Rect,
        direction: Direction,
        confidence: f32,
        ruby: Vec<Rect>,
    ) -> Self {
        Self {
            text,
            bbox,
            direction,
            confidence,
            ruby,
        }
    }
}

/// 行の書字方向。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// 横書き (左から右)。
    Horizontal,
    /// 縦書き (上から下。列は右から左の順に並べる)。
    Vertical,
}

impl Direction {
    /// 名前 (`horizontal` / `vertical`)。
    pub const fn name(self) -> &'static str {
        match self {
            Direction::Horizontal => "horizontal",
            Direction::Vertical => "vertical",
        }
    }

    /// 名前から作る (大文字小文字と前後の空白は無視する)。
    pub fn parse(name: &str) -> Result<Direction> {
        match name.trim().to_ascii_lowercase().as_str() {
            "horizontal" => Ok(Direction::Horizontal),
            "vertical" => Ok(Direction::Vertical),
            _ => Err(Error::invalid(format!(
                "unknown direction {name:?} (expected horizontal or vertical)"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str) -> TextLine {
        TextLine {
            text: text.into(),
            bbox: Rect::new(0, 0, 1, 1),
            direction: Direction::Horizontal,
            confidence: 1.0,
            ruby: Vec::new(),
        }
    }

    #[test]
    fn full_text_joins_lines_with_line_feeds() {
        let mut result = OcrResult {
            width: 1,
            height: 1,
            detection: Detection::Classic,
            effective_detector_scale: None,
            lines: Vec::new(),
        };
        assert_eq!(result.detection.name(), "classic");
        assert_eq!(Detection::Learned { scale: 1.5 }.name(), "learned");
        assert_eq!(Detection::Given.name(), "given");
        assert_eq!(result.full_text(), "");
        result.lines = vec![line("ab"), line(""), line("c")];
        assert_eq!(result.full_text(), "ab\n\nc");
    }

    #[test]
    fn directions_have_names() {
        for direction in [Direction::Horizontal, Direction::Vertical] {
            assert_eq!(Direction::parse(direction.name()).unwrap(), direction);
        }
        assert_eq!(Direction::Vertical.name(), "vertical");
        assert_eq!(
            Direction::parse(" Horizontal ").unwrap(),
            Direction::Horizontal
        );
        let error = Direction::parse("up").unwrap_err();
        assert_eq!(error.kind(), miwake_core::ErrorKind::InvalidArgument);
        assert_eq!(
            error.to_string(),
            "unknown direction \"up\" (expected horizontal or vertical)"
        );
    }

    #[test]
    fn a_region_is_horizontal_unless_told_otherwise() {
        let rect = Rect::new(3, 4, 50, 12);
        let region = LineRegion::new(rect);
        assert_eq!(
            (region.rect, region.direction),
            (rect, Direction::Horizontal)
        );
        let column = region.direction(Direction::Vertical);
        assert_eq!((column.rect, column.direction), (rect, Direction::Vertical));
        // 読んだ行からは、矩形と向きを引き継ぐ
        let read = TextLine {
            direction: Direction::Vertical,
            ruby: vec![Rect::new(0, 0, 2, 2)],
            ..line("ab")
        };
        assert_eq!(
            LineRegion::from(&read),
            LineRegion::new(read.bbox).direction(Direction::Vertical)
        );
    }
}
