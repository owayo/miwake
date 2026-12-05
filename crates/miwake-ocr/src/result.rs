//! 認識の結果。

use miwake_core::Rect;

/// 1 枚の画像の認識の結果。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct OcrResult {
    /// 入力の画像の幅。
    pub width: u32,
    /// 入力の画像の高さ。
    pub height: u32,
    /// 読む順の行。文字が見つからなければ空。
    pub lines: Vec<TextLine>,
}

impl OcrResult {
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
    /// 行の矩形 (入力の画像の座標、半開区間)。
    pub bbox: Rect,
    /// 読んだ方向。
    pub direction: Direction,
    /// 確信度 (0〜1)。補正の辞書で置き換える前の認識の値。
    pub confidence: f32,
    /// ルビ (ふりがな) の矩形。[`Options::ruby_separation`](crate::Options::ruby_separation)
    /// が偽なら空。ルビの文字はまだ読まない。
    pub ruby: Vec<Rect>,
}

/// 行の書字方向。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// 横書き (左から右)。
    Horizontal,
    /// 縦書き (上から下。列は右から左の順に並べる)。
    Vertical,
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
            lines: Vec::new(),
        };
        assert_eq!(result.full_text(), "");
        result.lines = vec![line("ab"), line(""), line("c")];
        assert_eq!(result.full_text(), "ab\n\nc");
    }
}
