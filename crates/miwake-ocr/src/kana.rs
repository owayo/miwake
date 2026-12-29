//! 小書きの仮名の補正。
//!
//! モデルは行をどれも同じ高さに縮尺するので、1 文字だけの行では「あ」と「ぁ」の見分けが付かない。
//! 小書きの仮名は字面の下寄りに書く。1 字だけを切り出した画像では、ページが字の枠になるので、
//! 行の中心がページの上端から高さの [`SMALL_KANA_CENTER`] 以上の位置にあれば、小書きに直す。
//! この中心位置の下限は旧エンジンと同じ。
//!
//! 行が 1 つでも、行の高さがページの高さの 1/6 未満なら、余白が広すぎて字の枠にならない。
//! 例えば大きな画面の下半分に「あ」が 1 字だけあっても、「ぁ」には直さない。
//!
//! 行が 2 つ以上あるページには当てない。行の上下の位置はページのどこに書いたかで決まり、字の大きさを
//! 表さない (ページの下半分にある 1 文字の行が、どれも小書きになってしまう)。
//!
//! 呼ぶ側が領域を渡して読むとき ([`Engine::recognize_lines`](crate::Engine::recognize_lines)) にも
//! 当てない。領域の位置は呼ぶ側が決めたもので、字の枠ではない。
//!
//! 2 文字以上の行にも当てない。行には複数の字があり、1 字ごとの位置は分からない (隣の字と比べられる
//! ので、モデルはそこを正しく読む)。
//!
//! 縦に長いページ (高さが幅の [`GLYPH_FRAME_ASPECT`] 倍を超える) の縦書きの行にも当てない。ページが
//! 字の枠にならず、行の上下の位置は、列のどこに字を書いたかで決まる。

use miwake_core::Rect;

use crate::layout::GLYPH_FRAME_ASPECT;
use crate::result::Direction;

/// 小書きとみなす、ページの高さに対する行の中心の位置の下限。
pub(crate) const SMALL_KANA_CENTER: f32 = 0.525;

/// 小書きの補正が見るページ。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Page {
    /// ページの幅。
    pub width: u32,
    /// ページの高さ。
    pub height: u32,
    /// 行の検出が見つけた行の数。呼ぶ側が領域を渡したページは `None` (領域の位置は字の大きさを
    /// 表さないので、小書きには直さない)。
    pub lines: Option<usize>,
}

/// 仮名の小書きの形。対応が無ければ `None`。
fn small_form(c: char) -> Option<char> {
    Some(match c {
        'あ' => 'ぁ',
        'い' => 'ぃ',
        'う' => 'ぅ',
        'え' => 'ぇ',
        'お' => 'ぉ',
        'つ' => 'っ',
        'や' => 'ゃ',
        'ゆ' => 'ゅ',
        'よ' => 'ょ',
        'わ' => 'ゎ',
        'か' => 'ゕ',
        'け' => 'ゖ',
        'ア' => 'ァ',
        'イ' => 'ィ',
        'ウ' => 'ゥ',
        'エ' => 'ェ',
        'オ' => 'ォ',
        'ツ' => 'ッ',
        'ヤ' => 'ャ',
        'ユ' => 'ュ',
        'ヨ' => 'ョ',
        'ワ' => 'ヮ',
        'カ' => 'ヵ',
        'ケ' => 'ヶ',
        _ => return None,
    })
}

/// 仮名の種類。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Script {
    /// 平仮名。
    Hiragana,
    /// 片仮名。
    Katakana,
}

/// 仮名の字 `c` の種類。長音符、中黒、踊り字 (「ゝ」「ヽ」) と、仮名でない字は `None`。
pub(crate) fn script(c: char) -> Option<Script> {
    match c {
        'ぁ'..='ゖ' => Some(Script::Hiragana),
        'ァ'..='ヺ' => Some(Script::Katakana),
        _ => None,
    }
}

/// 小書きの仮名の、大きい形 ([`small_form`] の逆)。小書きの仮名でなければ `None`。
pub(crate) fn large_form(c: char) -> Option<char> {
    Some(match c {
        'ぁ' => 'あ',
        'ぃ' => 'い',
        'ぅ' => 'う',
        'ぇ' => 'え',
        'ぉ' => 'お',
        'っ' => 'つ',
        'ゃ' => 'や',
        'ゅ' => 'ゆ',
        'ょ' => 'よ',
        'ゎ' => 'わ',
        'ゕ' => 'か',
        'ゖ' => 'け',
        'ァ' => 'ア',
        'ィ' => 'イ',
        'ゥ' => 'ウ',
        'ェ' => 'エ',
        'ォ' => 'オ',
        'ッ' => 'ツ',
        'ャ' => 'ヤ',
        'ュ' => 'ユ',
        'ョ' => 'ヨ',
        'ヮ' => 'ワ',
        'ヵ' => 'カ',
        'ヶ' => 'ケ',
        _ => return None,
    })
}

/// 1 文字の行の、ページの高さに対する行の中心の位置。1 文字でないか、ページの高さが 0 なら `None`。
pub(crate) fn line_center(text: &str, bbox: &Rect, page_height: u32) -> Option<f32> {
    let mut chars = text.chars();
    chars.next()?;
    if chars.next().is_some() || page_height == 0 {
        return None;
    }
    Some((bbox.y as f32 + bbox.height as f32 / 2.0) / page_height as f32)
}

/// 行が 1 つだけのページの、1 文字の行の仮名を、行が下寄りなら小書きにした文字列。直さないときは
/// `None`。`direction` は行の書字方向。
pub(crate) fn correct_small_kana(
    text: &str,
    bbox: &Rect,
    direction: Direction,
    page: Page,
) -> Option<String> {
    if page.lines != Some(1) || bbox.height < page.height.div_ceil(6) {
        return None;
    }
    let tall = f64::from(page.height) > f64::from(page.width) * f64::from(GLYPH_FRAME_ASPECT);
    if direction == Direction::Vertical && tall {
        return None;
    }
    let center = line_center(text, bbox, page.height)?;
    let small = small_form(text.chars().next()?)?;
    (center >= SMALL_KANA_CENTER).then(|| small.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 行が 1 つだけの、幅 100・高さ `height` のページ。
    fn frame(height: u32) -> Page {
        Page {
            width: 100,
            height,
            lines: Some(1),
        }
    }

    /// 横書きの行の補正。
    fn correct_small_kana(text: &str, bbox: &Rect, page: Page) -> Option<String> {
        super::correct_small_kana(text, bbox, Direction::Horizontal, page)
    }

    #[test]
    fn kana_have_a_script_and_marks_have_none() {
        for c in "あぁんゔゖ".chars() {
            assert_eq!(script(c), Some(Script::Hiragana), "{c}");
        }
        for c in "アァンヴヶヺ".chars() {
            assert_eq!(script(c), Some(Script::Katakana), "{c}");
        }
        for c in "ー・ゝヽ゛一口A1ｱ".chars() {
            assert_eq!(script(c), None, "{c}");
        }
    }

    #[test]
    fn the_large_form_undoes_the_small_form() {
        for c in "あいうえおつやゆよわかけアイウエオツヤユヨワカケ".chars()
        {
            assert_eq!(small_form(c).and_then(large_form), Some(c), "{c}");
        }
        assert_eq!(large_form('あ'), None);
        assert_eq!(large_form('ー'), None);
    }

    #[test]
    fn a_single_low_kana_becomes_small() {
        let low = Rect::new(0, 60, 20, 20);
        let high = Rect::new(0, 10, 20, 20);
        assert_eq!(
            correct_small_kana("つ", &low, frame(100)).as_deref(),
            Some("っ")
        );
        assert_eq!(
            correct_small_kana("ヨ", &low, frame(100)).as_deref(),
            Some("ョ")
        );
        assert_eq!(correct_small_kana("つ", &high, frame(100)), None);
        // 行の高さがページの 1/6 なら位置で決めるが、1/6 に満たないときは直さない
        assert_eq!(
            correct_small_kana("つ", &low, frame(120)).as_deref(),
            Some("っ")
        );
        assert_eq!(correct_small_kana("つ", &low, frame(121)), None);
        // 対応の無い字、2 文字以上、高さ 0 は直さない
        assert_eq!(correct_small_kana("ん", &low, frame(100)), None);
        assert_eq!(correct_small_kana("つつ", &low, frame(100)), None);
        assert_eq!(correct_small_kana("", &low, frame(100)), None);
        assert_eq!(correct_small_kana("つ", &low, frame(0)), None);
    }

    #[test]
    fn a_lone_kana_on_a_large_page_keeps_its_size_at_any_height() {
        let page = Page {
            width: 1280,
            height: 720,
            lines: Some(1),
        };
        for y in 0..=page.height - 48 {
            let bbox = Rect::new(600, y, 48, 48);
            for text in ["あ", "え", "お", "か", "け"] {
                assert_eq!(correct_small_kana(text, &bbox, page), None, "{text} at {y}");
            }
        }
    }

    #[test]
    fn the_threshold_is_inclusive() {
        // 中心 52.5 / 100
        let at = Rect::new(0, 30, 45, 45);
        assert_eq!(line_center("あ", &at, 100), Some(0.525));
        assert_eq!(
            correct_small_kana("あ", &at, frame(100)).as_deref(),
            Some("ぁ")
        );
        let above = Rect::new(0, 29, 45, 45);
        assert_eq!(correct_small_kana("あ", &above, frame(100)), None);
        assert_eq!(line_center("ab", &at, 100), None);
    }

    #[test]
    fn a_page_with_other_lines_keeps_the_large_kana() {
        // 同じ位置の同じ字でも、ページにほかの行があれば、位置は字の大きさを表さない
        let low = Rect::new(0, 60, 20, 20);
        // 呼ぶ側が領域を渡したページ (`None`) も、位置では決めない
        for lines in [Some(0), Some(2), Some(3), Some(40), None] {
            let page = Page {
                width: 100,
                height: 100,
                lines,
            };
            assert_eq!(
                correct_small_kana("つ", &low, page),
                None,
                "{lines:?} lines"
            );
            assert_eq!(
                correct_small_kana("ヨ", &low, page),
                None,
                "{lines:?} lines"
            );
        }
        // 行の中心は、ページの行の数に関係なく決まる
        assert_eq!(line_center("つ", &low, 100), Some(0.7));
    }

    #[test]
    fn a_vertical_line_on_a_tall_page_keeps_the_large_kana() {
        // 縦に長いページの列の下のほうにある 1 字。ページは字の枠ではないので、位置では決めない
        let low = Rect::new(25, 135, 50, 50);
        let tall = frame(201);
        let vertical = |page| super::correct_small_kana("つ", &low, Direction::Vertical, page);
        assert_eq!(vertical(tall), None);
        // 横書きの行と、1 字の枠 (高さが幅の 2 倍以下) のページの縦書きの行は、位置で決める
        assert_eq!(correct_small_kana("つ", &low, tall).as_deref(), Some("っ"));
        assert_eq!(vertical(frame(200)).as_deref(), Some("っ"));
    }
}
