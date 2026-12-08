//! 表示幅の統一。丸数字、組文字や互換漢字に別の意味を与える互換分解は行わない。

use unicode_normalization::char::{compose, decompose_compatible};

pub(crate) fn fold(c: char) -> char {
    match c {
        '　' => ' ',
        '！'..='～' => char::from_u32(c as u32 - 0xfee0).unwrap(),
        '｟' => '⦅',
        '｠' => '⦆',
        '￠' => '¢',
        '￡' => '£',
        '￢' => '¬',
        '￣' => '¯',
        '￤' => '¦',
        '￥' => '¥',
        '￦' => '₩',
        '。' => '｡',
        '「' => '｢',
        '」' => '｣',
        '、' => '､',
        '・' => '･',
        '│' => '￨',
        '←' => '￩',
        '↑' => '￪',
        '→' => '￫',
        '↓' => '￬',
        '■' => '￭',
        '○' => '￮',
        'ｦ'..='ﾟ' => {
            let mut full = c;
            decompose_compatible(c, |s| full = s);
            full
        }
        _ => c,
    }
}

fn is_japanese_letter(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | '㐀'..='鿿')
}

pub(crate) fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().map(fold).peekable();
    while let Some(c) = chars.next() {
        if ('ァ'..='ヿ').contains(&c)
            && let Some(&mark @ ('\u{3099}' | '\u{309a}')) = chars.peek()
            && let Some(voiced) = compose(c, mark)
        {
            out.push(voiced);
            chars.next();
        } else if c == '·'
            && (out.chars().next_back().is_some_and(is_japanese_letter)
                || chars.peek().copied().is_some_and(is_japanese_letter))
        {
            out.push('･');
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn output_width_preserves_text_and_numeric_separators() {
        let text = normalize("Ａｚ９，０００　￥５００！「ｶﾞｯﾂ･ﾎﾟｰｽﾞ」、ｳﾞ。①㌔﨑");
        assert_eq!(text, "Az9,000 ¥500!｢ガッツ･ポーズ｣､ヴ｡①㌔﨑");
        assert_eq!(normalize(&text), text);
        assert_eq!(
            normalize("ゲーム·音楽 値·A l·l 2·3"),
            "ゲーム･音楽 値･A l·l 2·3"
        );
    }
}
