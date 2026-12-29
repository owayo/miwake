//! 表示幅の統一。丸数字、組文字や互換漢字に別の意味を与える互換分解は行わない。

use std::collections::HashSet;

use unicode_normalization::UnicodeNormalization;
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

/// 出力してよい文字の指定とモデルの字を照らし合わせるときの、同じ字とみなす組の代表。
///
/// 幅 ([`fold`]) と合成した形 (NFC) をそろえ、見た目で見分けの付かない記号は、どの符号位置で指定しても
/// 同じ字にする (「・」と「·」、「〜」と「～」、「−」と「-」、「µ」と「μ」)。長さや意味の違う「–」「—」「ー」は、
/// 別の字のままにする。
pub(crate) fn allowlist_key(c: char) -> char {
    let c = fold(c);
    let mut composed = std::iter::once(c).nfc();
    let c = match (composed.next(), composed.next()) {
        (Some(one), None) => one,
        _ => c,
    };
    match c {
        '\u{b7}' => '･',
        '\u{301c}' => '~',
        '\u{2212}' => '-',
        '\u{b5}' => '\u{3bc}',
        _ => c,
    }
}

/// 出力してよい文字の指定に含まれる字の代表 ([`allowlist_key`])。分解した形 (NFD) の仮名も合成する。
pub(crate) fn allowlist_keys(allowed: &str) -> HashSet<char> {
    let composed: String = allowed.nfc().collect();
    normalize(&composed).chars().map(allowlist_key).collect()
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
