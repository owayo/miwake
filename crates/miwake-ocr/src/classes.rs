//! クラス ID から文字への表と、復号候補を絞るマスク。
//!
//! 復号は各クラスの文字列の先頭の 1 文字を使う (旧エンジンと同じ。2 文字以上のクラスの扱いは後で
//! 直す)。blank、範囲外、空の文字列のクラスは文字を持たない。

use std::collections::HashMap;

use miwake_nn::ClassTable;

use crate::Charset;

/// `mise exec -- python tools/ja_kanji.py` で生成。従来の JIS モードの文字表は変えない。
const JA_KANJI: &str = include_str!("ja_kanji.txt");

/// JIS の文字 (第 1〜第 4 水準の漢字、常用漢字、仮名、全角と半角の英数字・記号)。符号位置の順で、
/// 空白と改行は区切り。
const JIS_CHARS: &str = include_str!("jis_chars.txt");

/// 復号に使うクラスの表。
#[derive(Clone, Debug)]
pub(crate) struct Classes {
    blank: usize,
    /// クラスごとの文字。
    chars: Vec<Option<char>>,
    /// 文字をほかのクラスと共有するか。
    shared: Vec<bool>,
    /// 日本語の認識で選んでよいクラス (blank を含む)。
    japanese: Vec<bool>,
    /// [`crate::Charset::Jis`] で選んでよいクラス (blank を含む)。
    jis: Vec<bool>,
}

impl Classes {
    pub fn new(table: &ClassTable) -> Classes {
        Classes::from_labels(table.iter(), table.blank())
    }

    /// ID の順のクラスの文字列 (blank は `None`) から作る。
    pub fn from_labels<'a>(
        labels: impl IntoIterator<Item = Option<&'a str>>,
        blank: usize,
    ) -> Classes {
        let chars: Vec<Option<char>> = labels
            .into_iter()
            .enumerate()
            .map(|(id, label)| {
                if id == blank {
                    None
                } else {
                    label.and_then(|l| l.chars().next())
                }
            })
            .collect();
        let mut counts: HashMap<char, usize> = HashMap::new();
        for c in chars.iter().flatten() {
            *counts.entry(*c).or_default() += 1;
        }
        let shared = chars
            .iter()
            .map(|c| c.is_some_and(|c| counts[&c] > 1))
            .collect();
        let mask = |allows: &dyn Fn(char) -> bool| {
            chars
                .iter()
                .enumerate()
                .map(|(id, c)| id == blank || c.is_some_and(allows))
                .collect()
        };
        let kanji: Vec<_> = JA_KANJI.lines().flat_map(str::chars).collect();
        let japanese = mask(&|c| japanese_char(c, &kanji));
        let jis_set = jis_chars();
        let jis = mask(&|c| jis_set.binary_search(&c).is_ok());
        Classes {
            blank,
            chars,
            shared,
            japanese,
            jis,
        }
    }

    /// クラスの数 (blank を含む)。
    pub fn len(&self) -> usize {
        self.chars.len()
    }

    /// blank の ID。
    pub fn blank(&self) -> usize {
        self.blank
    }

    /// クラスの文字。blank、範囲外、空の文字列は `None`。
    #[inline]
    pub fn char(&self, id: usize) -> Option<char> {
        self.chars.get(id).copied().flatten()
    }

    /// 文字をほかのクラスと共有するか。
    #[inline]
    pub fn shares_char(&self, id: usize) -> bool {
        self.shared.get(id).copied().unwrap_or(false)
    }

    /// 文字集合ごとの候補。全クラスを使うときはマスク不要。
    pub fn mask(&self, charset: Charset) -> Option<&[bool]> {
        match charset {
            Charset::Japanese => Some(&self.japanese),
            Charset::Full => None,
            Charset::Jis => Some(&self.jis),
        }
    }

    /// 指定した文字と元の文字集合との共通部分。CTC の blank は常に有効。
    pub fn character_mask(&self, allowed: &str, charset: Charset) -> Vec<bool> {
        let mask = self.mask(charset);
        let allowed: std::collections::HashSet<char> =
            crate::width::normalize(allowed).chars().collect();
        self.chars
            .iter()
            .enumerate()
            .map(|(id, ch)| {
                id == self.blank
                    || (mask.is_none_or(|m| m[id])
                        && ch.is_some_and(|c| allowed.contains(&crate::width::fold(c))))
            })
            .collect()
    }
}

/// 記号と数字を残し、文字は仮名、英字 (ローマ字の長音を含む) と日本語の漢字に絞る。
fn japanese_char(c: char, kanji: &[char]) -> bool {
    matches!(c, '々' | '〆' | '〻' | 'ぁ'..='ヿ' | 'ㇰ'..='ㇿ' | 'ｦ'..='ﾟ'
        | 'A'..='Z' | 'a'..='z' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
        || "ĀĪŪĒŌāīūēōÂÎÛÊÔâîûêô".contains(c)
        || c.is_numeric()
        || (!c.is_alphabetic() && !c.is_control())
        || kanji.binary_search(&c).is_ok()
}

/// JIS の文字 (重複なし、昇順)。
fn jis_chars() -> Vec<char> {
    let mut chars: Vec<char> = JIS_CHARS.chars().filter(|c| !c.is_whitespace()).collect();
    chars.sort_unstable();
    chars.dedup();
    chars
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn japanese_keeps_shared_kanji_name_variants_kana_and_ui_symbols() {
        let kanji: Vec<_> = JA_KANJI.lines().flat_map(str::chars).collect();
        assert_eq!(kanji.len(), 10135);
        assert!(kanji.windows(2).all(|pair| pair[0] < pair[1]));
        for c in
            "東京中国韓国漢語減継髙﨑𠮟々〆〇あゔゞアーｶﾞTōkyōＡＺ09９。、！？×○①→℃￥% 　".chars()
        {
            assert!(japanese_char(c, &kanji), "{c:?}");
        }
        for c in "汉语减继书两韩한글ᄒㅏﾡ".chars() {
            assert!(!japanese_char(c, &kanji), "{c:?}");
        }
    }

    #[test]
    fn japanese_intersects_the_allowlist_and_preserves_a_nonzero_blank() {
        let classes = Classes::from_labels(
            [
                Some("汉"),
                Some("漢"),
                None,
                Some("한"),
                Some("Ａ"),
                Some(" "),
            ],
            2,
        );
        assert_eq!(
            classes.mask(Charset::Japanese).unwrap(),
            [false, true, true, false, true, true]
        );
        assert_eq!(
            classes.character_mask("汉漢한A", Charset::Japanese),
            [false, true, true, false, true, false]
        );
        assert_eq!(
            classes.character_mask("汉漢한A", Charset::Full),
            [true, true, true, true, true, false]
        );
    }

    #[test]
    fn character_masks_keep_blank_and_all_labels_for_each_allowed_character() {
        let classes = Classes::from_labels(
            [Some("1"), Some(""), None, Some("/"), Some("1"), Some("😀")],
            2,
        );
        assert_eq!(
            classes.character_mask("1😀", Charset::Full),
            [true, false, true, false, true, true]
        );
        assert_eq!(
            classes.character_mask("1😀", Charset::Jis),
            [true, false, true, false, true, false]
        );
        assert_eq!(
            classes.character_mask("z", Charset::Full),
            [false, false, true, false, false, false]
        );
    }

    #[test]
    fn allowlist_accepts_both_display_widths() {
        let classes = Classes::from_labels(
            [
                None,
                Some("7"),
                Some("７"),
                Some("ガ"),
                Some("。"),
                Some("A"),
            ],
            0,
        );
        assert_eq!(
            classes.character_mask("７ｶﾞ｡", Charset::Full),
            [true, true, true, true, true, false]
        );
    }

    #[test]
    fn the_jis_list_is_sorted_unique_and_has_the_expected_scripts() {
        let raw: Vec<char> = JIS_CHARS.chars().filter(|c| !c.is_whitespace()).collect();
        let list = jis_chars();
        assert_eq!(
            raw, list,
            "the embedded list is sorted and has no duplicates"
        );
        assert_eq!(list.len(), 13193);
        for c in [
            'あ', 'ぁ', 'ア', 'ヶ', '亜', '漢', 'A', 'z', '0', '!', '~', 'Ａ', '１', '。', '「',
        ] {
            assert!(list.binary_search(&c).is_ok(), "{c:?}");
        }
        for c in [' ', '\u{3000}', '\t', '😀', 'é'] {
            assert!(list.binary_search(&c).is_err(), "{c:?}");
        }
    }
}
