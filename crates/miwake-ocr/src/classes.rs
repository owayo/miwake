//! クラス ID から文字への表と、復号候補を絞るマスク。
//!
//! 復号は各クラスの文字列の先頭の 1 文字を使う (旧エンジンと同じ。2 文字以上のクラスの扱いは後で
//! 直す)。blank、範囲外、空の文字列のクラスは文字を持たない。

use std::collections::HashMap;

use miwake_nn::ClassTable;

use crate::Charset;

/// `mise exec -- python tools/ja_kanji.py` で生成。従来の JIS モードの文字表は変えない。
const JA_KANJI: &str = include_str!("ja_kanji.txt");

/// 日本語の文字集合で選ばない旧字体の表。常用漢字表が新字体 (通用字体) に括弧で添えた旧字体
/// (いわゆる康熙字典体) のうち、候補から外しても新字体として読めるものと、新字体の画像との
/// 取り違えが多いものを載せる。出典、載せる条件、書式はファイルの先頭にある。
const JA_OLD_FORMS: &str = include_str!("ja_old_forms.txt");

/// JIS の文字 (第 1〜第 4 水準の漢字、常用漢字、仮名、全角と半角の英数字・記号)。符号位置の順で、
/// 空白と改行は区切り。
const JIS_CHARS: &str = include_str!("jis_chars.txt");

/// 復号に使うクラスの表。
#[derive(Clone, Debug)]
pub(crate) struct Classes {
    blank: usize,
    /// クラスごとの文字。
    chars: Vec<Option<char>>,
    /// 文字の指定と照らし合わせるときの、クラスごとの代表の字 ([`crate::width::allowlist_key`])。
    allowlist_keys: Vec<Option<char>>,
    /// 半角・全角の「/」のクラス。「1」と取り違えた可能性のあるフレームで確率を調べる。
    pub(crate) slashes: Vec<usize>,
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
        let allowlist_keys = chars
            .iter()
            .map(|c| c.map(crate::width::allowlist_key))
            .collect();
        let slashes = chars
            .iter()
            .enumerate()
            .filter_map(|(id, c)| matches!(c, Some('/' | '／')).then_some(id))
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
        let kanji = japanese_kanji();
        let japanese = mask(&|c| japanese_char(c, &kanji));
        let jis_set = jis_chars();
        let jis = mask(&|c| jis_set.binary_search(&c).is_ok());
        Classes {
            blank,
            chars,
            allowlist_keys,
            slashes,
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
        let allowed = crate::width::allowlist_keys(allowed);
        self.allowlist_keys
            .iter()
            .enumerate()
            .map(|(id, key)| {
                id == self.blank
                    || (mask.is_none_or(|m| m[id]) && key.is_some_and(|c| allowed.contains(&c)))
            })
            .collect()
    }
}

/// 日本語の文字集合の漢字 (重複なし、昇順)。日本語の漢字表から、表 ([`JA_OLD_FORMS`]) の旧字体を
/// 除いたもの。
///
/// 小さい字では、新字体の画像を旧字体と読むことがある (「戦」を「戰」)。旧字体を候補から外すと、
/// その画像では、次に値の大きいクラスが選ばれる (新字体とは限らない)。新字体と形の大きく違う
/// 旧字体 (「龍」「澤」など) は、新字体の画像と取り違えず、外すと別の字として読まれるので、表に
/// 載せていない。外した旧字体も候補に残すときは、[`Charset::Full`] を使う。
fn japanese_kanji() -> Vec<char> {
    let old = old_forms();
    JA_KANJI
        .lines()
        .flat_map(str::chars)
        .filter(|c| old.binary_search(c).is_err())
        .collect()
}

/// 表の旧字体 (重複なし、昇順)。
fn old_forms() -> Vec<char> {
    let mut old: Vec<char> = old_form_pairs().map(|(_, old)| old).collect();
    old.sort_unstable();
    old.dedup();
    old
}

/// 表の組 (新字体, 旧字体)。表の並びの順。注釈の行 (`#` で始まる) は読み飛ばす。
fn old_form_pairs() -> impl Iterator<Item = (char, char)> {
    JA_OLD_FORMS
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| {
            let mut codes = line
                .split(' ')
                .map(|field| u32::from_str_radix(field, 16).ok().and_then(char::from_u32));
            Some((codes.next()??, codes.next()??))
        })
}

/// 日本語の文字集合に入れるギリシャ文字とマイクロ記号 (U+00B5)。単位や記号に使い、英字と見分けの付く字
/// だけを選んだ。「Α」「ο」のように英字と同じ形の字は、英字と取り違えるので入れない。
const JA_GREEK: &str = "αβγδθλμπσφωΓΔΘΛΠΣΦΩ\u{b5}";

/// 記号と数字を残し、文字は仮名、英字 (ローマ字の長音を含む)、単位や記号に使うギリシャ文字
/// ([`JA_GREEK`]) と日本語の漢字に絞る。`kanji` は [`japanese_kanji`]。
fn japanese_char(c: char, kanji: &[char]) -> bool {
    matches!(c, '々' | '〆' | '〻' | 'ぁ'..='ヿ' | 'ㇰ'..='ㇿ' | 'ｦ'..='ﾟ'
        | 'A'..='Z' | 'a'..='z' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
        || "ĀĪŪĒŌāīūēōÂÎÛÊÔâîûêô".contains(c)
        || JA_GREEK.contains(c)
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

    /// 日本語の漢字表の字 (旧字体を除く前)。
    fn listed_kanji() -> Vec<char> {
        JA_KANJI.lines().flat_map(str::chars).collect()
    }

    /// 表に載せた旧字体の数。表を作り直したら、説明の文書の字数も直す。
    const OLD_FORMS: usize = 95;

    /// 表に載せない字。常用漢字表の旧字体のうち、新字体と形が違い、外すと別の字として読まれるもの
    /// (10 字)、常用漢字表が旧字体を添えていない字 (3 字)、人名用の異体字 (4 字)。
    const NOT_LISTED: &str = "龍澤濱廣邊齋藝萬曾國靑敎舍髙﨑嶋冨";

    #[test]
    fn japanese_keeps_shared_kanji_name_variants_kana_and_ui_symbols() {
        let listed = listed_kanji();
        assert_eq!(listed.len(), 10135);
        assert!(listed.windows(2).all(|pair| pair[0] < pair[1]));
        // 表の旧字体は、どれも漢字表にある。その数だけ減る
        let kanji = japanese_kanji();
        assert_eq!(kanji.len(), 10135 - OLD_FORMS);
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
    fn japanese_keeps_greek_letters_that_do_not_look_like_latin() {
        let kanji = japanese_kanji();
        for c in "αβγδθλμπσφωΓΔΘΛΠΣΦΩ\u{b5}".chars() {
            assert!(japanese_char(c, &kanji), "{c:?}");
        }
        // 英字と同じ形の字 (Α、Β、Ο、ο、ν、ρ、χ など) と、使わない字は選ばない
        for c in "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧΞΨεζηικνξορτυχψϕ".chars() {
            assert!(!japanese_char(c, &kanji), "{c:?}");
        }
    }

    #[test]
    fn an_allowlist_matches_symbols_by_shape() {
        let read = |allowed: &str, charset| -> String {
            let labels = [
                "・", "·", "〜", "～", "~", "−", "－", "-", "–", "—", "ー", "が", "μ", "\u{b5}",
                "Ω",
            ];
            let classes = Classes::from_labels(
                std::iter::once(None).chain(labels.iter().map(|label| Some(*label))),
                0,
            );
            let mask = classes.character_mask(allowed, charset);
            assert!(mask[0], "blank");
            let kept = labels.iter().zip(&mask[1..]).filter(|(_, kept)| **kept);
            kept.map(|(label, _)| *label).collect()
        };
        for charset in [Charset::Japanese, Charset::Full] {
            // 見た目の同じ記号は、どの符号位置で指定しても同じ
            for (allowed, want) in [
                ("・･·", "・·"),
                ("〜～~", "〜～~"),
                ("−－-", "−－-"),
                ("μ\u{b5}", "μ\u{b5}"),
            ] {
                for c in allowed.chars() {
                    assert_eq!(read(&c.to_string(), charset), want, "{c:?} {charset:?}");
                }
            }
            // 長さや意味の違う線は別の字
            for c in ["–", "—", "ー"] {
                assert_eq!(read(c, charset), c, "{charset:?}");
            }
            // 分解した形 (NFD) の仮名と、オーム記号 (U+2126)
            assert_eq!(read("か\u{3099}", charset), "が", "{charset:?}");
            assert_eq!(read("\u{2126}", charset), "Ω", "{charset:?}");
            assert_eq!(read("0123456789", charset), "", "{charset:?}");
        }
    }

    #[test]
    fn the_old_form_table_lists_pairs_in_code_point_order() {
        let pairs: Vec<(char, char)> = old_form_pairs().collect();
        assert_eq!(pairs.len(), OLD_FORMS);
        // 注釈でない行は、どれも「新字体の符号位置 旧字体の符号位置 新字体 旧字体」。字は符号位置と
        // 同じ
        let rows: Vec<&str> = JA_OLD_FORMS
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect();
        assert_eq!(rows.len(), pairs.len());
        for (row, &(new, old)) in rows.iter().zip(&pairs) {
            let expected = format!("{:04X} {:04X} {new} {old}", new as u32, old as u32);
            assert_eq!(*row, expected);
        }
        // 新字体の符号位置の順 (同じ新字体の中は旧字体の順) で、同じ組は 2 度出ない
        assert!(pairs.windows(2).all(|pair| pair[0] < pair[1]));
        // 旧字体はどれも別の字で、新字体と重ならない (ある組の旧字体が、別の組の新字体になって
        // いない)
        let old = old_forms();
        assert_eq!(old.len(), OLD_FORMS);
        assert!(pairs.iter().all(|pair| old.binary_search(&pair.0).is_err()));
        // 新字体も旧字体も、日本語の漢字表と JIS の文字表にある (JIS の文字集合は旧字体を外さない)。
        // 互換漢字は、いまのモデルにクラスが無く、測れないので載せていない
        let (listed, jis) = (listed_kanji(), jis_chars());
        for c in pairs.iter().flat_map(|&(new, old)| [new, old]) {
            assert!(listed.binary_search(&c).is_ok(), "{c:?}");
            assert!(jis.binary_search(&c).is_ok(), "{c:?}");
            assert!(!('\u{f900}'..='\u{faff}').contains(&c), "{c:?}");
        }
        // 載せた組の例。新字体の画像と取り違える「戰」「步」「圈」、取り違えは無いが外しても新字体
        // として読める「學」
        let of = |new: char| pairs.iter().find(|pair| pair.0 == new).map(|pair| pair.1);
        assert_eq!(
            [of('戦'), of('歩'), of('圏'), of('学')],
            [Some('戰'), Some('步'), Some('圈'), Some('學')]
        );
        // 載せない字
        for c in NOT_LISTED.chars() {
            assert!(old.binary_search(&c).is_err(), "{c:?}");
            assert!(listed.binary_search(&c).is_ok(), "{c:?}");
        }
    }

    #[test]
    fn japanese_drops_every_listed_old_form_and_the_other_charsets_keep_them() {
        // 表の全部の組 (新字体、旧字体の順) と、表に載せない字のクラス
        let pairs: Vec<(char, char)> = old_form_pairs().collect();
        let labels: Vec<String> = pairs
            .iter()
            .flat_map(|&(new, old)| [new, old])
            .chain(NOT_LISTED.chars())
            .map(String::from)
            .collect();
        let classes = Classes::from_labels(
            std::iter::once(None).chain(labels.iter().map(|label| Some(label.as_str()))),
            0,
        );
        let japanese = classes.mask(Charset::Japanese).unwrap();
        assert!(japanese[0], "blank");
        for (i, pair) in pairs.iter().enumerate() {
            assert!(japanese[1 + 2 * i], "the new form of {pair:?}");
            assert!(!japanese[2 + 2 * i], "the old form of {pair:?}");
        }
        let rest = 1 + 2 * pairs.len();
        assert_eq!(japanese.len(), rest + NOT_LISTED.chars().count());
        assert!(japanese[rest..].iter().all(|kept| *kept));
        // モデルの全部のクラスを使う文字集合と、JIS の文字集合は、旧字体を選べる
        assert!(classes.mask(Charset::Full).is_none());
        let jis = classes.mask(Charset::Jis).unwrap();
        assert!(jis[..rest].iter().all(|kept| *kept));
    }

    #[test]
    fn an_allowlist_cannot_bring_back_a_listed_old_form() {
        // 同じ字のクラスが 2 つあっても、どちらも同じ扱いになる
        let classes =
            Classes::from_labels([None, Some("挑"), Some("戦"), Some("戰"), Some("戰")], 0);
        // 文字を指定しても、日本語の文字集合では旧字体を選ばない
        assert_eq!(
            classes.character_mask("挑戦戰", Charset::Japanese),
            [true, true, true, false, false]
        );
        for charset in [Charset::Full, Charset::Jis] {
            assert_eq!(
                classes.character_mask("挑戦戰", charset),
                [true; 5],
                "{charset:?}"
            );
        }
        // 旧字体だけを指定すると、日本語の文字集合では blank だけが残る
        assert_eq!(
            classes.character_mask("戰", Charset::Japanese),
            [true, false, false, false, false]
        );
        assert_eq!(
            classes.character_mask("戰", Charset::Full),
            [true, false, false, true, true]
        );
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
