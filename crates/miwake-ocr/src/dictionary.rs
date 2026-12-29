//! 認識の結果を置き換える補正の辞書。

use std::fmt;
use std::path::Path;

use daachorse::{CharwiseDoubleArrayAhoCorasick, CharwiseDoubleArrayAhoCorasickBuilder, MatchKind};
use miwake_core::{Error, Result};

/// 誤読の文字列を正しい文字列に置き換える辞書。
///
/// 1 行に 1 つ、`誤読\t正しい文字列` を書く (UTF-8)。行の前後の空白 (タブを含む) は除いてから読み、
/// 空の行と、タブの無い行と、誤読の側が空の行は読み飛ばす。前後の空白を除くので、置き換え先が空の
/// 行 (消す) と、誤読・置き換え先の端の空白は書けない (旧エンジンと同じ。後で直す)。
///
/// 置き換えは、左から順に、その位置で始まる最も長い誤読を選び、重ならない範囲を置き換える。
/// 置き換えた後の文字列には辞書を当て直さない。
///
/// [`Engine`](crate::Engine) は、認識した文字列の文字の幅をそろえる前に辞書を当てる。誤読の側は、
/// 幅をそろえる前の認識した文字列に当たる (全角で認識した英数字は、全角で書く)。置き換えた後の
/// 文字列も、幅をそろえる。
///
/// ```
/// use miwake_ocr::Dictionary;
///
/// # fn main() -> miwake_core::Result<()> {
/// let dictionary = Dictionary::parse("あ\t短\nあい\t長\nいう\t別\n")?;
/// assert_eq!(dictionary.len(), 3);
/// assert_eq!(dictionary.correct("あいう"), "長う");
/// assert_eq!(dictionary.correct("いうあ"), "別短");
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Dictionary {
    automaton: Option<CharwiseDoubleArrayAhoCorasick<usize>>,
    replacements: Vec<String>,
}

impl Dictionary {
    /// 辞書の文字列から作る。先頭の BOM は読み飛ばす。同じ誤読が 2 度あれば、先の行の置き換えを
    /// 使う。辞書が大きすぎて組み立てられなければ [`Error::InvalidArgument`]。
    pub fn parse(text: &str) -> Result<Dictionary> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut patterns = Vec::new();
        let mut replacements = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if let Some((wrong, right)) = line.split_once('\t')
                && !wrong.is_empty()
            {
                patterns.push(wrong);
                replacements.push(right.to_owned());
            }
        }
        let automaton = if patterns.is_empty() {
            None
        } else {
            let values = patterns.iter().enumerate().map(|(i, p)| (*p, i));
            let automaton = CharwiseDoubleArrayAhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build_with_values(values)
                .map_err(|e| {
                    Error::invalid(format!("cannot build the correction dictionary: {e}"))
                })?;
            Some(automaton)
        };
        Ok(Dictionary {
            automaton,
            replacements,
        })
    }

    /// ファイルから読む。エラーの種類は、読めなければ [`Io`](miwake_core::ErrorKind::Io)、
    /// UTF-8 でなければ [`Decode`](miwake_core::ErrorKind::Decode)。
    pub fn open(path: impl AsRef<Path>) -> Result<Dictionary> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::from(e).with_context(path.display().to_string()))?;
        if matches!(bytes.as_slice(), [0xff, 0xfe, ..] | [0xfe, 0xff, ..]) {
            return Err(Error::decode(
                "the correction dictionary is encoded as UTF-16. Save it as UTF-8",
            )
            .with_context(path.display().to_string()));
        }
        let text = String::from_utf8(bytes)
            .map_err(|e| Error::decode(format!("the correction dictionary is not UTF-8: {e}")))?;
        Dictionary::parse(&text)
    }

    /// 置き換えの数。
    pub fn len(&self) -> usize {
        self.replacements.len()
    }

    /// 置き換えが 1 つも無いかどうか。
    pub fn is_empty(&self) -> bool {
        self.replacements.is_empty()
    }

    /// `text` を置き換えた文字列。
    pub fn correct(&self, text: &str) -> String {
        let Some(automaton) = &self.automaton else {
            return text.to_owned();
        };
        let mut result = String::with_capacity(text.len());
        let mut position = 0;
        // 一致の位置は UTF-8 の文字の境目のバイト位置
        for m in automaton.leftmost_find_iter(text) {
            result.push_str(&text[position..m.start()]);
            result.push_str(&self.replacements[m.value()]);
            position = m.end();
        }
        result.push_str(&text[position..]);
        result
    }
}

impl fmt::Debug for Dictionary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dictionary")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_initial_bom_is_skipped() {
        let d = Dictionary::parse("\u{feff}仕柿\t仕事\n\u{feff}あ\tい\n").unwrap();
        assert_eq!(d.correct("仕柿あ\u{feff}あ"), "仕事あい");
    }

    #[test]
    fn opening_a_dictionary_reports_the_path_and_encoding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corrections.tsv");
        let missing = Dictionary::open(&path).unwrap_err();
        assert_eq!(missing.kind(), miwake_core::ErrorKind::Io);
        assert!(missing.to_string().contains(&path.display().to_string()));

        for utf16 in [b"\xff\xfex\0\t\0y\0", b"\xfe\xff\0x\0\t\0y"] {
            std::fs::write(&path, utf16).unwrap();
            let error = Dictionary::open(&path).unwrap_err();
            assert_eq!(error.kind(), miwake_core::ErrorKind::Decode);
            let text = error.to_string();
            assert!(text.contains("UTF-16") && text.contains("UTF-8"), "{text}");
        }
        std::fs::write(&path, "\u{feff}仕柿\t仕事\n").unwrap();
        assert_eq!(Dictionary::open(&path).unwrap().correct("仕柿"), "仕事");
    }

    #[test]
    fn replaces_words_and_keeps_other_text() {
        let d = Dictionary::parse("こんにちわ\tこんにちは\n仕柿\t仕事\n").unwrap();
        assert_eq!(d.correct("こんにちわ"), "こんにちは");
        assert_eq!(d.correct("仕柿中"), "仕事中");
        assert_eq!(d.correct("テスト"), "テスト");
        assert_eq!(d.correct(""), "");
    }

    #[test]
    fn an_empty_dictionary_changes_nothing() {
        for text in ["", "\n\n", "タブの無い行\n", "\t誤読の無い行\n"] {
            let d = Dictionary::parse(text).unwrap();
            assert!(d.is_empty());
            assert_eq!(d.correct("テスト"), "テスト");
        }
    }

    #[test]
    fn replacements_are_not_reprocessed_and_keep_utf8() {
        let d = Dictionary::parse("誤字\t正\nx\t誤字\n誤\t短\n").unwrap();
        assert_eq!(d.correct("先頭🙂誤字x誤字🦀後尾"), "先頭🙂正誤字正🦀後尾");
        assert_eq!(d.correct("誤字誤字"), "正正");
        assert_eq!(d.correct("e\u{301}🙂"), "e\u{301}🙂");
        assert_eq!(d.correct(&"🙂誤字/".repeat(1024)), "🙂正/".repeat(1024));
    }

    #[test]
    fn lines_are_trimmed_so_replacements_are_never_empty() {
        // 前後の空白を除くので、末尾のタブは区切りにならず、置き換え先が空の行は読み飛ばす
        let d = Dictionary::parse("  あ\tい  \r\nう\t\nえ\t").unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d.correct("あう"), "いう");
        // 区切りは最初のタブで、後ろのタブは置き換え先に含む
        let d = Dictionary::parse("う\t\tx\n").unwrap();
        assert_eq!(d.correct("うう"), "\tx\tx");
    }

    #[test]
    fn duplicate_words_use_the_first_replacement() {
        let d = Dictionary::parse("あ\tい\nあ\tう\n").unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d.correct("あ"), "い");
    }
}
