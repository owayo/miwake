//! 貪欲な復号。フレームごとに最大のクラスを選び、同じクラスの連続を畳んで blank を除く。

use crate::classes::Classes;
use crate::diagnostics::Span;

/// 貪欲な復号の結果。
pub(crate) struct Greedy {
    pub text: String,
    /// 最大の値 (有限のものだけ) の平均。有限の値が無ければ 0。
    pub confidence: f32,
    /// 文字ごとのフレームの区間。文字は `text` と同じ。
    pub spans: Vec<Span>,
}

/// `data` は `[T, C]` (C = `class_count`)。`mask` が偽のクラスは選ばない。
pub(crate) fn decode(
    data: &[f32],
    class_count: usize,
    classes: &Classes,
    mask: Option<&[bool]>,
) -> Greedy {
    let blank = classes.blank();
    let mut text = String::new();
    let mut spans: Vec<Span> = Vec::new();
    let mut total = 0.0f32;
    let mut count = 0u32;
    let mut previous = None;
    for (time, frame) in data.chunks_exact(class_count).enumerate() {
        let (id, value) = argmax(frame, mask);
        if value.is_finite() {
            total += value;
            count += 1;
        }
        if previous == Some(id) {
            // 同じクラスの連続は 1 文字。文字の区間だけ延ばす
            if id != blank
                && classes.char(id).is_some()
                && let Some(span) = spans.last_mut()
            {
                span.end = time + 1;
            }
            continue;
        }
        previous = Some(id);
        if id != blank
            && let Some(character) = classes.char(id)
        {
            text.push(character);
            spans.push(Span {
                character,
                start: time,
                end: time + 1,
            });
        }
    }
    let confidence = if count > 0 { total / count as f32 } else { 0.0 };
    Greedy {
        text,
        confidence,
        spans,
    }
}

/// 最大の値のクラスと値。同じ値なら小さい ID。有限でない値と、マスクで禁じたクラスは `-∞` として
/// 比べる。どれも `-∞` なら `(0, -∞)`。
#[inline]
fn argmax(frame: &[f32], mask: Option<&[bool]>) -> (usize, f32) {
    let mut best = (0, f32::NEG_INFINITY);
    match mask {
        None => {
            for (id, &v) in frame.iter().enumerate() {
                let v = if v.is_finite() { v } else { f32::NEG_INFINITY };
                if v.total_cmp(&best.1).is_gt() {
                    best = (id, v);
                }
            }
        }
        Some(mask) => {
            for (id, (&v, &allowed)) in frame.iter().zip(mask).enumerate() {
                let v = if allowed && v.is_finite() {
                    v
                } else {
                    f32::NEG_INFINITY
                };
                if v.total_cmp(&best.1).is_gt() {
                    best = (id, v);
                }
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{classes, one_hot};

    fn spans(s: &[Span]) -> Vec<(char, usize, usize)> {
        s.iter().map(|s| (s.character, s.start, s.end)).collect()
    }

    #[test]
    fn repeats_collapse_and_blanks_separate() {
        let table = classes(&["a", "b", " "]);
        let data = one_hot(&[1, 1, 0, 1, 3, 3, 2, 2], 4, 1.0, -1.0);
        let g = decode(&data, 4, &table, None);
        assert_eq!(g.text, "aa b");
        assert_eq!(g.confidence, 1.0);
        assert_eq!(
            spans(&g.spans),
            [('a', 0, 2), ('a', 3, 4), (' ', 4, 6), ('b', 6, 8)]
        );
        assert_eq!(
            g.spans.iter().map(|s| s.character).collect::<String>(),
            g.text
        );
    }

    #[test]
    fn masked_classes_are_never_chosen() {
        let table = classes(&["a", "b"]);
        let data = [-10.0, 5.0, 10.0];
        assert_eq!(decode(&data, 3, &table, None).text, "b");
        let g = decode(&data, 3, &table, Some(&[true, true, false]));
        assert_eq!(g.text, "a");
        assert_eq!(g.confidence, 5.0);
    }

    #[test]
    fn masking_a_class_that_is_never_the_maximum_changes_nothing() {
        // 'c' (ID 3) は、どのフレームでも最大にならない。選べなくしても、文字列・区間・確信度は同じ
        let table = classes(&["a", "b", "c"]);
        let data = [
            0.1, 0.6, 0.1, 0.2, // a
            0.1, 0.5, 0.1, 0.3, // a
            0.7, 0.1, 0.0, 0.2, // blank
            0.1, 0.1, 0.5, 0.3, // b
        ];
        let all = decode(&data, 4, &table, None);
        let masked = decode(&data, 4, &table, Some(&[true, true, true, false]));
        assert_eq!(all.text, "ab");
        assert_eq!(masked.text, all.text);
        assert_eq!(spans(&masked.spans), spans(&all.spans));
        assert_eq!(masked.confidence.to_bits(), all.confidence.to_bits());
    }

    #[test]
    fn ties_take_the_smaller_id_and_non_finite_values_are_ignored() {
        let table = classes(&["a", "b"]);
        assert_eq!(decode(&[0.0, 2.0, 2.0], 3, &table, None).text, "a");
        let g = decode(&[f32::NAN, 1.0, f32::INFINITY], 3, &table, None);
        assert_eq!((g.text.as_str(), g.confidence), ("a", 1.0));
        // 有限の値が無いフレームは blank (ID 0) で、確信度に数えない
        let g = decode(&[f32::NAN; 6], 3, &table, None);
        assert_eq!((g.text.as_str(), g.confidence), ("", 0.0));
    }

    #[test]
    fn classes_without_a_character_do_not_extend_the_previous_one() {
        // ID 2 は表の外
        let table = classes(&["a"]);
        let data = [0., 1., 0., 0., 0., 1., 0., 0., 1.];
        let g = decode(&data, 3, &table, None);
        assert_eq!(g.text, "a");
        assert_eq!(spans(&g.spans), [('a', 0, 1)]);
    }

    #[test]
    fn the_confidence_is_the_mean_of_the_frame_maxima() {
        let table = classes(&["a"]);
        let g = decode(&[0.2, 0.8, 0.9, 0.1, 0.3, 0.7], 2, &table, None);
        assert_eq!(g.text, "aa");
        assert_eq!(g.confidence, (0.8f32 + 0.9 + 0.7) / 3.0);
    }
}
