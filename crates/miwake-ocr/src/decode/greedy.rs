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

/// `data` は `[T, C]` (C = `class_count`)。`mask` が偽のクラスは選ばない。`unlisted` が真のフレームでは
/// 文字を選ばず、blank のフレームとして扱う (前後の同じクラスをつながない。値も blank のもの)。
pub(crate) fn decode(
    data: &[f32],
    class_count: usize,
    classes: &Classes,
    mask: Option<&[bool]>,
    unlisted: Option<&[bool]>,
) -> Greedy {
    let blank = classes.blank();
    let mut text = String::new();
    let mut spans: Vec<Span> = Vec::new();
    let mut total = 0.0f32;
    let mut count = 0u32;
    let mut previous = None;
    for (time, frame) in data.chunks_exact(class_count).enumerate() {
        let (id, value) = if unlisted.is_some_and(|u| u[time]) {
            (blank, frame[blank])
        } else {
            argmax(frame, mask)
        };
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
pub(super) fn argmax(frame: &[f32], mask: Option<&[bool]>) -> (usize, f32) {
    let mut best = (0, f32::NEG_INFINITY);
    // マスクとフレームが重なる範囲だけを比べる。
    let frame = match mask {
        Some(m) => &frame[..frame.len().min(m.len())],
        None => frame,
    };
    // 最大値を更新し得る区間だけ、マスクと ID を 1 クラスずつ調べる。
    // 折り畳みを途中で打ち切らず、比較をまとめてベクトル化できるようにする。
    const BLOCK: usize = 16;
    let (blocks, tail) = frame.as_chunks::<BLOCK>();
    for (i, block) in blocks.iter().enumerate() {
        // total_cmp では +0 が -0 より大きい。最大値が -0 のときは通常の比較で省略しない。
        if best.1.to_bits() != (-0.0f32).to_bits()
            && !block.iter().fold(false, |any, &v| any | (v > best.1))
        {
            continue;
        }
        // 許可文字が少ないときは、選べるクラスが 1 つもない区間が多い。
        let start = i * BLOCK;
        if mask.is_some_and(|m| {
            !m[start..start + BLOCK]
                .iter()
                .fold(false, |any, &v| any | v)
        }) {
            continue;
        }
        update_best(block, start, mask, &mut best);
    }
    update_best(tail, blocks.len() * BLOCK, mask, &mut best);
    best
}

#[inline]
fn update_best(values: &[f32], start: usize, mask: Option<&[bool]>, best: &mut (usize, f32)) {
    for (offset, &v) in values.iter().enumerate() {
        let id = start + offset;
        if v.is_finite() && v.total_cmp(&best.1).is_gt() && mask.is_none_or(|m| m[id]) {
            *best = (id, v);
        }
    }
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
        let g = decode(&data, 4, &table, None, None);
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
        assert_eq!(decode(&data, 3, &table, None, None).text, "b");
        let g = decode(&data, 3, &table, Some(&[true, true, false]), None);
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
        let all = decode(&data, 4, &table, None, None);
        let masked = decode(&data, 4, &table, Some(&[true, true, true, false]), None);
        assert_eq!(all.text, "ab");
        assert_eq!(masked.text, all.text);
        assert_eq!(spans(&masked.spans), spans(&all.spans));
        assert_eq!(masked.confidence.to_bits(), all.confidence.to_bits());
    }

    #[test]
    fn ties_take_the_smaller_id_and_non_finite_values_are_ignored() {
        let table = classes(&["a", "b"]);
        assert_eq!(decode(&[0.0, 2.0, 2.0], 3, &table, None, None).text, "a");
        let g = decode(&[f32::NAN, 1.0, f32::INFINITY], 3, &table, None, None);
        assert_eq!((g.text.as_str(), g.confidence), ("a", 1.0));
        // 有限の値が無いフレームは blank (ID 0) で、確信度に数えない
        let g = decode(&[f32::NAN; 6], 3, &table, None, None);
        assert_eq!((g.text.as_str(), g.confidence), ("", 0.0));
    }

    #[test]
    fn block_search_preserves_finite_maxima_and_ties_across_boundaries() {
        let mut state = 1u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for n in [0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 18710] {
            let mut frame = vec![f32::NEG_INFINITY; n];
            let mut mask = vec![false; n];
            for pass in 0..12 {
                for (i, v) in frame.iter_mut().enumerate() {
                    *v = match pass {
                        0 => f32::NAN,
                        1 => {
                            if i < n / 2 {
                                -0.0
                            } else {
                                0.0
                            }
                        }
                        2 => {
                            if i % 5 == 0 {
                                f32::INFINITY
                            } else {
                                -1.0
                            }
                        }
                        _ => f32::from_bits(next()),
                    };
                    mask[i] = pass != 3 && next() & 3 == 0;
                }
                for allowed in [None, Some(mask.as_slice()), Some(&mask[..n / 2])] {
                    let mut expected = (0, f32::NEG_INFINITY);
                    for (i, &v) in frame.iter().enumerate() {
                        if allowed.is_none_or(|m| m.get(i) == Some(&true))
                            && v.is_finite()
                            && v.total_cmp(&expected.1).is_gt()
                        {
                            expected = (i, v);
                        }
                    }
                    let got = argmax(&frame, allowed);
                    assert_eq!(
                        (got.0, got.1.to_bits()),
                        (expected.0, expected.1.to_bits()),
                        "n={n}, pass={pass}"
                    );
                }
            }
        }
    }

    #[test]
    fn classes_without_a_character_do_not_extend_the_previous_one() {
        // ID 2 は表の外
        let table = classes(&["a"]);
        let data = [0., 1., 0., 0., 0., 1., 0., 0., 1.];
        let g = decode(&data, 3, &table, None, None);
        assert_eq!(g.text, "a");
        assert_eq!(spans(&g.spans), [('a', 0, 1)]);
    }

    #[test]
    fn the_confidence_is_the_mean_of_the_frame_maxima() {
        let table = classes(&["a"]);
        let g = decode(&[0.2, 0.8, 0.9, 0.1, 0.3, 0.7], 2, &table, None, None);
        assert_eq!(g.text, "aa");
        assert_eq!(g.confidence, (0.8f32 + 0.9 + 0.7) / 3.0);
    }
}
