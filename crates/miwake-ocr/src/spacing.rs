//! 単語の間の空白の復元。英数字の語間や和文と英数字の間の区切りを、文字の位置 (CTC のフレーム) と
//! 行の入力の隙間から戻す。
//!
//! 旧エンジンと同じく、正規化した入力の最初のチャネルを読み、0 を明暗の境にする。右の埋め草も
//! 数える (モデルの正規化と埋め草に依存する。後で直す)。

use miwake_core::Rect;
use miwake_nn::Tensor;

use crate::diagnostics::Span;
use crate::profile::{runs, upper_median};

/// 英数字 (ASCII)。
pub(crate) fn is_word_character(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

fn can_separate(left: char, right: char) -> bool {
    // ドット・コロン・引用符は URL・小数・識別子の中にもある。CTC の山が隣の字に重なりうるので、
    // その隙間はモデルに任せる
    let word_end = is_word_character(left) || ",!?)]}|-+<>=".contains(left);
    let word_start = is_word_character(right) || matches!(right, '-' | '+' | '|' | '<' | '>' | '=');
    word_end && word_start || mixed_script_boundary(left, right)
}

fn mixed_script_boundary(left: char, right: char) -> bool {
    let japanese = |c| matches!(c, '々' | 'ぁ'..='ヿ' | '㐀'..='鿿');
    (japanese(left) && is_word_character(right)) || (is_word_character(left) && japanese(right))
}

/// パス・URL・小数のような連なりの中の区切りは復元しない。
fn identifier_boundaries(spans: &[Span]) -> Vec<bool> {
    let mut protected = vec![false; spans.len()];
    let mut start = 0;
    while start < spans.len() {
        let mut end = start;
        while end < spans.len()
            && (is_word_character(spans[end].character)
                || "_./@:?&=%~-".contains(spans[end].character))
        {
            end += 1;
        }
        if end > start {
            // 末尾のピリオドは句点とみなし、識別子の判定から外す。
            if spans[start..end]
                .iter()
                .rev()
                .skip_while(|span| span.character == '.')
                .any(|span| "_./@".contains(span.character))
            {
                protected[start + 1..end].fill(true);
            }
            start = end;
        } else {
            start += 1;
        }
    }
    protected
}

/// 字送り (入力の画素)。隣り合う英数字の中心の間隔の上側の中央値で、入力の高さの 9 割 (幅を詰めた
/// 行では、その割合 `compression` を掛ける) を超えない。英数字が隣り合わないか、4 画素に満たなければ
/// `None`。`centers` は `spans` の文字の中心の列。
fn pitch(spans: &[Span], centers: &[f32], h: usize, compression: f32) -> Option<f32> {
    let mut distances: Vec<f32> = spans
        .windows(2)
        .zip(centers.windows(2))
        .filter(|(s, _)| is_word_character(s[0].character) && is_word_character(s[1].character))
        .map(|(_, x)| x[1] - x[0])
        .filter(|&d| d > 0.0)
        .collect();
    if distances.is_empty() {
        return None;
    }
    distances.sort_by(f32::total_cmp);
    let pitch = distances[distances.len() / 2].min(h as f32 * 0.9 * compression);
    if pitch < 4.0 { None } else { Some(pitch) }
}

/// 列ごとの、インクが 2 画素以上あるかどうか。`channel` は入力の 1 チャネル (高さ `h`、幅 `w`)。
/// 値が負の画素が半分より多ければ明るい文字 (正の画素がインク)、そうでなければ負の画素がインク。
pub(crate) fn occupied_columns(channel: &[f32], h: usize, w: usize) -> Vec<bool> {
    let light_on_dark = channel.iter().filter(|&&v| v < 0.0).count() > h * w / 2;
    (0..w)
        .map(|x| {
            (0..h)
                .filter(|&y| {
                    let value = channel[y * w + x];
                    if light_on_dark {
                        value > 0.0
                    } else {
                        value < 0.0
                    }
                })
                .take(2)
                .count()
                >= 2
        })
        .collect()
}

/// 普段の字間。インクのある列の連なりの間の空きの幅の、上側の中央値。行の先頭と末尾の余白は
/// 数えない。空きが無ければ 0。
fn usual_gap(occupied: &[bool]) -> usize {
    let mut ink = runs(0..occupied.len(), 0, |x| occupied[x]);
    let mut gaps = Vec::new();
    if let Some(mut previous) = ink.next() {
        for run in ink {
            gaps.push(run.start - previous.end);
            previous = run;
        }
    }
    upper_median(&mut gaps).unwrap_or(0)
}

/// インクの無い列の、最も長い連なりの幅。`occupied` の両端に接する連なりも数える。
fn longest_blank(occupied: &[bool]) -> usize {
    runs(0..occupied.len(), 0, |x| !occupied[x])
        .map(|run| run.len())
        .max()
        .unwrap_or(0)
}

/// `spans` の文字の間に、隙間の広いところだけ空白を入れた文字列。`spans` の文字は `text` と同じ
/// であること。`frames` は出力のフレームの数、`input` はその出力の入力 (`[1, C, H, W]`)。
pub(crate) fn restore_word_spaces(
    text: &str,
    spans: &[Span],
    input: &Tensor,
    frames: usize,
    bbox: &Rect,
) -> String {
    let shape = input.shape();
    if spans.len() < 2 || frames == 0 || shape.len() != 4 {
        return text.to_owned();
    }
    let (h, w) = (shape[2], shape[3]);
    let data = input.data();
    if h == 0 || w == 0 || data.len() < h * w || bbox.width == 0 || bbox.height == 0 {
        return text.to_owned();
    }
    let centers: Vec<f32> = spans
        .iter()
        .map(|s| (s.start + s.end) as f32 * w as f32 / (2.0 * frames as f32))
        .collect();
    // 行の幅を詰めて入力にした割合 (詰めていなければ 1)
    let compression = (w as f32 * bbox.height as f32 / (bbox.width as f32 * h as f32)).min(1.0);
    let Some(pitch) = pitch(spans, &centers, h, compression) else {
        return text.to_owned();
    };
    // 正規化はグレーの値をすべてのチャネルに入れるので、最初のチャネルを読む
    let occupied = occupied_columns(&data[..h * w], h, w);
    let usual_gap = usual_gap(&occupied) as f32;
    // 字の左右の余白を区切りと見ないように、普段の字間と文字の高さの割合のどちらよりも広い隙間を求める
    let minimum_gap = (pitch * 0.55)
        .max(usual_gap.min(pitch * 0.75) * 1.4)
        .max(h as f32 * compression * 0.3);
    let frame_width = w as f32 / frames as f32;
    let protected = identifier_boundaries(spans);
    let mut result = String::with_capacity(text.len() + spans.len() / 4);
    for (index, span) in spans.iter().enumerate() {
        if index > 0 {
            let previous = spans[index - 1].character;
            let current = span.character;
            let word_pair = is_word_character(previous) && is_word_character(current);
            // 字送りが 2 フレームだと、細い字の位置が 1 フレームずれるだけで間隔が 1.5 倍になる。
            // 英数字どうしのときだけ、そのずれを見込む。
            let minimum_distance = pitch * 1.5 + if word_pair { frame_width } else { 0.0 };
            if !protected[index]
                && can_separate(previous, current)
                && centers[index] - centers[index - 1] >= minimum_distance
            {
                let left = centers[index - 1].ceil().max(0.0) as usize;
                let right = (centers[index].floor().max(0.0) as usize).min(w);
                // 2 つの文字の中心の間。範囲が取れなければ空きは無いものとする
                let longest = longest_blank(occupied.get(left..right).unwrap_or_default());
                let radius = (pitch * 0.5).ceil() as usize;
                let has_ink_near = |center: f32| {
                    let x = center.max(0.0) as usize;
                    occupied
                        .get(x.saturating_sub(radius)..x.saturating_add(radius).min(w))
                        .is_some_and(|pixels| pixels.iter().any(|&ink| ink))
                };
                let boundary_gap = if word_pair {
                    minimum_gap
                } else {
                    minimum_gap.max(pitch * 0.85)
                };
                if longest as f32 >= boundary_gap
                    && has_ink_near(centers[index - 1])
                    && has_ink_near(centers[index])
                {
                    result.push(' ');
                }
            }
        }
        result.push(span.character);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 40 画素ごとの升に字を置いた行の入力と、字の位置 (8 画素で 1 フレーム)。
    fn image_and_spans(text: &str, thin: bool) -> (String, Vec<Span>, Tensor, Rect) {
        let width = (text.chars().count() * 40 + 40).div_ceil(8) * 8;
        let mut data = vec![1.0f32; 3 * 48 * width];
        let mut spans = Vec::new();
        let mut plain = String::new();
        for (cell, c) in text.chars().enumerate() {
            if c == ' ' {
                continue;
            }
            let center = 20 + cell * 40;
            spans.push(Span {
                character: c,
                start: center / 8,
                end: center / 8 + 1,
            });
            plain.push(c);
            let half = if thin { 4 } else { 12 };
            for y in 8..40 {
                for x in center - half..center + half {
                    data[y * width + x] = -1.0;
                }
            }
        }
        let input = Tensor::new(vec![1, 3, 48, width], data).unwrap();
        (plain, spans, input, Rect::new(0, 0, width as u32, 48))
    }

    fn restore(plain: &str, spans: &[Span], input: &Tensor, bbox: &Rect) -> String {
        restore_word_spaces(plain, spans, input, input.shape()[3] / 8, bbox)
    }

    #[test]
    fn word_gaps_are_restored_without_changing_characters() {
        let text = "4 files changed, 48 insertions(+), 4 deletions(-)";
        let (plain, spans, input, bbox) = image_and_spans(text, false);
        let restored = restore(&plain, &spans, &input, &bbox);
        assert_eq!(restored, text);
        assert_eq!(restored.replace(' ', ""), plain);
    }

    #[test]
    fn sentence_punctuation_does_not_hide_word_gaps() {
        for text in [
            "Hello world!",
            "Hello world.",
            "Hello world...",
            "Helloworld.",
        ] {
            let (plain, spans, input, bbox) = image_and_spans(text, false);
            assert_eq!(restore(&plain, &spans, &input, &bbox), text);
        }
    }

    #[test]
    fn mixed_script_spacing_requires_a_visible_gap() {
        for text in [
            "合計 42点",
            "合計42点",
            "42 件",
            "会議 42",
            "人々 42",
            "人々42",
            "人々 ABC",
            "ABC 々",
            "ABC々",
        ] {
            let (plain, spans, input, bbox) = image_and_spans(text, false);
            assert_eq!(restore(&plain, &spans, &input, &bbox), text);
        }
    }

    #[test]
    fn narrow_glyphs_code_and_urls_do_not_gain_spaces() {
        for text in [
            "iiiiWWWWmmmmllll",
            "https://example.com/path?a=1&b=2",
            "console.log(helloWorld)",
            "foo_bar/baz.txt",
            "日本語の認識",
        ] {
            let (plain, spans, input, bbox) = image_and_spans(text, true);
            assert_eq!(restore(&plain, &spans, &input, &bbox), plain);
        }
    }

    #[test]
    fn a_one_frame_shift_between_thin_letters_does_not_split_a_word() {
        // 字送りは 2 フレーム (16 画素)。2 つ目の l の位置だけが 1 フレーム右にずれた。
        let text = "Hello world";
        let (h, w) = (40, 16 * (text.len() + 1));
        let mut data = vec![1.0; h * w];
        let mut spans = Vec::new();
        for (cell, character) in text.chars().enumerate() {
            if character == ' ' {
                continue;
            }
            let center = 12 + cell * 16;
            let half = if character == 'l' { 1 } else { 6 };
            for row in data.chunks_exact_mut(w).take(32).skip(8) {
                row[center - half..center + half].fill(-1.0);
            }
            let start = center / 8 + usize::from(cell == 3);
            spans.push(Span {
                character,
                start,
                end: start + 1,
            });
        }
        let input = Tensor::new(vec![1, 1, h, w], data).unwrap();
        let bbox = Rect::new(0, 0, w as u32, h as u32);
        assert_eq!(restore("Helloworld", &spans, &input, &bbox), text);
    }

    #[test]
    fn mixed_script_gaps_keep_the_original_distance_threshold() {
        let (plain, mut spans, input, bbox) = image_and_spans("人々 42", false);
        // 々 の位置を右に寄せ、中心の間隔を字送りの 1.5 倍 (60 画素) より 4 画素だけ広くする。
        spans[1].start += 2;
        spans[1].end += 2;
        assert_eq!(restore(&plain, &spans, &input, &bbox), "人々 42");
    }

    #[test]
    fn gaps_inside_paths_decimals_and_urls_are_not_restored() {
        for text in [
            "foo/ bar",
            "rep ort_2026.txt",
            "hello@example. com",
            "~/Documents/samp le",
            "v2.4. 1",
            "3. 14",
            "https://exam ple.com.",
            "example.c om.",
            "3.1 415.",
        ] {
            let (plain, spans, input, bbox) = image_and_spans(text, false);
            assert_eq!(restore(&plain, &spans, &input, &bbox), plain);
        }
    }

    #[test]
    fn fullwidth_characters_do_not_separate() {
        assert!(!can_separate('１', '２'));
        assert!(!can_separate('１', 'a'));
        assert!(!can_separate('a', 'Ａ'));
        assert!(can_separate('a', '2'));
    }

    #[test]
    fn existing_spaces_and_blank_inputs_are_kept() {
        let (_, mut spans, input, bbox) = image_and_spans("hello world", false);
        spans.insert(
            5,
            Span {
                character: ' ',
                start: 27,
                end: 28,
            },
        );
        let text: String = spans.iter().map(|s| s.character).collect();
        assert_eq!(restore(&text, &spans, &input, &bbox), "hello world");

        let (mut plain, mut spans, input, bbox) = image_and_spans("iiii", true);
        spans.remove(1);
        plain.remove(1);
        assert_eq!(restore(&plain, &spans, &input, &bbox), plain);
        let blank = Tensor::new(input.shape().to_vec(), vec![1.0; input.data().len()]).unwrap();
        assert_eq!(restore(&plain, &spans, &blank, &bbox), plain);
    }

    #[test]
    fn faint_punctuation_and_shifted_peaks_do_not_split_identifiers() {
        for (text, shift) in [("foo.bar()", 4), ("foo(bar)", 4), ("foo.bar()", -4)] {
            let (plain, mut spans, input, bbox) = image_and_spans(text, true);
            let width = input.shape()[3];
            let mut data = input.data().to_vec();
            for y in 0..48 {
                for x in 136..144 {
                    data[y * width + x] = 1.0;
                }
            }
            data[24 * width + 140] = -1.0;
            let input = Tensor::new(input.shape().to_vec(), data).unwrap();
            spans[3].start = spans[3].start.checked_add_signed(shift).unwrap();
            spans[3].end = spans[3].end.checked_add_signed(shift).unwrap();
            assert_eq!(
                restore_word_spaces(&plain, &spans, &input, width / 8, &bbox),
                plain
            );
        }
    }

    fn columns(pattern: &str) -> Vec<bool> {
        pattern.chars().map(|c| c == '#').collect()
    }

    #[test]
    fn the_usual_gap_ignores_the_margins_of_the_line() {
        // 字間は 1, 3, 2。上側の中央値は 2
        assert_eq!(usual_gap(&columns("....##.#...##..#.....")), 2);
        // 字間が 2 つなら広い方
        assert_eq!(usual_gap(&columns("#.#...#")), 3);
        // インクの連なりが 1 つ以下なら 0
        assert_eq!(usual_gap(&columns("...###....")), 0);
        assert_eq!(usual_gap(&columns(".....")), 0);
        assert_eq!(usual_gap(&[]), 0);
    }

    #[test]
    fn the_longest_blank_counts_the_ends_of_the_slice() {
        assert_eq!(longest_blank(&columns("#..#...#")), 3);
        // 端に接する空きも数える
        assert_eq!(longest_blank(&columns("....#..#")), 4);
        assert_eq!(longest_blank(&columns("#..#.....")), 5);
        assert_eq!(longest_blank(&columns(".....")), 5);
        assert_eq!(longest_blank(&columns("###")), 0);
        assert_eq!(longest_blank(&[]), 0);
    }

    #[test]
    fn a_column_is_occupied_from_two_ink_pixels() {
        // 高さ 3・幅 4。暗い文字 (負の値がインク)
        let channel = [
            -1.0, -1.0, 1.0, 1.0, //
            -1.0, 1.0, 1.0, 0.0, //
            1.0, 1.0, 1.0, 0.0,
        ];
        assert_eq!(
            occupied_columns(&channel, 3, 4),
            [true, false, false, false]
        );
        // 負の画素が半分より多ければ、正の値がインク。0 はどちらでもない
        let channel = [
            -1.0, -1.0, 1.0, 0.0, //
            -1.0, -1.0, 1.0, 0.0, //
            -1.0, -1.0, -1.0, 1.0,
        ];
        assert_eq!(
            occupied_columns(&channel, 3, 4),
            [false, false, true, false]
        );
    }

    #[test]
    fn the_pitch_is_the_upper_median_distance_of_adjacent_word_characters() {
        let spans: Vec<Span> = "ab,cde"
            .chars()
            .enumerate()
            .map(|(i, character)| Span {
                character,
                start: i,
                end: i + 1,
            })
            .collect();
        // 英数字が隣り合うのは a-b、c-d、d-e。間隔は 10、30、20
        let centers = [0.0, 10.0, 15.0, 20.0, 50.0, 70.0];
        assert_eq!(pitch(&spans, &centers, 48, 1.0), Some(20.0));
        // 入力の高さの 9 割 (幅を詰めた行ではその割合を掛ける) まで
        assert_eq!(pitch(&spans, &centers, 20, 1.0), Some(20.0 * 0.9));
        assert_eq!(pitch(&spans, &centers, 20, 0.5), Some(20.0 * 0.9 * 0.5));
        // 4 画素に満たない字送りと、英数字が隣り合わない行は確かめない
        assert_eq!(pitch(&spans, &centers, 4, 1.0), None);
        assert_eq!(pitch(&spans[1..4], &centers[1..4], 48, 1.0), None);
        // 中心が進まない組は数えない
        assert_eq!(pitch(&spans[..2], &[10.0, 10.0], 48, 1.0), None);
    }
}
