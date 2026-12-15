//! フレームを通した集計 (TLA)。1 文字を中心にした行で、どのフレームでも blank が最大のときに使う。
//!
//! モデルの出力は確率。フレームごとに、選んでよいクラスの確率を合計が 1 になるように直し (文字の
//! 種類で禁じたクラスを除く)、blank の確率が 0.95 を超えるフレーム (余白) を除いて、blank 以外の
//! クラスの確率を足す。最大のクラスの 1 文字が候補で、確信度はその合計を数えたフレームの数で割った値。
//!
//! 候補を返すのは、その 1 文字の文字列が、空の文字列より確からしいときだけ。CTC では、文字列の確率は、
//! その文字列になるフレームの並びの確率の合計になる。空の文字列になる並びは、全部のフレームが blank の
//! 1 つだけ。1 文字 c の文字列になる並びは、c が続く区間が 1 つあり、ほかのフレームが blank のもの。
//! フレーム t の c と blank の確率の比を r(t) とすると、2 つの文字列の確率の比は、区間ごとの r(t) の
//! 積を、すべての区間について足した値になる。この値が 1 を超えるときに c を返す。
//!
//! 文字の無い領域では、blank でないクラスの確率はどれも小さい。その中でいちばん大きいクラスを、
//! 支持の大きさを確かめずに返すと、何も無い所から文字が出る。

use crate::classes::Classes;
use crate::diagnostics::Decoded;

/// blank の確率がこれを超えるフレームは、余白として集計に数えない。
const PADDING_BLANK: f64 = 0.95;

/// `data` は `[T, C]` (C = `class_count`) の確率。`mask` が偽のクラスは選ばず、確率を 0 として扱う。
/// 有限でない値と負の値も 0 として扱う。
pub(crate) fn decode(
    data: &[f32],
    class_count: usize,
    classes: &Classes,
    mask: Option<&[bool]>,
) -> Decoded {
    let blank = classes.blank();
    let probability = |id: usize, v: f32| {
        if v.is_finite() && v > 0.0 && mask.is_none_or(|m| m[id]) {
            f64::from(v)
        } else {
            0.0
        }
    };
    let mut votes = vec![0.0f64; class_count];
    let mut informative = 0usize;
    for frame in data.chunks_exact(class_count) {
        let sum: f64 = frame
            .iter()
            .enumerate()
            .map(|(id, &v)| probability(id, v))
            .sum();
        if !sum.is_finite() || sum <= 0.0 {
            continue;
        }
        // blank の確率が極めて高いフレームは余白として数えない
        if probability(blank, frame[blank]) / sum > PADDING_BLANK {
            continue;
        }
        informative += 1;
        for (id, (vote, &v)) in votes.iter_mut().zip(frame).enumerate() {
            if id != blank {
                *vote += probability(id, v) / sum;
            }
        }
    }

    let mut best = None;
    let mut best_vote = 0.0f64;
    for (id, &vote) in votes.iter().enumerate() {
        if id != blank && vote > best_vote {
            best = Some(id);
            best_vote = vote;
        }
    }
    let Some((id, character)) = best.and_then(|id| Some((id, classes.char(id)?))) else {
        return Decoded::default();
    };
    let pairs = data
        .chunks_exact(class_count)
        .map(|frame| (probability(id, frame[id]), probability(blank, frame[blank])));
    if !more_likely_than_nothing(pairs) {
        return Decoded::default();
    }
    let confidence = (best_vote / informative as f64).clamp(0.0, 1.0) as f32;
    Decoded::new(character.to_string(), confidence)
}

/// フレームごとの (文字の確率, blank の確率) から、その 1 文字の文字列が、空の文字列より確からしいか。
///
/// 2 つの文字列の確率の比 (文字が続く区間ごとの、確率の比の積の合計) が 1 を超えるかで決める。
/// `run` は、いまのフレームで終わる区間の分の合計。文字も blank も確率が 0 のフレーム (選んでよい
/// クラスに確率が無い) は、無いものとして飛ばす。
fn more_likely_than_nothing(pairs: impl Iterator<Item = (f64, f64)>) -> bool {
    let (mut run, mut total) = (0.0f64, 0.0f64);
    for (character, blank) in pairs {
        if character <= 0.0 && blank <= 0.0 {
            continue;
        }
        // blank の確率が 0 なら比は無限大 (空の文字列にはなりえない)
        run = if character > 0.0 {
            character / blank * (1.0 + run)
        } else {
            0.0
        };
        total += run;
    }
    total > 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::classes;

    #[test]
    fn a_character_with_enough_support_across_frames_is_picked() {
        let table = classes(&["a", "b"]);
        // どのフレームでも blank が最大だが、'a' も近い。'a' になる並び (1 つ目だけ、2 つ目だけ、両方) の
        // 確率の合計 0.39×0.6×2 + 0.39² = 0.62 は、空の文字列の 0.6² = 0.36 より大きい
        let data = [0.6, 0.39, 0.01, 0.6, 0.39, 0.01];
        let d = decode(&data, 3, &table, None);
        assert_eq!(d.text, "a");
        assert_eq!(d.confidence, 0.39);
        // 1 フレームだけなら、空の文字列 (0.6) の方が確からしい
        assert_eq!(decode(&data[..3], 3, &table, None), Decoded::default());
        // 離れたフレームの支持も足す (どちらかのフレームが 'a' の並び)
        let apart = [0.6, 0.39, 0.01, 1.0, 0.0, 0.0, 0.6, 0.39, 0.01];
        assert_eq!(decode(&apart, 3, &table, None).text, "a");
    }

    #[test]
    fn a_region_without_text_gives_no_character() {
        let table = classes(&["a", "b"]);
        // blank がやや低いフレームがあっても、文字への支持が小さければ、何も返さない
        let faint = [0.9, 0.06, 0.04].repeat(12);
        assert_eq!(decode(&faint, 3, &table, None), Decoded::default());
        // blank だけのフレームでは何も選ばない
        assert_eq!(
            decode(&[1.0, 0.0, 0.0], 3, &table, None),
            Decoded::default()
        );
        assert_eq!(decode(&[], 3, &table, None), Decoded::default());
    }

    #[test]
    fn padding_frames_are_not_counted_in_the_confidence() {
        let table = classes(&["a"]);
        let single = decode(&[0.3, 0.7], 2, &table, None);
        let padded = decode(&[0.3, 0.7, 0.99, 0.01, 0.99, 0.01], 2, &table, None);
        assert_eq!((single.text.as_str(), single.confidence), ("a", 0.7));
        assert_eq!(single, padded);
        // 同じフレームを繰り返しても確信度は変わらない
        let repeated = decode(&[0.3, 0.7, 0.3, 0.7], 2, &table, None);
        assert_eq!(single, repeated);
    }

    #[test]
    fn masked_classes_and_invalid_values_have_no_probability() {
        let table = classes(&["a", "b"]);
        let data = [0.5, 0.05, 0.45, 0.5, 0.05, 0.45];
        assert_eq!(decode(&data, 3, &table, None).text, "b");
        // 'b' を禁じると、残りの中では blank の割合が 0.95 に届かないので 'a' が候補になるが、空の
        // 文字列より確からしくはない
        let no_b = [true, true, false];
        assert_eq!(decode(&data, 3, &table, Some(&no_b)), Decoded::default());
        // blank を除く確率は、選んでよいクラスの合計が 1 になるように直してから数える
        let data = [0.2, 0.3, 0.5, 0.2, 0.3, 0.5];
        let d = decode(&data, 3, &table, Some(&no_b));
        assert_eq!((d.text.as_str(), d.confidence), ("a", 0.6));
        // 有限でない値と負の値は、確率が 0
        let d = decode(
            &[f32::NAN, 0.8, -0.5, 0.1, 0.8, f32::INFINITY],
            3,
            &table,
            None,
        );
        assert_eq!(d.text, "a");
        assert!(d.confidence.is_finite());
        // 選んでよいクラスに確率が無いフレームは飛ばす
        let only_a = [false, true, false];
        let d = decode(&[0.5, 0.0, 0.5, 0.0, 0.9, 0.1], 3, &table, Some(&only_a));
        assert_eq!((d.text.as_str(), d.confidence), ("a", 1.0));
    }

    #[test]
    fn the_ratio_sums_every_run_of_the_character() {
        // 区間は [1]、[2]、[1..2] の 3 つ。比は 0.5 + 0.5 + 0.25 = 1.25
        assert!(more_likely_than_nothing(
            [(0.2, 0.4), (0.2, 0.4)].into_iter()
        ));
        // 0.4 + 0.4 + 0.16 = 0.96
        assert!(!more_likely_than_nothing(
            [(0.2, 0.5), (0.2, 0.5)].into_iter()
        ));
        // 間のフレームに文字の確率が無ければ、区間はつながらない (0.45 + 0.45 = 0.9)
        assert!(!more_likely_than_nothing(
            [(0.45, 1.0), (0.0, 1.0), (0.45, 1.0)].into_iter()
        ));
        // blank の確率が 0 のフレームがあれば、空の文字列にはなりえない
        assert!(more_likely_than_nothing(
            [(0.01, 0.0), (0.0, 1.0)].into_iter()
        ));
        assert!(!more_likely_than_nothing(std::iter::empty()));
    }
}
