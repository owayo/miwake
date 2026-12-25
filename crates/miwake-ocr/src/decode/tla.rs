//! フレームを通した集計 (TLA)。1 文字を中心にした行で、どのフレームでも blank が最大のときに使う。
//!
//! モデルの出力は確率。フレームごとに、選んでよいクラスの確率を合計が 1 になるように直す (文字の
//! 種類で禁じたクラスを除く)。選んでよいクラスの確率がどれも 0 のフレーム (確率が、禁じたクラスに
//! しか無い) は、合計を直せないので、無いものとして飛ばす (選んでよい文字については何も言って
//! いないフレームとして扱う)。blank の確率が 0.95 を超えるフレームは余白として扱い、blank だけの
//! フレームと見る (文字の無い領域では、blank でないクラスの確率はどれも小さい。その小さい確率を
//! フレームの数だけ集めて文字にしない)。
//!
//! 文字を指定して絞ったときに、指定の外の字が写っているフレーム (`unlisted`) も、blank だけの
//! フレームと見る。別の字があることは分かっているので、飛ばさずに、前後の区間を切る (飛ばすと、
//! 離れたフレームの弱い支持が 1 つの区間につながる)。
//!
//! その上で、1 文字だけの文字列のうち、いちばん確からしいものを選び、空の文字列より確からしい
//! ときだけ返す。CTC では、文字列の確率は、その文字列になるフレームの並びの確率の合計になる。空の
//! 文字列になる並びは、全部のフレームが blank の 1 つだけ。1 文字 c の文字列になる並びは、c のクラスが
//! 続く区間が 1 つあり、ほかのフレームが blank のもの。フレーム t の c と blank の確率の比を r(t) と
//! すると、2 つの文字列の確率の比は、区間ごとの r(t) の積を、すべての区間について足した値になる。
//! 同じ文字のクラスが複数あるときは、クラスごとの値を足す (違うクラスが続くと、2 文字になる)。
//!
//! どのフレームにも blank の確率があるとき、どの 1 文字の比も 1 以下なら、2 文字以上の文字列も、
//! 空の文字列より確からしくない (文字列の比は、その文字ごとの比の積以下になる)。このときは、空の
//! 文字列がいちばん確からしい。blank の確率が 0 のフレームがあると、空の文字列にも、どの 1 文字の
//! 文字列にもならないことがある (2 文字以上の文字列だけがありうる)。その行も、ここでは文字を
//! 返さない。
//!
//! 確率は `f64` の対数で比べる。2 つの文字列の確率の差が `f64` の丸めより小さいとき (比の 1 からの
//! ずれが 1e-16 に満たないとき) は、同じ確率として扱う (空の文字列と同じなら、文字を返さない)。
//!
//! 確信度は、選んだ文字の確率の、余白でないフレームの平均。

use super::log_sum_exp;
use crate::classes::Classes;
use crate::diagnostics::Decoded;

/// blank の確率がこれを超えるフレームは、余白 (blank だけのフレーム) として扱う。
const PADDING_BLANK: f64 = 0.95;

/// 数えるフレーム (選んでよいクラスに確率があるもの)。
struct Frame {
    /// `data` の中の位置 (フレームの番号)。
    at: usize,
    /// 選んでよいクラスの確率の合計。
    sum: f64,
    /// blank の確率 (合計を 1 に直す前)。
    blank: f64,
    /// 余白でないか。
    informative: bool,
}

/// `data` は `[T, C]` (C = `class_count`) の確率。`mask` が偽のクラスは選ばず、確率を 0 として扱う。
/// 有限でない値と負の値も 0 として扱う。`unlisted` が真のフレームは、blank だけのフレームとして扱う。
pub(crate) fn decode(
    data: &[f32],
    class_count: usize,
    classes: &Classes,
    mask: Option<&[bool]>,
    unlisted: Option<&[bool]>,
) -> Decoded {
    let blank = classes.blank();
    let probability = |id: usize, v: f32| {
        if v.is_finite() && v > 0.0 && mask.is_none_or(|m| m[id]) {
            f64::from(v)
        } else {
            0.0
        }
    };
    let total = data.len() / class_count.max(1);
    let mut frames: Vec<Frame> = Vec::with_capacity(total);
    // 空の文字列より確からしくなりうるクラス。比が 1 を超えるには、どこかのフレームで
    // r(t) >= 1 / (T + 1) が要る (どのフレームでもそれ未満なら、区間の積の合計は 1 に届かない)。
    // 文字をほかのクラスと分け合うクラスは、クラスごとの比を足すので、確率があれば残す
    let mut listed = vec![false; class_count];
    let mut candidates: Vec<usize> = Vec::new();
    for (at, frame) in data.chunks_exact(class_count).enumerate() {
        if unlisted.is_some_and(|u| u[at]) {
            frames.push(Frame {
                at,
                sum: 1.0,
                blank: 1.0,
                informative: false,
            });
            continue;
        }
        let sum: f64 = frame
            .iter()
            .enumerate()
            .map(|(id, &v)| probability(id, v))
            .sum();
        // 選んでよいクラスに確率が無いフレームは、無いものとして飛ばす
        if !sum.is_finite() || sum <= 0.0 {
            continue;
        }
        let blank_probability = probability(blank, frame[blank]);
        let informative = blank_probability / sum <= PADDING_BLANK;
        frames.push(Frame {
            at,
            sum,
            blank: blank_probability,
            informative,
        });
        if !informative {
            continue;
        }
        let floor = blank_probability / (total + 1) as f64;
        for (id, &v) in frame.iter().enumerate() {
            let p = probability(id, v);
            let likely = p >= floor || classes.shares_char(id);
            if id != blank && p > 0.0 && likely && !listed[id] {
                listed[id] = true;
                candidates.push(id);
            }
        }
    }
    candidates.sort_unstable();

    // 文字ごとの (文字、文字列の確率の対数、確率の合計)。同じ文字のクラスは足す
    let mut best: Option<(char, f64, f64)> = None;
    let mut seen: Vec<char> = Vec::new();
    for &id in &candidates {
        let Some(character) = classes.char(id) else {
            continue;
        };
        if seen.contains(&character) {
            continue;
        }
        seen.push(character);
        let (mut likelihood, mut votes) = (f64::NEG_INFINITY, 0.0f64);
        for &other in candidates.iter().filter(|&&other| other >= id) {
            if classes.char(other) != Some(character) {
                continue;
            }
            let pairs = frames.iter().map(|frame| {
                let p = match frame.informative {
                    true => probability(other, data[frame.at * class_count + other]),
                    false => 0.0,
                };
                (p / frame.sum, frame.blank / frame.sum)
            });
            likelihood = log_sum_exp(likelihood, single_run(pairs));
            votes += frames
                .iter()
                .filter(|frame| frame.informative)
                .map(|frame| probability(other, data[frame.at * class_count + other]) / frame.sum)
                .sum::<f64>();
        }
        // いちばん確からしい文字を残す (同じなら、クラスの番号が小さい方)
        if best.is_none_or(|(_, kept, _)| likelihood > kept) {
            best = Some((character, likelihood, votes));
        }
    }
    let Some((character, likelihood, votes)) = best else {
        return Decoded::default();
    };
    // 空の文字列の確率の対数 (blank の確率が 0 のフレームがあれば -∞)
    let nothing: f64 = frames
        .iter()
        .map(|frame| (frame.blank / frame.sum).ln())
        .sum();
    // `>` なので、どちらも -∞ (この文字の文字列にも、空の文字列にもならない) なら採らない
    if likelihood.partial_cmp(&nothing) != Some(std::cmp::Ordering::Greater) {
        return Decoded::default();
    }
    let informative = frames.iter().filter(|frame| frame.informative).count();
    let confidence = (votes / informative as f64).clamp(0.0, 1.0) as f32;
    Decoded::new(character.to_string(), confidence)
}

/// フレームごとの (文字のクラスの確率, blank の確率) から、そのクラスの 1 文字の文字列の確率の対数を
/// 求める (そのクラスが続く区間が 1 つで、ほかのフレームが blank の並びの確率の合計)。そういう並びが
/// 無ければ `-∞`。
///
/// `nothing` はここまでが全部 blank の並び、`open` は文字が続いている並び、`closed` は文字が終わって
/// blank が続いている並びの確率。3 つとも対数で持つ (blank の確率がほとんど無い出力では、比のままだと
/// 桁があふれ、確率のままだと 0 に落ちる。大きさが何百桁も違う状態が、後のフレームで生き残ることも
/// ある)。
fn single_run(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let never = f64::NEG_INFINITY;
    let (mut nothing, mut open, mut closed) = (0.0f64, never, never);
    for (character, blank) in pairs {
        // 確率 0 の対数は -∞ (その先の並びは無い)
        let (character, blank) = (character.ln(), blank.ln());
        (nothing, open, closed) = (
            nothing + blank,
            character + log_sum_exp(open, nothing),
            blank + log_sum_exp(closed, open),
        );
    }
    log_sum_exp(open, closed)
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
        let d = decode(&data, 3, &table, None, None);
        assert_eq!(d.text, "a");
        assert_eq!(d.confidence, 0.39);
        // 1 フレームだけなら、空の文字列 (0.6) の方が確からしい
        assert_eq!(
            decode(&data[..3], 3, &table, None, None),
            Decoded::default()
        );
        // 離れたフレームの支持も足す (どちらかのフレームが 'a' の並び)
        let apart = [0.6, 0.39, 0.01, 1.0, 0.0, 0.0, 0.6, 0.39, 0.01];
        assert_eq!(decode(&apart, 3, &table, None, None).text, "a");
    }

    #[test]
    fn a_region_without_text_gives_no_character() {
        let table = classes(&["a", "b"]);
        // blank がやや低いフレームがあっても、文字への支持が小さければ、何も返さない
        let faint = [0.9, 0.06, 0.04].repeat(12);
        assert_eq!(decode(&faint, 3, &table, None, None), Decoded::default());
        // blank だけのフレームでは何も選ばない
        assert_eq!(
            decode(&[1.0, 0.0, 0.0], 3, &table, None, None),
            Decoded::default()
        );
        assert_eq!(decode(&[], 3, &table, None, None), Decoded::default());
    }

    #[test]
    fn padding_frames_are_not_counted_in_the_confidence() {
        let table = classes(&["a"]);
        let single = decode(&[0.3, 0.7], 2, &table, None, None);
        let padded = decode(&[0.3, 0.7, 0.99, 0.01, 0.99, 0.01], 2, &table, None, None);
        assert_eq!((single.text.as_str(), single.confidence), ("a", 0.7));
        assert_eq!(single, padded);
        // 同じフレームを繰り返しても確信度は変わらない
        let repeated = decode(&[0.3, 0.7, 0.3, 0.7], 2, &table, None, None);
        assert_eq!(single, repeated);
    }

    #[test]
    fn masked_classes_and_invalid_values_have_no_probability() {
        let table = classes(&["a", "b"]);
        let data = [0.5, 0.05, 0.45, 0.5, 0.05, 0.45];
        assert_eq!(decode(&data, 3, &table, None, None).text, "b");
        // 'b' を禁じると、残りの中では blank の割合が 0.95 に届かないので 'a' が候補になるが、空の
        // 文字列より確からしくはない
        let no_b = [true, true, false];
        assert_eq!(
            decode(&data, 3, &table, Some(&no_b), None),
            Decoded::default()
        );
        // blank を除く確率は、選んでよいクラスの合計が 1 になるように直してから数える
        let data = [0.2, 0.3, 0.5, 0.2, 0.3, 0.5];
        let d = decode(&data, 3, &table, Some(&no_b), None);
        assert_eq!((d.text.as_str(), d.confidence), ("a", 0.6));
        // 有限でない値と負の値は、確率が 0
        let d = decode(
            &[f32::NAN, 0.8, -0.5, 0.1, 0.8, f32::INFINITY],
            3,
            &table,
            None,
            None,
        );
        assert_eq!(d.text, "a");
        assert!(d.confidence.is_finite());
        // 選んでよいクラスに確率が無いフレームは飛ばす
        let only_a = [false, true, false];
        let d = decode(
            &[0.5, 0.0, 0.5, 0.0, 0.9, 0.1],
            3,
            &table,
            Some(&only_a),
            None,
        );
        assert_eq!((d.text.as_str(), d.confidence), ("a", 1.0));
    }

    #[test]
    fn the_likelihood_sums_every_run_of_the_character() {
        // 1 文字の文字列の確率
        let p = |pairs: &[(f64, f64)]| single_run(pairs.iter().copied()).exp();
        // 区間は [1]、[2]、[1..2] の 3 つ: 0.2 × 0.4 × 2 + 0.2² = 0.2 (空の文字列は 0.16)
        assert!((p(&[(0.2, 0.4), (0.2, 0.4)]) - 0.2).abs() < 1e-15);
        // 間のフレームに文字の確率が無ければ、区間はつながらない: 0.45 + 0.45
        assert!((p(&[(0.45, 1.0), (0.0, 1.0), (0.45, 1.0)]) - 0.9).abs() < 1e-15);
        assert_eq!(p(&[]), 0.0);
        // blank の確率が 0 のフレームは、文字が通る並びだけが残る
        assert!((p(&[(0.01, 0.0), (0.0, 1.0)]) - 0.01).abs() < 1e-15);
        assert!((p(&[(1.0, 0.0), (0.5, 0.5), (1.0, 0.0)]) - 0.5).abs() < 1e-15);
        // そのフレームで文字の確率も 0 なら、この文字の文字列にならない
        assert_eq!(p(&[(0.4, 0.6), (0.0, 0.0), (0.4, 0.6)]), 0.0);
        // blank の確率が 0 のフレームが 2 つあり、間で文字が途切れるときも同じ
        assert_eq!(p(&[(1.0, 0.0), (0.0, 1.0), (1.0, 0.0)]), 0.0);
        // blank の確率がほとんど無いフレームが続いても、桁があふれない
        let long = [(0.9, 1e-22); 40];
        let expected = 40.0 * 0.9f64.ln();
        assert!((single_run(long.into_iter()) - expected).abs() < 1e-9);
        // 確率が小さいフレームが続いても、0 に落ちない
        let faint = [(1e-30, 1e-30); 40];
        assert!(single_run(faint.into_iter()).is_finite());
    }

    #[test]
    fn states_hundreds_of_digits_apart_survive_to_later_frames() {
        // blank の確率がほとんど無い 20 フレームの後に、必ず blank のフレームと、blank の確率が 0 の
        // フレームが続く。文字が通れる並びは「最初の 21 フレームが blank で、22 フレーム目から文字」
        // だけで、その確率は 1e-440 ほど (f64 では表せない)。'a' は 0.4、空白は 0.6 × 0.51 を掛けた
        // 値なので、'a' の方が確からしい
        let table = classes(&["a", " "]);
        let mut data = [1e-22, 0.4, 0.6].repeat(20);
        data.extend([1.0, 0.0, 0.0, 0.0, 0.4, 0.6, 0.51, 0.49, 0.0]);
        let frames = data.as_chunks::<3>().0;
        // クラス `class` の 1 文字の文字列の確率の対数
        let run = |class: usize| {
            single_run(
                frames
                    .iter()
                    .map(|f| (f64::from(f[class]), f64::from(f[0]))),
            )
        };
        let (a, space) = (run(1), run(2));
        assert!(a.is_finite() && space.is_finite());
        assert!((a - space - (0.4f64 / (0.6 * 0.51)).ln()).abs() < 1e-6);
        assert_eq!(decode(&data, 3, &table, None, None).text, "a");
    }

    #[test]
    fn classes_of_the_same_character_are_candidates_even_when_each_is_weak() {
        // 'a' のクラスが 2 つ。どちらも単独では候補の目安 (0.625 / 3) に届かないが、合わせた
        // 'a' の文字列 (0.539) は、空の文字列 (0.391) より確からしい
        let table = classes(&["a", "a"]);
        let d = decode(&[0.625, 0.1875, 0.1875].repeat(2), 3, &table, None, None);
        assert_eq!(d.text, "a");
        assert!((d.confidence - 0.375).abs() < 1e-6);
    }

    #[test]
    fn a_line_of_spaces_is_not_read_as_a_weaker_character() {
        // どのフレームも空白が最大で、blank の確率はほとんど無い。空白の文字列がいちばん確からしい
        let table = classes(&["a", " "]);
        let data = [1e-22, 0.1, 0.9].repeat(20);
        assert_eq!(decode(&data, 3, &table, None, None).text, " ");
    }

    #[test]
    fn the_most_likely_character_is_picked_not_the_one_with_the_most_votes() {
        let table = classes(&["a", "b"]);
        // 票 (余白でないフレームの確率の合計) は 'b' の 0.54 が 'a' の 0.52 より多い。文字列の確率は
        // 'a' が 0.2723、空が 0.2606、'b' が 0.2341 で、'a' がいちばん確からしい
        let data = [0.51, 0.49, 0.0, 0.70, 0.03, 0.27, 0.73, 0.0, 0.27];
        let d = decode(&data, 3, &table, None, None);
        assert_eq!(d.text, "a");
        assert!((d.confidence - 0.52 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn classes_of_the_same_character_add_up() {
        // 'a' のクラスが 2 つ。どちらか 1 つでは空の文字列に届かない (0.3 / 0.4 = 0.75) が、
        // 'a' の文字列になる並びは 2 つあり、合わせて 1.5
        let table = classes(&["a", "a"]);
        let d = decode(&[0.4, 0.3, 0.3], 3, &table, None, None);
        assert_eq!(d.text, "a");
        assert!((d.confidence - 0.6).abs() < 1e-6);
        // 違うクラスが続く並びは 2 文字になるので、1 文字の分には数えない。クラスごとの確率は
        // 0.3 × 0.4 × 2 + 0.3² = 0.33
        let d = decode(&[0.4, 0.3, 0.3, 0.4, 0.3, 0.3], 3, &table, None, None);
        assert_eq!(d.text, "a");
        let one = single_run([(0.3, 0.4), (0.3, 0.4)].into_iter()).exp();
        assert!((one - 0.33).abs() < 1e-15);
    }

    #[test]
    fn a_frame_that_is_surely_another_character_rules_the_candidate_out() {
        // 最後のフレームは必ず空白。'a' の文字列にも、空の文字列にもならない
        let table = classes(&["a", " "]);
        let mut data = [0.6, 0.4, 0.0].repeat(3);
        data.extend([0.0, 0.0, 1.0]);
        let d = decode(&data, 3, &table, None, None);
        assert_ne!(d.text, "a");
        // 空白のフレームが無ければ 'a'
        assert_eq!(decode(&data[..9], 3, &table, None, None).text, "a");
    }

    #[test]
    fn weak_support_on_many_blank_frames_is_not_collected() {
        let table = classes(&["a", "b"]);
        // blank が 0.95 を超えるフレームは余白。何フレーム続いても、文字にしない
        let wide = [0.97, 0.02, 0.01].repeat(400);
        assert_eq!(decode(&wide, 3, &table, None, None), Decoded::default());
        // 余白でないフレームの弱い支持は、区間の数だけ足す (20 フレームで比が 1 を超える)
        let faint = [0.9, 0.06, 0.04];
        assert_eq!(decode(&faint.repeat(12), 3, &table, None, None).text, "");
        assert_eq!(decode(&faint.repeat(20), 3, &table, None, None).text, "a");
    }
}
