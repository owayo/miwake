//! フレームを通した集計 (TLA)。1 文字を中心にした行で、どのフレームでも blank が最大のときに使う。
//!
//! フレームごとに値へ Softmax をかけ、blank の確率が 0.95 を超えるフレーム (余白) を除いて、blank
//! 以外のクラスの確率を足す。最大のクラスの 1 文字を返し、確信度はその合計を数えたフレームの数で
//! 割った値。

use crate::classes::Classes;
use crate::diagnostics::Decoded;

/// `data` は `[T, C]` (C = `class_count`)。`mask` が偽のクラスは `-∞` として扱う。
pub(crate) fn decode(
    data: &[f32],
    class_count: usize,
    classes: &Classes,
    mask: Option<&[bool]>,
) -> Decoded {
    let blank = classes.blank();
    let value = |id: usize, v: f32| {
        if mask.is_some_and(|m| !m[id]) {
            f32::NEG_INFINITY
        } else {
            v
        }
    };
    let mut votes = vec![0.0f64; class_count];
    let mut exps = vec![0.0f64; class_count];
    let mut informative = 0usize;
    for frame in data.chunks_exact(class_count) {
        let max = frame
            .iter()
            .enumerate()
            .map(|(id, &v)| value(id, v))
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            continue;
        }
        let mut sum = 0.0f64;
        for (id, (&v, e)) in frame.iter().zip(exps.iter_mut()).enumerate() {
            let v = value(id, v);
            *e = if v.is_finite() {
                ((v - max) as f64).exp()
            } else {
                0.0
            };
            sum += *e;
        }
        if !sum.is_finite() || sum <= 0.0 {
            continue;
        }
        // blank の確率が極めて高いフレームは余白として数えない
        if exps[blank] / sum > 0.95 {
            continue;
        }
        informative += 1;
        for (id, (vote, &e)) in votes.iter_mut().zip(&exps).enumerate() {
            if id != blank {
                *vote += e / sum;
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
    let Some(character) = best.and_then(|id| classes.char(id)) else {
        return Decoded::default();
    };
    let confidence = (best_vote / informative as f64).clamp(0.0, 1.0) as f32;
    Decoded::new(character.to_string(), confidence)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::classes;

    #[test]
    fn support_across_frames_picks_a_character() {
        let table = classes(&["a", "b"]);
        // blank が最大だが 'a' への支持も近いフレームと、'a' が明確に最大のフレーム
        let data = [4.0, 3.9, -10.0, 4.0, 3.9, -10.0, -10.0, 5.0, -10.0];
        let d = decode(&data, 3, &table, None);
        assert_eq!(d.text, "a");
        assert!(d.confidence > 0.0 && d.confidence <= 1.0);
    }

    #[test]
    fn padding_frames_are_not_counted() {
        let table = classes(&["a"]);
        let single = decode(&[-10.0, 5.0], 2, &table, None);
        let padded = decode(&[-10.0, 5.0, 12.0, -12.0, 12.0, -12.0], 2, &table, None);
        assert_eq!(single.text, "a");
        assert_eq!(single, padded);
        // 同じフレームを繰り返しても確信度は変わらない
        let repeated = decode(&[-10.0, 5.0, -10.0, 5.0], 2, &table, None);
        assert_eq!(single, repeated);
    }

    #[test]
    fn masks_non_finite_values_and_empty_input() {
        let table = classes(&["a", "b"]);
        let data = [0.6, 0.01, 0.39];
        assert_eq!(decode(&data, 3, &table, None).text, "b");
        assert_eq!(
            decode(&data, 3, &table, Some(&[true, true, false])).text,
            "a"
        );
        let d = decode(&[f32::NAN, 1.0, f32::NEG_INFINITY], 3, &table, None);
        assert_eq!(d.text, "a");
        assert!(d.confidence.is_finite());
        assert_eq!(decode(&[], 3, &table, None), Decoded::default());
        // blank だけのフレームでは何も選ばない
        assert_eq!(
            decode(&[20.0, -20.0, -20.0], 3, &table, None),
            Decoded::default()
        );
    }
}
