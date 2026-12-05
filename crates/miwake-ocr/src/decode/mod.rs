//! CTC の復号。貪欲な復号を基本に、空の結果にはフレームを通した集計 (TLA)、確信度の低い結果には
//! ビーム探索を試す (旧エンジンと同じ規則)。
//!
//! 出力の値は、TLA とビーム探索では Softmax の前の値として扱い、もう一度 Softmax をかける
//! (旧エンジンと同じ。出力が確率のモデルでは二重になるが、互換のためにそのままにしている)。

mod beam;
mod greedy;
mod tla;

use miwake_nn::Tensor;

use crate::classes::Classes;
use crate::diagnostics::{DecodeTrace, Decoded, Decoder};

/// 出力 `[1, T, C]` のフレームの並び、T、C。T か C が 0 か、値が足りなければ `None`。
fn frames(output: &Tensor) -> Option<(&[f32], usize, usize)> {
    let shape = output.shape();
    let t = shape.get(1).copied().unwrap_or(0);
    let c = shape.get(2).copied().unwrap_or(0);
    if t == 0 || c == 0 {
        return None;
    }
    let len = t.checked_mul(c)?;
    output.data().get(..len).map(|data| (data, t, c))
}

/// 復号の設定。
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeOptions<'a> {
    /// 選んでよいクラス (`None` ならすべて)。長さはクラスの数。
    pub mask: Option<&'a [bool]>,
    pub beam_width: usize,
    pub beam_threshold: f32,
}

/// 1 つの出力を復号する。
pub(crate) fn decode(
    output: &Tensor,
    classes: &Classes,
    options: DecodeOptions<'_>,
) -> DecodeTrace {
    let Some((data, t, c)) = frames(output) else {
        return DecodeTrace {
            greedy: Decoded::default(),
            spans: Vec::new(),
            tla: None,
            tla_used: false,
            beam: None,
            beam_used: false,
            result: Decoded::default(),
            decoder: Decoder::None,
        };
    };
    // マスクはクラスの表と同じ長さ。出力のクラスの数がそれと違うモデルは読み込み時に弾いている
    let mask = options.mask.filter(|m| m.len() == c);
    debug_assert_eq!(options.mask.is_some(), mask.is_some());

    let greedy = greedy::decode(data, c, classes, mask);
    let mut trace = DecodeTrace {
        greedy: Decoded::new(greedy.text.clone(), greedy.confidence),
        spans: greedy.spans,
        tla: None,
        tla_used: false,
        beam: None,
        beam_used: false,
        result: Decoded::default(),
        decoder: Decoder::Greedy,
    };

    // どのフレームでも blank が最大でも、文字への支持をフレームを通して集計すると読めることがある
    if greedy.text.chars().all(char::is_whitespace) {
        let tla = tla::decode(data, c, classes, mask);
        let found = !tla.text.chars().all(char::is_whitespace);
        trace.tla = Some(tla.clone());
        if found {
            trace.tla_used = true;
            trace.result = Decoded::new(tla.text, tla.confidence.max(greedy.confidence));
            trace.decoder = Decoder::Tla;
            return trace;
        }
    }

    // 確信度の低い行だけビーム探索を試す。ビーム探索はマスクを扱わないので、文字を絞るときは使わない
    if greedy.confidence < options.beam_threshold && options.beam_width > 1 && mask.is_none() {
        let beam = beam::decode(data, t, c, classes, options.beam_width);
        trace.beam = Some(beam.clone());
        if beam.confidence > greedy.confidence {
            // 旧エンジンと同じく、確信度は貪欲な復号の値を返す
            trace.beam_used = true;
            trace.result = Decoded::new(beam.text, greedy.confidence);
            trace.decoder = Decoder::Beam;
            return trace;
        }
    }

    trace.result = Decoded::new(greedy.text, greedy.confidence);
    trace
}

#[cfg(test)]
pub(crate) mod testutil {
    use crate::classes::Classes;

    /// blank (ID 0) と `chars` のクラスの表。
    pub fn classes(chars: &[&str]) -> Classes {
        Classes::from_labels(
            std::iter::once(None).chain(chars.iter().map(|c| Some(*c))),
            0,
        )
    }

    /// フレームごとに、`ids` のクラスを `hi`、ほかを `lo` にした値。
    pub fn one_hot(ids: &[usize], classes: usize, hi: f32, lo: f32) -> Vec<f32> {
        ids.iter()
            .flat_map(|&id| (0..classes).map(move |c| if c == id { hi } else { lo }))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    fn output(values: Vec<f32>, t: usize, c: usize) -> Tensor {
        Tensor::new(vec![1, t, c], values).unwrap()
    }

    fn options(mask: Option<&[bool]>) -> DecodeOptions<'_> {
        DecodeOptions {
            mask,
            beam_width: 5,
            beam_threshold: 0.5,
        }
    }

    #[test]
    fn a_clear_line_uses_the_greedy_result() {
        let classes = classes(&["a", "b"]);
        let out = output(one_hot(&[1, 1, 0, 2], 3, 0.9, 0.05), 4, 3);
        let trace = decode(&out, &classes, options(None));
        assert_eq!(trace.decoder, Decoder::Greedy);
        assert_eq!(trace.result.text, "ab");
        assert!(trace.tla.is_none() && trace.beam.is_none());
    }

    #[test]
    fn an_empty_greedy_result_falls_back_to_the_frame_votes() {
        // blank が最大だが、'b' への支持がフレームを通して最も多い
        let classes = classes(&["a", "b"]);
        let out = output(vec![0.6, 0.01, 0.39, 0.6, 0.01, 0.39], 2, 3);
        let trace = decode(&out, &classes, options(None));
        assert_eq!(trace.greedy.text, "");
        assert_eq!(trace.decoder, Decoder::Tla);
        assert_eq!(trace.result.text, "b");
        assert!(trace.result.confidence >= trace.greedy.confidence);
        // マスクで 'b' を禁じれば、集計でも 'b' は選ばない
        let mask = [true, true, false];
        let trace = decode(&out, &classes, options(Some(&mask)));
        assert_ne!(trace.result.text, "b");
    }

    #[test]
    fn beam_search_keeps_the_greedy_confidence() {
        // 'a' が最大だが確信度は 0.5 未満
        let classes = classes(&["a", "b"]);
        let out = output([0.3, 0.4, 0.3].repeat(3), 3, 3);
        let trace = decode(&out, &classes, options(None));
        let greedy = trace.greedy.clone();
        assert_eq!(greedy.text, "a");
        assert!(greedy.confidence < 0.5);
        let beam = trace.beam.clone().expect("beam search was tried");
        if trace.decoder == Decoder::Beam {
            assert_eq!(trace.result.text, beam.text);
            assert_eq!(trace.result.confidence, greedy.confidence);
        } else {
            assert_eq!(trace.result, greedy);
        }
        // マスクがあればビーム探索はしない
        let mask = [true, true, true];
        assert!(decode(&out, &classes, options(Some(&mask))).beam.is_none());
        // 幅 1 でもしない
        let narrow = DecodeOptions {
            beam_width: 1,
            ..options(None)
        };
        assert!(decode(&out, &classes, narrow).beam.is_none());
    }

    #[test]
    fn empty_outputs_decode_to_nothing() {
        let classes = classes(&["a"]);
        for out in [output(vec![], 0, 2), output(vec![], 1, 0)] {
            let trace = decode(&out, &classes, options(None));
            assert_eq!(trace.decoder, Decoder::None);
            assert_eq!(trace.result, Decoded::default());
        }
    }
}
