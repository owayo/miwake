//! CTC の復号。貪欲な復号を基本に、空の結果にはフレームを通した集計 (TLA)、確信度の低い結果には
//! ビーム探索を試す。
//!
//! モデルの出力は確率 (エンジンは、出力が確率のモデルだけを受け付ける)。貪欲な復号と TLA は、値を
//! 確率としてそのまま使う。
//!
//! 貪欲な復号が空 (空白だけ) の行は、TLA が決める。TLA は、いちばん確からしい 1 文字の文字列が
//! 空の文字列より確からしいときだけ、その文字を返す。TLA が見える文字を返さなかった行 (空白の文字を
//! 選んだ行も含む) は、文字の無い行として扱い、ビーム探索を試さない。フレームごとの最大が blank か
//! 空白だけの行に、探索で見える文字を足さない、という復号の方針による。
//!
//! この方針は、「空の文字列がいちばん確からしい」ことと同じではない。どのフレームにも blank の
//! 確率があり、どの 1 文字も空の文字列より確からしくなければ、2 文字以上の文字列も確からしくない
//! ([`tla`])。blank の確率が 0 のフレームがある行と、空白の文字がいちばん確からしい行では、2 文字
//! 以上の文字列の方が確からしいことがある。そういう行も、文字の無い行として扱う。
//!
//! ビーム探索は、旧エンジンと同じく、値を Softmax の前の値として扱い、もう一度 Softmax をかける。
//! 確率に Softmax をかけるとクラスの差が小さくなり、選んでよいクラスが多いとき (既定の日本語の
//! 文字集合など) は、ビーム探索の確信度が貪欲な復号を上回らず、結果は貪欲な復号のままになる。選んで
//! よい文字を数個に絞ったときは、上回って結果が替わることがある。確率をそのまま使うように直しても、
//! 手元の実画面では読みが良くならなかった (全部の行に使うと、貪欲な復号より誤りが増えた) ので、
//! 変えていない。

mod beam;
mod greedy;
mod tla;

use miwake_nn::Tensor;

use crate::classes::Classes;
use crate::diagnostics::{DecodeTrace, Decoded, Decoder};

/// 出力 `[1, T, C]` のフレームの数 (T)。軸が無ければ 0。
pub(crate) fn frame_count(output: &Tensor) -> usize {
    output.shape().get(1).copied().unwrap_or(0)
}

/// 出力 `[1, T, C]` のフレームの並び、T、C。T か C が 0 か、値が足りなければ `None`。
fn frames(output: &Tensor) -> Option<(&[f32], usize, usize)> {
    let t = frame_count(output);
    let c = output.shape().get(2).copied().unwrap_or(0);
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
    let empty = greedy.text.chars().all(char::is_whitespace);
    if empty {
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

    // 確信度の低い行だけ、同じ候補でビーム探索を試す。貪欲な復号が空で、集計も見える文字を
    // 返さなかった行は、文字の無い行として扱い、試さない (モジュールの説明の方針)
    if !empty && greedy.confidence < options.beam_threshold && options.beam_width > 1 {
        let beam = beam::search(data, t, c, classes, options.beam_width, mask);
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

/// `ln(exp(a) + exp(b))`。
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let max = a.max(b);
    max + ((a - max).exp() + (b - max).exp()).ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{classes, one_hot};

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
    fn japanese_excludes_unwanted_classes_before_every_decode() {
        let classes = classes(&["汉", "漢", "한"]);
        let mask = classes.mask(crate::Charset::Japanese);
        let out = output(vec![0.01, 0.48, 0.30, 0.21], 1, 4);
        assert_eq!(decode(&out, &classes, options(None)).greedy.text, "汉");
        let trace = decode(&out, &classes, options(mask));
        assert_eq!(trace.greedy.text, "漢");
        assert_eq!(trace.beam.unwrap().text, "漢");
        assert_eq!(trace.result.text, "漢");

        // blank に次ぐ支持が最も強いのはハングル。空の行の再判定にもマスクを使う。
        let out = output([0.4, 0.10, 0.22, 0.28].repeat(2), 2, 4);
        assert_eq!(decode(&out, &classes, options(None)).result.text, "한");
        let trace = decode(&out, &classes, options(mask));
        assert_eq!(trace.decoder, Decoder::Tla);
        assert_eq!(trace.result.text, "漢");
    }

    /// blank、「挑」、新字体の「戦」、その旧字体の「戰」、形の似た別の字の「載」のクラスの表と、
    /// 出力 (フレームごとに 5 つの値) を文字集合ごとに復号する関数。
    fn old_form_classes() -> Classes {
        classes(&["挑", "戦", "戰", "載"])
    }

    fn read(values: &[f32], charset: crate::Charset) -> DecodeTrace {
        let classes = old_form_classes();
        let out = output(values.to_vec(), values.len() / 5, 5);
        decode(&out, &classes, options(classes.mask(charset)))
    }

    #[test]
    fn japanese_reads_the_new_form_where_its_old_form_scores_higher() {
        // 「挑」の後のフレームで、旧字体の「戰」が新字体の「戦」を少し上回る (小さい字の「戦」の
        // 画像で起きる)。日本語の文字集合は旧字体を選ばないので、新字体が残る
        let values = [
            0.02, 0.96, 0.01, 0.01, 0.00, // 挑
            0.90, 0.04, 0.03, 0.03, 0.00, // blank
            0.04, 0.02, 0.44, 0.50, 0.00, // 戰 が 戦 より高い
        ];
        for charset in [crate::Charset::Full, crate::Charset::Jis] {
            let trace = read(&values, charset);
            assert_eq!(trace.decoder, Decoder::Greedy);
            assert_eq!(trace.result.text, "挑戰", "{charset:?}");
        }
        let japanese = read(&values, crate::Charset::Japanese);
        assert_eq!(japanese.decoder, Decoder::Greedy);
        assert_eq!(japanese.result.text, "挑戦");
        // 確信度は、選んだクラスの値の平均
        assert!((japanese.result.confidence - (0.96 + 0.90 + 0.44) / 3.0).abs() < 1e-6);
    }

    #[test]
    fn without_the_old_form_the_next_class_wins_even_when_it_is_not_the_new_form() {
        // 旧字体の次に値が大きいのが別の字なら、その字になる
        let other = [
            0.02, 0.96, 0.01, 0.01, 0.00, // 挑
            0.02, 0.00, 0.08, 0.60, 0.30, // 戰、載、戦 の順
        ];
        assert_eq!(read(&other, crate::Charset::Full).result.text, "挑戰");
        assert_eq!(read(&other, crate::Charset::Japanese).result.text, "挑載");
        // 次が blank なら、その字は欠ける
        let blank = [
            0.02, 0.96, 0.01, 0.01, 0.00, // 挑
            0.30, 0.00, 0.10, 0.60, 0.00, // 戰、blank、戦 の順
        ];
        assert_eq!(read(&blank, crate::Charset::Full).result.text, "挑戰");
        assert_eq!(read(&blank, crate::Charset::Japanese).result.text, "挑");
    }

    #[test]
    fn frames_split_between_the_two_forms_become_one_character() {
        // 1 文字のフレームが、新字体と旧字体のクラスに分かれた出力。全部のクラスを使うと、クラスが
        // 替わる所で 2 文字になる。日本語の文字集合では、同じクラスの連続なので 1 文字になる
        let split = [
            0.05, 0.00, 0.90, 0.05, 0.00, // 戦
            0.05, 0.00, 0.40, 0.55, 0.00, // 戰 が 戦 より高い
        ];
        assert_eq!(read(&split, crate::Charset::Full).result.text, "戦戰");
        assert_eq!(read(&split, crate::Charset::Japanese).result.text, "戦");
        // blank をはさむ 2 文字は、2 文字のまま
        let two = [
            0.05, 0.00, 0.90, 0.05, 0.00, // 戦
            0.90, 0.00, 0.05, 0.05, 0.00, // blank
            0.05, 0.00, 0.40, 0.55, 0.00, // 戰 が 戦 より高い
        ];
        assert_eq!(read(&two, crate::Charset::Full).result.text, "戦戰");
        assert_eq!(read(&two, crate::Charset::Japanese).result.text, "戦戦");
    }

    #[test]
    fn the_frame_votes_and_beam_search_skip_the_old_form() {
        // どのフレームでも blank が最大の行は、フレームを通した集計で決める。旧字体への支持が
        // いちばん多くても、日本語の文字集合では新字体を返す
        let votes = [0.40, 0.00, 0.28, 0.32, 0.00].repeat(2);
        let full = read(&votes, crate::Charset::Full);
        assert_eq!(
            (full.decoder, full.result.text.as_str()),
            (Decoder::Tla, "戰")
        );
        let japanese = read(&votes, crate::Charset::Japanese);
        assert_eq!(japanese.decoder, Decoder::Tla);
        assert_eq!(japanese.result.text, "戦");
        // 確信度の低い行には、同じ候補でビーム探索を試す
        let weak = [0.01, 0.20, 0.38, 0.41, 0.00];
        let full = read(&weak, crate::Charset::Full);
        assert_eq!(full.greedy.text, "戰");
        assert!(full.beam.is_some());
        let japanese = read(&weak, crate::Charset::Japanese);
        assert_eq!(japanese.greedy.text, "戦");
        let searched = japanese.beam.expect("beam search was tried");
        assert!(!searched.text.contains('戰'));
        assert!(!japanese.result.text.contains('戰'));
    }

    #[test]
    fn a_line_without_text_stays_empty() {
        // どのフレームも blank が最大で、文字への支持は小さい。集計の候補 ('b') は、空の文字列より
        // 確からしくないので、採らない
        let classes = classes(&["a", "b"]);
        let out = output([0.9, 0.04, 0.06].repeat(8), 8, 3);
        let trace = decode(&out, &classes, options(None));
        assert_eq!(trace.greedy.text, "");
        assert_eq!(trace.tla, Some(Decoded::default()));
        assert!(!trace.tla_used);
        assert_eq!(trace.decoder, Decoder::Greedy);
        // 結果は貪欲な復号のまま (確信度は、フレームごとの最大の値の平均)
        assert_eq!(trace.result, trace.greedy);
        assert_eq!(trace.result.text, "");
        assert!((trace.result.confidence - 0.9).abs() < 1e-6);
    }

    #[test]
    fn beam_search_does_not_put_text_on_a_line_the_votes_left_empty() {
        // 確率の多くは、日本語の文字集合で選ばないハングルにある。残りの中では blank が最大で、
        // 'a' の文字列 (0.1 × 0.4 × 2 + 0.1² = 0.09) は空の文字列 (0.4² = 0.16) より確からしくない
        let classes = classes(&["a", "한", "가"]);
        let mask = classes.mask(crate::Charset::Japanese);
        let out = output([0.40, 0.10, 0.25, 0.25].repeat(2), 2, 4);
        let trace = decode(&out, &classes, options(mask));
        assert_eq!(trace.greedy.text, "");
        assert!(trace.greedy.confidence < 0.5);
        assert_eq!(trace.tla, Some(Decoded::default()));
        // 選んでよいクラスが 2 つだけだと、ビーム探索は 'a' を高い確信度で出す。空の行には試さない
        assert!(trace.beam.is_none());
        assert_eq!(trace.decoder, Decoder::Greedy);
        assert_eq!(trace.result, trace.greedy);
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
        // 幅 1 ではビーム探索をしない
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
