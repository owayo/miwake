//! 数字に挟まれた「1」と「/」の判別。モデルがどちらにも確率を割いたときだけ、行の入力で
//! 細い斜線が 1 本あるかを確かめる。文字を指定したときも、区切りかどうかは指定の前の候補で決める。

use miwake_nn::Tensor;

use super::{DecodeOptions, greedy};
use crate::classes::Classes;
use crate::profile::runs;
use crate::width::fold;

/// 画を調べる下限。「1」が約 93%、「/」が約 2.6% でも、細い斜線を「1」と読むことがある。
/// 通常の「1」で「/」の確率がごく小さければ、全クラスの比較も画像の走査も行わない。
const MIN_SLASH_PROBABILITY: f32 = 0.01;

/// 数字の間で 1 フレームだけ「1」が最大になり、その位置に斜線があるとき、「/」を選ぶ。
/// 「/」を指定から外していれば blank にする。前後の数字はそのまま別の区間として残す。
pub(super) fn resolve(
    line: &mut greedy::Greedy,
    input: &Tensor,
    data: &[f32],
    count: usize,
    classes: &Classes,
    options: DecodeOptions<'_>,
) {
    if classes.slashes.is_empty() || line.spans.len() < 3 {
        return;
    }
    let frames = data.len() / count;
    let charset = options
        .listed_from
        .map_or(options.mask, |from| from.charset);
    let mut changed = false;
    for i in (1..line.spans.len() - 1).rev() {
        let span = line.spans[i];
        if fold(span.character) != '1' || span.end != span.start + 1 {
            continue;
        }
        let left = line.spans[i - 1];
        let right = line.spans[i + 1];
        if !fold(left.character).is_ascii_digit() || !fold(right.character).is_ascii_digit() {
            continue;
        }
        let frame = &data[span.start * count..span.end * count];
        let Some(slash) = classes
            .slashes
            .iter()
            .copied()
            .filter(|&id| {
                charset.is_none_or(|m| m[id])
                    && frame[id].is_finite()
                    && frame[id] >= MIN_SLASH_PROBABILITY
            })
            .max_by(|&a, &b| frame[a].total_cmp(&frame[b]))
        else {
            continue;
        };
        let (best, value) = greedy::argmax(frame, charset);
        if classes.char(best).map(fold) != Some('1')
            || !diagonal(input, frames, left.end - 1, span.start, right.start)
        {
            continue;
        }

        let selected = if options.mask.is_none_or(|mask| mask[slash]) {
            line.spans[i].character = classes.char(slash).unwrap();
            slash
        } else {
            line.spans.remove(i);
            classes.blank()
        };
        line.confidence += (frame[selected] - value) / frames as f32;
        changed = true;
    }
    if changed {
        line.text = line.spans.iter().map(|s| s.character).collect();
    }
}

/// 隣の字との中間までを調べる。CTC の山は入力の横方向の標本の位置に対応する。
/// 明暗の境を挟んで少ない側を文字とし、各行で画の中心を取る。影や枠の混ざる上下は除く。
/// 山は字の中心とは限らず、中間の位置が隣の字にかかることがある。範囲の左右の端に接する画は、隣の字として除く。
fn diagonal(input: &Tensor, frames: usize, left: usize, at: usize, right: usize) -> bool {
    let &[1, channels, h, w] = input.shape() else {
        return false;
    };
    let x0 = (left + at) * w / (2 * frames);
    let x1 = (at + right) * w / (2 * frames);
    if channels == 0 || h < 12 || x1 <= x0 + 2 {
        return false;
    }
    let row = |y: usize| &input.data()[y * w + x0..y * w + x1];
    let band = h / 8..h - h / 8;
    let dark = band.clone().flat_map(row).filter(|&&p| p < 0.0).count();
    let light_ink = dark * 2 > band.len() * (x1 - x0);
    let mut centers = Vec::new();
    let mut widest = 0;
    for y in band {
        let pixels = row(y);
        let mut strokes = runs(0..pixels.len(), 0, |x| (pixels[x] > 0.0) == light_ink)
            .filter(|stroke| stroke.start > 0 && stroke.end < pixels.len());
        let Some(stroke) = strokes.next() else {
            continue;
        };
        if strokes.next().is_some() {
            return false;
        }
        widest = widest.max(stroke.len());
        centers.push((y, (stroke.start + stroke.end) as f32 / 2.0));
    }
    // 行の高さの 1/3 以上を占める細い画。細い斜線は傾きの小さい書体でも拾うが、上端から
    // 下端までの横移動は画の太さを超えること。頭や足だけが突き出た「1」は直線性でも除く。
    if centers.len() * 3 < h || widest * 6 > h {
        return false;
    }
    let (top, start) = centers[0];
    let (bottom, end) = centers[centers.len() - 1];
    let height = (bottom - top) as f32;
    let slope = (start - end) / height;
    bottom - top + 1 == centers.len()
        && start - end > widest as f32
        && (0.2..=1.0).contains(&slope)
        && centers
            .iter()
            .all(|&(y, x)| (x - start + (y - top) as f32 * slope).abs() <= 1.5)
}

#[cfg(test)]
mod tests {
    use miwake_core::Execution;

    use super::*;
    use crate::Charset;
    use crate::decode::{ListedFrom, decode};
    use crate::diagnostics::DecodeTrace;
    use crate::testutil::classes;

    // フレーム 1、4、7 に数字の山がある。中央の字の形と「/」の確率だけを変えて読む。
    fn read(input: Option<&Tensor>, slash: f32, allowed: Option<&str>) -> DecodeTrace {
        let classes = classes(&["2", "1", "／"]);
        let mask = allowed.map(|s| classes.character_mask(s, Charset::Full));
        let options = DecodeOptions {
            horizontal_input: input,
            mask: mask.as_deref(),
            listed_from: allowed.map(|_| ListedFrom { charset: None }),
            beam_width: 1,
            beam_threshold: 0.5,
        };
        let mut frames = [[1.0, 0.0, 0.0, 0.0]; 9];
        frames[1] = [0.0, 1.0, 0.0, 0.0];
        frames[4] = [0.01, 0.0, 0.99 - slash, slash];
        frames[7] = frames[1];
        let output = Tensor::new(vec![1, 9, 4], frames.as_flattened().to_vec()).unwrap();
        decode(&output, &classes, options, &Execution::default()).unwrap()
    }

    fn stroke(ink: f32, x: impl Fn(usize) -> usize) -> Tensor {
        let mut pixels = vec![-ink; 48 * 72];
        for y in 12..36 {
            let at = y * 72 + x(y);
            pixels[at..at + 3].fill(ink);
        }
        Tensor::new(vec![1, 1, 48, 72], pixels).unwrap()
    }

    #[test]
    fn a_supported_diagonal_is_a_separator_in_either_polarity() {
        for ink in [-1.0, 1.0] {
            let input = stroke(ink, |y| 43 - y / 2);
            for list in [None, Some("12/")] {
                let trace = read(Some(&input), 0.06, list);
                assert_eq!(trace.result.text, "2／2");
                assert_eq!(trace.spans[1].character, '／');
                assert!((trace.result.confidence - 8.06 / 9.0).abs() < 1e-6);
            }
            let trace = read(Some(&input), 0.06, Some("12"));
            assert_eq!(trace.result.text, "22");
            assert_eq!(trace.spans.len(), 2);
            assert_eq!(trace.spans[1].start, 7);
            assert!((trace.result.confidence - 8.01 / 9.0).abs() < 1e-6);
        }
    }

    #[test]
    fn a_shallow_diagonal_must_shift_by_more_than_its_thickness() {
        let thin = stroke(1.0, |y| 36 - y / 5);
        assert_eq!(read(Some(&thin), 0.02, None).result.text, "2／2");
        let mut wide = thin;
        for y in 12..36 {
            let x = y * 72 + 36 - y / 5;
            wide.data_mut()[x..x + 6].fill(1.0);
        }
        assert_eq!(read(Some(&wide), 0.35, None).result.text, "212");
    }

    #[test]
    fn the_edge_of_a_neighbor_does_not_hide_the_slash() {
        // 調べる範囲は 20〜44 列。その左端と右端に、隣の数字の画が 1〜2 画素かかる
        let mut input = stroke(1.0, |y| 43 - y / 2);
        for y in 8..40 {
            input.data_mut()[y * 72 + 14..y * 72 + 21 + y % 2].fill(1.0);
            input.data_mut()[y * 72 + 43..y * 72 + 50].fill(1.0);
        }
        assert_eq!(read(Some(&input), 0.06, None).result.text, "2／2");
        // 範囲の中に離れた画が 2 本あれば、斜線とは言えない
        for y in 12..36 {
            input.data_mut()[y * 72 + 40] = 1.0;
        }
        assert_eq!(read(Some(&input), 0.06, None).result.text, "212");
    }

    #[test]
    fn both_the_shape_and_the_model_must_support_the_slash() {
        let slash = stroke(1.0, |y| 43 - y / 2);
        let vertical = stroke(1.0, |_| 31);
        let serif = stroke(1.0, |y| if y < 16 { 37 } else { 31 });
        let reverse = stroke(1.0, |y| 20 + y / 2);
        for list in [None, Some("12"), Some("12/")] {
            for input in [None, Some(&vertical), Some(&serif), Some(&reverse)] {
                assert_eq!(read(input, 0.40, list).result.text, "212");
            }
            assert_eq!(read(Some(&slash), 0.001, list).result.text, "212");
        }
    }
}
