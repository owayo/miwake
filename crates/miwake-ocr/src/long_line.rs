//! モデルが一度に受ける幅 ([`InputSpec::max_width`]) を超える行を、窓に分けて読む。
//!
//! 長い行を上限の幅まで縮めると、字が横につぶれるうえに、字を並べる CTC のフレームが足りなくなり、読みが
//! まるごと崩れる。そこで、行の入力を自然な幅のまま作り ([`crate::input::line_width`])、窓に分けてモデルを
//! 実行し、出力のフレームをつないで 1 つの出力に戻す。後の処理 (復号、空白の復元など) は、短い行と同じ。
//!
//! 隣り合う窓は [`reach`] だけ重ねて読み、使うフレームの境を、字の無い列に置く。どちらの窓も境のまわりの字を
//! 前後ごと見るので、縦書きの「二」のように字の中に空きがあっても、字を 2 度読んだり落としたりしにくい。

use std::cmp::Reverse;
use std::ops::Range;

use miwake_core::{Error, Result};
use miwake_nn::{InputSpec, Tensor};

use crate::profile::runs;
use crate::spacing::occupied_columns;

/// 行の入力 `input` を、モデルが一度に受けられるか。
pub(crate) fn fits(input: &Tensor, spec: &InputSpec) -> bool {
    input.shape().last().is_none_or(|&w| w <= spec.max_width)
}

/// 隣の窓と重ねて読む幅と、境を字の無い列へ動かせる幅。どちらも字 4 つ分ほど。
fn reach(spec: &InputSpec) -> usize {
    let multiple = spec.width_multiple;
    (4 * spec.height).min(spec.max_width / 8) / multiple * multiple
}

/// 行の入力の、列の範囲 `read` をモデルで読み、そのうち `keep` のフレームを使う。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    read: Range<usize>,
    keep: Range<usize>,
}

/// 行の入力 `input` (`[1, C, H, W]`) を分ける窓。`keep` は、行の先頭から末尾までを隙間なく覆う。
pub(crate) fn windows(input: &Tensor, spec: &InputSpec) -> Vec<Window> {
    let (height, width) = (input.shape()[2], input.shape()[3]);
    let reach = reach(spec);
    // 窓 1 つが受け持つ幅の目安。両側の境が動き、両側に重なりが付いても、モデルの上限を超えない
    let share = spec
        .max_width
        .saturating_sub(4 * reach)
        .max(spec.width_multiple);
    let count = width.div_ceil(share);
    // 正規化はグレーの値をすべてのチャネルに入れるので、最初のチャネルを見る
    let occupied = occupied_columns(&input.data()[..height * width], height, width);
    let mut cuts = vec![0];
    cuts.extend((1..count).map(|k| cut(&occupied, width * k / count, reach, spec.width_multiple)));
    cuts.push(width);
    cuts.windows(2)
        .map(|ends| Window {
            read: ends[0].saturating_sub(reach)..(ends[1] + reach).min(width),
            keep: ends[0]..ends[1],
        })
        .collect()
}

/// 窓の境。`ideal` から `reach` 以内の、最も広い空きの中央 (同じ広さなら `ideal` に近い方)。空きが無ければ
/// `ideal`。入力の幅の倍数 `multiple` にそろえる。
fn cut(occupied: &[bool], ideal: usize, reach: usize, multiple: usize) -> usize {
    let low = ideal.saturating_sub(reach).next_multiple_of(multiple);
    let high = ((ideal + reach) / multiple * multiple).max(low);
    let middle = runs(low..high.min(occupied.len()), 0, |x| !occupied[x])
        .map(|run| (run.len(), run.start + run.len() / 2))
        .max_by_key(|&(len, middle)| (len, Reverse(middle.abs_diff(ideal))))
        .map_or(ideal, |(_, middle)| middle);
    ((middle + multiple / 2) / multiple * multiple).clamp(low, high)
}

impl Window {
    /// この窓の、モデルの入力。
    pub(crate) fn slice(&self, input: &Tensor, spec: &InputSpec) -> Result<Tensor> {
        let (channels, height, width) = (input.shape()[1], input.shape()[2], input.shape()[3]);
        let inner = self.read.len();
        let outer = spec.input_width(inner);
        let mut data = vec![spec.pad_value; channels * height * outer];
        for (to, from) in data
            .chunks_exact_mut(outer)
            .zip(input.data().chunks_exact(width))
        {
            to[..inner].copy_from_slice(&from[self.read.clone()]);
        }
        Tensor::new(vec![1, channels, height, outer], data)
    }
}

/// 窓ごとの出力 `[1, T, C]` をつないだ、行の出力。
#[derive(Debug, Default)]
pub(crate) struct Joined {
    data: Vec<f32>,
    frames: usize,
    classes: usize,
}

impl Joined {
    /// 窓 `window` の入力の幅 `width` に対する出力 `output` のうち、使うフレームを足す。
    pub(crate) fn push(&mut self, window: &Window, width: usize, output: &Tensor) -> Result<()> {
        let &[1, frames, classes] = output.shape() else {
            return Err(Error::internal("a recognition output is not [1, T, C]"));
        };
        let frame = |x: usize| (x - window.read.start) * frames / width;
        let kept = frame(window.keep.start)..frame(window.keep.end);
        self.data
            .extend_from_slice(&output.data()[kept.start * classes..kept.end * classes]);
        self.frames += kept.len();
        self.classes = classes;
        Ok(())
    }

    /// つないだ出力。
    pub(crate) fn finish(self) -> Result<Tensor> {
        Tensor::new(vec![1, self.frames, self.classes], self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tiny_model;

    /// 配布しているモデルと同じ大きさ (高さ 48、幅は 8 の倍数で 2,048 まで)。
    fn spec() -> InputSpec {
        let mut spec = tiny_model().meta().recognition().unwrap().input.clone();
        (
            spec.height,
            spec.min_width,
            spec.max_width,
            spec.width_multiple,
        ) = (48, 8, 2048, 8);
        spec
    }

    /// 地が 1 で、`ink` の列の中ほどの 20 行だけが -1 の、幅 `width` の行の入力。
    fn row(width: usize, ink: impl Fn(usize) -> bool) -> Tensor {
        let channel: Vec<f32> = (0..48 * width)
            .map(|i| {
                let inked = (14..34).contains(&(i / width)) && ink(i % width);
                if inked { -1.0 } else { 1.0 }
            })
            .collect();
        Tensor::new(vec![1, 3, 48, width], channel.repeat(3)).unwrap()
    }

    #[test]
    fn windows_cover_the_line_once_and_fit_the_model() {
        let spec = spec();
        for width in (2056..=8192).step_by(8) {
            // 24 画素の字を、4 画素の空きで並べる
            let input = row(width, |x| x % 28 < 24);
            let windows = windows(&input, &spec);
            assert!(windows.len() >= 2);
            assert_eq!(windows[0].keep.start, 0);
            assert_eq!(windows.last().unwrap().keep.end, width);
            for pair in windows.windows(2) {
                assert_eq!(pair[0].keep.end, pair[1].keep.start);
                let at = pair[0].keep.end;
                assert!(at.is_multiple_of(8), "{width}: {at}");
                // 境の両側を、どちらの窓も字 4 つ分ほど先まで見る
                assert!(pair[0].read.end >= at + 192 && pair[1].read.start + 192 <= at);
            }
            for window in &windows {
                assert!(spec.accepts_width(window.read.len()), "{width}: {window:?}");
            }
        }
    }

    #[test]
    fn the_line_is_cut_at_the_widest_gap_near_the_even_share() {
        let spec = spec();
        // 幅 2,400 の行は 2 つに分ける。均等な境 1,200 の近くの、語の間の広い空き
        let words = |x: usize| x % 28 < 24 && !(1100..1140).contains(&x);
        assert_eq!(windows(&row(2400, words), &spec)[0].keep, 0..1120);
        // 空きの無い行は、均等な境で分ける
        assert_eq!(windows(&row(2400, |_| true), &spec)[0].keep, 0..1200);
    }

    #[test]
    fn joined_frames_are_those_of_the_whole_line() {
        let spec = spec();
        let width = 5000;
        // 列ごとに違う値の入力と、8 画素ごとに 1 フレームで、その列の値を返すモデル
        let input = Tensor::new(
            vec![1, 3, 48, width],
            (0..width).map(|x| x as f32).collect::<Vec<_>>().repeat(144),
        )
        .unwrap();
        let mut joined = Joined::default();
        for window in windows(&input, &spec) {
            let part = window.slice(&input, &spec).unwrap();
            let w = part.shape()[3];
            let values = part.data()[..w].iter().step_by(8).flat_map(|&v| [v, -v]);
            let output = Tensor::new(vec![1, w / 8, 2], values.collect()).unwrap();
            joined.push(&window, w, &output).unwrap();
        }
        let output = joined.finish().unwrap();
        assert_eq!(output.shape(), [1, width / 8, 2]);
        let want: Vec<f32> = (0..width)
            .step_by(8)
            .flat_map(|x| [x as f32, -(x as f32)])
            .collect();
        assert_eq!(output.data(), want);
    }
}
