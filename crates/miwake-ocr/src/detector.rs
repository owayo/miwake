//! DB の確率を元の画像上の行に戻す。認識用の画素は元の解像度のまま使う。

mod bars;
mod bridges;
mod buttons;
mod columns;
mod components;
mod crops;
mod merged;
mod order;
mod polarity;
mod punctuation;
mod tail;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use miwake_core::{Error, Image, Layout, Parallelism, Rect, Result, SampleType, parallel};
use miwake_nn::{DetectionSpec, Model, RunOptions, Symbol, Tensor, Workspace};
use miwake_ops::color::{depth, premultiply, to_layout};

use crate::diagnostics::{
    BarJoin, DetectionInfo, EndBar, EndGlyph, EndMark, LayoutInfo, LineMethod, RubySplit,
};
use crate::layout::{Candidate, Lines, Shorter, Target, orientation_of};
use crate::plane::Plane;
use crate::ruby;
use crate::{Direction, Options};

pub(crate) use crops::without_aside;

pub(crate) struct Detector {
    model: Model,
    scale: f64,
    /// 小さい画像の入力を [`ENLARGED`] 倍まで広げるか。呼ぶ側が倍率を指定したときは広げない。
    enlarges: bool,
    path: PathBuf,
    cache: DetectionCache,
}

/// 配布の検出モデルは 960 × 544 の入力で約 59 MiB を使う。認識用の領域とは別に
/// 検出器ごとに 1 つだけ残す。診断に渡した確率の地図はこの量に含まない。
const DETECTOR_KEEP_BYTES: usize = 64 << 20;

enum DetectionSlot {
    Empty,
    /// 前回と同じ入力寸法でだけ使う。初回の後は空の作業領域。
    Ready([usize; 2], Workspace),
    /// この寸法の領域は置けない。寸法が変わるまで毎回手放す。
    TooLarge([usize; 2]),
    Busy,
}

struct DetectionCache {
    slot: Mutex<DetectionSlot>,
    keep_bytes: usize,
}

impl DetectionCache {
    fn new(keep_bytes: usize) -> Self {
        Self {
            slot: Mutex::new(DetectionSlot::Empty),
            keep_bytes,
        }
    }

    fn lock(&self) -> MutexGuard<'_, DetectionSlot> {
        self.slot.lock().unwrap_or_else(|err| err.into_inner())
    }

    /// 単発の実行では従来どおりピークを抑える。続けて同じ形を読んだときだけ
    /// 領域を持ち越す。推論と古い領域の解放は、どちらも錠を放してから行う。
    fn with<T>(
        &self,
        shape: [usize; 2],
        run: impl FnOnce(Option<&mut Workspace>) -> Result<T>,
    ) -> Result<T> {
        use DetectionSlot::*;
        let mut slot = self.lock();
        if matches!(*slot, Busy) || matches!(*slot, TooLarge(s) if s == shape) {
            drop(slot);
            return run(None);
        }
        let previous = std::mem::replace(&mut *slot, Busy);
        drop(slot);
        let (result, next) = match previous {
            Ready(s, mut workspace) if s == shape => {
                // 中断した作業領域も次回に使える。上限は出力を返した後の量で判定する。
                let result = run(Some(&mut workspace));
                let next = if workspace.retained_bytes() <= self.keep_bytes {
                    Ready(s, workspace)
                } else {
                    TooLarge(s)
                };
                (result, next)
            }
            stale => {
                drop(stale);
                let result = run(None);
                let next = if result.is_ok() {
                    Ready(shape, Workspace::new())
                } else {
                    Empty
                };
                (result, next)
            }
        };
        *self.lock() = next;
        result
    }

    #[cfg(test)]
    fn bytes(&self) -> (usize, u64) {
        match &*self.lock() {
            DetectionSlot::Ready(_, ws) => (ws.retained_bytes(), ws.allocated_bytes()),
            _ => (0, 0),
        }
    }
}

// 解像度の低い単文字と、認識高に近い切り出し済みの行には、ページ用の DB を掛けない。
pub(crate) fn is_page(image: &Image) -> bool {
    image.width().min(image.height()) > 64 && image.width().max(image.height()) > 96
}

pub(crate) fn check_scale(scale: f64) -> Result<()> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::invalid("detector scale must be positive and finite"));
    }
    Ok(())
}

impl Detector {
    pub(crate) fn open(path: &Path, scale: f64) -> Result<Self> {
        check_scale(scale)?;
        let model = Model::open(path)
            .and_then(|model| match model.meta().detection() {
                Some(_) => Ok(model),
                None => Err(Error::unsupported("expected a DB text detection model")),
            })
            .map_err(|e| e.with_context(path.display().to_string()))?;
        Ok(Self {
            model,
            scale,
            enlarges: false,
            path: path.to_owned(),
            cache: DetectionCache::new(DETECTOR_KEEP_BYTES),
        })
    }

    /// 小さい画像の入力を広げるかを決める ([`enlarged`])。
    pub(crate) fn enlarging(mut self, enlarges: bool) -> Self {
        self.enlarges = enlarges;
        self
    }

    /// 検出モデルを読んだファイル。
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// 指定した入力の倍率 (画像ごとに、モデルの入力の上限に収める前の値)。
    pub(crate) fn scale(&self) -> f64 {
        self.scale
    }

    /// 検出モデル。
    pub(crate) fn model(&self) -> &Model {
        &self.model
    }

    /// ページの行を検出する。`gray` と `binary` は、ページのグレー (暗い背景の反転の後) と二値の画像。
    pub(crate) fn detect(
        &self,
        image: &Image,
        gray: &Plane,
        binary: &Plane,
        options: &Options,
        record: bool,
    ) -> Result<(Lines, f64, Option<DetectionInfo>)> {
        let spec = self.model.meta().detection().expect("checked when opening");
        let scale = if self.enlarges {
            enlarged(self.scale, image.width(), image.height(), spec)
        } else {
            self.scale
        };
        let scale = effective_scale(scale, image.width(), image.height(), spec);
        let width = dimension(image.width(), scale, &spec.width);
        let height = dimension(image.height(), scale, &spec.height);
        let bgr = bgr_on_white(image)?;
        let (found, info) = self.respond(&bgr, [height, width], options, |map| {
            let found = regions(map.data(), width, height, image.width(), image.height())?;
            if !record {
                return Ok(((found, None), Some(map)));
            }
            let scored = |regions: &[Region]| regions.iter().map(|r| (r.rect, r.score)).collect();
            let info = DetectionInfo {
                width,
                height,
                probabilities: map.into_parts().1,
                regions: scored(&found.strong),
                weak: scored(&found.weak),
            };
            Ok(((found, Some(info)), None))
        })?;
        let bounds = buttons::complete(&bgr, &found);
        // 色のチャネルが無い画像では、色を見ない
        let colors = image.format().layout.rgb_indices().map(|_| &bgr);
        let lines = arrange(
            &bounds,
            &found.weak,
            gray,
            colors,
            binary,
            options.ruby_separation,
        );
        Ok((lines, scale, info))
    }

    /// 画像 `bgr` を `[height, width]` の入力にして検出モデルを動かし、確率の地図 (行優先) を `read` に渡す。
    /// `read` が読み終えた地図を返せば、その領域を次の検出に回す (診断に渡した地図は返さない)。
    fn respond<T>(
        &self,
        bgr: &Image,
        [height, width]: [usize; 2],
        options: &Options,
        read: impl FnOnce(Tensor) -> Result<(T, Option<Tensor>)>,
    ) -> Result<T> {
        let input = detector_input(bgr, width, height, options.execution.parallelism)?;
        let run = RunOptions {
            execution: options.execution.clone(),
            ..RunOptions::default()
        };
        self.cache.with([height, width], |mut workspace| {
            // run_with でも領域の合計がモデルの実行上限を超えれば、miwake-nn が
            // run と同じ割り当てに切り替える。検出器の待機上限とは別に検査される。
            let map = match workspace.as_deref_mut() {
                Some(ws) => self.model.run_with(&input, &run, ws),
                None => self.model.run(&input, &run),
            }?;
            drop(input);
            if map.shape() != [1, 1, height, width] {
                return Err(Error::unsupported(
                    "detector output must be a page-sized probability map",
                ));
            }
            let (result, map) = read(map)?;
            if let (Some(ws), Some(map)) = (workspace, map) {
                ws.recycle(map);
            }
            Ok(result)
        })
    }
}

/// 倍率の指定が無いときに、小さい画像の入力を広げる倍率。
///
/// 検出モデルは高さ 20 画素ほどの字を落とすことがある。画面の一部を切り出した画像では、1.5 倍にすると
/// 見落としも読み違いも減った。2 倍では、飾りを字と見るほうが増えた。
const ENLARGED: f64 = 1.5;
/// 広げた後の入力の画素の数の上限。1,280 × 720 の画面を等倍で検出するときの入力と同じで、画面の一部の
/// 検出が、画面の全体の検出より重くならない。
const ENLARGED_PIXELS: usize = 1280 * 704;

/// 呼ぶ側の指定が無い倍率 `scale` を、小さい画像では [`ENLARGED`] に上げた倍率。組の設定が等倍でなければ、
/// その組の倍率を使う。
fn enlarged(scale: f64, width: u32, height: u32, spec: &DetectionSpec) -> f64 {
    let input = |size, axis| dimension(size, ENLARGED, axis);
    let fits = effective_scale(ENLARGED, width, height, spec) == ENLARGED
        && input(width, &spec.width) * input(height, &spec.height) <= ENLARGED_PIXELS;
    if scale == 1.0 && fits {
        ENLARGED
    } else {
        scale
    }
}

fn effective_scale(scale: f64, width: u32, height: u32, spec: &DetectionSpec) -> f64 {
    scale
        .min(spec.width.max as f64 / f64::from(width))
        .min(spec.height.max as f64 / f64::from(height))
}

fn dimension(size: u32, scale: f64, axis: &Symbol) -> usize {
    let step = axis.multiple_of;
    let units = (f64::from(size) * scale / step as f64).round_ties_even() as usize;
    units.clamp(axis.min.div_ceil(step), axis.max / step) * step
}

/// 画像を、8 bit の BGR にする。アルファがあれば、白い背景に合成する。
fn bgr_on_white(image: &Image) -> Result<Image> {
    let bytes = depth(image, SampleType::U8)?;
    match bytes.layout() {
        Layout::Rgba => color_on_white::<2, 0>(&bytes),
        Layout::Bgra => color_on_white::<0, 2>(&bytes),
        Layout::GrayA => {
            let bgra = premultiply(&to_layout(&bytes, Layout::Bgra)?)?;
            Image::from_fn_u8(bytes.width(), bytes.height(), Layout::Bgr, |x, y, c| {
                let pixel = &bgra.row(y)[4 * x as usize..];
                pixel[c].saturating_add(255 - pixel[3])
            })
        }
        _ => to_layout(&bytes, Layout::Bgr),
    }
}

/// RGBA または BGRA の行から、白に合成した BGR を直接書く。B と R は入力のチャネル番号。
fn color_on_white<const B: usize, const R: usize>(image: &Image) -> Result<Image> {
    use miwake_core::{ImageBuf, PixelFormat};

    let format = PixelFormat::new(SampleType::U8, Layout::Bgr);
    let mut out = ImageBuf::new(image.width(), image.height(), format)?;
    let premultiplied = image.format().premultiplied;
    for y in 0..image.height() {
        let src = image.row(y).as_chunks::<4>().0;
        let dst = out.row_mut(y).as_chunks_mut::<3>().0;
        for (p, pixel) in src.iter().zip(dst) {
            let a = p[3];
            let blend = |v: u8| {
                // premultiply と同じく積を最近接に丸める。最大でも 255 × 255 + 127。
                let color = if premultiplied {
                    v
                } else {
                    ((u16::from(v) * u16::from(a) + 127) / 255) as u8
                };
                color.saturating_add(255 - a)
            };
            *pixel = [blend(p[B]), blend(p[1]), blend(p[R])];
        }
    }
    Ok(out.into_image())
}

/// 検出モデルの入力の正規化の、チャネル (B、G、R の順) ごとの平均と標準偏差。
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DEVIATION: [f32; 3] = [0.229, 0.224, 0.225];

/// 8 bit の BGR の画像 `bgr` ([`bgr_on_white`]) を、検出モデルの入力の大きさにする。
///
/// 出力の画素の中心を入力に写し、まわりの 2 × 2 の画素を、横、縦の順に線形に補間する。補間した値を
/// 整数に丸めて ([`nearest`])、`(値 / 255 - 平均) / 標準偏差` で正規化する。写した位置と補間の係数は
/// `f64` で求め、係数を `f32` に直してから、画素の補間と正規化を `f32` で計算する。
///
/// 丸めた値は 0〜255 の整数なので、正規化の結果は、チャネルごとに 256 個の表から引く。表は同じ式で
/// 作るので、サンプルごとに計算したときと同じビット列になる (サンプルごとの除算が要らない)。出力の
/// 行 (チャネルごとの 1 行) の計算は互いに独立で、`parallelism` が `Auto` なら並列にする。結果は
/// 並列かどうかによらない。
fn detector_input(
    bgr: &Image,
    width: usize,
    height: usize,
    parallelism: Parallelism,
) -> Result<Tensor> {
    let axis = |src: u32, dst: usize| {
        (0..dst)
            .map(|i| {
                let p = ((i as f64 + 0.5) * f64::from(src) / dst as f64 - 0.5)
                    .clamp(0.0, f64::from(src - 1));
                let lo = p as usize;
                (lo, (lo + 1).min(src as usize - 1), (p - lo as f64) as f32)
            })
            .collect::<Vec<_>>()
    };
    let xs = axis(bgr.width(), width);
    let ys = axis(bgr.height(), height);
    let normalized: [[f32; 256]; 3] = std::array::from_fn(|c| {
        std::array::from_fn(|value| (value as f32 / 255.0 - MEAN[c]) / DEVIATION[c])
    });
    // 横が等倍 (出力の列 x が入力の列 x にちょうど重なる) なら、横の補間は入力の値そのものになる
    // (`1.0 * v + 0.0 * w` は、0 以上の `v` と同じビット列)。入力の幅が、検出モデルの入力の幅に
    // そのまま使える画面 (幅 1,280 や 960) は、ここを通る
    let same_columns = xs
        .iter()
        .enumerate()
        .all(|(x, &(x0, _, fx))| x0 == x && fx == 0.0);
    let mut data = vec![0.0; width * height * 3];
    if !data.is_empty() {
        // 出力は [チャネル, 行, 列] の順。先頭から幅ごとに切ると、切れ端は、チャネル c の y 行目
        parallel::for_each_chunk_mut(parallelism, &mut data, width, |row, out| {
            let (c, y) = (row / height, row % height);
            let (y0, y1, fy) = ys[y];
            let (above, below) = (bgr.row(y0 as u32), bgr.row(y1 as u32));
            let table = &normalized[c];
            if same_columns {
                let pixels = above
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(below.as_chunks::<3>().0);
                for (o, (a, b)) in out.iter_mut().zip(pixels) {
                    let value = (1.0 - fy) * f32::from(a[c]) + fy * f32::from(b[c]);
                    *o = table[nearest(value)];
                }
                return;
            }
            for (o, &(x0, x1, fx)) in out.iter_mut().zip(&xs) {
                let across = |s: &[u8]| {
                    (1.0 - fx) * f32::from(s[3 * x0 + c]) + fx * f32::from(s[3 * x1 + c])
                };
                let value = (1.0 - fy) * across(above) + fy * across(below);
                *o = table[nearest(value)];
            }
        });
    }
    Tensor::new(vec![1, 3, height, width], data)
}

/// 補間した画素の値 (0 以上、255.5 未満) を、いちばん近い整数に丸める。ちょうど中間の値は切り上げる
/// (`f32::round` と同じ結果)。
///
/// x86_64 の既定 (SSE4.1 なし) では、`f32::round` は C ランタイムの関数の呼び出しになる。ここでは、
/// 切り捨てた値との差を 0.5 と比べる。値は 0 以上なので、整数への変換は切り捨てで、差は誤差なしで
/// 求まる (`(value + 0.5) as u8` は、0.49999997 のような値で `round` と違う結果になる)。
///
/// 補間は 0〜255 の値の重み付きの平均 (重みは 0 以上で、和は 1) なので、丸め誤差を入れても 255.5 に
/// 届かない。
#[inline]
fn nearest(value: f32) -> usize {
    let floor = value as u32;
    let up = value - floor as f32 >= 0.5;
    debug_assert!(value >= 0.0 && floor + u32::from(up) <= 255);
    (floor + u32::from(up)).min(255) as usize
}

/// 確率の地図の成分から作った枠。
#[derive(Clone, Copy, Debug, PartialEq)]
struct Region {
    /// 成分の外接矩形を広げた枠 (ページの座標)。
    rect: Rect,
    /// 広げる前の、成分の外接矩形 (ページの座標)。
    core: Rect,
    /// 成分の外接矩形の中の、確率の平均 (採点)。
    score: f32,
}

/// 確率の地図の成分の枠。
#[derive(Clone, Debug, Default, PartialEq)]
struct Regions {
    /// 採点を通った成分 (見つけた順)。行の枠になる。
    strong: Vec<Region>,
    /// 採点で落ちた成分 (見つけた順)。横棒の先の字 ([`bridges::join`]) や
    /// ボタンの中の字の並び ([`buttons::complete`]) を確かめるときに使う。
    weak: Vec<Region>,
}

/// 採点を通った成分と、採点で落ちた成分の、それぞれの数の上限。
const REGION_LIMIT: usize = 3000;

/// 水平・垂直の行を想定し、確率の成分を軸に平行な矩形として広げる。
///
/// 成分は、確率が 0.20 を超える画素の、8 近傍のつながり。外接矩形の短い辺が 4 に満たない成分は
/// 捨てる。外接矩形の中の確率の平均が 0.45 以上の成分 (採点を通った成分) が、行の枠になる。届かない
/// 成分は、同じ広げ方の矩形と一緒に、別に返す。採点を通った成分が上限 ([`REGION_LIMIT`]) に
/// 達したら、そこで止める (それより後の成分は、どちらにも入らない)。
fn regions(map: &[f32], width: usize, height: usize, page_w: u32, page_h: u32) -> Result<Regions> {
    let bounds = components::bounds(map, width, height)?;
    Ok(score_regions(map, width, height, page_w, page_h, bounds))
}

/// 短辺が 4 以上の外接矩形を、成分が見つかった順に採点する。
fn score_regions(
    map: &[f32],
    width: usize,
    height: usize,
    page_w: u32,
    page_h: u32,
    bounds: impl Iterator<Item = Rect>,
) -> Regions {
    let axis = |p: f64, input: usize, page: u32| {
        (p * f64::from(page) / input as f64)
            .round()
            .clamp(0.0, f64::from(page)) as u32
    };
    let mut found = Regions::default();
    for r in bounds {
        let total: f64 = (r.y as usize..r.bottom() as usize)
            .map(|y| {
                map[y * width + r.x as usize..y * width + r.right() as usize]
                    .iter()
                    .map(|&p| f64::from(p))
                    .sum::<f64>()
            })
            .sum();
        let score = (total / r.area() as f64) as f32;
        // 輪郭の端は端の画素の中心どうし。右・下端を半開区間の端と混同しない。
        let (w, h) = (f64::from(r.width - 1), f64::from(r.height - 1));
        let pad = 1.4 * w * h / (2.0 * (w + h));
        let x = axis(f64::from(r.x) - pad, width, page_w);
        let right = axis(f64::from(r.x) + w + pad, width, page_w);
        let y = axis(f64::from(r.y) - pad, height, page_h);
        let bottom = axis(f64::from(r.y) + h + pad, height, page_h);
        if right - x > 3 && bottom - y > 3 {
            let (left, top) = (
                axis(f64::from(r.x), width, page_w),
                axis(f64::from(r.y), height, page_h),
            );
            let core = Rect::new(
                left,
                top,
                (axis(f64::from(r.x) + w, width, page_w) - left).max(1),
                (axis(f64::from(r.y) + h, height, page_h) - top).max(1),
            );
            let region = Region {
                rect: Rect::new(x, y, right - x, bottom - y),
                core,
                score,
            };
            if score < 0.45 {
                if found.weak.len() < REGION_LIMIT {
                    found.weak.push(region);
                }
                continue;
            }
            found.strong.push(region);
            if found.strong.len() == REGION_LIMIT {
                break;
            }
        }
    }
    found
}

/// 本文の枠 `rect` から、ルビのインク `ruby` がかかる端を切り落とす。`own` は本文のインクの範囲。
///
/// 切るのは、ルビが本文のインクの外にある側だけ (横書きは上下、縦書きは左右)。本文のインクは残る。
fn without_ruby(
    mut rect: Rect,
    own: Rect,
    direction: Direction,
    ruby: impl Iterator<Item = Rect>,
) -> Rect {
    if own.is_empty() {
        return rect;
    }
    for r in ruby {
        if rect.intersection(&r).is_none() {
            continue;
        }
        // 重なるので、ルビの終わりは枠の始まりより後、ルビの始まりは枠の終わりより前にある
        match direction {
            Direction::Horizontal if r.bottom() <= u64::from(own.y) => {
                let top = r.bottom() as u32;
                rect.height -= top - rect.y;
                rect.y = top;
            }
            Direction::Horizontal if u64::from(r.y) >= own.bottom() => rect.height = r.y - rect.y,
            Direction::Vertical if u64::from(r.x) >= own.right() => rect.width = r.x - rect.x,
            Direction::Vertical if r.right() <= u64::from(own.x) => {
                let left = r.right() as u32;
                rect.width -= left - rect.x;
                rect.x = left;
            }
            _ => {}
        }
    }
    rect
}

/// 検出の枠 `bounds` を、読む順の行にする。`gray` と `binary` は、ページのグレーと二値の画像。
/// `colors` は、検出モデルに渡すのと同じ 8 bit の BGR の画像 ([`bgr_on_white`]。色の無いページは
/// `None`)。
///
/// 縦に並んだ 1 字の枠 (と、それに続く同じ列の縦長の枠) は、先に 1 つの縦の列の枠にまとめ
/// ([`columns::gather`])、以下は、まとめた後の枠で行を組む。診断の [`LayoutInfo::detected`] には、
/// まとめる前の検出の枠を残す。
///
/// 行自身のインクは、枠ごとの極性で測る ([`polarity`])。ページと明暗が逆の面にある行の枠は、枠の中の
/// 明暗で分け直したインクで測り、ルビの親子は、同じ見方で測った枠の間でだけ決める。分け直したインクで
/// 測った枠の組は、2 つの行の間に区切る画 (罫線、点線、下線) があれば、親子にしない。
///
/// 親が決まったルビの枠は行から外し、本文の枠からそのインクのかかる端を切る。検出が本文と同じ枠に
/// まとめたルビ (枠の中のルビの側の帯。[`ruby::measure`]) も、ルビの字を取り出せて、親がその枠の
/// 本文だけに決まり、切ってもどこにも返らない画を落とさなければ、本文の枠から切り、ルビの字の
/// インクの矩形をその行のルビにする ([`merged::cut`])。縦書きの列の枠は、ルビを切った後の枠から、
/// 行末の小さい字 (句読点) まで延ばす ([`tail::find`])。新しく列の枠に入る範囲に、ほかの枠 (延ばした
/// 後の枠を含む) が重なる列は、延ばさない。ただし、重なる枠が、行末の字だけを囲む枠 1 つのときは
/// 延ばし、その枠の行は、行のまま残して、列と組にする ([`EndMark`]。外すかは読みで決める)。延ばした
/// 列の候補には、延ばす前の枠 (ルビを切った後、延ばす前。[`Candidate::unextended`]) を付ける。
///
/// 横書きの行の枠は、行の端の横棒 (「一」「ー」) まで延ばす ([`bars::Ends`])。ルビの枠、縦書きの行、
/// 列と組にした行末の字だけを囲む枠は、延ばさない。棒や、延ばした枠が新しく囲む範囲が、ほかの
/// 行の枠に重なる側も、延ばさない (先頭と行末は、別々に決める)。ただし、重なる枠が、その棒だけを
/// 囲む枠 1 つのときは延ばし、その枠の行は、行のまま残して、延ばした行と組にする ([`EndBar`]。
/// 外すかは読みで決める)。両端で、同じ 1 つの枠がその枠に当たるとき (短い行の全体に重なる枠) は、
/// どちらの棒の枠でもないので、どちらの側も延ばさない。延ばした行の候補にも、延ばす前の枠を付ける。
///
/// 横書きの行の枠が、語の中の横棒で終わり (棒は枠の中)、その先の 1 字が、別の枠か、採点で落ちた
/// 成分になっているときは、行を、その字まで延ばす ([`bridges::glyphs`])。延ばした行の候補にも、
/// 延ばす前の枠を付ける (延ばした先が仮名かは、読みで確かめる)。字が別の枠にあるときは、その枠の
/// 行を、行のまま残して、延ばした行と組にする ([`EndGlyph`]。外すかは読みで決める)。ルビの枠、
/// 縦書きの行、行末の句読点の枠、ここまでに延ばした枠、棒の枠の組に入った枠は、延ばさず、字の
/// 枠にもしない。
///
/// 語の中の横棒の所で切れた横書きの行の枠は、列にまとめた後、向きとルビを決める前に、1 つの枠に
/// まとめる ([`bridges::join`]。`weak` は、採点で落ちた成分)。以下は、まとめた後の枠で行を組む。
/// まとめた枠の組は、診断の [`LayoutInfo::joined`] に残す。
fn arrange(
    bounds: &[Rect],
    weak: &[Region],
    gray: &Plane,
    colors: Option<&Image>,
    binary: &Plane,
    include_ruby: bool,
) -> Lines {
    // 縦に並んだ 1 字の枠を、列の枠にまとめる。以下の `bounds` は、まとめた後の枠。まとめた列は、
    // 枠の並びから測った字送りを持つ (行末の延長で、升目の周期の候補にする)
    let detected = bounds;
    let groups = columns::gather(detected, binary);
    let gathered: Vec<_> = groups
        .iter()
        .map(|group| columns::frame(detected, &group.members))
        .collect();
    // 横棒をはさんで切れた横書きの行の枠を、1 つの枠にまとめる。以下の `bounds` は、まとめた後の枠
    let bridgeable = bridgeable(&gathered, &groups, weak, binary);
    let joined = bridges::join(gray, &gathered, &bridgeable, weak);
    let pitches: Vec<_> = joined
        .sources
        .iter()
        .map(|sources| match sources[..] {
            [i] => groups[i].pitch,
            _ => None,
        })
        .collect();
    let bar_joins: Vec<_> = joined
        .frames
        .iter()
        .zip(&joined.sources)
        .filter(|&(&frame, sources)| sources.len() > 1 || frame != gathered[sources[0]])
        .map(|(&frame, sources)| BarJoin {
            frame,
            parts: sources.iter().map(|&i| gathered[i]).collect(),
        })
        .collect();
    let bounds = joined.frames.as_slice();
    let dirs = order::directions(bounds);
    // 認識用には広げた枠を使うが、その余白は隣のルビや本文に重なる。枠ごとに、その行自身の
    // インクの範囲を取り出して、古典検出と同じ親子判定をする。インクは、枠ごとの極性で見る
    // ([`polarity`])。ページと明暗が逆の面にある行の枠は、枠の中の明暗で分け直したインクで測る
    let n = bounds.len();
    let mut inks = polarity::Inks::new(gray, binary, bounds, &dirs);
    let measure =
        |inks: &polarity::Inks, k: usize| ruby::measure(inks.plane(binary, k), bounds[k], dirs[k]);
    let mut measured: Vec<_> = (0..n).map(|k| measure(&inks, k)).collect();
    let mut ink: Vec<_> = measured.iter().map(|m| m.own).collect();
    let together = |inks: &polarity::Inks, ink: &[Rect], i: usize, j: usize| {
        inks.together(gray, bounds, ink, &dirs, i, j)
    };
    let mut owners = ruby::parents_among(&ink, |i| dirs[i], |i, j| together(&inks, &ink, i, j));
    // 親の候補の極性を借りた枠は、その親に付くときだけ、借りたインクで測る。付かない枠は、ページの
    // 二値の画像で測り直す (戻すたびに 1 つ以上減るので、止まる)
    loop {
        let strays: Vec<usize> = (0..n)
            .filter(|&k| inks.lender(k).is_some_and(|p| owners[k] != Some(p)))
            .collect();
        if strays.is_empty() {
            break;
        }
        for k in strays {
            inks.revert(k);
            measured[k] = measure(&inks, k);
            ink[k] = measured[k].own;
        }
        owners = ruby::parents_among(&ink, |i| dirs[i], |i, j| together(&inks, &ink, i, j));
    }
    let planes: Vec<&Plane> = (0..n).map(|k| inks.plane(binary, k)).collect();
    let merged::Cut { mut rects, rubies } =
        merged::cut(bounds, &dirs, &measured, &owners, gray, colors, &planes);
    let mut annotations = vec![Vec::new(); bounds.len()];
    for (i, owner) in owners.iter().enumerate() {
        if let Some(parent) = *owner {
            annotations[parent].push(bounds[i]);
        }
    }
    for (i, piece) in rubies.iter().enumerate() {
        annotations[i].extend(*piece);
    }
    // 縦書きの列の行末。形が縦長の枠だけを見る (近くの枠から向きを借りた短い枠は、列の根拠が弱い)。
    // ルビの枠は列ではない
    let tails: Vec<_> = (0..bounds.len())
        .map(|i| {
            let column =
                owners[i].is_none() && order::anchor(bounds[i]) == Some(Direction::Vertical);
            column
                .then(|| tail::find(gray, colors, rects[i], pitches[i]))
                .flatten()
        })
        .collect();
    // 列を延ばすのは、新しく枠に入る範囲に、ほかの枠が重ならないときと、重なる枠が行末の字だけを
    // 囲む枠 1 つのとき。ほかの枠は、検出の枠と、列なら延ばした後の枠の、どちらも見る (延ばすと、
    // 重なりの画素が 2 つの枠に入る)。枠の中身を見るのは、重なる枠が 1 つのときだけ
    // 行末の字だけを囲む枠は、ルビの枠 (親子とも。帯から取り出したルビを持つ枠も親) でも、延長を
    // 持つ枠でもなく、ほかの列の延長にも重ならない枠 (同じ枠を 2 つの組に入れない) で、行末の字を
    // 含む (輪郭で句読点を判別できる場合は過半を囲む) ことと、中の地でない画素が、どれも延ばした列の枠の中の、行末の字とそのにじみにあるもの
    // ([`tail::Tail::holds_only_the_mark`])。
    // その枠の行は、候補に残して列と組にする。列を延ばした読みで確かめて、外すかを決める
    // ([`crate::Engine::recognize`])
    // 延ばした列には、延ばす前の枠も残す。延ばした先が句読点かは、画素からは決まらないので、
    // 両方の枠を読んで確かめる
    let mut shorter = vec![None; bounds.len()];
    let mut pairs = Vec::new();
    for (i, tail) in tails.iter().enumerate() {
        let Some(tail) = tail else { continue };
        let reaches = |j: usize| {
            let longer = tails[j].as_ref().map(|other| other.frame);
            let mut frames = [Some(bounds[j]), longer].into_iter().flatten();
            frames.any(|r| tail.reaches(r))
        };
        let holds_the_mark = |j: usize| {
            // ルビを持つ行を、句読点の枠として外さない
            let ruby = owners[j].is_some() || owners.contains(&Some(j)) || rubies[j].is_some();
            let shared = (0..bounds.len())
                .filter(|&k| k != i)
                .any(|k| tails[k].as_ref().is_some_and(|t| t.reaches(bounds[j])));
            !ruby
                && tails[j].is_none()
                && !shared
                && tail.holds_only_the_mark(gray, colors, rects[j])
        };
        let reached: Vec<_> = (0..bounds.len())
            .filter(|&j| j != i && reaches(j))
            .collect();
        let mark = match reached[..] {
            [] => None,
            [j] if holds_the_mark(j) => {
                let ink = tail.mark();
                let reading = punctuation::reading(gray, bounds[i], ink);
                // 検出の枠が句読点の縁を切ることがある。輪郭が読み取れ、枠がその過半を
                // 囲む場合も、ほかのインクが枠に入っていなければ同じ字の枠。
                let most = rects[j]
                    .intersection(&ink)
                    .is_some_and(|r| r.area() > ink.area() / 2);
                if !(rects[j].contains(&ink) || most && reading.is_some()) {
                    continue;
                }
                Some((j, reading))
            }
            _ => continue,
        };
        let cut = u64::from(tail.mark().y) < rects[i].bottom();
        shorter[i] = Some((rects[i], Target::EndMark { cut }));
        rects[i] = tail.frame;
        pairs.extend(mark.map(|(j, reading)| (i, j, tail.mark(), reading)));
    }
    // 横書きの行の端の横棒 (「一」「ー」)。検出が行の枠に入れなかった棒まで、枠を延ばす
    // ([`bars::find`])。ルビの枠と、縦書きの行は延ばさない。列と組にした、行末の句読点だけを囲む
    // 枠も延ばさない (その枠を単独で読んだ文字列で、列にまとめるかを決める)。棒や、新しく囲む
    // 範囲が、ほかの行の枠 (検出の枠と、ここまでに延ばした枠) に重なる側も延ばさない (先に延ばした
    // 行が棒を取る)。延ばした行にも、延ばす前の枠を残す。延ばした先が横棒の字かは、両方の枠を
    // 読んで確かめる
    //
    // 重なる枠が、その棒だけを囲む枠 1 つのときは延ばし、その枠の行を、延ばした行と組にする。棒の
    // 枠は、横書きの行で、ルビの枠 (親子とも)、行末の句読点の枠、延ばした枠、ほかの行と組にした
    // 枠のどれでもないこと
    // 延ばした行、棒の枠、棒が行末の側か
    let mut bar_pairs: Vec<(usize, usize, bool)> = Vec::new();
    for i in 0..bounds.len() {
        let end_mark = |j: usize| pairs.iter().any(|&(_, mark, ..)| mark == j);
        if dirs[i] != Direction::Horizontal
            || owners[i].is_some()
            || shorter[i].is_some()
            || end_mark(i)
            || bar_pairs.iter().any(|&(_, bar, _)| bar == i)
        {
            continue;
        }
        let Some(ends) = bars::Ends::find(gray, rects[i]) else {
            continue;
        };
        // 矩形に重なる、ほかの行の枠 (検出の枠と、ここまでに延ばした枠)
        let over = |r: Rect| -> Vec<usize> {
            (0..bounds.len())
                .filter(|&j| {
                    j != i
                        && [bounds[j], rects[j]]
                            .iter()
                            .any(|other| other.intersection(&r).is_some())
                })
                .collect()
        };
        let lone_bar = |j: usize| {
            let ruby = owners[j].is_some() || owners.contains(&Some(j)) || rubies[j].is_some();
            let paired = bar_pairs
                .iter()
                .any(|&(line, bar, _)| line == j || bar == j);
            dirs[j] == Direction::Horizontal
                && !ruby
                && shorter[j].is_none()
                && !end_mark(j)
                && !paired
        };
        // 延ばせる側と、その棒だけを囲む枠
        let free = |end: &Option<bars::End>| {
            let end = end.as_ref()?;
            let mut blocking = over(end.added);
            blocking.extend(end.held.into_iter().flat_map(&over));
            blocking.sort_unstable();
            blocking.dedup();
            match blocking[..] {
                [] => Some(None),
                [j] if lone_bar(j) && ends.holds_only(end, rects[j]) => Some(Some(j)),
                _ => None,
            }
        };
        let (mut leading, mut trailing) = (free(&ends.leading), free(&ends.trailing));
        // 両端の棒を、同じ枠 1 つが囲むとき (字が 1 つだけの短い行で、棒の隣の字の縁が、両側から
        // 行の字の全体にかかる)。その枠は、行の全体に重なる別の枠で、どちらの棒の枠でもないので、
        // どちらの側も延ばさない
        if matches!((leading, trailing), (Some(Some(a)), Some(Some(b))) if a == b) {
            (leading, trailing) = (None, None);
        }
        if let Some(stretch) = ends.stretch(leading.is_some(), trailing.is_some()) {
            shorter[i] = Some((rects[i], Target::Bars(stretch.ends)));
            rects[i] = stretch.frame;
            let pairs = [(leading, false), (trailing, true)];
            let pairs = pairs
                .into_iter()
                .filter_map(|(bar, trailing)| Some((i, bar??, trailing)));
            bar_pairs.extend(pairs);
        }
    }
    // 行の端の横棒 (枠の中) の隣の字 1 つ。検出が、語の中の棒の所で枠を切り、その先の 1 字を、
    // 別の枠か、採点で落ちた成分にしたもの ([`bridges::glyphs`])。行を、その字まで延ばし、延ばす
    // 前の枠を残す。延ばした先が仮名かは、両方の枠を読んで確かめる。字が別の枠にあるときは、
    // その枠の行を、延ばした行と組にする。行も、字の枠も、横書きで、ルビの枠 (親子とも)、行末の
    // 句読点の枠、ここまでに延ばした枠、棒の枠の組に入った枠の、どれでもないこと
    let plain: Vec<bool> = (0..bounds.len())
        .map(|i| {
            let ruby = owners[i].is_some() || owners.contains(&Some(i)) || rubies[i].is_some();
            let paired = pairs.iter().any(|&(_, mark, ..)| mark == i)
                || bar_pairs.iter().any(|&(_, bar, _)| bar == i);
            dirs[i] == Direction::Horizontal && !ruby && shorter[i].is_none() && !paired
        })
        .collect();
    // 延ばした行と、字の枠
    let mut glyph_pairs: Vec<(usize, usize)> = Vec::new();
    if plain.contains(&true) {
        let near = bridges::neighbored(&rects, weak);
        let eligible: Vec<bool> = plain.iter().zip(&near).map(|(&a, &b)| a && b).collect();
        for beside in bridges::glyphs(gray, &rects, &eligible, weak) {
            let target = Target::Glyph {
                trailing: beside.trailing,
            };
            shorter[beside.line] = Some((rects[beside.line], target));
            rects[beside.line] = beside.frame;
            glyph_pairs.extend(beside.glyph.map(|glyph| (beside.line, glyph)));
        }
    }
    // 読む順は、検出の枠で決める (延ばした枠で、列の並びの判定を変えない)
    let order = order::reading_order(bounds, &dirs, &owners);
    let mut position = vec![None; bounds.len()];
    for (k, &i) in order.iter().enumerate() {
        position[i] = Some(k);
    }
    // 組の列と句読点の行は、どちらもルビではないので、読む順に入っている
    let mut end_marks: Vec<_> = pairs
        .iter()
        .filter_map(|&(i, j, ink, reading)| {
            Some(EndMark {
                column: position[i]?,
                mark: position[j]?,
                ink,
                reading,
            })
        })
        .collect();
    end_marks.sort_by_key(|pair| pair.column);
    // 組の行と棒の枠の行も、どちらもルビではない
    let mut end_bars: Vec<_> = bar_pairs
        .iter()
        .filter_map(|&(i, j, trailing)| {
            Some(EndBar {
                line: position[i]?,
                bar: position[j]?,
                trailing,
            })
        })
        .collect();
    end_bars.sort_by_key(|pair| (pair.line, pair.bar));
    // 組の行と字の枠の行も、どちらもルビではない
    let mut end_glyphs: Vec<_> = glyph_pairs
        .iter()
        .filter_map(|&(i, j)| {
            Some(EndGlyph {
                line: position[i]?,
                glyph: position[j]?,
            })
        })
        .collect();
    end_glyphs.sort_by_key(|pair| (pair.line, pair.glyph));
    let candidates: Vec<_> = order
        .into_iter()
        .map(|i| Candidate {
            rect: rects[i],
            direction: dirs[i],
            ruby: if include_ruby {
                std::mem::take(&mut annotations[i])
            } else {
                vec![]
            },
            normalized: None,
            unextended: shorter[i].map(|(rect, target)| Shorter {
                rect,
                normalized: None,
                target,
            }),
        })
        .collect();
    let orientation = orientation_of(binary, candidates.iter().map(|c| c.direction));
    let ruby = include_ruby.then(|| {
        candidates
            .iter()
            .map(|c| RubySplit {
                body: c.rect,
                ruby: c.ruby.clone(),
            })
            .collect()
    });
    let lines: Vec<_> = candidates.iter().map(|c| c.rect).collect();
    let layout = LayoutInfo {
        method: LineMethod::Learned,
        detected: detected.to_vec(),
        joined: bar_joins,
        ruby,
        after_ruby: lines.clone(),
        merged_strokes: false,
        after_merge: Vec::new(),
        tiny_mark_frame: false,
        after_tiny_mark: Vec::new(),
        trimmed: Vec::new(),
        vertical_panels: Vec::new(),
        ruled_columns: None,
        panel_refinement: None,
        lines,
    };
    Lines {
        orientation,
        layout,
        candidates,
        end_marks,
        end_bars,
        end_glyphs,
        asides: Vec::new(),
        doubtful: false,
    }
}

/// 横棒をはさんでつなぐ候補にする枠 ([`bridges::join`])。`frames` は、列にまとめた後の枠、`groups`
/// は、そのまとめ方、`weak` は、採点で落ちた成分。
///
/// そばに、相手になりうる枠も成分も無い枠 ([`bridges::neighbored`])、列にまとめた枠、向きが
/// 縦書きの枠 (形が縦長の枠と、近くの縦長の枠から縦書きを借りた枠)、ルビの子の枠、ルビの位置と
/// 大きさにある枠 (親が決まらないものを含む) は、候補にしない。向きとルビの親子は、つなぐ前の枠で、
/// ページの二値の画像から仮に決める ([`columns::gather`] と同じ。つないだ後の枠で、改めて決める)。
fn bridgeable(
    frames: &[Rect],
    groups: &[columns::Group],
    weak: &[Region],
    binary: &Plane,
) -> Vec<bool> {
    let near = bridges::neighbored(frames, weak);
    if !near.contains(&true) {
        return near;
    }
    let dirs = order::directions(frames);
    let ink: Vec<_> = frames
        .iter()
        .zip(&dirs)
        .map(|(&r, &d)| ruby::own_ink(binary, r, d))
        .collect();
    let owners = ruby::parents(&ink, |i| dirs[i]);
    let ruby_like = |i: usize| {
        (0..frames.len())
            .any(|j| j != i && dirs[i] == dirs[j] && ruby::can_attach(ink[i], ink[j], dirs[i]))
    };
    (0..frames.len())
        .map(|i| {
            near[i]
                && groups[i].members.len() == 1
                && dirs[i] == Direction::Horizontal
                && owners[i].is_none()
                && !ruby_like(i)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{Bar, Bars};
    use crate::testutil::{binary_of, paint};
    use miwake_core::PixelFormat;
    use std::ops::Range;

    /// 色の無いページの [`super::arrange`]。
    fn arrange(bounds: &[Rect], gray: &Plane, binary: &Plane, include_ruby: bool) -> Lines {
        super::arrange(bounds, &[], gray, None, binary, include_ruby)
    }

    #[test]
    fn effective_detector_scale_respects_both_input_limits() {
        let model =
            Model::from_bytes(include_bytes!("../../miwake-nn/tests/data/tiny-det.mwk")).unwrap();
        let spec = model.meta().detection().unwrap();
        assert_eq!(effective_scale(1.0, 1280, 720, spec), 1.0);
        assert_eq!(effective_scale(1.0, 3840, 2160, spec), 0.5);
        assert_eq!(effective_scale(0.25, 3840, 2160, spec), 0.25);
        let tall = effective_scale(1.0, 1080, 12000, spec);
        assert_eq!(tall, 1088.0 / 12000.0);
        assert_eq!(format!("{tall:.2}"), "0.09");
    }

    #[test]
    fn only_parts_of_a_screen_are_enlarged() {
        let model =
            Model::from_bytes(include_bytes!("../../miwake-nn/tests/data/tiny-det.mwk")).unwrap();
        let spec = model.meta().detection().unwrap();
        for (width, height, expected) in [
            (440, 375, 1.5),
            (853, 480, 1.5),
            (900, 480, 1.0),
            (1280, 720, 1.0),
            (1136, 640, 1.0),
            // 長い辺が入力の上限を超える帯は、広げずに読む
            (1300, 80, 1.0),
        ] {
            assert_eq!(
                enlarged(1.0, width, height, spec),
                expected,
                "{width}x{height}"
            );
        }
        // 組の設定が等倍でなければ、そのまま使う
        for scale in [0.5, 2.0] {
            assert_eq!(enlarged(scale, 440, 375, spec), scale);
        }
    }

    #[test]
    fn component_bounds_clip_and_scale_each_axis_independently() {
        let mut map = vec![0.0; 32 * 32];
        for y in 8..14 {
            map[y * 32..y * 32 + 10].fill(0.8);
        }
        // しきい値以下の枠、小さすぎる成分は返さない。
        for y in 20..24 {
            map[y * 32 + 17..y * 32 + 22].fill(0.3);
        }
        map[31 * 32 + 31] = 1.0;
        let result = regions(&map, 32, 32, 64, 96).unwrap();
        assert_eq!(result.strong.len(), 1);
        assert_eq!(result.strong[0].rect, Rect::new(0, 17, 23, 29));
        assert_eq!(result.strong[0].core, Rect::new(0, 24, 18, 15));
        assert!((result.strong[0].score - 0.8).abs() < 1e-5);
        // 採点に届かない成分は、同じ広げ方の矩形と、広げる前の矩形と一緒に、別に返す。小さすぎる
        // 成分は、どちらにも入らない
        assert_eq!(result.weak.len(), 1);
        assert_eq!(result.weak[0].rect, Rect::new(32, 56, 12, 17));
        assert_eq!(result.weak[0].core, Rect::new(34, 60, 8, 9));
        assert!((result.weak[0].score - 0.3).abs() < 1e-5);
    }

    #[test]
    fn detector_workspace_limits_idle_bytes_and_never_waits_for_inference() {
        // 正方形でなく縦横を入れ替え、同じ要素数でも形が違えば使い回さないことを確かめる。
        let cache = DetectionCache::new(16);
        let shape = [96, 128];
        let cold = |size| cache.with(size, |ws| Ok(ws.is_none())).unwrap();
        let hold = |size, len| {
            cache
                .with(size, |ws| {
                    let ws = ws.expect("a second page can retain buffers");
                    ws.recycle(Tensor::new(vec![len], vec![0.0; len])?);
                    // 貸し出し中の別の呼び出しは、作業領域を待たずに実行する。
                    std::thread::scope(|s| {
                        assert!(s.spawn(|| cold(size)).join().unwrap());
                    });
                    Ok(())
                })
                .unwrap();
        };
        assert!(cold(shape));
        hold(shape, 4);
        assert_eq!(cache.bytes().0, 16);
        let turned = [128, 96];
        assert!(cold(turned));
        assert_eq!(cache.bytes().0, 0);
        hold(turned, 5);
        assert_eq!(cache.bytes().0, 0);
        assert!(cold(turned));
        assert!(cold(turned));
        assert!(cold(shape));
        hold(shape, 4);
        assert_eq!(cache.bytes().0, 16);
    }

    #[test]
    #[ignore = "requires the distributed DB model in MIWAKE_TEST_DETECTOR"]
    fn detector_reuses_buffers_and_preserves_diagnostics_and_stops() {
        use miwake_core::{Cancel, ErrorKind, Execution};
        use std::time::Duration;

        let Some(path) = std::env::var_os("MIWAKE_TEST_DETECTOR") else {
            eprintln!("MIWAKE_TEST_DETECTOR is not set, skipping");
            return;
        };
        let detector = Detector::open(Path::new(&path), 1.0).unwrap();
        let gray = crate::testutil::plane(960, 544, |x, y| ((37 * x + 53 * y) % 256) as u8);
        let image = gray.to_image().unwrap();
        let binary = binary_of(&gray);
        let read = |opts: &Options, record| detector.detect(&image, &gray, &binary, opts, record);
        let opts = Options::default();
        let cancel = Cancel::new();
        cancel.cancel();
        let check_stops = || {
            let late = Execution::default().with_timeout(Duration::ZERO).unwrap();
            for (cancel, kind) in [
                (None, ErrorKind::TimeLimit),
                (Some(cancel.clone()), ErrorKind::Cancelled),
            ] {
                let stopped = Options {
                    execution: Execution {
                        cancel,
                        ..late.clone()
                    },
                    ..Options::default()
                };
                let error = read(&stopped, false).err().expect("interrupted");
                assert_eq!(error.kind(), kind);
            }
        };
        check_stops();
        let (first, _, original) = read(&opts, true).unwrap();
        assert_eq!(detector.cache.bytes(), (0, 0));
        let (second, _, _) = read(&opts, false).unwrap();
        let (held, allocated) = detector.cache.bytes();
        assert!(held > 0 && held <= DETECTOR_KEEP_BYTES);
        assert!(allocated > 0);
        check_stops();
        let (third, _, _) = read(&opts, false).unwrap();
        assert_eq!(detector.cache.bytes(), (held, allocated));
        assert_eq!(second.layout.lines, first.layout.lines);
        assert_eq!(third.layout.lines, first.layout.lines);
        // 診断が受け取った領域は、次のページで上書きしない。
        let (_, _, recorded) = read(&opts, true).unwrap();
        assert_eq!(recorded, original);
        assert!(detector.cache.bytes().0 < held);
        read(&opts, false).unwrap();
        assert_eq!(recorded, original);
    }

    #[test]
    fn touching_crop_margins_do_not_turn_vertical_ruby_into_body_text() {
        let mut binary = Plane::from_vec(60, 120, vec![255; 60 * 120]);
        for y in 10..100 {
            binary.data[y * 60 + 10..y * 60 + 28].fill(0);
        }
        for y in 24..50 {
            binary.data[y * 60 + 32..y * 60 + 40].fill(0);
        }
        let parent = Rect::new(7, 7, 24, 96);
        let child = Rect::new(29, 20, 14, 34);
        for flag in [false, true] {
            let lines = arrange(&[child, parent], &binary, &binary, flag);
            assert_eq!(lines.layout.lines, [parent]);
            let expected = if flag { vec![child] } else { vec![] };
            assert_eq!(lines.candidates[0].ruby, expected);
        }
    }

    #[test]
    fn tight_frames_and_frames_that_cover_the_ruby_still_find_the_parent() {
        // 横書きの 2 行。本文は y 14..30 と 42..58、ルビは本文の 2 画素上の y 6..12 と 34..40
        let mut binary = Plane::from_vec(120, 60, vec![255; 120 * 60]);
        for (rows, columns) in [
            (14..30, 10..110),
            (42..58, 10..110),
            (6..12, 20..60),
            (34..40, 20..60),
        ] {
            for y in rows {
                binary.data[y * 120 + columns.start..y * 120 + columns.end].fill(0);
            }
        }
        // 1 行目の枠はインクにぴったりで、ルビの枠は本文の上端にかかる。2 行目の枠は、自分のルビの
        // 下の 3 行を含み、ルビの枠はその本文の上の 2 行を含む
        let first = Rect::new(10, 14, 100, 16);
        let first_ruby = Rect::new(18, 4, 44, 12);
        let second = Rect::new(8, 37, 104, 23);
        let second_ruby = Rect::new(18, 32, 44, 12);
        for flag in [false, true] {
            let lines = arrange(
                &[first_ruby, first, second_ruby, second],
                &binary,
                &binary,
                flag,
            );
            // 本文の枠は、ルビのインクの終わり (y 40) から始まる
            let trimmed = Rect::new(8, 40, 104, 20);
            assert_eq!(lines.layout.lines, [first, trimmed]);
            assert_eq!(lines.layout.detected.len(), 4);
            let ruby: Vec<_> = lines.candidates.iter().map(|c| c.ruby.clone()).collect();
            if flag {
                assert_eq!(ruby, [vec![first_ruby], vec![second_ruby]]);
            } else {
                assert_eq!(ruby, [vec![], vec![]]);
            }
        }
        // 親の無いルビの大きさの枠は、行として残り、ほかの枠も切らない
        let lines = arrange(&[first, second_ruby], &binary, &binary, true);
        assert_eq!(lines.layout.lines, [first, second_ruby]);
    }

    /// 横書きの配置を、ルビが本文の右に来る縦書きの配置に回す (上が右、左が上)。
    fn turned(page: &Plane, rects: &[Rect]) -> (Plane, Vec<Rect>) {
        let (w, h) = (page.height, page.width);
        let data = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| page.at(y, w - 1 - x))
            .collect();
        let rects = rects
            .iter()
            .map(|r| Rect::new(w as u32 - r.y - r.height, r.x, r.height, r.width))
            .collect();
        (Plane::from_vec(w, h, data), rects)
    }

    #[test]
    fn a_frame_gives_up_the_rows_of_the_next_ruby_but_never_its_measured_body() {
        // 1 行目の本文 (y 14..30)、2 行目のルビ (y 32..40、左)、2 行目の本文 (y 42..58)。2 行目のルビと
        // 同じ高さの右に、1 行目の離れた画 (y 32..36、x 100..104) がある
        let mut page = Plane::from_vec(120, 64, vec![255; 120 * 64]);
        for (rows, columns) in [
            (14..30, 10..110),
            (32..36, 100..104),
            (32..40, 20..60),
            (42..58, 10..110),
        ] {
            for y in rows {
                page.data[y * 120 + columns.start..y * 120 + columns.end].fill(0);
            }
        }
        // 1 行目の枠は 2 行目のルビの上の 2 行を、2 行目の枠はルビの下の 2 行を含む
        let frames = [
            Rect::new(8, 12, 104, 22),
            Rect::new(18, 30, 44, 12),
            Rect::new(8, 38, 104, 22),
        ];
        // 切った後の枠。1 行目はルビの始まり (y 32) まで、2 行目はルビの終わり (y 40) から。
        // 1 行目の離れた画は、ルビと同じ帯にあって外へ続くので、本文の範囲には数えていない。
        // 枠が途中までしか含んでいなかった分も合わせて、枠から外れる
        let cut = [Rect::new(8, 12, 104, 20), Rect::new(8, 40, 104, 20)];
        let bodies = [Rect::new(10, 14, 100, 16), Rect::new(10, 42, 100, 16)];
        for vertical in [false, true] {
            let (page, frames, cut, bodies) = if vertical {
                let (turned_page, frames) = turned(&page, &frames);
                (
                    turned_page,
                    frames,
                    turned(&page, &cut).1,
                    turned(&page, &bodies).1,
                )
            } else {
                (page.clone(), frames.to_vec(), cut.to_vec(), bodies.to_vec())
            };
            let lines = arrange(&frames, &page, &page, true);
            assert_eq!(lines.layout.lines, cut, "vertical: {vertical}");
            assert!(lines.candidates[0].ruby.is_empty());
            assert_eq!(lines.candidates[1].ruby, [frames[1]]);
            // 本文として測ったインクは、切った後の枠に残っている
            for (line, body) in lines.layout.lines.iter().zip(&bodies) {
                assert!(line.contains(body), "vertical: {vertical}");
            }
        }
    }

    #[test]
    fn a_ruby_with_two_possible_parents_stays_a_line_and_cuts_nothing() {
        // 本文 (y 14..30) と、その上のルビ (y 4..12)。本文には、重なる 2 つの枠が付いている
        let mut page = Plane::from_vec(120, 40, vec![255; 120 * 40]);
        for (rows, columns) in [(14..30, 10..110), (4..12, 40..64)] {
            for y in rows {
                page.data[y * 120 + columns.start..y * 120 + columns.end].fill(0);
            }
        }
        // どちらの本文の枠も、ルビの下の 2 行を含む
        let ruby = Rect::new(38, 2, 28, 12);
        let whole = Rect::new(8, 10, 104, 22);
        let part = Rect::new(30, 10, 82, 22);
        let mut expected = vec![ruby, whole, part];
        for frames in [[ruby, whole, part], [part, ruby, whole]] {
            let lines = arrange(&frames, &page, &page, true);
            let mut found = lines.layout.lines.clone();
            found.sort_by_key(|r| (r.y, r.x));
            expected.sort_by_key(|r| (r.y, r.x));
            assert_eq!(found, expected);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
        // 枠が 1 つなら親が決まり、ルビの行は本文の枠から外れる
        let lines = arrange(&[ruby, whole], &page, &page, true);
        assert_eq!(lines.layout.lines, [Rect::new(8, 12, 104, 20)]);
        assert_eq!(lines.candidates[0].ruby, [ruby]);
    }

    /// 白い面に、インクの矩形 `(行, 列)` を描いたページ。
    fn inked(width: usize, height: usize, ink: &[(Range<usize>, Range<usize>)]) -> Plane {
        let mut page = Plane::from_vec(width, height, vec![255; width * height]);
        for (rows, columns) in ink {
            for y in rows.clone() {
                page.data[y * width + columns.start..y * width + columns.end].fill(0);
            }
        }
        page
    }

    /// 行 `rows` の、列 `columns` に並ぶ本文の字 (幅 14、間 2。最後の字は列の終わりまで) のインクの
    /// 矩形 `(行, 列)`。
    fn text(rows: Range<usize>, columns: Range<usize>) -> Vec<(Range<usize>, Range<usize>)> {
        let end = columns.end;
        columns
            .step_by(16)
            .map(|x| (rows.clone(), x..(x + 14).min(end)))
            .collect()
    }

    /// 横書きの枠 `frames` を並べた結果の、行の枠と、行ごとのルビ。`vertical` なら、縦書きに回した
    /// 配置 ([`turned`]) で並べる。期待する矩形 `expected` も同じ向きにして返す。
    fn arranged(
        page: &Plane,
        frames: &[Rect],
        expected: &[Rect],
        vertical: bool,
        include_ruby: bool,
    ) -> (Vec<Rect>, Vec<Vec<Rect>>, Vec<Rect>) {
        arranged_in(page, page, None, frames, expected, vertical, include_ruby)
    }

    /// [`arranged`] の、グレーの面 `gray` と二値の面 `binary` を別々に渡すもの。`color` があれば、
    /// 横書きの配置の画素ごとの色 (B, G, R) から作った画像も渡す。
    fn arranged_in(
        gray: &Plane,
        binary: &Plane,
        color: Option<&dyn Fn(usize, usize) -> [u8; 3]>,
        frames: &[Rect],
        expected: &[Rect],
        vertical: bool,
        include_ruby: bool,
    ) -> (Vec<Rect>, Vec<Vec<Rect>>, Vec<Rect>) {
        let (turned_gray, turned_binary, frames, expected) = if vertical {
            let (turned_gray, frames) = turned(gray, frames);
            let turned_binary = turned(binary, &[]).0;
            (turned_gray, turned_binary, frames, turned(gray, expected).1)
        } else {
            (
                gray.clone(),
                binary.clone(),
                frames.to_vec(),
                expected.to_vec(),
            )
        };
        // 回した画像の画素 (x, y) は、横書きの配置の画素 (y, 高さ - 1 - x)
        let image = color.map(|color| {
            let (width, height) = (turned_gray.width as u32, turned_gray.height as u32);
            Image::from_fn_u8(width, height, Layout::Bgr, |x, y, c| {
                let (x, y) = (x as usize, y as usize);
                let (x, y) = if vertical {
                    (y, gray.height - 1 - x)
                } else {
                    (x, y)
                };
                color(x, y)[c]
            })
            .unwrap()
        });
        let lines = super::arrange(
            &frames,
            &[],
            &turned_gray,
            image.as_ref(),
            &turned_binary,
            include_ruby,
        );
        let ruby = lines.candidates.iter().map(|c| c.ruby.clone()).collect();
        (lines.layout.lines, ruby, expected)
    }

    #[test]
    fn a_ruby_in_the_frame_of_its_body_is_cut_and_returned_with_the_line() {
        // 本文 (y 14..30) と、その上のルビ (y 4..12)。検出は、2 つを 1 つの枠にまとめている
        let page = inked(
            120,
            40,
            &[text(14..30, 10..110), vec![(4..12, 30..70)]].concat(),
        );
        let whole = Rect::new(8, 2, 104, 30);
        // ルビの途中から始まる枠 (ルビの下の 2 行だけを含む)。ルビは、枠の外まで測る
        let partial = Rect::new(8, 10, 104, 22);
        let (cut, ruby) = (Rect::new(8, 12, 104, 20), Rect::new(30, 4, 40, 8));
        for frame in [whole, partial] {
            for vertical in [false, true] {
                for flag in [false, true] {
                    let (lines, found, expected) =
                        arranged(&page, &[frame], &[cut, ruby], vertical, flag);
                    // 本文の枠は、ルビのインクの終わりから。ルビを返さないときも、同じ枠
                    assert_eq!(lines, [expected[0]], "{frame:?} {vertical}");
                    let ruby = if flag { vec![expected[1]] } else { vec![] };
                    assert_eq!(found, [ruby], "{frame:?} {vertical}");
                }
            }
        }
        // ページの端まで続くルビ (y 0..8)
        let page = inked(
            120,
            40,
            &[text(10..26, 10..110), vec![(0..8, 30..70)]].concat(),
        );
        let (frame, cut) = (Rect::new(8, 6, 104, 22), Rect::new(8, 8, 104, 20));
        for vertical in [false, true] {
            let ruby = Rect::new(30, 0, 40, 8);
            let (lines, found, expected) = arranged(&page, &[frame], &[cut, ruby], vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
    }

    #[test]
    fn a_band_in_the_frame_of_its_body_that_is_not_ruby_stays_in_the_line() {
        // 本文 (y 12..20、高さ 8) の上に離れた点の帯 (y 7..10、高さ 3)。i の点やウムラウト。独立した
        // 枠ならルビの大きさ (本文の 1/5 以上) だが、同じ枠の中の帯は、本文の 2/5 に満たないので、
        // 切らない
        let dots = inked(
            120,
            28,
            &[(12..20, 10..110), (7..10, 30..34), (7..10, 60..64)],
        );
        let frame = Rect::new(8, 4, 104, 20);
        // 枠の上の端にかかる、上の行の本文 (y 0..12)。枠の外まで測ると、高さ 12 は本文 (16) の 3/5 を
        // 越える
        let lines = inked(120, 40, &[(14..30, 10..110), (0..12, 10..110)]);
        let below = Rect::new(8, 10, 104, 22);
        for (page, frame) in [(&dots, frame), (&lines, below)] {
            for vertical in [false, true] {
                let (lines, found, expected) = arranged(page, &[frame], &[frame], vertical, true);
                assert_eq!(lines, expected, "{frame:?} {vertical}");
                assert_eq!(found, [vec![]], "{frame:?} {vertical}");
            }
        }
    }

    #[test]
    fn a_ruby_with_a_frame_of_its_own_is_not_returned_again_from_the_band() {
        // 本文 (y 14..30) と、その上のルビ (y 4..12)。本文の枠はルビも囲み、ルビにも枠がある
        let page = inked(
            120,
            40,
            &[text(14..30, 10..110), vec![(4..12, 30..70)]].concat(),
        );
        let (body, ruby) = (Rect::new(8, 2, 104, 30), Rect::new(28, 2, 44, 12));
        let cut = Rect::new(8, 12, 104, 20);
        for vertical in [false, true] {
            let frames = [ruby, body];
            let (lines, found, expected) = arranged(&page, &frames, &[cut, ruby], vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
        // 2 つの本文の枠が同じルビを囲み、ルビの枠は親が決まらずに行として残る。帯からも、どちらの
        // 本文にも付けない
        let part = Rect::new(20, 2, 92, 30);
        let lines = arrange(&[ruby, body, part], &page, &page, true);
        let mut found = lines.layout.lines.clone();
        found.sort_by_key(|r| (r.y, r.x));
        assert_eq!(found, [body, part, ruby]);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        // ルビの枠が無くても同じ。2 つの枠の帯が同じルビを取り合うので、親が 1 つに決まらない。
        // どちらの枠も切らない
        for vertical in [false, true] {
            let frames = [body, part];
            let (mut lines, found, mut expected) =
                arranged(&page, &frames, &frames, vertical, true);
            lines.sort_by_key(|r| (r.y, r.x));
            expected.sort_by_key(|r| (r.y, r.x));
            assert_eq!(lines, expected, "{vertical}");
            assert_eq!(found, [vec![], vec![]], "{vertical}");
        }
    }

    #[test]
    fn a_band_of_another_frame_does_not_cut_marks_that_are_not_ruby() {
        // 左の枠の本文 (x 10..58) とルビ (x 30..60)。右の枠 (x 59 から、y 6 から) の本文
        // (x 62..120) の上に、離れた画 (アクセント。x 100..104、y 7..11) がある。左のルビの右の端の
        // 1 列が、右の枠の上の端にかかる
        let ink = [
            text(14..30, 10..58),
            vec![(4..12, 30..60)],
            text(14..30, 62..120),
        ]
        .concat();
        let accent = (7..11, 100..104);
        let (left, right) = (Rect::new(8, 2, 53, 30), Rect::new(59, 6, 63, 26));
        let ruby = Rect::new(30, 4, 30, 8);
        // 右の枠の上の端を、左のルビのインクの終わり (y 12) まで切ると、アクセントも切れる。右の
        // 枠は切らない
        let mut marked = ink.clone();
        marked.push(accent);
        let page = inked(130, 40, &marked);
        for vertical in [false, true] {
            let expected = [Rect::new(8, 12, 53, 20), right, ruby];
            let (lines, found, expected) =
                arranged(&page, &[left, right], &expected, vertical, true);
            assert_eq!(lines, expected[..2], "{vertical}");
            assert_eq!(found, [vec![expected[2]], vec![]], "{vertical}");
        }
        // アクセントが無ければ、右の枠からも、左のルビのかかる端を切る
        let page = inked(130, 40, &ink);
        for vertical in [false, true] {
            let expected = [Rect::new(8, 12, 53, 20), Rect::new(59, 12, 63, 20), ruby];
            let (lines, found, expected) =
                arranged(&page, &[left, right], &expected, vertical, true);
            assert_eq!(lines, expected[..2], "{vertical}");
            assert_eq!(found, [vec![expected[2]], vec![]], "{vertical}");
        }
    }

    #[test]
    fn a_band_that_reaches_into_a_ruby_frame_is_not_returned_again() {
        // ルビ (x 30..70) の上の画 (y 6..10) と下の画 (y 11..19)、本文 (y 20..40)。ルビの枠 (y 4..15) は
        // 下の画の途中で終わるので、その行自身のインクは上の画だけで、それが本文に付く。本文の枠
        // (y 12..42) の帯 (下の画) は、ルビの枠が返す矩形と同じインクを持つので、帯からは返さない
        let page = inked(
            120,
            50,
            &[
                text(20..40, 10..110),
                vec![(6..10, 30..70), (11..19, 30..70)],
            ]
            .concat(),
        );
        let (ruby, body) = (Rect::new(28, 4, 44, 11), Rect::new(8, 12, 104, 30));
        for vertical in [false, true] {
            let (lines, found, expected) =
                arranged(&page, &[ruby, body], &[body, ruby], vertical, true);
            // ルビの枠のインクは本文の枠にかからないので、本文の枠はそのまま
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
    }

    #[test]
    fn the_ruby_of_a_band_leaves_out_the_marks_over_the_next_line() {
        // 左の枠 (x 8..74) の本文 (x 10..58) とルビ (x 30..60)。左の枠は、右の行の本文 (x 62..120) の
        // 左の端と、その上のアクセント (x 69..73、y 7..11) も含む。アクセントは右の行の本文の上に
        // あるので、左の帯のルビに入れない。右の枠 (x 59 から) は、左のルビで切るとアクセントが
        // 切れるので、切らない
        let ink = [
            text(14..30, 10..58),
            vec![(4..12, 30..60)],
            text(14..30, 62..120),
            vec![(7..11, 69..73)],
        ]
        .concat();
        let page = inked(130, 40, &ink);
        let (left, right) = (Rect::new(8, 2, 66, 30), Rect::new(59, 6, 63, 26));
        let expected = [Rect::new(8, 12, 66, 20), right, Rect::new(30, 4, 30, 8)];
        for vertical in [false, true] {
            let (lines, found, expected) =
                arranged(&page, &[left, right], &expected, vertical, true);
            assert_eq!(lines, expected[..2], "{vertical}");
            assert_eq!(found, [vec![expected[2]], vec![]], "{vertical}");
        }
    }

    #[test]
    fn a_band_is_not_taken_when_its_cut_would_drop_a_mark_beyond_it() {
        // 本文 (y 14..30) の上のルビの帯 (y 5..12) と、その上に離れた画 (y 2..4)。帯で枠を切ると、
        // 離れた画は、本文の枠にも、返すルビにも入らない。帯を採らず、枠を切らない
        let ink = [text(14..30, 10..110), vec![(5..12, 30..70)]].concat();
        let mut marked = ink.clone();
        marked.push((2..4, 80..86));
        let frame = Rect::new(8, 0, 104, 32);
        for vertical in [false, true] {
            let page = inked(120, 40, &marked);
            let (lines, found, expected) = arranged(&page, &[frame], &[frame], vertical, true);
            assert_eq!(lines, expected, "{vertical}");
            assert_eq!(found, [vec![]], "{vertical}");
            // 離れた画が無ければ、帯の終わりで切る
            let page = inked(120, 40, &ink);
            let expected = [Rect::new(8, 12, 104, 20), Rect::new(30, 5, 40, 7)];
            let (lines, found, expected) = arranged(&page, &[frame], &expected, vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
    }

    #[test]
    fn a_band_of_another_frame_does_not_cut_faint_or_colored_marks() {
        // a_band_of_another_frame_does_not_cut_marks_that_are_not_ruby と同じ配置。右の行の本文の上の
        // アクセント (x 100..104、y 7..11) は、ページの二値の画像では地になる薄い灰色 (160) か、
        // グレーでは地と同じ明るさになる色 (灰色の地の緑)
        let ink = [
            text(14..30, 10..58),
            vec![(4..12, 30..60)],
            text(14..30, 62..120),
        ]
        .concat();
        let binary = inked(130, 40, &ink);
        let accent = |x: usize, y: usize| (100..104).contains(&x) && (7..11).contains(&y);
        let (left, right) = (Rect::new(8, 2, 53, 30), Rect::new(59, 6, 63, 26));
        let expected = [Rect::new(8, 12, 53, 20), right, Rect::new(30, 4, 30, 8)];
        let check = |gray: &Plane, color: Option<&dyn Fn(usize, usize) -> [u8; 3]>| {
            for vertical in [false, true] {
                let (lines, found, expected) = arranged_in(
                    gray,
                    &binary,
                    color,
                    &[left, right],
                    &expected,
                    vertical,
                    true,
                );
                assert_eq!(lines, expected[..2], "{vertical}");
                assert_eq!(found, [vec![expected[2]], vec![]], "{vertical}");
            }
        };
        // 白い地の薄い灰色
        let mut faint = binary.clone();
        for (at, v) in faint.data.iter_mut().enumerate() {
            if accent(at % 130, at / 130) {
                *v = 160;
            }
        }
        check(&faint, None);
        // 灰色の地 (149) の緑 (B 0・G 255・R 0)。グレーでは地と同じ 149
        let paint = |x: usize, y: usize| {
            if accent(x, y) {
                [0, 255, 0]
            } else if binary.at(x, y) == 0 {
                [15; 3]
            } else {
                [149; 3]
            }
        };
        let gray = binary.map(|v| if v == 0 { 15 } else { 149 });
        check(&gray, Some(&paint));
    }

    #[test]
    fn a_column_is_extended_from_the_frame_cut_by_its_merged_ruby() {
        // 縦書きの列 (x 11..29。升目 20 の 4 字、y 12..89) と、その右に同じ枠にまとまったルビ
        // (x 31..39、y 30..60)。次の升目の左下に、どの枠にも入らない句読点 (x 12..16、y 103..107)
        let mut ink: Vec<_> = (0..4)
            .map(|cell| (12 + 20 * cell..29 + 20 * cell, 11..29))
            .collect();
        ink.push((30..60, 31..39));
        let mut marked = ink.clone();
        marked.push((103..107, 12..16));
        let frame = Rect::new(7, 8, 33, 85);
        let (cut, ruby) = (Rect::new(7, 8, 24, 85), Rect::new(31, 30, 8, 30));
        // 列の枠は、ルビの帯で x 31 まで切ってから、句読点の下まで延ばす。延ばす前の枠 (読みの
        // 確かめに使う) も、ルビを切った後の枠
        let page = inked(40, 120, &marked);
        let lines = arrange(&[frame], &page, &page, true);
        let line = &lines.candidates[0];
        assert_eq!(line.rect, Rect::new(7, 8, 24, 103));
        let shorter = line.unextended.as_ref().map(|s| (s.rect, s.target.cut()));
        assert_eq!(shorter, Some((cut, false)));
        assert_eq!(line.ruby, [ruby]);
        // 句読点が無ければ延ばさない。そのときの枠は、延ばす前の枠と同じ (延ばす前の行の入力は、
        // 延ばさないときの行の入力と同じ)
        let page = inked(40, 120, &ink);
        let lines = arrange(&[frame], &page, &page, true);
        let line = &lines.candidates[0];
        assert_eq!((line.rect, &line.unextended), (cut, &None));
        assert_eq!(line.ruby, [ruby]);
    }

    #[test]
    fn a_frame_whose_colors_cannot_be_told_is_not_cut_by_a_band() {
        // 本文 (y 14..30) と、黒いルビの帯 (y 4..12)。本文が 3 色 (赤・緑・青) に分かれる (色を変えた
        // 字が混じる) と、本文のインクの色が決まらず、色で地でない画素を確かめられない。帯を採らず、
        // 枠を切らない
        let page = inked(
            120,
            40,
            &[text(14..30, 10..110), vec![(4..12, 30..70)]].concat(),
        );
        let frame = Rect::new(8, 2, 104, 30);
        let check = |paint: &dyn Fn(usize, usize) -> [u8; 3], expected: &[Rect], ruby: bool| {
            let gray = Plane::from_vec(
                120,
                40,
                (0..40 * 120)
                    .map(|at| {
                        let [b, g, r] = paint(at % 120, at / 120);
                        crate::gray::gray_q8(r, g, b)
                    })
                    .collect(),
            );
            let binary = gray.map(|v| if v < 128 { 0 } else { 255 });
            assert_eq!(binary, page);
            for vertical in [false, true] {
                let (lines, found, expected) = arranged_in(
                    &gray,
                    &binary,
                    Some(paint),
                    &[frame],
                    expected,
                    vertical,
                    true,
                );
                assert_eq!(lines, [expected[0]], "{vertical}");
                let returned = if ruby { vec![expected[1]] } else { vec![] };
                assert_eq!(found, [returned], "{vertical}");
            }
        };
        let colored = |x: usize, y: usize| match (page.at(x, y), y, x) {
            (255, _, _) => [255; 3],
            (_, 0..14, _) => [0; 3],
            (_, _, 0..43) => [0, 0, 200],
            (_, _, 43..76) => [0, 120, 0],
            _ => [200, 0, 0],
        };
        check(&colored, &[frame], false);
        // 本文が 1 色なら、色のあるページでも帯を採る
        let plain = |x: usize, y: usize| if page.at(x, y) == 0 { [0; 3] } else { [255; 3] };
        let cut = [Rect::new(8, 12, 104, 20), Rect::new(30, 4, 40, 8)];
        check(&plain, &cut, true);
    }

    #[test]
    fn the_upper_part_of_the_glyphs_is_not_taken_as_ruby() {
        // 横書きの「苗」1 字。上の艹 (x 20..34、y 10..15) と、1 画素あけて下の田 (x 21..33、y 16..26)。
        // 艹は、太さ (5) が田 (10) の 1/2 で、長さ (14) が太さの 2 倍以上あるが、行のどの字にも同じ
        // 高さのすき間がある (帯の無い所に、ルビの無い本文の字が無い) ので、ルビにしない。縦書きに回すと、
        // 右の刂が分かれた字 (「判」)
        let single = inked(60, 40, &[(10..15, 20..34), (16..26, 21..33)]);
        // 2 字 (「花苗」、縦書きは「判別」)。上の部分どうしの間は、帯の太さより狭い
        let pair = inked(
            70,
            40,
            &[
                (10..15, 10..26),
                (16..26, 11..25),
                (10..15, 30..46),
                (16..26, 31..45),
            ],
        );
        let frames = [Rect::new(14, 4, 26, 28), Rect::new(6, 4, 44, 28)];
        for (page, frame) in [(&single, frames[0]), (&pair, frames[1])] {
            for vertical in [false, true] {
                // ルビを返さないときも、行の枠を切らない
                for flag in [false, true] {
                    let (lines, found, expected) =
                        arranged(page, &[frame], &[frame], vertical, flag);
                    assert_eq!(lines, expected, "{frame:?} {vertical} {flag}");
                    assert_eq!(found, [vec![]], "{frame:?} {vertical} {flag}");
                }
            }
        }
    }

    #[test]
    fn a_band_with_a_mark_beside_its_ruby_is_not_taken() {
        // 本文 (y 14..30) の上のルビ (x 20..60、y 4..12) と、同じ帯の離れた短くて細い画 (アクセント。
        // x 90..94、y 8..11)。アクセントはルビの字にしないので、返すルビに入らず、帯で切ると本文から
        // 落ちる。帯を採らず、枠を切らない
        let frame = Rect::new(8, 2, 104, 30);
        let page = inked(
            120,
            40,
            &[
                text(14..30, 10..110),
                vec![(4..12, 20..60), (8..11, 90..94)],
            ]
            .concat(),
        );
        for vertical in [false, true] {
            let (lines, found, expected) = arranged(&page, &[frame], &[frame], vertical, true);
            assert_eq!(lines, expected, "{vertical}");
            assert_eq!(found, [vec![]], "{vertical}");
        }
        // 1 字だけのルビ (x 80..88。太さは、ほかのルビと同じ 8) は、ルビの字。長い連なりと一緒に返す
        let page = inked(
            120,
            40,
            &[
                text(14..30, 10..110),
                vec![(4..12, 20..60), (4..12, 80..88)],
            ]
            .concat(),
        );
        let expected = [Rect::new(8, 12, 104, 20), Rect::new(20, 4, 68, 8)];
        for vertical in [false, true] {
            let (lines, found, expected) = arranged(&page, &[frame], &expected, vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
        // 画の細い 1 字のルビ (x 80..88、二値のインクの太さ 2。細い書体の字の、薄い画が地になる) も、
        // 長さが帯の太さ (8) あれば、ルビの字
        let page = inked(
            120,
            40,
            &[
                text(14..30, 10..110),
                vec![(4..12, 20..60), (8..10, 80..88)],
            ]
            .concat(),
        );
        for vertical in [false, true] {
            let (lines, found, expected) = arranged(&page, &[frame], &expected, vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
    }

    #[test]
    fn a_faint_stroke_joined_to_the_ruby_is_part_of_the_ruby() {
        // 本文 (y 14..30) の上のルビの帯 (y 4..12)。ルビの字の上に、ページの二値の画像では地になる薄い
        // 画 (グレー 160、x 30..33) がある
        let ink = [text(14..30, 10..110), vec![(4..12, 30..70)]].concat();
        let binary = inked(120, 40, &ink);
        let shaded = |binary: &Plane, rows: Range<usize>| {
            let mut gray = binary.clone();
            for y in rows {
                gray.data[y * binary.width + 30..y * binary.width + 33].fill(160);
            }
            gray
        };
        let frame = Rect::new(8, 0, 104, 32);
        // 返すルビは、薄い画 (y 1..4) まで広げた矩形
        let cut = [Rect::new(8, 12, 104, 20), Rect::new(30, 1, 40, 11)];
        for vertical in [false, true] {
            // ルビのインクにつながる薄い画 (y 1..4。字の細い画や、縁のにじみ) は、ルビの字の一部。
            // 返すルビの矩形に入れて、帯を採る (どちらにも入らずに消えることは無い)
            let gray = shaded(&binary, 1..4);
            let (lines, found, expected) =
                arranged_in(&gray, &binary, None, &[frame], &cut, vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
            // ルビのインクから離れた薄い画 (y 0..2) は、別の画。帯を採らず、枠を切らない
            let gray = shaded(&binary, 0..2);
            let (lines, found, expected) =
                arranged_in(&gray, &binary, None, &[frame], &[frame], vertical, true);
            assert_eq!(lines, expected, "{vertical}");
            assert_eq!(found, [vec![]], "{vertical}");
            // 本文の側へつながる薄い画 (y 12。ルビの縁のにじみ) も、返すルビに入れる。枠を切る位置は、
            // 二値のルビの端 (y 12) のまま (本文の枠を詰めない)
            let gray = shaded(&binary, 12..13);
            let near = [Rect::new(8, 12, 104, 20), Rect::new(30, 4, 40, 9)];
            let (lines, found, expected) =
                arranged_in(&gray, &binary, None, &[frame], &near, vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
        }
        // ルビ (y 14..22、太さ 8) のインクにつながる薄い画を広げるのは、太さの半分 (4 行) まで。y 10..14
        // の 4 行は、返すルビに入れる。それを越えて続く薄い画 (y 9..14 の 5 行、y 2..14) は、ルビの矩形を
        // 広げない。切ると落ちるので、帯を採らず、枠を切らない。枠 (y 0..64) の中心は本文 (y 24..40) に
        // あり、ルビは帯になる
        let tall = inked(
            120,
            64,
            &[text(24..40, 10..110), vec![(14..22, 30..70)]].concat(),
        );
        let frame = Rect::new(8, 0, 104, 64);
        let cut = [Rect::new(8, 22, 104, 42), Rect::new(30, 10, 40, 12)];
        for vertical in [false, true] {
            let gray = shaded(&tall, 10..14);
            let (lines, found, expected) =
                arranged_in(&gray, &tall, None, &[frame], &cut, vertical, true);
            assert_eq!(lines, [expected[0]], "{vertical}");
            assert_eq!(found, [vec![expected[1]]], "{vertical}");
            for rows in [9..14, 2..14] {
                let gray = shaded(&tall, rows.clone());
                let (lines, found, expected) =
                    arranged_in(&gray, &tall, None, &[frame], &[frame], vertical, true);
                assert_eq!(lines, expected, "{rows:?} {vertical}");
                assert_eq!(found, [vec![]], "{rows:?} {vertical}");
            }
        }
    }

    #[test]
    fn the_ruby_of_the_next_line_is_cut_from_the_end_of_a_frame() {
        let own = Rect::new(10, 14, 100, 16);
        let frame = Rect::new(8, 9, 104, 27);
        let cut =
            |ruby: &[Rect], direction| without_ruby(frame, own, direction, ruby.iter().copied());
        // 上のルビの終わりと、下のルビの始まりで切る。重ならないルビと、本文のインクに重なる
        // 矩形では切らない
        let above = Rect::new(20, 6, 40, 6);
        let below = Rect::new(20, 34, 40, 6);
        assert_eq!(
            cut(&[above, below], Direction::Horizontal),
            Rect::new(8, 12, 104, 22)
        );
        assert_eq!(
            cut(&[Rect::new(20, 0, 40, 6)], Direction::Horizontal),
            frame
        );
        assert_eq!(
            cut(&[Rect::new(20, 10, 40, 6)], Direction::Horizontal),
            frame
        );
        // 縦書きは左右を切る
        let own = Rect::new(14, 10, 16, 100);
        let frame = Rect::new(9, 8, 27, 104);
        let right = Rect::new(32, 20, 6, 30);
        let left = Rect::new(4, 20, 8, 30);
        assert_eq!(
            without_ruby(frame, own, Direction::Vertical, [right, left].into_iter()),
            Rect::new(12, 8, 20, 104)
        );
        // 本文のインクが分からない枠は切らない
        assert_eq!(
            without_ruby(
                frame,
                Rect::default(),
                Direction::Vertical,
                [right].into_iter()
            ),
            frame
        );
    }

    /// 幅 `width`・高さ 120 のページの、x `left`..`left + 18` に、高さ 20 の升目の大きい字を 4 つ積んだ
    /// 列 (y 12..89) と、次の升目の左下の行末の字 (x `left + 1`..`left + 5`、y 103..107)。
    fn stacked(width: usize, left: usize, paper: u8, ink: u8) -> Plane {
        let mut page = Plane::from_vec(width, 120, vec![paper; width * 120]);
        for cell in 0..4 {
            paint(
                &mut page,
                left..left + 18,
                12 + 20 * cell..29 + 20 * cell,
                ink,
            );
        }
        paint(&mut page, left + 1..left + 5, 103..107, ink);
        page
    }

    /// 組の (列の枠、句読点の枠) の一覧。
    fn pairs(lines: &Lines) -> Vec<(Rect, Rect)> {
        let rect = |i: usize| lines.layout.lines[i];
        let marks = lines.end_marks.iter();
        marks
            .map(|pair| (rect(pair.column), rect(pair.mark)))
            .collect()
    }

    #[test]
    fn a_frame_that_holds_only_the_end_mark_is_paired_with_the_extended_column() {
        // 列の枠 (y 8..93) と、行末の字だけを囲む枠。列は字の下まで延び (y 8..111)、字の枠の行は
        // 候補に残って、列と組になる。読む順は列が先 (枠の並ぶ順は問わない)。暗い地のページも同じ
        let (body, mark) = (Rect::new(7, 8, 26, 85), Rect::new(9, 100, 14, 10));
        let extended = Rect::new(7, 8, 26, 103);
        for (paper, ink) in [(245, 15), (20, 235)] {
            let page = stacked(40, 11, paper, ink);
            for frames in [[body, mark], [mark, body]] {
                let lines = arrange(&frames, &page, &binary_of(&page), true);
                assert_eq!(lines.layout.lines, [extended, mark], "{paper}");
                // 組には、列に取り込んだ行末の字のインクの矩形も残す
                let ink = Rect::new(12, 103, 4, 4);
                let pair = EndMark {
                    column: 0,
                    mark: 1,
                    ink,
                    reading: None,
                };
                assert_eq!(lines.end_marks, [pair]);
                // 列は、延ばす前の枠を持つ。字の枠の行は、検出の枠のまま
                let shorter = lines.candidates[0].unextended.as_ref();
                assert_eq!(
                    shorter.map(|s| (s.rect, s.target.cut())),
                    Some((body, false))
                );
                assert_eq!(lines.candidates[1].unextended, None);
                assert_eq!(lines.layout.detected, frames);
            }
        }
    }

    #[test]
    fn the_frame_of_an_end_mark_is_not_stretched_to_a_bar_beside_it() {
        // 高さ 40 の升目の字を 4 つ積んだ列 (x 32..68) と、次の升目の左下の、高さ 8 の行末の字
        // (x 32..40、y 206..214)。字の左の、列の枠の外に、横棒 (字から 2 画素、長さ 8、太さ 2) が
        // ある。字だけを囲む枠は横長で、向きは横書きになる
        let mut page = Plane::from_vec(80, 240, vec![245; 80 * 240]);
        for cell in 0..4 {
            paint(&mut page, 32..68, 24 + 40 * cell..58 + 40 * cell, 15);
        }
        paint(&mut page, 32..40, 206..214, 15);
        paint(&mut page, 22..30, 209..211, 15);
        let (body, mark) = (Rect::new(30, 16, 46, 170), Rect::new(31, 200, 32, 20));
        let lines = arrange(&[body, mark], &page, &binary_of(&page), true);
        // 字の枠は、列と組になり、検出の枠のまま (横棒まで延ばさない)
        assert_eq!(pairs(&lines), [(Rect::new(30, 16, 46, 206), mark)]);
        assert_eq!(lines.candidates[1].direction, Direction::Horizontal);
        assert_eq!(lines.candidates[1].unextended, None);
    }

    #[test]
    fn a_partial_frame_needs_an_identifiable_mark() {
        // 輪郭から句読点と判別できない島。検出の枠が、行末の字 (x 12..16、y 103..107) の縁を切るか、字に
        // 重ならない。どちらも組にせず、延ばす範囲に重なるので、列も延ばさない
        let page = stacked(40, 11, 245, 15);
        let body = Rect::new(7, 8, 26, 85);
        let frames = [
            Rect::new(13, 101, 9, 5),
            Rect::new(10, 105, 4, 4),
            Rect::new(18, 100, 6, 10),
        ];
        for frame in frames {
            let lines = arrange(&[body, frame], &page, &binary_of(&page), true);
            let mut found = lines.layout.lines.clone();
            found.sort_by_key(|r| (r.y, r.x));
            assert_eq!(found, [body, frame], "{frame:?}");
            assert!(lines.end_marks.is_empty());
        }
        // 字の全体を囲めば、組になる
        let whole = Rect::new(10, 101, 12, 8);
        let lines = arrange(&[body, whole], &page, &binary_of(&page), true);
        assert_eq!(pairs(&lines), [(Rect::new(7, 8, 26, 103), whole)]);
    }

    #[test]
    fn a_frame_with_more_than_the_end_mark_is_not_paired() {
        // 幅 60 のページ。行末の字を囲み、右へ列の枠の外まで広い枠 (x 9..45)。その枠の、行末の字を
        // 探す窓 (x 6..34) の外に、別の画 (x 38..41) がある。組にせず、列も延ばさない
        let (body, wide) = (Rect::new(7, 8, 26, 85), Rect::new(9, 100, 36, 10));
        let mut page = stacked(60, 11, 245, 15);
        paint(&mut page, 38..41, 103..106, 15);
        let lines = arrange(&[body, wide], &page, &binary_of(&page), true);
        assert_eq!(lines.layout.lines, [body, wide]);
        assert!(lines.end_marks.is_empty());
        assert_eq!(lines.candidates[0].unextended, None);
        // 別の画が無ければ、同じ枠でも組になる
        let page = stacked(60, 11, 245, 15);
        let lines = arrange(&[body, wide], &page, &binary_of(&page), true);
        assert_eq!(pairs(&lines), [(Rect::new(7, 8, 26, 103), wide)]);
    }

    #[test]
    fn a_column_is_not_paired_when_two_frames_reach_its_end() {
        // 行末の字だけを囲む枠のほかに、余白だけが延ばす範囲に重なる枠がある
        let page = stacked(40, 11, 245, 15);
        let body = Rect::new(7, 8, 26, 85);
        let (mark, blank) = (Rect::new(9, 100, 14, 10), Rect::new(24, 108, 14, 10));
        let lines = arrange(&[body, mark, blank], &page, &binary_of(&page), true);
        let mut found = lines.layout.lines.clone();
        found.sort_by_key(|r| (r.y, r.x));
        assert_eq!(found, [body, mark, blank]);
        assert!(lines.end_marks.is_empty());
    }

    #[test]
    fn a_frame_that_another_column_reaches_is_not_paired() {
        // 幅 80 のページの 2 つの列 (x 11..29 と 41..59)。左の列の行末の字だけを囲む枠が、右の列の
        // 延ばす範囲 (x 37..63) にもかかる。同じ枠を 2 つの列が取り合うので、どちらも延ばさない
        let mut page = stacked(80, 11, 245, 15);
        let right = stacked(80, 41, 245, 15);
        for (p, &v) in page.data.iter_mut().zip(&right.data) {
            *p = (*p).min(v);
        }
        let (left_body, right_body) = (Rect::new(7, 8, 26, 85), Rect::new(37, 8, 26, 85));
        let shared = Rect::new(9, 100, 31, 10);
        let lines = arrange(
            &[left_body, right_body, shared],
            &page,
            &binary_of(&page),
            true,
        );
        let mut found = lines.layout.lines.clone();
        found.sort_by_key(|r| (r.y, r.x));
        assert_eq!(found, [left_body, right_body, shared]);
        assert!(lines.end_marks.is_empty());
        // 右の列が無ければ、左の列と組になる
        let page = stacked(80, 11, 245, 15);
        let lines = arrange(&[left_body, shared], &page, &binary_of(&page), true);
        assert_eq!(pairs(&lines), [(Rect::new(7, 8, 26, 103), shared)]);
    }

    #[test]
    fn ruby_frames_are_not_paired() {
        // 幅 60 のページの列 (x 21..39) と、行末の字 (x 22..26、y 103..107) だけを囲む枠。ルビの
        // 親子は二値の画像のインクで決まり、行末の字はグレーで探すので、二値の画像にだけ画を足して、
        // 字の枠をルビの子や親にする
        let page = stacked(60, 21, 245, 15);
        let body = Rect::new(17, 8, 26, 85);
        let extended = Rect::new(17, 8, 26, 103);
        let mark = Rect::new(19, 100, 14, 10);
        assert_eq!(
            pairs(&arrange(&[body, mark], &page, &binary_of(&page), true)),
            [(extended, mark)]
        );
        // 字の枠が、左の枠 (x 5..17。延ばす範囲には重ならない) のルビになる。字の枠は行ではないので、
        // 組にせず、列も延ばさない
        let mut binary = binary_of(&page);
        paint(&mut binary, 7..17, 97..113, 0);
        let parent = Rect::new(5, 95, 12, 20);
        let lines = arrange(&[body, mark, parent], &page, &binary, true);
        assert_eq!(lines.layout.lines, [body, parent]);
        assert_eq!(lines.candidates[1].ruby, [mark]);
        assert!(lines.end_marks.is_empty());
        // 字の枠が、右の枠 (x 43..49。延ばす範囲には重ならない) のルビの親になる。組にすると、
        // 字の枠の行と一緒にルビも外れるので、組にしない
        let mut binary = binary_of(&page);
        paint(&mut binary, 26..40, 103..107, 0);
        paint(&mut binary, 43..47, 103..107, 0);
        let (wide, ruby) = (Rect::new(19, 95, 23, 16), Rect::new(43, 98, 6, 14));
        let lines = arrange(&[body, wide, ruby], &page, &binary, true);
        assert_eq!(lines.layout.lines, [body, wide]);
        assert_eq!(lines.candidates[1].ruby, [ruby]);
        assert!(lines.end_marks.is_empty());
    }

    #[test]
    fn a_horizontal_line_is_stretched_to_a_bar_beside_it_and_keeps_its_frame() {
        // 高さ 14 の字が 3 つの行 (x = 80..126、y = 20..34) と、その左の横棒 (x = 64..77)
        let mut page = Plane::from_vec(200, 60, vec![230; 200 * 60]);
        for k in 0..3 {
            paint(&mut page, 80 + 16 * k..94 + 16 * k, 20..34, 30);
        }
        paint(&mut page, 64..77, 26..28, 30);
        let binary = binary_of(&page);
        let frame = Rect::new(77, 17, 52, 20);
        let lines = arrange(&[frame], &page, &binary, false);
        let line = &lines.candidates[0];
        assert_eq!(line.rect, Rect::new(61, 17, 68, 20));
        let shorter = line.unextended.as_ref().unwrap();
        assert_eq!((shorter.rect, shorter.target.cut()), (frame, false));
        assert_eq!(
            shorter.target.bars(),
            Some(Bars {
                leading: Some(Bar::Outside),
                trailing: None
            })
        );
        assert!(lines.end_bars.is_empty());
        // 棒が、棒だけを囲む枠に入っていれば、延ばして、その枠の行と組にする (棒の枠の行を外すかは、
        // 読みで決める)
        let other = Rect::new(60, 22, 18, 10);
        let lines = arrange(&[frame, other], &page, &binary, false);
        let kept: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(kept, [other, Rect::new(61, 17, 68, 20)]);
        assert!(lines.candidates[0].unextended.is_none());
        assert_eq!(lines.candidates[1].unextended.as_ref().unwrap().rect, frame);
        let pair = EndBar {
            line: 1,
            bar: 0,
            trailing: false,
        };
        assert_eq!(lines.end_bars, [pair]);
        // 棒のほかの画も囲む枠に入っていれば、延ばさない (その枠の行が棒を読む)
        let mut marked = page.clone();
        paint(&mut marked, 62..66, 18..20, 30);
        let other = Rect::new(60, 17, 18, 15);
        let lines = arrange(&[frame, other], &marked, &binary_of(&marked), false);
        let kept: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert!(kept.contains(&frame) && kept.contains(&other));
        assert!(lines.candidates.iter().all(|c| c.unextended.is_none()));
        assert!(lines.end_bars.is_empty());
        // 棒の先に、字間の上限までに別の行が続けば、棒は語の中の棒。2 つの行の枠と、棒だけの枠を、
        // 1 つの行にまとめる (読みでは確かめない)
        let mut both = page.clone();
        for k in 0..3 {
            paint(&mut both, 16 * k + 15..16 * k + 29, 20..34, 30);
        }
        let (left, lone) = (Rect::new(12, 17, 52, 20), Rect::new(62, 22, 16, 10));
        let lines = arrange(&[left, frame, lone], &both, &binary_of(&both), false);
        let whole = Rect::new(12, 17, 117, 20);
        let kept: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(kept, [whole]);
        assert!(lines.candidates[0].unextended.is_none() && lines.end_bars.is_empty());
        assert_eq!(lines.layout.detected, [left, frame, lone]);
        assert_eq!(
            lines.layout.joined,
            [BarJoin {
                frame: whole,
                parts: vec![left, frame, lone]
            }]
        );
        assert_eq!(lines.layout.lines, [whole]);
        // 縦書きの列は、横棒では延ばさない
        let mut column = Plane::from_vec(60, 200, vec![230; 60 * 200]);
        for k in 0..5 {
            paint(&mut column, 20..34, 40 + 16 * k..54 + 16 * k, 30);
        }
        paint(&mut column, 4..17, 80..82, 30);
        let binary = binary_of(&column);
        let lines = arrange(&[Rect::new(17, 37, 20, 84)], &column, &binary, false);
        assert_eq!(lines.candidates[0].direction, Direction::Vertical);
        assert!(
            lines.candidates[0]
                .unextended
                .as_ref()
                .is_none_or(|s| s.target.bars().is_none())
        );
    }

    #[test]
    fn a_line_is_stretched_to_an_outlined_bar_and_paired_with_a_frame_over_its_end() {
        // 高さ 14 の字が 3 つの行 (x = 80..126、y = 20..34) と、その右の、縁取りの付いた横棒 (インクの
        // 輪。x = 129..142、y = 24..30。中の面は、インクにならない明るさ)
        let mut page = Plane::from_vec(200, 60, vec![230; 200 * 60]);
        for k in 0..3 {
            paint(&mut page, 80 + 16 * k..94 + 16 * k, 20..34, 30);
        }
        paint(&mut page, 129..142, 24..30, 30);
        paint(&mut page, 131..140, 26..28, 200);
        let binary = binary_of(&page);
        let frame = Rect::new(77, 17, 52, 20);
        let stretched = Rect::new(77, 17, 68, 20);
        let lines = arrange(&[frame], &page, &binary, false);
        let line = &lines.candidates[0];
        assert_eq!(line.rect, stretched);
        let shorter = line.unextended.as_ref().unwrap();
        assert_eq!((shorter.rect, shorter.target.cut()), (frame, false));
        assert!(lines.end_bars.is_empty());
        // 輪を囲む枠が、行の枠の端に重なって、棒の隣の字の縁 (x = 125) も囲む。棒から、ふつうの
        // 字間 (4 列) までの列は、字の縁なので、棒だけの枠として、延ばした行と組にする
        let other = Rect::new(125, 22, 19, 10);
        let lines = arrange(&[frame, other], &page, &binary, false);
        let kept: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(kept, [stretched, other]);
        assert_eq!(lines.candidates[0].unextended.as_ref().unwrap().rect, frame);
        let pair = EndBar {
            line: 0,
            bar: 1,
            trailing: true,
        };
        assert_eq!(lines.end_bars, [pair]);
        // それより内側の字のインク (x = 122 から) も囲む枠と、輪のほかの画も囲む枠なら、延ばさない
        let other = Rect::new(122, 22, 22, 10);
        let lines = arrange(&[frame, other], &page, &binary, false);
        assert!(lines.candidates.iter().all(|c| c.unextended.is_none()));
        assert!(lines.end_bars.is_empty());
        let mut marked = page.clone();
        paint(&mut marked, 134..138, 18..20, 30);
        let other = Rect::new(125, 17, 19, 15);
        let lines = arrange(&[frame, other], &marked, &binary_of(&marked), false);
        assert!(lines.candidates.iter().all(|c| c.unextended.is_none()));
        assert!(lines.end_bars.is_empty());
    }

    #[test]
    fn a_frame_over_the_bars_of_both_ends_is_not_the_frame_of_either_bar() {
        // 字が 1 つの行 (x = 101..105) の両端に、枠が切った棒 (x = 68..100 と 106..138。字の側の
        // 端が太い)。別の枠 (x = 82..124) は、どちらの棒の半分より多くも囲み、中のインクは、どちらの
        // 棒から見ても、棒とその隣の字の縁の列にある
        let mut page = Plane::from_vec(200, 70, vec![230; 200 * 70]);
        paint(&mut page, 101..105, 20..52, 30);
        paint(&mut page, 68..100, 32..34, 30);
        paint(&mut page, 98..100, 34..40, 30);
        paint(&mut page, 106..138, 32..34, 30);
        paint(&mut page, 106..108, 34..40, 30);
        let binary = binary_of(&page);
        let frame = Rect::new(74, 18, 58, 36);
        // 行の枠だけなら、両端の棒まで延ばす
        let lines = arrange(&[frame], &page, &binary, false);
        let shorter = lines.candidates[0].unextended.as_ref().unwrap();
        assert_eq!(
            shorter.target.bars(),
            Some(Bars {
                leading: Some(Bar::Cut),
                trailing: Some(Bar::Cut)
            })
        );
        // 両端の棒を囲む枠があると、どちらの側も延ばさない (その枠と組にもしない)
        let other = Rect::new(82, 34, 42, 6);
        let lines = arrange(&[frame, other], &page, &binary, false);
        assert!(lines.candidates.iter().all(|c| c.unextended.is_none()));
        assert!(lines.end_bars.is_empty());
    }

    #[test]
    fn a_word_split_at_its_bars_is_joined_and_then_stretched_to_the_bar_at_its_end() {
        // 字 (x = 80)・棒・字 (x = 113)・行末の棒。検出の枠は左の字だけで、右の字には、採点で落ちた
        // 成分がかかる
        let mut page = Plane::from_vec(200, 60, vec![230; 200 * 60]);
        paint(&mut page, 80..94, 20..34, 30);
        paint(&mut page, 97..110, 26..28, 30);
        paint(&mut page, 113..127, 20..34, 30);
        paint(&mut page, 130..143, 26..28, 30);
        let binary = binary_of(&page);
        let frame = Rect::new(77, 17, 20, 20);
        let weak = Region {
            rect: Rect::new(110, 17, 20, 20),
            core: Rect::new(116, 23, 8, 8),
            score: 0.3,
        };
        let lines = super::arrange(&[frame], &[weak], &page, None, &binary, false);
        // まとめた枠 (x = 77..130) から、行末の棒まで延ばす。延ばす前の枠は、まとめた枠
        let joined = Rect::new(77, 17, 53, 20);
        let line = &lines.candidates[0];
        assert_eq!(line.rect, Rect::new(77, 17, 69, 20));
        let shorter = line.unextended.as_ref().unwrap();
        assert_eq!((shorter.rect, shorter.target.cut()), (joined, false));
        assert_eq!(
            shorter.target.bars(),
            Some(Bars {
                leading: None,
                trailing: Some(Bar::Outside)
            })
        );
        assert_eq!(lines.layout.detected, [frame]);
        assert_eq!(
            lines.layout.joined,
            [BarJoin {
                frame: joined,
                parts: vec![frame]
            }]
        );
        // 成分が無ければ、もとの枠のまま (棒の先に字が続くので、棒までも延ばさない)
        let lines = arrange(&[frame], &page, &binary, false);
        assert_eq!(lines.candidates[0].rect, frame);
        assert!(lines.candidates[0].unextended.is_none() && lines.layout.joined.is_empty());
        // ルビを返すかどうかで、まとめ方は変わらない
        let with_ruby = super::arrange(&[frame], &[weak], &page, None, &binary, true);
        assert_eq!(with_ruby.candidates[0].rect, Rect::new(77, 17, 69, 20));
    }

    #[test]
    fn a_line_that_ends_with_a_bar_is_stretched_to_the_glyph_beside_it() {
        // 字 (x = 80)・棒 (x = 97..110)・字 (x = 113)。左の枠は棒までを囲み、右の字は別の枠
        let mut page = Plane::from_vec(200, 60, vec![230; 200 * 60]);
        paint(&mut page, 80..94, 20..34, 30);
        paint(&mut page, 97..110, 26..28, 30);
        paint(&mut page, 113..127, 20..34, 30);
        let binary = binary_of(&page);
        let (line, glyph) = (Rect::new(77, 17, 36, 20), Rect::new(110, 17, 20, 20));
        let whole = Rect::new(77, 17, 53, 20);
        // 行を字まで延ばし、延ばす前の枠を残す。字の枠の行は、行のまま残して、組にする
        let lines = arrange(&[line, glyph], &page, &binary, false);
        let rects: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(rects, [whole, glyph]);
        let shorter = lines.candidates[0].unextended.as_ref().unwrap();
        let target = Target::Glyph { trailing: true };
        assert_eq!((shorter.rect, shorter.target), (line, target));
        assert_eq!(lines.candidates[1].unextended, None);
        assert_eq!(lines.end_glyphs, [EndGlyph { line: 0, glyph: 1 }]);
        assert!(lines.end_bars.is_empty() && lines.layout.joined.is_empty());
        assert_eq!(lines.layout.detected, [line, glyph]);
        // 字に、採点で落ちた成分だけがかかるときは、延ばすだけで、組は無い
        let weak = Region {
            rect: glyph,
            core: Rect::new(116, 23, 8, 8),
            score: 0.3,
        };
        let lines = super::arrange(&[line], &[weak], &page, None, &binary, false);
        assert_eq!(lines.candidates.len(), 1);
        assert_eq!(lines.candidates[0].rect, whole);
        let shorter = lines.candidates[0].unextended.as_ref().unwrap();
        assert_eq!((shorter.rect, shorter.target), (line, target));
        assert!(lines.end_glyphs.is_empty());
        // 字に、枠も成分も無ければ、延ばさない
        let lines = arrange(&[line], &page, &binary, false);
        assert_eq!(lines.candidates[0].rect, line);
        assert_eq!(lines.candidates[0].unextended, None);
        // 棒の先が、中の空いた矩形なら、延ばさない (印と見分けられない)
        let mut boxed = page.clone();
        paint(&mut boxed, 115..125, 22..32, 230);
        let lines = arrange(&[line, glyph], &boxed, &binary_of(&boxed), false);
        let rects: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(rects, [line, glyph]);
        assert!(lines.end_glyphs.is_empty());
    }

    #[test]
    fn columns_vertical_frames_and_ruby_are_not_joined_at_bars() {
        // 横書きの本文 (y = 100..120) と、その上のルビ (y = 89..96)、形が縦長の枠と、そのそばの 1 字の枠
        let mut page = Plane::from_vec(400, 200, vec![230; 400 * 200]);
        paint(&mut page, 100..180, 100..120, 30);
        paint(&mut page, 102..158, 89..96, 30);
        paint(&mut page, 300..320, 50..150, 30);
        paint(&mut page, 330..350, 60..80, 30);
        let binary = binary_of(&page);
        let frames = [
            Rect::new(100, 100, 80, 20),
            Rect::new(102, 89, 56, 7),
            Rect::new(300, 50, 20, 100),
            Rect::new(330, 60, 20, 20),
        ];
        let single = |i: usize| columns::Group {
            members: vec![i],
            pitch: None,
        };
        let groups: Vec<_> = (0..4).map(single).collect();
        // 本文は、そばに枠 (右の縦長の枠) があるので、候補。ほかに枠の無いページでは、測らない
        assert_eq!(
            bridgeable(&frames, &groups, &[], &binary),
            [true, false, false, false]
        );
        assert_eq!(
            bridgeable(&frames[..1], &groups[..1], &[], &binary),
            [false]
        );
        let weak = Region {
            rect: Rect::new(190, 100, 30, 20),
            core: Rect::new(196, 104, 18, 12),
            score: 0.3,
        };
        assert_eq!(
            bridgeable(&frames[..1], &groups[..1], &[weak], &binary),
            [true]
        );
        // そばは、上下に重なり、間が、高い方の高さの 3 倍まで
        let far = |x: u32, y: u32| bridges::neighbored(&[frames[0], Rect::new(x, y, 20, 20)], &[]);
        assert_eq!(far(240, 100), [true, true]);
        assert_eq!(far(241, 100), [false, false]);
        assert_eq!(far(190, 120), [false, false]);
        // 列にまとめた枠は、候補にしない
        let mut gathered = groups.clone();
        gathered[0] = columns::Group {
            members: vec![0, 4],
            pitch: Some(20),
        };
        assert!(!bridgeable(&frames, &gathered, &[], &binary)[0]);
    }

    #[test]
    fn bgr_on_white_matches_each_color_and_alpha_pair() {
        for layout in [Layout::Rgba, Layout::Bgra] {
            // どの行 (アルファ) でも各色は全 256 階調を通る。並びの取り違えも検出する。
            let parent = Image::from_fn_u8(259, 258, layout, |x, y, c| {
                [x as u8, (x + 71) as u8, (x + 142) as u8, y as u8][c]
            })
            .unwrap();
            let view = parent.crop(Rect::new(1, 1, 256, 256)).unwrap();
            for img in [view.copy(), view] {
                for marked in [false, true] {
                    // 乗算済みの印だけを付け、色がアルファを超える飽和加算も確かめる。
                    let img = img.with_premultiplied(marked);
                    let bgra = premultiply(&to_layout(&img, Layout::Bgra).unwrap()).unwrap();
                    let expected = Image::from_fn_u8(256, 256, Layout::Bgr, |x, y, c| {
                        let pixel = &bgra.row(y)[4 * x as usize..];
                        pixel[c].saturating_add(255 - pixel[3])
                    })
                    .unwrap();
                    let got = bgr_on_white(&img).unwrap();
                    assert!(
                        got.same_pixels(&expected),
                        "{layout:?}, premultiplied={marked}"
                    );
                    let input = detector_input(&got, 160, 96, Parallelism::Serial).unwrap();
                    let want = input_by_definition(&expected, 160, 96);
                    assert!(
                        input
                            .data()
                            .iter()
                            .zip(want)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn inputs_are_bgr_composited_on_white_at_half_pixel_centers() {
        let fmt = PixelFormat::new(SampleType::U8, Layout::Rgba);
        let img = Image::from_packed(2, 1, fmt, &[255, 0, 0, 255, 0, 0, 0, 0]).unwrap();
        let bgr = bgr_on_white(&img).unwrap();
        let input = detector_input(&bgr, 1, 1, Parallelism::Auto).unwrap();
        assert_eq!(input.shape(), [1, 3, 1, 1]);
        let expected = [
            (128.0 / 255.0 - 0.485) / 0.229,
            (128.0 / 255.0 - 0.456) / 0.224,
            (1.0 - 0.406) / 0.225,
        ];
        assert_eq!(input.data(), expected);
        assert!(!is_page(&img));
    }

    /// 検出モデルの入力の定義どおりの計算。サンプルごとに、横、縦の順に補間し、`f32::round` で丸めて、
    /// 正規化する ([`detector_input`] は、同じ値を、表と、関数を呼ばない丸めで求める)。
    fn input_by_definition(bgr: &Image, width: usize, height: usize) -> Vec<f32> {
        let axis = |src: u32, dst: usize| {
            (0..dst)
                .map(|i| {
                    let p = ((i as f64 + 0.5) * f64::from(src) / dst as f64 - 0.5)
                        .clamp(0.0, f64::from(src - 1));
                    let lo = p as usize;
                    (lo, (lo + 1).min(src as usize - 1), (p - lo as f64) as f32)
                })
                .collect::<Vec<_>>()
        };
        let xs = axis(bgr.width(), width);
        let ys = axis(bgr.height(), height);
        let mut data = vec![0.0; width * height * 3];
        for (y, &(y0, y1, fy)) in ys.iter().enumerate() {
            let (a, b) = (bgr.row(y0 as u32), bgr.row(y1 as u32));
            for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
                for c in 0..3 {
                    let row = |s: &[u8]| {
                        (1.0 - fx) * f32::from(s[3 * x0 + c]) + fx * f32::from(s[3 * x1 + c])
                    };
                    let pixel = ((1.0 - fy) * row(a) + fy * row(b)).round();
                    data[(c * height + y) * width + x] =
                        (pixel / 255.0 - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
                }
            }
        }
        data
    }

    #[test]
    fn inputs_match_the_definition_bit_for_bit_at_every_scale() {
        // 画素ごとに値の違う BGR の画像 (0 と 255 を含む)。縮小、拡大、等倍、縦横で違う倍率、1 画素
        let image = |w: u32, h: u32| {
            Image::from_fn_u8(w, h, Layout::Bgr, |x, y, c| {
                let v = x * 37 + y * 101 + c as u32 * 59 + (x * y) % 7 * 13;
                [0, 255, (v % 256) as u8, (v % 251) as u8][((x + 2 * y) % 4) as usize]
            })
            .unwrap()
        };
        let sizes = [
            ((40, 30), (40, 30)),
            ((40, 30), (32, 32)),
            ((40, 30), (64, 96)),
            ((97, 61), (64, 32)),
            ((33, 77), (96, 32)),
            ((1, 1), (32, 32)),
            ((5, 3), (1, 1)),
            ((64, 45), (64, 44)),
        ];
        for ((w, h), (width, height)) in sizes {
            let bgr = image(w, h);
            let want = input_by_definition(&bgr, width, height);
            for parallelism in [Parallelism::Serial, Parallelism::Auto] {
                let got = detector_input(&bgr, width, height, parallelism).unwrap();
                assert_eq!(got.shape(), [1, 3, height, width]);
                let same = got
                    .data()
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{w}x{h} -> {width}x{height} {parallelism:?}");
            }
        }
        // 幅か高さが 0 の出力は、要素の無い入力になる
        let bgr = image(5, 3);
        for (width, height) in [(0, 32), (32, 0), (0, 0)] {
            for parallelism in [Parallelism::Serial, Parallelism::Auto] {
                let empty = detector_input(&bgr, width, height, parallelism).unwrap();
                assert_eq!(empty.shape(), [1, 3, height, width]);
                assert!(empty.data().is_empty());
            }
        }
    }

    #[test]
    fn nearest_rounds_like_round_for_every_interpolated_value() {
        // 0 以上 255.5 未満の、整数と中間の値のまわり (前後の f32 を含む) と、細かい刻みの値
        let mut values = vec![0.0f32, 0.49999997, 0.5, 0.50000006, 254.5, 255.0, 255.49998];
        for whole in 0..=255u32 {
            for offset in [0.0f32, 0.25, 0.5, 0.75] {
                let v = whole as f32 + offset;
                if v < 255.5 {
                    values.extend([v, f32::from_bits(v.to_bits() + 1)]);
                    if v > 0.0 {
                        values.push(f32::from_bits(v.to_bits() - 1));
                    }
                }
            }
        }
        values.extend((0..=255_000u32).map(|i| i as f32 / 1000.0));
        for v in values {
            assert!((0.0..255.5).contains(&v), "{v}");
            assert_eq!(nearest(v), v.round() as usize, "{v}");
        }
    }

    /// 1 辺 20 の字 (塗りつぶした正方形) を、ページ `page` の `(x, y)` から、送り `pitch` で縦に
    /// `count` 個描く。返すのは、字ごとの検出の枠 (字のまわりに 3 画素の余白)。
    fn glyphs(page: &mut Plane, x: usize, y: usize, pitch: usize, count: usize) -> Vec<Rect> {
        (0..count)
            .map(|k| {
                let top = y + pitch * k;
                for row in top..top + 20 {
                    page.data[row * page.width + x..row * page.width + x + 20].fill(0);
                }
                Rect::new(x as u32 - 3, top as u32 - 3, 26, 26)
            })
            .collect()
    }

    /// 白い、幅 `width`・高さ `height` のページ。
    fn white(width: usize, height: usize) -> Plane {
        Plane::from_vec(width, height, vec![255; width * height])
    }

    /// 行の向き。
    fn directions(lines: &Lines) -> Vec<Direction> {
        lines.candidates.iter().map(|c| c.direction).collect()
    }

    #[test]
    fn single_glyph_frames_stacked_in_a_column_are_read_as_one_vertical_line() {
        let mut page = white(80, 160);
        // 字送りは字の大きさの 1.5 倍。検出は字ごとに正方形の枠を出す
        let frames = glyphs(&mut page, 20, 20, 30, 3);
        for flag in [false, true] {
            let lines = arrange(&frames, &page, &page, flag);
            assert_eq!(lines.layout.lines, [Rect::new(17, 17, 26, 86)]);
            assert_eq!(directions(&lines), [Direction::Vertical]);
            // 診断には、まとめる前の検出の枠が残る
            assert_eq!(lines.layout.detected, frames);
        }
        // 2 つだけの枠は、1 字の横書きの行が 2 つ縦に並んだものと見分けられないので、そのまま
        let lines = arrange(&frames[..2], &page, &page, true);
        assert_eq!(lines.layout.lines, frames[..2]);
        assert_eq!(directions(&lines), [Direction::Horizontal; 2]);
    }

    #[test]
    fn a_single_glyph_frame_joins_the_tall_frame_of_its_column() {
        // 3 字の列。検出は、1 字目に 1 字の枠を、2・3 字目に縦長の枠を出した
        let mut page = white(80, 160);
        let first = glyphs(&mut page, 20, 20, 30, 3)[0];
        let rest = Rect::new(17, 47, 26, 56);
        for frames in [[first, rest], [rest, first]] {
            let lines = arrange(&frames, &page, &page, true);
            assert_eq!(lines.layout.lines, [Rect::new(17, 17, 26, 86)]);
            assert_eq!(directions(&lines), [Direction::Vertical]);
            assert_eq!(lines.layout.detected, frames);
        }
    }

    #[test]
    fn a_gathered_column_is_extended_to_its_end_mark_at_its_own_pitch() {
        // 字送り 30 の 4 字の列 (字の幅 18)。検出は字ごとに枠を出し、次の升目の左下の句読点
        // (y 143..147) には枠を出さない。升目の周期は、字の幅の 7/5 倍を超える
        let mut page = white(40, 200);
        for k in 0..4 {
            for row in 12 + 30 * k..29 + 30 * k {
                page.data[row * 40 + 11..row * 40 + 29].fill(0);
            }
        }
        for row in 143..147 {
            page.data[row * 40 + 12..row * 40 + 16].fill(0);
        }
        let frames: Vec<_> = (0..4).map(|k| Rect::new(8, 9 + 30 * k, 24, 23)).collect();
        let lines = arrange(&frames, &page, &page, true);
        assert_eq!(lines.candidates.len(), 1);
        let line = &lines.candidates[0];
        assert_eq!(line.direction, Direction::Vertical);
        let shorter = line.unextended.as_ref().map(|s| s.rect);
        assert_eq!(shorter, Some(Rect::new(8, 9, 24, 113)));
        assert!(line.rect.bottom() >= 147);
    }

    #[test]
    fn two_single_glyph_frames_join_when_a_column_stands_beside_them() {
        let mut page = white(140, 160);
        let pair = glyphs(&mut page, 90, 20, 30, 2);
        // 左の 4 字の列には、検出が 1 つの縦長の枠を出した
        glyphs(&mut page, 30, 20, 30, 4);
        let column = Rect::new(27, 17, 26, 116);
        let lines = arrange(&[pair[0], pair[1], column], &page, &page, true);
        // 縦書きは右の列から読む
        assert_eq!(lines.layout.lines, [Rect::new(87, 17, 26, 56), column]);
        assert_eq!(directions(&lines), [Direction::Vertical; 2]);
    }

    #[test]
    fn labels_of_a_table_and_glyphs_in_a_grid_stay_lines_of_their_own() {
        // 1 字のラベルの右に、値 (横長の枠) が並ぶ表
        let mut page = white(140, 160);
        let mut frames = glyphs(&mut page, 20, 20, 30, 3);
        for k in 0..3 {
            for row in 22 + 30 * k..38 + 30 * k {
                page.data[row * 140 + 60..row * 140 + 100].fill(0);
            }
            frames.push(Rect::new(57, 19 + 30 * k as u32, 46, 22));
        }
        let lines = arrange(&frames, &page, &page, true);
        assert_eq!(lines.layout.lines.len(), 6);
        assert_eq!(directions(&lines), [Direction::Horizontal; 6]);
        // 升目に並んだ字 (3 × 3。横と縦の送りが同じ)
        let mut page = white(140, 160);
        let frames: Vec<_> = (0..3)
            .flat_map(|column| glyphs(&mut page, 20 + 30 * column, 20, 30, 3))
            .collect();
        let lines = arrange(&frames, &page, &page, true);
        assert_eq!(lines.layout.lines.len(), 9);
        assert_eq!(directions(&lines), [Direction::Horizontal; 9]);
    }

    #[test]
    fn ink_between_two_frames_ends_the_column() {
        // 1 字目と 2 字目の間 (y 41..47) に、罫線 (y 44) がある
        let mut page = white(80, 160);
        let frames = glyphs(&mut page, 20, 20, 30, 4);
        page.data[44 * 80 + 10..44 * 80 + 50].fill(0);
        let lines = arrange(&frames, &page, &page, true);
        let mut found = lines.layout.lines.clone();
        found.sort_by_key(|r| r.y);
        assert_eq!(found, [frames[0], Rect::new(17, 47, 26, 86)]);
    }

    #[test]
    fn frames_of_ruby_are_not_gathered_into_a_column() {
        // 4 字の本文の列 (検出は縦長の枠を 1 つ) と、その右の 3 字のルビ (字ごとの枠)
        let mut page = white(80, 140);
        glyphs(&mut page, 20, 20, 24, 4);
        let body = Rect::new(17, 17, 26, 98);
        let ruby: Vec<_> = (0..3)
            .map(|k| {
                for row in 30 + 10 * k..38 + 10 * k {
                    page.data[row * 80 + 44..row * 80 + 52].fill(0);
                }
                Rect::new(42, 28 + 10 * k as u32, 12, 12)
            })
            .collect();
        let frames = [body, ruby[0], ruby[1], ruby[2]];
        let lines = arrange(&frames, &page, &page, true);
        assert_eq!(lines.layout.lines, [body]);
        assert_eq!(lines.candidates[0].ruby, ruby);
    }

    /// 横 200・縦 120 のページの中の面 (y 20..110、x `left`..190) に、字 (`(行, 列, 縦画の幅)`。字ごとに、
    /// 左右の端の縦画を描く) を描いたグレーの面と、ページの極性の二値の面 (面の地がインク、面の字は
    /// インクでない)。`dark_panel` なら、明るいページ (250) の中の暗い面 (24) の明るい字 (240)。偽なら、
    /// 暗いページ (24) の中の明るい面 (250) の暗い字 (20)。
    fn paneled(
        left: usize,
        glyphs: &[(Range<usize>, Range<usize>, usize)],
        dark_panel: bool,
    ) -> (Plane, Plane) {
        let (width, height) = (200, 120);
        let (page, ground, ink) = if dark_panel {
            (250, 24, 240)
        } else {
            (24, 250, 20)
        };
        let mut gray = Plane::from_vec(width, height, vec![page; width * height]);
        let mut binary = Plane::from_vec(width, height, vec![255; width * height]);
        for y in 20..110 {
            gray.data[y * width + left..y * width + 190].fill(ground);
            binary.data[y * width + left..y * width + 190].fill(0);
        }
        for (rows, columns, stroke) in glyphs {
            for y in rows.clone() {
                for x in columns.clone() {
                    if x < columns.start + stroke || x >= columns.end - stroke {
                        gray.data[y * width + x] = ink;
                        binary.data[y * width + x] = 255;
                    }
                }
            }
        }
        (gray, binary)
    }

    /// 本文 (y 64..80、x 30..172。字の幅 14、間 2、縦画の幅 3) と、そのルビ (y 52..60。字の幅 7、
    /// 間 1、縦画の幅 1)。4 字のルビ (x 46..78) と、2 字のルビ (x 110..126)。
    fn line_with_ruby() -> Vec<(Range<usize>, Range<usize>, usize)> {
        let mut glyphs: Vec<_> = (30..174)
            .step_by(16)
            .map(|x| (64..80, x..x + 14, 3))
            .collect();
        glyphs.extend((46..78).step_by(8).map(|x| (52..60, x..x + 7, 1)));
        glyphs.extend((110..126).step_by(8).map(|x| (52..60, x..x + 7, 1)));
        glyphs
    }

    #[test]
    fn a_ruby_in_a_panel_of_the_other_shade_is_attached_to_its_line() {
        // 明暗が逆の面の中の、本文の枠と、2 つのルビの枠。4 字のルビの枠は、自分で極性を決める。2 字の
        // ルビの枠 (長手が太さの 2 倍に届かない) は、位置から決まる親の候補 (本文の枠) の極性を借りる
        let frames = [
            Rect::new(26, 61, 152, 22),
            Rect::new(43, 49, 38, 14),
            Rect::new(107, 49, 22, 14),
        ];
        for dark_panel in [true, false] {
            let (mut gray, binary) = paneled(10, &line_with_ruby(), dark_panel);
            // 2 字のルビと本文の間の余白 (y 60..64) の 1 行に、字の端のにじみ (地から少し離れた明るさ)。
            // 地でない画素だが、字の側には入らないので、面の地が続く余白とみなす
            let blur = if dark_panel { 80 } else { 190 };
            gray.data[62 * 200 + 110..62 * 200 + 126].fill(blur);
            for vertical in [false, true] {
                let (lines, found, expected) =
                    arranged_in(&gray, &binary, None, &frames, &frames, vertical, true);
                assert_eq!(lines, [expected[0]], "{dark_panel} {vertical}");
                assert_eq!(found, [expected[1..].to_vec()], "{dark_panel} {vertical}");
                // ルビを返さないときも、ルビの枠は本文から外す
                let (lines, found, _) =
                    arranged_in(&gray, &binary, None, &frames, &frames, vertical, false);
                assert_eq!(lines, [expected[0]], "{dark_panel} {vertical}");
                assert_eq!(found, [vec![]], "{dark_panel} {vertical}");
            }
        }
    }

    #[test]
    fn a_ruby_cut_by_the_frame_of_its_line_in_a_panel_of_the_other_shade_is_taken_from_the_band() {
        // 本文 (y 64..80) の上の 7 字のルビ (y 50..58、x 40..95) の下の 2 行を、本文の枠 (y 56 から) が
        // 含む。帯のルビの字は、枠の外まで、本文の枠と同じ極性で測る
        let mut glyphs: Vec<_> = (30..174)
            .step_by(16)
            .map(|x| (64..80, x..x + 14, 3))
            .collect();
        glyphs.extend((40..96).step_by(8).map(|x| (50..58, x..x + 7, 1)));
        let frame = Rect::new(26, 56, 152, 28);
        let expected = [Rect::new(26, 58, 152, 26), Rect::new(40, 50, 55, 8)];
        for dark_panel in [true, false] {
            let (gray, binary) = paneled(10, &glyphs, dark_panel);
            for vertical in [false, true] {
                let (lines, found, expected) =
                    arranged_in(&gray, &binary, None, &[frame], &expected, vertical, true);
                assert_eq!(lines, [expected[0]], "{dark_panel} {vertical}");
                assert_eq!(found, [vec![expected[1]]], "{dark_panel} {vertical}");
            }
        }
    }

    #[test]
    fn frames_across_the_edge_of_a_panel_are_neither_attached_nor_cut() {
        // 面 (x 30 から) の左の端を、本文の枠 (x 26 から) がまたぐ。本文の枠は地が決まらず、ページの
        // 二値の画像のまま測る。面の中のルビの枠は、測り方の違う本文の枠には付けず、本文の枠も切らない
        let frames = [
            Rect::new(26, 61, 152, 22),
            Rect::new(43, 49, 38, 14),
            Rect::new(107, 49, 22, 14),
        ];
        let mut sorted = frames.to_vec();
        sorted.sort_by_key(|r| (r.y, r.x));
        for dark_panel in [true, false] {
            let (gray, binary) = paneled(30, &line_with_ruby(), dark_panel);
            let (mut lines, found, _) =
                arranged_in(&gray, &binary, None, &frames, &frames, false, true);
            lines.sort_by_key(|r| (r.y, r.x));
            assert_eq!(lines, sorted, "{dark_panel}");
            assert!(found.iter().all(Vec::is_empty), "{dark_panel}");
        }
    }

    #[test]
    fn frames_on_a_page_without_panels_are_measured_on_the_page_ink() {
        // ふつうのページの、ルビ付きの行、罫線 (幅 2) で囲んだ行、太い字に詰めた行。どの枠も、極性を
        // 決め直さない (ページの二値の画像で測る。いまと同じ)
        let mut ink = text(64..80, 30..174);
        ink.extend([(52..60, 46..78), (52..60, 110..126)]);
        ink.extend([
            (84..86, 26..178),
            (106..108, 26..178),
            (84..108, 26..28),
            (84..108, 176..178),
        ]);
        ink.extend(text(88..104, 30..174));
        let page = inked(200, 120, &ink);
        let frames = [
            Rect::new(26, 61, 152, 22),
            Rect::new(43, 49, 38, 14),
            Rect::new(107, 49, 22, 14),
            Rect::new(26, 84, 152, 24),
            Rect::new(30, 88, 142, 16),
        ];
        let dirs = order::directions(&frames);
        let inks = polarity::Inks::new(&page, &page, &frames, &dirs);
        for k in 0..frames.len() {
            assert!(std::ptr::eq(inks.plane(&page, k), &page), "{k}");
        }
    }

    #[test]
    fn a_heading_ruled_off_from_its_value_in_a_panel_of_the_other_shade_stays_a_line() {
        // 明暗が逆の面の中の、小見出し (字の高さ 10、y 40..50、x 60..106。枠の高さ 17) と、そのすぐ下の
        // 大きな値 (字の高さ 20、y 58..78、x 30..172。枠の高さ 26)。字の間の縦の空き (8) の中ほど (y 54) を、
        // 1 画素の罫線 (x 30..172) が区切る。見出しはルビの位置と大きさに合うが、間の罫線はルビでない
        // 根拠なので、親子にせず、どちらも行に残す
        let mut glyphs: Vec<_> = (60..106)
            .step_by(12)
            .map(|x| (40..50, x..x + 10, 2))
            .collect();
        glyphs.extend((30..174).step_by(16).map(|x| (58..78, x..x + 14, 3)));
        let rule = (54..55, 30..172, 71);
        let frames = [Rect::new(56, 37, 54, 17), Rect::new(26, 55, 152, 26)];
        for dark_panel in [true, false] {
            let ruled = [glyphs.clone(), vec![rule.clone()]].concat();
            let (gray, binary) = paneled(10, &ruled, dark_panel);
            for vertical in [false, true] {
                for include_ruby in [true, false] {
                    let (lines, found, expected) = arranged_in(
                        &gray,
                        &binary,
                        None,
                        &frames,
                        &frames,
                        vertical,
                        include_ruby,
                    );
                    assert_eq!(lines, expected, "{dark_panel} {vertical} {include_ruby}");
                    assert_eq!(
                        found,
                        [vec![], vec![]],
                        "{dark_panel} {vertical} {include_ruby}"
                    );
                }
            }
            // 罫線が無ければ、見出しは値のルビの位置と大きさに合い、値に付く (面の地がページと同じ
            // ページと同じ)
            let (gray, binary) = paneled(10, &glyphs, dark_panel);
            for vertical in [false, true] {
                let (lines, found, expected) =
                    arranged_in(&gray, &binary, None, &frames, &frames, vertical, true);
                assert_eq!(lines, [expected[1]], "{dark_panel} {vertical}");
                assert_eq!(found, [vec![expected[0]]], "{dark_panel} {vertical}");
            }
        }
    }

    #[test]
    fn each_frame_in_a_panel_of_the_other_shade_is_measured_in_its_own_window() {
        // 暗い面 (24) の中の、白い本文 (240) と、薄い灰色のルビ (120)。本文の枠のしきい値では、ルビの画は
        // 面の地になる。本文の枠の窓はルビの枠に重なるが、ルビの枠は自分の窓 (自分のしきい値) で測るので、
        // 枠の順に依らず、ルビは本文に付く
        let (width, height) = (200, 120);
        let mut gray = Plane::from_vec(width, height, vec![250; width * height]);
        let mut binary = Plane::from_vec(width, height, vec![255; width * height]);
        let mut fill = |rows: Range<usize>, columns: Range<usize>, value: u8| {
            for y in rows {
                for x in columns.clone() {
                    gray.data[y * width + x] = value;
                    binary.data[y * width + x] = if value < 128 { 0 } else { 255 };
                }
            }
        };
        fill(20..110, 10..190, 24);
        for x in (30..174).step_by(16) {
            fill(64..80, x..x + 3, 240);
            fill(64..80, x + 11..x + 14, 240);
        }
        for x in (46..78).step_by(8) {
            fill(52..60, x..x + 1, 120);
            fill(52..60, x + 6..x + 7, 120);
        }
        let (body, ruby) = (Rect::new(26, 61, 152, 22), Rect::new(43, 49, 38, 14));
        for frames in [[body, ruby], [ruby, body]] {
            let lines = arrange(&frames, &gray, &binary, true);
            assert_eq!(lines.layout.lines, [body], "{frames:?}");
            let found: Vec<_> = lines.candidates.iter().map(|c| c.ruby.clone()).collect();
            assert_eq!(found, [vec![ruby]], "{frames:?}");
        }
    }

    #[test]
    fn the_ruby_of_a_band_at_the_head_of_a_line_in_a_panel_of_the_other_shade_stays_on_its_ink() {
        // a_ruby_cut_by_the_frame_of_its_line_in_a_panel_of_the_other_shade_is_taken_from_the_band の
        // ルビを、行頭の左 (x 28 から。枠は x 26 から) に寄せた形。帯の連なりは、長手にも帯の太さ (8)
        // だけ枠の外まで探す。枠の外の面の地を、インクとしてつながない
        let mut glyphs: Vec<_> = (30..174)
            .step_by(16)
            .map(|x| (64..80, x..x + 14, 3))
            .collect();
        glyphs.extend((28..84).step_by(8).map(|x| (50..58, x..x + 7, 1)));
        let frame = Rect::new(26, 56, 152, 28);
        let expected = [Rect::new(26, 58, 152, 26), Rect::new(28, 50, 55, 8)];
        for dark_panel in [true, false] {
            let (gray, binary) = paneled(10, &glyphs, dark_panel);
            for vertical in [false, true] {
                let (lines, found, expected) =
                    arranged_in(&gray, &binary, None, &[frame], &expected, vertical, true);
                assert_eq!(lines, [expected[0]], "{dark_panel} {vertical}");
                assert_eq!(found, [vec![expected[1]]], "{dark_panel} {vertical}");
            }
        }
    }
}
