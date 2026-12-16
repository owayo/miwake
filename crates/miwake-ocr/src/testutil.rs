//! 試験の共通の部品。
//!
//! 試験のモデルは、miwake-nn の試験用の小さな文字認識モデル (`miwake-nn/tests/data/tiny.mwk`)。
//! 同じファイルを読み、写しは持たない (作り直す手順は miwake-nn の `tests/common/mod.rs` にある)。
//! 入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は確率で、クラスは blank・`a`・`あ`・国旗
//! 1 つ・空白。重みは試験用の値なので、読んだ文字列に意味は無い。

use std::ops::Range;

use miwake_core::{Rect, Result};
use miwake_nn::Model;
use serde_json::Value;

use crate::classes::Classes;
use crate::layout::Candidate;
use crate::plane::Plane;
use crate::{Direction, Engine};

const TINY: &[u8] = include_bytes!("../../miwake-nn/tests/data/tiny.mwk");

/// 試験のモデル。
pub fn tiny_model() -> Model {
    Model::from_bytes(TINY).expect("the tiny model loads")
}

/// meta を書き換えた試験のモデル。
pub fn tiny_with(edit: impl FnOnce(&mut Value)) -> Result<Model> {
    Model::from_bytes(container::edit_meta(TINY, edit))
}

/// 試験のモデルのエンジン。
pub fn tiny_engine() -> Engine {
    Engine::new(tiny_model()).expect("the tiny model is a recognition model")
}

/// 画素 `(x, y)` の値が `f(x, y)` の面。
pub fn plane(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Plane {
    Plane::from_vec(
        w,
        h,
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect(),
    )
}

/// 面 `page` の矩形 `(x の範囲, y の範囲)` を、値 `value` で塗る。
pub fn paint(page: &mut Plane, xs: Range<usize>, ys: Range<usize>, value: u8) {
    for y in ys {
        page.data[y * page.width + xs.start..y * page.width + xs.end].fill(value);
    }
}

/// 暗い画素 (128 未満) をインクにした、ページの二値の画像。
pub fn binary_of(page: &Plane) -> Plane {
    page.map(|v| if v < 128 { 0 } else { 255 })
}

/// 幅 `width`・高さ `height`、地 `ground` のページの (`x`, `y`) に、面 `panel` を置く。
pub fn on_page(
    panel: &Plane,
    (width, height): (usize, usize),
    ground: u8,
    (x, y): (usize, usize),
) -> Plane {
    let mut page = Plane::from_vec(width, height, vec![ground; width * height]);
    for row in 0..panel.height {
        let start = (y + row) * width + x;
        page.data[start..start + panel.width].copy_from_slice(panel.row(row));
    }
    page
}

/// 幅 `width`・高さ `height` の矩形いっぱいの、線幅 `stroke` の箱の字 (地 245、画 15)。`name` は
/// 口・日・目・田 (日と田は中ほどに横棒、目は横棒が 2 本、田は縦棒も)。
pub fn boxed(name: char, width: usize, height: usize, stroke: usize) -> Plane {
    let bars = match name {
        '日' | '田' => vec![(height - stroke) / 2],
        '目' => vec![height / 3 - stroke / 2, 2 * height / 3 - stroke / 2],
        _ => vec![],
    };
    let pole = (name == '田').then_some((width - stroke) / 2);
    let mut p = Plane::from_vec(width, height, vec![245; width * height]);
    for (x, y) in (0..width).flat_map(|x| (0..height).map(move |y| (x, y))) {
        let edge = x.min(y).min(width - 1 - x).min(height - 1 - y) < stroke;
        let bar = bars.iter().any(|&bar| (bar..bar + stroke).contains(&y));
        if edge || bar || pole.is_some_and(|pole| (pole..pole + stroke).contains(&x)) {
            p.data[y * width + x] = 15;
        }
    }
    p
}

/// 升目の中の字 ([`draw_column`])。升目は幅 20・高さ 20。
#[derive(Clone, Copy, PartialEq)]
pub enum Glyph {
    /// 升目を埋める字
    Full,
    /// 升目を埋める字の輪郭 (線幅 2 の箱。画でできた字)
    Frame,
    /// 縦書き用の字形の句読点 (升目の右上)
    High,
    /// 横書きの位置の全角の句読点 (升目の左下)
    Low,
    /// 半角の句読点 (升目の下の中央)
    Mid,
    /// 升目の左下から、下の境を 4 画素越えて払う読点
    Hang,
    /// 上下に並ぶ 2 つの点 (コロン)
    Colon,
    /// 字の無い升目
    Blank,
    /// 升目の上と下に 1 つずつある点 (升目の周期の半分の間隔で並ぶ点線)
    Dots,
    /// 升目を横切る罫
    Rule,
    /// 縦書き用の字形の始めかぎかっこ (升目の下半分にある横長の字。右上に角)
    Bracket,
}

/// 升目を上から並べた縦書きの列を、大きさ `size` (幅, 高さ) の面の `origin` (左, 上) から描く。地は
/// `paper`、字は `ink`。升目の境は 20 行ごと。[`Glyph::Hang`] は升目の下の境を 4 画素越えるので、
/// 最後の升目に置くときは、その分の高さが面に要る。
pub fn draw_column(
    glyphs: &[Glyph],
    size: (usize, usize),
    origin: (usize, usize),
    paper: u8,
    ink: u8,
) -> Plane {
    let ((width, height), (left, top)) = (size, origin);
    let mut page = Plane::from_vec(width, height, vec![paper; width * height]);
    // 升目 `cell` の中の矩形 (升目の左上からの x と y の範囲) を塗る
    let mut fill = |cell: usize, xs: Range<usize>, ys: Range<usize>| {
        let (x, y) = (left, top + 20 * cell);
        paint(
            &mut page,
            x + xs.start..x + xs.end,
            y + ys.start..y + ys.end,
            ink,
        );
    };
    for (cell, glyph) in glyphs.iter().enumerate() {
        match glyph {
            Glyph::Full => fill(cell, 1..19, 2..19),
            Glyph::Frame => {
                fill(cell, 1..19, 2..4);
                fill(cell, 1..19, 17..19);
                fill(cell, 1..3, 4..17);
                fill(cell, 17..19, 4..17);
            }
            Glyph::High => fill(cell, 14..18, 2..6),
            Glyph::Low => fill(cell, 2..6, 13..17),
            Glyph::Mid => fill(cell, 8..11, 14..17),
            Glyph::Hang => fill(cell, 2..6, 14..24),
            Glyph::Colon => {
                fill(cell, 8..11, 8..11);
                fill(cell, 8..11, 13..16);
            }
            Glyph::Blank => {}
            Glyph::Dots => {
                fill(cell, 2..5, 3..6);
                fill(cell, 2..5, 13..16);
            }
            Glyph::Rule => fill(cell, 0..20, 14..16),
            Glyph::Bracket => {
                fill(cell, 3..17, 10..12);
                fill(cell, 15..17, 10..18);
            }
        }
    }
    page
}

/// バイト列の FNV-1a (64 bit)。入力面の画素やモデルの入力の値を、1 つの値で固定する。
pub fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// 候補の矩形 `(x, y, 幅, 高さ)` と、入力面の `(幅, 高さ, 画素の FNV-1a)`。入力面が無ければ
/// `(0, 0, 0)`。
pub type Seen = ((u32, u32, u32, u32), (usize, usize, u64));

/// 候補を、試験で比べる値にする。
pub fn seen(candidate: &Candidate) -> Seen {
    let r = candidate.rect;
    let input = candidate.normalized.as_ref().map_or((0, 0, 0), |n| {
        (n.width, n.height, fnv(n.data.iter().copied()))
    });
    ((r.x, r.y, r.width, r.height), input)
}

/// グループごとの [`seen`]。
pub fn seen_groups(groups: &[Vec<Candidate>]) -> Vec<Vec<Seen>> {
    groups
        .iter()
        .map(|group| group.iter().map(seen).collect())
        .collect()
}

/// 入力面を持たない横書きの行 (ページの射影で見つけた行に当たる)。
pub fn projected(rect: Rect) -> Candidate {
    Candidate {
        rect,
        direction: Direction::Horizontal,
        ruby: Vec::new(),
        normalized: None,
        unextended: None,
    }
}

/// 明るい面 (224) の帯 (160 × 48) の画素。両段にまたがる 3 つの数字、その右の上下 2 段の単位、
/// 右端の 1 字がある。数字と 1 字は 9 × 20 の枠で、外側の 1 画素が濃く (30)、内側の 1 画素が薄い
/// (120)。単位は濃い縦線の列で、上の段は幅 22、下の段は幅 21。
pub fn stacked_unit(x: usize, y: usize) -> u8 {
    let frame = |left: usize| {
        if !(left..left + 9).contains(&x) || !(14..34).contains(&y) {
            return None;
        }
        match (x - left).min(left + 8 - x).min(y - 14).min(33 - y) {
            0 => Some(30),
            1 => Some(120),
            _ => None,
        }
    };
    let unit = (61..85).contains(&x)
        && (((14..22).contains(&y) && (x - 61) % 6 < 4)
            || ((26..34).contains(&y) && (x - 61) % 6 < 3));
    [20, 32, 44, 91]
        .into_iter()
        .find_map(frame)
        .unwrap_or(if unit { 30 } else { 224 })
}

/// 帯の左上がページの `(12, 9)` にあるとき、[`stacked_unit`] から無彩色の面の検出が取り出す
/// ラベル。数字は 1 つのラベルのまま、単位は段ごと、1 字は単位の右に残る。
pub const STACKED_UNIT_LABELS: [Seen; 4] = [
    ((32, 23, 33, 20), (47, 20, 0x8fcf_f7d0_2975_6983)),
    ((73, 23, 22, 8), (84, 36, 0xbfe6_1c14_ffa3_095d)),
    ((73, 35, 21, 8), (81, 36, 0xe013_2ca9_2e2f_c7f1)),
    ((103, 23, 9, 20), (23, 20, 0x9ef5_fd96_6e01_0103)),
];

/// blank (ID 0) と `chars` のクラスの表。
pub fn classes(chars: &[&str]) -> Classes {
    Classes::from_labels(
        std::iter::once(None).chain(chars.iter().map(|c| Some(*c))),
        0,
    )
}

/// フレームごとに、`ids` のクラスを `hi`、ほかを `lo` にした値。
pub fn one_hot(ids: &[usize], class_count: usize, hi: f32, lo: f32) -> Vec<f32> {
    ids.iter()
        .flat_map(|&id| (0..class_count).map(move |c| if c == id { hi } else { lo }))
        .collect()
}

#[path = "../../miwake-nn/tests/common/container.rs"]
mod container;
