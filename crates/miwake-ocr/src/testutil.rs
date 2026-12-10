//! 試験の共通の部品。
//!
//! 試験のモデルは、miwake-nn の試験用の小さな文字認識モデル (`miwake-nn/tests/data/tiny.mwk`)。
//! 同じファイルを読み、写しは持たない (作り直す手順は miwake-nn の `tests/common/mod.rs` にある)。
//! 入力は `[1, 3, 8, W]` (W は 8〜64 の 8 の倍数)、出力は確率で、クラスは blank・`a`・`あ`・国旗
//! 1 つ・空白。重みは試験用の値なので、読んだ文字列に意味は無い。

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
