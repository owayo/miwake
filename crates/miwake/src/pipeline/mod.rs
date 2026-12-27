//! Pipeline: 画像を 1 枚受け取り 1 枚返す操作の列。
//!
//! 結果は、同じ操作を即時のメソッド ([`ImageExt`](crate::ImageExt)) で先頭から順に呼んだ
//! ものと画素まで同じになる。乗算済みでない `u8` 画像で、同じチャネルを指定した階調操作が
//! 続くときは、各段で整数に丸めた対応表を合成し、画像を 1 回だけ走査する。自動レベルなど
//! 画像の統計を使う操作はまとめない。矩形や円の描画が続くときは、最初の図形でだけ
//! 入力の全行を写し、後の図形は同じバッファに順に描く。
//!
//! 載る操作は、画像 1 枚と保存できる引数から画像 1 枚を返すものだけ (`crop`、`resize`、
//! `gray`、`levels` など)。画像ではない値を返すもの (`find`、`stats`、`histogram`)、
//! 入出力 (`save`)、画像を複数扱うもの (`split`、`merge`)、矩形も返す `trim` は載らない。
//!
//! ```
//! use miwake::ResizeOptions;
//! use miwake::prelude::*;
//!
//! # fn main() -> miwake::Result<()> {
//! let img = Image::from_fn_u8(64, 48, Layout::Rgb, |x, y, c| (x + y + c as u32) as u8)?;
//! let recipe = Pipeline::new()
//!     .gray()
//!     .resize(&ResizeOptions::width(32)?)
//!     .invert();
//! let out = recipe.run(&img)?;
//! let by_hand = img.gray()?.resize(&ResizeOptions::width(32)?)?.invert()?;
//! assert!(out.same_pixels(&by_hand));
//! # Ok(())
//! # }
//! ```

#[path = "../generated/pipeline_op.rs"]
mod op;
mod tone;
#[cfg(feature = "json")]
mod wire;

use miwake_core::{Error, Image, Result};
use miwake_ops::draw::Drawing;

pub use op::Op;

fn at_op(i: usize, op: &Op) -> impl FnOnce(Error) -> Error {
    move |e| e.with_context(format!("ops[{i}].{}", op.name()))
}

/// Pipeline の JSON (版 1) の JSON Schema (draft 2020-12)。
///
/// `cargo xtask codegen` が操作の宣言から生成したもの。[`Pipeline::from_json`] は、この
/// Schema が表す形だけを受け付ける。
pub const JSON_SCHEMA_V1: &str = include_str!("../generated/pipeline_v1.schema.json");

/// 画像を 1 枚受け取り 1 枚返す操作の列。
///
/// 操作を足すメソッドは、即時のメソッドと同じ名前と引数を取り、自身を返す
/// (`Pipeline::new().gray().invert()`)。引数の検査は実行のときに、即時のメソッドと同じ関数が
/// 行う。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pipeline {
    ops: Vec<Op>,
}

impl Pipeline {
    /// 空の Pipeline。
    pub fn new() -> Pipeline {
        Pipeline::default()
    }

    /// 操作の列。
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// 操作の列を取り出す。
    pub fn into_ops(self) -> Vec<Op> {
        self.ops
    }

    /// 操作の数。
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// 操作が無いかどうか。
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// 末尾に操作を足す。
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
    }

    /// 末尾に操作を足したものを返す。
    pub fn then(mut self, op: Op) -> Pipeline {
        self.ops.push(op);
        self
    }

    /// `input` に操作を順に当てる。操作が無ければ `input` を (複製して) そのまま返す。
    ///
    /// 失敗したら、元のエラーの種類のまま、文に操作の位置と名前 (`ops[2].resize: ...`) を
    /// 添えて返す ([`Error::Context`](miwake_core::Error::Context))。
    pub fn run(&self, input: &Image) -> Result<Image> {
        let mut img = input.clone();
        let mut i = 0;
        while let Some(op) = self.ops.get(i) {
            if let Some((out, count)) = tone::run(&img, &self.ops[i..], i)? {
                img = out;
                i += count;
            } else if matches!(op, Op::DrawRect { .. } | Op::DrawCircle { .. }) {
                let mut drawing = Drawing::new(&img);
                for op in &self.ops[i..] {
                    match op {
                        Op::DrawRect {
                            rect,
                            color,
                            thickness,
                        } => drawing.rect(*rect, color, *thickness),
                        Op::DrawCircle {
                            center,
                            radius,
                            color,
                            thickness,
                        } => drawing.circle(*center, *radius, color, *thickness),
                        _ => break,
                    }
                    .map_err(at_op(i, op))?;
                    i += 1;
                }
                img = drawing.into_image();
            } else {
                img = op.apply(&img).map_err(at_op(i, op))?;
                i += 1;
            }
        }
        Ok(img)
    }

    /// JSON (版 1) から作る (feature `json`)。
    ///
    /// 形は `{"version": 1, "ops": [{"op": "gray"}, {"op": "resize", "width": 320}]}`。
    /// 省略した値は版 1 で決めた既定値になるので、保存したレシピの意味は Rust の型の既定値が
    /// 変わっても変わらない。次はエラーになる。
    ///
    /// - `version` が無いか整数でない ([`ErrorKind::InvalidArgument`](miwake_core::ErrorKind))、
    ///   1 以外の整数 ([`ErrorKind::UnsupportedFormat`](miwake_core::ErrorKind))。
    /// - 未知の `op`、未知のキー (引数の無い操作でも)、必須の値の欠け、null を許さない値の
    ///   null、型の違い、キーの重複、オブジェクトの代わりの配列 (`InvalidArgument`)。文には
    ///   位置 (`ops[1]: ...`) を添える。
    /// - 操作を作るときの検査 (`resize` の幅が 0 など) の失敗。文には位置と名前
    ///   (`ops[1].resize: ...`) を添える。
    #[cfg(feature = "json")]
    pub fn from_json(text: &str) -> Result<Pipeline> {
        wire::from_json(text).map(|ops| Pipeline { ops })
    }

    /// JSON (版 1) にする (feature `json`)。既定値も含めてすべての値を書く (省略と null が
    /// 同じ意味の値は、値があるときだけ書く)。有限でない数 (NaN、無限大) は JSON に書けない
    /// ので、エラーになる。
    #[cfg(feature = "json")]
    pub fn to_json(&self) -> Result<String> {
        wire::to_json(&self.ops, false)
    }

    /// 字下げした JSON (版 1) にする (feature `json`)。
    #[cfg(feature = "json")]
    pub fn to_json_pretty(&self) -> Result<String> {
        wire::to_json(&self.ops, true)
    }
}

impl From<Vec<Op>> for Pipeline {
    fn from(ops: Vec<Op>) -> Pipeline {
        Pipeline { ops }
    }
}

impl FromIterator<Op> for Pipeline {
    fn from_iter<I: IntoIterator<Item = Op>>(iter: I) -> Pipeline {
        Pipeline {
            ops: iter.into_iter().collect(),
        }
    }
}

impl Extend<Op> for Pipeline {
    fn extend<I: IntoIterator<Item = Op>>(&mut self, iter: I) {
        self.ops.extend(iter);
    }
}
