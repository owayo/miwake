//! 描画。

use super::{IMAGE_RESULT, param, single};
use crate::spec::{
    Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, RustTy, Ty, Unit, at_least, doc,
};

pub(crate) const DRAW_RECT: OpSpec = OpSpec {
    name: "draw_rect",
    category: Category::Draw,
    doc: doc(
        "Draw the outline of a rectangle, `thickness` pixels wide inside the rectangle (a \
         thickness of half the width or height or more fills it). Parts outside the image are \
         cut off; pixels are replaced, not blended.",
        "矩形の枠を、矩形の内側に thickness 画素の太さで描く (幅か高さの半分以上なら塗りつぶす)。\
         画像の外にはみ出す部分は切り捨てる。画素は混ぜずに置き換える。",
    ),
    receiver: Receiver::Image,
    args: &[
        single(
            "rect",
            RustTy::Copy("miwake_core::Rect"),
            false,
            &[param(
                "rect",
                Ty::Rect,
                Presence::Required,
                doc(
                    "Rectangle to draw. An empty one is an error.",
                    "描く矩形。空の矩形はエラー。",
                ),
            )],
        ),
        single(
            "color",
            RustTy::Slice("f64"),
            false,
            &[Param {
                unit: Some(Unit::Normalized),
                ..param(
                    "color",
                    Ty::F64List,
                    Presence::Required,
                    doc(
                        "Color, with the rules of `fill` of `pad`. Values are written as they are, \
                         so give premultiplied values to a premultiplied image.",
                        "色。規則は pad の fill と同じ。値はそのまま書くので、乗算済みの画像には\
                         乗算済みの値を渡す。",
                    ),
                )
            }],
        ),
        single(
            "thickness",
            RustTy::Copy("u32"),
            true,
            &[Param {
                unit: Some(Unit::Pixel),
                range: at_least(1.0),
                ..param(
                    "thickness",
                    Ty::U32,
                    Presence::Default(Lit::Int(1)),
                    doc("Line width.", "線の太さ。"),
                )
            }],
        ),
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_ops::draw::draw_rect"),
    facade: Facade::Ext,
    pipeline: true,
    feature: None,
    any_of: &[],
    example: Some(
        r#"{"op": "draw_rect", "rect": {"x": 10, "y": 10, "width": 50, "height": 30}, "color": [1, 0, 0], "thickness": 2}"#,
    ),
};
