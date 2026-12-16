//! 描画。

use super::{IMAGE_RESULT, param, single};
use crate::spec::{
    Arg, Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, RustTy, Ty, Unit,
    at_least, doc,
};

const COLOR: Arg = single(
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
);

const THICKNESS: Arg = single(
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
);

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
        COLOR,
        THICKNESS,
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

pub(crate) const DRAW_CIRCLE: OpSpec = OpSpec {
    name: "draw_circle",
    doc: doc(
        "Draw a circle with its outline inside the radius. Replace pixels at distances greater than radius minus thickness and at most radius from the center. A thickness of at least the radius fills the disk. Clip at the image edges without moving the center.",
        "円の輪郭を半径の内側に描く。中心からの距離が「半径から線幅を引いた値」より大きく半径以下の画素を置き換える。線幅が半径以上なら円を塗りつぶす。中心を動かさず、画像の外にはみ出す部分だけを切り捨てる。",
    ),
    args: &[
        single(
            "center",
            RustTy::Copy("(u64, u64)"),
            false,
            &[param(
                "center",
                Ty::PixelPoint,
                Presence::Required,
                doc(
                    "Nonnegative pixel coordinates (x, y), such as a match's center_pixel.",
                    "中心の画素の座標 (x, y)。どちらも非負の整数。照合結果の center_pixel をそのまま使える。",
                ),
            )],
        ),
        single(
            "radius",
            RustTy::Copy("u32"),
            false,
            &[Param {
                unit: Some(Unit::Pixel),
                range: at_least(1.0),
                ..param(
                    "radius",
                    Ty::U32,
                    Presence::Required,
                    doc("Outer radius.", "外側の半径。"),
                )
            }],
        ),
        COLOR,
        THICKNESS,
    ],
    call: Call::Function("miwake_ops::draw::draw_circle"),
    example: Some(
        r#"{"op": "draw_circle", "center": [30, 20], "radius": 12, "color": [1, 0, 0], "thickness": 3}"#,
    ),
    ..DRAW_RECT
};
