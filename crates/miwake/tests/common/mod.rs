//! 試験の共通の部品。

use miwake::prelude::*;

/// 形式 (乗算済みの印と色空間を含む)、大きさ、画素、ICC プロファイルがすべて同じ。
pub fn identical(a: &Image, b: &Image) -> bool {
    a.format() == b.format() && a.same_pixels(b) && a.icc_profile() == b.icc_profile()
}
