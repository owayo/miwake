//! SIMD の水準を固定しても、探索の結果は変わらない。
//!
//! 水準はプロセス全体の設定なので、このファイルの試験は 1 つにまとめ、ほかの試験とは別のバイナリに
//! 置く (同じプロセスで並行して走る試験がカーネルを選ぶと、その試験もスカラのカーネルで動き、
//! 確かめるはずの SIMD の版を通らないまま通ってしまう)。

use miwake_core::simd::{self, SimdLevel};
use miwake_core::{Image, Layout, Rect};
use miwake_match::{Match, MatchOptions, Threshold, find_all_with_report};

/// 滑らかな模様に小さな揺らぎを足した RGBA の画像。アルファも同じ作り方で、0 にならない。
fn smooth(width: u32, height: u32) -> Image {
    Image::from_fn_u8(width, height, Layout::Rgba, |x, y, c| {
        let v = (x as f64 * 0.37 + c as f64).sin() * 60.0 + (y as f64 * 0.23).cos() * 50.0 + 128.0;
        let jitter = ((x * 7 + y * 13 + c as u32 * 5) % 9) as f64 - 4.0;
        (v + jitter).clamp(0.0, 255.0) as u8
    })
    .unwrap()
}

/// `img` の `rect` を切り出し、要素を 4 つ少し変えたテンプレート (切り出した位置でも完全には一致しない)。
fn template(img: &Image, rect: Rect) -> Image {
    let t = img.crop(rect).unwrap();
    let mut bytes = t.to_packed_vec();
    for (i, at) in [17usize, 302, 689, 1093].into_iter().enumerate() {
        bytes[at] = bytes[at].wrapping_add(5 + 4 * i as u8);
    }
    Image::from_packed(t.width(), t.height(), t.format(), &bytes).unwrap()
}

/// 座標、大きさ、スコアのビット列、テンプレートの番号。
fn hits(matches: &[Match]) -> Vec<(u32, u32, u32, u32, u64, u32)> {
    matches
        .iter()
        .map(|m| (m.x, m.y, m.width, m.height, m.score.to_bits(), m.template))
        .collect()
}

/// 水準をスカラに固定しても、`find_all` の結果と順序は自動の水準のときと同じ。固定している間の水準は
/// スカラで、探索もスカラのカーネルを使う。`None` で自動に戻すと、固定する前の水準 (`MIWAKE_SIMD` で
/// 下げていれば、その水準) になる。
#[test]
fn fixing_the_level_to_scalar_gives_the_same_matches() {
    let img = smooth(90, 40);
    let t = template(&img, Rect::new(30, 12, 20, 15));
    let opts = MatchOptions {
        threshold: Threshold::Value(0.5),
        limit: Some(5),
        ..MatchOptions::default()
    };

    let auto = simd::level();
    let (fast, _) = find_all_with_report(&img, &t, &opts).unwrap();
    assert_eq!(fast.first().map(|m| (m.x, m.y)), Some((30, 12)));

    assert_eq!(
        simd::set_level(Some(SimdLevel::Scalar)).unwrap(),
        SimdLevel::Scalar
    );
    assert_eq!(simd::level(), SimdLevel::Scalar);
    let slow = find_all_with_report(&img, &t, &opts);
    assert_eq!(simd::set_level(None).unwrap(), auto);
    assert_eq!(simd::level(), auto);

    let (slow, report) = slow.unwrap();
    assert_eq!(
        report.simd,
        SimdLevel::Scalar.name(),
        "the search did not use the scalar kernels"
    );
    assert_eq!(hits(&slow), hits(&fast));
}
