//! 画素数の上限は、外から新しく受け取る大きさにだけ効く。
//!
//! 上限はプロセス全体の設定なので、このファイルの試験は 1 つにまとめる (ほかの試験と同じ
//! プロセスで並列に動くと、互いの結果を変えてしまう)。

use miwake_core::{ErrorKind, Image, ImageBuf, Layout, PixelFormat, SampleType, limits};
use miwake_ops::Channels;
use miwake_ops::color::{self, GrayWeights};
use miwake_ops::geometry::{self, PadMode};
use miwake_ops::resize::{self, ResizeOptions};
use miwake_ops::tone;

#[test]
fn lowering_the_limit_affects_only_new_dimensions() {
    let img = Image::from_fn_u8(40, 30, Layout::Rgba, |x, y, c| {
        (x * 3 + y * 5 + c as u32 * 7) as u8
    })
    .unwrap();
    let view = img.crop(miwake_core::Rect::new(3, 2, 30, 20)).unwrap();
    limits::set_max_pixels(100);

    // すでにある画像から大きさが決まる出力は作れる
    assert!(img.copy().same_pixels(&img));
    assert!(view.copy().same_pixels(&view));
    assert!(geometry::flip_vertical(&geometry::flip_vertical(&img)).same_pixels(&img));
    assert!(geometry::flip_horizontal(&geometry::flip_horizontal(&img)).same_pixels(&img));
    let mut turned = img.clone();
    for _ in 0..4 {
        turned = geometry::rotate90(&turned, 1);
    }
    assert!(turned.same_pixels(&img));
    assert_eq!(color::split(&img).len(), 4);
    assert!(
        color::merge(&color::split(&img), Layout::Rgba)
            .unwrap()
            .same_pixels(&img)
    );
    assert!(color::channel(&img, 1).is_ok());
    assert!(color::gray(&img, GrayWeights::Bt601).is_ok());
    assert!(color::to_layout(&img, Layout::Bgr).is_ok());
    assert!(color::depth(&img, SampleType::F32).is_ok());
    assert!(color::premultiply(&img).is_ok());
    assert!(tone::invert(&view, Channels::Color).is_ok());

    // 外から受け取る大きさは、そのときの上限で確かめる
    let rgba = PixelFormat::new(SampleType::U8, Layout::Rgba);
    let e = ImageBuf::new(40, 30, rgba).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::LimitExceeded);
    let packed = img.to_packed_vec();
    assert_eq!(
        Image::from_packed(40, 30, rgba, &packed)
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    let bigger = ResizeOptions::size(80, 60).unwrap();
    assert_eq!(
        resize::resize(&img, &bigger).unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    let padded = geometry::pad(&img, 1, 1, 1, 1, PadMode::Constant, &[0.0]);
    assert_eq!(padded.unwrap_err().kind(), ErrorKind::LimitExceeded);

    limits::set_max_pixels(0);
    assert!(ImageBuf::new(40, 30, rgba).is_ok());
}
