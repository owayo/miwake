//! プールがほかの計算でふさがっている間の探索。プロセス全体のプールをふさぐので、ほかの試験と実行ファイルを
//! 分ける。

use std::sync::mpsc;
use std::time::{Duration, Instant};

use miwake_core::{ErrorKind, Image, Layout, Rect, parallel};
use miwake_match::{MatchOptions, Metric, Path, find, find_all, score_map};

fn noise(w: u32, h: u32, layout: Layout) -> Image {
    Image::from_fn_u8(w, h, layout, |x, y, c| {
        let mut v = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ (c as u32) << 29;
        v = (v ^ (v >> 15)).wrapping_mul(0x2C1B_3C6D);
        (v ^ (v >> 12)) as u8
    })
    .unwrap()
}

#[test]
fn a_search_does_not_wait_for_a_full_pool() {
    let image = noise(640, 360, Layout::Rgb);
    let template = image.crop(Rect::new(401, 203, 40, 40)).unwrap().copy();
    let opts = MatchOptions {
        metric: Metric::Zncc,
        deadline: Some(Duration::from_secs(60)),
        ..MatchOptions::default()
    };
    let search = || {
        (
            find(&image, &template, &opts).unwrap(),
            find_all(&image, &template, &opts).unwrap(),
            score_map(&image, &template, &opts).unwrap().to_packed_vec(),
        )
    };
    let expected = search();
    assert!(expected.0.is_some());

    // プールのスレッドを全部ふさぐ。探索が順番を待つようになったときに止まり続けないよう、60 秒で空ける
    let (started, running) = mpsc::channel();
    let mut release = Vec::new();
    let pool = parallel::pool();
    for _ in 0..pool.current_num_threads() {
        let (send, recv) = mpsc::channel::<()>();
        let started = started.clone();
        release.push(send);
        pool.spawn(move || {
            started.send(()).unwrap();
            let _ = recv.recv_timeout(Duration::from_secs(60));
        });
    }
    for _ in 0..pool.current_num_threads() {
        running.recv().unwrap();
    }

    let start = Instant::now();
    assert_eq!(search(), expected);
    // 期限も、プールが空くのを待たずに効く
    let late = MatchOptions {
        metric: Metric::Ssd,
        path: Path::Direct,
        deadline: Some(Duration::from_millis(20)),
        ..MatchOptions::default()
    };
    let large = noise(2000, 2000, Layout::Rgb);
    let part = large.crop(Rect::new(0, 0, 400, 400)).unwrap();
    let error = score_map(&large, &part, &late).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::TimeLimit);
    assert!(start.elapsed() < Duration::from_secs(50));
    drop(release);
}
