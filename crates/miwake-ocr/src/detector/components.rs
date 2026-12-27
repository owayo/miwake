//! 確率マップの 8 近傍の連結成分。各画素のラベルや重心は作らず、採点に使う外接矩形だけを残す。

use miwake_core::{Error, Rect, Result, limits};

use crate::geometry::union;

/// 前景が続く横の区間 [start, end) と、属する成分の仮の番号。
struct Run {
    start: u32,
    end: u32,
    label: usize,
}

#[derive(Clone, Copy)]
struct Component {
    rect: Rect,
    /// 最初の画素の列。後の行で矩形が左に広がると rect.x とは異なる。
    first_x: u32,
}

/// 前の行と今の行の区間がつながるたび、先に現れた成分を根にする。
fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

/// 行 y に届かなかった成分は確定する。続く成分だけ番号順に詰め直し、次の行に渡す。
fn finish_row(
    y: u32,
    runs: &mut [Run],
    active: &mut Vec<Component>,
    parents: &mut [usize],
    done: &mut Vec<Component>,
) {
    let mut kept = 0;
    for i in 0..active.len() {
        let parent = parents[i];
        if parent != i {
            // 親は必ず自分より小さいので、すでに詰め直した後の番号を持つ。
            parents[i] = parents[parent];
            continue;
        }
        let c = active[i];
        if c.rect.bottom() > u64::from(y) {
            parents[i] = kept;
            active[kept] = c;
            kept += 1;
        } else if c.rect.width.min(c.rect.height) >= 4 {
            done.push(c);
        }
    }
    active.truncate(kept);
    for run in runs {
        run.label = parents[run.label];
    }
}

/// 短辺が 4 以上の外接矩形を、成分の最初の画素の順に返す。
pub(super) fn bounds(
    map: &[f32],
    width: usize,
    height: usize,
) -> Result<impl Iterator<Item = Rect>> {
    // マスク画像と 32 ビットのラベルを作っていたときの寸法の制限は変えない。
    limits::check_dimensions(width as u32, height as u32)?;
    if width
        .checked_mul(height)
        .is_none_or(|n| n >= u32::MAX as usize)
    {
        return Err(Error::LimitExceeded(format!(
            "a {width}x{height} mask has too many pixels to label with 32-bit numbers"
        )));
    }
    debug_assert_eq!(map.len(), width * height);

    let mut above = Vec::<Run>::new();
    let mut current = Vec::new();
    let mut active = Vec::<Component>::new();
    let mut parents = Vec::new();
    let mut done = Vec::new();
    // 最後に空の行を通し、下端まで続いた成分も確定する。
    for (y, row) in map.chunks_exact(width).chain([&[][..]]).enumerate() {
        let y = y as u32;
        current.clear();
        parents.clear();
        parents.extend(0..active.len());
        let mut previous = above.as_slice();
        let mut x = 0;
        while let Some(offset) = row[x..].iter().position(|&p| p > 0.20) {
            let start = x + offset;
            x = start + 1;
            while x < row.len() && row[x] > 0.20 {
                x += 1;
            }
            let (start, end) = (start as u32, x as u32);
            let mut label = active.len();
            active.push(Component {
                rect: Rect::new(start, y, end - start, 1),
                first_x: start,
            });
            parents.push(label);

            // 半開区間の端が同じなら斜めに接する。前の行の長い区間は複数の区間に接しうる。
            while previous.first().is_some_and(|r| r.end < start) {
                previous = &previous[1..];
            }
            for run in previous.iter().take_while(|r| r.start <= end) {
                let other = root(&mut parents, run.label);
                if other != label {
                    let (a, b) = (label.min(other), label.max(other));
                    parents[b] = a;
                    active[a].rect = union(active[a].rect, active[b].rect);
                    label = a;
                }
            }
            current.push(Run { start, end, label });
        }
        finish_row(y, &mut current, &mut active, &mut parents, &mut done);
        std::mem::swap(&mut above, &mut current);
    }
    done.sort_unstable_by_key(|c| (c.rect.y, c.first_x));
    Ok(done.into_iter().map(|c| c.rect))
}

#[cfg(test)]
mod tests {
    use miwake_core::{Image, Layout, Rect};
    use miwake_ops::components::{Connectivity, connected_components};

    use super::super::{REGION_LIMIT, Regions, regions, score_regions};
    use super::bounds;

    /// 従来のラベル画像から得た矩形・順序と、採点後の両方の枠を比べる。
    fn compare(map: &[f32], width: usize) -> Regions {
        let height = map.len() / width;
        let mask = Image::from_fn_u8(width as u32, height as u32, Layout::Gray, |x, y, _| {
            u8::from(map[y as usize * width + x as usize] > 0.20)
        })
        .unwrap();
        let labels = connected_components(&mask, Connectivity::Eight).unwrap();
        let expected: Vec<_> = labels
            .components()
            .iter()
            .map(|c| c.bounds)
            .filter(|r| r.width.min(r.height) >= 4)
            .collect();
        assert_eq!(
            bounds(map, width, height).unwrap().collect::<Vec<_>>(),
            expected
        );
        let (w, h) = (width as u32 * 2, height as u32 * 3);
        let old = score_regions(map, width, height, w, h, expected.into_iter());
        let new = regions(map, width, height, w, h).unwrap();
        assert_eq!(new, old);
        new
    }

    #[test]
    fn diagonal_contacts_and_late_merges_keep_first_pixel_order() {
        let mut map = vec![0.0; 32 * 12];
        let mut fill = |r: Rect| {
            for y in r.y..r.y + r.height {
                let start = (32 * y + r.x) as usize;
                map[start..start + r.width as usize].fill(0.9);
            }
        };
        // 3 本が最後の行で合流する成分は、先頭画素の順では 2 番目、矩形の左端では
        // 1 番目、成分が終わる順では 3 番目になる。
        for x in [10, 18, 28] {
            fill(Rect::new(x, 0, 1, 11));
        }
        fill(Rect::new(1, 11, 28, 1));
        // 2 × 2 の塊が斜めにつながる。短辺 3 の成分は除く。
        fill(Rect::new(3, 0, 2, 2));
        fill(Rect::new(5, 2, 2, 2));
        fill(Rect::new(21, 0, 4, 4));
        fill(Rect::new(13, 1, 3, 4));
        let found = compare(&map, 32);
        assert_eq!(found.weak.len(), 1);
        assert_eq!(found.strong.len(), 2);
        assert_eq!(found.strong[0].score, 0.45);
    }

    #[test]
    fn thresholds_and_noise_match_the_label_image() {
        let mut map = vec![0.2; 40 * 4];
        for row in map.as_chunks_mut::<40>().0 {
            row[0..4].fill(0.20f32.next_up());
            row[5..9].fill(0.45f32.next_down());
            row[10..14].fill(0.45);
            row[15..19].fill(0.9);
            row[20] = f32::NAN;
        }
        let found = compare(&map, 40);
        assert_eq!((found.weak.len(), found.strong.len()), (2, 2));

        let mut state = 0xa531_42e8u32;
        for width in [1, 4, 17, 65] {
            for density in [0, 15, 30, 45, 65, 100] {
                let mut map = vec![0.0; width * 41];
                for p in &mut map {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    if state % 100 < density {
                        *p = 0.9;
                    }
                }
                compare(&map, width);
            }
        }
    }

    #[test]
    fn weak_limit_keeps_scanning_and_strong_limit_stops_both_lists() {
        for weak in [1, REGION_LIMIT + 1] {
            let count = weak + REGION_LIMIT + 2;
            let mut map = vec![0.0; count.div_ceil(100) * 5 * 500];
            for i in 0..count {
                let p = if (weak..weak + REGION_LIMIT).contains(&i) {
                    0.8
                } else {
                    0.3
                };
                let start = (i / 100) * 5 * 500 + (i % 100) * 5;
                for y in 0..4 {
                    map[start + 500 * y..start + 500 * y + 4].fill(p);
                }
            }
            let found = compare(&map, 500);
            assert_eq!(found.weak.len(), weak.min(REGION_LIMIT));
            assert_eq!(found.strong.len(), REGION_LIMIT);
        }
    }
}
