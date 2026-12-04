//! 並べ替え、NMS、件数の打ち切り。すべての経路で共通の規則。

use std::cmp::Ordering;
use std::collections::HashMap;

use miwake_core::Rect;

/// 検出の候補。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cand {
    /// 大きいほど良い向きにそろえた値 ([`crate::score::key_of`])。
    pub key: f64,
    /// 指標の値。
    pub score: f64,
    pub x: u32,
    pub y: u32,
    /// テンプレートの番号 (`Matcher` のとき)。
    pub tpl: u32,
}

/// 良い順。同点は y の小さい順、次に x の小さい順、次にテンプレートの番号の小さい順。
#[inline]
pub(crate) fn order(a: &Cand, b: &Cand) -> Ordering {
    b.key
        .total_cmp(&a.key)
        .then(a.y.cmp(&b.y))
        .then(a.x.cmp(&b.x))
        .then(a.tpl.cmp(&b.tpl))
}

/// `a` が `b` より良いかどうか ([`order`] で前に来るかどうか)。
#[inline]
pub(crate) fn better(a: &Cand, b: &Cand) -> bool {
    order(a, b) == Ordering::Less
}

/// 良い順に並べ、貪欲な NMS をかけ、`limit` 件で打ち切る。
///
/// 良い順に確定し、確定済みとの IoU が `max_overlap` を超えるものを落とす (等しいものは残す)。
/// `dims` はテンプレートの番号ごとの大きさ。
pub(crate) fn nms(
    mut cands: Vec<Cand>,
    dims: &[(u32, u32)],
    max_overlap: f64,
    limit: Option<usize>,
) -> Vec<Cand> {
    cands.sort_unstable_by(order);
    let limit = limit.unwrap_or(usize::MAX);
    if limit == 0 {
        return Vec::new();
    }
    if max_overlap >= 1.0 {
        cands.truncate(limit);
        return cands;
    }
    let cell_w = dims.iter().map(|d| d.0).max().unwrap_or(1).max(1) as i64;
    let cell_h = dims.iter().map(|d| d.1).max().unwrap_or(1).max(1) as i64;
    let rect_of = |c: &Cand| {
        let (w, h) = dims[c.tpl as usize];
        Rect::new(c.x, c.y, w, h)
    };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut kept: Vec<Cand> = Vec::new();
    for c in cands {
        let r = rect_of(&c);
        let (gx, gy) = (c.x as i64 / cell_w, c.y as i64 / cell_h);
        let mut suppressed = false;
        'outer: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = grid.get(&(gx + dx, gy + dy)) {
                    for &i in list {
                        if r.iou(&rect_of(&kept[i])) > max_overlap {
                            suppressed = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if suppressed {
            continue;
        }
        grid.entry((gx, gy)).or_default().push(kept.len());
        kept.push(c);
        if kept.len() >= limit {
            break;
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(score: f64, x: u32, y: u32) -> Cand {
        Cand {
            key: score,
            score,
            x,
            y,
            tpl: 0,
        }
    }

    #[test]
    fn suppressed_candidate_does_not_suppress_others() {
        // A が B を抑え、C は A と重ならない。limit=2 で A と C が返る
        let a = cand(0.9, 0, 0);
        let b = cand(0.8, 5, 0);
        let c = cand(0.7, 12, 0);
        let out = nms(vec![c, b, a], &[(10, 10)], 0.3, Some(2));
        assert_eq!(out, vec![a, c]);
    }

    #[test]
    fn iou_equal_to_limit_is_kept() {
        // 10x10 どうしで x が 5 ずれると IoU = 50/150 = 1/3
        let a = cand(0.9, 0, 0);
        let b = cand(0.8, 5, 0);
        let iou = 1.0 / 3.0;
        assert_eq!(nms(vec![a, b], &[(10, 10)], iou, None).len(), 2);
        assert_eq!(nms(vec![a, b], &[(10, 10)], iou - 1e-12, None).len(), 1);
    }

    #[test]
    fn ties_are_ordered_by_position() {
        let out = nms(
            vec![cand(0.5, 40, 3), cand(0.5, 2, 9), cand(0.5, 1, 3)],
            &[(4, 4)],
            0.0,
            None,
        );
        assert_eq!(
            out.iter().map(|c| (c.x, c.y)).collect::<Vec<_>>(),
            vec![(1, 3), (40, 3), (2, 9)]
        );
    }
}
