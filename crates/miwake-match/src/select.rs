//! 並べ替え、NMS、件数の打ち切り。すべての経路で共通の規則。

use std::cmp::Ordering;
use std::collections::HashMap;

use miwake_core::{Rect, Result};

use crate::stop::Stop;

/// NMS で中断と期限を確かめる間隔 (候補を 1 件見るのと、確定済みの 1 件と IoU を比べるのを、
/// それぞれ 1 と数える)。
const CHECK_EVERY: usize = 1 << 14;

/// 仕事を `n` 数え、数えた量 (`work`) が [`CHECK_EVERY`] に届くたびに中断と期限を確かめる。
#[inline]
fn pace(work: &mut usize, n: usize, stop: &Stop<'_>) -> Result<()> {
    *work += n;
    if *work >= CHECK_EVERY {
        *work = 0;
        stop.check()?;
    }
    Ok(())
}

/// 検出の候補。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cand {
    /// 大きいほど良い向きにそろえた値 ([`crate::score::key_of`])。
    pub key: f64,
    /// 指標の値。
    pub score: f64,
    /// スコアが同じ候補の順を決める値 (小さいほど良い)。`pixel` では差の二乗の平均
    /// ([`crate::score::mean_square`])、ほかの指標では 0。NaN にはしない。
    pub tie: f64,
    pub x: u32,
    pub y: u32,
    /// テンプレートの番号 (`Matcher` のとき)。
    pub tpl: u32,
}

/// 良い順。同点は [`Cand::tie`] の小さい順、次に y の小さい順、次に x の小さい順、次にテンプレートの
/// 番号の小さい順。
///
/// `tie` は `pixel` のほかの指標では 0 なので、ほかの指標どうしの順は位置だけで決まる。指標の違う
/// 候補 (`Matcher` の `auto` が、テンプレートごとに `pixel` と `zncc` に分かれたとき) も、同じ
/// 1 本の順に並ぶ (指標で比べ方を変えると、3 件の比較が循環しうる)。
#[inline]
pub(crate) fn order(a: &Cand, b: &Cand) -> Ordering {
    b.key
        .total_cmp(&a.key)
        .then(a.tie.total_cmp(&b.tie))
        .then(a.y.cmp(&b.y))
        .then(a.x.cmp(&b.x))
        .then(a.tpl.cmp(&b.tpl))
}

/// `a` が `b` より良いかどうか ([`order`] で前に来るかどうか)。
#[inline]
pub(crate) fn better(a: &Cand, b: &Cand) -> bool {
    order(a, b) == Ordering::Less
}

/// 暫定の最良 `best` に `candidate` を出す。`best` が空か、`candidate` の方が良ければ ([`better`])
/// 入れ替えて `true` を返す。しきい値は見ない (候補を作る側が先に確かめる)。共有する暫定の最良のキーを
/// 上げるのは、`true` が返ったときに呼び出し側が行う。
#[inline]
pub(crate) fn offer_best(best: &mut Option<Cand>, candidate: Cand) -> bool {
    if best.is_none_or(|b| better(&candidate, &b)) {
        *best = Some(candidate);
        true
    } else {
        false
    }
}

/// 良い順に並べ、貪欲な NMS をかけ、`limit` 件で打ち切る。
///
/// 良い順に確定し、確定済みとの IoU が `max_overlap` を超えるものを落とす (等しいものは残す)。
/// `dims` はテンプレートの番号ごとの大きさ。中断と期限は、並べ替えの前後と、NMS の途中で
/// 仕事を [`CHECK_EVERY`] 数えるごとに確かめる。確定済みと比べる回数は、確定済みの列を
/// [`CHECK_EVERY`] 件ずつに区切り、比べる前にまとめて数える (1 件の候補が多くの確定済みと
/// 比べる間も確かめ、比べるループの中には数える処理を置かない)。
pub(crate) fn nms(
    mut cands: Vec<Cand>,
    dims: &[(u32, u32)],
    max_overlap: f64,
    limit: Option<usize>,
    stop: Stop<'_>,
) -> Result<Vec<Cand>> {
    stop.check()?;
    cands.sort_unstable_by(order);
    stop.check()?;
    let limit = limit.unwrap_or(usize::MAX);
    if limit == 0 {
        return Ok(Vec::new());
    }
    if max_overlap >= 1.0 {
        cands.truncate(limit);
        return Ok(cands);
    }
    let cell_w = dims.iter().map(|d| d.0).max().unwrap_or(1).max(1) as i64;
    let cell_h = dims.iter().map(|d| d.1).max().unwrap_or(1).max(1) as i64;
    let rect_of = |c: &Cand| {
        let (w, h) = dims[c.tpl as usize];
        Rect::new(c.x, c.y, w, h)
    };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut kept: Vec<Cand> = Vec::new();
    let mut work = 0;
    for c in cands {
        pace(&mut work, 1, &stop)?;
        let r = rect_of(&c);
        let (gx, gy) = (c.x as i64 / cell_w, c.y as i64 / cell_h);
        let mut suppressed = false;
        'outer: for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = grid.get(&(gx + dx, gy + dy)) {
                    for part in list.chunks(CHECK_EVERY) {
                        pace(&mut work, part.len(), &stop)?;
                        for &i in part {
                            if r.iou(&rect_of(&kept[i])) > max_overlap {
                                suppressed = true;
                                break 'outer;
                            }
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
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use miwake_core::{Cancel, ErrorKind};

    use super::*;

    fn cand(score: f64, x: u32, y: u32) -> Cand {
        Cand {
            key: score,
            score,
            tie: 0.0,
            x,
            y,
            tpl: 0,
        }
    }

    fn run(
        cands: Vec<Cand>,
        dims: &[(u32, u32)],
        max_overlap: f64,
        limit: Option<usize>,
    ) -> Vec<Cand> {
        nms(cands, dims, max_overlap, limit, Stop::default()).unwrap()
    }

    #[test]
    fn suppressed_candidate_does_not_suppress_others() {
        // A が B を抑え、C は A と重ならない。limit=2 で A と C が返る
        let a = cand(0.9, 0, 0);
        let b = cand(0.8, 5, 0);
        let c = cand(0.7, 12, 0);
        let out = run(vec![c, b, a], &[(10, 10)], 0.3, Some(2));
        assert_eq!(out, vec![a, c]);
    }

    #[test]
    fn iou_equal_to_limit_is_kept() {
        // 10x10 どうしで x が 5 ずれると IoU = 50/150 = 1/3
        let a = cand(0.9, 0, 0);
        let b = cand(0.8, 5, 0);
        let iou = 1.0 / 3.0;
        assert_eq!(run(vec![a, b], &[(10, 10)], iou, None).len(), 2);
        assert_eq!(run(vec![a, b], &[(10, 10)], iou - 1e-12, None).len(), 1);
    }

    #[test]
    fn ties_are_ordered_by_position() {
        let out = run(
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

    /// スコアが同じなら、同点を決める値の小さい順。その値も同じなら位置の順、次にテンプレートの番号の順。
    /// スコアが違えば、同点を決める値は順に関わらない。
    #[test]
    fn equal_scores_are_ordered_by_the_tie_value_before_position() {
        let with = |score: f64, tie: f64, x: u32, y: u32, tpl: u32| Cand {
            tie,
            tpl,
            ..cand(score, x, y)
        };
        let far = with(0.5, 1.0, 40, 9, 0);
        let near = with(0.5, 2.0, 1, 3, 0);
        let same_a = with(0.5, 2.0, 1, 3, 1);
        let same_b = with(0.5, 2.0, 0, 4, 0);
        let better = with(0.6, 9.0, 50, 50, 0);
        let out = run(
            vec![same_b, near, better, same_a, far],
            &[(4, 4), (4, 4)],
            1.0,
            None,
        );
        assert_eq!(out, vec![better, far, near, same_a, same_b]);
        // 3 件をどの順に比べても、同じ 1 本の順になる (推移律)
        let all = [far, near, same_a, same_b, better];
        for a in &all {
            for b in &all {
                for c in &all {
                    if order(a, b).is_lt() && order(b, c).is_lt() {
                        assert!(order(a, c).is_lt());
                    }
                }
                assert_eq!(order(a, b), order(b, a).reverse());
            }
        }
    }

    /// 中断と期限は、候補があっても、NMS をかけない場合 (`max_overlap` が 1 以上、`limit` が 0) でも効く。
    #[test]
    fn stops_when_cancelled_or_out_of_time() {
        let cancel = Cancel::new();
        cancel.cancel();
        let cancelled = Stop {
            cancel: Some(&cancel),
            deadline: None,
        };
        let late = Stop {
            cancel: None,
            deadline: Some(Instant::now()),
        };
        let both = Stop {
            cancel: Some(&cancel),
            deadline: Some(Instant::now()),
        };
        let cands: Vec<Cand> = (0..50_000)
            .map(|i| cand(f64::from(i % 97), i % 300, i / 300))
            .collect();
        for (overlap, limit) in [(0.3, None), (1.0, None), (0.3, Some(0)), (0.0, Some(5))] {
            for (stop, kind) in [
                (cancelled, ErrorKind::Cancelled),
                (late, ErrorKind::TimeLimit),
                (both, ErrorKind::Cancelled),
            ] {
                let e = nms(cands.clone(), &[(8, 8)], overlap, limit, stop).unwrap_err();
                assert_eq!(e.kind(), kind, "{overlap} {limit:?}");
            }
            // 空の候補でも同じ
            let e = nms(Vec::new(), &[(8, 8)], overlap, limit, cancelled).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::Cancelled);
        }
    }

    /// NMS の途中では、仕事を [`CHECK_EVERY`] 数えるたびに中断と期限を確かめる (その間は確かめない)。
    /// まとめて数えても同じで、届いた時点で確かめる。
    #[test]
    fn pace_checks_once_every_so_much_work() {
        let cancel = Cancel::new();
        cancel.cancel();
        let stop = Stop {
            cancel: Some(&cancel),
            deadline: None,
        };
        let mut work = 0;
        for _ in 0..2 {
            for _ in 1..CHECK_EVERY {
                pace(&mut work, 1, &stop).unwrap();
            }
            let e = pace(&mut work, 1, &stop).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::Cancelled);
        }
        pace(&mut work, CHECK_EVERY - 1, &stop).unwrap();
        assert!(pace(&mut work, 1, &stop).is_err());
        assert!(pace(&mut work, CHECK_EVERY + 5, &stop).is_err());
        assert_eq!(work, 0);
    }
}
