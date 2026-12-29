//! 並べ替え、NMS、件数の打ち切り。すべての経路で共通の規則。

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use miwake_core::{Rect, Result};

use crate::stop::Stop;

/// NMS で中断と期限を確かめる間隔 (候補を 1 件見るのと、確定済みの 1 件と IoU を比べるのを、
/// それぞれ 1 と数える。空の区画を調べたときも 1 と数える)。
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

/// スコアが同じ候補の順を決める値 `sum / count` (小さいほど良い)。`pixel` と `pixel_rms` の差の二乗の
/// 平均を表す。
///
/// 割らずに分子と分母のまま持ち、比べるときに掛け合わせる ([`Tie::cmp`])。整数の画像の平均を `f64` に
/// 割ると、要素の数が違うテンプレートの間で、わずかに違う平均が同じ値に丸まることがある (65,535 要素の
/// 589,815,000,002 と 65,536 要素の 589,824,000,002 は、どちらも 9,000,000.000030517578125 になる)。
///
/// 作るのは [`crate::score::mean_square`] (整数の画像) と [`crate::score::mean_square_float`] (`f32` の
/// 画像)。`pixel` と `pixel_rms` のほかの指標の候補は [`Tie::ZERO`]。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tie {
    /// 整数の画像では、差の二乗和。`f32` の画像では、差の二乗の平均 (0 以上の `f64`、NaN は正の
    /// 無限大に直したもの) のビット列。0 以上の `f64` は、ビット列を符号なしの整数として比べた順と
    /// 値の順が同じ。
    pub sum: u64,
    /// 整数の画像では、足した要素の数 (1 以上)。`f32` の画像では 1。
    pub count: u64,
}

impl Tie {
    /// 値 0。`pixel` と `pixel_rms` のほかの指標の候補と、差が 0 の候補。
    pub(crate) const ZERO: Tie = Tie { sum: 0, count: 1 };

    /// `sum / count` の小さい順。`sum` は 2⁶³ 以下、`count` は 2²⁸ 未満 (テンプレートの画素数の上限
    /// 2²⁶ × 3 チャネル) なので、積は `u128` に収まる。`count` が 1 以上なので、有理数の大小と同じで、
    /// 推移律を満たす。
    #[inline]
    pub(crate) fn cmp(&self, other: &Tie) -> Ordering {
        (u128::from(self.sum) * u128::from(other.count))
            .cmp(&(u128::from(other.sum) * u128::from(self.count)))
    }
}

/// 値が同じなら等しい (4/2 と 2/1 は等しい)。[`Tie::cmp`] が `Equal` を返すことと同じ。
impl PartialEq for Tie {
    fn eq(&self, other: &Tie) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Tie {}

/// 検出の候補。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cand {
    /// 大きいほど良い向きにそろえた値 ([`crate::score::key_of`])。
    pub key: f64,
    /// 指標の値。
    pub score: f64,
    /// スコアが同じ候補の順を決める値 (小さいほど良い)。`pixel` と `pixel_rms` では差の二乗の平均、
    /// ほかの指標では 0。
    pub tie: Tie,
    pub x: u32,
    pub y: u32,
    /// テンプレートの番号 (`Matcher` のとき)。
    pub tpl: u32,
}

/// 良い順。同点は [`Cand::tie`] の小さい順、次に y の小さい順、次に x の小さい順、次にテンプレートの
/// 番号の小さい順。
///
/// `tie` は `pixel` と `pixel_rms` のほかの指標では 0 なので、ほかの指標どうしの順は位置だけで決まる。指標の違う
/// 候補 (`Matcher` の `auto` が、テンプレートごとに `pixel` と `zncc` に分かれたとき) も、同じ
/// 1 本の順に並ぶ (指標で比べ方を変えると、3 件の比較が循環しうる)。1 回の探索の候補は、同じ画像の
/// 上にあるので、整数の画像の値と `f32` の画像の値が混ざることはない。
#[inline]
pub(crate) fn order(a: &Cand, b: &Cand) -> Ordering {
    b.key
        .total_cmp(&a.key)
        .then(a.tie.cmp(&b.tie))
        .then(a.y.cmp(&b.y))
        .then(a.x.cmp(&b.x))
        .then(a.tpl.cmp(&b.tpl))
}

// BinaryHeap の先頭が、残した中で最下位の候補になる。±0 も並べ替えと同じ規則で比べる。
impl Ord for Cand {
    fn cmp(&self, other: &Self) -> Ordering {
        order(self, other)
    }
}

impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Cand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Cand {}

/// タイル内、タイル間、テンプレート間で同じ順を使う。どの段階でも、上位 K 件に
/// 入らなかった候補には、それより良い候補が全体でも少なくとも K 件ある。
pub(crate) enum Candidates {
    All(Vec<Cand>),
    Top {
        limit: usize,
        heap: BinaryHeap<Cand>,
    },
}

impl Candidates {
    pub fn new(limit: Option<usize>) -> Self {
        match limit {
            None => Self::All(Vec::new()),
            // 件数の上限だけでは実際の候補数が分からないため、先に確保しない。
            Some(limit) => Self::Top {
                limit,
                heap: BinaryHeap::new(),
            },
        }
    }

    /// 下位と分かる位置では、同点を決める二乗和の計算も省ける。
    #[inline]
    pub fn may_keep(&self, key: f64) -> bool {
        match self {
            Self::All(_) => true,
            Self::Top { limit, heap } => {
                heap.len() < *limit
                    || heap
                        .peek()
                        .is_some_and(|last| !key.total_cmp(&last.key).is_lt())
            }
        }
    }

    #[inline]
    pub fn push(&mut self, c: Cand) {
        match self {
            Self::All(v) => v.push(c),
            Self::Top { limit, heap } if heap.len() < *limit => heap.push(c),
            Self::Top { heap, .. } => {
                if let Some(mut last) = heap.peek_mut()
                    && better(&c, &last)
                {
                    *last = c;
                }
            }
        }
    }

    pub fn merge(&mut self, cands: Vec<Cand>, stop: Stop<'_>) -> Result<()> {
        match self {
            Self::All(v) if v.is_empty() => *v = cands,
            Self::All(v) => v.extend(cands),
            Self::Top { .. } => {
                for chunk in cands.chunks(CHECK_EVERY) {
                    stop.check()?;
                    for &c in chunk {
                        self.push(c);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn into_vec(self) -> Vec<Cand> {
        match self {
            Self::All(v) => v,
            Self::Top { heap, .. } => heap.into_vec(),
        }
    }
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

/// 確定済みの候補を左上の位置で引く。幅と高さをそれぞれ 2 の累乗に切り上げた
/// 大きさごとに分け、大きなテンプレートがあっても小さな候補を同じ区画に集めない。
struct Grid {
    cell: (u64, u64),
    entries: HashMap<(u64, u64), Vec<usize>>,
}

impl Grid {
    fn insert(grids: &mut Vec<Self>, r: Rect, index: usize) {
        let cell = (
            u64::from(r.width).next_power_of_two(),
            u64::from(r.height).next_power_of_two(),
        );
        let grid = match grids.iter_mut().find(|g| g.cell == cell) {
            Some(grid) => grid,
            None => grids.push_mut(Grid {
                cell,
                entries: HashMap::new(),
            }),
        };
        let key = (u64::from(r.x) / cell.0, u64::from(r.y) / cell.1);
        grid.entries.entry(key).or_default().push(index);
    }

    /// この格子の矩形の幅は w 以下。r と重なり得る左端は x + 1 - w から
    /// right - 1 まで。高さも同様で、r 自身が区画より大きくても見落とさない。
    fn any_near(&self, r: Rect, mut check: impl FnMut(&[usize]) -> Result<bool>) -> Result<bool> {
        let (w, h) = self.cell;
        let x0 = (u64::from(r.x) + 1).saturating_sub(w) / w;
        let y0 = (u64::from(r.y) + 1).saturating_sub(h) / h;
        let x1 = (r.right() - 1) / w;
        let y1 = (r.bottom() - 1) / h;
        // 大きな矩形を細かい格子に照らすときは、空き区画を総当たりしない。
        if (x1 - x0 + 1).saturating_mul(y1 - y0 + 1) > self.entries.len() as u64 {
            for list in self.entries.values() {
                if check(list)? {
                    return Ok(true);
                }
            }
        } else {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    // 空の区画が続く間も中断と期限を確かめる。
                    let list = self.entries.get(&(x, y)).map_or(&[][..], Vec::as_slice);
                    if check(list)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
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
    let limit = limit.unwrap_or(usize::MAX);
    if limit == 0 {
        return Ok(Vec::new());
    }
    cands.sort_unstable_by(order);
    stop.check()?;
    if max_overlap >= 1.0 || limit == 1 {
        cands.truncate(limit);
        return Ok(cands);
    }
    let rect_of = |c: &Cand| {
        let (w, h) = dims[c.tpl as usize];
        Rect::new(c.x, c.y, w, h)
    };
    let mut grids: Vec<Grid> = Vec::new();
    let mut kept: Vec<Cand> = Vec::new();
    let mut work = 0;
    'candidate: for c in cands {
        pace(&mut work, 1, &stop)?;
        let r = rect_of(&c);
        for grid in &grids {
            if grid.any_near(r, |list| {
                if list.is_empty() {
                    pace(&mut work, 1, &stop)?;
                }
                for part in list.chunks(CHECK_EVERY) {
                    pace(&mut work, part.len(), &stop)?;
                    if part
                        .iter()
                        .any(|&i| r.iou(&rect_of(&kept[i])) > max_overlap)
                    {
                        return Ok(true);
                    }
                }
                Ok(false)
            })? {
                continue 'candidate;
            }
        }
        Grid::insert(&mut grids, r, kept.len());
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
            tie: Tie::ZERO,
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
    fn large_matches_do_not_coarsen_the_grid_for_small_ones() {
        let mut grids = Vec::new();
        Grid::insert(&mut grids, Rect::new(0, 0, 96, 96), 0);
        for i in 0..96 {
            Grid::insert(&mut grids, Rect::new(i, 1, 1, 1), i as usize + 1);
        }
        let mut seen = Vec::new();
        for grid in &grids {
            grid.any_near(Rect::new(72, 1, 1, 1), |list| {
                seen.extend_from_slice(list);
                Ok(false)
            })
            .unwrap();
        }
        assert_eq!(seen, [0, 73]);
    }

    #[test]
    fn mixed_grids_match_greedy_suppression() {
        let dims = [(1, 1), (4, 3), (33, 2), (7, 29), (96, 96), (3, 4)];
        let rect = |c: &Cand| {
            let (w, h) = dims[c.tpl as usize];
            Rect::new(c.x, c.y, w, h)
        };
        let mut input: Vec<_> = (0..400)
            .map(|i| Cand {
                tpl: i % dims.len() as u32,
                ..cand(f64::from(i % 7), i * 23 % 89, i * 11 % 83)
            })
            .collect();
        input.sort_unstable_by(order);
        for overlap in [0.0, 1.0 / (96.0 * 96.0), 0.3, 0.9] {
            let mut expected = Vec::new();
            for c in &input {
                if expected.iter().all(|b| rect(c).iou(&rect(b)) <= overlap) {
                    expected.push(*c);
                }
            }
            assert_eq!(run(input.clone(), &dims, overlap, None), expected);
            expected.truncate(17);
            assert_eq!(run(input.clone(), &dims, overlap, Some(17)), expected);
        }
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
        let with = |score: f64, (sum, count): (u64, u64), x: u32, y: u32, tpl: u32| Cand {
            tie: Tie { sum, count },
            tpl,
            ..cand(score, x, y)
        };
        // 同点を決める値は 1、2 (= 4/2 = 2/1)、9。分母が違っても、値が同じなら同じ順位
        let far = with(0.5, (1, 1), 40, 9, 0);
        let near = with(0.5, (4, 2), 1, 3, 0);
        let same_a = with(0.5, (2, 1), 1, 3, 1);
        let same_b = with(0.5, (6, 3), 0, 4, 0);
        let better = with(0.6, (9, 1), 50, 50, 0);
        // ほかの指標の候補 (値 0) は、同じスコアの中で先頭になる
        let other = with(0.5, (0, 1), 60, 60, 2);
        let out = run(
            vec![same_b, near, better, same_a, other, far],
            &[(4, 4), (4, 4), (4, 4)],
            1.0,
            None,
        );
        assert_eq!(out, vec![better, other, far, near, same_a, same_b]);
        // 3 件をどの順に比べても、同じ 1 本の順になる (推移律)
        let all = [far, near, same_a, same_b, better, other];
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

    /// 同点を決める値は、割らずに比べる。`f64` に割ると同じ値に丸まる 2 つの平均
    /// (589,815,000,002 / 65,535 と 589,824,000,002 / 65,536) も、正しく大小が付く。
    #[test]
    fn tie_values_are_compared_without_rounding() {
        let fewer = Tie {
            sum: 589_815_000_002,
            count: 65_535,
        };
        let more = Tie {
            sum: 589_824_000_002,
            count: 65_536,
        };
        assert_eq!(
            fewer.sum as f64 / fewer.count as f64,
            more.sum as f64 / more.count as f64
        );
        // 9,000,000 + 2/65,536 のほうが、9,000,000 + 2/65,535 より小さい
        assert_eq!(more.cmp(&fewer), Ordering::Less);
        assert_eq!(fewer.cmp(&more), Ordering::Greater);
        assert_eq!(fewer.cmp(&fewer), Ordering::Equal);
        assert_ne!(fewer, more);
        // 等しいかどうかも値で決まる (分子と分母の組が違ってもよい)
        assert_eq!(Tie { sum: 4, count: 2 }, Tie { sum: 2, count: 1 });
        assert_eq!(Tie { sum: 0, count: 7 }, Tie::ZERO);
        assert_ne!(Tie { sum: 1, count: 7 }, Tie::ZERO);
        // 取りうる最大の値どうしでも、積があふれない
        let huge = Tie {
            sum: 1 << 63,
            count: (1 << 28) - 1,
        };
        assert_eq!(huge.cmp(&Tie::ZERO), Ordering::Greater);
        assert_eq!(huge.cmp(&huge), Ordering::Equal);
        // `f32` の画像の値 (0 以上の `f64` のビット列、分母 1) は、値の順に並ぶ
        let float = |v: f64| Tie {
            sum: v.to_bits(),
            count: 1,
        };
        let values = [
            0.0,
            f64::MIN_POSITIVE,
            1e-9,
            0.5,
            1.0,
            3.5e10,
            f64::INFINITY,
        ];
        for pair in values.windows(2) {
            assert_eq!(float(pair[0]).cmp(&float(pair[1])), Ordering::Less);
        }
        assert_eq!(float(0.0), Tie::ZERO);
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
