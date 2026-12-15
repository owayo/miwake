//! 1 回の実行の領域の割り当て。値の寿命から、どの値がどの領域を使うかを実行の前に決める。
//!
//! 値は、作られてから最後に読まれるまで領域を要る。寿命が重ならない値は同じ領域を使える。ここでは
//! 値を大きい順に並べ、寿命が重ならない既存の領域のうち、いちばん小さいものに入れ、入らなければ
//! 新しい領域を作る。空きを見つけ次第使い回す方式のように、小さい値が大きい領域をふさぐことがない。
//!
//! ノードの間だけ要る作業用の領域 (`f32` に広げた定数、行列の積が共有する帯) も、同じように
//! 割り当てる。
//!
//! 入力の領域にそのまま書く演算 (形を変えるだけの演算、要素ごとの演算) の出力は、入力と同じ領域を
//! 使う。そういう値のつながりを 1 本の鎖として、まとめて 1 つの領域に入れる。
//!
//! グラフの出力の値 (の鎖) は、ほかの値と領域を分け合わない。出力の領域は呼び出し側に渡すので、
//! 値と同じ大きさの専用の領域にしておけば、写さずに渡せて、返された領域 ([`Workspace::recycle`]) を
//! 次の実行の出力にそのまま使える。大きい値と分け合うと、渡すたびに値を写すことになる。
//!
//! [`Workspace::recycle`]: crate::Workspace::recycle
//!
//! # 2 つの決め方
//!
//! 領域は、最初に使うときに確保する。決め方は、実行の後に領域をどうするかで変える ([`Budget`])。
//!
//! - 実行の間で領域を持ち続けるとき ([`Budget::Total`]) は、領域の合計を小さくする。大きい領域を
//!   できるだけ使い回す。
//! - 1 回だけ実行して領域を手放すとき ([`Budget::Peak`]) は、領域を最後に使った後すぐに手放す。
//!   同時に持つ量が、値ごとに確保しては捨てる方式の最大を超えない範囲でだけ、領域を使い回す。
//!   小さい値を大きい領域に入れたり、使わない間も領域を持ち続けたりすると、同時に持つ量が増える
//!   ことがあるので、そういう使い回しは選ばない。

use crate::graph::{Graph, Ref, elements};
use crate::op::Op;

/// 領域の番号が無いこと (要素の無い値)。
pub(crate) const NO_SLOT: usize = usize::MAX;

/// 割り当てが小さくするもの。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Budget {
    /// 領域の合計 (実行の間で領域を持ち続ける)。
    Total,
    /// 同時に持つ量の最大 (領域を、最後に使った後すぐに手放す)。
    Peak,
}

/// 1 回の実行の領域の割り当て。
pub(crate) struct Plan {
    /// ノードごとの、出力が領域を引き取る入力の値 (入力の領域にそのまま書くとき)。
    pub inplace: Vec<Option<usize>>,
    /// ノードごとの、出力の領域の番号 (領域を引き取るノードでは使わない)。
    pub out_slot: Vec<usize>,
    /// ノードごとの、このノードの間だけ `f32` に広げる定数 (テンソルの番号、領域の番号)。
    pub widen: Vec<Vec<(usize, usize)>>,
    /// ノードごとの、演算の作業用の領域 (領域の番号、要素数)。要らないノードは要素数が 0。
    pub scratch: Vec<(usize, usize)>,
    /// 領域ごとの要素数。
    pub slot_len: Vec<usize>,
    /// 領域ごとの、最後に使うノードの番号 (グラフの出力の領域はノードの数)。
    pub slot_last: Vec<usize>,
    /// グラフの出力の値の領域の番号 (出力に要素が無ければ [`NO_SLOT`])。
    pub output_slot: usize,
}

/// 領域を要るもの (値の鎖か、ノードの間だけの作業用)。
struct Need {
    len: usize,
    /// 要る期間 (ノードの番号、両端を含む)。
    first: usize,
    last: usize,
    slot: usize,
}

/// 割り当て中の領域。
struct Slot {
    len: usize,
    /// グラフの出力の領域 (ほかの値を入れない)。
    output: bool,
    /// 入っているものの期間。
    busy: Vec<(usize, usize)>,
    /// 最初に使うノードと、最後に使うノード (この間は領域を持つ)。
    first: usize,
    last: usize,
}

impl Plan {
    /// 値の形 `shapes` での割り当てを決める。`widened(ノードの番号, 枠, テンソルの番号)` は、その
    /// 入力の定数を、ノードの間だけ `f32` に広げるかどうか。`scratch_len(ノードの番号)` は、演算の
    /// 作業用の領域の要素数 (要らなければ 0)。
    pub(crate) fn new(
        graph: &Graph,
        shapes: &[Vec<usize>],
        budget: Budget,
        widened: impl Fn(usize, usize, usize) -> bool,
        scratch_len: impl Fn(usize) -> usize,
    ) -> Plan {
        let nodes = &graph.nodes;
        let end = nodes.len();
        let len_of = |v: usize| elements(&shapes[v]) as usize;
        let mut needs: Vec<Need> = Vec::new();
        // 値ごとの鎖 (needs の番号)。グラフの入力は呼び出し側の列を読むので、鎖に入らない
        let mut chain = vec![usize::MAX; graph.values.len()];
        let mut inplace = vec![None; end];
        let mut out_need = vec![usize::MAX; end];
        let mut widen_need: Vec<Vec<(usize, usize)>> = vec![Vec::new(); end];
        let mut scratch_need = vec![(usize::MAX, 0usize); end];
        for (i, node) in nodes.iter().enumerate() {
            let source = inplace_source(graph, i, shapes).filter(|&v| v != graph.input);
            inplace[i] = source;
            let need = match source {
                Some(v) => chain[v],
                None => {
                    needs.push(Need {
                        len: len_of(node.output),
                        first: i,
                        last: i,
                        slot: NO_SLOT,
                    });
                    needs.len() - 1
                }
            };
            chain[node.output] = need;
            out_need[i] = need;
            // 出力の値が最後に読まれるまで、鎖の領域を持つ (グラフの出力は実行の終わりまで)
            needs[need].last = needs[need].last.max(graph.last_use[node.output]);
            for (slot, &input) in node.inputs.iter().enumerate() {
                if let Ref::Tensor(t) = input
                    && let Some(len) = graph.tensors[t].data.compact_len()
                    && widened(i, slot, t)
                    && !widen_need[i].iter().any(|&(id, _)| id == t)
                {
                    needs.push(Need {
                        len,
                        first: i,
                        last: i,
                        slot: NO_SLOT,
                    });
                    widen_need[i].push((t, needs.len() - 1));
                }
            }
            let len = scratch_len(i);
            if len > 0 {
                needs.push(Need {
                    len,
                    first: i,
                    last: i,
                    slot: NO_SLOT,
                });
                scratch_need[i] = (needs.len() - 1, len);
            }
        }

        // ノードごとの、割り当て済みの領域が持つ量 (`held`) と、まだ割り当てていないものが要る量
        // (`pending`)。`limit` は、値ごとに確保しては捨てる方式で同時に持つ量の最大。
        // `Peak` では、どのノードでも `held + pending <= limit` を保つ (最初は `held = 0` で成り立つ)
        let mut held = vec![0usize; end + 1];
        let mut pending = vec![0usize; end + 1];
        for need in &needs {
            for at in &mut pending[need.first..=need.last] {
                *at += need.len;
            }
        }
        let limit = pending.iter().copied().max().unwrap_or(0);

        // グラフの出力の値の鎖 (入力は鎖に入らないので、出力がどのノードの値でもなければ無い)
        let output_need = chain[graph.output];
        let mut slots: Vec<Slot> = Vec::new();
        // 大きい順に、期間が重ならない領域のうち、いちばん小さいものへ入れる (同じ大きさなら
        // 作られた順、同じ大きさの領域なら番号の小さい方)。グラフの出力は、専用の領域に入れる
        let mut order: Vec<usize> = (0..needs.len()).filter(|&n| needs[n].len > 0).collect();
        order.sort_by(|&a, &b| needs[b].len.cmp(&needs[a].len).then(a.cmp(&b)));
        for n in order {
            let (len, first, last) = (needs[n].len, needs[n].first, needs[n].last);
            for at in &mut pending[first..=last] {
                *at -= len;
            }
            let mut candidates: Vec<usize> = (0..slots.len())
                .filter(|&s| {
                    n != output_need
                        && !slots[s].output
                        && slots[s]
                            .busy
                            .iter()
                            .all(|&(from, to)| last < from || first > to)
                })
                .collect();
            candidates.sort_by_key(|&s| (slots[s].len, s));
            // `Peak` では、領域を持つ期間が延びる所で、その領域の分を足しても最大を超えないものだけ。
            // 新しい領域を作るときは、`pending` から `held` へ同じ量が移るだけなので、超えない
            let found = candidates.into_iter().find(|&s| {
                budget == Budget::Total || {
                    let slot = &slots[s];
                    let (from, to) = (slot.first.min(first), slot.last.max(last));
                    (from..=to)
                        .filter(|at| !(slot.first..=slot.last).contains(at))
                        .all(|at| held[at] + pending[at] + slot.len <= limit)
                }
            });
            let slot = match found {
                Some(s) => s,
                None => {
                    slots.push(Slot {
                        len,
                        output: n == output_need,
                        busy: Vec::new(),
                        first,
                        last: first,
                    });
                    for at in &mut held[first..=first] {
                        *at += len;
                    }
                    slots.len() - 1
                }
            };
            let placed = &mut slots[slot];
            let (from, to) = (placed.first.min(first), placed.last.max(last));
            for at in (from..=to).filter(|at| !(placed.first..=placed.last).contains(at)) {
                held[at] += placed.len;
            }
            (placed.first, placed.last) = (from, to);
            placed.busy.push((first, last));
            needs[n].slot = slot;
        }

        Plan {
            inplace,
            out_slot: out_need.iter().map(|&n| needs[n].slot).collect(),
            widen: widen_need
                .into_iter()
                .map(|list| list.into_iter().map(|(t, n)| (t, needs[n].slot)).collect())
                .collect(),
            scratch: scratch_need
                .into_iter()
                .map(|(n, len)| match len {
                    0 => (NO_SLOT, 0),
                    _ => (needs[n].slot, len),
                })
                .collect(),
            slot_len: slots.iter().map(|s| s.len).collect(),
            slot_last: slots.iter().map(|s| s.last).collect(),
            output_slot: needs.get(output_need).map_or(NO_SLOT, |need| need.slot),
        }
    }

    /// [`Plan::new`] と同じように割り当てを決める。ただし、領域を持ち続ける割り当て
    /// ([`Budget::Total`]) の領域の合計が `limit` を超えるときは、持つ量を抑える割り当て
    /// ([`Budget::Peak`]) にする。使った決め方も返す。
    pub(crate) fn within(
        graph: &Graph,
        shapes: &[Vec<usize>],
        budget: Budget,
        limit: u64,
        widened: impl Fn(usize, usize, usize) -> bool,
        scratch_len: impl Fn(usize) -> usize,
    ) -> (Plan, Budget) {
        let plan = Plan::new(graph, shapes, budget, &widened, &scratch_len);
        if budget == Budget::Total && plan.total_len() as u64 > limit {
            let bounded = Plan::new(graph, shapes, Budget::Peak, &widened, &scratch_len);
            return (bounded, Budget::Peak);
        }
        (plan, budget)
    }

    /// 領域の要素数の合計。
    pub(crate) fn total_len(&self) -> usize {
        self.slot_len.iter().sum()
    }
}

/// ノード `index` が入力の領域にそのまま書くなら、その入力の値。
///
/// 形を変えるだけの演算と単項演算は、最初の入力がこのノードで読み終わる値なら、その領域に書く。
/// 2 項の演算は、出力と同じ形の入力 (枠 0、1 の順に見る) が読み終わる値なら、その領域に書く。
/// 同じ値をほかの枠でも読むときは引き取らない。
fn inplace_source(graph: &Graph, index: usize, shapes: &[Vec<usize>]) -> Option<usize> {
    let node = &graph.nodes[index];
    let takeable = |slot: usize| match node.inputs[slot] {
        Ref::Value(v)
            if graph.last_use[v] == index
                && node.inputs.iter().filter(|&&r| r == Ref::Value(v)).count() == 1 =>
        {
            Some(v)
        }
        _ => None,
    };
    match &node.op {
        Op::Reshape | Op::Unary(_) => takeable(0),
        Op::Binary(_) => {
            let out = &shapes[node.output];
            [0, 1].into_iter().find_map(|slot| {
                (graph.input_shape(node.inputs[slot], shapes) == out.as_slice())
                    .then(|| takeable(slot))
                    .flatten()
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::{Binary, Unary};
    use crate::testutil::{graph, node};

    fn validated(mut graph: Graph) -> Graph {
        graph.validate().unwrap();
        graph
    }

    fn plan(graph: &Graph, shapes: &[&[usize]]) -> Plan {
        let shapes: Vec<Vec<usize>> = shapes.iter().map(|s| s.to_vec()).collect();
        Plan::new(graph, &shapes, Budget::Total, |_, _, _| true, |_| 0)
    }

    /// 同時に生きている値は別の領域に入り、領域ごとに入っている値の期間は重ならない。
    fn assert_no_overlap(graph: &Graph, plan: &Plan, shapes: &[&[usize]]) {
        let end = graph.nodes.len();
        // 値ごとの (領域, 作られたノード, 最後に読むノード)
        let mut live: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, n) in graph.nodes.iter().enumerate() {
            let slot = match plan.inplace[i] {
                Some(v) => live.iter().find(|l| l.0 == v).unwrap().1,
                None => plan.out_slot[i],
            };
            let len: usize = shapes[n.output].iter().product();
            assert!(len == 0 || plan.slot_len[slot] >= len, "node {i}");
            live.push((n.output, slot, i, graph.last_use[n.output].min(end)));
        }
        for (a, &(va, sa, fa, la)) in live.iter().enumerate() {
            for &(vb, sb, fb, lb) in &live[a + 1..] {
                // 領域を引き取った値は、同じ領域を続けて使う
                let handed_over = graph
                    .nodes
                    .iter()
                    .enumerate()
                    .any(|(i, n)| n.output == vb && plan.inplace[i] == Some(va));
                if sa == sb && !handed_over && sa != NO_SLOT {
                    assert!(
                        la < fb || lb < fa,
                        "values {va} ({fa}..={la}) and {vb} ({fb}..={lb}) share slot {sa}"
                    );
                }
            }
        }
    }

    #[test]
    fn values_that_do_not_overlap_share_a_slot() {
        // 0 → relu → 1 (新しい値: 入力は借りたまま) → sigmoid → 2 (1 の領域) → transpose → 3 →
        // transpose → 4 → relu → 5 (4 の領域)
        let s: &[usize] = &[2, 3];
        let t: &[usize] = &[3, 2];
        let g = validated(graph(
            &[s, s, s, t, s, s],
            vec![],
            vec![
                node(Op::Unary(Unary::Relu), &[Ref::Value(0)], 1),
                node(Op::Unary(Unary::Sigmoid), &[Ref::Value(1)], 2),
                node(Op::Transpose { perm: vec![1, 0] }, &[Ref::Value(2)], 3),
                node(Op::Transpose { perm: vec![1, 0] }, &[Ref::Value(3)], 4),
                node(Op::Unary(Unary::Relu), &[Ref::Value(4)], 5),
            ],
        ));
        let shapes = [s, s, s, t, s, s];
        let p = plan(&g, &shapes);
        // グラフの入力は引き取らない。値 2 は値 1 の領域、値 5 は値 4 の領域に書く
        assert_eq!(p.inplace, [None, Some(1), None, None, Some(4)]);
        // 値 1・2 と値 3 は同時に生きる (ノード 2 が読んで書く) ので別の領域。値 4・5 はグラフの出力
        // なので、読み終えた値 1・2 の領域を使わず、専用の領域に入る。合わせて 3 つ
        assert_eq!(p.slot_len, [6, 6, 6]);
        assert_eq!(p.output_slot, p.out_slot[3]);
        let slots = [p.out_slot[0], p.out_slot[2], p.out_slot[3]];
        assert!(slots[0] != slots[1] && slots[1] != slots[2] && slots[0] != slots[2]);
        assert_no_overlap(&g, &p, &shapes);
    }

    #[test]
    fn a_binary_node_writes_into_the_input_of_its_own_shape() {
        // 0 → relu → 1、0 → sigmoid → 2、1 + 2 → 3 (1 の領域)、3 * 3 → 4 (同じ値を 2 つの枠で読むので
        // 引き取らない)
        let s: &[usize] = &[4];
        let g = validated(graph(
            &[s, s, s, s, s],
            vec![],
            vec![
                node(Op::Unary(Unary::Relu), &[Ref::Value(0)], 1),
                node(Op::Unary(Unary::Sigmoid), &[Ref::Value(0)], 2),
                node(Op::Binary(Binary::Add), &[Ref::Value(1), Ref::Value(2)], 3),
                node(Op::Binary(Binary::Mul), &[Ref::Value(3), Ref::Value(3)], 4),
            ],
        ));
        let shapes = [s, s, s, s, s];
        let p = plan(&g, &shapes);
        assert_eq!(p.inplace, [None, None, Some(1), None]);
        assert_no_overlap(&g, &p, &shapes);
        // 値 1 (と 3) の領域、値 2 の領域、出力の値 4 の専用の領域
        assert_eq!(p.total_len(), 12);
    }

    #[test]
    fn a_small_value_never_takes_the_slot_a_large_value_needs() {
        // 大きい値 1 が読み終わった後に小さい値 2・3 が続き、その後でまた大きい値 4 が要る。
        // 大きい順に入れるので、値 4 は値 1 の領域を使う。空きを見つけ次第使い回すと、値 3 が値 1 の
        // 空いた領域をふさぎ、値 4 のために大きい領域をもう 1 つ確保する
        let big: &[usize] = &[1, 1, 1, 100];
        let small: &[usize] = &[1, 1, 1, 10];
        let swap = || Op::Transpose {
            perm: vec![0, 1, 2, 3],
        };
        let g = validated(graph(
            &[big, big, small, small, big, big],
            vec![],
            vec![
                node(swap(), &[Ref::Value(0)], 1),
                node(
                    Op::Slice {
                        axis: 3,
                        start: crate::meta::Dim::Const(0),
                        end: crate::meta::Dim::Const(10),
                        step: 1,
                    },
                    &[Ref::Value(1)],
                    2,
                ),
                node(swap(), &[Ref::Value(2)], 3),
                node(Op::ResizeNearest2d { scale: [1, 10] }, &[Ref::Value(3)], 4),
                node(swap(), &[Ref::Value(4)], 5),
            ],
        ));
        let shapes = [big, big, small, small, big, big];
        let p = plan(&g, &shapes);
        assert_eq!(p.inplace, [None; 5]);
        // 値 1 と値 4 が同じ大きい領域を使い、出力の値 5 が専用の大きい領域を使う。小さい値 2 と
        // 値 3 は、同時に生きるので、小さい領域を 1 つずつ取る (出力の領域には入れない)
        assert_eq!(p.slot_len, [100, 100, 10, 10]);
        assert_eq!(p.out_slot[0], p.out_slot[3]);
        assert_ne!(p.out_slot[1], p.out_slot[4]);
        assert_ne!(p.out_slot[1], p.out_slot[2]);
        assert_no_overlap(&g, &p, &shapes);
    }

    /// ノードごとの、割り当てた領域が持つ量 (領域は、最初に使うノードから最後に使うノードまで持つ)
    /// の最大。
    fn peak(graph: &Graph, plan: &Plan, shapes: &[&[usize]]) -> usize {
        let end = graph.nodes.len();
        let mut first = vec![usize::MAX; plan.slot_len.len()];
        let mut chain_slot = vec![NO_SLOT; graph.values.len()];
        for (i, n) in graph.nodes.iter().enumerate() {
            let slot = match plan.inplace[i] {
                Some(v) => chain_slot[v],
                None => plan.out_slot[i],
            };
            chain_slot[n.output] = slot;
            let len: usize = shapes[n.output].iter().product();
            if len > 0 {
                first[slot] = first[slot].min(i);
            }
            for &(_, s) in &plan.widen[i] {
                first[s] = first[s].min(i);
            }
            if plan.scratch[i].1 > 0 {
                first[plan.scratch[i].0] = first[plan.scratch[i].0].min(i);
            }
        }
        (0..=end)
            .map(|at| {
                (0..plan.slot_len.len())
                    .filter(|&s| first[s] <= at && at <= plan.slot_last[s])
                    .map(|s| plan.slot_len[s])
                    .sum()
            })
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn a_run_that_drops_its_buffers_never_holds_more_than_allocating_each_value() {
        // 大きい値 1・2 が続いた後、中くらいの値 4・5・6 が続き、その間ずっと小さい値 3 が生きる。
        //   0 → 1 (大) → 2 (大)、2 → 3 (小。最後まで)、2 → 4 (中) → 5 (中) → 6 (中) → 7 (小)、
        //   3 + 7 → 8 (小。値 3 の領域)
        let big: &[usize] = &[1, 1, 1, 100];
        let mid: &[usize] = &[1, 1, 1, 50];
        let small: &[usize] = &[1, 1, 1, 10];
        let cut = |n: i64| Op::Slice {
            axis: 3,
            start: crate::meta::Dim::Const(0),
            end: crate::meta::Dim::Const(n),
            step: 1,
        };
        let same = || Op::Transpose {
            perm: vec![0, 1, 2, 3],
        };
        let g = validated(graph(
            &[big, big, big, small, mid, mid, mid, small, small],
            vec![],
            vec![
                node(same(), &[Ref::Value(0)], 1),
                node(same(), &[Ref::Value(1)], 2),
                node(cut(10), &[Ref::Value(2)], 3),
                node(cut(50), &[Ref::Value(2)], 4),
                node(same(), &[Ref::Value(4)], 5),
                node(same(), &[Ref::Value(5)], 6),
                node(cut(10), &[Ref::Value(6)], 7),
                node(Op::Binary(Binary::Add), &[Ref::Value(3), Ref::Value(7)], 8),
            ],
        ));
        let shapes = [big, big, big, small, mid, mid, mid, small, small];
        let all: Vec<Vec<usize>> = shapes.iter().map(|s| s.to_vec()).collect();
        // 値ごとに確保しては捨てる方式で同時に持つ量の最大は、値 1 と値 2 が重なるときの 200
        let exact = 200;
        let total = Plan::new(&g, &all, Budget::Total, |_, _, _| true, |_| 0);
        let bounded = Plan::new(&g, &all, Budget::Peak, |_, _, _| true, |_| 0);
        for p in [&total, &bounded] {
            assert_no_overlap(&g, p, &shapes);
        }
        // 合計を小さくする割り当ては、中くらいの値と最後の小さい値を大きい領域 2 つに入れ、ずっと
        // 生きる小さい値のために小さい領域を足す。合計は 210 で、領域を最後に使うまで持つと、
        // 同時に持つ量も 210 になる (確保しては捨てる方式の最大を超える)
        assert_eq!(total.slot_len, [100, 100, 10]);
        assert_eq!(peak(&g, &total, &shapes), 210);
        // 持つ量を抑える割り当ては、最大を超える使い回しを選ばない。領域の合計は増える
        assert_eq!(bounded.slot_len, [100, 100, 50, 10]);
        assert_eq!(peak(&g, &bounded, &shapes), exact);
        // 最初の大きい領域は、値 1 を読み終えたら手放す
        assert_eq!(bounded.slot_last[bounded.out_slot[0]], 1);

        // 持ち続ける割り当ての合計 (210) が上限を超えるときは、持つ量を抑える割り当てに切り替える
        let within = |limit| Plan::within(&g, &all, Budget::Total, limit, |_, _, _| true, |_| 0);
        let (kept, used) = within(210);
        assert_eq!((used, kept.total_len()), (Budget::Total, 210));
        let (dropped, used) = within(209);
        assert_eq!(used, Budget::Peak);
        assert_eq!(dropped.slot_len, bounded.slot_len);
        // 1 回だけの実行は、上限によらず持つ量を抑える割り当て
        let (once, used) = Plan::within(&g, &all, Budget::Peak, u64::MAX, |_, _, _| true, |_| 0);
        assert_eq!((used, &once.slot_len), (Budget::Peak, &bounded.slot_len));
    }

    #[test]
    fn constants_widened_for_a_node_get_a_slot_for_that_node_only() {
        use crate::testutil::{constant, halves};

        // 入力 [4, 64] に、f16 の定数 [64, 64] を 2 回掛ける。広げた定数の領域は、ノードの間だけ要る
        let values = halves(3, 64 * 64);
        let x: &[usize] = &[4, 64];
        let g = validated(graph(
            &[x, x, x],
            vec![
                constant(&[64, 64], &values, true),
                constant(&[64, 64], &values, true),
            ],
            vec![
                node(Op::MatMul, &[Ref::Value(0), Ref::Tensor(0)], 1),
                node(Op::MatMul, &[Ref::Value(1), Ref::Tensor(1)], 2),
            ],
        ));
        let shapes: Vec<Vec<usize>> = vec![x.to_vec(); 3];
        // どちらの定数も広げるなら、2 つのノードで同じ領域を使う
        let p = Plan::new(&g, &shapes, Budget::Total, |_, _, _| true, |_| 0);
        assert_eq!(p.widen[0].len(), 1);
        assert_eq!(p.widen[0][0].1, p.widen[1][0].1);
        assert_eq!(p.slot_len, [4096, 256, 256]);
        // 広げない定数には領域を取らない
        let p = Plan::new(&g, &shapes, Budget::Total, |node, _, _| node == 1, |_| 0);
        assert!(p.widen[0].is_empty());
        assert_eq!(p.widen[1], [(1, 0)]);
        // 演算の作業用の領域も、そのノードの間だけ取る。大きさが合えば、広げた定数の領域を使う
        let p = Plan::new(
            &g,
            &shapes,
            Budget::Total,
            |node, _, _| node == 1,
            |node| [3000, 0][node],
        );
        assert_eq!(p.scratch, [(0, 3000), (NO_SLOT, 0)]);
        assert_eq!(p.widen[1], [(1, 0)]);
        assert_eq!(p.slot_len, [4096, 256, 256]);
    }
}
