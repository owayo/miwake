//! 実行の作業領域。値の領域と、行列の積の作業用の領域を、実行の中と実行の間で使い回す。
//!
//! 大きな領域 (1 MiB 前後から上) は、確保するたびに OS から新しいページを受け取り、最初に触れた
//! ときにページごとの割り込みが起きる。値ごとに領域を確保しては捨てると、1 回の実行で同じ大きさの
//! 領域を何度も受け取り直す。ここでは、実行の前に決めた割り当て ([`Plan`]) の領域を持ち、寿命の
//! 重ならない値に同じ領域を使わせる。作業領域を実行の間で使い回せば、2 回目からは確保もしない。
//!
//! 領域の中身は使い回す前の値のままで、0 で埋め直さない。どの演算も出力の全要素を書くので、結果は
//! 作業領域の中身によらない (試験で、汚した作業領域でも同じビット列になることを確かめる)。

use std::fmt;

use miwake_core::{Error, Result};

use crate::plan::{Budget, NO_SLOT, Plan};
use crate::tensor::Tensor;

/// 値の領域。`data` の長さは確保した大きさ (すべて初期化済み) で、値は先頭の `len` 要素。
pub(crate) struct Buf {
    data: Vec<f32>,
    len: usize,
    /// 割り当ての領域の番号 ([`Slots::give`] が戻す先)。
    slot: usize,
}

impl Buf {
    pub(crate) fn as_slice(&self) -> &[f32] {
        &self.data[..self.len]
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data[..self.len]
    }
}

/// 実行の作業領域。[`Model::run_with`](crate::Model::run_with) に渡すと、値の領域を次の実行でも
/// 使い回す。
///
/// 同じモデルを続けて何度も実行するとき (行ごとの文字認識など) に、1 つを作って使い回す。結果は
/// 作業領域の有無にも、前に何を実行したかにもよらない。
///
/// 作業領域は、実行の後も領域を持ち続ける (いちばん大きい入力の実行で要った分)。抱える領域の数は、
/// それまでの実行のうち、使う領域の数がいちばん多かった実行の数に 1 つ (返された出力の分) を足した
/// 数までで、超えたら、長く使っていないものから手放す。全部を手放すには [`Workspace::clear`] を呼ぶか、作業領域を捨てる。1 つの
/// 作業領域は同時に 1 つの実行だけが使える (`&mut`)。同時に実行する数だけ用意する。
///
/// ```no_run
/// use miwake_nn::{Model, RunOptions, Tensor, Workspace};
///
/// # fn main() -> miwake_core::Result<()> {
/// # let (model, inputs): (Model, Vec<Tensor>) = unimplemented!();
/// let mut workspace = Workspace::new();
/// for input in &inputs {
///     let output = model.run_with(input, &RunOptions::default(), &mut workspace)?;
///     // ... 出力を読む ...
///     // 読み終えた出力の領域も、次の実行に回せる
///     workspace.recycle(output);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Default)]
pub struct Workspace {
    /// 抱えている領域と、最後に使った実行の番号。領域の長さは確保した大きさで、すべて初期化済み。
    buffers: Vec<(Vec<f32>, u64)>,
    /// 実行の番号 ([`Workspace::bind`] のたびに進む)。
    run: u64,
    /// 抱える領域の数の上限 (これまでの実行の領域の数の最大 + 返された出力の 1 つ)。
    keep: usize,
    /// これまでに新しく確保したバイト数。
    allocated: u64,
}

/// 1 回の実行に割り当てた領域 ([`Workspace::bind`])。領域は、最初に借りるときに確保する。
pub(crate) struct Slots {
    buffers: Vec<Lot>,
    /// 領域ごとの要素数と、最後に使うノードの番号 ([`Plan`])。
    len: Vec<usize>,
    last: Vec<usize>,
    /// 領域を、最後に使ったノードの後すぐに手放すか ([`Budget::Peak`])。
    drop_after_use: bool,
    /// この実行で新しく確保したバイト数。
    allocated: u64,
}

/// 領域の状態。
enum Lot {
    /// まだ確保していない (か、手放した)。
    Empty,
    /// 空いている。
    Free(Vec<f32>),
    /// 値に貸している。
    Lent,
}

impl Workspace {
    /// 空の作業領域。
    pub fn new() -> Workspace {
        Workspace::default()
    }

    /// 抱えている領域をすべて手放す。
    pub fn clear(&mut self) {
        self.buffers = Vec::new();
    }

    /// いま抱えている領域のバイト数。
    pub fn retained_bytes(&self) -> usize {
        self.buffers.iter().map(|(v, _)| v.len()).sum::<usize>() * size_of::<f32>()
    }

    /// これまでに新しく確保したバイト数の合計 (使い回した分は数えない)。同じ大きさの入力を続けて
    /// 実行し、出力を [`Workspace::recycle`] で返していれば、2 回目からは増えない。
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }

    /// 読み終えたテンソルの領域を返す (次の実行で使い回す)。
    pub fn recycle(&mut self, tensor: Tensor) {
        let data = tensor.into_buffer();
        if !data.is_empty() {
            self.buffers.push((data, self.run));
            self.trim();
        }
    }

    /// 抱える領域を、数の上限 (`keep`) まで減らす。長く使っていないものから手放す (同じなら、
    /// 小さいものから)。
    ///
    /// 実行の領域と、返された出力 1 つを超える手持ちは、次の実行で使い切れない。大きさの違う入力を
    /// 続けて実行したときに、返された出力や、どの領域にも当たらなくなった領域が増え続けることを防ぐ。
    fn trim(&mut self) {
        while self.buffers.len() > self.keep.max(1) {
            let stale = (0..self.buffers.len())
                .min_by_key(|&i| (self.buffers[i].1, self.buffers[i].0.len()))
                .expect("the list is not empty");
            self.buffers.swap_remove(stale);
        }
    }

    /// 割り当て `plan` の領域に、抱えている領域を当てる。足りない領域は、最初に使うときに確保する。
    ///
    /// 大きい領域から順に、足りるいちばん小さいものを当てる (同じ大きさなら、グラフの出力の領域を
    /// 先にする。出力は値と同じ大きさの手持ちが当たれば写さずに渡せるので、同じ大きさの途中の値に
    /// 先に取らせない)。確保が要るときは、どの領域にも当たらなかった手持ちを手放す (使わない領域を
    /// 抱えたまま増やさない)。`budget` が [`Budget::Peak`] なら、領域を最後に使ったノードの後すぐに
    /// 手放す。
    pub(crate) fn bind(&mut self, plan: &Plan, budget: Budget) -> Slots {
        self.run += 1;
        self.keep = self.keep.max(plan.slot_len.len() + 1);
        let mut order: Vec<usize> = (0..plan.slot_len.len()).collect();
        order.sort_by_key(|&s| (std::cmp::Reverse(plan.slot_len[s]), s != plan.output_slot));
        let mut buffers: Vec<Lot> = (0..plan.slot_len.len()).map(|_| Lot::Empty).collect();
        let mut grows = false;
        for slot in order {
            let need = plan.slot_len[slot];
            let best = self
                .buffers
                .iter()
                .enumerate()
                .filter(|(_, (v, _))| v.len() >= need)
                .min_by_key(|(_, (v, _))| v.len())
                .map(|(i, _)| i);
            match best {
                Some(i) => buffers[slot] = Lot::Free(self.buffers.swap_remove(i).0),
                None => grows = true,
            }
        }
        if grows {
            self.buffers.clear();
        }
        Slots {
            buffers,
            len: plan.slot_len.clone(),
            last: plan.slot_last.clone(),
            drop_after_use: budget == Budget::Peak,
            allocated: 0,
        }
    }

    /// 実行に当てていた領域を戻す。
    pub(crate) fn release(&mut self, slots: Slots) {
        self.allocated += slots.allocated;
        for lot in slots.buffers {
            if let Lot::Free(data) = lot {
                self.buffers.push((data, self.run));
            }
        }
        self.trim();
    }

    /// 抱えている領域を `value` で埋める (試験用。結果が中身によらないことを確かめる)。
    #[cfg(test)]
    pub(crate) fn poison(&mut self, value: f32) {
        for (v, _) in &mut self.buffers {
            v.fill(value);
        }
    }
}

impl Slots {
    /// 領域 `slot` を、`len` 要素の値の領域として借りる。中身は決まっていない (前の値が残って
    /// いる) ので、全要素を書いてから読むこと。
    ///
    /// 割り当ては、寿命が重なる値を同じ領域に入れない。借りようとした領域を別の値が使っていれば、
    /// 割り当てか実行の誤り。
    pub(crate) fn take(&mut self, slot: usize, len: usize) -> Result<Buf> {
        if len == 0 {
            return Ok(Buf {
                data: Vec::new(),
                len: 0,
                slot: NO_SLOT,
            });
        }
        let unavailable = || Error::internal("a planned buffer is not available");
        let size = *self.len.get(slot).ok_or_else(unavailable)?;
        if size < len {
            return Err(unavailable());
        }
        let data = match std::mem::replace(&mut self.buffers[slot], Lot::Lent) {
            Lot::Free(data) => data,
            Lot::Empty => {
                self.allocated += (size * size_of::<f32>()) as u64;
                vec![0.0; size]
            }
            Lot::Lent => return Err(unavailable()),
        };
        Ok(Buf { data, len, slot })
    }

    /// ノード `at` で読み終えた値の領域を戻す。
    pub(crate) fn give(&mut self, buf: Buf, at: usize) {
        if let Some(lot) = self.buffers.get_mut(buf.slot) {
            *lot = if self.drop_after_use && at >= self.last[buf.slot] {
                Lot::Empty
            } else {
                Lot::Free(buf.data)
            };
        }
    }

    /// グラフの出力の値の領域を、呼び出し側に渡すテンソルにする。
    ///
    /// 領域はそのまま渡す (割り当てから外れる。[`Workspace::recycle`] で返せば、次の実行で使い
    /// 回せる)。割り当ては、出力の値に、値と同じ大きさの専用の領域を当てる。ただし、手持ちから
    /// 当たった領域が値の 2 倍を超えるとき (もっと大きい入力の実行で使った領域) は渡さず、値だけを
    /// 写した列を渡して、領域は割り当てに残す (呼び出し側に余分な容量を持たせない)。写した列が
    /// 返されれば、次の実行では、それが出力の領域に当たる。
    pub(crate) fn output_tensor(&mut self, buf: Buf, shape: Vec<usize>) -> Tensor {
        if buf.data.len() > buf.len.saturating_mul(2) {
            let tensor = Tensor::from_buffer(shape, buf.as_slice().to_vec(), buf.len);
            self.allocated += (buf.len * size_of::<f32>()) as u64;
            self.give(buf, usize::MAX);
            return tensor;
        }
        if let Some(lot) = self.buffers.get_mut(buf.slot) {
            *lot = Lot::Empty;
        }
        Tensor::from_buffer(shape, buf.data, buf.len)
    }
}
impl fmt::Debug for Workspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("buffers", &self.buffers.len())
            .field("retained_bytes", &self.retained_bytes())
            .field("allocated_bytes", &self.allocated)
            .finish()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn plan(slot_len: &[usize]) -> Plan {
        Plan {
            inplace: Vec::new(),
            out_slot: Vec::new(),
            widen: Vec::new(),
            scratch: Vec::new(),
            slot_len: slot_len.to_vec(),
            slot_last: vec![usize::MAX; slot_len.len()],
            output_slot: NO_SLOT,
        }
    }

    /// すべての領域を 1 度借りて戻す (領域は、借りたときに確保される)。
    fn touch(slots: &mut Slots, plan: &Plan) {
        for (slot, &len) in plan.slot_len.iter().enumerate() {
            let buf = slots.take(slot, len).unwrap();
            slots.give(buf, 0);
        }
    }

    #[test]
    fn held_buffers_are_bound_to_the_slots_they_fit() {
        let mut ws = Workspace::new();
        let first = plan(&[30, 100, 40]);
        let mut slots = ws.bind(&first, Budget::Total);
        // 領域は、借りるまで確保しない
        assert_eq!(slots.allocated, 0);
        touch(&mut slots, &first);
        ws.release(slots);
        assert_eq!(ws.allocated_bytes(), 170 * 4);
        assert_eq!(ws.retained_bytes(), 170 * 4);

        // 同じ割り当てと、小さい割り当ては、手持ちで足りる (新しく確保しない)
        for again in [plan(&[30, 100, 40]), plan(&[20, 90, 35])] {
            let mut slots = ws.bind(&again, Budget::Total);
            // 大きい領域から、足りるいちばん小さい手持ちを当てる
            let big = slots.take(1, again.slot_len[1]).unwrap();
            assert_eq!(big.data.len(), 100);
            slots.give(big, 0);
            touch(&mut slots, &again);
            ws.release(slots);
            assert_eq!(ws.allocated_bytes(), 170 * 4);
            assert_eq!(ws.retained_bytes(), 170 * 4);
        }

        // 足りない領域だけを確保し、どの領域にも当たらなかった手持ちは手放す
        let wider = plan(&[30, 250, 40]);
        let mut slots = ws.bind(&wider, Budget::Total);
        touch(&mut slots, &wider);
        ws.release(slots);
        assert_eq!(ws.allocated_bytes(), (170 + 250) * 4);
        assert_eq!(ws.retained_bytes(), (30 + 250 + 40) * 4);
    }

    #[test]
    fn a_slot_is_lent_once_and_empty_values_need_no_slot() {
        let mut ws = Workspace::new();
        let mut slots = ws.bind(&plan(&[8, 4]), Budget::Total);
        let mut value = slots.take(1, 3).unwrap();
        value.as_mut_slice().copy_from_slice(&[2.0, 3.0, 4.0]);
        // 貸している領域は、戻すまで借りられない
        assert!(slots.take(1, 2).is_err());
        slots.give(value, 0);
        let again = slots.take(1, 2).unwrap();
        slots.give(again, 0);
        // 領域より大きい値と、割り当てに無い領域は借りられない
        assert!(slots.take(0, 9).is_err());
        assert!(slots.take(2, 1).is_err());
        // 要素の無い値は領域を使わない
        let empty = slots.take(NO_SLOT, 0).unwrap();
        assert!(empty.as_slice().is_empty());
        slots.give(empty, 0);
        ws.release(slots);
        // 借りなかった領域 0 は、確保していない
        assert_eq!(ws.retained_bytes(), 4 * 4);
    }

    #[test]
    fn a_run_that_drops_its_buffers_frees_each_slot_after_its_last_use() {
        let mut ws = Workspace::new();
        let mut plan = plan(&[8, 4]);
        plan.slot_last = vec![3, 5];
        let mut slots = ws.bind(&plan, Budget::Peak);
        // 最後に使うノードより前に戻した領域は、次の値に回す
        let a = slots.take(0, 8).unwrap();
        slots.give(a, 2);
        let a = slots.take(0, 6).unwrap();
        assert_eq!(slots.allocated, 8 * 4);
        // 最後に使うノードで戻した領域は手放す
        slots.give(a, 3);
        assert!(matches!(slots.buffers[0], Lot::Empty));
        let b = slots.take(1, 4).unwrap();
        slots.give(b, 5);
        ws.release(slots);
        assert_eq!(ws.retained_bytes(), 0);
        assert_eq!(ws.allocated_bytes(), 12 * 4);
    }

    #[test]
    fn the_output_takes_its_buffer_unless_the_buffer_is_over_twice_its_size() {
        let mut ws = Workspace::new();
        let mut slots = ws.bind(&plan(&[8, 100]), Budget::Total);
        // 値の 2 倍までの領域は、そのまま渡す。テンソルは値の要素だけを見せる
        let mut out = slots.take(0, 5).unwrap();
        out.as_mut_slice().copy_from_slice(&[1.0; 5]);
        let tensor = slots.output_tensor(out, vec![5]);
        assert_eq!(tensor.data(), [1.0; 5]);
        // 2 倍を超える領域は渡さず、値だけを写す。領域は割り当てに残る
        let mut out = slots.take(1, 3).unwrap();
        out.as_mut_slice().copy_from_slice(&[2.0, 3.0, 4.0]);
        let small = slots.output_tensor(out, vec![3]);
        assert_eq!(small.clone().into_parts().1.capacity(), 3);
        assert_eq!(small.data(), [2.0, 3.0, 4.0]);
        ws.release(slots);
        assert_eq!(ws.retained_bytes(), 100 * 4);
        // 返したテンソルの領域は、丸ごと使い回せる
        ws.recycle(tensor);
        assert_eq!(ws.retained_bytes(), 108 * 4);
        ws.recycle(small);
        assert_eq!(ws.retained_bytes(), 111 * 4);
        ws.clear();
        assert_eq!(ws.retained_bytes(), 0);
    }

    /// 同じ割り当ての実行を繰り返し、出力を返す。出力の領域 (値と同じ大きさ) は、返されれば次の
    /// 実行の出力にそのまま当たる。抱える量も確保した量も、2 回目から増えない。
    #[test]
    fn an_output_that_is_handed_back_is_bound_to_the_output_slot_again() {
        let mut ws = Workspace::new();
        let with_output = plan(&[4096, 512]);
        let mut sizes = Vec::new();
        for round in 0..4 {
            let mut slots = ws.bind(&with_output, Budget::Total);
            let big = slots.take(0, 4096).unwrap();
            slots.give(big, 0);
            let mut out = slots.take(1, 512).unwrap();
            out.as_mut_slice().fill(round as f32);
            let tensor = slots.output_tensor(out, vec![512]);
            ws.release(slots);
            ws.recycle(tensor);
            sizes.push((ws.retained_bytes(), ws.allocated_bytes()));
        }
        assert_eq!(sizes, [((4096 + 512) * 4, (4096 + 512) * 4); 4]);
    }

    /// 大きい入力の実行の後で、小さい入力を繰り返す。出力の領域に大きい手持ちが当たるので、最初は
    /// 値を写して渡すが、返された列が次から出力の領域に当たり、確保は 1 回で止まる。抱える数が
    /// 上限を超えたら、長く使っていない領域から手放す (返されたばかりの小さい列を手放さない)。
    #[test]
    fn the_least_recently_used_buffer_goes_first_when_too_many_are_held() {
        let mut ws = Workspace::new();
        let large = plan(&[1000, 400]);
        let mut slots = ws.bind(&large, Budget::Total);
        touch(&mut slots, &large);
        ws.release(slots);
        // 抱える数の上限は 3。もう 1 つ返されるまでは、どれも抱える
        ws.recycle(Tensor::from_parts(vec![300], vec![0.0; 300]));
        assert_eq!(ws.retained_bytes(), 1700 * 4);

        let small = plan(&[100, 40]);
        let mut history = Vec::new();
        for _ in 0..4 {
            let mut slots = ws.bind(&small, Budget::Total);
            let scratch = slots.take(0, 100).unwrap();
            slots.give(scratch, 0);
            let out = slots.take(1, 40).unwrap();
            let tensor = slots.output_tensor(out, vec![40]);
            ws.release(slots);
            ws.recycle(tensor);
            history.push((ws.allocated_bytes(), ws.retained_bytes()));
        }
        // 1 回目: 領域 0 に 300、出力の領域に 400 が当たり (40 の 2 倍を超える)、写した 40 を渡す
        // (確保は 40 だけ)。返されると 4 つになるので、この実行で使わなかった 1000 を手放す。
        // 2 回目からは、出力の領域に 40 が当たり、確保しない
        let allocated = (1400 + 40) * 4;
        let retained = (300 + 400 + 40) * 4;
        assert_eq!(history, [(allocated, retained); 4]);
    }

    /// 途中の値と出力が同じ大きさの割り当てで、大きい入力と小さい入力を交互に実行する。同じ
    /// 大きさの領域では、出力の領域を先に当てるので、返された小さい出力が次の小さい実行の出力に
    /// 当たる (途中の値が先に取ると、出力には大きい手持ちが当たり、写して確保し直すことを
    /// 繰り返す)。確保は、最初の小さい実行で値を写す 1 回で止まる。
    #[test]
    fn equal_slots_bind_the_output_first_so_alternating_sizes_stop_allocating() {
        let with_output = |len: usize| {
            let mut plan = plan(&[len, len]);
            plan.output_slot = 1;
            plan
        };
        let mut ws = Workspace::new();
        let mut allocated = Vec::new();
        for len in [400, 100, 400, 100, 400, 100] {
            let plan = with_output(len);
            let mut slots = ws.bind(&plan, Budget::Total);
            let scratch = slots.take(0, len).unwrap();
            slots.give(scratch, 0);
            let out = slots.take(1, len).unwrap();
            let tensor = slots.output_tensor(out, vec![len]);
            ws.release(slots);
            ws.recycle(tensor);
            allocated.push(ws.allocated_bytes() / 4);
        }
        assert_eq!(allocated, [800, 900, 900, 900, 900, 900]);
        assert_eq!(ws.retained_bytes(), 900 * 4);
    }
}
