//! CTC の prefix beam search。
//!
//! 旧エンジンと同じ規則で、各フレームの値に Softmax の対数をかけ、ビーム (文字列の接頭辞) ごとに
//! blank で終わる経路と文字で終わる経路の対数確率を足し合わせ、上位 `width` 個の接頭辞を残す。
//! 同じ接頭辞への寄与は文字列で合わせる。
//!
//! 旧エンジンはビームをハッシュ表で持ち、どの順に足すか、同点をどう並べるかが決まっていなかった。
//! ここではビームを (確率の降順、接頭辞の文字列の昇順) に並べ、その順に足す。文字の重複のない表では、
//! 1 つの経路の値に寄与するのは高々 2 つ (同じ接頭辞に留まる経路と、1 文字短い接頭辞を延ばす経路)
//! で、2 つの和は順によらないので、値は旧エンジンとビットまで同じになる。違いうるのは同点の扱い
//! だけ。
//!
//! 計算は、ほかの接頭辞と合わさらない延長 (ほとんどのクラス) を、文字列を作らずに値だけで比べる。
//! 文字列を作るのは残す `width` 個だけ。

use std::cmp::Ordering;

use miwake_core::{Execution, Result};

use super::log_sum_exp;
use crate::classes::Classes;
use crate::diagnostics::Decoded;

/// 1 つのビーム。
#[derive(Clone, Debug)]
struct Beam {
    prefix: String,
    last: Option<char>,
    /// blank で終わる経路の対数確率。
    blank: f64,
    /// 文字で終わる経路の対数確率。
    text: f64,
}

impl Beam {
    fn score(&self) -> f64 {
        log_sum_exp(self.blank, self.text)
    }
}

/// 次のフレームの候補。
#[derive(Clone, Copy, Debug)]
enum Key {
    /// 前のビーム `i` と同じ接頭辞。
    Stay(usize),
    /// 前のビーム `i` の接頭辞に文字を足したもの。
    Extend(usize, char),
}

/// `data` は `[T, C]` (C = `class_count`)。
pub(super) fn search(
    data: &[f32],
    t: usize,
    class_count: usize,
    classes: &Classes,
    width: usize,
    mask: Option<&[bool]>,
    execution: &Execution,
) -> Result<Decoded> {
    if width == 0 || class_count <= 1 {
        return Ok(Decoded::default());
    }
    let mut beams = vec![Beam {
        prefix: String::new(),
        last: None,
        blank: 0.0,
        text: f64::NEG_INFINITY,
    }];
    let mut step = Step::new(class_count);
    // 正規化の前に候補を絞る。作業領域はマスクがあるときだけ 1 フレーム分使う。
    let mut masked = Vec::new();
    for frame in data.chunks_exact(class_count) {
        execution.check()?;
        let frame = if let Some(mask) = mask {
            masked.clear();
            masked.extend(frame.iter().zip(mask).map(
                |(&v, &keep)| {
                    if keep { v } else { f32::NEG_INFINITY }
                },
            ));
            &masked[..]
        } else {
            frame
        };
        beams = step.run(&beams, frame, classes, width);
    }
    execution.check()?;
    let Some(best) = beams.first() else {
        return Ok(Decoded::default());
    };
    let confidence = (best.score() / t as f64).exp() as f32;
    Ok(Decoded::new(best.prefix.clone(), confidence))
}

/// フレームごとの作業領域。
struct Step {
    /// クラスごとの Softmax の対数 (候補にならないクラスは `-∞`)。
    lp: Vec<f64>,
    /// 候補のクラスとその文字 (blank 以外で、値が有限で、文字のあるもの)。ID の昇順。
    candidates: Vec<(usize, char)>,
    /// ほかの経路と合わさりうる候補 (値の降順、同じ値なら ID の昇順)。
    special: Vec<(usize, char)>,
}

impl Step {
    fn new(class_count: usize) -> Step {
        Step {
            lp: vec![f64::NEG_INFINITY; class_count],
            candidates: Vec::with_capacity(class_count),
            special: Vec::new(),
        }
    }

    fn run(&mut self, beams: &[Beam], frame: &[f32], classes: &Classes, width: usize) -> Vec<Beam> {
        let blank = classes.blank();
        log_softmax(frame, &mut self.lp);
        self.candidates.clear();
        for (id, &lp) in self.lp.iter().enumerate() {
            if id != blank
                && lp.is_finite()
                && let Some(ch) = classes.char(id)
            {
                self.candidates.push((id, ch));
            }
        }

        // ビームごとの値と、1 文字足すとほかのビームになる文字 (子)
        let lpp: Vec<f64> = beams.iter().map(Beam::score).collect();
        let children: Vec<Vec<(char, usize)>> = beams
            .iter()
            .map(|parent| {
                beams
                    .iter()
                    .enumerate()
                    .filter_map(|(j, child)| {
                        let last = child.last?;
                        let stem = &child.prefix[..child.prefix.len() - last.len_utf8()];
                        (stem == parent.prefix).then_some((last, j))
                    })
                    .collect()
            })
            .collect();
        let is_special = |i: usize, id: usize, ch: char| {
            Some(ch) == beams[i].last
                || classes.shares_char(id)
                || children[i].iter().any(|&(c, _)| c == ch)
        };

        // 合わさりうる候補は、旧エンジンと同じ順 (値の降順、同じ値なら ID の昇順) に足す
        self.special.clear();
        for &(id, ch) in &self.candidates {
            if (0..beams.len()).any(|i| is_special(i, id, ch)) {
                self.special.push((id, ch));
            }
        }
        self.special
            .sort_by(|&(a, _), &(b, _)| frame[b].total_cmp(&frame[a]).then(a.cmp(&b)));

        let mut stay: Vec<Option<(f64, f64)>> = vec![None; beams.len()];
        let mut extended: Vec<(usize, char, f64)> = Vec::new();
        let lp_blank = self.lp.get(blank).copied().unwrap_or(f64::NEG_INFINITY);
        for (i, beam) in beams.iter().enumerate() {
            if lp_blank.is_finite() {
                let entry = stay[i].get_or_insert((f64::NEG_INFINITY, f64::NEG_INFINITY));
                entry.0 = log_sum_exp(entry.0, lpp[i] + lp_blank);
            }
            for &(id, ch) in &self.special {
                if !is_special(i, id, ch) {
                    continue;
                }
                let lp = self.lp[id];
                let to_extension = if beam.last == Some(ch) {
                    // 同じ文字の連続は同じ接頭辞に留まる。blank を挟めば同じ文字を足せる
                    let entry = stay[i].get_or_insert((f64::NEG_INFINITY, f64::NEG_INFINITY));
                    entry.1 = log_sum_exp(entry.1, beam.text + lp);
                    beam.blank + lp
                } else {
                    lpp[i] + lp
                };
                match children[i].iter().find(|&&(c, _)| c == ch) {
                    Some(&(_, j)) => {
                        let entry = stay[j].get_or_insert((f64::NEG_INFINITY, f64::NEG_INFINITY));
                        entry.1 = log_sum_exp(entry.1, to_extension);
                    }
                    None => match extended.iter_mut().find(|e| e.0 == i && e.1 == ch) {
                        Some(entry) => entry.2 = log_sum_exp(entry.2, to_extension),
                        None => extended.push((i, ch, to_extension)),
                    },
                }
            }
        }

        // 上位 width 個を選ぶ
        let mut top = Top::new(beams, width);
        for (i, entry) in stay.iter().enumerate() {
            if let Some((b, t)) = *entry {
                top.offer(log_sum_exp(b, t), Key::Stay(i));
            }
        }
        for &(i, ch, t) in &extended {
            top.offer(t, Key::Extend(i, ch));
        }
        for i in 0..beams.len() {
            for &(id, ch) in &self.candidates {
                if is_special(i, id, ch) {
                    continue;
                }
                top.offer(lpp[i] + self.lp[id], Key::Extend(i, ch));
            }
        }

        top.entries
            .into_iter()
            .map(|(score, key)| match key {
                Key::Stay(i) => {
                    // 同じ接頭辞に留まる候補は、その経路の値があるときだけ出している
                    let (b, t) = stay[i].expect("a kept prefix has a path");
                    Beam {
                        blank: b,
                        text: t,
                        ..beams[i].clone()
                    }
                }
                Key::Extend(i, ch) => {
                    let mut prefix = String::with_capacity(beams[i].prefix.len() + ch.len_utf8());
                    prefix.push_str(&beams[i].prefix);
                    prefix.push(ch);
                    // 延長は文字で終わる経路だけ。値はそのまま確率
                    Beam {
                        prefix,
                        last: Some(ch),
                        blank: f64::NEG_INFINITY,
                        text: score,
                    }
                }
            })
            .collect()
    }
}

/// 上位の候補 (値の降順、同じ値なら接頭辞の昇順)。
struct Top<'a> {
    beams: &'a [Beam],
    width: usize,
    entries: Vec<(f64, Key)>,
}

impl<'a> Top<'a> {
    fn new(beams: &'a [Beam], width: usize) -> Top<'a> {
        Top {
            beams,
            width,
            entries: Vec::with_capacity(width.min(1024) + 1),
        }
    }

    /// `a` が `b` より前に並ぶか。
    fn before(&self, a: (f64, Key), b: (f64, Key)) -> bool {
        match a.0.total_cmp(&b.0) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.prefix_cmp(a.1, b.1) == Ordering::Less,
        }
    }

    fn offer(&mut self, score: f64, key: Key) {
        if self.entries.len() == self.width {
            let worst = self.entries[self.width - 1];
            // ほとんどの候補はここで落ちる
            if score.total_cmp(&worst.0) == Ordering::Less || !self.before((score, key), worst) {
                return;
            }
            self.entries.pop();
        }
        let mut at = self.entries.len();
        while at > 0 && self.before((score, key), self.entries[at - 1]) {
            at -= 1;
        }
        self.entries.insert(at, (score, key));
    }

    fn prefix_cmp(&self, a: Key, b: Key) -> Ordering {
        let parts = |key: Key| match key {
            Key::Stay(i) => (self.beams[i].prefix.as_str(), None),
            Key::Extend(i, ch) => (self.beams[i].prefix.as_str(), Some(ch)),
        };
        let (pa, ca) = parts(a);
        let (pb, cb) = parts(b);
        let mut ba = [0u8; 4];
        let mut bb = [0u8; 4];
        let sa: &[u8] = ca.map_or(&[], |c| c.encode_utf8(&mut ba).as_bytes());
        let sb: &[u8] = cb.map_or(&[], |c| c.encode_utf8(&mut bb).as_bytes());
        pa.bytes()
            .chain(sa.iter().copied())
            .cmp(pb.bytes().chain(sb.iter().copied()))
    }
}

/// クラスごとの Softmax の対数。有限でない値と、有限の値が無いか和が正の有限にならないフレームの
/// 値は `-∞`。
fn log_softmax(frame: &[f32], lp: &mut [f64]) {
    let max = frame
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let log_sum = if max.is_finite() {
        let sum: f64 = frame
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(|x| (f64::from(x) - max).exp())
            .sum();
        (sum.is_finite() && sum > 0.0).then(|| sum.ln())
    } else {
        None
    };
    for (l, &v) in lp.iter_mut().zip(frame) {
        *l = match log_sum {
            Some(log_sum) if v.is_finite() => f64::from(v) - max - log_sum,
            _ => f64::NEG_INFINITY,
        };
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::testutil::{classes, one_hot};

    fn search(
        data: &[f32],
        t: usize,
        c: usize,
        table: &Classes,
        width: usize,
        mask: Option<&[bool]>,
    ) -> Decoded {
        super::search(data, t, c, table, width, mask, &Execution::default()).unwrap()
    }

    /// 定義どおりの実装 (接頭辞ごとの表を作り、すべての候補を並べ替える)。ビームを (確率の降順、
    /// 接頭辞の昇順) に並べ、その順に足す。
    fn reference(data: &[f32], t: usize, c: usize, table: &Classes, width: usize) -> Decoded {
        if width == 0 || c <= 1 {
            return Decoded::default();
        }
        let blank = table.blank();
        let neg = f64::NEG_INFINITY;
        let mut beams: Vec<(String, (f64, f64))> = vec![(String::new(), (0.0, neg))];
        let mut lp = vec![neg; c];
        for raw in data.chunks_exact(c) {
            log_softmax(raw, &mut lp);
            let mut candidates: Vec<(usize, f32)> = raw
                .iter()
                .copied()
                .enumerate()
                .filter(|&(id, v)| id != blank && v.is_finite())
                .collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut next: BTreeMap<String, (f64, f64)> = BTreeMap::new();
            for (prefix, (pb, pnb)) in &beams {
                let lpp = log_sum_exp(*pb, *pnb);
                if lp[blank].is_finite() {
                    let e = next.entry(prefix.clone()).or_insert((neg, neg));
                    e.0 = log_sum_exp(e.0, lpp + lp[blank]);
                }
                for &(id, _) in &candidates {
                    let lpc = lp[id];
                    let Some(ch) = table.char(id) else { continue };
                    if !lpc.is_finite() {
                        continue;
                    }
                    let extended = format!("{prefix}{ch}");
                    if prefix.ends_with(ch) {
                        let e = next.entry(prefix.clone()).or_insert((neg, neg));
                        e.1 = log_sum_exp(e.1, pnb + lpc);
                        let e = next.entry(extended).or_insert((neg, neg));
                        e.1 = log_sum_exp(e.1, pb + lpc);
                    } else {
                        let e = next.entry(extended).or_insert((neg, neg));
                        e.1 = log_sum_exp(e.1, lpp + lpc);
                    }
                }
            }
            let mut scored: Vec<(String, (f64, f64))> = next.into_iter().collect();
            scored.sort_by(|a, b| {
                log_sum_exp(b.1.0, b.1.1)
                    .total_cmp(&log_sum_exp(a.1.0, a.1.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(width);
            beams = scored;
        }
        match beams.first() {
            Some((text, (pb, pnb))) => Decoded::new(
                text.clone(),
                (log_sum_exp(*pb, *pnb) / t as f64).exp() as f32,
            ),
            None => Decoded::default(),
        }
    }

    /// 決まった種の擬似乱数 (xorshift)。
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn candidates_keep_the_id_order_and_merging_ones_the_value_order() {
        // 'a' を 3 つのクラス (ID 1, 3, 5) が共有する。ID 4 は文字が無い
        let table = Classes::from_labels(
            [
                None,
                Some("a"),
                Some("b"),
                Some("a"),
                Some(""),
                Some("a"),
                Some("c"),
            ],
            0,
        );
        let frame = [0.1, 0.2, 0.9, 0.5, 0.7, 0.2, f32::NEG_INFINITY];
        let mut step = Step::new(table.len());
        let start = [Beam {
            prefix: String::new(),
            last: None,
            blank: 0.0,
            text: f64::NEG_INFINITY,
        }];
        step.run(&start, &frame, &table, 3);
        // 候補は ID の昇順。blank、文字の無いクラス、値が有限でないクラスは入らない
        assert_eq!(step.candidates, [(1, 'a'), (2, 'b'), (3, 'a'), (5, 'a')]);
        // 合わさりうる候補 (ここでは文字を共有するクラス) は、フレームの値の降順、同じ値なら ID の昇順
        assert_eq!(step.special, [(3, 'a'), (1, 'a'), (5, 'a')]);
        // ビームの最後の文字と同じ文字のクラスも合わさる
        let after_b = [Beam {
            prefix: "b".into(),
            last: Some('b'),
            blank: f64::NEG_INFINITY,
            text: 0.0,
        }];
        step.run(&after_b, &frame, &table, 3);
        assert_eq!(step.candidates, [(1, 'a'), (2, 'b'), (3, 'a'), (5, 'a')]);
        assert_eq!(step.special, [(2, 'b'), (3, 'a'), (1, 'a'), (5, 'a')]);
    }

    #[test]
    fn masked_classes_contribute_neither_paths_nor_probability_mass() {
        let table = classes(&["汉", "漢", "한"]);
        let mask = table.mask(crate::Charset::Japanese);
        let data = [0., 99., 3., 98., 5., 99., 0., 98., 0., 99., 3., 98.];
        let actual = search(&data, 3, 4, &table, 5, mask);
        let expected = reference(&[0., 3., 5., 0., 0., 3.], 3, 2, &classes(&["漢"]), 5);
        assert_eq!(actual.text, "漢漢");
        assert_eq!(actual, expected);
    }

    #[test]
    fn simple_sequences_decode_like_greedy() {
        let table = classes(&["a", "b", "c"]);
        let data = one_hot(&[1, 1, 2], 4, 10.0, -10.0);
        assert_eq!(search(&data, 3, 4, &table, 5, None).text, "ab");
        let table = classes(&["a", "b"]);
        let data = one_hot(&[1, 0, 1], 3, 10.0, -10.0);
        assert_eq!(search(&data, 3, 3, &table, 5, None).text, "aa");
        let data = one_hot(&[1, 2], 3, 10.0, -10.0);
        assert_eq!(search(&data, 2, 3, &table, 1, None).text, "ab");
    }

    #[test]
    fn degenerate_inputs_decode_to_nothing() {
        let table = classes(&["a"]);
        assert_eq!(
            search(&[0.0, 1.0], 1, 2, &table, 0, None),
            Decoded::default()
        );
        assert_eq!(search(&[1.0], 1, 1, &table, 5, None), Decoded::default());
        assert_eq!(search(&[], 1, 2, &table, 5, None).text, "");
        let d = search(&[f32::NAN, 1.0], 1, 2, &table, 5, None);
        assert_eq!(d.text, "a");
        assert!(d.confidence.is_finite());
        // 有限の値が無いフレームではビームが消える
        assert_eq!(
            search(&[f32::NAN; 4], 2, 2, &table, 5, None),
            Decoded::default()
        );
    }

    #[test]
    fn matches_the_reference_on_random_frames() {
        let tables = [
            classes(&["a", "b", "c", "d", "e"]),
            // 同じ文字のクラス (合わさる経路が 3 つ以上になる)
            classes(&["a", "b", "a", "c", "b"]),
            // 多バイトの文字と、文字の無いクラス
            Classes::from_labels(
                [
                    None,
                    Some("あ"),
                    Some(""),
                    Some("😀x"),
                    Some("a"),
                    Some("あ"),
                ],
                0,
            ),
            // blank が最後
            Classes::from_labels([Some("a"), Some("b"), Some("c"), None], 3),
        ];
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for (n, table) in tables.iter().enumerate() {
            let c = table.len();
            for case in 0..150 {
                let t = 1 + rng.below(9) as usize;
                let width = rng.below(7) as usize;
                // 値は少ない種類から選び、同点を多くする
                let data: Vec<f32> = (0..t * c)
                    .map(|_| match rng.below(12) {
                        0 => f32::NEG_INFINITY,
                        1 if case % 5 == 0 => f32::NAN,
                        k => (k as f32 - 6.0) * 0.5,
                    })
                    .collect();
                let fast = search(&data, t, c, table, width, None);
                let slow = reference(&data, t, c, table, width);
                assert_eq!(fast.text, slow.text, "table {n} case {case}");
                assert_eq!(
                    fast.confidence.to_bits(),
                    slow.confidence.to_bits(),
                    "table {n} case {case}"
                );
            }
        }
    }
}
