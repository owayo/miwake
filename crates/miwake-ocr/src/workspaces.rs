//! 認識モデルの作業領域の置き場。
//!
//! 行ごとの認識は、同じモデルを続けて実行する。作業領域 ([`Workspace`]) を行の間で使い回すと、値の
//! 領域を確保し直さない。大きな領域は、確保するたびに OS から新しいページを受け取り、最初に触れた
//! ときにページごとの割り込みが起きるので、行ごとに確保し直すと、その分だけ遅くなる。
//!
//! 行は並列に読むので、作業領域は同時に読む行の数だけ要る。置き場は、空いている作業領域を持ち、
//! 行を読む間だけ貸す ([`Workspaces::lease`])。結果は、どの作業領域を借りたかによらない
//! (作業領域の中身は、モデルの実行の結果に関わらない)。
//!
//! 空いている作業領域が抱える領域の合計は、どの時点でも [`KEEP_BYTES`] を超えない。返すと超える
//! ときは、置き場に置く前に、大きいものから手放す。読んでいる途中の行の作業領域は、この合計に
//! 入らない。

use std::sync::{Mutex, MutexGuard};

use miwake_nn::Workspace;

/// 空いている作業領域が抱える領域の、合計のバイト数の上限。
///
/// 認識モデル (PP-OCRv6 medium) の作業領域は、入力の幅 320 の行で約 9.5 MiB を抱える (幅にほぼ
/// 比例する)。40 MiB は、その幅の行を 4 行並べて読むときの分。
pub(crate) const KEEP_BYTES: usize = 40 << 20;

/// 空いている作業領域と、それを貸したときの入力の要素数の、これまでの最大。
///
/// 要素数は、作業領域がどの大きさの入力に足りる領域を持っていそうかの目安 ([`Workspaces::lease`] が、
/// 貸す作業領域を選ぶのに使う)。貸した行の実行が中断されたときや、出力を診断の記録に残して返さな
/// かったときは、その大きさの入力に足りる領域を持っていないことがある。足りない領域は、次の実行が
/// 確保する (結果は変わらない)。
struct Idle {
    workspace: Workspace,
    served: usize,
}

/// 作業領域の置き場。`&self` を複数のスレッドから同時に使える。
#[derive(Default)]
pub(crate) struct Workspaces {
    idle: Mutex<Vec<Idle>>,
}

impl Workspaces {
    /// 要素数 `len` の入力を読むための作業領域を借りる。借りたもの ([`Lease`]) を捨てると、置き場に
    /// 戻る。
    ///
    /// 空いているもののうち、`len` 以上の入力に貸したことがある、いちばん小さいものを貸す (その
    /// 大きさの入力に足りる領域を、もう持っていることが多い)。無ければ、いちばん大きい入力に貸した
    /// もの (足りない分だけを確保する)。空いているものが無ければ、新しく作る。
    pub(crate) fn lease(&self, len: usize) -> Lease<'_> {
        let mut idle = self.lock();
        let fits = idle
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.served >= len)
            .min_by_key(|(_, entry)| entry.served)
            .map(|(i, _)| i);
        let largest = || {
            idle.iter()
                .enumerate()
                .max_by_key(|(_, entry)| entry.served)
                .map(|(i, _)| i)
        };
        let entry = match fits.or_else(largest) {
            Some(i) => idle.swap_remove(i),
            None => Idle {
                workspace: Workspace::new(),
                served: 0,
            },
        };
        drop(idle);
        Lease {
            home: self,
            workspace: Some(entry.workspace),
            served: entry.served.max(len),
        }
    }

    /// 作業領域を置き場に戻す。置くと、空いている作業領域の合計が [`KEEP_BYTES`] を超えるときは、
    /// 置く前に、返されたものも含めて大きいものから手放す (同じ大きさなら、前から空いているもの
    /// から。1 つで上限を超える作業領域は、置かない)。
    fn give(&self, workspace: Workspace, served: usize) {
        let size = workspace.retained_bytes();
        let mut returned = Some(Idle { workspace, served });
        let mut released = Vec::new();
        {
            let mut idle = self.lock();
            let held: usize = idle.iter().map(|e| e.workspace.retained_bytes()).sum();
            // 返されたものを置いたときの合計
            let mut total = held + size;
            while total > KEEP_BYTES {
                let largest = (0..idle.len())
                    .map(|i| (idle[i].workspace.retained_bytes(), i))
                    .max()
                    .filter(|&(bytes, _)| returned.is_none() || bytes >= size);
                match largest {
                    Some((bytes, i)) => {
                        released.push(idle.swap_remove(i));
                        total -= bytes;
                    }
                    // 返されたものがいちばん大きい
                    None => match returned.take() {
                        Some(entry) => {
                            released.push(entry);
                            total -= size;
                        }
                        // 空いているものだけで上限を超えることは無い
                        None => break,
                    },
                }
            }
            idle.extend(returned);
        }
        // 領域を手放すのは、錠の外で
        drop(released);
    }

    /// 置き場の錠を取る。錠を持ったままパニックしたスレッドがあっても、置き場を空にして続ける
    /// (作業領域は使い回しのためのもので、捨てても結果は変わらない)。空にするときも、領域を
    /// 手放すのは錠の外で行う。
    fn lock(&self) -> MutexGuard<'_, Vec<Idle>> {
        loop {
            match self.idle.lock() {
                Ok(idle) => return idle,
                Err(poisoned) => {
                    let mut idle = poisoned.into_inner();
                    self.idle.clear_poison();
                    let stale = std::mem::take(&mut *idle);
                    drop(idle);
                    drop(stale);
                }
            }
        }
    }

    /// 空いている作業領域の数と、抱える領域の合計のバイト数 (試験用)。
    #[cfg(test)]
    pub(crate) fn idle(&self) -> (usize, usize) {
        let idle = self.lock();
        let bytes = idle.iter().map(|e| e.workspace.retained_bytes()).sum();
        (idle.len(), bytes)
    }

    /// 空いている作業領域が、これまでに新しく確保したバイト数の合計 (試験用)。
    #[cfg(test)]
    pub(crate) fn allocated(&self) -> u64 {
        let idle = self.lock();
        idle.iter().map(|e| e.workspace.allocated_bytes()).sum()
    }
}

/// 借りている作業領域。捨てると置き場に戻る。パニックの途中で捨てたときは、戻さずに手放す。
pub(crate) struct Lease<'a> {
    home: &'a Workspaces,
    workspace: Option<Workspace>,
    served: usize,
}

impl Lease<'_> {
    /// 借りている作業領域。
    pub(crate) fn workspace(&mut self) -> &mut Workspace {
        self.workspace
            .as_mut()
            .expect("the workspace is held until the lease is dropped")
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(workspace) = self.workspace.take()
            && !std::thread::panicking()
        {
            self.home.give(workspace, self.served);
        }
    }
}

#[cfg(test)]
mod tests {
    use miwake_nn::Tensor;

    use super::*;

    /// 借りた作業領域に、`floats` 要素の領域を 1 つ持たせる (読み終えた出力を返したのと同じ)。
    fn hold(lease: &mut Lease<'_>, floats: usize) {
        let tensor = Tensor::new(vec![floats], vec![0.0; floats]).unwrap();
        lease.workspace().recycle(tensor);
    }

    /// `floats` 要素の領域を持つ作業領域を、要素数 `len` の入力を読んだものとして置き場に置く。
    fn stock(home: &Workspaces, len: usize, floats: usize) {
        // 空いているものを借りないように、置き場に無い大きさを指定して新しく作る
        let mut lease = Lease {
            home,
            workspace: Some(Workspace::new()),
            served: len,
        };
        hold(&mut lease, floats);
    }

    #[test]
    fn a_returned_workspace_is_lent_again() {
        let home = Workspaces::default();
        assert_eq!(home.idle(), (0, 0));
        {
            let mut lease = home.lease(100);
            hold(&mut lease, 1000);
            // 借りている間は、置き場に無い
            assert_eq!(home.idle(), (0, 0));
        }
        assert_eq!(home.idle(), (1, 4000));
        // 同じ作業領域が、領域を抱えたまま貸される
        let mut again = home.lease(50);
        assert_eq!(again.workspace().retained_bytes(), 4000);
        assert_eq!(home.idle(), (0, 0));
        // 同時に借りると、2 つ目は新しく作る
        let mut second = home.lease(50);
        assert_eq!(second.workspace().retained_bytes(), 0);
        drop((again, second));
        assert_eq!(home.idle(), (2, 4000));
    }

    #[test]
    fn the_smallest_workspace_that_has_read_such_an_input_is_lent() {
        let home = Workspaces::default();
        for (len, floats) in [(100, 10), (400, 40), (200, 20)] {
            stock(&home, len, floats);
        }
        // 150 以上を読んだもののうち、いちばん小さい 200
        let mut lease = home.lease(150);
        assert_eq!(lease.workspace().retained_bytes(), 20 * 4);
        drop(lease);
        // ちょうどの大きさも足りる
        assert_eq!(home.lease(400).workspace().retained_bytes(), 40 * 4);
        // どれも足りなければ、いちばん大きい入力を読んだもの。返すと、その大きさを読んだことになる
        drop(home.lease(900));
        assert_eq!(home.lease(900).workspace().retained_bytes(), 40 * 4);
        assert_eq!(home.lease(300).workspace().retained_bytes(), 40 * 4);
    }

    #[test]
    fn idle_workspaces_hold_at_most_the_limit_and_the_largest_go_first() {
        let home = Workspaces::default();
        let quarter = KEEP_BYTES / 4 / size_of::<f32>();
        // 上限ちょうどまでは、どれも持つ
        for len in 1..=4 {
            stock(&home, len, quarter);
        }
        assert_eq!(home.idle(), (4, KEEP_BYTES));
        // 超えたら、大きいものから手放す (小さい 1 つを足すと、大きい 1 つが出る)
        stock(&home, 5, 8);
        assert_eq!(home.idle(), (4, KEEP_BYTES / 4 * 3 + 32));
        // 1 つで上限を超えるものは置かない
        stock(&home, 6, KEEP_BYTES / size_of::<f32>() + 1);
        assert_eq!(home.idle(), (4, KEEP_BYTES / 4 * 3 + 32));
        // 空いているものより大きいものを返すと、返されたものを手放す
        stock(&home, 7, quarter + 1);
        assert_eq!(home.idle(), (4, KEEP_BYTES / 4 * 3 + 32));
        // 同じ大きさなら、前から空いているものを手放して、返されたものを置く
        stock(&home, 8, quarter);
        assert_eq!(home.idle(), (4, KEEP_BYTES / 4 * 3 + 32));
        let mut lease = home.lease(8);
        assert_eq!(lease.served, 8);
        assert_eq!(lease.workspace().retained_bytes(), KEEP_BYTES / 4);
    }

    #[test]
    fn a_workspace_dropped_in_a_panic_is_not_returned_and_the_stock_recovers() {
        let home = Workspaces::default();
        stock(&home, 10, 100);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut lease = home.lease(10);
            hold(&mut lease, 100);
            panic!("stop while holding a workspace");
        }));
        assert!(caught.is_err());
        // パニックの途中で捨てた作業領域は戻らない
        assert_eq!(home.idle(), (0, 0));
        // 錠を持ったままパニックしても、置き場は空になって使える
        stock(&home, 10, 100);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _held = home.idle.lock().unwrap();
            panic!("stop while holding the lock");
        }));
        assert!(caught.is_err());
        assert_eq!(home.idle(), (0, 0));
        stock(&home, 10, 100);
        assert_eq!(home.idle(), (1, 400));
    }
}
