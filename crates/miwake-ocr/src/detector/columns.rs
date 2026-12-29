//! 縦に並んだ 1 字の枠を、縦書きの 1 つの列の枠にまとめる。
//!
//! 学習した検出の確率の地図では、縦に並ぶ字の間がつながらず、字ごとの成分になることがある (字が
//! 2〜3 つの列、字送りの広い列)。横に並ぶ字は、同じ字送りでもつながる。字ごとの枠は正方形に近いので、
//! 形から向きが決まらず ([`order::anchor`])、そのままでは字の数だけの横書きの行になる。
//!
//! ここでは、形から向きの決まらない枠 (1 字の枠) が、幅と左右の位置のそろう枠と、字送りの範囲で
//! 上下に続くものを、1 つの列の枠 (元の枠の外接矩形) にまとめる。
//!
//! - 3 つ以上の 1 字の枠が、そろった間隔で並ぶものを、列にする。
//! - 2 つだけの 1 字の枠は、近くに縦書きを支える根拠 (同じ字幅の縦長の枠か、まとめた列) があるとき
//!   だけ、列にする。1 字の横書きの行が 2 つ縦に並んだものと、形だけでは見分けられない。
//! - 1 字の枠が、同じ字幅の縦長の枠と上下に続くときは、縦長の枠も含めて 1 つの列にする。字送りの
//!   広い列では、検出が、字の 2 つ以上をまとめた縦長の枠や、縦に伸びた 1 字の縦長の枠を、1 字の枠と
//!   混ぜて出す。縦長の枠だけの並びは、まとめない。縦長の枠との境の字送りが、その枠の中の字送り
//!   (インクから測れる枠だけ) の 4/3 倍を超えるときは、続けない (列の真下の離れたアイコンや 1 字の
//!   ラベル、真上の 1 字の見出し)。
//! - 横書きの並びと表は、まとめない。列の字の横 (横の中心の間隔が、列の字送りの 1.5 倍以内) に、幅の
//!   そろう枠があるとき (横に字が並ぶ、升目に字が並ぶ、1 字の大きさの値が並ぶ表)、列のどの字の
//!   右 (か、どの字の左) にも、同じ高さに別の枠 (表の値や説明、表のラベル) があるとき、2 つ以上の字の
//!   同じ側に、位置のそろった別の枠か、枠の外のインク (アイコン、ゲージ。離れていても、次の検出の枠
//!   まで探す) があるとき (値の一部が空欄の表も)、2 つ以上の字の同じ側のいちばん近い枠が、行をまたぐ
//!   1 つの塊の枠のとき (検出が、値やゲージの並びをまとめた枠)、どれかの字の横か、列の真上か真下に、
//!   横書きの行があるとき (1 字の見出しの 1 つにだけ説明があるメニュー)。字幅のそろう、隣の縦の列の
//!   字は、表の値に数えない。
//! - 四角の線で囲んだ字 (ボタン) の並び (囲んだ字が 2 つ以上で、半分以上) も、まとめない。
//! - 2 桁の数のように、字が横に 2 つ以上並んだ枠が半分を超える並びも、まとめない。枠に余白が付くと
//!   正方形に近くなるが、短い横書きの行が積まれたもの。
//! - 上下の枠の間に、ほかの枠か、どちらの字のものでもないインク (別の本文や罫線) があれば、そこで
//!   切る。
//! - ルビの子と親の枠は、まとめない (まとめる前の枠で、仮に決める)。ルビの位置と大きさにあって、親に
//!   なりうる枠が 2 つ以上ある枠も、まとめない。
//!
//! まとめた列には、枠の並びから測った字送りを付ける。行末の小さい字まで延ばすときに、升目の周期の
//! 候補にする ([`super::tail::find`])。
//!
//! 1 字のラベルが縦に 3 つ以上並ぶだけの表は、縦書きの列と同じ形なので、列になる。

use miwake_core::Rect;

use super::order;
use crate::Direction;
use crate::plane::Plane;
use crate::ruby;

/// 字送り (上下に続く字の升目の中心の間隔) の、2 つの升目の高さの平均に対する上限 (分子, 分母)。
const PITCH: (u64, u64) = (3, 2);
/// そろった間隔と数える、1 字の枠の並びの字送りの、最大と最小の比の上限 (分子, 分母)。
const EVEN: (u64, u64) = (4, 3);
/// 列の字の横の幅のそろう枠を、横に並ぶ字と数える、横の中心の間隔の、列の字送りに対する上限
/// (分子, 分母)。升目と、1 字の大きさの値が並ぶ表 (横の間隔は行の送りの 1.4 倍ほど) を守る。並んだ
/// 縦の列は、列の送りがこれを超えるときだけ、列ごとにまとめる。
const BESIDE: (u64, u64) = (3, 2);
/// 2 つだけの 1 字の枠を支える根拠を探す距離の、列の幅に対する倍率 ([`order::directions`] が短い枠の
/// 向きを借りる距離と同じ)。横書きの行を、列の字の横に探す距離にも使う。
const NEAR: u64 = 3;
/// 表の値に数えない、隣の縦の列の字の、列の字との間の距離の、字の幅に対する上限。縦書きの行間
/// (字送りの 3 倍ほどの行送りまで) を含み、ラベルから離して置いた表の値 (間が字の幅の 2 倍を超える) を
/// 含まない。
const ADJACENT: u64 = 2;
/// 隣の縦の列の候補と数える、2 つの並びの字幅の平均の比の下限 (分子, 分母)。字より狭い 1 桁の数と、
/// 字より広い 3 桁の数の値の並びを、隣の列の字と見分ける。
const SAME: (u64, u64) = (5, 6);

/// まとめた後の枠 1 つ。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Group {
    /// 元の枠の添字。まとめた列は、元の枠を上から並べたもの、まとめなかった枠は、その枠 1 つ。
    pub members: Vec<usize>,
    /// まとめた列の、枠の並びから測った字送り (ページの画素)。まとめなかった枠は `None`。
    pub pitch: Option<u32>,
}

impl Group {
    /// まとめなかった枠 `i`。
    fn single(i: usize) -> Group {
        Group {
            members: vec![i],
            pitch: None,
        }
    }
}

/// 枠の中心の x 座標 (2 倍) と元の添字。間の枠を探すときには横長の枠も見る。
/// 少数の枠は並べ替えずに全件を調べる。全件走査と索引のどちらでも判定は同じ。
struct Centers {
    by_x: Vec<(u64, usize)>,
    widest: u64,
    scan_len: usize,
}

impl Centers {
    fn new(bounds: &[Rect], indexed: bool) -> Self {
        if !indexed {
            return Self {
                by_x: Vec::new(),
                widest: 0,
                scan_len: bounds.len(),
            };
        }
        let mut by_x: Vec<_> = bounds
            .iter()
            .enumerate()
            .map(|(i, &r)| (center(r).0, i))
            .collect();
        by_x.sort_unstable();
        Self {
            by_x,
            widest: bounds.iter().map(|r| u64::from(r.width)).max().unwrap_or(0),
            scan_len: 0,
        }
    }

    /// 中心の x 座標の差 (2 倍) が `radius` 以内の枠。全件走査なら `by_x` が空。
    fn near(&self, r: Rect, radius: u64) -> impl Iterator<Item = usize> + '_ {
        let x = center(r).0;
        let start = self
            .by_x
            .partition_point(|&(cx, _)| cx < x.saturating_sub(radius));
        let end = self.by_x.partition_point(|&(cx, _)| cx <= x + radius);
        (0..self.scan_len).chain(self.by_x[start..end].iter().map(|&(_, i)| i))
    }

    fn aligned(&self, r: Rect) -> impl Iterator<Item = usize> + '_ {
        // follows は狭い方の幅の 1/4 まで。中心を 2 倍で数えるので r の幅の 1/2 で足りる。
        self.near(r, u64::from(r.width) / 2)
    }
}

/// 検出の枠 `bounds` のうち、縦に並んだ 1 字の枠を、列ごとにまとめる。`binary` はページの二値の画像
/// (0 がインク)。
///
/// 返すのは、まとめた後の枠ごとの、元の枠の添字と字送り。並びは、それぞれの最も小さい添字の順
/// (検出の順)。
pub(super) fn gather(bounds: &[Rect], binary: &Plane) -> Vec<Group> {
    gather_with(bounds, binary, bounds.len() >= 64)
}

fn gather_with(bounds: &[Rect], binary: &Plane, indexed: bool) -> Vec<Group> {
    let n = bounds.len();
    let shapes: Vec<_> = bounds.iter().map(|&r| order::anchor(r)).collect();
    if !shapes.contains(&None) {
        return (0..n).map(Group::single).collect();
    }
    let single = |i: usize| shapes[i].is_none();
    // 列を作れる枠 (1 字の枠と縦長の枠) の、上下に続く組と、その字送り
    let piece = |i: usize| shapes[i] != Some(Direction::Horizontal);
    let centers = Centers::new(bounds, indexed);
    let mut pairs = Vec::new();
    for a in (0..n).filter(|&a| piece(a)) {
        for b in centers.aligned(bounds[a]).filter(|&b| b != a && piece(b)) {
            if let Some(pitch) = follows(bounds[a], bounds[b]) {
                pairs.push((a, b, pitch));
            }
        }
    }
    if !pairs.iter().any(|&(a, b, _)| single(a) || single(b)) {
        return (0..n).map(Group::single).collect();
    }
    // ルビの子と親の枠は除く。ルビの親子は、まとめる前の枠で仮に決める (まとめた後の枠で、改めて
    // 決める)。ルビの位置と大きさにあるのに、親になりうる枠が 2 つ以上あって親が決まらない枠も除く
    // 向きを借りる先が無いときは、directions の既定の向きで全枠が決まる。
    let dirs = if indexed && shapes.iter().all(Option::is_none) {
        vec![Direction::Horizontal; n]
    } else {
        order::directions(bounds)
    };
    let ink: Vec<_> = bounds
        .iter()
        .zip(&dirs)
        .map(|(&r, &d)| ruby::own_ink(binary, r, d))
        .collect();
    let check_ruby = !indexed || possible_ruby(&ink, &dirs);
    let owners = if check_ruby {
        ruby::parents(&ink, |i| dirs[i])
    } else {
        vec![None; n]
    };
    let mut free: Vec<bool> = (0..n).map(piece).collect();
    for (child, owner) in owners.iter().enumerate() {
        if let Some(parent) = *owner {
            free[child] = false;
            free[parent] = false;
        }
    }
    let ruby_like = |i: usize| {
        // 横書きなら左右の範囲が重なる。縦書きなら親の右端から親の幅の半分まで離れてよい。
        let radius = u64::from(bounds[i].width) + 2 * centers.widest;
        centers
            .near(bounds[i], radius)
            .any(|j| j != i && dirs[i] == dirs[j] && ruby::can_attach(ink[i], ink[j], dirs[i]))
    };
    for i in 0..n {
        if check_ruby && free[i] && !ink[i].is_empty() && ruby_like(i) {
            free[i] = false;
        }
    }
    // 間にほかの枠やインクがある組と、縦長の枠との境の字送りが、その枠の中の字送り (測れる枠だけ) の
    // 4/3 倍を超える組 (列の真下の離れたアイコンや 1 字のラベル、真上の 1 字の見出し) も除く
    let mut inner = vec![None; n];
    pairs.retain(|&(a, b, pitch)| {
        if !free[a] || !free[b] {
            return false;
        }
        // 字送りは 2 倍で数えるので、4/3 倍は 8/3 倍
        let near = [a, b].into_iter().filter(|&i| tall(bounds[i])).all(|i| {
            let inside = *inner[i].get_or_insert_with(|| inner_pitch(bounds[i], binary));
            inside.is_none_or(|inside| 3 * pitch <= 8 * inside)
        });
        // 間の矩形は a の左右の範囲内。交差する枠との中心の差 (2 倍) は両方の幅の和未満。
        let others = centers
            .near(bounds[a], u64::from(bounds[a].width) + centers.widest)
            .filter(|&j| j != a && j != b)
            .map(|j| bounds[j]);
        near && !blocked(bounds[a], bounds[b], others, binary)
    });
    // 字送りが同じなら索引で見つけた順によらず元の添字が小さい方。互いに最も近い組だけをつなぐ。
    let (mut down, mut up) = (vec![None; n], vec![None; n]);
    for &(a, b, pitch) in &pairs {
        if down[a].is_none_or(|(j, p)| (pitch, b) < (p, j)) {
            down[a] = Some((b, pitch));
        }
        if up[b].is_none_or(|(j, p)| (pitch, a) < (p, j)) {
            up[b] = Some((a, pitch));
        }
    }
    let next: Vec<Option<(usize, u64)>> = (0..n)
        .map(|a| down[a].filter(|&(b, _)| up[b].is_some_and(|(above, _)| above == a)))
        .collect();
    let mut continued = vec![false; n];
    for &(b, _) in next.iter().flatten() {
        continued[b] = true;
    }
    // 上に続く枠の無い枠から、下へたどった並び。1 字の枠だけの並びは、そろった間隔の並びに分ける。
    // 並びの字送りは、升目の高さを下限にする (縦に伸びて重なった枠の端の升目は、字の升目より近くに
    // 測れる)
    let mut chains = Vec::new();
    for start in (0..n).filter(|&i| free[i] && !continued[i]) {
        let (mut members, mut pitches, mut steps) = (vec![start], Vec::new(), Vec::new());
        let mut last = start;
        while let Some((b, pitch)) = next[last] {
            let cells = u64::from(cell(bounds[last])) + u64::from(cell(bounds[b]));
            members.push(b);
            pitches.push(pitch);
            steps.push(pitch.max(cells));
            last = b;
        }
        if members.iter().all(|&i| single(i)) {
            split(&members, &pitches, &steps, &mut chains);
        } else if !steps.is_empty() {
            chains.push((members, mean(&steps)));
        }
    }
    // 横書きの並びと表の字は、列にしない。表の値と隣の縦の列の字は、並びの字幅の平均で見分ける
    let (mut breadth, mut spacing) = (vec![None; n], vec![None; n]);
    for (members, pitch) in &chains {
        let widths: Vec<u64> = members
            .iter()
            .map(|&i| u64::from(bounds[i].width))
            .collect();
        for &i in members {
            breadth[i] = Some(mean(&widths));
            spacing[i] = Some(*pitch);
        }
    }
    let rows = Rows {
        breadth: &breadth,
        spacing: &spacing,
    };
    chains.retain(|(members, pitch)| !lined_up(members, *pitch, bounds, rows, binary));
    // 四角の線で囲んだ字 (ボタン) の並びも、列にしない (囲んだ字が 2 つ以上で、半分以上)
    chains.retain(|(members, _)| {
        let boxes = members
            .iter()
            .filter(|&&i| boxed(bounds[i], binary))
            .count();
        boxes < 2 || 2 * boxes < members.len()
    });
    // 字が横に並んだ枠が半分を超える並びは、横書きの行が積まれたもの
    chains.retain(|(members, _)| {
        let rows = members.iter().filter(|&&i| holds_a_row(ink[i], binary));
        2 * rows.count() <= members.len()
    });
    // 1 字の枠を含む並びだけを列にする。縦長の枠を含む並びと、3 つ以上の 1 字の枠の並びを先に決め、
    // 2 つだけの 1 字の枠は、近くに縦書きの根拠 (縦長の枠か、先に決めた列) があるときだけ列にする
    let singles = |members: &[usize]| members.iter().filter(|&&i| single(i)).count();
    chains.retain(|(members, _)| singles(members) > 0);
    let sure = |members: &[usize]| singles(members) < members.len() || members.len() >= 3;
    let upright = |j: usize| shapes[j] == Some(Direction::Vertical) && owners[j].is_none();
    let evidence: Vec<Rect> = (0..n)
        .filter(|&j| upright(j))
        .map(|j| bounds[j])
        .chain(
            chains
                .iter()
                .filter(|(members, _)| sure(members))
                .map(|(members, _)| frame(bounds, members)),
        )
        .collect();
    chains.retain(|(members, _)| {
        sure(members) || {
            let pair = frame(bounds, members);
            evidence.iter().any(|&r| supports(r, pair))
        }
    });
    // 元の枠の順に並べる。列は、最も小さい添字の所に置く
    let mut owner_of = vec![None; n];
    for (k, (members, _)) in chains.iter().enumerate() {
        for &i in members {
            owner_of[i] = Some(k);
        }
    }
    let mut groups = Vec::with_capacity(n);
    let mut placed = vec![false; chains.len()];
    for i in 0..n {
        match owner_of[i] {
            None => groups.push(Group::single(i)),
            Some(k) if !placed[k] => {
                placed[k] = true;
                let (members, step) = &chains[k];
                groups.push(Group {
                    members: members.clone(),
                    pitch: Some((step / 2) as u32),
                });
            }
            Some(_) => {}
        }
    }
    groups
}

/// 枠のインクの範囲 `ink` が、横に並んだ 2 つ以上の字か。横長で、途中に空いた列があるかで見る。「一」や
/// 「ー」も横長だが、空いた列は無い。
fn holds_a_row(ink: Rect, binary: &Plane) -> bool {
    let blank =
        |x: u32| (ink.y..ink.bottom() as u32).all(|y| binary.at(x as usize, y as usize) != 0);
    order::anchor(ink) == Some(Direction::Horizontal) && (ink.x..ink.right() as u32).any(blank)
}

/// インクが無いか、最も太い行を親にしても最も細い行がルビの太さを超えるときは、
/// 親子になる組が無い。上限を切り上げて候補を残し、最終判定は ruby::can_attach に任せる。
fn possible_ruby(ink: &[Rect], dirs: &[Direction]) -> bool {
    let (mut thin, mut thick) = (u32::MAX, 0);
    for (&r, &dir) in ink.iter().zip(dirs) {
        if !r.is_empty() {
            let size = match dir {
                Direction::Horizontal => r.height,
                Direction::Vertical => r.width,
            };
            thin = thin.min(size);
            thick = thick.max(size);
        }
    }
    ruby::is_ruby_thickness_in_pixels(thin, thick)
}

/// 元の枠 `bounds` の、添字 `members` の枠の外接矩形。
pub(super) fn frame(bounds: &[Rect], members: &[usize]) -> Rect {
    members
        .iter()
        .map(|&i| bounds[i])
        .reduce(cover)
        .expect("a group has at least one frame")
}

/// 2 つの矩形の外接矩形。
fn cover(a: Rect, b: Rect) -> Rect {
    let (x, y) = (a.x.min(b.x), a.y.min(b.y));
    Rect::new(
        x,
        y,
        (a.right().max(b.right()) - u64::from(x)) as u32,
        (a.bottom().max(b.bottom()) - u64::from(y)) as u32,
    )
}

/// 枠の中心の座標の 2 倍。
fn center(r: Rect) -> (u64, u64) {
    (
        2 * u64::from(r.x) + u64::from(r.width),
        2 * u64::from(r.y) + u64::from(r.height),
    )
}

/// 2 つの長さの比が 3/4 以上。
fn close(p: u32, q: u32) -> bool {
    4 * u64::from(p.min(q)) >= 3 * u64::from(p.max(q))
}

/// 縦長の枠 (字の 2 つ以上をまとめた枠か、縦に伸びた 1 字の枠)。
fn tall(r: Rect) -> bool {
    order::anchor(r) == Some(Direction::Vertical)
}

/// 枠の中の字 1 つの升目の高さ。縦長の枠は、幅 (横書きの字形を上から積んだ列の升目は、幅と同じ
/// 高さ)。ほかの枠は、高さ。
fn cell(r: Rect) -> u32 {
    if tall(r) { r.width } else { r.height }
}

/// 枠の最初の字と最後の字の升目の中心の y 座標の 2 倍。縦長の枠は、上端と下端の升目 ([`cell`])、
/// ほかの枠は、どちらも枠の中心。
fn ends(r: Rect) -> (u64, u64) {
    if tall(r) {
        let width = u64::from(r.width);
        (2 * u64::from(r.y) + width, 2 * r.bottom() - width)
    } else {
        let middle = center(r).1;
        (middle, middle)
    }
}

/// 縦長の枠 `r` の中の字送り (ページの画素)。`binary` はページの二値の画像 (0 がインク)。
///
/// 枠の中央 (幅の半分) のインクのある行を、字の間の余白 (枠の幅の 1/5 以上続く、インクの無い行) で
/// 区切り、区切った字の始まりの間隔 (枠の幅の 3/4 以上のもの) の中央値を取る。字の中の画の間の短い
/// 余白 (「う」の点の下など) では区切らず、区切っても、幅の 3/4 より短い間隔は数えない。枠の幅より
/// 短いときは、枠の幅 (横書きの字形を上から積んだ列の升目は、幅と同じ高さ)。字が 1 つ (縦に伸びた
/// 1 字の枠) で測れないときは `None` (字送りの広い列の、伸びた字の枠を、幅で測った字送りで切らない)。
fn inner_pitch(r: Rect, binary: &Plane) -> Option<u64> {
    let width = u64::from(r.width);
    let area = r.intersection(&binary.bounds())?;
    let xs = (area.x + area.width / 4) as usize..(area.x + area.width * 3 / 4) as usize;
    if xs.is_empty() {
        return None;
    }
    let gap = (area.width / 5).max(2) as usize;
    let mut starts = Vec::new();
    // 枠の上端は、字の始まりと数える
    let mut blank = gap;
    for y in area.y as usize..area.bottom() as usize {
        if binary.row(y)[xs.clone()].contains(&0) {
            if blank >= gap {
                starts.push(y);
            }
            blank = 0;
        } else {
            blank += 1;
        }
    }
    // 枠の幅の 3/4 より短い間隔は、字の中の画の間 (「う」の点と下の画) で、字送りではない
    let mut steps: Vec<u64> = starts
        .windows(2)
        .map(|w| (w[1] - w[0]) as u64)
        .filter(|&step| 4 * step >= 3 * width)
        .collect();
    if steps.is_empty() {
        return None;
    }
    steps.sort_unstable();
    Some(steps[steps.len() / 2].max(width))
}

/// 枠 `b` が、枠 `a` の下に続く同じ列の字の枠か。続くなら、字送りの 2 倍。
///
/// 幅の比が 3/4 以上 (1 字の枠どうしは、高さの比も 3/4 以上) で、中心の左右のずれが狭い方の幅の 1/4
/// 以内。縦長の枠の高さは、字の数と、下へ伸びた分で決まるので、比べない。字送りは、`a` の最後の字の
/// 升目の中心から、`b` の最初の字の升目の中心まで ([`ends`]) で、2 つの升目の高さ ([`cell`]) の平均の
/// [`PITCH`] 倍まで。枠が重なっていてもよい (縦に伸びた枠は、隣の字の枠にかかる)。
fn follows(a: Rect, b: Rect) -> Option<u64> {
    let ((ax, _), (bx, _)) = (center(a), center(b));
    let aligned = 2 * ax.abs_diff(bx) <= u64::from(a.width.min(b.width));
    let sized = close(a.width, b.width) && (tall(a) || tall(b) || close(a.height, b.height));
    if !sized || !aligned {
        return None;
    }
    let pitch = ends(b).0.checked_sub(ends(a).1).filter(|&p| p > 0)?;
    let cells = u64::from(cell(a)) + u64::from(cell(b));
    (pitch * PITCH.1 <= cells * PITCH.0).then_some(pitch)
}

/// 上下に並ぶ枠 `a` と `b` の間 (左右は 2 つの枠の重なる範囲) に、ほかの枠 `others` か、どちらの字の
/// ものでもないインクがあるか。
///
/// 間の行のうち、上の枠の最後の行から続くインクの行と、下の枠の最初の行へ続くインクの行は、その字の
/// はみ出した画として数えない。残りのインクが、幅の 1/8 (2 画素) 以上あれば、別の本文か罫線。
fn blocked(a: Rect, b: Rect, mut others: impl Iterator<Item = Rect>, binary: &Plane) -> bool {
    let (left, right) = (a.x.max(b.x), a.right().min(b.right()) as u32);
    let (top, bottom) = (a.bottom() as u32, b.y);
    if left >= right || top >= bottom {
        return false;
    }
    let between = Rect::new(left, top, right - left, bottom - top);
    if others.any(|r| r.intersection(&between).is_some()) {
        return true;
    }
    let Some(area) = between.intersection(&binary.bounds()) else {
        return false;
    };
    let xs = area.x as usize..area.right() as usize;
    let inked = |y: usize| binary.row(y)[xs.clone()].contains(&0);
    let (mut first, mut last) = (area.y as usize, area.bottom() as usize);
    // 上の字の画が枠の下端を越えて続く行
    if first > 0 && inked(first - 1) {
        while first < last && inked(first) {
            first += 1;
        }
    }
    // 下の字の画が枠の上端より上から始まる行
    if last < binary.height && inked(last) {
        while last > first && inked(last - 1) {
            last -= 1;
        }
    }
    let stray: usize = (first..last)
        .map(|y| {
            binary.row(y)[xs.clone()]
                .iter()
                .filter(|&&v| v == 0)
                .count()
        })
        .sum();
    stray * 8 >= xs.len().max(16)
}

/// 値の平均 (切り捨て)。
fn mean(values: &[u64]) -> u64 {
    values.iter().sum::<u64>() / values.len() as u64
}

/// 上から並べた 1 字の枠 `members` (隣どうしの字送りの 2 倍が `pitches`、升目の高さを下限にした値が
/// `steps`) を、そろった間隔の並びに分けて、並びと `steps` の平均を `chains` に足す。
///
/// 3 つ以上の並びで、字送りの最大が最小の [`EVEN`] 倍を超えるときは、最も広い所で分けて、それぞれを
/// 確かめる。
fn split(members: &[usize], pitches: &[u64], steps: &[u64], chains: &mut Vec<(Vec<usize>, u64)>) {
    if pitches.is_empty() {
        return;
    }
    let (min, max) = (
        *pitches.iter().min().unwrap(),
        *pitches.iter().max().unwrap(),
    );
    if pitches.len() == 1 || max * EVEN.1 <= min * EVEN.0 {
        chains.push((members.to_vec(), mean(steps)));
        return;
    }
    let widest = pitches.iter().position(|&p| p == max).unwrap();
    split(
        &members[..=widest],
        &pitches[..widest],
        &steps[..widest],
        chains,
    );
    split(
        &members[widest + 1..],
        &pitches[widest + 1..],
        &steps[widest + 1..],
        chains,
    );
}

/// 列の候補の並びの字ごとの、並びの字幅の平均と字送り (並びに入らない枠は `None`)。
#[derive(Clone, Copy)]
struct Rows<'a> {
    /// 並びの字幅の平均。
    breadth: &'a [Option<u64>],
    /// 並びの字送りの 2 倍。
    spacing: &'a [Option<u64>],
}

/// 列 `members` (字送りの 2 倍が `pitch`) の字が、横書きの並びか表の字か。`rows` は、列の候補の並びの
/// 字幅と字送り、`binary` はページの二値の画像 (0 がインク)。
///
/// - 列のどれかの字の横 (左右) に、幅がそろい (高さは問わない。検出は字の枠を縦に伸ばすことがある)、
///   中心の高さがそろい、横の中心の間隔が字送り (横の枠が列の候補の並びの字なら、その並びの字送りと
///   大きい方) の [`BESIDE`] 倍以内の枠がある (横に字が並ぶ、升目に字が並ぶ)。
/// - 横長の枠 (横書きの行) が、列のどれかの字と同じ高さの近く (間が字の幅の [`NEAR`] 倍以内) に
///   あるか、列の真上か真下の行 (間が字送り以内) に、列と左端か右端をそろえてある。1 字の見出しの
///   1 つにだけ説明がある並びと、横長の値の表。
/// - 列の 2 つ以上の字の、同じ側でいちばん近い枠 (字の高さの帯にかかるもの) が、同じ 1 つの、縦長で
///   なく高さが字の 3/2 倍以上の枠 (行をまたぐ塊。検出が、値やゲージの並びを 1 つの枠にまとめたもの)。
/// - 列のどの字の右にも、中心がその字の高さの範囲にある、別の枠 (表の値や説明) がある。どの字の左にも
///   あるときも同じ (表の値の列)。ただし、そうした枠が、どれも近く (間が字の幅の [`ADJACENT`] 倍以内)
///   の、字幅のそろう ([`alike`]) ほかの列の候補の枠なら、隣の縦の列の字かもしれないので、表とは決めない。
/// - 列と、その真上と真下の同じ位置の 1 字の枠 (字送りの上限をわずかに超えて列から外れたラベル) の、
///   2 つ以上の字の同じ側 (右か左) に、そうした別の枠 (隣の列の候補でないもの) があり、枠の始まりか
///   終わりか中心の位置が、字の幅の 1/4 以内でそろう。値の一部が空欄の表と、検出が値の一部を落とした
///   表。
/// - 同じ 2 つ以上の字の同じ側に、枠の外のインク ([`ink_beside`]。アイコンやゲージ。同じ側の次の検出の
///   枠かページの端まで探す) が、字に近い端を字の幅の 1/4 以内にそろえてある。
fn lined_up(members: &[usize], pitch: u64, bounds: &[Rect], rows: Rows, binary: &Plane) -> bool {
    let Rows { breadth, spacing } = rows;
    let outside = |j: &usize| !members.contains(j);
    let beside = |i: usize, j: usize| {
        let ((ix, iy), (jx, jy)) = (center(bounds[i]), center(bounds[j]));
        let low = u64::from(bounds[i].height.min(bounds[j].height));
        // 行の送りは、横の枠の並びの字送りと大きい方 (縦に伸びた枠の混じる並びの字送りは、短めになる)
        let pitch = spacing[j].map_or(pitch, |other| pitch.max(other));
        close(bounds[i].width, bounds[j].width)
            && iy.abs_diff(jy) <= low
            && ix.abs_diff(jx) * BESIDE.1 <= pitch * BESIDE.0
    };
    if members
        .iter()
        .any(|&i| (0..bounds.len()).filter(outside).any(|j| beside(i, j)))
    {
        return true;
    }
    // 枠 `j` が、字 `i` の右 (`right` が偽なら左) にあって、中心が字 `i` の高さの範囲にあるか
    let level = |i: usize, j: usize, right: bool| {
        let (r, v) = (bounds[i], bounds[j]);
        let ((rx, _), (_, vy)) = (center(r), center(v));
        let side = if right {
            2 * u64::from(v.x) >= rx
        } else {
            2 * v.right() <= rx
        };
        let within = 2 * u64::from(r.y) <= vy && vy < 2 * r.bottom();
        let short = 2 * u64::from(v.height) <= 3 * u64::from(r.height);
        side && within && short
    };
    // 2 つの枠の左右の間
    let gap = |r: Rect, v: Rect| u64::from(r.x.max(v.x)).saturating_sub(r.right().min(v.right()));
    // 2 つの枠の始まりか終わりか中心が、列の字の幅の 1/4 以内でそろうか
    let narrow = members.iter().map(|&i| bounds[i].width).min().unwrap_or(0);
    let tolerance = u64::from(narrow / 4).max(2);
    let lined = |p: Rect, q: Rect| {
        u64::from(p.x).abs_diff(u64::from(q.x)) <= tolerance
            || p.right().abs_diff(q.right()) <= tolerance
            || center(p).0.abs_diff(center(q).0) <= 2 * tolerance
    };
    // 横書きの行 (横長の枠)
    let whole = frame(bounds, members);
    let step = pitch / 2;
    let horizontal = |j: usize| {
        let v = bounds[j];
        if order::anchor(v) != Some(Direction::Horizontal) {
            return false;
        }
        let near = members.iter().any(|&i| {
            (level(i, j, true) || level(i, j, false))
                && gap(bounds[i], v) <= NEAR * u64::from(bounds[i].width)
        });
        // 中心が列の上端より上 (下端より下) にあり、列との間が字送り以内 (重なってもよい)
        let (_, middle) = center(v);
        let above = middle < 2 * u64::from(whole.y) && u64::from(whole.y) <= v.bottom() + step;
        let below = middle > 2 * whole.bottom() && u64::from(v.y) <= whole.bottom() + step;
        let edge = u64::from(v.x).abs_diff(u64::from(whole.x)) <= tolerance
            || v.right().abs_diff(whole.right()) <= tolerance;
        near || ((above || below) && edge)
    };
    if (0..bounds.len()).filter(outside).any(horizontal) {
        return true;
    }
    // 行をまたぐ塊の枠 (縦長でなく、高さが字の 3/2 倍以上。検出が、値やゲージの並びを 1 つの枠に
    // まとめたもの) が、列の 2 つ以上の字の、同じ側でいちばん近い枠 (字の高さの帯にかかるもの)
    let low = u64::from(members.iter().map(|&i| bounds[i].height).min().unwrap_or(0));
    let block = |right: bool| {
        let firsts: Vec<usize> = members
            .iter()
            .filter_map(|&i| {
                let r = bounds[i];
                let top = u64::from(r.y) + u64::from(r.height) / 4;
                let bottom = u64::from(r.y) + u64::from(r.height) * 3 / 4;
                let (cx, _) = center(r);
                (0..bounds.len())
                    .filter(outside)
                    .filter(|&j| {
                        let v = bounds[j];
                        let side = if right {
                            2 * u64::from(v.x) >= cx
                        } else {
                            2 * v.right() <= cx
                        };
                        side && u64::from(v.y) < bottom && v.bottom() > top
                    })
                    .min_by_key(|&j| gap(r, bounds[j]))
            })
            .collect();
        firsts.iter().enumerate().any(|(k, &j)| {
            let v = bounds[j];
            order::anchor(v) != Some(Direction::Vertical)
                && 2 * u64::from(v.height) >= 3 * low
                && firsts[k + 1..].contains(&j)
        })
    };
    if block(true) || block(false) {
        return true;
    }
    // 枠 `j` が、字 `i` の近くの、字幅のそろうほかの列の候補の枠か (隣の縦の列の字かもしれない)
    let own = breadth[members[0]].unwrap_or(0);
    let column = |i: usize, j: usize| {
        breadth[j].is_some_and(|width| alike(width, own))
            && gap(bounds[i], bounds[j]) <= ADJACENT * u64::from(bounds[i].width)
    };
    // 列と、その真上と真下の、左右と字幅のそろう、2 字送り以内の 1 字の枠
    let band: Vec<usize> = members
        .iter()
        .copied()
        .chain((0..bounds.len()).filter(outside).filter(|&k| {
            let v = bounds[k];
            order::anchor(v).is_none()
                && members.iter().any(|&m| {
                    let r = bounds[m];
                    let ((rx, ry), (vx, vy)) = (center(r), center(v));
                    2 * rx.abs_diff(vx) <= u64::from(r.width.min(v.width))
                        && close(r.width, v.width)
                        && ry.abs_diff(vy) <= 2 * pitch
                })
        }))
        .collect();
    [true, false].into_iter().any(|right| {
        // 字の横の、いちばん近い枠 (それより先の枠は、間の枠の向こうなので、字の値ではない)
        let nearest = |i: usize| {
            (0..bounds.len())
                .filter(outside)
                .filter(|&j| level(i, j, right))
                .min_by_key(|&j| gap(bounds[i], bounds[j]))
        };
        let next: Vec<Option<usize>> = members.iter().map(|&i| nearest(i)).collect();
        let every = next.iter().all(Option::is_some)
            && members
                .iter()
                .zip(&next)
                .any(|(&i, j)| j.is_some_and(|j| !column(i, j)));
        // 字ごとの、いちばん近い枠のうち、隣の列の候補でないもの
        let values: Vec<usize> = band
            .iter()
            .filter_map(|&i| nearest(i).filter(|&j| !column(i, j)))
            .collect();
        let some = values.iter().enumerate().any(|(k, &p)| {
            values[k + 1..]
                .iter()
                .any(|&q| p != q && lined(bounds[p], bounds[q]))
        });
        // 2 つ以上の字の同じ側に、枠の外のインク (アイコン、ゲージ) が、字に近い端をそろえてある
        let inks: Vec<u32> = band
            .iter()
            .filter_map(|&i| ink_beside(bounds[i], right, bounds, binary))
            .collect();
        let marked = inks.iter().enumerate().any(|(k, &p)| {
            inks[k + 1..]
                .iter()
                .any(|&q| u64::from(p.abs_diff(q)) <= tolerance)
        });
        every || some || marked
    })
}

/// 2 つの並びの字幅の平均の比が [`SAME`] 以上 (隣の縦の列の字と数える)。
fn alike(p: u64, q: u64) -> bool {
    SAME.1 * p.min(q) >= SAME.0 * p.max(q)
}

/// 枠 `r` の字が、四角の線 (ボタンの縁) で囲んであるか。`binary` はページの二値の画像 (0 がインク)。
///
/// 地の暗いページを反転せずに二値にした画像 (Sauvola の暗い縁) では、明るい線と字がインクにならず、
/// その縁がインクになるので、白黒を入れ替えた画像でも確かめる ([`outlined`])。
fn boxed(r: Rect, binary: &Plane) -> bool {
    [0, 255].into_iter().any(|ink| outlined(r, binary, ink))
}

/// 二値の画像 `binary` の値 `value` の画素をインクとして、枠 `r` の字が四角の線で囲んであるか。
///
/// 枠の上下の辺の近く (辺の内外の、枠の短い辺の 1/4、2 画素以上) に、枠の幅の 3/4 以上のインクの
/// 横の線があり、左右の辺の近くに、上下の線の間の 3/4 以上のインクの縦の線がある (角の丸い縁を
/// 含む)。線は細く (太さが、枠の短い辺の 1/8、2 画素以上まで)、線のすぐ内側には、2 画素のインクの
/// 無い帯が回り、その内側にインク (囲まれた字) がある。中の空いた字 (「口」) と、中の画が線に接する
/// 字 (「日」「田」) は当たらない。
fn outlined(r: Rect, binary: &Plane, value: u8) -> bool {
    const RING: i64 = 2;
    let (width, height) = (binary.width as i64, binary.height as i64);
    let (x0, y0, x1, y1) = (
        i64::from(r.x),
        i64::from(r.y),
        r.right() as i64,
        r.bottom() as i64,
    );
    let short = i64::from(r.width.min(r.height));
    let (margin, thin) = ((short / 4).max(2), (short / 8).max(2));
    let ink = |x: i64, y: i64| {
        (0..width).contains(&x)
            && (0..height).contains(&y)
            && binary.row(y as usize)[x as usize] == value
    };
    // 線は、辺の近くで最も内側の、線の行 (列) から、線の続く内側の端まで。外側へ続く分も合わせた
    // 太さが `thin` を超える線 (広い地) は、線と数えない
    let row = |y: i64| 4 * (x0..x1).filter(|&x| ink(x, y)).count() as i64 >= 3 * (x1 - x0);
    let (Some(mut top), Some(mut bottom)) = (
        (y0 - margin..=y0 + margin).rev().find(|&y| row(y)),
        (y1 - 1 - margin..=y1 - 1 + margin).find(|&y| row(y)),
    ) else {
        return false;
    };
    let (outer_top, outer_bottom) = (top, bottom);
    while top < bottom && row(top + 1) {
        top += 1;
    }
    while bottom > top && row(bottom - 1) {
        bottom -= 1;
    }
    let lines = |inner: i64, outer: i64, step: i64, full: &dyn Fn(i64) -> bool| {
        let mut end = outer;
        while (end - inner).abs() < thin && full(end + step) {
            end += step;
        }
        (end - inner).abs() < thin
    };
    if !lines(top, outer_top, -1, &row) || !lines(bottom, outer_bottom, 1, &row) {
        return false;
    }
    let (upper, lower) = (top, bottom);
    let col = |x: i64| {
        4 * (upper..=lower).filter(|&y| ink(x, y)).count() as i64 >= 3 * (lower + 1 - upper)
    };
    let (Some(mut left), Some(mut right)) = (
        (x0 - margin..=x0 + margin).rev().find(|&x| col(x)),
        (x1 - 1 - margin..=x1 - 1 + margin).find(|&x| col(x)),
    ) else {
        return false;
    };
    let (outer_left, outer_right) = (left, right);
    while left < right && col(left + 1) {
        left += 1;
    }
    while right > left && col(right - 1) {
        right -= 1;
    }
    if !lines(left, outer_left, -1, &col) || !lines(right, outer_right, 1, &col) {
        return false;
    }
    // 線の内側の矩形 [left, right) × [top, bottom)
    let (top, left) = (top + 1, left + 1);
    if right - left <= 2 * RING || bottom - top <= 2 * RING {
        return false;
    }
    let any = |xs: std::ops::Range<i64>, ys: std::ops::Range<i64>| {
        ys.into_iter().any(|y| xs.clone().any(|x| ink(x, y)))
    };
    let ringed = !any(left..right, top..top + RING)
        && !any(left..right, bottom - RING..bottom)
        && !any(left..left + RING, top..bottom)
        && !any(right - RING..right, top..bottom);
    ringed && any(left + RING..right - RING, top + RING..bottom - RING)
}

/// 字 `r` の横 (`right` が偽なら左) の、枠の外のインク (検出が枠を出さなかったゲージやアイコン) の、
/// 字に近い端の x 座標。`frames` は検出の枠 (枠の中のインクは数えない。枠の決まりで見る)、`binary` は
/// ページの二値の画像 (0 がインク)。
///
/// 探すのは、字の枠の上下の真ん中の半分の高さの帯で、字の枠から字の幅の 1/4 離れた所 (字のインクの
/// はみ出しを数えない) から、同じ側の次の検出の枠 (帯にかかるもの) まで。無ければページの端まで。
/// 縦に長く続くインク (字の高さの 3/2 倍を超えて続く。枠線、罫、絵の縁) は、行ごとの印ではないので、
/// 越えて先を探す。インクが無いときと、枠の外のインクより先にほかの枠のインク (隣の列の字や表の値) に
/// 当たったときは、`None`。
fn ink_beside(r: Rect, right: bool, frames: &[Rect], binary: &Plane) -> Option<u32> {
    let (page_w, page_h) = (binary.width as u64, binary.height as u64);
    let (top, bottom) = (
        u64::from(r.y) + u64::from(r.height) / 4,
        (u64::from(r.y) + u64::from(r.height) * 3 / 4).min(page_h),
    );
    let near = u64::from(r.width) / 4;
    // 帯にかかる枠のうち、同じ側で字にいちばん近いものの端まで
    let crossing = |f: &&Rect| u64::from(f.y) < bottom && f.bottom() > top;
    let xs: Vec<u64> = if right {
        let start = (r.right() + near).min(page_w);
        let end = frames
            .iter()
            .filter(crossing)
            .map(|f| u64::from(f.x))
            .filter(|&x| x >= start)
            .min()
            .unwrap_or(page_w);
        (start..end).collect()
    } else {
        let start = u64::from(r.x).saturating_sub(near);
        let end = frames
            .iter()
            .filter(crossing)
            .map(|f| f.right())
            .filter(|&x| x <= start)
            .max()
            .unwrap_or(0);
        (end..start).rev().collect()
    };
    let framed = |x: u64, y: u64| {
        frames
            .iter()
            .any(|f| u64::from(f.x) <= x && x < f.right() && u64::from(f.y) <= y && y < f.bottom())
    };
    let ink = |x: u64, y: u64| binary.at(x as usize, y as usize) == 0;
    // 行ごとの印の高さの上限。列 `x` の、行 `y` を含むインクの縦の長さが、これを超えるか
    let tall = 3 * u64::from(r.height) / 2;
    let long = |x: u64, y: u64| {
        let (mut up, mut down) = (y, y);
        while up > 0 && ink(x, up - 1) && down - up <= tall {
            up -= 1;
        }
        while down + 1 < page_h && ink(x, down + 1) && down - up <= tall {
            down += 1;
        }
        down - up > tall
    };
    for x in xs {
        let mut found = false;
        for y in (top..bottom).filter(|&y| ink(x, y)) {
            if framed(x, y) {
                return None;
            }
            found |= !long(x, y);
        }
        if found {
            return Some(x as u32);
        }
    }
    None
}
/// 枠 `support` (縦長の枠か、先に決めた列) が、2 つだけの 1 字の枠の列 `pair` の、縦書きの根拠に
/// なるか。幅がそろい (比が 3/4 以上)、間の距離が列の幅の [`NEAR`] 倍以内。
fn supports(support: Rect, pair: Rect) -> bool {
    if !close(support.width, pair.width) {
        return false;
    }
    let dx = u64::from(support.x.max(pair.x)).saturating_sub(support.right().min(pair.right()));
    let dy = u64::from(support.y.max(pair.y)).saturating_sub(support.bottom().min(pair.bottom()));
    let limit = NEAR * u64::from(pair.width);
    dx * dx + dy * dy <= limit * limit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{paint, plane};

    /// インクの無い、幅 `width`・高さ `height` のページの二値の画像。
    fn blank(width: usize, height: usize) -> Plane {
        plane(width, height, |_, _| 255)
    }

    /// 左上が `(x, y)` の枠から、送り `pitch` で縦に並べた、1 辺 `size` の枠 `count` 個。
    fn stack(x: u32, y: u32, size: u32, pitch: u32, count: u32) -> Vec<Rect> {
        (0..count)
            .map(|k| Rect::new(x, y + pitch * k, size, size))
            .collect()
    }

    /// まとめなかった枠ごとの添字。
    fn apart(count: usize) -> Vec<Vec<usize>> {
        (0..count).map(|i| vec![i]).collect()
    }

    /// まとめた後の枠ごとの、元の枠の添字 ([`super::gather`])。
    fn gather(bounds: &[Rect], binary: &Plane) -> Vec<Vec<usize>> {
        super::gather(bounds, binary)
            .into_iter()
            .map(|group| group.members)
            .collect()
    }

    /// ページ `page` の矩形 `(x の範囲, y の範囲)` を、インク (0) で塗る。
    fn ink(page: &mut Plane, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>) {
        paint(page, xs, ys, 0);
    }

    #[test]
    fn stacked_two_digit_numbers_are_rows_but_wide_single_glyphs_are_a_column() {
        // 14 px の 2 桁の数。枠は幅 20・高さ 16 で、中に幅 7・高さ 10 の字が 1 画素の空きで 2 つ並ぶ
        let frames: Vec<Rect> = (0..5).map(|k| Rect::new(20, 10 + 22 * k, 20, 16)).collect();
        let numbers = |narrow: usize| {
            let mut page = blank(64, 130);
            for k in 0..frames.len() {
                let y = 13 + 22 * k;
                // 「11」のように幅の狭い数は、横長にならない
                let width = if k < narrow { 4 } else { 7 };
                ink(&mut page, 22..22 + width, y..y + 10);
                ink(&mut page, 23 + width..23 + 2 * width, y..y + 10);
            }
            page
        };
        for narrow in 0..=2 {
            assert_eq!(gather(&frames, &numbers(narrow)), apart(5), "{narrow}");
        }
        // 半分以上が横長でなければ、1 字の列と見分けられない
        assert_eq!(gather(&frames, &numbers(3)), [vec![0, 1, 2, 3, 4]]);
        // 「一」や「ー」のような字は、横長でも途中に空いた列が無い
        let mut bars = blank(64, 130);
        for k in 0..frames.len() {
            ink(&mut bars, 22..38, 17 + 22 * k..20 + 22 * k);
        }
        assert_eq!(gather(&frames, &bars), [vec![0, 1, 2, 3, 4]]);
    }

    #[test]
    fn equal_pitch_prefers_detection_order_even_when_centers_are_reversed() {
        let page = blank(128, 128);
        // 下の 2 枠の先頭の升目の中心はどちらも y=52。右の枠は横ずれの上限ちょうど。
        let top = Rect::new(52, 20, 24, 24);
        let right = Rect::new(54, 36, 32, 50);
        let left = Rect::new(51, 43, 18, 36);
        assert_eq!(follows(top, right), Some(40));
        assert_eq!(follows(top, left), Some(40));
        for bounds in [[top, right, left], [top, left, right]] {
            let direct = gather_with(&bounds, &page, false);
            assert_eq!(direct[0].members, [0, 1]);
            assert_eq!(gather_with(&bounds, &page, true), direct);
        }
    }

    #[test]
    fn indexed_groups_and_reading_order_match_exhaustive_search() {
        let mut page = blank(720, 480);
        // 縦の列、重なった縦長の枠、横書きの本文とルビ、枠のある罫線と無い罫線、表。
        let mut bounds = stack(18, 20, 16, 22, 8);
        bounds.extend(stack(60, 20, 16, 22, 8));
        bounds.extend([
            Rect::new(18, 188, 16, 42),
            Rect::new(104, 52, 100, 24),
            Rect::new(120, 40, 32, 10),
            Rect::new(65, 102, 220, 3),
        ]);
        ink(&mut page, 108..200, 56..72);
        ink(&mut page, 122..150, 42..50);
        ink(&mut page, 8..42, 82..84);
        for col in 0..12 {
            bounds.extend(stack(300 + 24 * col, 20, 16, 24, 12));
        }
        let reading = |bounds: &[Rect], groups: &[Group]| {
            let frames: Vec<_> = groups.iter().map(|g| frame(bounds, &g.members)).collect();
            let dirs = order::directions(&frames);
            let ink: Vec<_> = frames
                .iter()
                .zip(&dirs)
                .map(|(&r, &d)| ruby::own_ink(&page, r, d))
                .collect();
            let owners = ruby::parents(&ink, |i| dirs[i]);
            order::reading_order(&frames, &dirs, &owners)
        };
        for turn in 0..3 {
            let direct = gather_with(&bounds, &page, false);
            let indexed = super::gather(&bounds, &page);
            assert_eq!(indexed, direct);
            assert_eq!(reading(&bounds, &indexed), reading(&bounds, &direct));
            if turn == 0 {
                bounds.reverse();
            }
            bounds.rotate_left(29);
        }
    }

    #[test]
    fn centers_narrow_the_grid_to_the_other_frames_in_the_same_column() {
        let bounds: Vec<_> = (0..3000)
            .map(|i| Rect::new(20 + 24 * (i % 75), 20 + 24 * (i / 75), 16, 16))
            .collect();
        let index = Centers::new(&bounds, true);
        let comparisons: usize = bounds
            .iter()
            .enumerate()
            .map(|(i, &r)| index.aligned(r).filter(|&j| i != j).count())
            .sum();
        assert_eq!(comparisons, 3000 * 39);
        // 形で向きの決まる枠が無い。白紙でも、太さがそろった字でも、結果は全件走査と同じ。
        let sample = &bounds[..225];
        let mut page = blank(1920, 120);
        assert_eq!(
            super::gather(sample, &page),
            gather_with(sample, &page, false)
        );
        for r in sample {
            let (x, y) = (r.x as usize, r.y as usize);
            ink(&mut page, x + 2..x + 14, y + 2..y + 14);
        }
        assert_eq!(
            super::gather(sample, &page),
            gather_with(sample, &page, false)
        );
    }

    #[test]
    fn three_frames_in_a_column_become_one_column() {
        let page = blank(80, 200);
        // 1 辺 26 の枠が、送り 30 (高さの約 1.15 倍) で縦に並ぶ
        let frames = stack(17, 17, 26, 30, 3);
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2]]);
        assert_eq!(frame(&frames, &[0, 1, 2]), Rect::new(17, 17, 26, 86));
        // まとめた列は、枠の並びから測った字送りを持つ。まとめなかった枠は持たない
        let groups = super::gather(&frames, &page);
        assert_eq!(groups[0].pitch, Some(30));
        assert_eq!(super::gather(&frames[..1], &page)[0].pitch, None);
        // 並びの順によらず、列は上から並べ、最も小さい添字の所に置く
        let shuffled = [frames[2], Rect::new(60, 150, 12, 30), frames[0], frames[1]];
        assert_eq!(gather(&shuffled, &page), [vec![2, 3, 0], vec![1]]);
        // 字送りが高さの 1.5 倍を超える並び、左右のずれた並び、大きさの違う並びは、まとめない
        assert_eq!(gather(&stack(17, 17, 26, 40, 3), &page), apart(3));
        let mut askew = frames.clone();
        askew[1].x += 7;
        assert_eq!(gather(&askew, &page), apart(3));
        let mut smaller = frames.clone();
        smaller[1] = Rect::new(20, 50, 19, 19);
        assert_eq!(gather(&smaller, &page), apart(3));
        // 横長の枠は、列の字にしない
        let mut wide = frames.clone();
        wide[1] = Rect::new(10, 50, 40, 24);
        assert_eq!(gather(&wide, &page), apart(3));
        // 1 字の枠どうしは、高さもそろうこと (高さの比が 3/4 未満の枠は、続けない)
        let stretched = [
            Rect::new(17, 17, 26, 26),
            Rect::new(17, 47, 26, 37),
            Rect::new(17, 86, 26, 26),
        ];
        assert_eq!(gather(&stretched, &page), apart(3));
    }

    #[test]
    fn uneven_pitches_are_split_at_the_widest_gap() {
        let page = blank(80, 200);
        // 送りが 28・28・38。最も広い所で分けた残りの 1 つは、列にならない
        let mut frames = stack(17, 17, 26, 28, 3);
        frames.push(Rect::new(17, 111, 26, 26));
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2], vec![3]]);
        // 送りが 38・28・28
        let mut frames = stack(17, 17, 26, 28, 1);
        frames.extend(stack(17, 55, 26, 28, 3));
        assert_eq!(gather(&frames, &page), [vec![0], vec![1, 2, 3]]);
        // 送りが 28・38・28・28。分けた後の 2 つの枠は、3 つの列が根拠になる
        let mut frames = stack(17, 17, 26, 28, 2);
        frames.extend(stack(17, 83, 26, 28, 3));
        assert_eq!(gather(&frames, &page), [vec![0, 1], vec![2, 3, 4]]);
        // 送りの比が 4/3 までなら、1 つの列
        let mut frames = stack(17, 17, 26, 28, 3);
        frames.push(Rect::new(17, 110, 26, 26));
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2, 3]]);
    }

    #[test]
    fn two_frames_need_a_vertical_column_nearby() {
        let page = blank(400, 200);
        let pair = stack(97, 17, 26, 30, 2);
        assert_eq!(gather(&pair, &page), apart(2));
        let with = |other: &[Rect]| {
            let frames: Vec<_> = pair.iter().chain(other).copied().collect();
            gather(&frames, &page)
        };
        // 同じ字幅の縦長の枠 (左の列) が近くにあれば、列にする
        let tall = Rect::new(47, 17, 26, 116);
        assert_eq!(with(&[tall]), [vec![0, 1], vec![2]]);
        // 3 つ以上でまとめた列も、根拠になる
        assert_eq!(with(&stack(47, 17, 26, 30, 3)), [vec![0, 1], vec![2, 3, 4]]);
        // 字幅の違う縦長の枠と、遠くの縦長の枠は、根拠にならない
        assert_eq!(with(&[Rect::new(57, 17, 14, 116)]), apart(3));
        assert_eq!(with(&[Rect::new(250, 17, 26, 116)]), apart(3));
        // 2 つだけの列どうしは、根拠にならない
        assert_eq!(with(&stack(47, 17, 26, 30, 2)), apart(4));
    }

    #[test]
    fn single_glyph_frames_join_a_tall_frame_of_the_same_column() {
        let page = blank(80, 300);
        // 1 字の枠の下に、2 字をまとめた縦長の枠が続く
        let (one, two) = (Rect::new(17, 17, 26, 26), Rect::new(17, 47, 26, 56));
        assert_eq!(gather(&[one, two], &page), [vec![0, 1]]);
        assert_eq!(gather(&[two, one], &page), [vec![1, 0]]);
        // 縦に伸びた 1 字の枠 (高さが幅の 1.5 倍以上) が、1 字の枠の間に混じる
        let frames = [
            Rect::new(17, 17, 26, 26),
            Rect::new(17, 47, 26, 40),
            Rect::new(17, 77, 26, 42),
            Rect::new(17, 120, 26, 26),
        ];
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2, 3]]);
        // 縦長の枠だけの並びは、まとめない
        let tall = [Rect::new(17, 17, 26, 56), Rect::new(17, 77, 26, 56)];
        assert_eq!(gather(&tall, &page), apart(2));
        // 字幅の違う縦長の枠と、間の広い縦長の枠には、続けない
        assert_eq!(gather(&[one, Rect::new(20, 47, 18, 56)], &page), apart(2));
        assert_eq!(gather(&[one, Rect::new(17, 60, 26, 56)], &page), apart(2));
    }

    #[test]
    fn glyphs_lined_up_beside_the_column_keep_it_apart() {
        let page = blank(400, 200);
        // 升目に並んだ字 (横と縦の送りが同じ 30)
        let grid: Vec<_> = (0..3)
            .flat_map(|c| stack(17 + 30 * c, 17, 26, 30, 3))
            .collect();
        assert_eq!(gather(&grid, &page), apart(9));
        // 列の送りが字送りの 1.5 倍を超えると、並んだ縦の列として、列ごとにまとめる
        let columns: Vec<_> = (0..2)
            .flat_map(|c| stack(17 + 50 * c, 17, 26, 30, 3))
            .collect();
        assert_eq!(gather(&columns, &page), [vec![0, 1, 2], vec![3, 4, 5]]);
        let close: Vec<_> = (0..2)
            .flat_map(|c| stack(17 + 44 * c, 17, 26, 30, 3))
            .collect();
        assert_eq!(gather(&close, &page), apart(6));
        // 1 つの字の横だけに同じ大きさの字があっても、まとめない (横書きの行の字かもしれない)
        let mut frames = stack(17, 17, 26, 30, 3);
        frames.push(Rect::new(47, 47, 26, 26));
        assert_eq!(gather(&frames, &page), apart(4));
        // 横の枠が縦に伸びていても (高さの比が 3/4 未満)、幅がそろえば横に並ぶ字
        let mut frames = stack(17, 17, 26, 30, 3);
        frames.extend((0..3).map(|k| Rect::new(57, 12 + 30 * k, 26, 36)));
        assert_eq!(gather(&frames, &page), apart(6));
        // 縦に伸びた枠の混じるラベルの並び (枠の並びから測る字送りは 30.5 と短め) の右に、字送り 36 の
        // 値の並び。行の送りは、値の並びの字送りで見る
        let mut frames = vec![
            Rect::new(17, 17, 26, 26),
            Rect::new(17, 50, 26, 44),
            Rect::new(17, 89, 26, 26),
            Rect::new(17, 122, 26, 44),
        ];
        frames.extend(stack(67, 17, 26, 36, 4));
        assert_eq!(gather(&frames, &page), apart(8));
        // 縦に伸びて次の字の枠に重なる枠をはさむ列でも、字送りを升目の高さより短く見積もらない
        // (左の列の字送りは 30。端の升目の中心の間隔は 30 と 18 に測れる)
        let mut frames = vec![
            Rect::new(17, 17, 26, 26),
            Rect::new(17, 47, 26, 40),
            Rect::new(17, 79, 26, 26),
        ];
        frames.extend(stack(57, 17, 26, 30, 3));
        assert_eq!(gather(&frames, &page), apart(6));
    }

    #[test]
    fn values_on_the_right_of_every_glyph_keep_the_labels_apart() {
        let page = blank(400, 200);
        let labels = stack(17, 17, 26, 30, 3);
        let with = |other: &[Rect]| {
            let frames: Vec<_> = labels.iter().chain(other).copied().collect();
            gather(&frames, &page)
        };
        // 各ラベルの右に、値の枠 (横長) がある表
        let values: Vec<_> = (0..3).map(|k| Rect::new(80, 19 + 30 * k, 50, 22)).collect();
        assert_eq!(with(&values), apart(6));
        // 値の枠の幅や位置がそろわなくても、同じ (列を作らない 1 字の大きさの値も数える)
        let ragged = [
            Rect::new(120, 19, 50, 22),
            Rect::new(140, 49, 30, 22),
            Rect::new(90, 79, 80, 22),
        ];
        assert_eq!(with(&ragged), apart(6));
        // 遠くの値が 1 字の大きさで縦に並んでも、値に数える
        assert_eq!(with(&stack(200, 17, 26, 30, 3)), apart(6));
        // 近くの値の一部が 1 字の大きさで縦に並ぶ (ほかの列の候補になる) 表も、横長の値があれば表
        let mixed = [
            Rect::new(80, 19, 50, 22),
            Rect::new(80, 47, 28, 26),
            Rect::new(80, 77, 28, 26),
        ];
        assert_eq!(with(&mixed), apart(6));
        // 縦長の枠 (右の列) は、どの字の値でもない
        assert_eq!(with(&[Rect::new(80, 17, 26, 86)]), [vec![0, 1, 2], vec![3]]);
    }

    #[test]
    fn a_table_with_blank_values_keeps_its_labels_apart() {
        let page = blank(400, 200);
        // ラベルは 1 辺 26、行送り 30 (「火 120」「水 100」「風 (空欄)」)
        let labels = stack(17, 17, 26, 30, 3);
        let with = |other: &[Rect]| {
            let frames: Vec<_> = labels.iter().chain(other).copied().collect();
            gather(&frames, &page)
        };
        let value = |row: u32, x: u32, width: u32| Rect::new(x, 19 + 30 * row, width, 22);
        // 2 つのラベルの右に、値 (横長の枠) がある。最後の行の値が空欄
        assert_eq!(with(&[value(0, 80, 50), value(1, 80, 50)]), apart(5));
        // 値が 1 字か 2 字の大きさで、横書きの行と決まらない枠でも、始まりがそろえば表
        assert_eq!(with(&[value(0, 80, 16), value(1, 80, 16)]), apart(5));
        // 中の行が空欄。値の幅が違っても、右寄せで終わりがそろう
        assert_eq!(with(&[value(0, 80, 24), value(2, 88, 16)]), apart(5));
        // 値がラベルの左にある (「7 火」)
        let mut frames = stack(150, 17, 26, 30, 3);
        frames.extend([value(0, 100, 16), value(1, 100, 16)]);
        assert_eq!(gather(&frames, &page), apart(5));
        // 横書きの行と決まらない値が 1 つだけか、2 つの位置がそろわなければ、表とは決めない
        assert_eq!(with(&[value(0, 80, 16)]), [vec![0, 1, 2], vec![3]]);
        assert_eq!(
            with(&[value(0, 80, 16), value(1, 120, 16)]),
            [vec![0, 1, 2], vec![3], vec![4]]
        );
        // 値が、ラベルより狭い 1 字の大きさで縦に 2 つ並ぶ (「7 火」「4 水」「(空欄) 風」)。値の並びは
        // 列の候補になるが、字幅の平均がラベルの 5/6 に満たないので、隣の縦の列の字ではなく、値
        let mut frames = stack(100, 17, 26, 30, 3);
        frames.extend((0..2).map(|k| Rect::new(40, 17 + 30 * k, 20, 26)));
        assert_eq!(gather(&frames, &page), apart(5));
        // 値が、ラベルと同じ字幅 (2 桁の数) で、ラベルの左に 2 つ縦に並ぶ。間 (60) が字の幅の 2 倍を
        // 超えるので、隣の縦の列の字ではなく、値
        let mut frames = stack(150, 17, 26, 30, 3);
        frames.extend((0..2).map(|k| Rect::new(64, 17 + 30 * k, 26, 26)));
        assert_eq!(gather(&frames, &page), apart(5));
    }

    #[test]
    fn a_label_just_off_the_column_still_shows_the_table() {
        let page = blank(400, 300);
        // 送り 38 の 4 つのラベル。1 つ目は少し低く (高さ 24)、2 つ目との字送りが上限 (高さの平均の
        // 1.5 倍) を超えて、列から外れる
        let labels = [
            Rect::new(17, 18, 26, 24),
            Rect::new(17, 55, 26, 26),
            Rect::new(17, 93, 26, 26),
            Rect::new(17, 131, 26, 26),
        ];
        assert_eq!(gather(&labels, &page), [vec![0], vec![1, 2, 3]]);
        // 値は 1 行目と 3 行目にだけある (2 行目と 4 行目は空欄)。列から外れたラベルの値も数える
        let values = [Rect::new(80, 19, 16, 22), Rect::new(80, 95, 16, 22)];
        let frames: Vec<_> = labels.iter().chain(&values).copied().collect();
        assert_eq!(gather(&frames, &page), apart(6));
    }

    #[test]
    fn glyphs_boxed_as_buttons_are_not_a_column() {
        let frames = stack(17, 17, 26, 30, 3);
        // 1 字ずつ、四角の線 (太さ 2) で囲んだボタン。線は枠の中にある
        let page = |boxed: bool, touching: bool| {
            let mut page = blank(80, 200);
            for k in 0..3 {
                let (x, y) = (18, 18 + 30 * k);
                // 囲んだ字が半分以上なら、囲まない字が混じっても同じ
                if boxed && k != 1 {
                    ink(&mut page, x..x + 24, y..y + 2);
                    ink(&mut page, x..x + 24, y + 22..y + 24);
                    ink(&mut page, x..x + 2, y..y + 24);
                    ink(&mut page, x + 22..x + 24, y..y + 24);
                }
                ink(&mut page, x + 7..x + 17, y + 7..y + 17);
                if touching {
                    // 線に接する中の画 (「日」の形)
                    ink(&mut page, x..x + 24, y + 11..y + 13);
                }
            }
            page
        };
        assert_eq!(gather(&frames, &page(true, false)), apart(3));
        // 線の無い字と、中の画が線に接する字は、列にする
        assert_eq!(gather(&frames, &page(false, false)), [vec![0, 1, 2]]);
        assert_eq!(gather(&frames, &page(true, true)), [vec![0, 1, 2]]);
        // 地の暗いページを反転せずに二値にした画像 (Sauvola の暗い縁)。明るい線と字はインクに
        // ならず、線の外の縁と、線の内側の字の周りがインクになる
        let mut rims = blank(80, 200);
        for k in 0..3 {
            let (x, y) = (18, 18 + 30 * k);
            ink(&mut rims, x - 2..x + 26, y - 2..y + 26);
            paint(&mut rims, x..x + 24, y..y + 2, 255);
            paint(&mut rims, x..x + 24, y + 22..y + 24, 255);
            paint(&mut rims, x..x + 2, y..y + 24, 255);
            paint(&mut rims, x + 22..x + 24, y..y + 24, 255);
            paint(&mut rims, x + 7..x + 17, y + 7..y + 17, 255);
        }
        assert_eq!(gather(&frames, &rims), apart(3));
    }

    #[test]
    fn a_horizontal_line_beside_a_glyph_keeps_the_column_apart() {
        let page = blank(400, 200);
        let headings = stack(17, 17, 26, 30, 4);
        let with = |other: Rect| {
            let frames: Vec<_> = headings.iter().copied().chain([other]).collect();
            gather(&frames, &page)
        };
        // 2 つ目の 1 字の見出しの右に、説明の横書きの行 (横長の枠) がある
        assert_eq!(with(Rect::new(80, 49, 120, 22)), apart(5));
        // 左にあっても同じ
        let mut frames = stack(217, 17, 26, 30, 3);
        frames.push(Rect::new(100, 49, 100, 22));
        assert_eq!(gather(&frames, &page), apart(4));
        // 遠く (間が字の幅の 3 倍を超える) の横書きの行は、見ない
        assert_eq!(
            with(Rect::new(150, 49, 120, 22)),
            [vec![0, 1, 2, 3], vec![4]]
        );
        // 1 つ目の見出しと説明が 1 つの横長の枠になり、その真下に、左端のそろう 1 字の見出しが続く
        let mut frames = vec![Rect::new(17, 17, 150, 26)];
        frames.extend(stack(17, 47, 26, 30, 3));
        assert_eq!(gather(&frames, &page), apart(4));
        // 横長の枠が、列の上端に少し重なっていても同じ
        frames[0].height = 34;
        assert_eq!(gather(&frames, &page), apart(4));
        // 左端も右端もそろわない横書きの行は、見ない
        frames[0].x = 60;
        assert_eq!(gather(&frames, &page), [vec![0], vec![1, 2, 3]]);
    }

    #[test]
    fn marks_without_frames_beside_the_glyphs_keep_the_labels_apart() {
        // 1 字のラベル 3 つの右に、検出が枠を出さなかったゲージ (インクの棒。始まりがそろう) がある
        let labels = stack(17, 17, 26, 30, 3);
        let mut page = blank(400, 200);
        for k in 0..3 {
            ink(&mut page, 60..100 + 20 * k, 27 + 30 * k..33 + 30 * k);
        }
        assert_eq!(gather(&labels, &page), apart(3));
        // ゲージが 1 本だけなら、表とは決めない
        let mut page = blank(400, 200);
        ink(&mut page, 60..100, 27..33);
        assert_eq!(gather(&labels, &page), [vec![0, 1, 2]]);
    }

    #[test]
    fn marks_far_beside_the_glyphs_are_looked_for_up_to_the_next_frame() {
        let labels = stack(17, 17, 26, 30, 3);
        // 行 `rows` の右に、x `start` から始まるゲージ (高さ 6 の棒、長さは行ごとに違う) を描いたページ
        let gauges = |start: usize, rows: &[usize]| {
            let mut page = blank(600, 200);
            for &k in rows {
                ink(
                    &mut page,
                    start..start + 40 + 30 * k,
                    27 + 30 * k..33 + 30 * k,
                );
            }
            page
        };
        // ラベルとの間が字の幅の 4 倍・6 倍・12 倍でも、始まりがそろえば表
        for gap in [4, 6, 12] {
            assert_eq!(
                gather(&labels, &gauges(43 + 26 * gap, &[0, 1, 2])),
                apart(3)
            );
        }
        // 2 行だけでも同じ。1 行だけなら、根拠が 1 つなので、表とは決めない
        assert_eq!(gather(&labels, &gauges(147, &[0, 2])), apart(3));
        assert_eq!(gather(&labels, &gauges(147, &[1])), [vec![0, 1, 2]]);
        // 縦に長く続く線 (枠線) は、行ごとの印ではない。線の向こうのゲージは見る
        let mut page = blank(600, 200);
        ink(&mut page, 120..122, 5..120);
        assert_eq!(gather(&labels, &page), [vec![0, 1, 2]]);
        let mut page = gauges(200, &[0, 1, 2]);
        ink(&mut page, 120..122, 5..120);
        assert_eq!(gather(&labels, &page), apart(3));
        // 同じ側の次の検出の枠 (右の縦の列) より先は見ない
        let column = Rect::new(150, 17, 26, 86);
        let frames: Vec<_> = labels.iter().copied().chain([column]).collect();
        assert_eq!(
            gather(&frames, &gauges(300, &[0, 1, 2])),
            [vec![0, 1, 2], vec![3]]
        );
    }

    #[test]
    fn one_block_beside_several_glyphs_keeps_the_labels_apart() {
        let page = blank(400, 200);
        let labels = stack(17, 17, 26, 30, 3);
        let with = |other: Rect| {
            let frames: Vec<_> = labels.iter().copied().chain([other]).collect();
            gather(&frames, &page)
        };
        // 検出が、3 行のゲージを 1 つの枠 (120×90、縦長でない) にまとめた
        assert_eq!(with(Rect::new(100, 12, 120, 90)), apart(4));
        // 塊が 1 つの字の横だけにかかるなら、根拠が 1 つなので、表とは決めない
        assert_eq!(with(Rect::new(100, 5, 50, 40)), [vec![0, 1, 2], vec![3]]);
    }

    #[test]
    fn a_shorter_column_beside_a_column_is_not_a_table() {
        let page = blank(400, 200);
        // 右の 3 字の列と、その左の 2 字の列 (列の送りは字送りの 1.67 倍)。左の列の字は、右の列の
        // 字の一部の横にだけある
        let mut frames = stack(67, 17, 26, 30, 3);
        frames.extend(stack(17, 17, 26, 30, 2));
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2], vec![3, 4]]);
        // 左の列の字が 1 つだけ (列の候補でない枠) でも、表とは決めない
        let mut frames = stack(67, 17, 26, 30, 3);
        frames.push(Rect::new(17, 17, 26, 26));
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2], vec![3]]);
        // 列の送り 55 で 3 本並ぶ列。右の列から見た左の列は、隣の列の候補より遠いが、間の列の字の
        // 向こうにあるので、右の列の字の値ではない
        let frames: Vec<_> = [127, 72, 17]
            .into_iter()
            .flat_map(|x| stack(x, 17, 26, 30, 3))
            .collect();
        assert_eq!(
            gather(&frames, &page),
            [vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]]
        );
    }

    #[test]
    fn a_frame_beyond_the_pitch_of_a_tall_frame_is_not_its_next_glyph() {
        // 幅 26 の縦長の列 (字送り 26 の 3 字) の真下に、同じ幅の枠 (アイコンや 1 字のラベル) が 12 画素
        // 離れてある。境の字送り (38) は、高さの平均の 1.5 倍 (39) より短いが、列の中の字送りの 4/3 倍を
        // 超える
        let glyphs = |top: usize| {
            let mut page = blank(80, 300);
            for k in 0..3 {
                ink(&mut page, 20..40, top + 26 * k..top + 20 + 26 * k);
            }
            page
        };
        let (column, icon) = (Rect::new(17, 17, 26, 74), Rect::new(17, 103, 26, 26));
        assert_eq!(gather(&[column, icon], &glyphs(19)), apart(2));
        // 真上の 1 字の見出しも同じ
        let (heading, column) = (Rect::new(17, 17, 26, 26), Rect::new(17, 55, 26, 74));
        assert_eq!(gather(&[heading, column], &glyphs(57)), apart(2));
        // 列の中の字送りが、インクから広く測れる (36) なら、同じ送りで続く字は続ける
        let mut page = blank(80, 300);
        for k in 0..4 {
            ink(&mut page, 20..40, 20 + 36 * k..40 + 36 * k);
        }
        let (column, last) = (Rect::new(17, 17, 26, 98), Rect::new(17, 125, 26, 26));
        assert_eq!(gather(&[column, last], &page), [vec![0, 1]]);
        // 字送りの測れない縦長の枠 (縦に伸びた 1 字の枠) では、境の字送りを比べない
        let mut page = blank(80, 300);
        ink(&mut page, 20..40, 20..110);
        assert_eq!(gather(&[column, last], &page), [vec![0, 1]]);
        // 字の中の画の間の余白 (「う」の点と下の画。間隔は幅の 3/4 より短い) は、字送りに数えない
        let mut page = blank(80, 300);
        ink(&mut page, 20..40, 20..26);
        ink(&mut page, 20..40, 34..110);
        assert_eq!(gather(&[column, last], &page), [vec![0, 1]]);
    }

    #[test]
    fn a_small_frame_with_two_possible_parents_is_not_gathered() {
        // 1 行の本文 (y 60..76) に、重なる 2 つの枠が付いている。その上に、1 辺 12 の小さい枠が
        // 3 つ縦に並び、いちばん下の枠は、どちらの本文の枠のルビの位置と大きさにもある
        let mut page = blank(120, 100);
        ink(&mut page, 10..110, 60..76);
        let small: Vec<_> = (0..3)
            .map(|k| {
                ink(&mut page, 42..50, 22 + 12 * k..30 + 12 * k);
                Rect::new(40, 20 + 12 * k as u32, 12, 12)
            })
            .collect();
        let (whole, part) = (Rect::new(8, 56, 104, 24), Rect::new(30, 56, 82, 24));
        let frames = [small[0], small[1], small[2], whole, part];
        assert_eq!(gather(&frames, &page), apart(5));
    }

    #[test]
    fn a_frame_or_ink_between_two_frames_ends_the_column() {
        let frames = stack(17, 17, 26, 30, 4);
        let mut page = blank(80, 200);
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2, 3]]);
        // 1 つ目と 2 つ目の枠の間 (y 43..47) に、ほかの枠がかかる
        let rule = Rect::new(5, 42, 70, 3);
        assert_eq!(
            gather(&[frames[0], frames[1], frames[2], frames[3], rule], &page),
            [vec![0], vec![1, 2, 3], vec![4]]
        );
        // 枠の無い罫線 (y 44)
        page.data[44 * 80 + 10..44 * 80 + 50].fill(0);
        assert_eq!(gather(&frames, &page), [vec![0], vec![1, 2, 3]]);
        // 上の字の画が、枠の下端を越えて続くのは、間のインクに数えない
        let mut page = blank(80, 200);
        for y in 30..45 {
            page.data[y * 80 + 28..y * 80 + 31].fill(0);
        }
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2, 3]]);
        // 離れた数画素の点も数えない
        let mut page = blank(80, 200);
        page.data[45 * 80 + 30] = 0;
        assert_eq!(gather(&frames, &page), [vec![0, 1, 2, 3]]);
    }
}
