//! 診断と学習のための記録。[`Engine::prepare`](crate::Engine::prepare)、
//! [`Engine::prepare_lines`](crate::Engine::prepare_lines)、
//! [`Engine::trace_line`](crate::Engine::trace_line) が返す。
//!
//! 前処理・レイアウト・行の入力・復号の途中の値を、比較と学習の入力の取り出しのために公開する。
//! 中身は認識の手順に合わせて変わるので、版の間の互換は約束しない (型はすべて
//! `#[non_exhaustive]`)。認識の結果だけが要るなら [`Engine::recognize`](crate::Engine::recognize)
//! を使う。

use miwake_core::{Image, Rect};
use miwake_nn::Tensor;

use crate::result::{Direction, TextLine};

/// 前処理とレイアウトの記録、行ごとのモデルの入力。
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Preparation {
    /// 入力の画像の幅。
    pub width: u32,
    /// 入力の画像の高さ。
    pub height: u32,
    /// グレー (`u8` の 1 チャネル、暗い背景の反転の前)。
    pub gray: Image,
    /// 暗い背景の反転の判定。
    pub inversion: Inversion,
    /// 反転した後のグレー。反転しなかったときは `None` ([`Preparation::gray`] のまま)。
    pub inverted_gray: Option<Image>,
    /// 二値化の判定。
    pub binarization: Binarization,
    /// 二値の画像 (`u8` の 1 チャネル、0 が文字、255 が背景)。
    pub binary: Image,
    /// 学習済み行検出を使ったときの入力解像度での確率と元画像上の候補。
    pub detection: Option<DetectionInfo>,
    /// 書字方向の判定。
    pub orientation: OrientationInfo,
    /// 行の検出の各段の矩形。
    pub layout: LayoutInfo,
    /// 認識する行 (読む順)。読みで確かめる前の行で、行末の句読点だけを囲む枠の行
    /// ([`Preparation::end_marks`]) も、横棒だけを囲む枠の行 ([`Preparation::end_bars`]) も、横棒の
    /// 隣の字 1 つを囲む枠の行 ([`Preparation::end_glyphs`]) も、読んでみると何も読めない枠の行も
    /// 含む。
    /// [`Engine::recognize`](crate::Engine::recognize) は、何も読めなかった行を結果に入れないので、
    /// その行は `lines` より少ないことがある。行ごとの対応は
    /// [`Engine::result_lines`](crate::Engine::result_lines) が返す。
    pub lines: Vec<PreparedLine>,
    /// 行末の句読点だけを囲む枠の行と、その句読点まで延ばした縦書きの列の組 (列の順)。組の無い
    /// ページ (古典的な検出と、渡した領域では、いつも) は空。
    ///
    /// 組の句読点の行は、読みで確かめて、結果から外すことがある。そのとき、
    /// [`Engine::recognize`](crate::Engine::recognize) の行は `lines` より少ない。行ごとの対応は
    /// [`Engine::result_lines`](crate::Engine::result_lines) が返す。
    pub end_marks: Vec<EndMark>,
    /// 横棒だけを囲む枠の行と、その棒まで延ばした横書きの行の組 (延ばした行の順)。組の無いページ
    /// (古典的な検出と、渡した領域では、いつも) は空。
    ///
    /// 組の棒の枠の行は、読みで確かめて、結果から外すことがある ([`EndBar`])。そのときも、
    /// [`Engine::recognize`](crate::Engine::recognize) の行は `lines` より少ない。
    pub end_bars: Vec<EndBar>,
    /// 横棒の隣の字 1 つを囲む枠の行と、その字まで延ばした横書きの行の組 (延ばした行の順)。組の
    /// 無いページ (古典的な検出と、渡した領域では、いつも) は空。
    ///
    /// 組の字の枠の行は、読みで確かめて、結果から外すことがある ([`EndGlyph`])。そのときも、
    /// [`Engine::recognize`](crate::Engine::recognize) の行は `lines` より少ない。
    pub end_glyphs: Vec<EndGlyph>,
}

/// 横棒の隣の字 1 つを囲む枠の行と、その字まで延ばした横書きの行の組。番号は
/// [`Preparation::lines`] の添字。
///
/// 学習した検出は、語の中の細い横棒の字 (「ー」) の所で、行の枠を切ることがある。枠が棒で終わり
/// (棒は枠の中)、その先の 1 字が別の枠になると、その字は 1 字だけの行になる (「スタート」が
/// 「スター」と「T」の 2 行)。次のすべてが成り立つとき、行をその字まで延ばし
/// ([`PreparedLine::unextended`])、字の枠の行は、行のまま残して、延ばした行と組にする。
///
/// - 行のインクの端が、枠の中の細い横棒で (枠の縁が、隣の字の手前の端を、ふつうの字間 (行の
///   インクの高さの 30%) までの長さだけ切っていてもよい)、その側の枠の外に、横棒が無い。
/// - 棒の先に字が 1 つあり、棒の先の最初のインクの列に、行のインクの帯の中で重なる別の枠が、
///   この枠 1 つだけで、この枠が、字のインクの外接矩形の、半分より多くを囲む。
/// - 字は、行と、高さ (小さい方が大きい方の 3/5 以上) と上下の位置 (中心のずれが、小さい方の
///   高さの 1/4 以内) がそろい、幅が、行のインクの高さの 1.5 倍まで。
/// - 棒の長さ (130% まで) と、棒と字の間 (60% まで) が、行のインクとその字の、高い方の高さで
///   測った上限に収まる (棒と低い仮名だけの行は、その書体の字の高さより低い)。
/// - 字の形が、図形の印と見分けられない形でない: 中の空いた矩形 (「□」と「ロ」) と、離れた横の
///   画 2〜3 本だけの形 (「≡」「=」と「ニ」)。
/// - 新しく囲む列に、ほかの枠が重ならず、棒の前後の間を、縦の罫線が横切らない。
///
/// ルビの枠 (親子とも)、縦書きの行、それ自身も延ばした枠、ほかの組に入った枠は、組にしない。
/// 1 つの行の両端に候補があるとき、1 つの字に 2 つの行から候補が付くときは、どれも延ばさない。
/// 字に、検出の採点に届かなかった成分だけがかかるとき (字の枠が無い。条件を満たす成分が 1 つだけ
/// のとき) は、行を延ばすだけで、組は作らない。
///
/// 延ばした行が延長を採り ([`Extension::kept`]。延ばした枠の読みが、延ばす前の枠の読みに、仮名を
/// 1 字足したもの)、字の枠を単独で読んだ文字列が、辞書を当てた後も前も、空か、字か数字の 1 字の
/// ときだけ、字の枠の行を結果から外す (1 字だけの枠の仮名は、形の似た英数字に読まれやすい。字は、
/// 延ばした行が読む)。延長を採ったのに、字の枠の読みが 2 字以上か、記号 (横棒の字と踊り字を含む)
/// のときは、延ばした行を、延ばす前の枠の行にする ([`Extension::unextended`]。
/// [`Extension::kept`] は、行だけで決めた採否のまま)。延長を採らなかった行は、延ばす前の枠の行の
/// まま。どちらの場合も、字の枠の行は、空白以外の字が読めていれば返す (同じ字が 2 つの行に出ない
/// ようにする)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EndGlyph {
    /// 字まで延ばした行の番号。
    pub line: usize,
    /// 字 1 つを囲む枠の行の番号。
    pub glyph: usize,
}

/// 横棒だけを囲む枠の行と、その棒まで延ばした横書きの行の組。番号は [`Preparation::lines`] の添字。
///
/// 学習した検出は、行の先頭や行末の細い横棒の字 (「一」「ー」) に、行とは別の枠を出すことがある
/// (棒は 1 字だけの別の行になり、「_」「1」と読まれる)。行の枠を棒まで延ばすと新しく囲む範囲
/// (枠が切っていた棒では、枠の中の棒の続きも) に重なる枠が、この枠 1 つだけで、枠の中の地でない
/// 画素が、どれも、その棒とその縁 (まわりの 1 画素) か、棒の縁取りと落ち影 (棒かその縁につながる、
/// 地でないがインクでもない画素) か、棒の隣の字の縁 (行の枠の中の、棒の内側の端の左右、ふつうの
/// 字間までの列) にあり、枠が棒の列の半分より多くを囲むなら、行を棒まで延ばし
/// ([`PreparedLine::unextended`])、棒の枠の行は、行のまま残して、延ばした行と組にする。ルビの枠
/// (親子とも)、縦書きの行、それ自身も延ばした枠、行末の句読点の組に入った枠、すでに別の行と
/// 組にした枠は、組にしない。行の両端で、同じ 1 つの枠がこの条件に当たるとき (短い行の全体に
/// 重なる枠) は、どちらの棒の枠でもないので、組にせず、どちらの側も延ばさない。
///
/// 延ばした行が延長を採り ([`Extension::kept`])、その行と組にした棒の枠を単独で読んだ文字列が、
/// どれも空か 1 字のときだけ、棒の枠の行を結果から外す (棒は、延ばした行が読む)。延長を採ったのに、
/// 棒の枠の読みが 2 字以上のときは、延ばした行を、延ばす前の枠の行にする
/// ([`Extension::unextended`])。延長を採らなかった行は、延ばす前の枠の行のまま。どちらも、棒の枠の
/// 行を返す (同じ字が 2 つの行に出ないようにする)。
///
/// ただし、延長を採らなかった行でも、延ばす前の枠が棒を切っていて ([`Unextended::cut`])、延ばす
/// 前の枠の読みも、延ばした枠の読みも、棒の側の端が横棒の字なら、棒は、延ばす前の枠の行が読んで
/// いる (延ばした枠の読みは、本文が乱れただけ)。このときは、棒の枠の読みが空か 1 字なら、棒の枠の
/// 行を結果から外す (両端に組があっても、側ごとに決める)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EndBar {
    /// 棒まで延ばした行の番号。
    pub line: usize,
    /// 棒だけを囲む枠の行の番号。
    pub bar: usize,
    /// 棒が、行末の側 (右) にあるか。偽なら、行の先頭の側 (左)。
    pub(crate) trailing: bool,
}

/// 行末の句読点だけを囲む枠の行と、その句読点まで延ばした縦書きの列の組。番号は
/// [`Preparation::lines`] の添字。
///
/// 学習した検出は、縦書きの列の行末の句読点に、本文の列とは別の枠を出すことがある (句読点は 1 字
/// だけの別の行になり、「。」を「o」「0」と読む)。列の延長 ([`PreparedLine::unextended`]) に重なる
/// 枠がこの枠 1 つだけで、枠が行末の字の全体 (または、輪郭で判別できる字の過半) を囲み、枠の中の地でない画素が、どれも延ばした列の
/// 枠の中の行末の字とその縁のにじみなら、列を延ばし、句読点の枠の行は、行のまま残して、列と組に
/// する。ルビの枠 (親子とも)、それ自身も行末まで延ばす列の枠、ほかの列の延長にも重なる枠は、組に
/// しない。
///
/// 次の全部が成り立つときだけ、句読点の枠の行を結果から外し、列は延ばした枠の行にする。
///
/// - 列の延長を採った ([`Extension::kept`])。
/// - 辞書を当てた後の読み ([`Extension::extended`] と [`Extension::unextended`]) でも、当てる前の
///   読み ([`Extension::mark_appended_before_dictionary`]) でも、延ばす前の枠の読みを変えずに、延長が
///   句読点を 1 字足した (延ばす前の枠が字を切っていた列でも、行末の記号が句読点に替わった読みは
///   数えない)。
/// - 句読点の枠を単独で読んだ文字列が、辞書を当てた後も前も、空か 1 字 (「o」「0」などの 1 字は、
///   句読点の読み違いとして扱う)。2 字以上なら、別の文字列の行。
/// - 行末の字の輪郭と列の読みが一致する。中心の閉じた和文句点の輪、払う向きの分かる
///   読点かコンマ、小さな点を区別する。点は、単独の読みも同じ記号のときだけまとめる。
///
/// 成り立たなければ、列は延ばす前の枠の行にし ([`Extension::unextended`])、句読点の枠の行も返す
/// (列と句読点の行の両方に、同じ字が出ないようにする)。句読点の枠から何も読めなかったときは、
/// ほかの行と同じく、その行は結果に入らない。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EndMark {
    /// 句読点まで延ばした列の行の番号。
    pub column: usize,
    /// 句読点だけを囲む枠の行の番号。
    pub mark: usize,
    /// 列に取り込んだ行末の字のインクの外接矩形 (入力の画像の座標)。インクは、列の枠の画素で決めた
    /// 地と字の明るさで分けた画素。
    pub ink: Rect,
    /// インクの輪郭から識別できた句読点。読みと一致したときに列に取り込む。
    pub(crate) reading: Option<char>,
}

/// DB 行検出の診断。確率は行優先の [高さ, 幅]。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DetectionInfo {
    /// 確率地図の幅。
    pub width: usize,
    /// 確率地図の高さ。
    pub height: usize,
    /// 各画素が文字の行に属する確率。
    pub probabilities: Vec<f32>,
    /// 採点を通った成分の矩形と、その成分の外接矩形内の平均確率。ボタンの文字を補う前のもの。
    pub regions: Vec<(Rect, f32)>,
    /// 採点で落ちた成分 (大きさの条件は満たし、平均確率が採点に届かないもの) の、広げた矩形と、
    /// その成分の外接矩形内の平均確率。横棒の先の字 ([`LayoutInfo::joined`]) や、
    /// ボタンの中の字の並びを確かめるときに使う。
    pub weak: Vec<(Rect, f32)>,
}

/// 暗い背景の反転の判定。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Inversion {
    /// 反転の前のグレーの Otsu のしきい値 (この値以下が暗い側)。
    pub threshold: u8,
    /// しきい値以下の画素の割合。
    pub dark_fraction: f64,
    /// 反転したかどうか。
    pub inverted: bool,
}

/// 二値化の判定。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Binarization {
    /// (反転の後の) グレーの Otsu のしきい値。
    pub threshold: u8,
    /// Otsu で二値化したときの前景 (文字) の割合。
    pub foreground_ratio: f32,
    /// 使った二値化。
    pub method: BinarizeMethod,
}

/// 二値化の方法。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinarizeMethod {
    /// 画像全体の Otsu のしきい値。
    Otsu,
    /// Sauvola の局所的なしきい値 (Otsu の前景が 1% 未満か 60% 以上のとき)。
    Sauvola,
}

/// ページの射影から見た書字方向。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Orientation {
    /// 横書き。
    Horizontal,
    /// 縦書き。
    Vertical,
    /// 横書きと縦書きが混在するか、射影では方向を決められない。
    Mixed,
}

/// 書字方向の判定。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct OrientationInfo {
    /// 行ごとの前景の数の鋭さ (分散 ÷ 平均²)。
    pub row_sharpness: f64,
    /// 列ごとの前景の数の鋭さ。
    pub column_sharpness: f64,
    /// 射影から判定した方向。
    pub detected: Orientation,
    /// ページが縦長 (高さが幅の 1.5 倍以上) か。
    pub looks_vertical: bool,
    /// ページの縦横比と、字間・列間の空白を考慮して採った方向。学習した検出と、渡した領域では、
    /// 行の向きから決める (全部が横書きなら横書き、全部が縦書きなら縦書き、ほかは `Mixed`)。
    pub used: Orientation,
}

/// 行の検出の方法。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LineMethod {
    /// 行ごとの射影 (横書き)。
    Projection,
    /// 連結成分を縦の重なりでまとめる (射影で行が見つからないとき)。
    Components,
    /// 列ごとの射影 (縦書き)。
    Columns,
    /// 射影が背景まで結んだ領域を、色や明るさがそろった面の中の文字列に分けた。
    ColorPanels,
    /// 学習済みモデルが出した行の確率から矩形を取った。
    Learned,
    /// 検出していない。呼ぶ側が渡した領域 ([`Engine::prepare_lines`](crate::Engine::prepare_lines))。
    Given,
}

/// 最終行を得た元の行か面。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LineOrigin {
    /// ラベルに分けずに残した行 ([`PanelRefinement::before`] の添字)。横書きの行は、条件を満たせば、
    /// この矩形の上下に余白を含めたものを認識に渡す ([`LayoutInfo::lines`])。
    Kept(usize),
    /// この親の色面から取り出したラベル ([`PanelRefinement::before`] の添字)。
    PanelLabel(usize),
    /// 反転しなかった暗いページの、この明るい面 ([`PanelRefinement::light_panels`] の添字) の上の、
    /// ページの地から読み直した行。
    Ground(usize),
    /// 小さい切り出しで、ほかの方法が見落とした字を、検出モデルの反応から見つけた行。
    Response,
}

/// 色面による分割直前と、認識に渡す行との対応。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PanelRefinement {
    /// 親の行を得た方法。
    pub method: LineMethod,
    /// 行の前後の余白を切り詰めた後の、分割前の行。
    pub before: Vec<Rect>,
    /// 最終行 [`LayoutInfo::lines`] と同じ順の由来。
    pub origins: Vec<LineOrigin>,
    /// ルビを記録したときの、最終行 [`LayoutInfo::lines`] と同じ順の本文の矩形とそのルビ。分けない
    /// ときは `None`。
    ///
    /// 面から取り出したラベルのうち、同じ面のラベルの中で親が 1 つに決まったもの (ルビ) は、ルビを
    /// 記録しないときも行から外し、記録するときは、その矩形を親の行のルビにする。そのまま残した行の
    /// ルビは、分け直す前の記録 ([`LayoutInfo::ruby`]) のもの。
    pub ruby: Option<Vec<RubySplit>>,
    /// 反転しなかった暗いページで、上のページの地の行を読み直した明るい面 ([`LineOrigin::Ground`])。
    pub light_panels: Vec<Rect>,
}

/// 暗いページで縦書きの認識に用いた局所的な読み直し。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RuledColumns {
    /// 縦列用のグレーから外した縦罫と外枠の辺。元のページの二値は保持する。
    pub rules: Vec<Rect>,
    /// 明るい面の暗文字として元の入力を保持した横行。各矩形は最終行にも含まれる。
    pub labels: Vec<Rect>,
}

/// 行の検出の各段の矩形。`lines` は読み順。
///
/// 領域を渡したとき ([`LineMethod::Given`]) は、`lines` が渡した領域の矩形 (渡した順) で、検出の
/// 各段の記録は空。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LayoutInfo {
    /// 行の検出の方法。
    pub method: LineMethod,
    /// 縦書きの列の射影で、面の地をページの地と同じ側にそろえた矩形。空でなければ、列と
    /// そのルビは面の明暗をそろえてから二値化した画像で測る。前処理の二値画像はページ全体のもの。
    pub vertical_panels: Vec<Rect>,
    /// 暗地の縦罫を外した後の列と元の横ラベルから最終行を得たときの記録。
    /// この場合は検出から切り詰めまでは列の段階を表し、`lines` はラベルも含む読み順。
    pub ruled_columns: Option<RuledColumns>,
    /// 検出した行。学習済み検出では [`DetectionInfo::regions`] の順で、ボタンの字に
    /// 合わせて広げた枠を含む。新たに見つけたボタンの行はその後に続く。
    pub detected: Vec<Rect>,
    /// 学習済み検出で、横棒をはさんで 1 つの行にまとめた、検出の枠の組 (まとめた行の、検出の順)。
    /// まとめた行が無ければ空 (古典的な検出と、渡した領域では、いつも)。
    pub joined: Vec<BarJoin>,
    /// ルビを記録したときの、親となる本文の行ごとの矩形とそのルビ。分けないときは `None`。
    pub ruby: Option<Vec<RubySplit>>,
    /// ルビを分けた後の行 (本文の矩形)。
    ///
    /// 古典的な検出では、検出した行のうち、ルビの位置と大きさでも、ルビとは言えない行 (親の行に、
    /// その行のかからない字が無く、親の行が、2 つの行を合わせた太さの 4 倍より短く、その行のインクが
    /// 字の形にも見えない。上下に分かれる字の上の部分など) は、外さずに親の行に入れる。入れた行は、
    /// ここには並ばず、親の行の矩形が、その行までを囲む。親の行との間に、ルビ・ルビの付いた行・罫・
    /// 面があるときは、入れずに、行のまま、ここに並ぶ。間の走査線にある字の並び (別の文字列) も、
    /// 行のまま並ぶ。その行が、2 つの行のどちらとも行の向きに重ならなければ、小さい行は親の行に
    /// 入り、親の行の矩形は、行の向きの範囲が、2 つの行のインクまでになる。重なるなら、小さい行も、
    /// 行のまま並ぶ。
    pub after_ruby: Vec<Rect>,
    /// 1 字の離れた画を 1 つにまとめたか。
    pub merged_strokes: bool,
    /// まとめた後の行。
    pub after_merge: Vec<Rect>,
    /// 小さな記号のために枠の高さを残したか。
    pub tiny_mark_frame: bool,
    /// 枠を残した後の行。
    pub after_tiny_mark: Vec<Rect>,
    /// `after_tiny_mark[i]` の行の前後の余白 (横書きは左右、縦書きは上下) を切り詰めたか。件数は
    /// その段の行数。
    pub trimmed: Vec<bool>,
    /// 色面からラベルを取り出した場合の親子の記録。分け直しが無いときは `None`。
    pub panel_refinement: Option<PanelRefinement>,
    /// 認識する行。古典的な検出の横書きの行 (自前の入力面を持たない行) のうち、矩形の高さが 8 px
    /// 以上で、インクの外接矩形の幅が高さの 1.5 倍を超える行は、行を決め終えた後の矩形 (左右を
    /// 切り詰めた後のもの) の上下に、インクの無い走査線を同じ数ずつ含めた矩形。片側の上限は、含める
    /// 前の高さの 1/8 を切り上げた数 (上下のどちらかにインクの無い走査線が無い行と、ページと明暗が
    /// 逆の面の帯は、そのまま)。含める前の矩形は、色面のあるページの [`PanelRefinement::before`] の
    /// ほかには残らない。ルビの記録 ([`LayoutInfo::ruby`]、[`PanelRefinement::ruby`]) の本文の矩形は、
    /// 含める前のもの。学習済みの検出が、行末の小さい字まで延ばした縦書きの行と、端の横棒まで
    /// 延ばした横書きの行は、延ばした枠 (読みで確かめる前の枠)。確かめて延ばす前の枠に戻した行は、
    /// 結果の行の矩形が、この枠より短い ([`PreparedLine::unextended`]、[`LineTrace::extension`])。
    /// 行末の句読点だけを囲む枠の行 ([`Preparation::end_marks`]) と、横棒だけを囲む枠の行
    /// ([`Preparation::end_bars`]) も、読みで確かめて外す前の行として
    /// 含む。
    pub lines: Vec<Rect>,
}

/// 横棒をはさんで 1 つの行にまとめた、検出の枠。
///
/// 学習した検出は、語の中の細い横棒の字 (「ー」「一」) の所で、行の枠を切ることがある (字ごとの
/// 枠になり、その一部は、確率が足りずに枠にならない)。行の枠の端の先に横棒があり、その先、字と
/// 棒の間の上限 (行のインクの高さの 60%) までに字が続くとき、その字と行を、1 つの枠 (外接矩形) に
/// まとめる。
/// 棒の先の字は、検出が字と見た所であること: 採点を通った別の枠の中にあるか、採点で落ちた成分
/// ([`DetectionInfo::weak`]) の、広げる前の矩形がかかっていること。インクがあるだけでは、
/// まとめない。採点で落ちた成分だけでは、行を作らない。
///
/// まとめた枠は、検出の枠と同じに扱う (読みで確かめ直さない)。行の端に残る横棒は、まとめた枠から
/// 延ばして、読みで確かめる ([`PreparedLine::unextended`])。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BarJoin {
    /// まとめた後の枠 (縦に並んだ 1 字の枠を列にまとめた後、行末や横棒まで延ばす前の枠)。
    pub frame: Rect,
    /// まとめた検出の枠 ([`LayoutInfo::detected`] の順。間の横棒だけを囲む枠を含む)。採点で落ちた
    /// 成分だけをつないだ行では、1 つ。
    pub parts: Vec<Rect>,
}

/// 1 行の本文とルビ。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RubySplit {
    /// 本文の矩形 (ルビが本文に当たらないときは行の矩形のまま)。
    pub body: Rect,
    /// 親に対応する独立したルビの行、または本文の枠内で分離できたルビの矩形。
    pub ruby: Vec<Rect>,
}

/// 認識する 1 行と、そのモデルの入力。
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct PreparedLine {
    /// 行の矩形 (入力の画像の座標)。
    pub rect: Rect,
    /// 書字方向。縦書きの行は 90° 回して横書きの入力にする。
    pub direction: Direction,
    /// ルビの矩形。
    pub ruby: Vec<Rect>,
    /// モデルの入力 (`[1, C, H, W]`)。通常は 1 つ、[`Mode::Accurate`](crate::Mode::Accurate) では
    /// 元のグレー・画を太らせたもの・細らせたものの 3 つ。
    ///
    /// 長い行の幅は、モデルが一度に受ける幅 ([`InputSpec::max_width`](miwake_nn::InputSpec::max_width))
    /// を超えることがある (4 倍まで)。その行は、重なりのある窓に分けてモデルを実行し、出力をつなぐ。
    pub inputs: Vec<Tensor>,
    /// 入力の中の、行の画像が占める幅 (右はモデルの埋め草)。
    pub content_width: usize,
    /// 読み比べるために残した元の入力。比べない行は `None`。横書きの指定行で、下に離れた字の
    /// 位置をそろえて読むときは、両方とも同じ矩形になる。
    ///
    /// 検出した行では、枠の外の字まで延ばす前の行。縦書きの行は、行末の
    /// 小さい字 (句読点) まで、横書きの行は、行の端の横棒 (「一」「ー」) か、枠の中の横棒の隣の
    /// 字 1 つまで延ばす。
    ///
    /// 延ばした先が、その字かは、両方の入力を読んで確かめる。縦書きの行は、延ばした枠の読みが、
    /// 延ばす前の枠の読みの行末に句読点を 1 字足したもの (延ばす前の枠が行末の字を切っていた行では、
    /// 行末の記号 1 字が句読点に替わったものも) なら、この行 ([`PreparedLine::rect`]) を採り、
    /// そうでなければ、延ばす前の行を採る。横書きの行は、延ばした枠の読みが、延ばす前の枠の読みの、
    /// 延ばした側の端に、横棒の字を 1 字ずつ足したものなら、この行を採る。横棒の隣の字まで延ばした
    /// 行は、延ばす前の枠の読みに、仮名を 1 字足したものなら、この行を採る (決まりは [`Extension`]、
    /// 記録は [`LineTrace::extension`])。
    ///
    /// 延ばした先の字を、検出が句読点だけを囲む別の枠に入れていた列は、その枠の行と組になる
    /// ([`EndMark`])。組の列は、句読点の枠の行と合わせて、ページの単位で決まる。延ばした先の横棒を、
    /// 検出が棒だけを囲む別の枠に入れていた横書きの行も、その枠の行と組になる ([`EndBar`])。横棒の
    /// 隣の字を、検出が別の枠に入れていた行も、同じ ([`EndGlyph`])。
    pub unextended: Option<Unextended>,
}

/// 枠の延長や字の位置の調整をする前の行と、そのモデルの入力。
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Unextended {
    /// 延ばす前の行の矩形 (入力の画像の座標)。
    pub rect: Rect,
    /// モデルの入力 ([`PreparedLine::inputs`] と同じ並び)。
    pub inputs: Vec<Tensor>,
    /// 入力の中の、行の画像が占める幅 (右はモデルの埋め草)。
    pub content_width: usize,
    /// 延ばす前の矩形の端が、延ばした先の字を切っていたか。切っていれば、延ばす前の行の読みの、
    /// その端の 1 字を、切れた字の読みとして扱う ([`Extension`])。両端の横棒まで延ばした横書きの
    /// 行は、どちらかの側の棒を切っていたか (切れた字の読みとして扱うのは、切っていた側の端だけ)。
    /// 横棒の隣の字まで延ばした行は、偽 (枠の縁が字の端を切っていても、切れた字の読みの置き換えは
    /// 許さない)。
    pub cut: bool,
    /// 延ばした先 (行末の小さい字、端の横棒と延ばした側、横棒の隣の字と延ばした側)。
    pub(crate) target: crate::layout::Target,
}

/// 1 行の認識の記録。
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LineTrace {
    /// モデルの出力 (入力ごと、`[1, T, C]`)。窓に分けて読んだ長い行では、つないだもの。
    pub outputs: Vec<Tensor>,
    /// 出力ごとの復号。
    pub decodes: Vec<DecodeTrace>,
    /// 複数の入力の票。入力が 1 つのときは `None`。
    pub vote: Option<Vote>,
    /// 票で選んだ文字列と確信度 (入力が 1 つならその復号)。
    pub voted: Decoded,
    /// 単語の間の空白の復元。
    pub spaces: Spaces,
    /// 小書きの仮名の補正。
    pub small_kana: SmallKana,
    /// 結果の行 ([`Engine::recognize`](crate::Engine::recognize) の行と同じ。領域を渡した記録では
    /// [`Engine::recognize_lines`](crate::Engine::recognize_lines) の行と同じ)。何も読めなかった行は
    /// 文字列が空で、`recognize` の結果には入らない。行末の句読点の行と
    /// 列の組 ([`EndMark`]) の行は、この行だけでは決まらない。句読点の行は、その枠を単独で読んだ
    /// もの。列の行は、延長を確かめたもの。結果から外すか、延ばす前の枠の行に戻すかは、ページの
    /// 単位で決まる ([`Engine::result_lines`](crate::Engine::result_lines))。横棒の枠の行と、その
    /// 棒まで延ばした行の組 ([`EndBar`]) の行も、同じ。
    pub line: TextLine,
    /// 元の入力 ([`PreparedLine::unextended`]) と読み比べた記録。比べない行は `None`。
    /// ほかの値 (`outputs` から `line` まで) は、採った側の行のもの。
    pub extension: Option<Extension>,
    /// 単独枠と列の読みが食い違った輪を、同じ設定で独立に確かめる。
    pub(crate) ring_options: Option<Box<crate::Options>>,
}

/// 枠の延長や字の位置の調整を、元の入力と読み比べて確かめた記録。
///
/// 横書きの指定行では、下に離れた字を両隣の下端にそろえて読むことがある。辞書を当てる前と
/// 後で、元の読みに同じ小書き仮名が 1 字だけ増えたときに限り、位置をそろえた入力を採る。
///
/// 縦書きの行。画素からは、行末の句読点と、同じ大きさの印 (台詞送りの印、罫の端) を見分けられない。
/// 延ばした枠と、延ばす前の枠の両方を読み、延ばした枠の読みが、延ばす前の枠の読みの行末に句読点
/// (`｡` `､` `.` `,` `･` `·` `:` `;`。文字の幅をそろえた後の形) を 1 字足したものになるときだけ、
/// 延ばした枠を採る。延ばす前の枠が行末の字を切っていた行 ([`Unextended::cut`]) では、延ばす前の
/// 枠の読みの行末の記号 1 字 (切れた字の読み) が、句読点に替わるときも採る。本文の読みが変わる
/// とき、読みが同じとき、本文が読めないときは、延ばす前の枠の行を採る。
///
/// 横書きの行。検出は、行の先頭や行末の細い横棒の字 (「一」「ー」) を、行の枠に入れないことがある。
/// 画素からは、字の横棒と、同じ形の飾りを見分けられないので、同じように両方を読み、延ばした枠の
/// 読みが、延ばす前の枠の読みの、延ばした側の端に、横棒の字 (`一` `ー` `-` と、ダッシュ・マイナスの
/// 類) を 1 字ずつ足したものになるときだけ、延ばした枠を採る。延ばす前の枠が棒を切っていた側では、
/// 延ばす前の枠の読みの、その側の端の 1 字が、切れた棒の読み (記号か、横棒の字) でもよい (その
/// 1 字を外して比べる。棒の字まで読めていた行は、2 つの読みが同じになり、棒の全体を囲む枠を採る)。
/// 本文を比べるときは、横棒の字どうしと、小書きの仮名の大小を、同じ字として扱う (行に横棒が入ると、
/// 同じ字の読みが「ユ」から「ュ」に、「一」から「ー」に変わることがある)。
///
/// 横棒の隣の字まで延ばした横書きの行。検出は、語の中の横棒の所で枠を切り、その先の 1 字を、別の
/// 枠にするか、枠にしないことがある (「スタート」の「ト」)。画素からは、語の続きの字と、行の直後の
/// 印を見分けられないので、両方を読み、次のすべてが成り立つときだけ、延ばした枠を採る。延ばす前の
/// 枠の読みは、2 字以上で、延ばした側の端が横棒の字。延ばした枠の読みは、その端に 1 字だけ増え、
/// 増えた字の隣 (延ばす前の端の字の位置) が長音符「ー」で、それより内側の本文は、延ばす前の枠の
/// 読みと同じ (上と同じ比べ方)。増えた字は仮名で、長音符の内側の隣の字も、同じ種類の仮名
/// (平仮名どうしか、片仮名どうし)。英数字、漢字、記号が増えた読みは、採らない。この決まりは、
/// 辞書を当てる前の読みでも成り立つこと (辞書の書き換えで仮名が増えた読みでは、延ばさない)。
///
/// 比べる読みは、小書きの仮名の補正と辞書を当てて、文字の幅をそろえた後のもの (結果の行の文字列)。
/// 辞書を当てる前の読みで、延ばす前の枠の読みを変えずに句読点が 1 字増えたかを、
/// [`Extension::mark_appended_before_dictionary`] に残す (句読点だけを囲む枠の行を外すのは、両方が
/// 成り立つときだけ。[`EndMark`])。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Extension {
    /// 枠を延ばした行、または字の位置をそろえた行の読み。
    pub extended: TextLine,
    /// 元の行の読み。
    pub unextended: TextLine,
    /// [`Extension::extended`] を採ったか。
    pub kept: bool,
    /// 辞書を当てる前の読み (どちらの枠も、空白を戻した後の文字列 ([`Spaces::after`]) の幅を
    /// そろえたもの) で、延ばした枠の読みが、延ばす前の枠の読みに句読点を 1 字足しただけのものか。
    /// [`Extension::kept`] と違い、延ばす前の枠が行末の字を切っていても、その読みの行末の記号が
    /// 句読点に替わったものは数えない (延ばす前の枠の読みが、本文そのものであること)。
    pub mark_appended_before_dictionary: bool,
    /// 生の読みが句読点を足したとき、その字 (幅をそろえた後)。
    pub(crate) raw_end_mark: Option<char>,
    /// 延ばした先 (行末の小さい字、端の横棒と延ばした側、横棒の隣の字と延ばした側)。
    pub(crate) target: crate::layout::Target,
}

/// 1 つの出力の復号。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DecodeTrace {
    /// 貪欲な復号。横書きの数字の間で「1」と「/」を画の傾きで見分けた結果も含む。
    pub greedy: Decoded,
    /// 貪欲な復号の文字の位置 (フレーム)。
    pub spans: Vec<Span>,
    /// 貪欲な復号が空白だけのときの、フレームを通した集計。試さなければ `None`。いちばん確からしい
    /// 1 文字の文字列が、空の文字列より確からしくなければ、文字列は空。確信度は、選んだ文字の確率
    /// (選んでよいクラスの合計を 1 に直したもの) の、余白でないフレームの平均。
    pub tla: Option<Decoded>,
    /// 集計の結果を採ったか。採ったときの結果の確信度は、集計と貪欲な復号の大きい方。
    pub tla_used: bool,
    /// 確信度が低いときのビーム探索。試さなければ `None` (貪欲な復号が空白だけの行には試さない)。
    pub beam: Option<Decoded>,
    /// ビーム探索の文字列を採ったか。
    pub beam_used: bool,
    /// この出力の結果。
    pub result: Decoded,
    /// 結果を出した復号。
    pub decoder: Decoder,
}

/// 文字列と確信度。
#[derive(Clone, Debug, PartialEq, Default)]
#[non_exhaustive]
pub struct Decoded {
    /// 文字列。
    pub text: String,
    /// 確信度。
    pub confidence: f32,
}

impl Decoded {
    pub(crate) fn new(text: String, confidence: f32) -> Decoded {
        Decoded { text, confidence }
    }
}

/// 1 文字が占めるフレームの区間 `[start, end)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Span {
    /// 文字 (クラスの文字列の先頭の文字)。
    pub character: char,
    /// 最初のフレーム。
    pub start: usize,
    /// 最後のフレームの次。
    pub end: usize,
}

/// 結果を出した復号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Decoder {
    /// 出力が空 (フレームかクラスが 0)。
    None,
    /// 貪欲な復号。
    Greedy,
    /// フレームを通した集計。
    Tla,
    /// ビーム探索。
    Beam,
}

/// 複数の入力の票。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Vote {
    /// 選んだ文字列。
    pub winner: String,
    /// その文字列の票の数。
    pub votes: usize,
    /// どの文字列も 2 票に届かず、元のグレーの入力の結果を採ったか。
    pub fallback_to_original: bool,
}

/// 単語の間の空白の復元。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Spaces {
    /// 復元を試したか (英数字が 2 字以上あるとき)。
    pub checked: bool,
    /// 文字の位置に使った入力の番号。
    pub variant: Option<usize>,
    /// 復元の前の文字列。
    pub before: String,
    /// 復元の後の文字列。
    pub after: String,
}

/// 小書きの仮名の補正。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SmallKana {
    /// 1 文字の行の、ページの高さに対する行の中心の位置。1 文字でなければ `None`。
    pub center: Option<f32>,
    /// 小書きに直したか。直すのは、行の検出が行を 1 つだけ見つけたページの、下寄りの 1 文字の行
    /// だけ。領域を渡して読んだ行は直さない。
    pub corrected: bool,
}
