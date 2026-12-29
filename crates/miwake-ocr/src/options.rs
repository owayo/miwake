//! 呼び出しごとの設定。

use miwake_core::{Error, Execution, Result};

const MAX_BEAM_WIDTH: usize = 100;

/// 認識の設定。
///
/// ```
/// use miwake_ocr::{Charset, Mode, Options};
///
/// let options = Options {
///     charset: Charset::Jis,
///     ..Options::default()
/// };
/// assert_eq!(options.mode, Mode::Auto);
/// ```
#[derive(Clone, Debug)]
pub struct Options {
    /// 読み方。既定は [`Mode::Auto`]。
    pub mode: Mode,
    /// 出力してよい文字。既定は [`Charset::Japanese`]。
    pub charset: Charset,
    /// 復号で選べる文字をさらに絞る。明示した場合は、空白の復元、小書きの仮名の補正、辞書の
    /// 置き換えも行わない (文字の幅はそろえる)。
    ///
    /// 指定から外した区切り (`,`、`.`、`:`、`/`、全角も含む) は飛ばす。数字だけを指定すると
    /// 「1,000」は「1000」、「2/2」は「22」になる。区切りを残すときは、その記号も指定する。
    /// ほかの字は、形の近い指定の字として読むことがある (数字だけを指定したときの「o」を「0」)。
    ///
    /// 見た目で見分けの付かない記号は、どの符号位置で指定しても同じ字として扱う (「・」と「·」、「〜」と
    /// 「～」、「−」と「-」、「µ」と「μ」)。読みは、指定とは別の符号位置で返ることがある。
    ///
    /// 選べるのは、指定した文字のうち `charset` にあるものだけ。[`Charset::Japanese`] が選ばない
    /// 旧字体は、ここに書いても選べない ([`Charset::Full`] と合わせる)。
    pub allowed_chars: Option<String>,
    /// ビーム探索の幅 (廃止予定)。0〜100。既定は 5。0 か 1 なら探索しない。
    ///
    /// 現行の配布モデルでは、幅を広げても読みはほとんど変わらず、探索に時間がかかる。
    /// [`Charset::Jis`] または [`Options::allowed_chars`] を指定したときは探索しない。
    pub beam_width: usize,
    /// ビーム探索のしきい値 (廃止予定)。有限の 0〜1。既定は 0.5。
    ///
    /// 貪欲な復号の確信度がこの値より低い行だけ、探索を試す。値を上げると探索する行が増えるが、
    /// 現行の配布モデルでは読みはほとんど変わらない。探索しない条件は [`Options::beam_width`] を参照。
    pub beam_threshold: f32,
    /// 本文の上（縦書きでは右）のルビの矩形を返すか。親が一意な独立ルビは常に本文から外す。
    /// 領域を渡して読むとき ([`Engine::recognize_lines`](crate::Engine::recognize_lines)) は使わない
    /// (ルビを分けない)。
    ///
    /// 古典的な検出 (射影と連結成分) では、行の全部の字にかかる小さい行は、行が短く、小さい行の
    /// インクが字の形にも見えないと、字の上 (縦書きは右) の部分 (「岩」の「山」、「草花」の艹) と
    /// 見分けられないので、ルビにせず、その行に入れる (ルビの矩形は返らない)。
    pub ruby_separation: bool,
    /// 中断の合図、期限、並列。
    ///
    /// 中断と期限は、入口、前処理の後、行ごとの認識の前、モデルの実行中、ビーム探索の
    /// 各フレーム、結果を返す前に確かめる。
    pub execution: Execution,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            mode: Mode::Auto,
            charset: Charset::default(),
            allowed_chars: None,
            beam_width: 5,
            beam_threshold: 0.5,
            ruby_separation: false,
            execution: Execution::default(),
        }
    }
}

impl Options {
    /// 値を確かめる。誤りは [`Error::InvalidArgument`]。
    pub(crate) fn validate(&self) -> Result<()> {
        if self.allowed_chars.as_deref() == Some("") {
            return Err(Error::invalid(
                "allowed_chars must contain at least one character",
            ));
        }
        if self.beam_width > MAX_BEAM_WIDTH {
            return Err(Error::invalid(format!(
                "beam_width must be in 0..={MAX_BEAM_WIDTH} (got {})",
                self.beam_width
            )));
        }
        if !(self.beam_threshold.is_finite() && (0.0..=1.0).contains(&self.beam_threshold)) {
            return Err(Error::invalid(format!(
                "beam_threshold must be a finite value in 0..=1 (got {})",
                self.beam_threshold
            )));
        }
        Ok(())
    }
}

/// 読み方。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mode {
    /// 行のグレーの画像を 1 度読む。
    #[default]
    Auto,
    /// 非推奨。将来の版で廃止する予定。代わりに [`Mode::Auto`] を使う。
    ///
    /// 行を、元のグレー・画を太らせたもの・細らせたものの 3 通りで読み、2 つ以上が一致した文字列を
    /// 採る (確信度は一致したものの中で最大)。3 つとも違えば元のグレーの結果を採る。
    ///
    /// 画を太らせた画像と細らせた画像で同じ読み誤りがあると、元の画像で正しく読めても誤った結果を採る。
    /// 実画面 23 枚の 605 行では、[`Mode::Auto`] の約 4 倍の時間がかかり、誤った字が 33 字から 40 字に増えた。
    Accurate,
}

impl Mode {
    /// 名前。
    pub const fn name(self) -> &'static str {
        match self {
            Mode::Auto => "auto",
            Mode::Accurate => "accurate",
        }
    }

    /// 名前から作る (大文字小文字と前後の空白は無視する)。
    pub fn parse(name: &str) -> Result<Mode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Mode::Auto),
            "accurate" => Ok(Mode::Accurate),
            _ => Err(Error::invalid(format!(
                "unknown mode {name:?} (expected auto or accurate)"
            ))),
        }
    }
}

/// 出力してよい文字。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Charset {
    /// 日本語の漢字 (JIS X 0213 と Windows の拡張)、仮名、英数字、記号、空白。
    ///
    /// ギリシャ文字は、単位や記号に使い、英字と見分けの付くもの (α β γ δ θ λ μ π σ φ ω Γ Δ Θ Λ Π Σ Φ Ω)
    /// だけを選べる。
    ///
    /// 常用漢字表が新字体に添えている旧字体の一部 (「戰」「步」「學」など 95 字) は選ばない。小さい
    /// 字の「戦」を「戰」と読まないようにするため。選ばないのは、新字体の画像と取り違えやすい旧字体と、
    /// 外しても新字体として読める旧字体で、表は `crates/miwake-ocr/src/ja_old_forms.txt` にある。
    /// 新字体と形が大きく違う旧字体 (「龍」「澤」「國」など) は選べる。
    ///
    /// 選ばない旧字体で書かれた字は、新字体として読めることが多いが、別の字になったり、欠けたり
    /// することがある。旧字体も選べるようにするには [`Charset::Full`] を使う。
    #[default]
    Japanese,
    /// モデルのすべてのクラス。[`Charset::Japanese`] が選ばない旧字体も選べる。
    Full,
    /// JIS の漢字 (第 1〜第 4 水準)、常用漢字、仮名、全角と半角の英数字・記号だけ。ほかのクラスは
    /// 復号で選ばない。空白も選ばない。
    Jis,
}

impl Charset {
    /// 名前。
    pub const fn name(self) -> &'static str {
        match self {
            Charset::Japanese => "ja",
            Charset::Full => "full",
            Charset::Jis => "jis",
        }
    }

    /// 名前から作る (大文字小文字と前後の空白は無視する)。
    pub fn parse(name: &str) -> Result<Charset> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ja" => Ok(Charset::Japanese),
            "full" => Ok(Charset::Full),
            "jis" => Ok(Charset::Jis),
            _ => Err(Error::invalid(format!(
                "unknown charset {name:?} (expected ja, full or jis)"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use miwake_core::ErrorKind;

    use super::*;

    #[test]
    fn the_beam_width_is_limited_even_when_search_is_disabled() {
        let defaults = Options::default();
        assert_eq!((defaults.beam_width, defaults.beam_threshold), (5, 0.5));
        for beam_width in [0, 1, 100] {
            let options = Options {
                beam_width,
                ..Options::default()
            };
            assert!(options.validate().is_ok());
        }
        for beam_width in [101, usize::MAX] {
            let options = Options {
                beam_width,
                beam_threshold: 0.0,
                ..Options::default()
            };
            assert_eq!(
                options.validate().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        }
    }

    #[test]
    fn the_beam_threshold_must_be_a_finite_probability() {
        assert!(Options::default().validate().is_ok());
        for bad in [-0.1, 1.5, f32::NAN, f32::INFINITY] {
            let options = Options {
                beam_threshold: bad,
                ..Options::default()
            };
            assert_eq!(
                options.validate().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        }
        for good in [0.0, 1.0] {
            let options = Options {
                beam_threshold: good,
                ..Options::default()
            };
            assert!(options.validate().is_ok());
        }
    }

    #[test]
    fn names_round_trip() {
        for mode in [Mode::Auto, Mode::Accurate] {
            assert_eq!(Mode::parse(mode.name()).unwrap(), mode);
        }
        for charset in [Charset::Japanese, Charset::Full, Charset::Jis] {
            assert_eq!(
                Charset::parse(&charset.name().to_uppercase()).unwrap(),
                charset
            );
        }
        assert!(Mode::parse("fast").is_err());
        assert!(Charset::parse("ascii").is_err());
    }
}
