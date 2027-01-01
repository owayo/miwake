//! 認識の入口。

use std::borrow::Cow;
use std::fmt;
use std::iter::Peekable;
use std::path::{Path, PathBuf};

use miwake_core::{Error, Execution, Image, Rect, Result, parallel};
use miwake_nn::{
    ColorConversion, InputSpec, Model, OutputValues, Resize, RunOptions, Tensor, Workspace,
};

use crate::binarize::{Ink, binarize_page, normalize_polarity};
use crate::classes::Classes;
use crate::decode::{self, DecodeOptions, ListedFrom};
use crate::diagnostics::{
    Binarization, DecodeTrace, Decoded, EndBar, EndGlyph, EndMark, Extension, Inversion,
    LineMethod, LineTrace, Preparation, PreparedLine, SmallKana, Spaces, Unextended, Vote,
};
use crate::dictionary::Dictionary;
use crate::gray::to_gray;
use crate::input::{line_input, trim_row_margins};
use crate::kana;
use crate::layout::{self, Bar, Bars, Candidate, Lines, Target};
use crate::long_line;
use crate::model_path::{DEFAULT_DETECTOR_FILE, DEFAULT_MODEL_FILE, DEFAULT_SET_FILE, DefaultSet};
use crate::morph::{thicken, thin};
use crate::options::{Charset, Mode, Options};
use crate::plane::Plane;
use crate::result::{Detection, Direction, LineRegion, OcrResult, TextLine};
use crate::spacing;
use crate::workspaces::Workspaces;

/// 幅によらず同時に認識する行の数。行の入力とモデルの実行が使うメモリ (行の幅に比例し、長い行で
/// 数十 MB) を抱える数を抑える。短い行は、幅の合計が決まった量に収まる間、これより多く同時に
/// 読む ([`LineGate`])。
const LINES_IN_FLIGHT: usize = 4;

/// 行の検出に使うモデルの選び方。
///
/// ページの行を見つける方法は 2 つある。学習した検出 (DB の検出モデル) と、古典的な検出 (射影と
/// 連結成分)。学習した検出を選んでも、小さい画像 (短い辺が 64 px 以下、または長い辺が 96 px 以下)
/// の行は古典的な検出で決め、字の有無と範囲だけを検出モデルで確かめる。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DetectorChoice {
    /// モデルのディレクトリの既定の組 ([`DEFAULT_SET_FILE`](crate::DEFAULT_SET_FILE)) に従う。
    /// 組の設定が無いディレクトリと、認識モデルを 1 つ指定して開くとき ([`Engine::open_with`]) は、
    /// 古典的な検出。
    #[default]
    Default,
    /// 古典的な検出。検出モデルは読み込まない。
    Classic,
    /// モデルのディレクトリ ([`Engine::open_with`] では、認識モデルと同じディレクトリ) に置かれた
    /// 検出モデル ([`DEFAULT_DETECTOR_FILE`](crate::DEFAULT_DETECTOR_FILE))。組の設定が無くても使う。
    Installed,
    /// 指定のファイル。
    File(PathBuf),
}

/// エンジンを開くときの設定。
///
/// ```
/// use miwake_ocr::{DetectorChoice, EngineOptions};
///
/// // 古典的な検出で読む
/// let classic = EngineOptions::new().detector(DetectorChoice::Classic);
/// // 既定の検出の入力を 1.5 倍にする
/// let larger = EngineOptions::new().detector_scale(1.5);
/// assert_eq!(larger.detector, DetectorChoice::Default);
/// # let _ = classic;
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct EngineOptions {
    /// 行の検出に使うモデル。既定は [`DetectorChoice::Default`]。
    pub detector: DetectorChoice,
    /// 検出の入力の倍率 (正の有限の数)。`None` なら、既定の組の検出にはその組の倍率、明示した
    /// 検出モデルには 1。`None` で倍率が 1 のときは、画面の一部ほどの大きさの画像 (1.5 倍にした各辺が検出モデルの
    /// 上限を超えず、32 の倍数に丸めた入力の画素数が 1,280 × 704 以下のもの) だけ 1.5 に上げる。検出モデルを使わない組み合わせで
    /// 指定すると [`Error::InvalidArgument`]。
    pub detector_scale: Option<f64>,
}

impl EngineOptions {
    /// 既定の設定。
    pub fn new() -> EngineOptions {
        EngineOptions::default()
    }

    /// 行の検出に使うモデルを選ぶ。
    pub fn detector(mut self, choice: DetectorChoice) -> EngineOptions {
        self.detector = choice;
        self
    }

    /// 検出の入力の倍率を指定する。
    pub fn detector_scale(mut self, scale: f64) -> EngineOptions {
        self.detector_scale = Some(scale);
        self
    }

    /// 引数の誤りに組の設定のパスを付けないよう、モデルを開く前に倍率を確かめる。
    fn check_scale(&self, with_detector: bool) -> Result<()> {
        let Some(scale) = self.detector_scale else {
            return Ok(());
        };
        crate::detector::check_scale(scale)?;
        if !with_detector {
            return Err(Error::invalid(
                "detector_scale needs a detector (classic line detection is selected)",
            ));
        }
        Ok(())
    }
}

/// 文字認識のエンジン。モデル、クラスの表、補正の辞書を持つ。
///
/// 読み込みは重い (モデルの重みを展開する) ので、1 つを作って使い回す。`&Engine` は複数のスレッド
/// から同時に使ってよい。
///
/// エンジンは、行を読むのに使った認識モデルの作業領域を、次の行のために持ち続ける (行ごとに領域を
/// 確保し直さない)。読み終えた後に抱える量は、合計で 40 MiB まで。それより大きい領域 (長い行を
/// 読むのに要ったもの) は、読み終えたときに手放す。検出モデルは、同じ入力寸法が続くときに
/// 作業領域を 1 つだけ、別に 64 MiB まで残す。結果は、前に何を読んだかによらない。
///
/// ```no_run
/// use miwake_ocr::{Engine, Options};
///
/// # fn main() -> miwake_core::Result<()> {
/// # let image: miwake_core::Image = unimplemented!();
/// let engine = Engine::load_default()?;
/// let result = engine.recognize(&image, &Options::default())?;
/// println!("{}", result.full_text());
/// # Ok(())
/// # }
/// ```
pub struct Engine {
    model: Model,
    spec: InputSpec,
    classes: Classes,
    dictionary: Option<Dictionary>,
    trim_line_margins: bool,
    detector: Option<crate::detector::Detector>,
    /// 認識モデルを読んだファイル。
    model_path: Option<PathBuf>,
    /// 認識モデルの作業領域の置き場 (行の間で使い回す)。
    workspaces: Workspaces,
}

impl Engine {
    /// 文字認識のモデル (`.mwk`) を 1 つ読み込む。行の検出は古典的な検出。
    ///
    /// 検出モデルは [`Engine::open_with`] か [`Engine::with_detector`] で付ける。モデルのディレクトリの
    /// 既定の組を使うなら [`Engine::open_dir`]。
    pub fn open(path: impl AsRef<Path>) -> Result<Engine> {
        Self::open_recognition(path.as_ref(), false)
    }

    fn open_recognition(path: &Path, default_model: bool) -> Result<Engine> {
        let mut engine = Model::open(path).and_then(Engine::new).map_err(|e| {
            let missing = matches!(&e, Error::Io(io) if io.kind() == std::io::ErrorKind::NotFound);
            let e = e.with_context(path.display().to_string());
            if default_model && missing {
                e.with_context(format!(
                    "default OCR model not found. Run `miwake models install` or `python -m miwake models install`, \
                     or set MIWAKE_MODEL_DIR to the directory containing {DEFAULT_MODEL_FILE}"
                ))
            } else {
                e
            }
        })?;
        engine.model_path = Some(path.to_owned());
        Ok(engine)
    }

    /// 文字認識のモデルを 1 つ読み込み、`options` の検出モデルを付ける。
    ///
    /// 既定の組は読まない。[`DetectorChoice::Default`] は古典的な検出、
    /// [`DetectorChoice::Installed`] は認識モデルと同じディレクトリの検出モデル。
    pub fn open_with(path: impl AsRef<Path>, options: &EngineOptions) -> Result<Engine> {
        let path = path.as_ref();
        let detector = match &options.detector {
            DetectorChoice::Default | DetectorChoice::Classic => None,
            DetectorChoice::Installed => Some(
                path.parent()
                    .unwrap_or(Path::new(""))
                    .join(DEFAULT_DETECTOR_FILE),
            ),
            DetectorChoice::File(file) => Some(file.clone()),
        };
        options.check_scale(detector.is_some())?;
        let engine = Engine::open(path)?;
        match detector {
            Some(file) => {
                let mut engine =
                    engine.with_detector(file, options.detector_scale.unwrap_or(1.0))?;
                let enlarges = options.detector_scale.is_none();
                engine.detector = engine.detector.map(|d| d.enlarging(enlarges));
                Ok(engine)
            }
            None => Ok(engine),
        }
    }

    /// 指定したディレクトリの既定の組を読む。
    ///
    /// ディレクトリに組の設定 ([`DEFAULT_SET_FILE`](crate::DEFAULT_SET_FILE)) があれば、その認識
    /// モデル・検出モデル・検出の倍率で開く。設定が無ければ、`miwake-ocr-ja.mwk` を使い、
    /// 射影と連結成分で行を検出する。
    ///
    /// 設定が読めない、設定の指すモデルが無い・壊れているときはエラー (ほかの組には切り替えない)。
    pub fn open_dir(directory: impl AsRef<Path>) -> Result<Engine> {
        Engine::open_dir_with(directory, &EngineOptions::default())
    }

    /// 指定したディレクトリから、`options` の選び方で開く。
    ///
    /// 認識モデルは [`Engine::open_dir`] と同じ (組があれば組のもの)。検出モデルは `options` で選ぶ。
    /// 組の検出を使わない選び方 ([`DetectorChoice::Classic`] など) では、組の検出モデルは読み込まない。
    pub fn open_dir_with(directory: impl AsRef<Path>, options: &EngineOptions) -> Result<Engine> {
        Self::open_directory(directory.as_ref(), options, false)
    }

    fn open_directory(
        directory: &Path,
        options: &EngineOptions,
        default_dir: bool,
    ) -> Result<Engine> {
        let set = DefaultSet::read(directory)?;
        // 組が選んだモデルの誤りには、設定の場所も添える
        let named_by_set =
            |e: Error| e.with_context(directory.join(DEFAULT_SET_FILE).display().to_string());
        let scale = |default: f64| options.detector_scale.unwrap_or(default);
        // 検出モデル、倍率、組が選んだものかどうか
        let detector = match (
            &options.detector,
            set.as_ref().and_then(|s| s.detector.as_ref()),
        ) {
            (DetectorChoice::Default, Some((file, factor))) => {
                Some((directory.join(file), scale(*factor), true))
            }
            (DetectorChoice::Default, None) | (DetectorChoice::Classic, _) => None,
            (DetectorChoice::Installed, _) => {
                Some((directory.join(DEFAULT_DETECTOR_FILE), scale(1.0), false))
            }
            (DetectorChoice::File(file), _) => Some((file.clone(), scale(1.0), false)),
        };
        options.check_scale(detector.is_some())?;
        let open_recognition = || match &set {
            Some(set) => Engine::open(directory.join(&set.recognition)).map_err(named_by_set),
            None => Engine::open_recognition(&directory.join(DEFAULT_MODEL_FILE), default_dir),
        };
        let Some((file, factor, from_set)) = detector else {
            return open_recognition();
        };
        let open_detector = || {
            let result = crate::detector::Detector::open(&file, factor)
                .map(|detector| detector.enlarging(options.detector_scale.is_none()));
            if from_set {
                result.map_err(named_by_set)
            } else {
                result
            }
        };
        std::thread::scope(|scope| {
            // 両方に誤りがあれば、読み終わった順によらず認識モデルの誤りを返す。
            // スレッドを作れない環境では、これまでどおり順に開く。
            let worker = std::thread::Builder::new().spawn_scoped(scope, open_detector);
            let mut engine = open_recognition()?;
            engine.detector = Some(match worker {
                Ok(handle) => handle
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e))?,
                Err(_) => open_detector()?,
            });
            Ok(engine)
        })
    }

    /// `MIWAKE_MODEL_DIR`、または OS のユーザーデータディレクトリから、既定の組を読む
    /// ([`Engine::open_dir`] と同じ決まり)。
    pub fn load_default() -> Result<Engine> {
        Engine::load_default_with(&EngineOptions::default())
    }

    /// 既定のディレクトリから、`options` の選び方で開く ([`Engine::open_dir_with`] と同じ決まり)。
    pub fn load_default_with(options: &EngineOptions) -> Result<Engine> {
        let directory = crate::model_path::default_model_dir()?;
        Self::open_directory(&directory, options, true)
    }

    /// 読み込んだモデルから作る。
    ///
    /// 文字認識のモデルで、入力の色の変換が `gray_bt601_q8`、縮尺が `bilinear_asymmetric`、
    /// 出力が確率のものを受け付ける。ほかは [`Error::UnsupportedFormat`]。
    pub fn new(model: Model) -> Result<Engine> {
        let recognition = model
            .meta()
            .recognition()
            .ok_or_else(|| Error::unsupported("the model is not a text recognition model"))?;
        let spec = recognition.input.clone();
        if !matches!(spec.color, ColorConversion::GrayBt601Q8) {
            return Err(Error::unsupported(format!(
                "the input color conversion {:?} is not supported",
                spec.color
            )));
        }
        if !matches!(spec.resize, Resize::BilinearAsymmetric) {
            return Err(Error::unsupported(format!(
                "the input resize rule {:?} is not supported",
                spec.resize
            )));
        }
        let values = recognition.output.values;
        if values != OutputValues::Probabilities {
            return Err(Error::unsupported(format!(
                "outputs of {} are not supported (expected probabilities)",
                values.name()
            )));
        }
        if spec.channels == 0 || spec.height == 0 {
            return Err(Error::unsupported(format!(
                "an input of {} channels and height {} is not supported",
                spec.channels, spec.height
            )));
        }
        let classes = Classes::new(&recognition.classes);
        Ok(Engine {
            model,
            spec,
            classes,
            dictionary: None,
            trim_line_margins: false,
            detector: None,
            model_path: None,
            workspaces: Workspaces::default(),
        })
    }

    /// ページに使う行検出モデルと入力倍率を指定する。すでに付いている検出モデルは置き換える。倍率は、
    /// 画像の大きさによらず `scale` のまま使う。
    pub fn with_detector(mut self, path: impl AsRef<Path>, scale: f64) -> Result<Self> {
        self.detector = Some(crate::detector::Detector::open(path.as_ref(), scale)?);
        Ok(self)
    }

    /// 認識モデルを読んだファイル。読み込んだモデルから作ったエンジン ([`Engine::new`]) では `None`。
    pub fn model_path(&self) -> Option<&Path> {
        self.model_path.as_deref()
    }

    /// 検出モデルのファイルと、検出の入力の倍率。古典的な検出で読むエンジンでは `None`。
    ///
    /// 倍率は指定した値 (既定の組の値か、明示した値)。画像ごとに、検出モデルの入力の上限に収まるように
    /// 小さくなることと、指定が無ければ 1.5 倍になることがある ([`EngineOptions::detector_scale`])。実際に
    /// 使った倍率は [`OcrResult::effective_detector_scale`]。
    pub fn detector(&self) -> Option<(&Path, f64)> {
        self.detector.as_ref().map(|d| (d.path(), d.scale()))
    }

    /// 検出モデル。
    pub fn detector_model(&self) -> Option<&Model> {
        self.detector.as_ref().map(crate::detector::Detector::model)
    }

    /// 補正の辞書を付ける。認識した行の文字列を辞書で置き換える。
    ///
    /// 辞書は、文字の幅をそろえる前の文字列に当てる。辞書の誤読の側は、幅をそろえる前の認識した
    /// 文字列に当たり、置き換えた後の文字列も幅をそろえる。[`Options::allowed_chars`] を指定した
    /// 呼び出しでは、辞書を使わない。
    pub fn with_dictionary(mut self, dictionary: Dictionary) -> Engine {
        self.dictionary = Some(dictionary);
        self
    }

    /// 横書きの指定領域に広い上下の余白があるとき、余白を少し詰めて読む。既定は無効。
    ///
    /// 余白が広く、モデルの入力に合わせて縮小すると字が小さくなりすぎる場合に使う。
    /// [`Engine::recognize_line`]、[`Engine::recognize_lines`] と [`Engine::prepare_lines`] の
    /// モデル入力だけを調整する。結果の矩形、縦書きの列、自動検出した行は変えない。
    pub fn with_trimmed_line_margins(mut self) -> Engine {
        self.trim_line_margins = true;
        self
    }

    /// モデル。
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// 補正の辞書。
    pub fn dictionary(&self) -> Option<&Dictionary> {
        self.dictionary.as_ref()
    }

    /// 画像の文字を読む。
    ///
    /// 画像はどの形式でもよい (グレーにし、透明な部分は白い背景に合成して読む)。切り出したビューを渡せば、
    /// その範囲だけを読み、矩形はビューの左上を原点にする。文字が見つからなければ行は空。
    ///
    /// 検出した枠から何も読めなかったとき (文字列が空か、空白だけ) は、その行を返さない。結果の行は、
    /// どれも文字を持つ。アイコンや枠線に出た検出の枠は、読めなければ結果に残らない。
    ///
    /// 学習した検出が、縦書きの列の行末の句読点に、列とは別の枠を出したときは、枠の中が句読点だけ
    /// なら、列を句読点まで延ばして読み、読みで確かめて、句読点の枠の行を返さないことがある
    /// ([`EndMark`])。横書きの行の端の横棒 (「一」「ー」) に、行とは別の枠を出したときも、行を棒まで
    /// 延ばして読み、読みで確かめて、棒の枠の行を返さないことがある ([`EndBar`])。そのとき、行の
    /// 数は、同じ画像と設定の [`Engine::prepare`] の行の数より少ない (行の対応は
    /// [`Engine::result_lines`])。
    ///
    /// 設定の誤りは [`Error::InvalidArgument`]。中断と期限は、入口、前処理の後、行ごとの認識の前、
    /// モデルの実行中、ビーム探索の各フレーム、結果を返す前に確かめる。中断か期限切れなら
    /// [`Error::Cancelled`] か [`Error::TimeLimit`] を返す (途中までの結果は返さない)。
    pub fn recognize(&self, image: &Image, options: &Options) -> Result<OcrResult> {
        self.read(image, LineSource::Detect(self.detector.as_ref()), options)
    }

    /// `roi` と画像が重なる範囲だけで行を検出して読む。重なりが空なら [`Error::InvalidArgument`]。
    ///
    /// 検出方式と倍率は、その範囲を切り出して [`Engine::recognize`] に渡したときと同じ。
    /// 結果の幅・高さと、行とルビの矩形は、切り出す前の `image` を基準にする。
    pub fn recognize_in(&self, image: &Image, roi: Rect, options: &Options) -> Result<OcrResult> {
        let area = image
            .bounds()
            .intersection(&roi)
            .ok_or_else(|| Error::invalid(format!("roi {roi} has no pixels inside the image")))?;
        let mut page = self.recognize(&image.crop(area)?, options)?;
        page.width = image.width();
        page.height = image.height();
        for line in &mut page.lines {
            for rect in std::iter::once(&mut line.bbox).chain(&mut line.ruby) {
                rect.x += area.x;
                rect.y += area.y;
            }
        }
        options.execution.check()?;
        Ok(page)
    }

    /// 渡した領域を、行の検出をせずに読む。1 つの領域を 1 行として読む。
    ///
    /// 行の位置を呼ぶ側が知っているとき (字幕の領域、UI のラベル、ほかの検出の結果) に使う。結果の
    /// `lines[i]` は `regions[i]` を読んだもので、矩形と書字方向は渡したまま。何も読めなかった領域
    /// (読みが空か、空白だけ) の行は文字列が空になる。領域は重なっていてもよい。`regions` が空なら
    /// 行も空。
    ///
    /// 行の入力の作り方 (グレー、暗い背景の反転、切り出し、縦書きの行の字形と余白、縮尺、読み方ごとの
    /// 入力)、推論、復号、空白の復元、辞書、文字の幅は [`Engine::recognize`] と同じで、設定も同じに
    /// 効く。その行の矩形と書字方向を渡せば、同じ入力を読む。違いは次のとおり。
    ///
    /// - 既定では矩形をそのまま切り出す。[`Engine::with_trimmed_line_margins`] を指定したときは
    ///   横書きの行の広い余白を詰めることがある。縦書きの行は、検出した行と同じく、
    ///   句読点とかっこを認識用の字形に直し、列の左右に地の色の余白を足す (矩形の外の画素は
    ///   写さない)。横書きの行には、余白を足さない (検出した行の矩形は、検出のときに含めた
    ///   余白を含むので、その矩形を渡せば、同じ範囲を読む。字が並ぶ行では、字のインクぎりぎりの
    ///   矩形は、小さい字を読み違えやすい)。
    /// - ルビは分けない ([`Options::ruby_separation`] は使わず、[`TextLine::ruby`] は空)。
    /// - 領域の位置から 1 字の仮名を小書きに直すことはない。横書きの行の中で、両隣より下に
    ///   離れた字は、両隣にそろえた入力でも読むことがある。小書き仮名が 1 字だけ増えた場合に
    ///   その読みを採る ([`Extension`])。[`Options::allowed_chars`] を指定したときは行わない。
    /// - 色面から取り出したラベルの行 ([`LineMethod::ColorPanels`](crate::diagnostics::LineMethod))
    ///   と、明暗をそろえた面のある縦書きのページの列は、検出時に作り直したグレーから読むので、
    ///   矩形を渡したときと入力が異なることがある。
    ///
    /// 空の矩形と、画像の外に出る矩形は [`Error::InvalidArgument`] (何番目の領域かを添える)。
    /// 中断と期限は [`Engine::recognize`] と同じ所で確かめる。
    pub fn recognize_lines(
        &self,
        image: &Image,
        regions: &[LineRegion],
        options: &Options,
    ) -> Result<OcrResult> {
        self.read(image, LineSource::Given(regions), options)
    }

    /// 画像の全体を 1 行として読む ([`Engine::recognize_lines`] に、画像の全体を 1 つの領域として
    /// 渡すのと同じ)。行の矩形は画像の全体。何も読めなければ文字列が空の行。
    ///
    /// 1 行だけを切り出した画像を読むときに使う。[`Engine::recognize`] は切り出しの中でも行を探し、
    /// 縁の枠線や隣の行の端を行として読むことがある。
    pub fn recognize_line(
        &self,
        image: &Image,
        direction: Direction,
        options: &Options,
    ) -> Result<TextLine> {
        let whole = LineRegion::new(image.bounds()).direction(direction);
        let mut result = self.recognize_lines(image, &[whole], options)?;
        result
            .lines
            .pop()
            .ok_or_else(|| Error::internal("a region has no line"))
    }

    /// 行を決めて読む。[`Engine::recognize`] と [`Engine::recognize_lines`] の本体。
    ///
    /// 全体を 1 度だけプールに渡す。順番を待つ間も中断と期限を確かめる ([`parallel::install_checked`])。
    fn read(&self, image: &Image, source: LineSource<'_>, options: &Options) -> Result<OcrResult> {
        options.validate()?;
        source.check(image)?;
        let execution = &options.execution;
        parallel::install_checked(execution.parallelism, execution, || {
            self.read_page(image, source, options)
        })?
    }

    fn read_page(
        &self,
        image: &Image,
        source: LineSource<'_>,
        options: &Options,
    ) -> Result<OcrResult> {
        let execution = &options.execution;
        // 行が無いときも、結果を返す前に中断と期限を確かめる。
        let finish = |detection, effective_detector_scale, lines| {
            execution.check()?;
            Ok(OcrResult {
                width: image.width(),
                height: image.height(),
                detection,
                effective_detector_scale,
                lines,
            })
        };
        if matches!(source, LineSource::Given([])) {
            return finish(Detection::Given, None, Vec::new());
        }
        execution.check()?;
        let mut end_marks = Vec::new();
        let mut end_bars = Vec::new();
        let mut end_glyphs = Vec::new();
        let (gray, candidates, method, effective_detector_scale) = match source {
            // 指定された横書きの行はグレーから直接読む。射影は診断用で、
            // 二値画像から句読点の位置を直すのは縦書きの列だけ。
            LineSource::Given(regions)
                if regions.iter().all(|r| r.direction == Direction::Horizontal) =>
            {
                let mut gray = to_gray(image);
                normalize_polarity(&mut gray);
                (
                    gray,
                    layout::given_candidates(regions),
                    Detection::Given,
                    None,
                )
            }
            _ => {
                let mut page = analyze(image, options, source, false)?;
                self.settle_doubts(&mut page, options)?;
                end_marks = page.lines.end_marks;
                end_bars = page.lines.end_bars;
                end_glyphs = page.lines.end_glyphs;
                (
                    page.gray,
                    page.lines.candidates,
                    page.method,
                    page.effective_detector_scale,
                )
            }
        };
        if candidates.is_empty() {
            return finish(method, effective_detector_scale, Vec::new());
        }
        execution.check()?;
        let variants = page_variants(gray, options.mode, &candidates);
        let mask = self.decode_mask(options);
        let kana_page = kana::Page {
            width: image.width(),
            height: image.height(),
            lines: source.detected_lines(candidates.len()),
        };
        // 短い行を並べて読むときの行の数は、スレッドの数まで
        let most = parallel::thread_count_hint(execution.parallelism);
        // 行の入力とモデルの出力を抱える数を抑えながら、行を、入力を作るところから読む。行を 1 つ
        // 読み終えるたびに、次に読める行を始める ([`LineGate`])
        let gate = LineGate::new(self, candidates, most);
        // 行末の句読点の行と列の組か、横棒の枠の行か、横棒の隣の字の枠の行と、延ばした行の組が
        // あるページだけ、全部の行を読んだ後に組を決めるので、行の記録を残す。ほかのページは、
        // 行の結果だけを残す
        let keep_traces = !end_marks.is_empty() || !end_bars.is_empty() || !end_glyphs.is_empty();
        let read = parallel::try_map_gated(execution.parallelism, gate, |candidate| {
            execution.check()?;
            let line = self.prepare_line(&variants, candidate, options, source)?;
            let trace = self.read_line(&line, kana_page, options, mask.as_deref(), false)?;
            Ok(if keep_traces {
                Read::Trace(Box::new(trace))
            } else {
                Read::Line(trace.line)
            })
        })?;
        let mut lines = Vec::with_capacity(read.len());
        let mut traces = Vec::new();
        for line in read {
            match line {
                Read::Line(line) => lines.push(line),
                Read::Trace(trace) => traces.push(*trace),
            }
        }
        if keep_traces {
            let mut settled = settle_marks(&traces, &end_marks, |pair, column| {
                let gray = &variants[0];
                self.confirm_full_stop(
                    pair.ink,
                    column,
                    gray.bounds(),
                    |x, y| gray.at(x as usize, y as usize),
                    options,
                )
            })?;
            settle_bars(&mut settled, &traces, &end_bars);
            settle_glyphs(&mut settled, &traces, &end_glyphs);
            lines = settled.into_iter().flatten().collect();
        }
        // 行を検出して読むときは、何も読めなかった枠の行を返さない (渡した領域は、領域ごとに返す)
        if matches!(source, LineSource::Detect(_)) {
            lines.retain(|line| !is_blank(&line.text));
        }
        finish(method, effective_detector_scale, lines)
    }

    /// 前処理とレイアウトの記録と、行ごとのモデルの入力を返す (診断と学習のため)。
    ///
    /// 入力は [`Engine::recognize`] が同じ画像と設定で作るものと同じ。行の認識は
    /// [`Engine::trace_line`] で行う。色面から取り出したラベルの元の帯は、
    /// `layout.panel_refinement.origins` の由来ごとに、元の行は `before`、見出しを読み直した面は `light_panels` を参照する。
    /// `layout.trimmed` は色面の分割前の、`after_tiny_mark` の各要素に対応する。
    ///
    /// 行 (`lines`) は、読みで確かめる前の候補。行末の句読点だけを囲む枠の行は、その句読点まで
    /// 延ばした列と組にして残す (`end_marks`。[`EndMark`])。横棒だけを囲む枠の行も、その棒まで
    /// 延ばした横書きの行と組にして残す (`end_bars`。[`EndBar`])。横棒の隣の字 1 つを囲む枠の行も、
    /// 同じ (`end_glyphs`。[`EndGlyph`])。[`Engine::recognize`] は、読みで
    /// 確かめてその行を外すことがあり、何も読めなかった行も返さないので、`recognize` の行の数は、
    /// `lines` の数より少なくなりうる。行の対応は [`Engine::result_lines`] で決める。
    pub fn prepare(&self, image: &Image, options: &Options) -> Result<Preparation> {
        self.record(image, LineSource::Detect(self.detector.as_ref()), options)
    }

    /// 渡した領域の、前処理の記録と行ごとのモデルの入力を返す (診断と学習のため)。
    ///
    /// 入力は [`Engine::recognize_lines`] が同じ画像・領域・設定で作るものと同じ。`lines[i]` は
    /// `regions[i]` の入力。`layout.method` は [`LineMethod::Given`](crate::diagnostics::LineMethod)、
    /// `layout.lines` は渡した矩形で、検出の各段の記録と `detection` は空。書字方向の射影の値は
    /// 測るが、採った向きは領域の向きから決まる。行の認識は [`Engine::trace_line`] で行う。
    pub fn prepare_lines(
        &self,
        image: &Image,
        regions: &[LineRegion],
        options: &Options,
    ) -> Result<Preparation> {
        self.record(image, LineSource::Given(regions), options)
    }

    /// 行を決めて、前処理の記録と行の入力を作る。[`Engine::prepare`] と [`Engine::prepare_lines`] の
    /// 本体。
    fn record(
        &self,
        image: &Image,
        source: LineSource<'_>,
        options: &Options,
    ) -> Result<Preparation> {
        options.validate()?;
        source.check(image)?;
        let execution = &options.execution;
        execution.check()?;
        let mut page = analyze(image, options, source, true)?;
        self.settle_doubts(&mut page, options)?;
        execution.check()?;
        let gray = page
            .original
            .as_ref()
            .expect("the original gray is kept when recording")
            .to_image()?;
        let inverted_gray = if page.inversion.inverted {
            Some(page.gray.to_image()?)
        } else {
            None
        };
        let binary = page.binary.to_image()?;
        let variants = page_variants(page.gray, options.mode, &page.lines.candidates);
        let lines = page
            .lines
            .candidates
            .into_iter()
            .map(|candidate| {
                execution.check()?;
                self.prepare_line(&variants, candidate, options, source)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Preparation {
            width: page.width,
            height: page.height,
            gray,
            inversion: page.inversion,
            inverted_gray,
            binarization: page.binarization,
            binary,
            detection: page.detection,
            orientation: page.lines.orientation,
            layout: page.lines.layout,
            lines,
            end_marks: page.lines.end_marks,
            end_bars: page.lines.end_bars,
            end_glyphs: page.lines.end_glyphs,
        })
    }

    /// [`Engine::prepare`] か [`Engine::prepare_lines`] の `index` 番目の行を認識し、途中の値を返す
    /// (診断のため)。
    ///
    /// 結果の行は、同じ画像と設定の [`Engine::recognize`] の行と同じ (領域を渡した記録では、
    /// [`Engine::recognize_lines`] の行と同じ)。ただし、`recognize` は、
    /// 何も読めなかった行 (文字列が空) を結果に入れない。また、行末の句読点の行と列の組
    /// ([`Preparation::end_marks`]) の行と、横棒の枠の行と延ばした行の組
    /// ([`Preparation::end_bars`]) の行と、横棒の隣の字の枠の行と延ばした行の組
    /// ([`Preparation::end_glyphs`]) の行は、ページの単位で決まる。句読点の行、棒の枠の行、字の枠の
    /// 行の記録は、
    /// その枠を単独で読んだもの (延ばした側は読み直さない)。延ばした列と行の記録は、延ばした枠と
    /// 延ばす前の枠を読んで延長を確かめたもの ([`LineTrace::extension`])。`index` は [`Preparation::lines`] の添字で、
    /// `recognize` の行の添字とは限らない。`recognize` の行にするには、全部の行の記録を
    /// [`Engine::result_lines`] に渡す。
    ///
    /// `index` が範囲外なら [`Error::InvalidArgument`]。
    pub fn trace_line(
        &self,
        preparation: &Preparation,
        index: usize,
        options: &Options,
    ) -> Result<LineTrace> {
        options.validate()?;
        options.execution.check()?;
        let line = preparation.lines.get(index).ok_or_else(|| {
            Error::invalid(format!(
                "line {index} is out of range (the preparation has {} lines)",
                preparation.lines.len()
            ))
        })?;
        let mask = self.decode_mask(options);
        let given = preparation.layout.method == LineMethod::Given;
        let kana_page = kana::Page {
            width: preparation.width,
            height: preparation.height,
            lines: (!given).then_some(preparation.lines.len()),
        };
        let mut trace = self.read_line(line, kana_page, options, mask.as_deref(), true)?;
        if preparation
            .end_marks
            .iter()
            .any(|p| p.column == index && p.reading == Some('｡'))
        {
            trace.ring_options = Some(Box::new(options.clone()));
        }
        Ok(trace)
    }

    /// [`Engine::prepare`] の記録 `preparation` と、その全部の行を [`Engine::trace_line`] で読んだ
    /// 記録 `traces` (行の順) から、[`Engine::recognize`] が返す行を決める (診断のため)。
    ///
    /// 結果の `i` 番目は、`preparation.lines[i]` の行の結果。行末の句読点だけを囲む枠の行を、読みで
    /// 確かめて外したときは `None` で、その組の列は延ばした枠の行 (`traces[i].line`)。外さなかった
    /// 組の列は、延ばす前の枠の行 ([`Extension::unextended`])、句読点の行は `traces[i].line` (決まりは
    /// [`EndMark`])。横棒だけを囲む枠の行を外したときも `None` で、その組の行は `traces[i].line`
    /// (延長を採った行は、延ばした枠の行。延ばす前の枠が切っていた棒を、その読みが横棒の字として
    /// 読んでいた行は、延ばす前の枠の行)。延ばした行が延長を採ったのに、棒の枠の読みが 2 字以上の
    /// ときは、延ばす前の枠の行 (決まりは [`EndBar`])。横棒の隣の字の枠の行を外したときも `None`
    /// で、その組の行は `traces[i].line` (延ばした枠の行)。延長を採ったのに、字の枠の読みが 2 字
    /// 以上か、記号のときは、延ばす前の枠の行 (決まりは [`EndGlyph`])。組に入らない行は `traces[i].line`。何も読めなかった行 (文字列が空か、
    /// 空白だけ) も `None`。`None` を除いて順に並べると、同じ画像と設定の [`Engine::recognize`] の
    /// 行と同じ。
    /// 領域を渡した記録 ([`Engine::prepare_lines`]) には組が無く、何も読めなかった領域の行も
    /// 返すので、どの行も `traces[i].line`。
    ///
    /// `traces` の数が `preparation.lines` の数と違えば [`Error::InvalidArgument`]。
    /// 輪の単独の読みと列の読みが違うときの再認識にも、列を読んだときの設定・中断・期限が効く。
    pub fn result_lines(
        &self,
        preparation: &Preparation,
        traces: &[LineTrace],
    ) -> Result<Vec<Option<TextLine>>> {
        if traces.len() != preparation.lines.len() {
            return Err(Error::invalid(format!(
                "{} traces were given for {} lines",
                traces.len(),
                preparation.lines.len()
            )));
        }
        let mut lines = settle_marks(traces, &preparation.end_marks, |pair, column| {
            let Some(options) = traces[pair.column].ring_options.as_deref() else {
                return Ok(false);
            };
            let gray = preparation
                .inverted_gray
                .as_ref()
                .unwrap_or(&preparation.gray);
            self.confirm_full_stop(
                pair.ink,
                column,
                gray.bounds(),
                |x, y| gray.row(y)[x as usize],
                options,
            )
        })?;
        settle_bars(&mut lines, traces, &preparation.end_bars);
        settle_glyphs(&mut lines, traces, &preparation.end_glyphs);
        // 検出した行は、何も読めなければ結果に入らない ([`Engine::recognize`] と同じ)
        if preparation.layout.method != LineMethod::Given {
            for line in &mut lines {
                if line.as_ref().is_some_and(|line| is_blank(&line.text)) {
                    *line = None;
                }
            }
        }
        Ok(lines)
    }

    /// 輪だけを列幅の升目に置き、横書き・縦書きのいずれで読んでも句点になるかを確かめる。
    /// 単独枠が度記号や英数字にも読める場合に、列の文脈を与えずに得る読み。
    fn confirm_full_stop(
        &self,
        ink: Rect,
        column: Rect,
        bounds: Rect,
        at: impl Fn(u32, u32) -> u8,
        options: &Options,
    ) -> Result<bool> {
        if options.allowed_chars.is_some() || !bounds.contains(&ink) || !bounds.contains(&column) {
            return Ok(false);
        }
        let size = column.width;
        let bottom = ink.bottom() + (u64::from(size) + 5) / 10;
        if size == 0 || bottom < u64::from(size) || bottom > bounds.bottom() {
            return Ok(false);
        }
        let top = (bottom - u64::from(size)) as u32;
        let cell = Rect::new(column.x, top, size, size);
        if !cell.contains(&ink) {
            return Ok(false);
        }
        let ground = at(cell.x, cell.y);
        let image = Image::from_fn_u8(size, size, miwake_core::Layout::Gray, |dx, dy, _| {
            let (x, y) = (cell.x + dx, cell.y + dy);
            // 裾の中間調を一画素残し、同じ升目に近づいた本文などは写さない。
            let near = x.saturating_add(1) >= ink.x
                && u64::from(x) <= ink.right()
                && y.saturating_add(1) >= ink.y
                && u64::from(y) <= ink.bottom();
            let value = if near { at(x, y) } else { ground };
            if ground < 128 { 255 - value } else { value }
        })?;
        let regions = [Direction::Horizontal, Direction::Vertical]
            .map(|direction| LineRegion::new(image.bounds()).direction(direction));
        let prep = self.prepare_lines(&image, &regions, options)?;
        for i in 0..2 {
            let trace = self.trace_line(&prep, i, options)?;
            if trace.line.text != "｡" || crate::width::normalize(&trace.spaces.after) != "｡" {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// 小さい切り出しで、画素と検出モデルだけでは字かどうか決まらない所を、先に読んで決める。
    ///
    /// - 行の端で字の並びから離れた枠 ([`Lines::asides`])。見出しの横のヘルプのアイコンのように、絵の中の
    ///   字や丸い形は、検出モデルも字と見る。行の全体を読むと、隣の字につられて確かな別の字になることがある
    ///   (「イベント」の横のひし形を「マ」)。単独で読み、空か、不確かな 1 字になれば、行から外す。離れた
    ///   数字や「×」は、単独でも読める。
    /// - 検出モデルの反応がどこにも無い切り出し ([`Lines::doubtful`]) の行。読みが確かな行だけを残す。
    ///
    /// 境の値は、実際の画面の切り出しで決めた。離れた枠のアイコンはほとんどが 0.5 に届かず、数字と記号は
    /// 超えた。反応の無い切り出しでは、絵や模様の読みの 96% が 0.9 に届かず、字の行はどれも超えた。
    ///
    /// 確かさは、読み方 ([`Mode`]) の入力ごとの値の最大。文字を指定した読みでは、指定した字だけの読みか、
    /// 指定なしの読みの、どちらかが確かなら残す。
    fn settle_doubts(&self, page: &mut Page, options: &Options) -> Result<()> {
        if page.lines.asides.is_empty() && !page.lines.doubtful {
            return Ok(());
        }
        // ビーム探索は、確かさを変えないので使わない
        let free = Options {
            allowed_chars: None,
            beam_width: 1,
            ..options.clone()
        };
        let listed = options.allowed_chars.is_some().then(|| Options {
            beam_width: 1,
            ..options.clone()
        });
        let ways: Vec<_> = std::iter::once(&free)
            .chain(&listed)
            .map(|way| (way, self.decode_mask(way)))
            .collect();
        let kana_page = kana::Page {
            width: page.width,
            height: page.height,
            lines: None,
        };
        let accurate = match options.mode {
            Mode::Auto => None,
            Mode::Accurate => Some(variants(page.gray.clone(), options.mode)),
        };
        let planes = accurate
            .as_deref()
            .unwrap_or(std::slice::from_ref(&page.gray));
        // 候補を読んだ字の数とその確かさが、どれかの読み方で `enough` を満たすか
        let reads = |candidate: &Candidate, enough: fn(usize, f32) -> bool| -> Result<bool> {
            for (way, mask) in &ways {
                way.execution.check()?;
                let source = LineSource::Detect(None);
                let line = self.prepare_line(planes, candidate.clone(), way, source)?;
                let trace = self.read_line(&line, kana_page, way, mask.as_deref(), true)?;
                let count = trace.line.text.chars().filter(|c| !c.is_whitespace());
                let sure = trace
                    .outputs
                    .iter()
                    .zip(&trace.decodes)
                    .map(|(output, read)| decode::certainty(output, &read.spans, mask.as_deref()))
                    .fold(0.0, f32::max);
                if enough(count.count(), sure) {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        if std::mem::take(&mut page.lines.doubtful) {
            let mut kept = Vec::new();
            for candidate in &page.lines.candidates {
                if reads(candidate, |count, sure| count > 0 && sure >= 0.9)? {
                    kept.push(candidate.rect);
                }
            }
            page.lines.retain(|c| kept.contains(&c.rect));
        }
        for aside in std::mem::take(&mut page.lines.asides) {
            let alone = Candidate {
                rect: aside.part,
                direction: Direction::Horizontal,
                ruby: Vec::new(),
                normalized: None,
                unextended: None,
            };
            if !reads(&alone, |count, sure| {
                count > 1 || (count == 1 && sure >= 0.5)
            })? {
                crate::detector::without_aside(&page.gray, &mut page.lines, &aside);
            }
        }
        Ok(())
    }

    fn decode_mask(&self, options: &Options) -> Option<Cow<'_, [bool]>> {
        if let Some(chars) = &options.allowed_chars {
            return Some(Cow::Owned(
                self.classes.character_mask(chars, options.charset),
            ));
        }
        self.classes.mask(options.charset).map(Cow::Borrowed)
    }

    /// 行の候補のモデルの入力の幅 (同時に読む行を決めるための見積もり。入力を作る前に、行の矩形か
    /// 入力面の大きさから求める)。大きさから決まらない行は、いちばん長い行として数える。
    fn input_width(&self, candidate: &Candidate) -> usize {
        let (width, height) = match &candidate.normalized {
            Some(gray) => (gray.width, gray.height),
            None => (
                candidate.rect.width as usize,
                candidate.rect.height as usize,
            ),
        };
        let (width, height) = match candidate.direction {
            Direction::Vertical => (height, width),
            _ => (width, height),
        };
        crate::input::line_width(&self.spec, width, height)
            .map_or(self.spec.max_width, |(_, width)| width)
    }

    /// 行の入力 1 つをモデルで読み、出力 (`[1, T, C]`) を返す。モデルが一度に受ける幅を超える入力は、窓に
    /// 分けて読み、出力をつなぐ ([`long_line`])。
    fn run_line(
        &self,
        input: &Tensor,
        run: &RunOptions,
        workspace: &mut Workspace,
    ) -> Result<Tensor> {
        if long_line::fits(input, &self.spec) {
            return self.model.run_with(input, run, workspace);
        }
        let mut joined = long_line::Joined::default();
        for window in long_line::windows(input, &self.spec) {
            let part = window.slice(input, &self.spec)?;
            let output = self.model.run_with(&part, run, workspace)?;
            joined.push(&window, part.shape()[3], &output)?;
            workspace.recycle(output);
        }
        joined.finish()
    }

    /// 行の候補から、読み方ごとのモデルの入力を作る。`page` は、ページのグレーの読み方ごとの面。
    /// 入力面を持つ候補は、ページの代わりにその面から作る。
    fn prepare_line(
        &self,
        page: &[Plane],
        candidate: Candidate,
        options: &Options,
        source: LineSource<'_>,
    ) -> Result<PreparedLine> {
        let mode = options.mode;
        let Candidate {
            rect,
            direction,
            ruby,
            normalized,
            unextended,
        } = candidate;
        let vertical = direction == Direction::Vertical;
        // 矩形 `rect` (入力面 `normalized` があれば、その面) の、読み方ごとの入力と、行の画像の幅
        let inputs_of = |normalized: Option<Plane>, rect: Rect| {
            let local;
            let (planes, area) = match normalized {
                Some(gray) => {
                    let area = gray.bounds();
                    local = variants(gray, mode);
                    (local.as_slice(), area)
                }
                None => (page, rect),
            };
            let mut inputs = Vec::with_capacity(planes.len());
            let mut content_width = 0;
            for plane in planes {
                let input = line_input(plane, &area, vertical, &self.spec)
                    .ok_or_else(|| Error::internal("a line rectangle has no pixels"))?;
                content_width = input.content_width;
                inputs.push(input.tensor);
            }
            Ok::<_, Error>((inputs, content_width))
        };
        // 入力面が複数あるときも、太らせたり細らせたりする前の面で一度だけ決める。
        let area = if self.trim_line_margins && !vertical && matches!(source, LineSource::Given(_))
        {
            trim_row_margins(&page[0], rect)
        } else {
            rect
        };
        // 指定された横書きの行だけで試す。元の入力も残し、小書き仮名が増えたかを settle で確かめる。
        let (normalized, unextended) = if !vertical
            && matches!(source, LineSource::Given(_))
            && area == rect
            && options.allowed_chars.is_none()
            && let Some(aligned) = crate::low_glyph::aligned(&page[0], area)
        {
            (
                Some(aligned),
                Some(layout::Shorter {
                    rect,
                    normalized: None,
                    target: Target::LowGlyph,
                }),
            )
        } else {
            (normalized, unextended)
        };
        let (inputs, content_width) = inputs_of(normalized, area)?;
        let unextended = match unextended {
            Some(shorter) => {
                let (inputs, content_width) = inputs_of(shorter.normalized, shorter.rect)?;
                Some(Unextended {
                    rect: shorter.rect,
                    inputs,
                    content_width,
                    cut: shorter.target.cut(),
                    target: shorter.target,
                })
            }
            None => None,
        };
        Ok(PreparedLine {
            rect,
            direction,
            ruby,
            inputs,
            content_width,
            unextended,
        })
    }

    /// 行を読む。枠の外の字まで延ばした行 ([`PreparedLine::unextended`]。行末の小さい字まで
    /// 延ばした縦書きの行と、端の横棒か、枠の中の横棒の隣の字まで延ばした横書きの行) は、延ばす
    /// 前の枠でも読み、返す側を決める ([`settle`])。
    ///
    /// 行を読む間、認識モデルの作業領域を置き場から 1 つ借り、この行の入力 (読み方ごとの入力と、
    /// 延ばす前の枠の入力) の実行で使い回す。読み終えたら (失敗したときも) 置き場に戻る。
    fn read_line(
        &self,
        line: &PreparedLine,
        kana_page: kana::Page,
        options: &Options,
        mask: Option<&[bool]>,
        record: bool,
    ) -> Result<LineTrace> {
        let shorter_inputs = line.unextended.iter().flat_map(|shorter| &shorter.inputs);
        let largest = line
            .inputs
            .iter()
            .chain(shorter_inputs)
            .map(|input| input.data().len())
            .max()
            .unwrap_or(0)
            // 長い行も、一度に読むのはモデルが受ける幅まで
            .min(self.spec.shape(self.spec.max_width).iter().product());
        let mut lease = self.workspaces.lease(largest);
        let workspace = lease.workspace();
        // 診断では、入力を用意した後に文字を制限して復号し直すこともある。
        if options.allowed_chars.is_some()
            && let Some(original) = &line.unextended
            && original.target == Target::LowGlyph
        {
            let input = (original.rect, original.inputs.as_slice());
            return self.read_inputs(line, input, kana_page, options, mask, record, workspace);
        }
        let whole = (line.rect, line.inputs.as_slice());
        let extended =
            self.read_inputs(line, whole, kana_page, options, mask, record, workspace)?;
        let Some(shorter) = &line.unextended else {
            return Ok(extended);
        };
        let part = (shorter.rect, shorter.inputs.as_slice());
        let unextended =
            self.read_inputs(line, part, kana_page, options, mask, record, workspace)?;
        Ok(settle(extended, unextended, shorter.target))
    }

    /// 行の入力をモデルで読み、復号し、票・空白・小書きの仮名・辞書・文字の幅の順に仕上げる。
    ///
    /// 文字を指定したとき ([`Options::allowed_chars`]) は、空白・小書きの仮名・辞書を通さない。
    /// 文字の幅は、そのときも最後にそろえる。辞書は幅をそろえる前の文字列に当たる。
    ///
    /// 小書きの仮名に直すのは、行が 1 つだけのページ (`kana_page`) の、下寄りの 1 文字の行だけ。
    ///
    /// 中断と期限は、モデルの実行中とビーム探索の各フレームで確かめる。モデルの出力 (`outputs`) は、
    /// `record` のときだけ残す (行ごとに最大で数十 MB ある)。残さない出力の領域は、復号の後で
    /// 作業領域 `workspace` に返し、次の実行に回す。
    ///
    /// 読むのは、行 `line` の矩形 `rect` と、その入力 `inputs` (行の全体か、延ばす前の部分)。
    fn read_inputs(
        &self,
        line: &PreparedLine,
        (rect, inputs): (Rect, &[Tensor]),
        kana_page: kana::Page,
        options: &Options,
        mask: Option<&[bool]>,
        record: bool,
        workspace: &mut Workspace,
    ) -> Result<LineTrace> {
        let run = run_options(&options.execution);
        let decode_options = |input| DecodeOptions {
            horizontal_input: (line.direction == Direction::Horizontal).then_some(input),
            mask,
            // 文字の指定で外れた字だけを見分ける。文字集合で外れた字 (旧字体など) は対象にしない
            listed_from: options.allowed_chars.is_some().then(|| ListedFrom {
                charset: self.classes.mask(options.charset),
            }),
            // JIS と文字の個別指定では、従来どおりビーム探索を使わない。
            beam_width: if options.charset == Charset::Jis || options.allowed_chars.is_some() {
                1
            } else {
                options.beam_width
            },
            beam_threshold: options.beam_threshold,
        };
        let mut outputs = Vec::new();
        let mut decodes = Vec::with_capacity(inputs.len());
        let mut frames = Vec::with_capacity(inputs.len());
        for input in inputs {
            let output = self.run_line(input, &run, workspace)?;
            frames.push(decode::frame_count(&output));
            decodes.push(decode::decode(
                &output,
                &self.classes,
                decode_options(input),
                &options.execution,
            )?);
            if record {
                outputs.push(output);
            } else if long_line::fits(input, &self.spec) {
                // つないだ出力は大きいので、作業領域に残さない
                workspace.recycle(output);
            }
        }
        let (voted, vote) = vote(&decodes);

        // 文字を指定したときは、空白・小書きの仮名・辞書を通さない
        let free_text = options.allowed_chars.is_none();
        let spaces = restore_spaces(&voted.text, &decodes, inputs, &frames, &rect, free_text);
        let text = spaces.after.clone();
        // 行の中心は、小書きに直さないときも記録する
        let corrected = free_text
            .then(|| kana::correct_small_kana(&text, &rect, line.direction, kana_page))
            .flatten();
        let small_kana = SmallKana {
            center: kana::line_center(&text, &rect, kana_page.height),
            corrected: corrected.is_some(),
        };
        let text = corrected.unwrap_or(text);
        let text = match self.dictionary.as_ref().filter(|_| free_text) {
            Some(dictionary) => dictionary.correct(&text),
            None => text,
        };
        // 何も読めなかった行 (空白だけ) の文字列は、空にそろえる
        let text = crate::width::normalize(&text);
        let text = if is_blank(&text) { String::new() } else { text };
        let result = TextLine {
            text,
            bbox: rect,
            direction: line.direction,
            confidence: voted.confidence,
            ruby: line.ruby.clone(),
        };
        Ok(LineTrace {
            outputs,
            decodes,
            vote,
            voted,
            spaces,
            small_kana,
            line: result,
            extension: None,
            ring_options: None,
        })
    }
}

/// 読んだ行。行末の句読点の組があるページでは記録を、ほかのページでは結果だけを残す。
enum Read {
    Line(TextLine),
    Trace(Box<LineTrace>),
}

/// 同時に読む行を決める門。行の候補を先頭から順に出す。
///
/// 読んでいる途中の行が [`LINES_IN_FLIGHT`] 行に満たなければ、幅によらず次の行を始める。それ以上は、
/// 読んでいる途中の行と次の行の、モデルの入力の幅の合計が、いちばん長い行 1 本ぶん
/// ([`InputSpec::max_width`]) に収まる間だけ、`most` 行まで始める。
///
/// 行の入力とモデルの実行が使うメモリは、入力の幅に比例する。短い行が多いページでは、スレッドの
/// 数だけ行を並べて読めて、同時に抱える量は、いちばん長い行を `LINES_IN_FLIGHT` 行読むときを
/// 超えない。行を 1 つ読み終えると、その分の数と幅が空き、次の行を始められる (行を組に分けて、組の
/// 全部が終わるのを待つことはしない)。始める順は結果を変えない (行ごとの読みは、ほかの行に
/// よらない)。
struct LineGate<'a> {
    engine: &'a Engine,
    candidates: Peekable<std::vec::IntoIter<Candidate>>,
    /// [`LINES_IN_FLIGHT`] 行を超えて同時に読むときの、行の数の上限 (スレッドの数)。
    most: usize,
    /// 読んでいる途中の行の数と、その入力の幅の合計。
    count: usize,
    width: usize,
}

impl<'a> LineGate<'a> {
    fn new(engine: &'a Engine, candidates: Vec<Candidate>, most: usize) -> Self {
        LineGate {
            engine,
            candidates: candidates.into_iter().peekable(),
            most,
            count: 0,
            width: 0,
        }
    }
}

impl parallel::Gate for LineGate<'_> {
    type Item = Candidate;
    /// 始めた行の、モデルの入力の幅。
    type Ticket = usize;

    fn start(&mut self) -> Option<(Candidate, usize)> {
        let width = self.engine.input_width(self.candidates.peek()?);
        let budget = self.engine.spec.max_width;
        let fits = self.count < self.most && self.width.saturating_add(width) <= budget;
        if self.count >= LINES_IN_FLIGHT && !fits {
            return None;
        }
        self.count += 1;
        self.width = self.width.saturating_add(width);
        self.candidates.next().map(|candidate| (candidate, width))
    }

    fn finish(&mut self, width: usize) {
        self.count -= 1;
        self.width = self.width.saturating_sub(width);
    }
}

/// 枠を延ばすか字の位置をそろえた行の読み `extended` と、元の行の読み `unextended` から返す側を選ぶ。
///
/// 決まりは、延ばした先 `target` ごとに違う。縦書きの列の行末の小さい字は、延ばした先に増えた字が
/// 句読点なら、延ばした側 ([`adds_an_end_mark`]。`cut` は、延ばす前の枠が行末の字を切っていたか)。
/// 横書きの行の端の横棒は、延ばした側の端に増えた字が横棒の字なら、延ばした側 ([`adds_bars`]。枠が
/// 棒を切っていたかは、側ごとに持つ)。横棒の隣の字は、延ばした側の端に仮名が 1 字増えたなら、
/// 延ばした側 ([`adds_a_kana`]。辞書を当てる前の読みでも、成り立つこと。辞書の書き換えで仮名が
/// 増えた読みでは、延ばさない)。
///
/// 確かめの記録 ([`LineTrace::extension`]) を付ける。辞書を当てる前の読みで、延ばす前の枠の読みを
/// 変えずに句読点が 1 字増えたか (`cut` でも、行末の記号の置き換えを許さない) も残す (句読点だけを
/// 囲む枠の行を外すかに使う。[`settle_marks`]。横書きの行は、句読点の枠と組にならないので、
/// 使われない)。
fn settle(extended: LineTrace, unextended: LineTrace, target: Target) -> LineTrace {
    let (long, short) = (&extended.line.text, &unextended.line.text);
    // 辞書を当てる前の読み (空白を戻した後の文字列の幅をそろえたもの)
    let read = |trace: &LineTrace| crate::width::normalize(&trace.spaces.after);
    let (raw, raw_short) = (read(&extended), read(&unextended));
    let kept = match target {
        Target::LowGlyph => {
            let added = crate::low_glyph::addition(long, short);
            added.is_some() && added == crate::low_glyph::addition(&raw, &raw_short)
        }
        Target::Bars(bars) => adds_bars(long, short, bars),
        Target::EndMark { cut } => adds_an_end_mark(long, short, cut),
        Target::Glyph { trailing } => {
            adds_a_kana(long, short, trailing) && adds_a_kana(&raw, &raw_short, trailing)
        }
    };
    let mark_appended_before_dictionary = adds_an_end_mark(&raw, &raw_short, false);
    let raw_end_mark = raw.chars().next_back();
    let extension = Some(Extension {
        extended: extended.line.clone(),
        unextended: unextended.line.clone(),
        kept,
        mark_appended_before_dictionary,
        raw_end_mark,
        target,
    });
    let chosen = if kept { extended } else { unextended };
    LineTrace {
        extension,
        ..chosen
    }
}

/// 行ごとの読み `traces` (行の順) と、行末の句読点だけを囲む枠の行と列の組 `end_marks` から、結果の
/// 行を決める。`i` 番目は `traces[i]` の行の結果で、外した句読点の行は `None`。
///
/// 句読点の行を外すのは、列の延長を採り、句読点の枠の読みが 1 字以下のときだけ ([`takes_the_mark`])。
/// 外さないときは、列を延ばす前の枠の行に戻す (延ばした列の読みにも、句読点の行の読みにも、同じ
/// 字が出ないようにする)。組の番号が行の外を指すとき、列に延長の記録が無いときは、何も変えない。
fn settle_marks(
    traces: &[LineTrace],
    end_marks: &[EndMark],
    mut confirm_ring: impl FnMut(&EndMark, Rect) -> Result<bool>,
) -> Result<Vec<Option<TextLine>>> {
    let mut lines: Vec<_> = traces
        .iter()
        .map(|trace| Some(trace.line.clone()))
        .collect();
    for pair in end_marks {
        let (Some(column), Some(mark)) = (traces.get(pair.column), traces.get(pair.mark)) else {
            continue;
        };
        let Some(extension) = &column.extension else {
            continue;
        };
        if takes_the_mark(extension, mark, pair.reading)
            && (pair.reading != Some('｡')
                || (mark.line.text == "｡" && crate::width::normalize(&mark.spaces.after) == "｡")
                || confirm_ring(pair, extension.unextended.bbox)?)
        {
            lines[pair.mark] = None;
        } else {
            lines[pair.column] = Some(extension.unextended.clone());
        }
    }
    Ok(lines)
}

/// 行ごとの読み `traces` (行の順) と、横棒だけを囲む枠の行と、その棒まで延ばした行の組 `end_bars`
/// から、結果の行 `lines` (`i` 番目は `traces[i]` の行の結果) を直す。
///
/// 延ばした行が延長を採り、その行と組にした棒の枠を単独で読んだ文字列が、どれも空か 1 字のとき
/// だけ、棒の枠の行を外す (棒は、延ばした行が読む)。延長を採ったのに、棒の枠の読みが 2 字以上の
/// ときは、延ばした行を、延ばす前の枠の行に戻す (同じ字が 2 つの行に出ないようにする)。
///
/// 延長を採らなかった行は、延ばす前の枠の行になっている。延ばす前の枠が、その棒を切っていて、
/// 延ばす前の枠の読みも、延ばした枠の読みも、棒の側の端が横棒の字なら ([`reads_the_cut_bar`])、
/// 棒は、その行が読んでいるので、棒の枠の読みが空か 1 字のとき、棒の枠の行を外す。そうで
/// なければ、何も変えない。組の番号が行の外を指す
/// とき、延ばした行に延長の記録が無いときも、何も変えない。
fn settle_bars(lines: &mut [Option<TextLine>], traces: &[LineTrace], end_bars: &[EndBar]) {
    let single = |trace: &LineTrace| trace.line.text.chars().nth(1).is_none();
    for pair in end_bars {
        let (Some(line), Some(bar)) = (traces.get(pair.line), traces.get(pair.bar)) else {
            continue;
        };
        let Some(extension) = line.extension.as_ref() else {
            continue;
        };
        if !extension.kept {
            if single(bar) && reads_the_cut_bar(extension, pair.trailing) {
                lines[pair.bar] = None;
            }
            continue;
        }
        let lone = end_bars
            .iter()
            .filter(|other| other.line == pair.line)
            .all(|other| traces.get(other.bar).is_some_and(single));
        if lone {
            lines[pair.bar] = None;
        } else {
            lines[pair.line] = Some(extension.unextended.clone());
        }
    }
}

/// 延長を採らなかった行の記録 `extension` で、延ばす前の枠が、行末の側 (`trailing`。偽なら先頭の
/// 側) の棒を切っていて ([`Bar::Cut`])、延ばす前の枠の読みも、延ばした枠の読みも、その側の端が、
/// 横棒の字か。
///
/// 枠が切っていた棒を、延ばす前の枠の読みが、もう棒の字として読んでいる行。延ばした枠の読みも、
/// 端が横棒の字なら、延ばした先にあるのは棒で、延長を採らなかったのは、本文の読みが乱れたため。
/// 棒は、この行にある。延ばす前の枠の読みの端の棒の字だけでは、決めない (枠の中の別の棒の字かも
/// しれない。延ばした先が棒でない字なら、延ばした枠の読みの端は、棒の字にならない)。
fn reads_the_cut_bar(extension: &Extension, trailing: bool) -> bool {
    let Some(bars) = extension.target.bars() else {
        return false;
    };
    let end = |text: &str| {
        if trailing {
            text.chars().next_back()
        } else {
            text.chars().next()
        }
    };
    let cut = if trailing {
        bars.trailing
    } else {
        bars.leading
    };
    cut == Some(Bar::Cut)
        && end(&extension.unextended.text).is_some_and(is_bar)
        && end(&extension.extended.text).is_some_and(is_bar)
}

/// 延長を確かめた列の記録 `extension` と、句読点だけを囲む枠を単独で読んだ記録 `mark` から、句読点の
/// 枠の行を外すか。
///
/// 列の延長を採り ([`Extension::kept`])、辞書を当てた後の読みでも前の読み
/// ([`Extension::mark_appended_before_dictionary`]) でも、延ばす前の枠の読みを変えずに延長が句読点を
/// 1 字足し (辞書の書き換えや、切れた字の読みの置き換えで決まりが成り立った読みで、別の行を消さない)、
/// 句読点の枠の読みが、辞書を当てた後も前も、空か 1 字のとき。2 字以上の読みは、別の文字列の行。
/// 小さい文字が句読点と同じ位置にあっても、輪郭から判別できないときは元の 2 行を保つ。
fn takes_the_mark(extension: &Extension, mark: &LineTrace, reading: Option<char>) -> bool {
    let single = |text: &str| text.chars().nth(1).is_none();
    let before = crate::width::normalize(&mark.spaces.after);
    let Some(last) = extension.extended.text.chars().next_back() else {
        return false;
    };
    let agrees = if reading == Some('.') {
        matches!(last, '.' | '･' | '·')
            && mark.line.text.chars().eq([last])
            && before.chars().eq([last])
    } else {
        reading == Some(last)
    };
    extension.kept
        && extension.mark_appended_before_dictionary
        && extension.raw_end_mark == Some(last)
        && adds_an_end_mark(&extension.extended.text, &extension.unextended.text, false)
        && agrees
        && single(&mark.line.text)
        && single(&before)
}

/// 延ばした枠の読み `extended` が、延ばす前の枠の読み `unextended` の行末に、句読点を 1 字足した
/// ものか。
///
/// 画素からは、行末の句読点と、同じ大きさの印 (台詞送りの印、罫の端、ノンブル) を見分けられないので、
/// 延ばした先に増えた字で確かめる。延ばした枠の読みは、本文と、行末の句読点 1 字であること。
/// 延ばす前の枠の読みは、その本文と同じであること。延ばす前の枠が行末の字を切っていたとき (`cut`) は、
/// 本文の後ろに記号 (字でも数字でもない字) が 1 字あってもよい (切れた字を「…」などと読んだもの)。
///
/// 本文の読みが 1 字でも変わるとき、読みが同じとき、2 字以上増えるとき、増えた字が句読点でないとき、
/// 本文が読めないときは、偽 (延ばす前の行を返す)。
///
/// 文字列は、文字の幅をそろえた後のもの ([`crate::width::normalize`])。全角の句読点は半角の形に
/// なっている。「！」「？」は入れない (棒の下の点だけを足して「！」になる読みは、本文の読みが変わる)。
fn adds_an_end_mark(extended: &str, unextended: &str, cut: bool) -> bool {
    const END_MARKS: [char; 8] = ['｡', '､', '.', ',', '･', '·', ':', ';'];
    let mut chars = extended.chars();
    if !chars.next_back().is_some_and(|c| END_MARKS.contains(&c)) {
        return false;
    }
    let body = chars.as_str();
    let Some(tail) = unextended.strip_prefix(body) else {
        return false;
    };
    let mut symbols = tail.chars();
    let symbol = symbols.next().is_some_and(|c| !c.is_alphanumeric()) && symbols.next().is_none();
    !body.is_empty() && extended != unextended && (tail.is_empty() || (cut && symbol))
}

/// 横棒の字か (漢数字の「一」、長音符、ハイフン・ダッシュ・マイナスの類。文字の幅をそろえた後の形)。
fn is_bar(c: char) -> bool {
    const BARS: [char; 9] = ['一', 'ー', '-', '‐', '–', '—', '―', '−', '─'];
    BARS.contains(&c)
}

/// 横書きの行の端の横棒まで延ばした枠の読み `extended` が、延ばす前の枠の読み `unextended` の、
/// 延ばした側 (`bars`) の端に、横棒の字を 1 字ずつ足したものか。
///
/// 画素からは、字の横棒 (「一」「ー」) と、同じ形の飾りや罫の切れ端を見分けられないので、延ばした
/// 先に増えた字で確かめる。延ばした枠の読みは、延ばした側の端が横棒の字 (漢数字の「一」、長音符、
/// ハイフン・ダッシュ・マイナスの類) で、それを除いた本文が、延ばす前の枠の読みと同じであること
/// (横棒の字どうしと、小書きの仮名の大小は、同じ字として比べる。[`same_text`])。
///
/// 延ばす前の枠が棒を切っていた側 ([`Bar::Cut`]) では、延ばす前の枠の読みの、その側の端に、切れた
/// 棒の読みが 1 字あってもよい (その 1 字を外して比べる)。切れた棒の読みは、記号 (字でも数字でも
/// ない字。「-」「･」など) か、横棒の字 (切れていても、棒の字まで読めた行。延ばした枠は、棒の全体を
/// 囲む)。棒が枠の外にあった側 ([`Bar::Outside`]) の端は、外さない。
///
/// 本文の読みが、ほかの字で 1 字でも変わるとき、延ばした先の字が横棒の字でないとき、本文が
/// 読めないとき (空か、空白だけ) は、偽 (延ばす前の行を返す)。
///
/// 文字列は、文字の幅をそろえた後のもの ([`crate::width::normalize`])。
fn adds_bars(extended: &str, unextended: &str, bars: Bars) -> bool {
    // 延ばした側の端の、横棒の字を除いた本文
    let mut body = extended;
    if bars.leading.is_some() {
        let mut chars = body.chars();
        if !chars.next().is_some_and(is_bar) {
            return false;
        }
        body = chars.as_str();
    }
    if bars.trailing.is_some() {
        let mut chars = body.chars();
        if !chars.next_back().is_some_and(is_bar) {
            return false;
        }
        body = chars.as_str();
    }
    if is_blank(body) {
        return false;
    }
    // 延ばす前の読みと、枠が棒を切っていた側の端から、切れた棒の読みを 1 字外したもの
    let piece = |c: char| is_bar(c) || !c.is_alphanumeric();
    let mut readings = vec![unextended];
    if bars.leading == Some(Bar::Cut) {
        let mut chars = unextended.chars();
        if chars.next().is_some_and(piece) {
            readings.push(chars.as_str());
        }
    }
    if bars.trailing == Some(Bar::Cut) {
        for i in 0..readings.len() {
            let mut chars = readings[i].chars();
            if chars.next_back().is_some_and(piece) {
                readings.push(chars.as_str());
            }
        }
    }
    readings.iter().any(|reading| same_text(reading, body))
}

/// 延ばした枠と延ばす前の枠の読みの本文 `a` と `b` が、同じ文字列か。横棒の字どうし ([`is_bar`]。
/// 長音符、漢数字の「一」、ハイフンの類) と、小書きの仮名の大小は、同じ字として比べる。
///
/// 行は、どれも同じ高さに縮尺して読むので、小書きの仮名の大小は、行の中のほかの字との比で決まり、
/// 行の端に横棒の字が入ると、同じ字の読みが変わることがある (「メニユ」と「メニュー」)。長音符と
/// 漢数字の「一」も、形がほとんど同じで、前後の字で読みが決まる (「オ一ナ」と「オーナー」)。
/// どちらも、同じ画素を、同じ字の別の表記で読んだもので、本文が変わったことにはならない。
fn same_text(a: &str, b: &str) -> bool {
    same_chars(a.chars(), b.chars())
}

/// 字の並び `a` と `b` が、[`same_text`] の比べ方で同じか。
fn same_chars(a: impl Iterator<Item = char>, b: impl Iterator<Item = char>) -> bool {
    let fold = |c: char| {
        if is_bar(c) {
            'ー'
        } else {
            kana::large_form(c).unwrap_or(c)
        }
    };
    a.map(fold).eq(b.map(fold))
}

/// 横書きの行の端の横棒 (枠の中) の隣の字まで延ばした枠の読み `extended` が、延ばす前の枠の読み
/// `unextended` の、延ばした側 (`trailing` なら行末、偽なら先頭) の端に、仮名を 1 字足したものか。
///
/// 画素からは、横棒で終わる枠の続きの字 (「スター」の後の「ト」) と、行の直後の印を見分けられない
/// ので、延ばした先に増えた字で確かめる。次のすべてが成り立つこと。
///
/// - 延ばす前の枠の読みは、2 字以上で、延ばした側の端が横棒の字 ([`is_bar`])。
/// - 延ばした枠の読みは、その端に 1 字だけ増え、増えた字の隣 (延ばす前の端の字の位置) が、長音符
///   「ー」。それより内側の本文は、延ばす前の枠の読みと同じ ([`same_text`] の比べ方)。
/// - 増えた字は仮名で、長音符の内側の隣の字も、同じ種類の仮名 (平仮名どうしか、片仮名どうし。
///   [`kana::script`])。長音符は、仮名の語の中にある。英数字、漢字、記号、長音符が増えた読み
///   (印や、別の行の字を読んだもの) は、採らない。
///
/// 文字列は、文字の幅をそろえた後のもの ([`crate::width::normalize`])。
fn adds_a_kana(extended: &str, unextended: &str, trailing: bool) -> bool {
    // 延ばした側の端が、最後になる順
    let ordered = |text: &str| -> Vec<char> {
        let mut chars: Vec<char> = text.chars().collect();
        if !trailing {
            chars.reverse();
        }
        chars
    };
    let (long, short) = (ordered(extended), ordered(unextended));
    let ([.., inner, bar, added], [.., end]) = (&long[..], &short[..]) else {
        return false;
    };
    let script = kana::script(*added);
    is_bar(*end)
        && *bar == 'ー'
        && script.is_some()
        && script == kana::script(*inner)
        && same_chars(
            long[..long.len() - 1].iter().copied(),
            short.iter().copied(),
        )
}

/// 行ごとの読み `traces` (行の順) と、横棒の隣の字 1 つを囲む枠の行と、その字まで延ばした行の組
/// `end_glyphs` から、結果の行 `lines` (`i` 番目は `traces[i]` の行の結果) を直す。
///
/// 延ばした行が延長を採り、字の枠を単独で読んだ文字列が、辞書を当てた後も前も、空か、字か数字の
/// 1 字 ([`lone_letter`]) のときだけ、字の枠の行を外す (字は、延ばした行が読む)。延長を採ったのに、
/// 字の枠の読みが 2 字以上か、記号 (横棒の字と踊り字を含む) のときは、延ばした行を、延ばす前の枠の
/// 行に戻す (2 字以上の読みは、別の文字列の行。記号の読みは、印。同じ字が 2 つの行に出ないように
/// する)。
///
/// 延長を採らなかった行は、延ばす前の枠の行になっているので、何も変えない。組の番号が行の外を
/// 指すとき、延ばした行に延長の記録が無いときも、何も変えない。
fn settle_glyphs(lines: &mut [Option<TextLine>], traces: &[LineTrace], end_glyphs: &[EndGlyph]) {
    for pair in end_glyphs {
        let (Some(line), Some(glyph)) = (traces.get(pair.line), traces.get(pair.glyph)) else {
            continue;
        };
        let Some(extension) = line.extension.as_ref().filter(|extension| extension.kept) else {
            continue;
        };
        let before = crate::width::normalize(&glyph.spaces.after);
        if lone_letter(&glyph.line.text) && lone_letter(&before) {
            lines[pair.glyph] = None;
        } else {
            lines[pair.line] = Some(extension.unextended.clone());
        }
    }
}

/// 文字列 (前後の空白を除く) が、空か、字か数字の 1 字か。
///
/// 1 字だけの枠の仮名は、単独で読むと、形の似た英数字に読まれやすい (「ト」を「T」「1」、「リ」を
/// 「U」)。記号 (字でも数字でもない字) は、印の読み。横棒の字 ([`is_bar`]。長音符と、漢数字の
/// 「一」を含む) と、踊り字 (「ゝ」「ゞ」「ヽ」「ヾ」) も、字に数えない (仮名の字の読みではない)。
fn lone_letter(text: &str) -> bool {
    let letter =
        |c: char| c.is_alphanumeric() && !is_bar(c) && !matches!(c, 'ゝ' | 'ゞ' | 'ヽ' | 'ヾ');
    let mut chars = text.trim().chars();
    chars.next().is_none_or(letter) && chars.next().is_none()
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("model", &self.model)
            .field("classes", &self.classes.len())
            .field("dictionary", &self.dictionary)
            .finish_non_exhaustive()
    }
}

/// 文字列が空か、空白だけか (何も読めなかった行)。
fn is_blank(text: &str) -> bool {
    text.chars().all(char::is_whitespace)
}

/// モデルの実行の設定。中断・期限・並列は呼び出しの設定に従う。
fn run_options(execution: &Execution) -> RunOptions {
    RunOptions {
        execution: execution.clone(),
        ..RunOptions::default()
    }
}

/// ページの前処理とレイアウト。
struct Page {
    width: u32,
    height: u32,
    /// 反転の前のグレー (記録するときだけ)。
    original: Option<Plane>,
    /// 反転の後のグレー (行の入力の元)。
    gray: Plane,
    inversion: Inversion,
    binarization: Binarization,
    binary: Plane,
    /// 行の検出に使った方式。
    method: Detection,
    effective_detector_scale: Option<f64>,
    detection: Option<crate::diagnostics::DetectionInfo>,
    lines: Lines,
}

/// ページの行の決め方。
#[derive(Clone, Copy)]
enum LineSource<'a> {
    /// 行を検出する。検出モデルがあり、画像がページの大きさなら学習した検出、ほかは古典的な検出。
    Detect(Option<&'a crate::detector::Detector>),
    /// 呼ぶ側が渡した領域を、そのまま行にする。
    Given(&'a [LineRegion]),
}

impl LineSource<'_> {
    /// 渡した領域が、どれも空でなく、画像の中にあることを確かめる。
    fn check(self, image: &Image) -> Result<()> {
        let LineSource::Given(regions) = self else {
            return Ok(());
        };
        let bounds = image.bounds();
        for (i, region) in regions.iter().enumerate() {
            let Rect {
                x,
                y,
                width,
                height,
            } = region.rect;
            if region.rect.is_empty() {
                return Err(Error::invalid(format!(
                    "regions[{i}] is empty ({width}x{height} at {x}, {y})"
                )));
            }
            if !bounds.contains(&region.rect) {
                return Err(Error::invalid(format!(
                    "regions[{i}] ({width}x{height} at {x}, {y}) is outside the {}x{} image",
                    bounds.width, bounds.height
                )));
            }
        }
        Ok(())
    }

    /// 小書きの仮名の補正が見る、行の検出が見つけた行の数。渡した領域では `None`。
    fn detected_lines(self, lines: usize) -> Option<usize> {
        matches!(self, LineSource::Detect(_)).then_some(lines)
    }
}

/// グレー化、暗い背景の反転、二値化と、行の検出 (領域を渡したときは、その領域を行にする)。
fn analyze(image: &Image, options: &Options, source: LineSource<'_>, record: bool) -> Result<Page> {
    let mut gray = to_gray(image);
    let original = record.then(|| gray.clone());
    let (inversion, binary, binarization) = binarize_page(&mut gray);
    let ink = binarization.ink();
    let (mut lines, method, effective_detector_scale, detection) = match source {
        LineSource::Given(regions) => {
            let lines = layout::given_lines(&binary, regions);
            (lines, Detection::Given, None, None)
        }
        LineSource::Detect(Some(db)) if crate::detector::is_page(image) => {
            let (lines, scale, detection) = db.detect(image, &gray, &binary, options, record)?;
            let method = Detection::Learned { scale: db.scale() };
            (lines, method, Some(scale), detection)
        }
        LineSource::Detect(detector) => {
            let mut lines = if let Some(lines) = layout::vertical_panels::detect(
                &gray,
                binarization.threshold,
                options.ruby_separation,
            )? {
                lines
            } else {
                let mut lines = layout::detect_lines(&binary, &gray, ink, options.ruby_separation)?;
                crate::panels::refine(image, &gray, &inversion, &mut lines)?;
                if ink == Ink::Rims && !inversion.inverted {
                    layout::ruled_columns::recover(
                        &gray,
                        inversion.threshold,
                        options.ruby_separation,
                        &mut lines,
                    )?;
                }
                lines
            };
            // 射影と連結成分の行の枠は、インクのある走査線だけの帯。行を決め終えてから、横書きの
            // 行の枠に、上下の余白を含める (学習した検出の枠は、余白を含む)
            layout::include_row_margins(&binary, ink, &mut lines);
            layout::discard_crop_background(&gray, &mut lines);
            // 検出モデルがあれば、字の無い行を外し、字の範囲に合わせる
            let detection = match detector {
                Some(db) => db.confirm(image, &gray, options, &mut lines, record)?,
                None => None,
            };
            (lines, Detection::Classic, None, detection)
        }
    };
    // 画素の無い矩形は読まない (検出した行はいつも画像の中にある)。行末の句読点の組の番号は、
    // 残した行の番号に振り直す
    lines.retain(|c| c.rect.intersection(&gray.bounds()).is_some());
    let mut light_ink = None;
    for candidate in &mut lines.candidates {
        if candidate.direction == crate::Direction::Vertical && candidate.normalized.is_none() {
            // 暗い単列はページ全体の反転を見送ることがある。Sauvola の暗い縁では
            // 句点の形を取れないため、この場合は明るいインク自体の輪郭を見る。縁は字の近くにしか
            // 出ず、行を囲むとは限らないので、行ごとの分け直し (line_plane) には任せない。
            let marks = if ink == Ink::Rims {
                light_ink.get_or_insert_with(|| {
                    gray.map(|v| if v > binarization.threshold { 0 } else { 255 })
                })
            } else {
                &binary
            };
            candidate.normalized = crate::vertical_marks::line_plane(&gray, marks, candidate.rect);
            // 延ばす前の行の入力面は、延ばす前の矩形から作る (字形の直し方と左右の余白は、矩形で
            // 決まる。延ばさないときに読む入力と同じにする)
            if let Some(shorter) = &mut candidate.unextended {
                shorter.normalized = crate::vertical_marks::line_plane(&gray, marks, shorter.rect);
            }
        }
    }
    Ok(Page {
        width: image.width(),
        height: image.height(),
        original,
        gray,
        inversion,
        binarization,
        binary,
        method,
        effective_detector_scale,
        detection,
        lines,
    })
}

/// ページ全体の画を太らせたり細らせたりするのは、延ばす前の行も含め、ページから
/// 切り出す行があるときだけ。句点の再確認や余白の調整に使う元のグレーは残す。
fn page_variants(gray: Plane, mode: Mode, lines: &[Candidate]) -> Vec<Plane> {
    let uses_page = |line: &Candidate| {
        line.normalized.is_none()
            || line
                .unextended
                .as_ref()
                .is_some_and(|shorter| shorter.normalized.is_none())
    };
    if mode == Mode::Accurate && !lines.iter().any(uses_page) {
        return vec![gray];
    }
    variants(gray, mode)
}

/// 読み方ごとの行の入力の元。[`Mode::Accurate`] では元のグレー、画を太らせたもの、細らせたもの。
fn variants(gray: Plane, mode: Mode) -> Vec<Plane> {
    match mode {
        Mode::Auto => vec![gray],
        Mode::Accurate => {
            let thick = thicken(&gray);
            let thinned = thin(&gray);
            vec![gray, thick, thinned]
        }
    }
}

/// 票で選んだ文字列 `voted` の、単語の間 (英数字の語の間と、和文と英数字の間) の空白の復元。
///
/// `enabled` で、英数字が 2 字以上あるときに確かめる。文字の位置は、`voted` と同じ文字列を貪欲な
/// 復号で出した最初の入力のものを使う (`frames` は入力ごとの出力のフレームの数)。そういう入力が
/// 無ければ、文字列は変えない。
fn restore_spaces(
    voted: &str,
    decodes: &[DecodeTrace],
    inputs: &[Tensor],
    frames: &[usize],
    rect: &Rect,
    enabled: bool,
) -> Spaces {
    let checked = enabled
        && voted
            .chars()
            .filter(|&c| spacing::is_word_character(c))
            .count()
            >= 2;
    let variant = checked
        .then(|| {
            decodes
                .iter()
                .position(|decode| decode.spans.iter().map(|s| s.character).eq(voted.chars()))
        })
        .flatten();
    let after = match variant {
        Some(i) => {
            spacing::restore_word_spaces(voted, &decodes[i].spans, &inputs[i], frames[i], rect)
        }
        None => voted.to_owned(),
    };
    Spaces {
        checked,
        variant,
        before: voted.to_owned(),
        after,
    }
}

/// 読み方ごとの復号の票。2 つ以上が同じ文字列ならそれを採り (確信度は、票の多い順、同じなら確信度の
/// 高い順で最初のもの)、どれも 1 票なら元のグレーの結果を採る。入力が 1 つなら票を取らない。
fn vote(decodes: &[DecodeTrace]) -> (Decoded, Option<Vote>) {
    let Some(first) = decodes.first() else {
        return (Decoded::default(), None);
    };
    if decodes.len() == 1 {
        return (first.result.clone(), None);
    }
    let mut best: Option<(&Decoded, usize)> = None;
    for d in decodes {
        let r = &d.result;
        let votes = decodes.iter().filter(|o| o.result.text == r.text).count();
        let better = match best {
            None => true,
            Some((b, bv)) => votes > bv || (votes == bv && r.confidence > b.confidence),
        };
        if better {
            best = Some((r, votes));
        }
    }
    match best {
        Some((r, votes)) if votes > 1 => (
            r.clone(),
            Some(Vote {
                winner: r.text.clone(),
                votes,
                fallback_to_original: false,
            }),
        ),
        _ => (
            first.result.clone(),
            Some(Vote {
                winner: first.result.text.clone(),
                votes: 1,
                fallback_to_original: true,
            }),
        ),
    }
}

#[cfg(test)]
mod tests {
    use miwake_core::parallel::Gate as _;
    use miwake_core::{Cancel, ErrorKind, Layout, Parallelism, Rect};

    use super::*;
    use crate::diagnostics::{BinarizeMethod, Decoder, LineMethod, Orientation};
    use crate::testutil::{fnv, tiny_engine, tiny_with};
    use crate::{Charset, Direction, Mode};

    #[test]
    fn only_a_missing_default_recognition_model_suggests_installation() {
        let dir = tempfile::tempdir().unwrap();
        let default = |options: &EngineOptions| {
            Engine::open_directory(dir.path(), options, true).unwrap_err()
        };
        let options = EngineOptions::new();
        let error = default(&options);
        assert_eq!(error.kind(), ErrorKind::Io);
        let message = error.to_string();
        for hint in [
            DEFAULT_MODEL_FILE,
            "MIWAKE_MODEL_DIR",
            "`miwake models install`",
            "`python -m miwake models install`",
        ] {
            assert!(message.contains(hint), "{message}");
        }

        // 明示したディレクトリや、既定の場所にあっても壊れたファイルには案内を付けない。
        let explicit = Engine::open_dir(dir.path()).unwrap_err();
        assert!(!explicit.to_string().contains("MIWAKE_MODEL_DIR"));
        let model = dir.path().join(DEFAULT_MODEL_FILE);
        std::fs::write(&model, b"broken").unwrap();
        let broken = default(&options);
        assert!(!broken.to_string().contains("models install"));

        // 組が選んだ検出モデルと引数で選んだ検出モデルは、どちらも無いが、組のパスは前者だけ。
        std::fs::write(
            &model,
            include_bytes!("../../miwake-nn/tests/data/tiny.mwk"),
        )
        .unwrap();
        std::fs::write(
            dir.path().join(DEFAULT_SET_FILE),
            include_bytes!("../../../.github/model-inputs/OCR-DEFAULT-SET.txt"),
        )
        .unwrap();
        let missing = default(&options);
        assert_eq!(missing.kind(), ErrorKind::Io);
        assert!(missing.to_string().contains(DEFAULT_SET_FILE));
        assert!(!missing.to_string().contains("MIWAKE_MODEL_DIR"));
        let path = dir.path().join("nowhere.mwk");
        let explicit = default(&options.detector(DetectorChoice::File(path.clone())));
        assert_eq!(explicit.kind(), ErrorKind::Io);
        assert!(
            explicit
                .to_string()
                .starts_with(&format!("{}: ", path.display()))
        );
    }

    fn decode(text: &str, confidence: f32) -> DecodeTrace {
        DecodeTrace {
            greedy: Decoded::new(text.into(), confidence),
            spans: Vec::new(),
            tla: None,
            tla_used: false,
            beam: None,
            beam_used: false,
            result: Decoded::new(text.into(), confidence),
            decoder: Decoder::Greedy,
        }
    }

    /// 白地に、黒い四角を並べた 2 行の画像。
    fn two_lines() -> Image {
        Image::from_fn_u8(160, 64, Layout::Gray, |x, y, _| {
            let row = (8..20).contains(&y) || (40..52).contains(&y);
            if row && (10..140).contains(&x) && x % 20 < 9 {
                0
            } else {
                255
            }
        })
        .unwrap()
    }

    /// 明るいページに暗い面が 2 段。上の面には明るい文字列が 2 つ、下の面には文字が無い。
    fn two_panels() -> Image {
        Image::from_fn_u8(560, 240, Layout::Gray, |x, y, _| {
            let upper = (16..100).contains(&y);
            if !(40..360).contains(&x) || !(upper || (124..208).contains(&y)) {
                return 240;
            }
            let caption = (60..116).contains(&x) && (x - 60) % 10 < 6 && (40..56).contains(&y);
            let value = (250..306).contains(&x) && (x - 250) % 7 < 3 && (44..62).contains(&y);
            if upper && (caption || value) { 245 } else { 35 }
        })
        .unwrap()
    }

    /// 白いページの、薄い太い縦線が 3 本の 1 行。
    fn pale_bars() -> Image {
        Image::from_fn_u8(240, 64, Layout::Gray, |x, y, _| {
            if (8..16).contains(&y) && (10..50).contains(&x) && (x - 10) % 14 < 12 {
                150
            } else {
                255
            }
        })
        .unwrap()
    }

    /// 白いページの 6 行。行ごとに縦線の幅と間隔が違う。
    fn six_lines() -> Image {
        Image::from_fn_u8(200, 150, Layout::Gray, |x, y, _| {
            let (row, offset) = (y / 24, y % 24);
            let line = row < 6 && (6..18).contains(&offset) && (10..20 + 25 * row).contains(&x);
            if line && (x - 10) % (6 + 3 * row) < 2 + row {
                0
            } else {
                255
            }
        })
        .unwrap()
    }

    /// 試験のモデルのクラスの文字を替えたエンジン。国旗 (ID 3) と空白 (ID 4) のクラスは、試験の画像の
    /// どのフレームでも値が大きい。この 2 つに文字を割り当てると、読んだ文字列がモデルの計算の
    /// 端数に左右されない。
    fn relabeled(labels: &[(usize, &str)]) -> Engine {
        let model = tiny_with(|meta| {
            for &(id, label) in labels {
                meta["recognition"]["classes"][id] = label.into();
            }
        })
        .unwrap();
        Engine::new(model).unwrap()
    }

    /// 国旗のクラスの文字列の先頭の文字。
    const FLAG: &str = "\u{1f1ef}";

    /// 入力の値のビット列の FNV-1a。
    fn input_bits(input: &Tensor) -> u64 {
        fnv(input.data().iter().flat_map(|v| v.to_bits().to_le_bytes()))
    }

    /// 行ごとの記録。結果の行が [`Engine::recognize`] の行と同じことも確かめる (何も読めなかった
    /// 行は、結果に入らない)。
    fn traces(engine: &Engine, image: &Image, options: &Options) -> Vec<LineTrace> {
        let prep = engine.prepare(image, options).unwrap();
        let result = engine.recognize(image, options).unwrap();
        let traces: Vec<_> = (0..prep.lines.len())
            .map(|i| {
                let trace = engine.trace_line(&prep, i, options).unwrap();
                assert_eq!(trace.line.bbox, prep.lines[i].rect);
                assert_eq!(trace.line.confidence, trace.voted.confidence);
                trace
            })
            .collect();
        // 組の無いページでは、記録から決めた結果の行は、どれも記録の行。何も読めなかった行は `None`
        let expected: Vec<_> = traces
            .iter()
            .map(|trace| (!is_blank(&trace.line.text)).then(|| trace.line.clone()))
            .collect();
        assert_eq!(engine.result_lines(&prep, &traces).unwrap(), expected);
        let kept: Vec<_> = expected.into_iter().flatten().collect();
        assert_eq!(result.lines, kept);
        traces
    }

    fn texts(traces: &[LineTrace]) -> Vec<&str> {
        traces.iter().map(|t| t.line.text.as_str()).collect()
    }

    #[test]
    fn an_extension_is_kept_only_when_it_adds_one_end_mark() {
        // 延ばす前の読みの行末に、句読点が 1 字増える
        for cut in [false, true] {
            for mark in ["｡", "､", ".", ",", "･", "·", ":", ";"] {
                let extended = format!("外に出る{mark}");
                assert!(adds_an_end_mark(&extended, "外に出る", cut), "{mark}");
            }
            // 句読点でない字 (台詞送りの印、罫の端、ノンブル、かっこ、小書きの仮名)
            for other in ["▼", "一", "-", "3", "o", "!", "?", "｣", "っ"] {
                let extended = format!("外に出る{other}");
                assert!(!adds_an_end_mark(&extended, "外に出る", cut), "{other}");
            }
            // 読みが同じ、2 字増える、本文の読みが変わる、本文の頭が欠ける、本文が読めない
            assert!(!adds_an_end_mark("外に出る｡", "外に出る｡", cut));
            assert!(!adds_an_end_mark("外に出る｡｡", "外に出る", cut));
            assert!(!adds_an_end_mark("外に出ろ｡", "外に出る", cut));
            assert!(!adds_an_end_mark("出る｡", "外に出る", cut));
            assert!(!adds_an_end_mark("｡", "", cut));
            assert!(!adds_an_end_mark("｡", "…", cut));
            assert!(!adds_an_end_mark("", "", cut));
        }
        // 枠が行末の字を切っていた行では、延ばす前の読みの行末の記号 1 字 (切れた字の読み) が、
        // 句読点に替わってもよい。字や数字が替わるとき、記号が 2 字のときは、本文の読みが変わっている
        for misread in ["…", "“", "'", "°", "."] {
            let unextended = format!("外に出る{misread}");
            assert!(
                adds_an_end_mark("外に出る｡", &unextended, true),
                "{misread}"
            );
            assert!(
                !adds_an_end_mark("外に出る｡", &unextended, false),
                "{misread}"
            );
        }
        for letter in ["o", "0", "ー", "外に出る……"] {
            assert!(!adds_an_end_mark(
                "外に出｡",
                &format!("外に出{letter}"),
                true
            ));
        }
        assert!(!adds_an_end_mark("外に出｡", "外に出る", true));
    }

    #[test]
    fn the_shorter_line_is_returned_unless_the_reading_confirms_the_extension() {
        let engine = tiny_engine();
        let options = Options::default();
        let prep = engine.prepare(&two_lines(), &options).unwrap();
        let read = |text: &str, rect: Rect| {
            let mut trace = engine.trace_line(&prep, 0, &options).unwrap();
            trace.line.text = text.into();
            trace.line.bbox = rect;
            trace
        };
        let (long, short) = (Rect::new(0, 0, 10, 60), Rect::new(0, 0, 10, 40));
        // 行末に句読点が増えれば、延ばした側
        let kept = settle(
            read("あa｡", long),
            read("あa", short),
            Target::EndMark { cut: false },
        );
        assert_eq!((kept.line.text.as_str(), kept.line.bbox), ("あa｡", long));
        let extension = kept.extension.unwrap();
        assert!(extension.kept);
        assert_eq!(extension.extended.bbox, long);
        assert_eq!(extension.unextended.bbox, short);
        // 増えた字が句読点でなければ、延ばす前の側
        let dropped = settle(
            read("あa▼", long),
            read("あa", short),
            Target::EndMark { cut: false },
        );
        assert_eq!(
            (dropped.line.text.as_str(), dropped.line.bbox),
            ("あa", short)
        );
        let extension = dropped.extension.unwrap();
        assert!(!extension.kept);
        assert_eq!(extension.extended.text, "あa▼");
        // 枠が切っていた字の読み (「…」) が句読点に替わるのは、切っていた行だけ
        let cut = settle(
            read("あa｡", long),
            read("あa…", short),
            Target::EndMark { cut: true },
        );
        assert_eq!((cut.line.text.as_str(), cut.line.bbox), ("あa｡", long));
        let whole = settle(
            read("あa｡", long),
            read("あa…", short),
            Target::EndMark { cut: false },
        );
        assert_eq!((whole.line.text.as_str(), whole.line.bbox), ("あa…", short));
    }

    #[test]
    fn the_extension_also_records_whether_the_readings_before_the_dictionary_append_an_end_mark() {
        let engine = tiny_engine();
        let options = Options::default();
        let prep = engine.prepare(&two_lines(), &options).unwrap();
        // 辞書を当てた後の文字列 `text` と、当てる前の文字列 `before` を読んだ記録
        let read = |text: &str, before: &str| {
            let mut trace = engine.trace_line(&prep, 0, &options).unwrap();
            trace.line.text = text.into();
            trace.spaces.after = before.into();
            trace
        };
        let flags = |extended: LineTrace, unextended: LineTrace, cut: bool| {
            let extension = settle(extended, unextended, Target::EndMark { cut })
                .extension
                .unwrap();
            (extension.kept, extension.mark_appended_before_dictionary)
        };
        // どちらの読みでも、句読点が 1 字増える。辞書を当てる前の読みは、幅をそろえて比べる
        let both = flags(read("あa｡", "あa。"), read("あa", "あa"), false);
        assert_eq!(both, (true, true));
        // 辞書の書き換えで、句読点が増えた読みになった (当てる前は、句読点でない字が増えた)
        let rewritten = flags(read("あa｡", "あao"), read("あa", "あa"), false);
        assert_eq!(rewritten, (true, false));
        // 辞書を当てる前だけ、句読点が増える
        let undone = flags(read("あa▼", "あa｡"), read("あa", "あa"), false);
        assert_eq!(undone, (false, true));
        // 枠が行末の字を切っていた列で、切れた字の読み (「…」) が句読点に替わった。延長は採るが、
        // 句読点を足しただけの読みではない。足しただけなら、切っていた列でも数える
        let replaced = flags(read("あa｡", "あa｡"), read("あa…", "あa…"), true);
        assert_eq!(replaced, (true, false));
        let appended = flags(read("あa｡", "あa｡"), read("あa", "あa"), true);
        assert_eq!(appended, (true, true));
    }

    #[test]
    fn a_bar_line_is_dropped_only_when_the_stretched_line_reads_the_bar() {
        let engine = tiny_engine();
        let options = Options::default();
        let mut prep = engine.prepare(&two_lines(), &options).unwrap();
        // 1 行目を、2 行目の枠の棒まで延ばした行とし、2 行目と組にする
        // 棒は、行末の側
        let pair = |line: usize, bar: usize| EndBar {
            line,
            bar,
            trailing: true,
        };
        prep.end_bars = vec![pair(0, 1)];
        let (long, bar_rect) = (prep.lines[0].rect, prep.lines[1].rect);
        let short = Rect::new(long.x, long.y, long.width - 1, long.height);
        let read = |index: usize, text: &str| {
            let mut trace = engine.trace_line(&prep, index, &options).unwrap();
            trace.line.text = text.into();
            trace
        };
        let ends = Bars {
            leading: None,
            trailing: Some(Bar::Outside),
        };
        // 延ばした枠と延ばす前の枠の読みから、延長を確かめた行の記録
        let stretched = |extended: &str, unextended: &str| {
            let mut shorter = read(0, unextended);
            shorter.line.bbox = short;
            settle(read(0, extended), shorter, Target::Bars(ends))
        };
        let lines = |line: &LineTrace, bar: &LineTrace| -> Vec<Option<(String, Rect)>> {
            let found = engine.result_lines(&prep, &[line.clone(), bar.clone()]);
            let found = found.unwrap().into_iter();
            found.map(|l| l.map(|l| (l.text, l.bbox))).collect()
        };
        let line = |text: &str, rect: Rect| Some((text.to_string(), rect));
        // 延長を採り、棒の枠を単独で読んだ文字列が 1 字か空なら、棒の行を外し、行は延ばした枠の行
        let kept = stretched("あaー", "あa");
        for bar in ["_", "1", "ー", ""] {
            let found = lines(&kept, &read(1, bar));
            assert_eq!(found, [line("あaー", long), None], "{bar}");
        }
        // 棒の枠の読みが 2 字以上なら、別の文字列の行。行は延ばす前の枠の行に戻す (同じ字が 2 度
        // 出ない)
        let found = lines(&kept, &read(1, "aa"));
        assert_eq!(found, [line("あa", short), line("aa", bar_rect)]);
        // 延長を採らなかった行 (増えた字が横棒の字でない) は、延ばす前の枠の行のまま。棒の行も返す
        let refused = stretched("あa▼", "あa");
        let found = lines(&refused, &read(1, "_"));
        assert_eq!(found, [line("あa", short), line("_", bar_rect)]);
        // 延ばす前の枠が棒を切っていて、その読みが棒の字で終わる行は、延ばした枠の読みが乱れて延長を
        // 採らなくても、棒を読んでいる。棒の枠の読みが 1 字以下なら、棒の行を外す
        let cut = Bars {
            leading: None,
            trailing: Some(Bar::Cut),
        };
        let read_cut = |extended: &str, unextended: &str| {
            let mut shorter = read(0, unextended);
            shorter.line.bbox = short;
            settle(read(0, extended), shorter, Target::Bars(cut))
        };
        let garbled = read_cut("xa1ー", "あaー");
        assert!(!garbled.extension.as_ref().unwrap().kept);
        let found = lines(&garbled, &read(1, "0"));
        assert_eq!(found, [line("あaー", short), None]);
        let found = lines(&garbled, &read(1, "00"));
        assert_eq!(found, [line("あaー", short), line("00", bar_rect)]);
        // 延ばす前の読みが棒の字で終わらない行と、棒が枠の外にあった行は、棒の行も返す
        let found = lines(&read_cut("xa1ー", "あa"), &read(1, "0"));
        assert_eq!(found, [line("あa", short), line("0", bar_rect)]);
        let found = lines(&stretched("xa1ー", "あaー"), &read(1, "0"));
        assert_eq!(found, [line("あaー", short), line("0", bar_rect)]);
        // 延ばした枠の読みが棒の字で終わらない行 (延ばした先は、棒でない字。延ばす前の読みの
        // 「ー」は、枠の中の別の字) も、棒の行を返す
        let found = lines(&read_cut("あaー0", "あaー"), &read(1, "0"));
        assert_eq!(found, [line("あaー", short), line("0", bar_rect)]);
        // 先頭の側の棒は、読みの先頭の字で見る
        let lead = Bars {
            leading: Some(Bar::Cut),
            trailing: None,
        };
        let read_lead = |extended: &str, unextended: &str| {
            let mut shorter = read(0, unextended);
            shorter.line.bbox = short;
            settle(read(0, extended), shorter, Target::Bars(lead))
        };
        let dropped = |line: &LineTrace, trailing: bool| {
            let traces = [line.clone(), read(1, "0")];
            let mut lines: Vec<_> = traces.iter().map(|t| Some(t.line.clone())).collect();
            let pair = EndBar {
                line: 0,
                bar: 1,
                trailing,
            };
            settle_bars(&mut lines, &traces, &[pair]);
            lines[1].is_none()
        };
        assert!(dropped(&read_lead("一x1a", "一あa"), false));
        assert!(!dropped(&read_lead("一x1a", "一あa"), true));
        assert!(!dropped(&read_lead("0x1a", "一あa"), false));
        // 両端の棒がそれぞれ枠を持つ行は、どちらの読みも 1 字以下のときだけ、両方を外す
        let pairs = [pair(0, 1), pair(0, 2)];
        let settled = |second: &str| {
            let traces = [kept.clone(), read(1, "_"), read(1, second)];
            let mut lines: Vec<_> = traces.iter().map(|t| Some(t.line.clone())).collect();
            settle_bars(&mut lines, &traces, &pairs);
            let texts = lines.into_iter().map(|l| l.map(|l| l.text));
            texts.collect::<Vec<_>>()
        };
        let text = |text: &str| Some(text.to_string());
        assert_eq!(settled("-"), [text("あaー"), None, None]);
        assert_eq!(settled("aa"), [text("あa"), text("_"), text("aa")]);
        // 組の番号が行の外を指すとき、延長の記録が無い行は、何も変えない
        let traces = [read(0, "あa"), read(1, "_")];
        let mut lines: Vec<_> = traces.iter().map(|t| Some(t.line.clone())).collect();
        settle_bars(&mut lines, &traces, &[pairs[0], pair(0, 7)]);
        assert!(lines.iter().all(Option::is_some));
    }

    #[test]
    fn a_mark_line_is_dropped_only_when_the_column_reads_it_as_one_end_mark() {
        let engine = tiny_engine();
        let options = Options::default();
        let mut prep = engine.prepare(&two_lines(), &options).unwrap();
        // 1 行目を、2 行目の枠の字 (島は 4 x 4) まで延ばした列とし、2 行目と組にする
        let (long, mark_rect) = (prep.lines[0].rect, prep.lines[1].rect);
        prep.end_marks = vec![EndMark {
            column: 0,
            mark: 1,
            ink: Rect::new(mark_rect.x, mark_rect.y, 4, 4),
            reading: Some('｡'),
        }];
        let short = Rect::new(long.x, long.y, long.width - 1, long.height);
        // 行 `index` の読みを、辞書を当てた後の文字列 `text` と、当てる前の文字列 `before` にした記録
        let read = |index: usize, text: &str, before: &str| {
            let mut trace = engine.trace_line(&prep, index, &options).unwrap();
            trace.line.text = text.into();
            trace.spaces.after = before.into();
            trace
        };
        // 延ばした枠と延ばす前の枠の、(辞書を当てた後、前) の読みから、延長を確かめた列の記録
        let column = |extended: [&str; 2], unextended: [&str; 2]| {
            let mut shorter = read(0, unextended[0], unextended[1]);
            shorter.line.bbox = short;
            settle(
                read(0, extended[0], extended[1]),
                shorter,
                Target::EndMark { cut: false },
            )
        };
        let lines = |column: &LineTrace, mark: &LineTrace| -> Vec<Option<(String, Rect)>> {
            let found = engine.result_lines(&prep, &[column.clone(), mark.clone()]);
            let found = found.unwrap().into_iter();
            found.map(|l| l.map(|l| (l.text, l.bbox))).collect()
        };
        let line = |text: &str, rect: Rect| Some((text.to_string(), rect));
        // 延長を採り、句読点の枠を単独で読んだ文字列が 1 字 (句点の読み違いの「o」「0」も) か空なら、
        // 句読点の行を外し、列は延ばした枠の行
        let confirmed = column(["あa｡", "あa。"], ["あa", "あa"]);
        for mark in ["o", "0", "｡", ""] {
            let found = lines(&confirmed, &read(1, mark, mark));
            let expected = match mark {
                "｡" => [line("あa｡", long), None],
                // 組にしなかった句読点の枠も、何も読めなければ行として返さない
                "" => [line("あa", short), None],
                _ => [line("あa", short), line(mark, mark_rect)],
            };
            assert_eq!(found, expected, "{mark}");
        }
        // 輪を単独で「o」と読んだときは、本文に依らない升目の読みも句点なら採る。
        let ambiguous = [confirmed.clone(), read(1, "o", "o")];
        for verified in [true, false] {
            let mut checked = 0;
            let found = settle_marks(&ambiguous, &prep.end_marks, |_, _| {
                checked += 1;
                Ok(verified)
            })
            .unwrap();
            assert_eq!(checked, 1);
            assert_eq!(found[1].is_none(), verified);
        }
        // どちらの枠でも最初から句点を読めたときと、単独枠が語を含むときには読み直さない。
        for (mark, merged) in [("｡", true), ("oo", false)] {
            let traces = [confirmed.clone(), read(1, mark, mark)];
            let found =
                settle_marks(&traces, &prep.end_marks, |_, _| panic!("unused cell")).unwrap();
            assert_eq!(found[1].is_none(), merged);
        }
        // 小さな点は、単独でも本文の末尾でも、辞書の前後を通して同じ点と読めたときだけまとめる。
        let dots = column(["あa.", "あa."], ["あa", "あa"]);
        for (text, before, keep) in [(".", ".", true), ("･", "･", false), (".", "o", false)] {
            assert_eq!(
                takes_the_mark(
                    dots.extension.as_ref().unwrap(),
                    &read(1, text, before),
                    Some('.')
                ),
                keep
            );
        }
        assert!(!takes_the_mark(
            confirmed.extension.as_ref().unwrap(),
            &read(1, "o", "o"),
            None
        ));
        // 句読点の枠の読みが 2 字以上なら、別の文字列の行。列は延ばす前の枠の行に戻す (同じ字が
        // 2 度出ない)。辞書を当てた後だけ 1 字になる読みも同じ
        for (text, before) in [("oo", "oo"), ("o", "o.")] {
            let found = lines(&confirmed, &read(1, text, before));
            assert_eq!(
                found,
                [line("あa", short), line(text, mark_rect)],
                "{before}"
            );
        }
        // 延長を採らなかった列 (増えた字が句読点でない) も、2 行のまま
        let refused = column(["あa▼", "あa▼"], ["あa", "あa"]);
        let found = lines(&refused, &read(1, "o", "o"));
        assert_eq!(found, [line("あa", short), line("o", mark_rect)]);
        let changed_mark = column(["あa｡", "あa、"], ["あa", "あa"]);
        let found = lines(&changed_mark, &read(1, "｡", "｡"));
        assert_eq!(found, [line("あa", short), line("｡", mark_rect)]);
        // 辞書の書き換えで延長を採った列 (辞書を当てる前の読みでは、句読点でない字が増えた) も同じ
        let rewritten = column(["あa｡", "あao"], ["あa", "あa"]);
        assert!(rewritten.extension.as_ref().unwrap().kept);
        let found = lines(&rewritten, &read(1, "o", "o"));
        assert_eq!(found, [line("あa", short), line("o", mark_rect)]);
        // 延ばす前の枠が字を切っていて、切れた字の読み (「…」) が句読点に替わった列も同じ。列だけを
        // 延ばすなら採る読みだが、別の行を外すには、延ばす前の読みが本文そのものであること
        let mut shorter = read(0, "あa…", "あa…");
        shorter.line.bbox = short;
        let replaced = settle(
            read(0, "あa｡", "あa｡"),
            shorter,
            Target::EndMark { cut: true },
        );
        assert!(replaced.extension.as_ref().unwrap().kept);
        let found = lines(&replaced, &read(1, "o", "o"));
        assert_eq!(found, [line("あa…", short), line("o", mark_rect)]);
        // 辞書を当てる前は「あa…」に句点を足した読み (「あa…。」) で、辞書を当てた後は、切れた字の
        // 読みが句点に替わった読み (「あa｡」)。辞書を当てた後の読みでも、足しただけであること
        let mut shorter = read(0, "あa…", "あa…");
        shorter.line.bbox = short;
        let rewritten = settle(
            read(0, "あa｡", "あa…。"),
            shorter,
            Target::EndMark { cut: true },
        );
        let extension = rewritten.extension.as_ref().unwrap();
        assert!(extension.kept && extension.mark_appended_before_dictionary);
        let found = lines(&rewritten, &read(1, "o", "o"));
        assert_eq!(found, [line("あa…", short), line("o", mark_rect)]);
        // 記録の数が行の数と違う
        let error = engine.result_lines(&prep, &[confirmed]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn a_line_with_a_shorter_part_is_read_twice_and_traced_like_it_is_recognized() {
        let engine = tiny_engine();
        let options = Options::default();
        let mut prep = engine.prepare(&two_lines(), &options).unwrap();
        let plain = engine.trace_line(&prep, 0, &options).unwrap();
        assert!(plain.extension.is_none());
        // 延ばす前の入力が、延ばした入力と同じ行。読みに何も増えないので、延ばす前の矩形の行を返す
        let line = &mut prep.lines[0];
        let shorter = Rect::new(
            line.rect.x,
            line.rect.y,
            line.rect.width,
            line.rect.height - 1,
        );
        line.unextended = Some(Unextended {
            rect: shorter,
            inputs: line.inputs.clone(),
            content_width: line.content_width,
            cut: false,
            target: Target::EndMark { cut: false },
        });
        let trace = engine.trace_line(&prep, 0, &options).unwrap();
        assert_eq!(trace.line.text, plain.line.text);
        assert_eq!(trace.line.bbox, shorter);
        let extension = trace.extension.unwrap();
        assert!(!extension.kept);
        assert_eq!(extension.extended, plain.line);
        assert_eq!(extension.unextended, trace.line);
    }

    fn voted(traces: &[LineTrace]) -> Vec<&str> {
        traces.iter().map(|t| t.voted.text.as_str()).collect()
    }

    #[test]
    fn a_band_without_labels_keeps_its_projected_line() {
        let engine = tiny_engine();
        let image = two_panels();
        let accurate = Options {
            mode: Mode::Accurate,
            ..Options::default()
        };
        let prep = engine.prepare(&image, &accurate).unwrap();
        assert_eq!(
            prep.inversion,
            Inversion {
                threshold: 35,
                dark_fraction: 0.3925,
                inverted: false
            }
        );
        assert_eq!(
            prep.binarization,
            Binarization {
                threshold: 35,
                foreground_ratio: 0.3925,
                method: BinarizeMethod::Otsu
            }
        );
        let orientation = prep.orientation;
        assert_eq!(orientation.detected, Orientation::Vertical);
        assert!(!orientation.looks_vertical);
        assert_eq!(orientation.used, Orientation::Horizontal);
        // 射影は面ごとに 1 行。上の面は 2 つのラベルに分かれ、文字の無い下の面は、余白を切り詰めた
        // 行のまま残る
        let bands = [Rect::new(0, 16, 560, 84), Rect::new(0, 124, 560, 84)];
        let lines = [
            Rect::new(60, 40, 56, 16),
            Rect::new(250, 44, 52, 18),
            Rect::new(19, 124, 362, 84),
        ];
        assert_eq!(prep.layout.method, LineMethod::ColorPanels);
        assert_eq!(prep.layout.detected, bands);
        assert_eq!(prep.layout.after_tiny_mark, bands);
        // 切り詰めの記録は、面に分ける前の 2 行のもの
        assert_eq!(prep.layout.trimmed, [true, true]);
        let panels = prep.layout.panel_refinement.as_ref().unwrap();
        assert_eq!(panels.method, LineMethod::Projection);
        assert_eq!(panels.before, [Rect::new(19, 16, 362, 84), lines[2]]);
        use crate::diagnostics::LineOrigin::{Kept, PanelLabel};
        assert_eq!(panels.origins, [PanelLabel(0), PanelLabel(0), Kept(1)]);
        for (i, rect) in panels.before.iter().enumerate() {
            assert_eq!(
                prep.layout.trimmed[i],
                *rect != prep.layout.after_tiny_mark[i]
            );
        }
        assert_eq!(prep.layout.lines, lines);
        // ラベルは入力面から、残った行はページのグレーから入力を作る。値は (内容の幅, 入力の幅,
        // 元のグレー・太らせたもの・細らせたものの入力のビット列)
        let expected: [(usize, usize, [u64; 3]); 3] = [
            (
                34,
                40,
                [
                    0x4e03_3348_cf2b_7925,
                    0xea64_51c7_6cb5_7925,
                    0xb1b3_25a0_616d_7925,
                ],
            ),
            (
                28,
                32,
                [
                    0x6009_7449_014a_2a65,
                    0x881b_4534_b345_7cc5,
                    0xdcee_7bed_03d1_cc35,
                ],
            ),
            (
                34,
                40,
                [
                    0xa618_6ff5_94b1_b465,
                    0x02e0_f04e_c389_fca5,
                    0xffb3_9200_154d_1ca7,
                ],
            ),
        ];
        let auto = engine.prepare(&image, &Options::default()).unwrap();
        assert_eq!(prep.lines.len(), 3);
        for (i, (line, (content_width, width, bits))) in prep.lines.iter().zip(expected).enumerate()
        {
            assert_eq!(line.rect, lines[i]);
            assert_eq!(line.direction, Direction::Horizontal);
            assert!(line.ruby.is_empty());
            assert_eq!(line.content_width, content_width, "line {i}");
            for input in &line.inputs {
                assert_eq!(input.shape(), [1, 3, 8, width], "line {i}");
            }
            assert_eq!(
                line.inputs.iter().map(input_bits).collect::<Vec<_>>(),
                bits,
                "line {i}"
            );
            // 通常の読み方の入力は、元のグレーの入力と同じ
            assert_eq!(auto.lines[i].content_width, content_width);
            assert_eq!(auto.lines[i].inputs, line.inputs[..1]);
        }
    }

    #[test]
    fn the_record_of_a_line_has_its_decodes_vote_and_position() {
        let engine = tiny_engine();
        let image = two_panels();
        let once = traces(&engine, &image, &Options::default());
        let spaced = format!("{FLAG} {FLAG}");
        // 3 行目の読みは空白だけ。何も読めなかった行として、結果の文字列は空にする
        assert_eq!(texts(&once), [spaced.as_str(), FLAG, ""]);
        assert_eq!(once[2].voted.text, " ");
        let frames = [20, 16, 20];
        for (i, trace) in once.iter().enumerate() {
            // 出力は入力ごとに [1, 入力の幅 / 2, クラスの数]
            assert_eq!(trace.outputs.len(), 1);
            assert_eq!(trace.outputs[0].shape(), [1, frames[i], 5]);
            let [decode] = trace.decodes.as_slice() else {
                panic!("line {i} has one decode");
            };
            assert_eq!(decode.decoder, Decoder::Greedy);
            assert_eq!(decode.result, decode.greedy);
            assert!(decode.beam.is_none() && !decode.beam_used && !decode.tla_used);
            assert_eq!(trace.vote, None);
            assert_eq!(trace.voted, decode.result);
            // 英数字が無いので、空白は確かめない
            assert_eq!(
                trace.spaces,
                Spaces {
                    checked: false,
                    variant: None,
                    before: trace.voted.text.clone(),
                    after: trace.voted.text.clone()
                }
            );
            assert!(!trace.small_kana.corrected);
        }
        let spans = |trace: &LineTrace| -> Vec<(char, usize, usize)> {
            trace.decodes[0]
                .spans
                .iter()
                .map(|s| (s.character, s.start, s.end))
                .collect()
        };
        let flag = FLAG.chars().next().unwrap();
        assert_eq!(
            spans(&once[0]),
            [(flag, 0, 18), (' ', 18, 19), (flag, 19, 20)]
        );
        assert_eq!(spans(&once[1]), [(flag, 0, 16)]);
        assert_eq!(spans(&once[2]), [(' ', 0, 20)]);
        // 空白だけを読んだ行は、フレームを通した集計も試す
        assert!(once[0].decodes[0].tla.is_none() && once[1].decodes[0].tla.is_none());
        assert_eq!(once[2].decodes[0].tla.as_ref().unwrap().text, " ");
        // 1 文字の行だけ、ページの高さに対する行の中心を記録する
        let centers = |traces: &[LineTrace]| -> Vec<Option<f32>> {
            traces.iter().map(|t| t.small_kana.center).collect()
        };
        assert_eq!(
            centers(&once),
            [None, Some(53.0 / 240.0), Some(166.0 / 240.0)]
        );

        let accurate = Options {
            mode: Mode::Accurate,
            ..Options::default()
        };
        let thrice = traces(&engine, &image, &accurate);
        let read = |trace: &LineTrace| -> Vec<String> {
            assert_eq!(trace.outputs.len(), 3);
            trace
                .decodes
                .iter()
                .map(|d| d.result.text.replace(FLAG, "J"))
                .collect()
        };
        assert_eq!(read(&thrice[0]), ["J J", "J", "J"]);
        assert_eq!(read(&thrice[1]), ["J", "J", "J"]);
        assert_eq!(read(&thrice[2]), [" ", " J ", "J J J"]);
        let vote = |winner: &str, votes, fallback_to_original| {
            Some(Vote {
                winner: winner.into(),
                votes,
                fallback_to_original,
            })
        };
        assert_eq!(thrice[0].vote, vote(FLAG, 2, false));
        assert_eq!(thrice[1].vote, vote(FLAG, 3, false));
        assert_eq!(thrice[2].vote, vote(" ", 1, true));
        assert_eq!(voted(&thrice), [FLAG, FLAG, " "]);
        assert_eq!(texts(&thrice), [FLAG, FLAG, ""]);
        // 票で 1 文字になった行にも中心が付く
        assert_eq!(
            centers(&thrice),
            [Some(48.0 / 240.0), Some(53.0 / 240.0), Some(166.0 / 240.0)]
        );
    }

    #[test]
    fn japanese_applies_to_each_variant_and_full_keeps_the_model_labels() {
        let engine = relabeled(&[(3, "汉"), (4, "한")]);
        let image = two_panels();
        let options = Options {
            mode: Mode::Accurate,
            charset: Charset::Full,
            ..Options::default()
        };
        let all = traces(&engine, &image, &options);
        assert_eq!(voted(&all), ["汉", "汉", "한"]);
        let japanese = Options {
            mode: Mode::Accurate,
            ..Options::default()
        };
        assert_eq!(japanese.charset, Charset::Japanese);
        for line in traces(&engine, &image, &japanese) {
            assert_eq!(line.decodes.len(), 3);
            for read in line.decodes {
                assert!(!read.result.text.contains(['汉', '한']));
            }
        }
    }

    #[test]
    fn japanese_reads_the_new_form_and_full_and_jis_keep_the_old_form() {
        // 国旗の代わりに旧字体の「戰」、空白の代わりに新字体の「戦」を読むエンジン。残りの 2 つの
        // クラスは、日本語と JIS のどちらの文字集合にも無い字にして、「戰」を選べないフレームで
        // 比べるのを blank と「戦」だけにする
        let engine = relabeled(&[(1, "汉"), (2, "한"), (3, "戰"), (4, "戦")]);
        let image = two_panels();
        // 貪欲な復号の結果を比べる (ビーム探索は、下で別に確かめる)
        let read = |charset, allowed_chars: Option<&str>| {
            let options = Options {
                charset,
                allowed_chars: allowed_chars.map(str::to_owned),
                beam_width: 1,
                ..Options::default()
            };
            let lines = traces(&engine, &image, &options);
            lines
                .iter()
                .map(|line| line.voted.text.clone())
                .collect::<Vec<_>>()
        };
        // モデルの全部のクラスと、JIS の文字集合は、旧字体をそのまま読む
        for charset in [Charset::Full, Charset::Jis] {
            assert_eq!(read(charset, None), ["戰戦戰", "戰", "戦"], "{charset:?}");
        }
        // 日本語の文字集合 (既定) は旧字体を選ばない。「戰」を読んでいたフレームは、新字体の「戦」に
        // なる
        assert_eq!(Options::default().charset, Charset::Japanese);
        assert_eq!(read(Charset::Japanese, None), ["戦", "戦", "戦"]);
        // 文字を指定しても、旧字体は選ばない。旧字体を選ぶには、全部のクラスを使う文字集合と合わせる
        assert_eq!(read(Charset::Japanese, Some("戦戰")), ["戦", "戦", "戦"]);
        assert_eq!(read(Charset::Full, Some("戦戰")), ["戰戦戰", "戰", "戦"]);
        // 旧字体だけを指定すると、日本語の文字集合では選べる字が無く、どの行の読みも空になる
        // (`recognize` は、読みが空の行を返さない)
        assert_eq!(read(Charset::Japanese, Some("戰")), ["", "", ""]);
        let only_old = Options {
            allowed_chars: Some("戰".into()),
            ..Options::default()
        };
        assert!(
            engine
                .recognize(&image, &only_old)
                .unwrap()
                .lines
                .is_empty()
        );

        // 読み方を替えても、確信度の低い行にビーム探索を試しても、旧字体は出ない
        for mode in [Mode::Auto, Mode::Accurate] {
            let options = Options {
                mode,
                ..Options::default()
            };
            let mut searched = 0;
            for line in traces(&engine, &image, &options) {
                assert!(!line.voted.text.contains('戰'), "{mode:?}");
                for read in &line.decodes {
                    assert!(!read.greedy.text.contains('戰'), "{mode:?}");
                    assert!(!read.result.text.contains('戰'), "{mode:?}");
                    if let Some(beam) = &read.beam {
                        searched += 1;
                        assert!(!beam.text.contains('戰'), "{mode:?}");
                    }
                }
            }
            assert!(searched > 0, "{mode:?}: beam search was tried");
        }
    }

    #[test]
    fn explicit_allowlists_and_legacy_jis_still_disable_beam_search() {
        let engine = tiny_engine();
        let image = two_panels();
        for (charset, allowed_chars) in [
            (Charset::Jis, None),
            (Charset::Japanese, Some("aあ".into())),
            (Charset::Full, Some("aあ".into())),
        ] {
            let options = Options {
                charset,
                allowed_chars,
                beam_threshold: 1.0,
                ..Options::default()
            };
            for line in traces(&engine, &image, &options) {
                assert!(line.decodes[0].beam.is_none());
            }
        }
    }

    #[test]
    fn restricted_lines_skip_spaces_kana_and_the_dictionary_but_not_the_width() {
        // 国旗の代わりに全角の A、空白の代わりに「あ」を読むエンジン
        let dictionary = Dictionary::parse("A\tx\nＡ\tｚ\nぁ\tＹ\n").unwrap();
        let engine = relabeled(&[(2, "b"), (3, "Ａ"), (4, "あ")]).with_dictionary(dictionary);
        let image = two_panels();
        let centers = [None, Some(53.0 / 240.0), Some(166.0 / 240.0)];
        // 文字を絞らなければ、辞書を当て、最後に幅をそろえる。辞書のキーは幅をそろえる前の文字列に
        // 当たるので、全角の A の規則だけが当たる。行が 3 つあるページなので、下寄りの 1 文字の「あ」は
        // 小書きにしない (小書きの規則も当たらない)。JIS の文字に絞っても同じ
        for charset in [Charset::Japanese, Charset::Full, Charset::Jis] {
            let options = Options {
                charset,
                ..Options::default()
            };
            let free = traces(&engine, &image, &options);
            assert_eq!(voted(&free), ["ＡあＡ", "Ａ", "あ"], "{charset:?}");
            assert_eq!(texts(&free), ["zあz", "z", "あ"], "{charset:?}");
            for (trace, center) in free.iter().zip(centers) {
                assert_eq!(
                    trace.small_kana,
                    SmallKana {
                        center,
                        corrected: false
                    }
                );
            }
        }
        // 文字を指定すると、辞書に通さない。行の中心は記録し、幅はそろえる
        let options = Options {
            allowed_chars: Some("Aあ".into()),
            ..Options::default()
        };
        let restricted = traces(&engine, &image, &options);
        assert_eq!(voted(&restricted), ["ＡあＡ", "Ａ", "あ"]);
        assert_eq!(texts(&restricted), ["AあA", "A", "あ"]);
        for (trace, center) in restricted.iter().zip(centers) {
            assert_eq!(
                trace.small_kana,
                SmallKana {
                    center,
                    corrected: false
                }
            );
        }
    }

    /// 白いページの下寄りに、細い縦線を並べた 1 行。`upper` なら、その上にもう 1 行ある。
    fn low_line(upper: bool) -> Image {
        Image::from_fn_u8(120, 64, Layout::Gray, |x, y, _| {
            let low = (40..52).contains(&y) && (30..86).contains(&x) && (x - 30) % 7 < 3;
            let top = upper && (6..18).contains(&y) && (10..110).contains(&x) && x % 20 < 9;
            if low || top { 0 } else { 255 }
        })
        .unwrap()
    }

    #[test]
    fn a_low_single_kana_is_small_only_on_a_page_with_one_line() {
        // 国旗の代わりに「つ」を読むエンジン。空白のクラスは、日本語の文字集合に無い字にして、行の
        // 読みを「つ」だけにする。辞書は小書きの「っ」だけを置き換える
        let dictionary = Dictionary::parse("っ\tＹ\n").unwrap();
        let engine = relabeled(&[(3, "つ"), (4, "한")]).with_dictionary(dictionary);
        let small = |center: f32, corrected| SmallKana {
            center: Some(center),
            corrected,
        };
        // 行が 1 つだけのページ (1 字の枠) では、下寄りの 1 文字の仮名を小書きにしてから、辞書を当て、
        // 幅をそろえる
        let alone = traces(&engine, &low_line(false), &Options::default());
        assert_eq!(voted(&alone), ["つ"]);
        assert_eq!(texts(&alone), ["Y"]);
        assert_eq!(alone[0].small_kana, small(46.0 / 64.0, true));
        // 文字を指定すると、行が 1 つだけのページでも小書きにしない
        let options = Options {
            allowed_chars: Some("つ".into()),
            ..Options::default()
        };
        let restricted = traces(&engine, &low_line(false), &options);
        assert_eq!(texts(&restricted), ["つ"]);
        assert_eq!(restricted[0].small_kana, small(46.0 / 64.0, false));
        // 上にもう 1 行あるページでは、同じ高さにある同じ行を小書きにしない (行の中心は記録する)。
        // どちらの行の矩形も、上下に同じ数の余白を含むので、中心は、インクの中心のまま
        let stacked = traces(&engine, &low_line(true), &Options::default());
        assert_eq!(voted(&stacked), ["つ", "つ"]);
        assert_eq!(texts(&stacked), ["つ", "つ"]);
        assert_eq!(stacked[0].line.bbox, Rect::new(17, 4, 95, 16));
        assert_eq!(stacked[1].line.bbox, Rect::new(27, 38, 58, 16));
        assert_eq!(stacked[0].small_kana, small(12.0 / 64.0, false));
        assert_eq!(stacked[1].small_kana, small(46.0 / 64.0, false));
    }

    #[test]
    fn spaces_are_checked_on_the_first_input_that_reads_the_voted_text() {
        // 国旗の代わりに A を読むエンジン
        let engine = relabeled(&[(3, "A")]);
        let spaces = |checked, variant| Spaces {
            checked,
            variant,
            before: "A A".into(),
            after: "A A".into(),
        };
        // 英数字が 2 字以上あれば確かめる。文字を指定したときは確かめない
        let image = two_panels();
        let free = traces(&engine, &image, &Options::default());
        assert_eq!(free[0].spaces, spaces(true, Some(0)));
        let options = Options {
            allowed_chars: Some("A ".into()),
            ..Options::default()
        };
        let restricted = traces(&engine, &image, &options);
        assert_eq!(restricted[0].spaces, spaces(false, None));
        // 元のグレーの入力が票と違う文字列を読んだときは、同じ文字列を読んだ最初の入力を使う。
        // 縦線のインクぎりぎりの領域を渡して読む (検出した行の枠は、上下に余白を含み、3 つの入力の
        // 読みが分かれない)
        let options = Options {
            mode: Mode::Accurate,
            ..Options::default()
        };
        let region = LineRegion::new(Rect::new(8, 8, 44, 8));
        let prep = engine
            .prepare_lines(&pale_bars(), &[region], &options)
            .unwrap();
        let line = engine.trace_line(&prep, 0, &options).unwrap();
        assert_eq!(line.line.bbox, region.rect);
        assert_eq!(
            line.decodes
                .iter()
                .map(|d| d.result.text.as_str())
                .collect::<Vec<_>>(),
            ["A", "A A", "A A"]
        );
        assert_eq!(line.spaces, spaces(true, Some(1)));
        assert_eq!(line.line.text, "A A");
    }

    #[test]
    fn lines_are_read_in_page_order_across_batches() {
        let engine = tiny_engine();
        let image = six_lines();
        // (行の幅, 内容の幅, 入力の幅, 入力のビット列)。2 行目からの矩形は、インクのある走査線
        // (12 本) の上下に 2 本ずつの余白を含むので、高さは 16。1 行目は、インクの幅 (8) が高さより
        // 狭い、字が 1 つの行なので、インクのある走査線だけ
        let expected: [(u32, usize, usize, u64); 6] = [
            (14, 9, 16, 0xddae_8256_d04e_7375),
            (36, 18, 24, 0x3325_8f14_3ca7_9b25),
            (58, 29, 32, 0x9aa3_5368_2a0f_9b25),
            (86, 43, 48, 0x1a10_ca16_7a8c_8425),
            (116, 58, 64, 0xfbac_22ef_05db_cd25),
            // モデルが一度に受ける幅 (64) を超える行は、縮めずに自然な幅のまま作る
            (139, 70, 72, 0x3b71_e901_ce8d_2715),
        ];
        for parallelism in [Parallelism::Auto, Parallelism::Serial] {
            let options = Options {
                execution: Execution {
                    parallelism,
                    ..Execution::default()
                },
                ..Options::default()
            };
            let prep = engine.prepare(&image, &options).unwrap();
            assert_eq!(prep.lines.len(), 6);
            for (i, (line, (width, content_width, input_width, bits))) in
                prep.lines.iter().zip(expected).enumerate()
            {
                let (top, height) = if i == 0 { (6, 12) } else { (4, 16) };
                assert_eq!(line.rect, Rect::new(7, top + 24 * i as u32, width, height));
                assert_eq!(line.content_width, content_width);
                let [input] = line.inputs.as_slice() else {
                    panic!("line {i} has one input");
                };
                assert_eq!(input.shape(), [1, 3, 8, input_width]);
                assert_eq!(input_bits(input), bits, "line {i}");
            }
            // 同時に読む行の数 (4) より多い行も、ページの順に返す
            let lines = traces(&engine, &image, &options);
            let spaced = format!("{FLAG} {FLAG}");
            assert_eq!(
                texts(&lines),
                [spaced.as_str(), spaced.as_str(), FLAG, FLAG, FLAG, FLAG]
            );
        }
    }

    #[test]
    fn a_line_wider_than_the_model_is_read_as_one_line() {
        let engine = tiny_engine();
        // 高さ 8・幅 230 の横書きの行と、それを 90° 回した縦書きの行。モデルが一度に受ける幅は 64
        let ink = |x: u32, y: u32| (2..6).contains(&y) && x % 7 < 4 && !(100..112).contains(&x);
        let shade = |on: bool| if on { 0 } else { 255 };
        let row = Image::from_fn_u8(230, 8, Layout::Gray, |x, y, _| shade(ink(x, y))).unwrap();
        let column =
            Image::from_fn_u8(8, 230, Layout::Gray, |x, y, _| shade(ink(y, 7 - x))).unwrap();
        let frames = |image: &Image, direction| {
            let region = LineRegion::new(image.bounds()).direction(direction);
            let options = Options::default();
            let prep = engine.prepare_lines(image, &[region], &options).unwrap();
            assert_eq!(prep.lines[0].content_width, 230);
            assert_eq!(prep.lines[0].inputs[0].shape(), [1, 3, 8, 232]);
            let trace = engine.trace_line(&prep, 0, &options).unwrap();
            assert_eq!(trace.line.bbox, image.bounds());
            let read = engine.recognize_lines(image, &[region], &options).unwrap();
            assert_eq!(read.lines, [trace.line]);
            trace.outputs[0].clone()
        };
        // 出力は、行の全体を 1 度に読んだときと同じ数のフレームで、縦書きでも同じになる
        let output = frames(&row, Direction::Horizontal);
        let narrow = engine
            .model
            .run(
                &Tensor::new(vec![1, 3, 8, 64], vec![0.0; 3 * 8 * 64]).unwrap(),
                &RunOptions::default(),
            )
            .unwrap();
        let per_column = decode::frame_count(&narrow) as f64 / 64.0;
        assert_eq!(output.shape()[1] as f64, 232.0 * per_column);
        assert_eq!(frames(&column, Direction::Vertical), output);
    }

    #[test]
    fn short_lines_are_read_together_up_to_the_width_of_the_longest_line() {
        let engine = tiny_engine();
        // 試験のモデルは高さ 8 で、入力の幅は 8〜64。高さ 8 の行は、矩形の幅がそのまま入力の幅になる
        assert_eq!((engine.spec.height, engine.spec.max_width), (8, 64));
        let line = |width: u32, height: u32, direction| Candidate {
            rect: Rect::new(0, 0, width, height),
            direction,
            ruby: Vec::new(),
            normalized: None,
            unextended: None,
        };
        // 読んでいる途中の行が無いところから、門が続けて始める行の、矩形の幅の列。始めた行を全部
        // 読み終えてから、次を聞く
        let chunks = |lines: Vec<Candidate>, most: usize| -> Vec<Vec<u32>> {
            let mut gate = LineGate::new(&engine, lines, most);
            std::iter::from_fn(|| {
                let started: Vec<_> = std::iter::from_fn(|| gate.start()).collect();
                let widths: Vec<u32> = started.iter().map(|(c, _)| c.rect.width).collect();
                for (_, ticket) in started {
                    gate.finish(ticket);
                }
                (!widths.is_empty()).then_some(widths)
            })
            .collect()
        };
        let rows = |widths: &[u32]| -> Vec<Candidate> {
            widths
                .iter()
                .map(|&w| line(w, 8, Direction::Horizontal))
                .collect()
        };
        // いちばん長い行は、4 行ずつ
        assert_eq!(
            chunks(rows(&[64; 9]), 16),
            [vec![64; 4], vec![64; 4], vec![64]]
        );
        // 短い行は、幅の合計がいちばん長い行 1 本ぶん (64) に収まる間、スレッドの数まで
        assert_eq!(
            chunks(rows(&[8; 20]), 16),
            [vec![8; 8], vec![8; 8], vec![8; 4]]
        );
        assert_eq!(
            chunks(rows(&[8; 14]), 6),
            [vec![8; 6], vec![8; 6], vec![8; 2]]
        );
        // スレッドが少なくても、4 行までは取る
        assert_eq!(chunks(rows(&[8; 9]), 1), [vec![8; 4], vec![8; 4], vec![8]]);
        // 行の順は変えない。収まらない行の手前で区切る
        assert_eq!(
            chunks(rows(&[8, 8, 8, 8, 8, 64, 8, 8, 24, 24, 16]), 16),
            [vec![8, 8, 8, 8, 8], vec![64, 8, 8, 24], vec![24, 16]]
        );
        // 縦書きの列は、回した後の幅 (列の高さ) で数える。大きさの無い行は、いちばん長い行として数える
        let columns: Vec<Candidate> = (0..6).map(|_| line(8, 64, Direction::Vertical)).collect();
        assert_eq!(chunks(columns, 16), [vec![8; 4], vec![8; 2]]);
        let mut mixed = rows(&[8; 4]);
        mixed.push(line(0, 8, Direction::Horizontal));
        assert_eq!(chunks(mixed, 16), [vec![8; 4], vec![0]]);
        // 入力面を持つ行は、その面の大きさで数える
        let label = |width: usize| {
            Candidate::label(
                Rect::new(0, 0, 3, 3),
                Plane::from_vec(width, 8, vec![255; width * 8]),
            )
        };
        let labels: Vec<Candidate> = (0..9).map(|_| label(16)).collect();
        assert_eq!(chunks(labels, 16), [vec![3; 4], vec![3; 4], vec![3]]);
        // 行を 1 つ読み終えると、次の行を始められる (始めた行の全部が終わるのを待たない)
        let mut gate = LineGate::new(&engine, rows(&[64, 64, 64, 64, 64, 8, 8, 8]), 16);
        let mut reading: Vec<_> = std::iter::from_fn(|| gate.start()).collect();
        assert_eq!(reading.len(), 4);
        let (_, ticket) = reading.remove(0);
        gate.finish(ticket);
        // 長い行が 3 行残っている。4 行目までは幅によらず始めるが、5 行目は幅が収まらない
        let (next, ticket) = gate.start().unwrap();
        assert_eq!((next.rect.width, ticket), (64, 64));
        assert!(gate.start().is_none());
        // 長い行が全部終わると、残りの短い行を続けて始める
        for (_, ticket) in reading {
            gate.finish(ticket);
        }
        gate.finish(64);
        let short: Vec<_> = std::iter::from_fn(|| gate.start()).collect();
        assert_eq!(short.len(), 3);
        assert!(
            short
                .iter()
                .all(|(line, ticket)| (line.rect.width, *ticket) == (8, 8))
        );
        let labels: Vec<Candidate> = (0..9).map(|_| label(8)).collect();
        assert_eq!(chunks(labels, 16), [vec![3; 8], vec![3]]);
    }

    #[test]
    fn the_vote_takes_agreement_then_confidence_then_the_original() {
        let (voted, record) = vote(&[decode("a", 0.5)]);
        assert_eq!((voted.text.as_str(), record), ("a", None));
        let (voted, record) = vote(&[decode("a", 0.5), decode("b", 0.9), decode("b", 0.7)]);
        assert_eq!((voted.text.as_str(), voted.confidence), ("b", 0.9));
        assert_eq!(
            record,
            Some(Vote {
                winner: "b".into(),
                votes: 2,
                fallback_to_original: false
            })
        );
        let (voted, record) = vote(&[decode("a", 0.5), decode("b", 0.9), decode("c", 0.7)]);
        assert_eq!((voted.text.as_str(), voted.confidence), ("a", 0.5));
        assert!(record.unwrap().fallback_to_original);
        assert_eq!(vote(&[]).0, Decoded::default());
    }

    #[test]
    fn spaces_are_restored_from_the_first_input_that_spells_the_voted_text() {
        // 高さ 8・幅 64 の入力 (8 フレーム)。列 8〜15 と 48〜55 に暗い字がある
        let mut data = vec![1.0f32; 3 * 8 * 64];
        for y in 0..8 {
            for x in (8..16).chain(48..56) {
                data[y * 64 + x] = -1.0;
            }
        }
        let input = Tensor::new(vec![1, 3, 8, 64], data).unwrap();
        let inputs = [input.clone(), input];
        let spelled = |text: &str, frames: &[usize]| DecodeTrace {
            spans: text
                .chars()
                .zip(frames)
                .map(|(character, &start)| crate::diagnostics::Span {
                    character,
                    start,
                    end: start + 1,
                })
                .collect(),
            ..decode(text, 0.5)
        };
        let rect = Rect::new(0, 0, 64, 8);
        let restore = |voted: &str, decodes: &[DecodeTrace], enabled| {
            let spaces = restore_spaces(voted, decodes, &inputs, &[8, 8], &rect, enabled);
            assert_eq!(spaces.before, voted);
            (spaces.checked, spaces.variant, spaces.after)
        };
        // 最初の入力は別の文字列を読んだ。2 つ目の入力の文字の位置で、広い空きに空白を入れる
        let decodes = [spelled("a", &[1]), spelled("ab", &[1, 6])];
        assert_eq!(restore("ab", &decodes, true), (true, Some(1), "a b".into()));
        // どの入力も票の文字列を読んでいなければ、確かめても変えない
        assert_eq!(
            restore("ab", &decodes[..1], true),
            (true, None, "ab".into())
        );
        // 文字を指定したときと、英数字が 2 字に満たないときは確かめない
        assert_eq!(restore("ab", &decodes, false), (false, None, "ab".into()));
        assert_eq!(restore("a", &decodes, true), (false, None, "a".into()));
    }

    #[test]
    fn only_supported_recognition_models_are_accepted() {
        let engine = tiny_engine();
        assert_eq!(engine.classes.len(), 5);
        assert!(engine.dictionary().is_none());
        let engine = engine.with_dictionary(Dictionary::parse("a\tb\n").unwrap());
        assert_eq!(engine.dictionary().map(Dictionary::len), Some(1));
        assert!(format!("{engine:?}").contains("Engine"));
        for values in ["logits", "log_probabilities"] {
            let model =
                tiny_with(|meta| meta["recognition"]["output"]["values"] = values.into()).unwrap();
            assert_eq!(
                Engine::new(model).unwrap_err().kind(),
                ErrorKind::UnsupportedFormat,
                "{values}"
            );
        }
    }

    #[test]
    fn recognize_matches_prepare_and_trace() {
        let engine = tiny_engine();
        let image = two_lines();
        for mode in [Mode::Auto, Mode::Accurate] {
            for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                let options = Options {
                    mode,
                    execution: Execution {
                        parallelism,
                        ..Execution::default()
                    },
                    ..Options::default()
                };
                let result = engine.recognize(&image, &options).unwrap();
                assert_eq!((result.width, result.height), (160, 64));
                assert_eq!(result.lines.len(), 2);
                let prep = engine.prepare(&image, &options).unwrap();
                assert_eq!(prep.layout.method, LineMethod::Projection);
                assert!(prep.layout.panel_refinement.is_none());
                // 行と列の射影の鋭さが近いページ。横書きとして読む
                assert_eq!(prep.orientation.used, Orientation::Mixed);
                assert!(prep.inverted_gray.is_none());
                assert_eq!(prep.lines.len(), 2);
                for (i, line) in prep.lines.iter().enumerate() {
                    let variants = if mode == Mode::Accurate { 3 } else { 1 };
                    assert_eq!(line.inputs.len(), variants);
                    assert_eq!(line.direction, Direction::Horizontal);
                    let trace = engine.trace_line(&prep, i, &options).unwrap();
                    assert_eq!(trace.outputs.len(), variants);
                    assert_eq!(trace.decodes.len(), variants);
                    assert_eq!(trace.vote.is_some(), variants > 1);
                    assert_eq!(trace.line, result.lines[i]);
                    assert_eq!(trace.line.bbox, line.rect);
                }
                assert_eq!(
                    engine.trace_line(&prep, 2, &options).unwrap_err().kind(),
                    ErrorKind::InvalidArgument
                );
            }
        }
    }

    #[test]
    fn restricted_lines_and_traces_exclude_unlisted_characters() {
        let engine = tiny_engine().with_dictionary(Dictionary::parse("a\tb\n").unwrap());
        let image = two_lines();
        for allowed in ["a", "123"] {
            let options = Options {
                allowed_chars: Some(allowed.into()),
                mode: Mode::Accurate,
                ..Options::default()
            };
            let prep = engine.prepare(&image, &options).unwrap();
            assert_eq!(prep.lines.len(), 2);
            let result = engine.recognize(&image, &options).unwrap();
            let mut returned = result.lines.iter();
            for i in 0..2 {
                let trace = engine.trace_line(&prep, i, &options).unwrap();
                assert!(!trace.spaces.checked);
                assert!(trace.line.text.chars().all(|c| allowed.contains(c)));
                // 何も読めなかった行は、ページの結果に入らない
                if !trace.line.text.is_empty() {
                    assert_eq!(returned.next(), Some(&trace.line));
                }
            }
            assert_eq!(returned.next(), None);
            if allowed == "123" {
                // 文字の表に無い字だけを許すと、どの行も何も読めない
                assert!(result.lines.is_empty());
            }
        }
    }

    #[test]
    fn text_drawn_only_in_alpha_reads_as_on_white_paper() {
        let engine = tiny_engine();
        let paper = two_lines();
        let ink = Image::from_fn_u8(paper.width(), paper.height(), Layout::Rgba, |x, y, c| {
            if c == 3 {
                255 - paper.row(y)[x as usize]
            } else {
                0
            }
        })
        .unwrap();
        let options = Options::default();
        let expected = engine.recognize(&paper, &options).unwrap();
        assert_eq!(expected.lines.len(), 2);
        assert_eq!(engine.recognize(&ink, &options).unwrap(), expected);
    }

    #[test]
    fn dark_pages_give_the_same_lines_and_inputs() {
        let engine = tiny_engine();
        let light = Image::from_fn_u8(1200, 32, Layout::Gray, |x, y, _| {
            if (8..20).contains(&y) && (12..130).contains(&x) && x % 20 < 9 {
                0
            } else {
                255
            }
        })
        .unwrap();
        let dark = Image::from_fn_u8(1200, 32, Layout::Gray, |x, y, _| {
            255 - light.row(y)[x as usize]
        })
        .unwrap();
        let options = Options::default();
        let a = engine.prepare(&light, &options).unwrap();
        let b = engine.prepare(&dark, &options).unwrap();
        assert!(!a.inversion.inverted && b.inversion.inverted);
        assert!(b.inverted_gray.is_some());
        assert_eq!(a.lines.len(), 1);
        assert_eq!(a.lines[0].rect, b.lines[0].rect);
        assert_eq!(a.lines[0].inputs, b.lines[0].inputs);
        // 余白を切り詰めた行
        assert!(a.layout.trimmed[0]);
        assert!(a.lines[0].rect.width < 140);
    }

    #[test]
    fn a_small_dark_page_of_dense_text_gives_the_same_line_as_its_light_page() {
        // 16 px の字 2 つを 12 px に縮めて (画の縁がにじむ) 並べた 36 × 22 の暗いページと、明暗を入れ替えた
        // ページ。にじんだ画素まで数えると、明るい画素は外接矩形の半分以上を埋めるが、暗いページは
        // 反転され、行の矩形 (字の高さに、上下の余白を足したもの) と入力が、明るいページと同じになる
        let engine = tiny_engine();
        let art: Vec<&[u8]> = include_str!("../tests/data/vertical-column-3.txt")
            .lines()
            .map(str::as_bytes)
            .collect();
        // 升目 k の字 (16 × 16) を 3 倍に広げ、4 × 4 の箱の平均で 12 × 12 に縮めたときの、画素 (x, y) の
        // 被覆率 (16 分のいくつ)
        let cover = |k: usize, x: usize, y: usize| {
            (0..16)
                .filter(|i| art[8 + 16 * k + (4 * y + i / 4) / 3][8 + (4 * x + i % 4) / 3] == b'#')
                .count() as u32
        };
        let dark = Image::from_fn_u8(36, 22, Layout::Gray, |x, y, _| {
            let (x, y) = (x as usize, y as usize);
            if (6..30).contains(&x) && (5..17).contains(&y) {
                (24 + 211 * cover((x - 6) / 12, (x - 6) % 12, y - 5) / 16) as u8
            } else {
                24
            }
        })
        .unwrap();
        let light = Image::from_fn_u8(36, 22, Layout::Gray, |x, y, _| {
            255 - dark.row(y)[x as usize]
        })
        .unwrap();
        let options = Options::default();
        let a = engine.prepare(&light, &options).unwrap();
        let b = engine.prepare(&dark, &options).unwrap();
        assert!(!a.inversion.inverted && b.inversion.inverted);
        assert_eq!((a.lines.len(), b.lines.len()), (1, 1));
        assert!(a.lines[0].rect.y > 0 && a.lines[0].rect.height < 22);
        assert_eq!(a.lines[0].rect, b.lines[0].rect);
        assert_eq!(a.lines[0].inputs, b.lines[0].inputs);
    }

    #[test]
    fn effective_detector_scale_depends_on_the_area_read() {
        let detector =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../miwake-nn/tests/data/tiny-det.mwk");
        let engine = tiny_engine().with_detector(detector, 1.0).unwrap();
        let image = Image::from_fn_u8(128, 2176, Layout::Gray, |_, _, _| 255).unwrap();
        let options = Options::default();
        let page = engine.recognize(&image, &options).unwrap();
        assert_eq!(page.detection, Detection::Learned { scale: 1.0 });
        assert_eq!(page.effective_detector_scale, Some(0.5));

        // 切り出した範囲はモデルの上限内。寸法を 32 の倍数に丸めても倍率は変わらない。
        let area = Rect::new(0, 100, 120, 150);
        let crop = engine.recognize_in(&image, area, &options).unwrap();
        assert_eq!(crop.detection, page.detection);
        assert_eq!(crop.effective_detector_scale, Some(1.0));
        let small = engine
            .recognize_in(&image, Rect::new(0, 0, 128, 64), &options)
            .unwrap();
        assert_eq!(small.detection, Detection::Classic);
        assert_eq!(small.effective_detector_scale, None);
        let given = engine
            .recognize_lines(&image, &[LineRegion::new(area)], &options)
            .unwrap();
        assert_eq!(given.effective_detector_scale, None);
    }

    #[test]
    fn a_glyph_of_an_upper_and_a_lower_part_is_one_line() {
        // 1 字だけの 48 × 48 の画像。字は、上の部分 (3 本の縦画を横画でつないだ形。幅 20・高さ 8) と、
        // 3 画素あけた下の部分 (「口」の形。幅 28・高さ 21) からなる。上の部分は、下の部分に対して
        // ルビの位置と大きさだが、行にほかの字が無いので、ルビにせず、字の全体を 1 行にする
        let engine = tiny_engine();
        let image = Image::from_fn_u8(48, 48, Layout::Gray, |x, y, _| {
            let (dx, dy) = (x.wrapping_sub(10), y.wrapping_sub(8));
            let upper = (4..24).contains(&dx) && dy < 8 && (dy >= 6 || (dx - 4) % 9 < 2);
            let lower = dx < 28
                && (11..32).contains(&dy)
                && !((2..26).contains(&dx) && (13..30).contains(&dy));
            if upper || lower { 20 } else { 240 }
        })
        .unwrap();
        for ruby_separation in [false, true] {
            let options = Options {
                ruby_separation,
                ..Options::default()
            };
            let prep = engine.prepare(&image, &options).unwrap();
            assert_eq!(prep.layout.method, LineMethod::Projection);
            assert_eq!(prep.layout.detected.len(), 2);
            assert_eq!(prep.layout.lines, [Rect::new(0, 8, 48, 32)]);
            assert_eq!(prep.lines.len(), 1);
            assert!(prep.lines[0].ruby.is_empty(), "{ruby_separation}");
            let page = engine.recognize(&image, &options).unwrap();
            assert_eq!(page.detection, Detection::Classic);
            assert!(page.lines.iter().all(|line| line.ruby.is_empty()));
        }
    }

    #[test]
    fn a_gradient_only_crop_has_no_detected_line_but_keeps_a_given_region() {
        let engine = tiny_engine();
        let options = Options::default();
        for dark in [false, true] {
            let image = Image::from_fn_u8(144, 24, Layout::Gray, |_, y, _| {
                let value = 100 - 2 * y as u8;
                if dark { value } else { 255 - value }
            })
            .unwrap();
            let prep = engine.prepare(&image, &options).unwrap();
            assert!(prep.lines.is_empty() && prep.layout.lines.is_empty());
            let region = LineRegion::new(image.bounds());
            let given = engine.prepare_lines(&image, &[region], &options).unwrap();
            assert_eq!(given.layout.lines, [image.bounds()]);
            assert_eq!(given.lines.len(), 1);
        }
    }

    #[test]
    fn blank_pages_have_no_lines() {
        let engine = tiny_engine();
        let blank = Image::from_fn_u8(96, 32, Layout::Gray, |_, _, _| 255).unwrap();
        for mode in [Mode::Auto, Mode::Accurate] {
            let options = Options {
                mode,
                ..Options::default()
            };
            let expected = OcrResult {
                width: blank.width(),
                height: blank.height(),
                detection: Detection::Classic,
                effective_detector_scale: None,
                lines: Vec::new(),
            };
            let result = engine.recognize(&blank, &options).unwrap();
            assert_eq!(result, expected);
            assert_eq!(result.full_text(), "");
            let given = engine.recognize_lines(&blank, &[], &options).unwrap();
            assert_eq!(
                given,
                OcrResult {
                    detection: Detection::Given,
                    ..expected
                }
            );
            let prep = engine.prepare(&blank, &options).unwrap();
            assert!(prep.lines.is_empty());
            assert!(prep.layout.panel_refinement.is_none());
            let given = engine.prepare_lines(&blank, &[], &options).unwrap();
            assert_eq!(given.layout.method, LineMethod::Given);
            assert!(given.gray.same_pixels(&blank));
            assert!(given.binary.same_pixels(&prep.binary));
        }
    }

    #[test]
    fn accurate_page_filters_are_only_needed_for_lines_without_their_own_plane() {
        let engine = tiny_engine();
        let gray = to_gray(&two_lines());
        let mode = Mode::Accurate;
        let full = variants(gray.clone(), mode);
        let local = crate::testutil::plane(12, 32, |x, y| (x * 9 + y * 3) as u8);
        let column = Candidate {
            rect: Rect::new(20, 4, 12, 32),
            direction: Direction::Vertical,
            ruby: Vec::new(),
            normalized: Some(local.clone()),
            unextended: Some(layout::Shorter {
                rect: Rect::new(20, 4, 12, 24),
                normalized: Some(local),
                target: Target::EndMark { cut: false },
            }),
        };
        let mut shorter_uses_page = column.clone();
        shorter_uses_page.unextended.as_mut().unwrap().normalized = None;
        let row = Candidate {
            rect: Rect::new(10, 40, 130, 12),
            direction: Direction::Horizontal,
            ruby: Vec::new(),
            normalized: None,
            unextended: None,
        };
        for (lines, count) in [
            (vec![], 1),
            (vec![column.clone()], 1),
            (vec![shorter_uses_page], 3),
            (vec![column, row], 3),
        ] {
            let page = page_variants(gray.clone(), mode, &lines);
            assert_eq!(page.len(), count);
            // 句点の再確認には、行の入力面によらず元のグレーが要る。
            assert_eq!(page[0], gray);
            for line in lines {
                let prepare = |planes: &[Plane]| {
                    engine
                        .prepare_line(
                            planes,
                            line.clone(),
                            &Options {
                                mode,
                                ..Options::default()
                            },
                            LineSource::Detect(None),
                        )
                        .unwrap()
                };
                let got = prepare(&page);
                let expected = prepare(&full);
                assert_eq!(got.inputs, expected.inputs);
                assert_eq!(
                    got.unextended.map(|s| s.inputs),
                    expected.unextended.map(|s| s.inputs)
                );
            }
        }
    }

    #[test]
    fn views_are_read_in_their_own_coordinates() {
        let engine = tiny_engine();
        let image = two_lines();
        let view = image.crop(Rect::new(0, 32, 160, 32)).unwrap();
        let options = Options::default();
        let whole = engine.recognize(&image, &options).unwrap();
        let part = engine.recognize(&view, &options).unwrap();
        assert_eq!((part.width, part.height), (160, 32));
        assert_eq!(part.lines.len(), 1);
        assert_eq!(part.lines[0].bbox.y + 32, whole.lines[1].bbox.y);
        assert_eq!(part.lines[0].text, whole.lines[1].text);
    }

    #[test]
    fn invalid_options_and_cancellation_are_reported() {
        let engine = tiny_engine();
        let image = two_lines();
        let options = Options {
            beam_threshold: f32::NAN,
            ..Options::default()
        };
        assert_eq!(
            engine.recognize(&image, &options).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        let cancel = Cancel::new();
        cancel.cancel();
        let options = Options {
            execution: Execution {
                cancel: Some(cancel),
                ..Execution::default()
            },
            ..Options::default()
        };
        assert_eq!(
            engine.recognize(&image, &options).unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        assert_eq!(
            engine.prepare(&image, &options).unwrap_err().kind(),
            ErrorKind::Cancelled
        );
    }

    /// 読んだ行の矩形と書字方向の領域。
    fn regions_of(result: &OcrResult) -> Vec<LineRegion> {
        result.lines.iter().map(LineRegion::from).collect()
    }

    #[test]
    fn given_regions_are_read_like_the_detected_lines() {
        let engine = tiny_engine();
        let image = six_lines();
        for mode in [Mode::Auto, Mode::Accurate] {
            for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                let options = Options {
                    mode,
                    execution: Execution {
                        parallelism,
                        ..Execution::default()
                    },
                    ..Options::default()
                };
                let page = engine.recognize(&image, &options).unwrap();
                assert_eq!(page.detection, Detection::Classic);
                let regions = regions_of(&page);
                assert_eq!(regions.len(), 6);
                // 同時に読む行の数 (4) より多い領域も、渡した順に 1 行ずつ返す
                let given = engine.recognize_lines(&image, &regions, &options).unwrap();
                assert_eq!((given.width, given.height), (200, 150));
                assert_eq!(given.detection, Detection::Given);
                assert_eq!(given.lines, page.lines);

                // 行の入力は、ページを読むときと同じ
                let detected = engine.prepare(&image, &options).unwrap();
                let prep = engine.prepare_lines(&image, &regions, &options).unwrap();
                assert_eq!(prep.layout.method, LineMethod::Given);
                assert_eq!(prep.layout.lines, detected.layout.lines);
                assert!(prep.layout.detected.is_empty() && prep.layout.after_tiny_mark.is_empty());
                assert!(prep.layout.ruby.is_none() && prep.layout.panel_refinement.is_none());
                assert!(prep.detection.is_none());
                // 射影の値は測り、採った向きは領域の向きから決める
                assert_eq!(prep.orientation.detected, detected.orientation.detected);
                assert_eq!(
                    prep.orientation.row_sharpness,
                    detected.orientation.row_sharpness
                );
                assert_eq!(prep.orientation.used, Orientation::Horizontal);
                for (i, (line, expected)) in prep.lines.iter().zip(&detected.lines).enumerate() {
                    assert_eq!(
                        (line.rect, line.direction, line.content_width),
                        (expected.rect, expected.direction, expected.content_width)
                    );
                    assert!(line.ruby.is_empty());
                    assert_eq!(line.inputs, expected.inputs, "line {i}");
                    let trace = engine.trace_line(&prep, i, &options).unwrap();
                    assert_eq!(trace.line, given.lines[i]);
                }

                // ページの順に並べ直さない
                let reversed: Vec<_> = regions.iter().rev().copied().collect();
                let backwards = engine.recognize_lines(&image, &reversed, &options).unwrap();
                let expected: Vec<_> = page.lines.iter().rev().cloned().collect();
                assert_eq!(backwards.lines, expected);
            }
        }
    }

    #[test]
    fn trimming_changes_only_the_input_of_given_horizontal_lines() {
        let image = crate::testutil::plane(64, 24, |x, y| {
            if (5..19).contains(&y) && x % 8 == 3 {
                0
            } else {
                255
            }
        })
        .to_image()
        .unwrap();
        let original = tiny_engine();
        let trimmed = tiny_engine().with_trimmed_line_margins();
        let whole = LineRegion::new(image.bounds());
        let inner = LineRegion::new(Rect::new(0, 2, 64, 20));
        let vertical = whole.direction(Direction::Vertical);
        for mode in [Mode::Auto, Mode::Accurate] {
            let options = Options {
                mode,
                ..Options::default()
            };
            let before = original
                .prepare_lines(&image, &[whole, vertical, inner], &options)
                .unwrap();
            let after = trimmed
                .prepare_lines(&image, &[whole, vertical], &options)
                .unwrap();
            assert_ne!(before.lines[0].content_width, after.lines[0].content_width);
            assert_eq!(after.lines[0].inputs, before.lines[2].inputs);
            assert_eq!(after.lines[0].rect, whole.rect);
            assert_eq!(after.lines[1].inputs, before.lines[1].inputs);
            let page = trimmed
                .recognize_lines(&image, &[whole, vertical], &options)
                .unwrap();
            assert_eq!(page.lines[0].bbox, whole.rect);
            assert_eq!(
                trimmed.trace_line(&after, 0, &options).unwrap().line,
                page.lines[0]
            );
            assert_eq!(
                original.recognize(&image, &options).unwrap().lines,
                trimmed.recognize(&image, &options).unwrap().lines
            );
        }
    }

    #[test]
    fn every_region_keeps_its_line_even_when_nothing_is_read() {
        let engine = tiny_engine();
        let image = two_lines();
        let page = engine.recognize(&image, &Options::default()).unwrap();
        let whole = LineRegion::new(image.bounds());
        let margin = LineRegion::new(Rect::new(0, 24, 160, 8));
        let regions = [whole, margin, LineRegion::from(&page.lines[1]), whole];
        // 文字の表に無い字だけを許すと、どの領域も何も読めない。行は領域の数だけ残る
        let options = Options {
            allowed_chars: Some("123".into()),
            ..Options::default()
        };
        let empty = engine.recognize_lines(&image, &regions, &options).unwrap();
        assert_eq!(empty.lines.len(), 4);
        for (line, region) in empty.lines.iter().zip(regions) {
            assert_eq!((line.bbox, line.direction), (region.rect, region.direction));
            assert!(line.text.is_empty() && line.ruby.is_empty());
        }
        assert_eq!(empty.full_text(), "\n\n\n");
        // 記録から決めた結果の行も、領域ごとに 1 行 (何も読めなくても外さない)
        let prep = engine.prepare_lines(&image, &regions, &options).unwrap();
        let read: Vec<_> = (0..4)
            .map(|i| engine.trace_line(&prep, i, &options).unwrap())
            .collect();
        let lines = engine.result_lines(&prep, &read).unwrap();
        assert_eq!(
            lines,
            empty.lines.iter().cloned().map(Some).collect::<Vec<_>>()
        );
        // 行を検出して読むときは、何も読めなかった枠の行を返さない。記録には行が残り、記録から
        // 決めた結果の行は `None` になる
        let prep = engine.prepare(&image, &options).unwrap();
        assert_eq!(prep.lines.len(), 2);
        let detected = engine.recognize(&image, &options).unwrap();
        assert!(detected.lines.is_empty());
        assert_eq!(detected.full_text(), "");
        let read: Vec<_> = (0..2)
            .map(|i| engine.trace_line(&prep, i, &options).unwrap())
            .collect();
        assert!(read.iter().all(|trace| trace.line.text.is_empty()));
        assert_eq!(engine.result_lines(&prep, &read).unwrap(), [None, None]);
        // 重なる領域も、同じ領域も、渡したとおりに読む
        let free = engine
            .recognize_lines(&image, &regions, &Options::default())
            .unwrap();
        assert_eq!(free.lines[2], page.lines[1]);
        assert_eq!(free.lines[0], free.lines[3]);
        // ルビを分ける指定は使わない
        let ruby = Options {
            ruby_separation: true,
            ..Options::default()
        };
        let with_ruby = engine.recognize_lines(&image, &regions, &ruby).unwrap();
        assert_eq!(with_ruby.lines, free.lines);

        // 領域が無ければ行も無い
        let none = engine
            .recognize_lines(&image, &[], &Options::default())
            .unwrap();
        assert_eq!((none.width, none.height), (160, 64));
        assert_eq!(none.detection, Detection::Given);
        assert!(none.lines.is_empty());
        let prep = engine
            .prepare_lines(&image, &[], &Options::default())
            .unwrap();
        assert!(prep.lines.is_empty() && prep.layout.lines.is_empty());
        assert_eq!(prep.orientation.used, Orientation::Mixed);
    }

    #[test]
    fn recognize_in_detects_on_the_intersection_in_image_coordinates() {
        let engine = tiny_engine();
        let image = two_lines();
        let options = Options::default();
        let roi = Rect::new(5, 30, u32::MAX, u32::MAX);
        let crop = image.crop(Rect::new(5, 30, 155, 34)).unwrap();
        let mut expected = engine.recognize(&crop, &options).unwrap();
        assert_eq!(expected.lines.len(), 1);
        expected.width = 160;
        expected.height = 64;
        expected.lines[0].bbox.x += 5;
        expected.lines[0].bbox.y += 30;
        assert_eq!(
            engine.recognize_in(&image, roi, &options).unwrap(),
            expected
        );
        assert!(matches!(
            engine.recognize_in(&image, Rect::new(160, 0, 1, 1), &options),
            Err(Error::InvalidArgument { .. })
        ));
    }

    #[test]
    fn regions_must_lie_inside_the_image() {
        let engine = tiny_engine();
        let image = two_lines();
        let options = Options::default();
        let inside = LineRegion::new(Rect::new(0, 0, 160, 64));
        for (rect, message) in [
            (
                Rect::new(10, 10, 0, 5),
                "regions[1] is empty (0x5 at 10, 10)",
            ),
            (
                Rect::new(10, 10, 5, 0),
                "regions[1] is empty (5x0 at 10, 10)",
            ),
            (
                Rect::new(150, 0, 11, 8),
                "regions[1] (11x8 at 150, 0) is outside the 160x64 image",
            ),
            (
                Rect::new(0, 60, 8, 5),
                "regions[1] (8x5 at 0, 60) is outside the 160x64 image",
            ),
            (
                Rect::new(u32::MAX, 0, 2, 2),
                "regions[1] (2x2 at 4294967295, 0) is outside the 160x64 image",
            ),
        ] {
            let regions = [inside, LineRegion::new(rect)];
            let error = engine
                .recognize_lines(&image, &regions, &options)
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{rect:?}");
            assert!(error.to_string().contains(message), "{error}");
            let error = engine
                .prepare_lines(&image, &regions, &options)
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{rect:?}");
        }
        // 右端と下端が画像の端に重なる矩形は、画像の中
        let corner = [LineRegion::new(Rect::new(152, 56, 8, 8))];
        let read = engine.recognize_lines(&image, &corner, &options).unwrap();
        assert_eq!(read.lines[0].bbox, corner[0].rect);

        // 設定の誤りと中断は、ページを読むときと同じに返す
        let invalid = Options {
            beam_threshold: f32::NAN,
            ..Options::default()
        };
        let expired = Options {
            execution: Execution::default()
                .with_timeout(std::time::Duration::ZERO)
                .unwrap(),
            ..Options::default()
        };
        let cancel = Cancel::new();
        cancel.cancel();
        let cancelled = Options {
            execution: Execution {
                cancel: Some(cancel),
                ..Execution::default()
            },
            ..Options::default()
        };
        for regions in [&[inside][..], &[]] {
            assert_eq!(
                engine
                    .recognize_lines(&image, regions, &invalid)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                engine
                    .recognize_lines(&image, regions, &expired)
                    .unwrap_err()
                    .kind(),
                ErrorKind::TimeLimit
            );
            assert_eq!(
                engine
                    .recognize_lines(&image, regions, &cancelled)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Cancelled
            );
            assert_eq!(
                engine
                    .prepare_lines(&image, regions, &cancelled)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Cancelled
            );
        }
        assert_eq!(
            engine
                .recognize_line(&image, Direction::Horizontal, &cancelled)
                .unwrap_err()
                .kind(),
            ErrorKind::Cancelled
        );
    }

    #[test]
    fn low_glyph_rereading_requires_an_unrestricted_line_and_agreement_before_the_dictionary() {
        let engine = tiny_engine();
        let image = Image::from_fn_u8(180, 72, Layout::Gray, |x, y, _| {
            let body = (12..50).contains(&y) && ((10..60).contains(&x) || (84..135).contains(&x));
            let low = (51..70).contains(&y) && (61..82).contains(&x);
            if body || low { 20 } else { 240 }
        })
        .unwrap();
        let rect = Rect::new(0, 0, 180, 72);
        let regions = [LineRegion::new(rect)];
        let options = Options::default();
        let prep = engine.prepare_lines(&image, &regions, &options).unwrap();
        let original = prep.lines[0].unextended.as_ref().unwrap();
        assert_eq!(original.rect, rect);
        assert_eq!(original.target, Target::LowGlyph);
        let limited = Options {
            allowed_chars: Some("Aあ".into()),
            ..Options::default()
        };
        let restricted = engine.prepare_lines(&image, &regions, &limited).unwrap();
        assert!(restricted.lines[0].unextended.is_none());
        assert_eq!(restricted.lines[0].inputs, original.inputs);
        let reread = engine.trace_line(&prep, 0, &limited).unwrap();
        assert!(reread.extension.is_none());
        let direct = engine.trace_line(&restricted, 0, &limited).unwrap();
        assert_eq!(reread.outputs, direct.outputs);
        assert_eq!(reread.line, direct.line);
        let trace = engine.trace_line(&prep, 0, &options).unwrap();
        let read = |text: &str, before: &str| {
            let mut t = trace.clone();
            t.line.text = text.into();
            t.spaces.after = before.into();
            t
        };
        for (raw, expected) in [("キャラ", "キャラ"), ("キラ", "キラ"), ("キュラ", "キラ")]
        {
            let result = settle(read("キャラ", raw), read("キラ", "キラ"), Target::LowGlyph);
            assert_eq!(result.line.text, expected);
            assert_eq!(result.line.bbox, rect);
        }
    }

    #[test]
    fn given_regions_are_not_corrected_to_small_kana() {
        // 国旗の代わりに「つ」を読むエンジン。辞書は小書きの「っ」だけを置き換える
        let dictionary = Dictionary::parse("っ\tＹ\n").unwrap();
        let engine = relabeled(&[(3, "つ")]).with_dictionary(dictionary);
        let image = low_line(false);
        let options = Options::default();
        // ページとして読むと、行が 1 つだけなので、下寄りの「つ」が小書きになり、辞書に当たる
        let page = engine.recognize(&image, &options).unwrap();
        assert_eq!(page.lines.len(), 1);
        assert_eq!(page.lines[0].text, "Y");
        // 同じ矩形を渡すと、位置では小書きにしない (このページの行は色面から取り出したラベルなので、
        // 入力はページを読むときと同じではない)
        let regions = regions_of(&page);
        let given = engine.recognize_lines(&image, &regions, &options).unwrap();
        assert_eq!(given.lines[0].text, "つ");
        let prep = engine.prepare_lines(&image, &regions, &options).unwrap();
        let trace = engine.trace_line(&prep, 0, &options).unwrap();
        assert_eq!(trace.voted.text, "つ");
        // 行の中心は記録する
        assert_eq!(
            trace.small_kana,
            SmallKana {
                center: Some(46.0 / 64.0),
                corrected: false
            }
        );
        assert_eq!(trace.line, given.lines[0]);
        // 行を切り出した画像を 1 行として読んでも、小書きにしない
        let crop = image.crop(regions[0].rect).unwrap();
        let alone = engine
            .recognize_line(&crop, Direction::Horizontal, &options)
            .unwrap();
        assert_eq!(alone.text, "つ");
    }

    #[test]
    fn a_whole_image_is_read_as_one_line() {
        let engine = tiny_engine();
        let image = two_lines();
        let options = Options::default();
        let page = engine.recognize(&image, &options).unwrap();
        assert_eq!(page.lines.len(), 2);
        for line in &page.lines {
            // 行を切り出した画像は、ページのその行と同じ読みになる。矩形は切り出しの全体
            let crop = image.crop(line.bbox).unwrap();
            let alone = engine
                .recognize_line(&crop, Direction::Horizontal, &options)
                .unwrap();
            assert_eq!(alone.bbox, crop.bounds());
            assert_eq!(alone.direction, Direction::Horizontal);
            assert_eq!(alone.text, line.text);
            assert_eq!(alone.confidence.to_bits(), line.confidence.to_bits());
            assert!(alone.ruby.is_empty());
        }
        // 縦書きを指定すると、90° 回した入力を読む (160 × 64 の列は、高さ 8 に合わせると最小の幅)
        let column = engine
            .recognize_line(&image, Direction::Vertical, &options)
            .unwrap();
        assert_eq!(
            (column.bbox, column.direction),
            (image.bounds(), Direction::Vertical)
        );
        let regions = [LineRegion::new(image.bounds()).direction(Direction::Vertical)];
        let prep = engine.prepare_lines(&image, &regions, &options).unwrap();
        assert_eq!(prep.orientation.used, Orientation::Vertical);
        assert_eq!(prep.lines[0].inputs[0].shape(), [1, 3, 8, 8]);
        assert_eq!(engine.trace_line(&prep, 0, &options).unwrap().line, column);
    }

    #[test]
    fn given_regions_share_the_inversion_and_the_vertical_marks_of_the_page() {
        let engine = tiny_engine();
        let options = Options::default();
        // 暗い地のページは、渡した領域を読むときも反転する
        let light = Image::from_fn_u8(1200, 32, Layout::Gray, |x, y, _| {
            if (8..20).contains(&y) && (12..130).contains(&x) && x % 20 < 9 {
                0
            } else {
                255
            }
        })
        .unwrap();
        let dark = Image::from_fn_u8(1200, 32, Layout::Gray, |x, y, _| {
            255 - light.row(y)[x as usize]
        })
        .unwrap();
        let page = engine.prepare(&light, &options).unwrap();
        let regions = [LineRegion::new(page.lines[0].rect)];
        let given = engine.prepare_lines(&dark, &regions, &options).unwrap();
        assert!(given.inversion.inverted);
        assert_eq!(given.lines[0].inputs, page.lines[0].inputs);
        let result = engine.recognize_lines(&dark, &regions, &options).unwrap();
        assert_eq!(
            result.lines,
            [engine.trace_line(&given, 0, &options).unwrap().line]
        );

        // 縦書きの列。4 つ目の升目には、右上に小さい点 (読点) だけがある
        let column = Image::from_fn_u8(40, 120, Layout::Gray, |x, y, _| {
            let (cell, row) = (y / 20, y % 20);
            let ink = if cell == 3 {
                (24..28).contains(&x) && (2..6).contains(&row)
            } else {
                (11..29).contains(&x) && (1..18).contains(&row)
            };
            if ink { 15 } else { 245 }
        })
        .unwrap();
        let page = engine.prepare(&column, &options).unwrap();
        assert_eq!(page.lines.len(), 1);
        assert_eq!(page.lines[0].direction, Direction::Vertical);
        let rect = page.lines[0].rect;
        let regions = [LineRegion::new(rect).direction(Direction::Vertical)];
        let given = engine.prepare_lines(&column, &regions, &options).unwrap();
        assert_eq!(given.lines[0].inputs, page.lines[0].inputs);
        // どちらも、点を升目の中で動かした面から入力を作る (ページのグレーの切り出しとは違う)
        let plain = line_input(&to_gray(&column), &rect, true, &engine.spec).unwrap();
        assert_ne!(given.lines[0].inputs[0], plain.tensor);
        // 横書きとして渡せば、回さず、点も動かさない
        let sideways = engine
            .prepare_lines(&column, &[LineRegion::new(rect)], &options)
            .unwrap();
        let plain = line_input(&to_gray(&column), &rect, false, &engine.spec).unwrap();
        assert_eq!(sideways.lines[0].inputs[0], plain.tensor);
    }

    #[test]
    fn a_vertical_line_is_read_with_side_margins_around_its_column() {
        let engine = tiny_engine();
        let options = Options::default();
        // 縦書きの列 (幅 18)。射影で見つけた列の矩形は、インクぎりぎりの幅になる
        let column = Image::from_fn_u8(40, 120, Layout::Gray, |x, y, _| {
            let ink = (11..29).contains(&x) && (2..19).contains(&(y % 20));
            if ink { 15 } else { 245 }
        })
        .unwrap();
        let page = engine.prepare(&column, &options).unwrap();
        let line = &page.lines[0];
        assert_eq!(line.direction, Direction::Vertical);
        assert_eq!((line.rect.x, line.rect.width), (11, 18));
        // 入力は、列の左右に幅の半分 (9 画素) の地の色を足した面から作る。このページでは、列の
        // まわりが地の色なので、左右に 9 画素広い矩形の切り出しと同じになる。行の矩形は変わらない
        let gray = to_gray(&column);
        let wide = Rect::new(2, line.rect.y, 36, line.rect.height);
        let padded = line_input(&gray, &wide, true, &engine.spec).unwrap();
        assert_eq!(line.inputs[0], padded.tensor);
        let tight = line_input(&gray, &line.rect, true, &engine.spec).unwrap();
        assert_ne!(line.inputs[0], tight.tensor);
        // 横書きの行は、入力面を作らない (矩形の切り出しが、そのまま入力になる)
        let row = Image::from_fn_u8(120, 40, Layout::Gray, |x, y, _| {
            let ink = (11..29).contains(&y) && (2..19).contains(&(x % 20));
            if ink { 15 } else { 245 }
        })
        .unwrap();
        let page = engine.prepare(&row, &options).unwrap();
        let line = &page.lines[0];
        assert_eq!(line.direction, Direction::Horizontal);
        let whole = line_input(&to_gray(&row), &line.rect, false, &engine.spec).unwrap();
        assert_eq!(line.inputs[0], whole.tensor);
    }

    #[test]
    fn a_detected_row_includes_margins_and_a_given_region_is_read_as_given() {
        let engine = tiny_engine();
        let options = Options::default();
        // 高さ 12 の 2 行 (y 8..20 と 40..52)。射影の行は、インクのある走査線だけの帯
        let image = two_lines();
        let gray = to_gray(&image);
        let page = engine.prepare(&image, &options).unwrap();
        assert_eq!(page.layout.method, LineMethod::Projection);
        assert_eq!(
            page.layout.after_tiny_mark,
            [Rect::new(0, 8, 160, 12), Rect::new(0, 40, 160, 12)]
        );
        // 行の矩形は、上下に 2 行ずつ (高さの 1/8 の切り上げ) の、インクの無い走査線を含む
        let rects = [Rect::new(17, 6, 115, 16), Rect::new(17, 38, 115, 16)];
        assert_eq!(page.layout.lines, rects);
        for (line, rect) in page.lines.iter().zip(rects) {
            assert_eq!(line.rect, rect);
            // 入力は、その矩形の切り出し (入力面は作らず、地の色でも足さない)
            let whole = line_input(&gray, &rect, false, &engine.spec).unwrap();
            assert_eq!(line.inputs[0], whole.tensor);
            assert_eq!(line.content_width, whole.content_width);
        }
        // 結果の行の矩形も同じで、その矩形を領域として渡せば、同じ行を読む
        let read = engine.recognize(&image, &options).unwrap();
        assert_eq!(read.detection, Detection::Classic);
        assert_eq!(read.lines.iter().map(|l| l.bbox).collect::<Vec<_>>(), rects);
        let regions = regions_of(&read);
        let given = engine.recognize_lines(&image, &regions, &options).unwrap();
        assert_eq!(given.lines, read.lines);
        // 渡した領域は、広げずに、渡したまま読む。インクぎりぎりの矩形を渡すと、余白の無い入力になる
        let tight = Rect::new(17, 8, 115, 12);
        let given = engine
            .prepare_lines(&image, &[LineRegion::new(tight)], &options)
            .unwrap();
        assert_eq!((given.lines[0].rect, given.layout.lines[0]), (tight, tight));
        let crop = line_input(&gray, &tight, false, &engine.spec).unwrap();
        assert_eq!(given.lines[0].inputs[0], crop.tensor);
        assert_ne!(given.lines[0].inputs[0], page.lines[0].inputs[0]);
        // ページの上端と下端に付いた行は、広げない (上下のどちらかに、インクの無い走査線が無い)
        let edges = Image::from_fn_u8(160, 40, Layout::Gray, |x, y, _| {
            let row = (0..12).contains(&y) || (28..40).contains(&y);
            if row && (10..140).contains(&x) && x % 20 < 9 {
                0
            } else {
                255
            }
        })
        .unwrap();
        let page = engine.prepare(&edges, &options).unwrap();
        assert_eq!(
            page.layout.lines,
            [Rect::new(17, 0, 115, 12), Rect::new(17, 28, 115, 12)]
        );
    }

    #[test]
    fn a_projected_column_is_trimmed_to_its_ink_and_reads_the_same_as_a_region() {
        let engine = tiny_engine();
        let options = Options::default();
        // 縦書きの列 (幅 18)。上に 40 行、下に 90 行あまりの余白がある。最後の字は、升目の右上の句点
        let column = Image::from_fn_u8(40, 240, Layout::Gray, |x, y, _| {
            let (cell, row) = (y / 20, y % 20);
            let ink = match cell {
                2..=6 => (11..29).contains(&x) && (2..19).contains(&row),
                7 => (24..28).contains(&x) && (2..6).contains(&row),
                _ => false,
            };
            if ink { 15 } else { 245 }
        })
        .unwrap();
        let page = engine.prepare(&column, &options).unwrap();
        assert_eq!(page.lines.len(), 1);
        let line = &page.lines[0];
        assert_eq!(line.direction, Direction::Vertical);
        // インク 42..146 の上下に、列の幅の 1/4 (4 画素) を残す
        assert_eq!(line.rect, Rect::new(11, 38, 18, 112));
        assert_eq!(page.layout.trimmed, [true]);
        // 検出した矩形と向きを領域として渡すと、同じ入力になる (行末の句点の升目も、同じに補う)
        let regions = [LineRegion::new(line.rect).direction(Direction::Vertical)];
        let given = engine.prepare_lines(&column, &regions, &options).unwrap();
        assert_eq!(given.lines[0].inputs, line.inputs);
        // ページの高さの領域は、渡したまま (行の前後の余白ごと) 読むので、入力が変わる
        let whole = [LineRegion::new(Rect::new(11, 0, 18, 240)).direction(Direction::Vertical)];
        let given = engine.prepare_lines(&column, &whole, &options).unwrap();
        assert_ne!(given.lines[0].inputs, line.inputs);
    }

    #[test]
    fn the_dictionary_rewrites_the_text_but_not_the_confidence() {
        let image = two_lines();
        let options = Options::default();
        let plain = tiny_engine().recognize(&image, &options).unwrap();
        // 辞書の置換結果にも通常の幅変換を適用する。
        let words: std::collections::BTreeSet<&str> = plain
            .lines
            .iter()
            .map(|l| l.text.as_str())
            .filter(|t| !t.is_empty() && t.trim() == *t)
            .collect();
        let rules: String = words.iter().map(|w| format!("{w}\tＸ９ｶﾞ\n")).collect();
        let dictionary = Dictionary::parse(&rules).unwrap();
        let corrected = tiny_engine()
            .with_dictionary(dictionary)
            .recognize(&image, &options)
            .unwrap();
        assert_eq!(plain.lines.len(), corrected.lines.len());
        for (a, b) in plain.lines.iter().zip(&corrected.lines) {
            assert_eq!(a.confidence.to_bits(), b.confidence.to_bits());
            assert_eq!(a.bbox, b.bbox);
            if words.contains(a.text.as_str()) {
                assert_eq!(b.text, "X9ガ");
            } else {
                assert_eq!(b.text, a.text);
            }
        }
    }

    #[test]
    fn a_stretched_line_is_kept_when_its_reading_adds_the_bars() {
        let ends = |leading, trailing| Bars { leading, trailing };
        let (out, cut) = (Some(Bar::Outside), Some(Bar::Cut));
        let (lead, trail, both) = (ends(out, None), ends(None, out), ends(out, out));
        // 延ばした側の端に、横棒の字が 1 字増えた
        assert!(adds_bars("一覧", "覧", lead));
        assert!(adds_bars("シスター", "シスタ", trail));
        assert!(adds_bars("-21", "21", lead));
        assert!(adds_bars("ー報酬ー", "報酬", both));
        // 増えた字が横棒の字でない、反対の端に増えた、片方しか増えていない
        assert!(!adds_bars("A覧", "覧", lead));
        assert!(!adds_bars("覧一", "覧", lead));
        assert!(!adds_bars("一覧", "覧", trail));
        assert!(!adds_bars("ー報酬", "報酬", both));
        // 本文の読みが変わった、何も増えていない、本文が読めない
        assert!(!adds_bars("一賢", "覧", lead));
        assert!(!adds_bars("覧", "覧", lead));
        assert!(!adds_bars("一", "", lead));
        assert!(!adds_bars("", "", lead));
        assert!(!adds_bars("一 ", " ", lead));
        // 枠が棒を切っていた側は、切れた棒を記号に読んだ 1 字が、横棒の字に替わってもよい
        let (lead_cut, trail_cut, both_cut) = (ends(cut, None), ends(None, cut), ends(cut, cut));
        assert!(adds_bars("一括受取り", "-括受取り", lead_cut));
        assert!(adds_bars("メニュー", "メニュ･", trail_cut));
        assert!(adds_bars("ー報酬ー", "･報酬-", both_cut));
        assert!(adds_bars("一括受取り", "括受取り", lead_cut));
        assert!(!adds_bars("一括受取り", "-括受取り", lead));
        // 字や数字は、切れた棒の読みに数えない。外すのは 1 字まで。本文が空白だけなら採らない
        assert!(!adds_bars("一括", "A括", lead_cut));
        assert!(!adds_bars("一括", "--括", lead_cut));
        assert!(!adds_bars("一 ", "- ", lead_cut));
        // 棒を切っていた枠でも、棒の字まで読めていたときは、棒の全体を囲む枠を採る
        assert!(adds_bars("メンバー", "メンバー", trail_cut));
        assert!(adds_bars("一括受取り", "一括受取り", lead_cut));
        assert!(!adds_bars("メンバー", "メンバー", trail));
        // 切れた棒の読みを外すのは、枠が棒を切っていた側の端だけ
        let (cut_out, out_cut) = (ends(cut, out), ends(out, cut));
        assert!(adds_bars("ー報酬ー", "-報酬", cut_out));
        assert!(adds_bars("ー報酬ー", "ー報酬", cut_out));
        assert!(adds_bars("ー報酬ー", "報酬･", out_cut));
        assert!(!adds_bars("ー報酬ー", "報酬･", cut_out));
        assert!(!adds_bars("ー報酬ー", "-報酬", out_cut));
        assert!(!adds_bars("ー報酬ー", "-報酬･", cut_out));
        // 本文の、横棒の字どうしと、小書きの仮名の大小の違いは、同じ字として比べる (行の端に
        // 横棒の字が入ると、同じ字の読みが変わることがある)
        assert!(adds_bars("メニュー", "メニユ", trail));
        assert!(adds_bars("ヒーロー", "ヒ一ロ", trail));
        assert!(adds_bars("一っと", "つと", lead));
        assert!(adds_bars("ー一覧ー", "-覧", both_cut));
        // ほかの字が違えば、採らない。増えた字が無ければ、枠の外の棒では採らない
        assert!(!adds_bars("ヒーロー", "ヒ一o", trail));
        assert!(!adds_bars("カー", "力", trail));
        assert!(!adds_bars("メニュー", "メニュ一", trail));
        assert!(same_text("オーナ", "オ一ナ") && same_text("ぁァっ", "あアつ"));
        assert!(!same_text("オーナ", "オナ") && !same_text("カ", "力"));
    }

    #[test]
    fn a_line_stretched_to_a_glyph_is_kept_when_its_reading_adds_one_kana() {
        // 行末の側。延ばす前の読みは横棒の字で終わり、延ばした読みは、その先に仮名が 1 字増える
        assert!(adds_a_kana("スタート", "スター", true));
        assert!(adds_a_kana("ルート", "ルー", true));
        assert!(adds_a_kana("コード", "コー", true));
        assert!(adds_a_kana("らーめ", "らー", true));
        // 先頭の側は、読みの先頭に増える
        assert!(adds_a_kana("リーダー", "ーダー", false));
        assert!(adds_a_kana("ノート", "ート", false));
        // 延ばす前の読みの横棒の字は、漢数字の「一」やハイフンでもよい。延ばした読みでは、長音符
        assert!(adds_a_kana("ルート", "ル一", true));
        assert!(adds_a_kana("ルート", "ル-", true));
        assert!(!adds_a_kana("ル一ト", "ル一", true));
        assert!(!adds_a_kana("ル-ト", "ル-", true));
        // 本文の、仮名の大小の違いは、同じ字
        assert!(adds_a_kana("メニュート", "メニユー", true));
        // 2 字以上増えた、仮名でない字が増えた、本文が変わった、何も増えていない
        assert!(!adds_a_kana("スタートル", "スター", true));
        assert!(!adds_a_kana("スター1", "スター", true));
        assert!(!adds_a_kana("スター中", "スター", true));
        assert!(!adds_a_kana("スター□", "スター", true));
        assert!(!adds_a_kana("ステート", "スター", true));
        assert!(!adds_a_kana("スター", "スター", true));
        // 長音符、中黒は、仮名の字に数えない
        assert!(!adds_a_kana("スターー", "スター", true));
        assert!(!adds_a_kana("スター･", "スター", true));
        // 増えた仮名と、長音符の内側の字の、仮名の種類が違う。内側の字が仮名でない
        assert!(!adds_a_kana("メニューく", "メニュー", true));
        assert!(!adds_a_kana("Aート", "Aー", true));
        assert!(!adds_a_kana("中ート", "中ー", true));
        // 延ばす前の読みが、横棒の字で終わらない。1 字だけ。空
        assert!(!adds_a_kana("スタト", "スタ", true));
        assert!(!adds_a_kana("ート", "ー", true));
        assert!(!adds_a_kana("ト", "", true));
        // 延ばした側の端だけを見る
        assert!(!adds_a_kana("スタート", "スター", false));
        assert!(!adds_a_kana("リーダー", "ーダー", true));
    }

    #[test]
    fn a_glyph_line_is_dropped_only_when_the_stretched_line_reads_it_as_a_kana() {
        let engine = tiny_engine();
        let options = Options::default();
        let mut prep = engine.prepare(&two_lines(), &options).unwrap();
        // 1 行目を、2 行目の枠の字まで延ばした行とし、2 行目と組にする
        prep.end_glyphs = vec![EndGlyph { line: 0, glyph: 1 }];
        let (long, glyph_rect) = (prep.lines[0].rect, prep.lines[1].rect);
        let short = Rect::new(long.x, long.y, long.width - 1, long.height);
        // 行 `index` の読みを、辞書を当てた後の文字列 `text` と、当てる前の文字列 `before` にした記録
        let read = |index: usize, text: &str, before: &str| {
            let mut trace = engine.trace_line(&prep, index, &options).unwrap();
            trace.line.text = text.into();
            trace.spaces.after = before.into();
            trace
        };
        // 延ばした枠と延ばす前の枠の、(辞書を当てた後、前) の読みから、延長を確かめた行の記録
        let stretched = |extended: [&str; 2], unextended: [&str; 2]| {
            let mut shorter = read(0, unextended[0], unextended[1]);
            shorter.line.bbox = short;
            let target = Target::Glyph { trailing: true };
            settle(read(0, extended[0], extended[1]), shorter, target)
        };
        let lines = |line: &LineTrace, glyph: &LineTrace| -> Vec<Option<(String, Rect)>> {
            let found = engine.result_lines(&prep, &[line.clone(), glyph.clone()]);
            let found = found.unwrap().into_iter();
            found.map(|l| l.map(|l| (l.text, l.bbox))).collect()
        };
        let line = |text: &str, rect: Rect| Some((text.to_string(), rect));
        // 延長を採り、字の枠を単独で読んだ文字列が、空か、字か数字の 1 字なら、字の行を外し、行は
        // 延ばした枠の行
        let kept = stretched(["スタート"; 2], ["スター"; 2]);
        assert!(kept.extension.as_ref().unwrap().kept);
        for glyph in ["T", "ト", "1", "", " "] {
            let found = lines(&kept, &read(1, glyph, glyph));
            assert_eq!(found, [line("スタート", long), None], "{glyph}");
        }
        // 字の枠の読みが 2 字以上か、記号か、横棒の字か、踊り字なら、別の行。行は、延ばす前の
        // 枠の行に戻す (同じ字が 2 度出ない)
        for glyph in ["トル", "□", "▶", "ー", "一", "ヽ"] {
            let found = lines(&kept, &read(1, glyph, glyph));
            let glyph_line = line(glyph, glyph_rect);
            assert_eq!(found, [line("スター", short), glyph_line], "{glyph}");
        }
        // 辞書を当てる前の読みが 2 字のときも、外さない
        let found = lines(&kept, &read(1, "T", "T1"));
        assert_eq!(found, [line("スター", short), line("T", glyph_rect)]);
        // 延長を採らなかった行 (増えた字が仮名でない) は、延ばす前の枠の行のまま。字の行も返す
        let refused = stretched(["スター□"; 2], ["スター"; 2]);
        assert!(!refused.extension.as_ref().unwrap().kept);
        let found = lines(&refused, &read(1, "T", "T"));
        assert_eq!(found, [line("スター", short), line("T", glyph_rect)]);
        // 辞書の書き換えで仮名が増えた読みになった行と、辞書を当てる前だけ仮名が増える行は、
        // 採らない
        let rewritten = stretched(["スタート", "スター1"], ["スター"; 2]);
        assert!(!rewritten.extension.as_ref().unwrap().kept);
        let undone = stretched(["スター1", "スタート"], ["スター"; 2]);
        assert!(!undone.extension.as_ref().unwrap().kept);
        // 組の番号が行の外を指すとき、延長の記録が無い行は、何も変えない
        let traces = [read(0, "スター", "スター"), read(1, "T", "T")];
        let mut found: Vec<_> = traces.iter().map(|t| Some(t.line.clone())).collect();
        let pairs = [
            EndGlyph { line: 0, glyph: 1 },
            EndGlyph { line: 0, glyph: 7 },
        ];
        settle_glyphs(&mut found, &traces, &pairs);
        assert!(found.iter().all(Option::is_some));
    }
    /// 呼んだスレッドだけで読む設定 (行は順に読むので、作業領域を 1 つだけ使う)。
    fn serial() -> Options {
        Options {
            execution: Execution {
                parallelism: Parallelism::Serial,
                ..Execution::default()
            },
            ..Options::default()
        }
    }

    #[test]
    fn lines_reuse_one_workspace_and_a_second_page_allocates_nothing() {
        use crate::workspaces::KEEP_BYTES;

        // 同じ幅の 2 行。1 行目で確保した領域を、2 行目と、次のページの行が使う
        let image = two_lines();
        let fresh = tiny_engine().recognize(&image, &serial()).unwrap();
        assert!(fresh.lines.len() >= 2);
        let engine = tiny_engine();
        assert_eq!(engine.workspaces.idle(), (0, 0));
        let first = engine.recognize(&image, &serial()).unwrap();
        let (count, bytes) = engine.workspaces.idle();
        assert_eq!(count, 1);
        assert!(bytes > 0 && bytes <= KEEP_BYTES);
        let allocated = engine.workspaces.allocated();
        assert!(allocated > 0);
        let second = engine.recognize(&image, &serial()).unwrap();
        assert_eq!(engine.workspaces.allocated(), allocated);
        assert_eq!(engine.workspaces.idle(), (count, bytes));
        // 結果は、作業領域をまだ持たないエンジンで読んだものと同じ
        assert_eq!(first, fresh);
        assert_eq!(second, fresh);
        // 領域を渡して読むときも、1 行だけを読むときも、同じ置き場を使う
        let regions = [LineRegion::new(Rect::new(0, 0, 160, 32))];
        let given = engine.recognize_lines(&image, &regions, &serial()).unwrap();
        let alone = tiny_engine()
            .recognize_lines(&image, &regions, &serial())
            .unwrap();
        assert_eq!(given, alone);
        assert_eq!(engine.workspaces.idle().0, 1);
    }

    #[test]
    fn a_page_reads_the_same_whatever_the_workspaces_held_before() {
        use crate::workspaces::KEEP_BYTES;

        // 幅の違う 6 行のページと、幅のそろった 2 行のページを、同じエンジンで交互に読む。並列でも
        // 直列でも、作業領域をまだ持たないエンジンで読んだ結果と同じ
        let pages = [six_lines(), two_lines(), pale_bars()];
        let fresh: Vec<_> = pages
            .iter()
            .map(|page| tiny_engine().recognize(page, &serial()).unwrap())
            .collect();
        let engine = tiny_engine();
        for round in 0..3 {
            for (page, want) in pages.iter().zip(&fresh) {
                let options = if round % 2 == 0 {
                    Options::default()
                } else {
                    serial()
                };
                assert_eq!(&engine.recognize(page, &options).unwrap(), want);
                assert!(engine.workspaces.idle().1 <= KEEP_BYTES);
            }
        }
        // 読み方ごとの入力 (3 つ) と、診断の記録も、置き場の作業領域で読む
        let accurate = Options {
            mode: Mode::Accurate,
            ..serial()
        };
        let want = tiny_engine().recognize(&pages[0], &accurate).unwrap();
        assert_eq!(engine.recognize(&pages[0], &accurate).unwrap(), want);
        let prep = engine.prepare(&pages[0], &accurate).unwrap();
        let traced = engine.trace_line(&prep, 0, &accurate).unwrap();
        // 記録に残した出力は作業領域に返さない (記録が持ち続ける)
        assert_eq!(traced.outputs.len(), 3);
        assert!(engine.workspaces.idle().1 <= KEEP_BYTES);
    }

    #[test]
    fn threads_that_share_an_engine_read_the_same_pages() {
        use crate::workspaces::KEEP_BYTES;

        // 1 つのエンジンで、4 つのスレッドが違うページを繰り返し読む (置き場を同時に使う)
        let pages = [six_lines(), two_lines(), pale_bars(), two_panels()];
        let fresh: Vec<_> = pages
            .iter()
            .map(|page| tiny_engine().recognize(page, &serial()).unwrap())
            .collect();
        let engine = tiny_engine();
        std::thread::scope(|scope| {
            for start in 0..pages.len() {
                let (engine, pages, fresh) = (&engine, &pages, &fresh);
                scope.spawn(move || {
                    for round in 0..6 {
                        let i = (start + round) % pages.len();
                        let options = if round % 2 == 0 {
                            serial()
                        } else {
                            Options::default()
                        };
                        assert_eq!(engine.recognize(&pages[i], &options).unwrap(), fresh[i]);
                        assert!(engine.workspaces.idle().1 <= KEEP_BYTES);
                    }
                });
            }
        });
        assert!(engine.workspaces.idle().1 <= KEEP_BYTES);
    }

    #[test]
    fn a_cancelled_line_returns_its_workspace_and_the_next_read_succeeds() {
        let image = two_lines();
        let engine = tiny_engine();
        let want = engine.recognize(&image, &serial()).unwrap();
        let held = engine.workspaces.idle();
        // 行の認識の途中で中断しても、作業領域は置き場に戻り、次の読みに使える
        let prep = engine.prepare(&image, &serial()).unwrap();
        let cancel = Cancel::new();
        cancel.cancel();
        let cancelled = Options {
            execution: Execution {
                cancel: Some(cancel),
                parallelism: Parallelism::Serial,
                ..Execution::default()
            },
            ..Options::default()
        };
        let line = &prep.lines[0];
        let page = kana::Page {
            width: prep.width,
            height: prep.height,
            lines: Some(prep.lines.len()),
        };
        let error = engine
            .read_line(line, page, &cancelled, None, false)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(engine.workspaces.idle(), held);
        assert_eq!(engine.recognize(&image, &serial()).unwrap(), want);
    }
}
