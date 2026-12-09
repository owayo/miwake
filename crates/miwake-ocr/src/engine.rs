//! 認識の入口。

use std::borrow::Cow;
use std::fmt;
use std::path::{Path, PathBuf};

use miwake_core::{Error, Execution, Image, Rect, Result, parallel};
use miwake_nn::{ColorConversion, InputSpec, Model, OutputValues, Resize, RunOptions, Tensor};

use crate::binarize::{Ink, binarize_page};
use crate::classes::Classes;
use crate::decode::{self, DecodeOptions};
use crate::diagnostics::{
    Binarization, DecodeTrace, Decoded, Inversion, LineTrace, Preparation, PreparedLine, SmallKana,
    Spaces, Vote,
};
use crate::dictionary::Dictionary;
use crate::gray::to_gray;
use crate::input::line_input;
use crate::kana;
use crate::layout::{self, Candidate, Lines};
use crate::model_path::{DEFAULT_DETECTOR_FILE, DEFAULT_MODEL_FILE, DEFAULT_SET_FILE, DefaultSet};
use crate::morph::{thicken, thin};
use crate::options::{Charset, Mode, Options};
use crate::plane::Plane;
use crate::result::{Detection, Direction, OcrResult, TextLine};
use crate::spacing;

/// 同時に認識する行の数の上限。行ごとのモデルの出力 (最大で数十 MB) を抱える数を抑える。
const LINES_IN_FLIGHT: usize = 4;

/// 行の検出に使うモデルの選び方。
///
/// ページの行を見つける方法は 2 つある。学習した検出 (DB の検出モデル) と、古典的な検出 (射影と
/// 連結成分)。学習した検出を選んでも、小さい画像 (短い辺が 64 px 以下、または長い辺が 96 px 以下)
/// は古典的な検出で読む。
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
    /// 検出モデルには 1。検出モデルを使わない組み合わせで指定すると [`Error::InvalidArgument`]。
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

    /// 検出モデルを使わないのに倍率を指定していれば誤り。
    fn check_scale(&self, with_detector: bool) -> Result<()> {
        if with_detector || self.detector_scale.is_none() {
            Ok(())
        } else {
            Err(Error::invalid(
                "detector_scale needs a detector (classic line detection is selected)",
            ))
        }
    }
}

/// 文字認識のエンジン。モデル、クラスの表、補正の辞書を持つ。
///
/// 読み込みは重い (モデルの重みを展開する) ので、1 つを作って使い回す。`&Engine` は複数のスレッド
/// から同時に使ってよい。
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
    detector: Option<crate::detector::Detector>,
    /// 認識モデルを読んだファイル。
    model_path: Option<PathBuf>,
}

impl Engine {
    /// 文字認識のモデル (`.mwk`) を 1 つ読み込む。行の検出は古典的な検出。
    ///
    /// 検出モデルは [`Engine::open_with`] か [`Engine::with_detector`] で付ける。モデルのディレクトリの
    /// 既定の組を使うなら [`Engine::open_dir`]。
    pub fn open(path: impl AsRef<Path>) -> Result<Engine> {
        let path = path.as_ref();
        let mut engine = Model::open(path)
            .and_then(Engine::new)
            .map_err(|e| e.with_context(path.display().to_string()))?;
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
            Some(file) => engine.with_detector(file, options.detector_scale.unwrap_or(1.0)),
            None => Ok(engine),
        }
    }

    /// 指定したディレクトリの既定の組を読む。
    ///
    /// ディレクトリに組の設定 ([`DEFAULT_SET_FILE`](crate::DEFAULT_SET_FILE)) があれば、その認識
    /// モデル・検出モデル・検出の倍率で開く。設定が無ければ、インストーラが選択した認識モデルか
    /// 従来の認識モデルを、古典的な検出で開く (検出モデルのファイルがあっても使わない)。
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
        let directory = directory.as_ref();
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
        let engine = match &set {
            Some(set) => Engine::open(directory.join(&set.recognition)).map_err(named_by_set)?,
            None => Engine::open(crate::model_path::installed_model(directory)?)?,
        };
        match detector {
            Some((file, factor, true)) => engine.with_detector(file, factor).map_err(named_by_set),
            Some((file, factor, false)) => engine.with_detector(file, factor),
            None => Ok(engine),
        }
    }

    /// `MIWAKE_MODEL_DIR`、または OS のユーザーデータディレクトリから、既定の組を読む
    /// ([`Engine::open_dir`] と同じ決まり)。
    pub fn load_default() -> Result<Engine> {
        Engine::load_default_with(&EngineOptions::default())
    }

    /// 既定のディレクトリから、`options` の選び方で開く ([`Engine::open_dir_with`] と同じ決まり)。
    pub fn load_default_with(options: &EngineOptions) -> Result<Engine> {
        let directory = crate::model_path::default_model_dir()?;
        Engine::open_dir_with(directory, options).map_err(|e| {
            e.with_context(format!(
                "default OCR model (set MIWAKE_MODEL_DIR to the directory containing {DEFAULT_MODEL_FILE})"
            ))
        })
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
            detector: None,
            model_path: None,
        })
    }

    /// ページに使う行検出モデルと入力倍率を指定する。すでに付いている検出モデルは置き換える。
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
    /// 倍率は指定した値 (既定の組の値か、明示した値)。画像ごとに、検出モデルの入力の上限に収まる
    /// ように小さくなることがある。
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
    /// 設定の誤りは [`Error::InvalidArgument`]。中断と期限は、入口、前処理の後、行ごとの認識の前と
    /// モデルの実行の中、結果を返す前に確かめ、[`Error::Cancelled`] か [`Error::TimeLimit`] を返す
    /// (途中までの結果は返さない)。
    pub fn recognize(&self, image: &Image, options: &Options) -> Result<OcrResult> {
        options.validate()?;
        let execution = &options.execution;
        execution.check()?;
        let page = analyze(image, options, self.detector.as_ref(), false)?;
        execution.check()?;
        let variants = variants(page.gray, options.mode);
        let mask = self.decode_mask(options);
        let kana_page = kana::Page {
            height: page.height,
            lines: page.lines.candidates.len(),
        };
        let mut candidates = page.lines.candidates.into_iter();
        let mut lines = Vec::with_capacity(candidates.len());
        // 行の入力とモデルの出力を抱える数を抑えるために、行を LINES_IN_FLIGHT 個ずつ取り出して、
        // 入力を作るところから読む
        loop {
            let chunk: Vec<Candidate> = candidates.by_ref().take(LINES_IN_FLIGHT).collect();
            if chunk.is_empty() {
                break;
            }
            let read = parallel::try_map_collect(
                execution.parallelism,
                chunk,
                || (),
                |_, candidate| {
                    execution.check()?;
                    let line = self.prepare_line(&variants, candidate, options.mode)?;
                    Ok(self
                        .read_line(&line, kana_page, options, mask.as_deref(), false)?
                        .line)
                },
            )?;
            lines.extend(read);
        }
        execution.check()?;
        Ok(OcrResult {
            width: page.width,
            height: page.height,
            detection: page.method,
            lines,
        })
    }

    /// 前処理とレイアウトの記録と、行ごとのモデルの入力を返す (診断と学習のため)。
    ///
    /// 入力は [`Engine::recognize`] が同じ画像と設定で作るものと同じ。行の認識は
    /// [`Engine::trace_line`] で行う。色面から取り出したラベルの元の帯は、
    /// `layout.panel_refinement.origins` の親番号で `before` を参照する。
    /// `layout.trimmed` は色面の分割前の、`after_tiny_mark` の各要素に対応する。
    pub fn prepare(&self, image: &Image, options: &Options) -> Result<Preparation> {
        options.validate()?;
        let execution = &options.execution;
        execution.check()?;
        let page = analyze(image, options, self.detector.as_ref(), true)?;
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
        let variants = variants(page.gray, options.mode);
        let lines = page
            .lines
            .candidates
            .into_iter()
            .map(|candidate| {
                execution.check()?;
                self.prepare_line(&variants, candidate, options.mode)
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
        })
    }

    /// [`Engine::prepare`] の `index` 番目の行を認識し、途中の値を返す (診断のため)。
    ///
    /// 結果の行は、同じ画像と設定の [`Engine::recognize`] の行と同じ。`index` が範囲外なら
    /// [`Error::InvalidArgument`]。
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
        let kana_page = kana::Page {
            height: preparation.height,
            lines: preparation.lines.len(),
        };
        self.read_line(line, kana_page, options, mask.as_deref(), true)
    }

    fn decode_mask(&self, options: &Options) -> Option<Cow<'_, [bool]>> {
        if let Some(chars) = &options.allowed_chars {
            return Some(Cow::Owned(
                self.classes
                    .character_mask(chars, options.charset == Charset::Jis),
            ));
        }
        match options.charset {
            Charset::Full => None,
            Charset::Jis => Some(Cow::Borrowed(self.classes.jis_mask())),
        }
    }

    /// 行の候補から、読み方ごとのモデルの入力を作る。`page` は、ページのグレーの読み方ごとの面。
    /// 入力面を持つ候補は、ページの代わりにその面から作る。
    fn prepare_line(
        &self,
        page: &[Plane],
        candidate: Candidate,
        mode: Mode,
    ) -> Result<PreparedLine> {
        let Candidate {
            rect,
            direction,
            ruby,
            normalized,
        } = candidate;
        let local;
        let (planes, area) = match normalized {
            Some(gray) => {
                let area = gray.bounds();
                local = variants(gray, mode);
                (local.as_slice(), area)
            }
            None => (page, rect),
        };
        let vertical = direction == Direction::Vertical;
        let mut inputs = Vec::with_capacity(planes.len());
        let mut content_width = 0;
        for plane in planes {
            let input = line_input(plane, &area, vertical, &self.spec)
                .ok_or_else(|| Error::internal("a line rectangle has no pixels"))?;
            content_width = input.content_width;
            inputs.push(input.tensor);
        }
        Ok(PreparedLine {
            rect,
            direction,
            ruby,
            inputs,
            content_width,
        })
    }

    /// 行の入力をモデルで読み、復号し、票・空白・小書きの仮名・辞書・文字の幅の順に仕上げる。
    ///
    /// 文字を指定したとき ([`Options::allowed_chars`]) は、空白・小書きの仮名・辞書を通さない。
    /// 文字の幅は、そのときも最後にそろえる。辞書は幅をそろえる前の文字列に当たる。
    ///
    /// 小書きの仮名に直すのは、行が 1 つだけのページ (`kana_page`) の、下寄りの 1 文字の行だけ。
    ///
    /// 中断と期限は、モデルの実行の中で確かめる。モデルの出力 (`outputs`) は、`record` のときだけ
    /// 残す (行ごとに最大で数十 MB ある)。
    fn read_line(
        &self,
        line: &PreparedLine,
        kana_page: kana::Page,
        options: &Options,
        mask: Option<&[bool]>,
        record: bool,
    ) -> Result<LineTrace> {
        let run = run_options(&options.execution);
        let decode_options = DecodeOptions {
            mask,
            beam_width: options.beam_width,
            beam_threshold: options.beam_threshold,
        };
        let mut outputs = Vec::new();
        let mut decodes = Vec::with_capacity(line.inputs.len());
        let mut frames = Vec::with_capacity(line.inputs.len());
        for input in &line.inputs {
            let output = self.model.run(input, &run)?;
            frames.push(decode::frame_count(&output));
            decodes.push(decode::decode(&output, &self.classes, decode_options));
            if record {
                outputs.push(output);
            }
        }
        let (voted, vote) = vote(&decodes);

        // 文字を指定したときは、空白・小書きの仮名・辞書を通さない
        let free_text = options.allowed_chars.is_none();
        let spaces = restore_spaces(
            &voted.text,
            &decodes,
            &line.inputs,
            &frames,
            &line.rect,
            free_text,
        );
        let text = spaces.after.clone();
        // 行の中心は、小書きに直さないときも記録する
        let corrected = free_text
            .then(|| kana::correct_small_kana(&text, &line.rect, kana_page))
            .flatten();
        let small_kana = SmallKana {
            center: kana::line_center(&text, &line.rect, kana_page.height),
            corrected: corrected.is_some(),
        };
        let text = corrected.unwrap_or(text);
        let text = match self.dictionary.as_ref().filter(|_| free_text) {
            Some(dictionary) => dictionary.correct(&text),
            None => text,
        };
        let result = TextLine {
            text: crate::width::normalize(&text),
            bbox: line.rect,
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
        })
    }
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
    detection: Option<crate::diagnostics::DetectionInfo>,
    lines: Lines,
}

/// グレー化、暗い背景の反転、二値化、行の検出。
fn analyze(
    image: &Image,
    options: &Options,
    detector: Option<&crate::detector::Detector>,
    record: bool,
) -> Result<Page> {
    let mut gray = to_gray(image);
    let original = record.then(|| gray.clone());
    let (inversion, binary, binarization) = binarize_page(&mut gray);
    let ink = binarization.ink();
    let (mut lines, method, detection) =
        if let Some(db) = detector.filter(|_| crate::detector::is_page(image)) {
            let (lines, detection) = db.detect(image, &binary, options, record)?;
            (lines, Detection::Learned { scale: db.scale() }, detection)
        } else {
            let mut lines = layout::detect_lines(&binary, ink, options.ruby_separation)?;
            crate::panels::refine(image, &mut lines)?;
            (lines, Detection::Classic, None)
        };
    // 画素の無い矩形は読まない (検出した行はいつも画像の中にある)
    lines
        .candidates
        .retain(|c| c.rect.intersection(&gray.bounds()).is_some());
    let mut light_ink = None;
    for candidate in &mut lines.candidates {
        if candidate.direction == crate::Direction::Vertical && candidate.normalized.is_none() {
            // 暗い単列はページ全体の反転を見送ることがある。Sauvola の暗い縁では
            // 句点の形を取れないため、この場合は明るいインク自体の輪郭を見る。
            let marks = if ink == Ink::Rims {
                light_ink.get_or_insert_with(|| {
                    gray.map(|v| if v > binarization.threshold { 0 } else { 255 })
                })
            } else {
                &binary
            };
            candidate.normalized = crate::vertical_marks::normalize(&gray, marks, candidate.rect);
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
        detection,
        lines,
    })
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
    use miwake_core::{Cancel, ErrorKind, Layout, Parallelism, Rect};

    use super::*;
    use crate::diagnostics::{BinarizeMethod, Decoder, LineMethod, Orientation};
    use crate::testutil::{fnv, tiny_engine, tiny_with};
    use crate::{Charset, Direction, Mode};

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

    /// 行ごとの記録。結果の行が [`Engine::recognize`] の行と同じことも確かめる。
    fn traces(engine: &Engine, image: &Image, options: &Options) -> Vec<LineTrace> {
        let prep = engine.prepare(image, options).unwrap();
        let result = engine.recognize(image, options).unwrap();
        assert_eq!(result.lines.len(), prep.lines.len());
        (0..prep.lines.len())
            .map(|i| {
                let trace = engine.trace_line(&prep, i, options).unwrap();
                assert_eq!(trace.line, result.lines[i]);
                assert_eq!(trace.line.bbox, prep.lines[i].rect);
                assert_eq!(trace.line.confidence, trace.voted.confidence);
                trace
            })
            .collect()
    }

    fn texts(traces: &[LineTrace]) -> Vec<&str> {
        traces.iter().map(|t| t.line.text.as_str()).collect()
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
        assert_eq!(texts(&once), [spaced.as_str(), FLAG, " "]);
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
                    before: trace.line.text.clone(),
                    after: trace.line.text.clone()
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
        assert_eq!(texts(&thrice), [FLAG, FLAG, " "]);
        assert_eq!(voted(&thrice), texts(&thrice));
        // 票で 1 文字になった行にも中心が付く
        assert_eq!(
            centers(&thrice),
            [Some(48.0 / 240.0), Some(53.0 / 240.0), Some(166.0 / 240.0)]
        );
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
        for charset in [Charset::Full, Charset::Jis] {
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
        // 国旗の代わりに「つ」を読むエンジン。辞書は小書きの「っ」だけを置き換える
        let dictionary = Dictionary::parse("っ\tＹ\n").unwrap();
        let engine = relabeled(&[(3, "つ")]).with_dictionary(dictionary);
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
        // 上にもう 1 行あるページでは、同じ高さにある同じ行を小書きにしない (行の中心は記録する)
        let stacked = traces(&engine, &low_line(true), &Options::default());
        assert_eq!(voted(&stacked), ["つ", "つ"]);
        assert_eq!(texts(&stacked), ["つ", "つ"]);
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
        // 元のグレーの入力が票と違う文字列を読んだときは、同じ文字列を読んだ最初の入力を使う
        let options = Options {
            mode: Mode::Accurate,
            ..Options::default()
        };
        let lines = traces(&engine, &pale_bars(), &options);
        let [line] = lines.as_slice() else {
            panic!("the page has one line");
        };
        assert_eq!(line.line.bbox, Rect::new(8, 8, 44, 8));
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
        // (行の幅, 内容の幅, 入力の幅, 入力のビット列)
        let expected: [(u32, usize, usize, u64); 6] = [
            (14, 9, 16, 0xddae_8256_d04e_7375),
            (36, 24, 24, 0xc31a_7c6e_c941_bd25),
            (58, 39, 40, 0xc953_f3bf_8be5_fe15),
            (86, 57, 64, 0xe874_7388_54e1_58b5),
            (116, 64, 64, 0x2f1c_0662_b3bc_2185),
            (139, 64, 64, 0x0e10_cc7b_a48a_b3c5),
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
                assert_eq!(line.rect, Rect::new(7, 6 + 24 * i as u32, width, 12));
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
                [spaced.as_str(), FLAG, FLAG, FLAG, FLAG, FLAG]
            );
        }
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
            let result = engine.recognize(&image, &options).unwrap();
            assert_eq!(result.lines.len(), 2);
            for (i, line) in result.lines.iter().enumerate() {
                let trace = engine.trace_line(&prep, i, &options).unwrap();
                assert_eq!(&trace.line, line);
                assert!(!trace.spaces.checked);
                assert!(line.text.chars().all(|c| allowed.contains(c)));
                if allowed == "123" {
                    assert!(line.text.is_empty());
                }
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
    fn blank_pages_have_no_lines() {
        let engine = tiny_engine();
        let blank = Image::from_fn_u8(96, 32, Layout::Gray, |_, _, _| 255).unwrap();
        for mode in [Mode::Auto, Mode::Accurate] {
            let options = Options {
                mode,
                ..Options::default()
            };
            let result = engine.recognize(&blank, &options).unwrap();
            assert!(result.lines.is_empty());
            assert_eq!(result.full_text(), "");
            let prep = engine.prepare(&blank, &options).unwrap();
            assert!(prep.lines.is_empty());
            assert!(prep.layout.panel_refinement.is_none());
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
}
