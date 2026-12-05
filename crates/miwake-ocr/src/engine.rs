//! 認識の入口。

use std::borrow::Cow;
use std::fmt;
use std::path::Path;

use miwake_core::{Error, Execution, Image, Result, parallel};
use miwake_nn::{ColorConversion, InputSpec, Model, OutputValues, Resize, RunOptions, Tensor};

use crate::binarize::binarize_page;
use crate::classes::Classes;
use crate::decode::{self, DecodeOptions};
use crate::diagnostics::{
    Binarization, DecodeTrace, Decoded, Inversion, LineTrace, Preparation, PreparedLine, SmallKana,
    Spaces, Vote,
};
use crate::dictionary::Dictionary;
use crate::gray::to_gray;
use crate::input::{clip, line_input};
use crate::kana;
use crate::layout::{self, Candidate, Lines};
use crate::morph::{thicken, thin};
use crate::options::{Charset, Mode, Options};
use crate::plane::Plane;
use crate::result::{OcrResult, TextLine};
use crate::spacing;

/// 同時に認識する行の数の上限。行ごとのモデルの出力 (最大で数十 MB) を抱える数を抑える。
const LINES_IN_FLIGHT: usize = 4;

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
/// let engine = Engine::open("miwake-ocr-ja.mwk")?;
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
}

impl Engine {
    /// 文字認識のモデル (`.mwk`) を読み込む。
    pub fn open(path: impl AsRef<Path>) -> Result<Engine> {
        let path = path.as_ref();
        Model::open(path)
            .and_then(Engine::new)
            .map_err(|e| e.with_context(path.display().to_string()))
    }

    /// `MIWAKE_MODEL_DIR`、または OS のユーザーデータディレクトリから `miwake-ocr-ja.mwk` を読む。
    pub fn load_default() -> Result<Engine> {
        let path = crate::model_path::default_model_path()?;
        Engine::open(path).map_err(|e| {
            e.with_context(
                "default OCR model (set MIWAKE_MODEL_DIR to the directory containing miwake-ocr-ja.mwk)",
            )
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
        })
    }

    /// 補正の辞書を付ける。認識した行の文字列を辞書で置き換える。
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
        let page = analyze(image, options.ruby_separation, false)?;
        execution.check()?;
        let variants = variants(page.gray, options.mode);
        let mask = self.decode_mask(options);
        let mut lines = Vec::with_capacity(page.lines.candidates.len());
        for chunk in page.lines.candidates.chunks(LINES_IN_FLIGHT) {
            let read = parallel::try_map_collect(
                execution.parallelism,
                chunk,
                || (),
                |_, candidate| {
                    execution.check()?;
                    let (inputs, _) = self.inputs(&variants, candidate, options.mode)?;
                    Ok(self
                        .read_line(
                            &inputs,
                            candidate,
                            page.height,
                            options,
                            mask.as_deref(),
                            false,
                        )?
                        .line)
                },
            )?;
            lines.extend(read);
        }
        execution.check()?;
        Ok(OcrResult {
            width: page.width,
            height: page.height,
            lines,
        })
    }

    /// 前処理とレイアウトの記録と、行ごとのモデルの入力を返す (診断と学習のため)。
    ///
    /// 入力は [`Engine::recognize`] が同じ画像と設定で作るものと同じ。行の認識は
    /// [`Engine::trace_line`] で行う。
    pub fn prepare(&self, image: &Image, options: &Options) -> Result<Preparation> {
        options.validate()?;
        let execution = &options.execution;
        execution.check()?;
        let page = analyze(image, options.ruby_separation, true)?;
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
            .iter()
            .map(|candidate| {
                execution.check()?;
                let (inputs, content_width) = self.inputs(&variants, candidate, options.mode)?;
                Ok(PreparedLine {
                    rect: candidate.rect,
                    direction: candidate.direction,
                    ruby: candidate.ruby.clone(),
                    inputs,
                    content_width,
                })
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
        let candidate = Candidate {
            rect: line.rect,
            direction: line.direction,
            ruby: line.ruby.clone(),
            normalized: None,
        };
        let mask = self.decode_mask(options);
        let read = self.read_line(
            &line.inputs,
            &candidate,
            preparation.height,
            options,
            mask.as_deref(),
            true,
        )?;
        Ok(LineTrace {
            outputs: read.outputs,
            decodes: read.decodes,
            vote: read.vote,
            voted: read.voted,
            spaces: read.spaces,
            small_kana: read.small_kana,
            line: read.line,
        })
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

    /// 行の入力 (読み方ごと) と内容の幅。
    fn inputs(
        &self,
        page: &[Plane],
        candidate: &Candidate,
        mode: Mode,
    ) -> Result<(Vec<Tensor>, usize)> {
        let local;
        let (planes, rect) = if let Some(gray) = &candidate.normalized {
            local = variants(gray.clone(), mode);
            (
                local.as_slice(),
                miwake_core::Rect::new(0, 0, gray.width as u32, gray.height as u32),
            )
        } else {
            (page, candidate.rect)
        };
        let vertical = candidate.direction == crate::Direction::Vertical;
        let mut inputs = Vec::with_capacity(planes.len());
        let mut content_width = 0;
        for plane in planes {
            let input = line_input(plane, &rect, vertical, &self.spec)
                .ok_or_else(|| Error::internal("a line rectangle has no pixels"))?;
            content_width = input.content_width;
            inputs.push(input.tensor);
        }
        Ok((inputs, content_width))
    }

    /// 行の入力をモデルで読み、復号し、票・空白・小書きの仮名・辞書の順に仕上げる。
    fn read_line(
        &self,
        inputs: &[Tensor],
        candidate: &Candidate,
        page_height: u32,
        options: &Options,
        mask: Option<&[bool]>,
        record: bool,
    ) -> Result<LineRead> {
        let run = run_options(&options.execution);
        let decode_options = DecodeOptions {
            mask,
            beam_width: options.beam_width,
            beam_threshold: options.beam_threshold,
        };
        let mut outputs = Vec::new();
        let mut decodes = Vec::with_capacity(inputs.len());
        let mut frames = Vec::with_capacity(inputs.len());
        for input in inputs {
            let output = self.model.run(input, &run)?;
            frames.push(output.shape().get(1).copied().unwrap_or(0));
            decodes.push(decode::decode(&output, &self.classes, decode_options));
            if record {
                outputs.push(output);
            }
        }
        let (voted, vote) = vote(&decodes);

        // 英数字の単語の間の空白は、票で選んだ文字列と同じ文字列を貪欲な復号で出した最初の入力の、
        // 文字の位置から戻す
        let mut text = voted.text.clone();
        let checked = options.allowed_chars.is_none()
            && text
                .chars()
                .filter(|&c| spacing::is_word_character(c))
                .count()
                >= 2;
        let mut variant = None;
        if checked {
            for (i, (decode, input)) in decodes.iter().zip(inputs).enumerate() {
                if decode.spans.iter().map(|s| s.character).eq(text.chars()) {
                    text = spacing::restore_word_spaces(
                        &text,
                        &decode.spans,
                        input,
                        frames[i],
                        &candidate.rect,
                    );
                    variant = Some(i);
                    break;
                }
            }
        }
        let spaces = Spaces {
            checked,
            variant,
            before: voted.text.clone(),
            after: text.clone(),
        };

        let corrected = options
            .allowed_chars
            .is_none()
            .then(|| kana::correct_small_kana(&text, &candidate.rect, page_height))
            .flatten();
        let small_kana = SmallKana {
            center: kana::line_center(&text, &candidate.rect, page_height),
            corrected: corrected.is_some(),
        };
        let text = corrected.unwrap_or(text);
        let text = match self
            .dictionary
            .as_ref()
            .filter(|_| options.allowed_chars.is_none())
        {
            Some(dictionary) => dictionary.correct(&text),
            None => text,
        };
        let line = TextLine {
            text: crate::width::normalize(&text),
            bbox: candidate.rect,
            direction: candidate.direction,
            confidence: voted.confidence,
            ruby: candidate.ruby.clone(),
        };
        Ok(LineRead {
            outputs,
            decodes,
            vote,
            voted,
            spaces,
            small_kana,
            line,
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

/// 1 行の認識の途中の値。
struct LineRead {
    /// モデルの出力 (記録するときだけ)。
    outputs: Vec<Tensor>,
    decodes: Vec<DecodeTrace>,
    vote: Option<Vote>,
    voted: Decoded,
    spaces: Spaces,
    small_kana: SmallKana,
    line: TextLine,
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
    lines: Lines,
}

/// グレー化、暗い背景の反転、二値化、行の検出。
fn analyze(image: &Image, ruby_separation: bool, record: bool) -> Result<Page> {
    let mut gray = to_gray(image);
    let original = record.then(|| gray.clone());
    let (inversion, binary, binarization) = binarize_page(&mut gray);
    let mut lines = layout::detect_lines(&binary, ruby_separation)?;
    crate::panels::refine(image, &mut lines)?;
    // 画素の無い矩形は読まない (検出した行はいつも画像の中にある)
    lines.candidates.retain(|c| {
        let (x0, y0, x1, y1) = clip(&c.rect, gray.width, gray.height);
        x0 < x1 && y0 < y1
    });
    Ok(Page {
        width: image.width(),
        height: image.height(),
        original,
        gray,
        inversion,
        binarization,
        binary,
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
    use crate::diagnostics::{Decoder, LineMethod, Orientation};
    use crate::testutil::{tiny_model, tiny_with};
    use crate::{Direction, Mode};

    fn engine() -> Engine {
        Engine::new(tiny_model()).unwrap()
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
    fn only_supported_recognition_models_are_accepted() {
        let engine = engine();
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
        let engine = engine();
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
        let engine = engine().with_dictionary(Dictionary::parse("a\tb\n").unwrap());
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
        let engine = engine();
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
        let engine = engine();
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
        let engine = engine();
        let blank = Image::from_fn_u8(96, 32, Layout::Gray, |_, _, _| 255).unwrap();
        for mode in [Mode::Auto, Mode::Accurate] {
            let options = Options {
                mode,
                ..Options::default()
            };
            let result = engine.recognize(&blank, &options).unwrap();
            assert!(result.lines.is_empty());
            assert_eq!(result.full_text(), "");
            assert!(engine.prepare(&blank, &options).unwrap().lines.is_empty());
        }
    }

    #[test]
    fn views_are_read_in_their_own_coordinates() {
        let engine = engine();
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
        let engine = engine();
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
        let plain = engine().recognize(&image, &options).unwrap();
        // 辞書の置換結果にも通常の幅変換を適用する。
        let words: std::collections::BTreeSet<&str> = plain
            .lines
            .iter()
            .map(|l| l.text.as_str())
            .filter(|t| !t.is_empty() && t.trim() == *t)
            .collect();
        let rules: String = words.iter().map(|w| format!("{w}\tＸ９ｶﾞ\n")).collect();
        let dictionary = Dictionary::parse(&rules).unwrap();
        let corrected = engine()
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
