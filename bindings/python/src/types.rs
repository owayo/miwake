//! 値の型: `Rect`、`Match`、`Histogram`、`ChannelStats`。
//!
//! どれも不変で、`==` で値を比べ、pickle できる (`__reduce__` はクラスとコンストラクタの引数を
//! 返す)。構造体とメソッドの doc コメントは Python の docstring になるので英語で書き、型スタブ
//! (ひな形の `xtask/src/codegen/python_stub.pyi` に書く) の docstring と同じにする (試験で確かめる)。

use miwake::{ChannelStats, Histogram, Match, Rect};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple, PyType};

use crate::convert::basic;
use crate::errors;

/// `__reduce__` の戻り値: クラスと、コンストラクタの引数。
type Reduce<'py, A> = PyResult<(Bound<'py, PyType>, A)>;

/// A rectangle: the top-left corner (x, y) and the size. x grows to the right and y
/// downwards. It unpacks as `x, y, width, height = rect`.
#[pyclass(module = "miwake", name = "Rect", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PyRect {
    rect: Rect,
}

impl PyRect {
    pub(crate) fn new(rect: Rect) -> PyRect {
        PyRect { rect }
    }

    pub(crate) fn rect(&self) -> Rect {
        self.rect
    }
}

#[pymethods]
impl PyRect {
    #[new]
    #[pyo3(text_signature = "(x, y, width, height)")]
    fn py_new(
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        width: &Bound<'_, PyAny>,
        height: &Bound<'_, PyAny>,
    ) -> PyResult<PyRect> {
        Ok(PyRect::new(Rect::new(
            basic::u32(x, "x")?,
            basic::u32(y, "y")?,
            basic::u32(width, "width")?,
            basic::u32(height, "height")?,
        )))
    }

    /// Left edge.
    #[getter]
    fn x(&self) -> u32 {
        self.rect.x
    }

    /// Top edge.
    #[getter]
    fn y(&self) -> u32 {
        self.rect.y
    }

    /// Width.
    #[getter]
    fn width(&self) -> u32 {
        self.rect.width
    }

    /// Height.
    #[getter]
    fn height(&self) -> u32 {
        self.rect.height
    }

    /// Right edge, exclusive (x + width).
    #[getter]
    fn right(&self) -> u64 {
        self.rect.right()
    }

    /// Bottom edge, exclusive (y + height).
    #[getter]
    fn bottom(&self) -> u64 {
        self.rect.bottom()
    }

    /// Area (width × height).
    #[getter]
    fn area(&self) -> u64 {
        self.rect.area()
    }

    /// Center (x, y).
    #[getter]
    fn center(&self) -> (f64, f64) {
        self.rect.center()
    }

    /// Integer center (x + width // 2, y + height // 2).
    #[getter]
    fn center_pixel(&self) -> (u64, u64) {
        self.rect.center_pixel()
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let r = self.rect;
        PyTuple::new(py, [r.x, r.y, r.width, r.height])?
            .as_any()
            .try_iter()
            .map(Bound::into_any)
    }

    fn __repr__(&self) -> String {
        let r = self.rect;
        format!(
            "Rect(x={}, y={}, width={}, height={})",
            r.x, r.y, r.width, r.height
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> Reduce<'py, (u32, u32, u32, u32)> {
        let r = slf.get().rect;
        Ok((slf.get_type(), (r.x, r.y, r.width, r.height)))
    }
}

/// One match: where a template was found and its score.
///
/// `template` is the name given to the Template, or its index in the Matcher when it has no
/// name (0 for Image.find). `index` is always the index. In the constructor, a template given
/// as a number is the index too, so an index given with it must be the same; a template given
/// as a name leaves index as given (0 when omitted).
#[pyclass(module = "miwake", name = "Match", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyMatch {
    /// 位置、大きさ、スコア、テンプレートの番号 (`index`。名前の無いテンプレートでは `template`
    /// も同じ番号)。番号はここにだけ持つので、食い違った値は表せない。
    m: Match,
    /// `Template` に付けた名前。
    name: Option<String>,
}

impl PyMatch {
    /// 単独のテンプレートの探索の結果 (テンプレートは番号 0)。
    pub(crate) fn single(m: Match) -> PyMatch {
        PyMatch { m, name: None }
    }

    /// `Matcher` の結果。テンプレートに名前があれば名前で呼ぶ。
    pub(crate) fn named(m: Match, names: &[Option<String>]) -> PyMatch {
        let name = names.get(m.template as usize).cloned().flatten();
        PyMatch { m, name }
    }
}

/// コンストラクタに渡した `template`。
enum GivenTemplate {
    /// 名前。`index` とは別に持つ。
    Name(String),
    /// 番号。`index` も渡したなら、同じ番号でなければならない。
    Number(u32),
}

#[pymethods]
impl PyMatch {
    #[new]
    #[pyo3(
        signature = (x, y, width, height, score, template = None, index = None),
        text_signature = "(x, y, width, height, score, template=None, index=None)"
    )]
    fn py_new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        width: &Bound<'_, PyAny>,
        height: &Bound<'_, PyAny>,
        score: &Bound<'_, PyAny>,
        template: Option<&Bound<'_, PyAny>>,
        index: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyMatch> {
        // 引数を並びの順に、それぞれ型、範囲の順に確かめ、最後に番号の template と index を
        // 突き合わせる
        let x = basic::u32(x, "x")?;
        let y = basic::u32(y, "y")?;
        let width = basic::u32(width, "width")?;
        let height = basic::u32(height, "height")?;
        let score = basic::f64(score, "score")?;
        let template = match template {
            None => None,
            Some(t) if t.is_instance_of::<PyString>() => {
                Some(GivenTemplate::Name(basic::string(t, "template")?))
            }
            Some(t) => Some(GivenTemplate::Number(basic::int_in(
                t,
                "template",
                "an int or a str",
                u32::MIN,
                u32::MAX,
            )?)),
        };
        let index = index.map(|i| basic::u32(i, "index")).transpose()?;
        let (name, number) = match (template, index) {
            (Some(GivenTemplate::Name(name)), index) => (Some(name), index.unwrap_or(0)),
            (Some(GivenTemplate::Number(t)), Some(i)) if t != i => {
                return Err(errors::invalid(
                    py,
                    format!(
                        "template {t} does not match index {i} (a template given as a number \
                         is its index)"
                    ),
                ));
            }
            (Some(GivenTemplate::Number(t)), _) => (None, t),
            (None, index) => (None, index.unwrap_or(0)),
        };
        Ok(PyMatch {
            m: Match {
                x,
                y,
                width,
                height,
                score,
                template: number,
            },
            name,
        })
    }

    /// Left edge of the matched rectangle, in the coordinates of the whole image.
    #[getter]
    fn x(&self) -> u32 {
        self.m.x
    }

    /// Top edge of the matched rectangle, in the coordinates of the whole image.
    #[getter]
    fn y(&self) -> u32 {
        self.m.y
    }

    /// Width of the template.
    #[getter]
    fn width(&self) -> u32 {
        self.m.width
    }

    /// Height of the template.
    #[getter]
    fn height(&self) -> u32 {
        self.m.height
    }

    /// Score of the metric.
    #[getter]
    fn score(&self) -> f64 {
        self.m.score
    }

    /// Name of the template, or its index when it has no name.
    #[getter]
    fn template<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match &self.name {
            Some(n) => PyString::new(py, n).into_any(),
            None => self.m.template.into_pyobject(py)?.into_any(),
        })
    }

    /// Index of the template in the Matcher (0 for Image.find).
    #[getter]
    fn index(&self) -> u32 {
        self.m.template
    }

    /// The matched rectangle.
    #[getter]
    fn rect(&self) -> PyRect {
        PyRect::new(self.m.rect())
    }

    /// Center (x, y) of the matched rectangle.
    #[getter]
    fn center(&self) -> (f64, f64) {
        self.m.center()
    }

    /// Integer center of the match in the coordinates of the searched image.
    #[getter]
    fn center_pixel(&self) -> (u64, u64) {
        self.m.center_pixel()
    }

    fn __repr__(&self) -> String {
        let m = &self.m;
        let template = match &self.name {
            Some(n) => format!("{n:?}"),
            None => m.template.to_string(),
        };
        format!(
            "Match(x={}, y={}, width={}, height={}, score={}, template={template})",
            m.x,
            m.y,
            m.width,
            m.height,
            float_repr(m.score)
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> Reduce<'py, Bound<'py, PyTuple>> {
        let py = slf.py();
        let me = slf.get();
        let m = &me.m;
        let args = PyTuple::new(
            py,
            [
                m.x.into_pyobject(py)?.into_any(),
                m.y.into_pyobject(py)?.into_any(),
                m.width.into_pyobject(py)?.into_any(),
                m.height.into_pyobject(py)?.into_any(),
                m.score.into_pyobject(py)?.into_any(),
                me.template(py)?,
                m.template.into_pyobject(py)?.into_any(),
            ],
        )?;
        Ok((slf.get_type(), args))
    }
}

/// Counts per channel, returned by Image.histogram.
#[pyclass(module = "miwake", name = "Histogram", frozen, eq)]
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct PyHistogram {
    hist: Histogram,
}

impl PyHistogram {
    pub(crate) fn new(hist: Histogram) -> PyHistogram {
        PyHistogram { hist }
    }
}

#[pymethods]
impl PyHistogram {
    #[new]
    #[pyo3(text_signature = "(bins, counts)")]
    fn py_new(
        py: Python<'_>,
        bins: &Bound<'_, PyAny>,
        counts: &Bound<'_, PyAny>,
    ) -> PyResult<PyHistogram> {
        let bins = basic::usize(bins, "bins")?;
        let counts = basic::u64_lists(counts, "counts")?;
        if counts.iter().any(|c| c.len() != bins) {
            return Err(errors::invalid(
                py,
                format!("every channel of counts must have {bins} bins"),
            ));
        }
        Ok(PyHistogram {
            hist: Histogram { bins, counts },
        })
    }

    /// Number of bins.
    #[getter]
    fn bins(&self) -> usize {
        self.hist.bins
    }

    /// Counts per channel in memory order: one list of `bins` counts for each channel.
    #[getter]
    fn counts(&self) -> Vec<Vec<u64>> {
        self.hist.counts.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Histogram(bins={}, channels={})",
            self.hist.bins,
            self.hist.counts.len()
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> Reduce<'py, (usize, Vec<Vec<u64>>)> {
        let h = &slf.get().hist;
        Ok((slf.get_type(), (h.bins, h.counts.clone())))
    }
}

/// Statistics of one channel, returned by Image.stats. Integer images are normalized to 0 to
/// 1; f32 images use the raw values and skip NaN.
#[pyclass(module = "miwake", name = "ChannelStats", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyChannelStats {
    stats: ChannelStats,
}

impl PyChannelStats {
    pub(crate) fn new(stats: ChannelStats) -> PyChannelStats {
        PyChannelStats { stats }
    }
}

#[pymethods]
impl PyChannelStats {
    #[new]
    #[pyo3(text_signature = "(min, max, mean, stddev, median)")]
    fn py_new(
        min: &Bound<'_, PyAny>,
        max: &Bound<'_, PyAny>,
        mean: &Bound<'_, PyAny>,
        stddev: &Bound<'_, PyAny>,
        median: &Bound<'_, PyAny>,
    ) -> PyResult<PyChannelStats> {
        Ok(PyChannelStats {
            stats: ChannelStats {
                min: basic::f64(min, "min")?,
                max: basic::f64(max, "max")?,
                mean: basic::f64(mean, "mean")?,
                stddev: basic::f64(stddev, "stddev")?,
                median: basic::f64(median, "median")?,
            },
        })
    }

    /// Minimum.
    #[getter]
    fn min(&self) -> f64 {
        self.stats.min
    }

    /// Maximum.
    #[getter]
    fn max(&self) -> f64 {
        self.stats.max
    }

    /// Mean.
    #[getter]
    fn mean(&self) -> f64 {
        self.stats.mean
    }

    /// Population standard deviation (divided by n).
    #[getter]
    fn stddev(&self) -> f64 {
        self.stats.stddev
    }

    /// Median; the mean of the two middle values when the count is even, as numpy.median.
    #[getter]
    fn median(&self) -> f64 {
        self.stats.median
    }

    fn __repr__(&self) -> String {
        let s = &self.stats;
        format!(
            "ChannelStats(min={}, max={}, mean={}, stddev={}, median={})",
            float_repr(s.min),
            float_repr(s.max),
            float_repr(s.mean),
            float_repr(s.stddev),
            float_repr(s.median)
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> Reduce<'py, (f64, f64, f64, f64, f64)> {
        let s = slf.get().stats;
        Ok((slf.get_type(), (s.min, s.max, s.mean, s.stddev, s.median)))
    }
}

/// `repr()` に使う浮動小数点数の表記 (往復する最短の桁。整数の値には `.0` を付ける)。
fn float_repr(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let s = format!("{v:?}");
    if s.contains(['.', 'e', 'E']) {
        s
    } else {
        format!("{s}.0")
    }
}
