//! `miwake.Template` と `miwake.Matcher`。
//!
//! コンストラクタと `Matcher.find` / `Matcher.find_all` は、キーワード引数 (`mask`、`metric`、
//! `threshold` など) を操作の宣言 (`find`、`find_all`) から `generated/ops.rs` に生成する。
//! ここには、生成したコードが呼ぶ組み立てと探索、属性、pickle を手で書く。doc コメントは
//! Python の docstring になるので英語で書き、型スタブの docstring と同じにする。

use miwake::{Image, MaskMode, Match, MatchOptions, Matcher, Metric, Template};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::image::PyImage;
use crate::ops::enums;
use crate::types::PyMatch;
use crate::{buffer, convert, errors, run};

/// A template for Matcher: an image to look for, an optional name, and which of its pixels
/// count (mask: "alpha", "off" or an image of the same size, as in Image.find).
///
/// Matches report the name as Match.template; without a name they report the index.
#[pyclass(module = "miwake", name = "Template", frozen)]
pub(crate) struct PyTemplate {
    template: Template,
    name: Option<String>,
}

impl PyTemplate {
    /// 生成したコンストラクタが呼ぶ。`mask` は変換済み。
    pub(crate) fn create(
        image: &Bound<'_, PyAny>,
        name: Option<&Bound<'_, PyAny>>,
        mask: MaskMode,
    ) -> PyResult<PyTemplate> {
        let image = convert::image(image, "image")?;
        let name = match name {
            None => None,
            Some(n) => match n.cast::<PyString>() {
                Ok(s) => Some(s.to_str()?.to_string()),
                Err(_) => return Err(convert::type_error("name", "a str or None", n)),
            },
        };
        Ok(PyTemplate {
            template: Template::new(image).with_mask(mask),
            name,
        })
    }
}

/// マスクを Python の値にする。
fn mask_to_py<'py>(py: Python<'py>, m: &MaskMode) -> PyResult<Bound<'py, PyAny>> {
    Ok(match m {
        MaskMode::Alpha => PyString::new(py, "alpha").into_any(),
        MaskMode::Off => PyString::new(py, "off").into_any(),
        MaskMode::Image(img) => Bound::new(py, PyImage::new(img.clone()))?.into_any(),
    })
}

#[pymethods]
impl PyTemplate {
    /// The template image.
    #[getter]
    fn image(&self) -> PyImage {
        PyImage::new(self.template.image.clone())
    }

    /// Name reported as Match.template, or None.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Which template pixels count: "alpha", "off" or an image with a positive gray or color value at each pixel to include.
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        mask_to_py(py, &self.template.mask)
    }

    fn __repr__(&self) -> String {
        let img = &self.template.image;
        let name = match &self.name {
            Some(n) => format!(" {n:?}"),
            None => String::new(),
        };
        let mask = match &self.template.mask {
            MaskMode::Alpha => "alpha",
            MaskMode::Off => "off",
            MaskMode::Image(_) => "image",
        };
        format!(
            "<miwake.Template{name} {}x{} {} {} mask={mask}>",
            img.width(),
            img.height(),
            img.layout().name(),
            img.sample_type().name()
        )
    }

    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args = PyTuple::new(py, [self.image()])?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("name", self.name.as_deref())?;
        kwargs.set_item("mask", self.mask(py)?)?;
        Ok((args, kwargs))
    }
}

/// Several templates searched together, with one metric. Overlaps are removed across all
/// templates (non-maximum suppression).
///
/// templates is a sequence of Template or Image (an Image is a Template with no name and the
/// default mask). metric and tolerance are as in Image.find.
#[pyclass(module = "miwake", name = "Matcher", frozen)]
pub(crate) struct PyMatcher {
    matcher: Matcher,
    templates: Vec<Py<PyTemplate>>,
    names: Vec<Option<String>>,
    metric: Metric,
    tolerance: f64,
}

impl PyMatcher {
    /// 生成したコンストラクタが呼ぶ。`metric` と `tolerance` は変換済み。
    pub(crate) fn create(
        templates: &Bound<'_, PyAny>,
        metric: Metric,
        tolerance: f64,
    ) -> PyResult<PyMatcher> {
        let py = templates.py();
        let expected = "a sequence of miwake.Template or miwake.Image";
        if templates.is_instance_of::<PyString>() {
            return Err(convert::type_error("templates", expected, templates));
        }
        let items = convert::type_checked(templates.try_iter(), templates, "templates", expected)?;
        let mut objects = Vec::new();
        for (i, item) in items.enumerate() {
            let item = item?;
            let object = if let Ok(t) = item.cast::<PyTemplate>() {
                t.clone().unbind()
            } else if item.is_instance_of::<PyImage>() {
                Py::new(py, PyTemplate::create(&item, None, MaskMode::Alpha)?)?
            } else {
                return Err(convert::type_error(
                    &format!("templates[{i}]"),
                    "a miwake.Template or miwake.Image",
                    &item,
                ));
            };
            objects.push(object);
        }
        let list: Vec<Template> = objects.iter().map(|t| t.get().template.clone()).collect();
        let names = objects.iter().map(|t| t.get().name.clone()).collect();
        let matcher = Matcher::new(list).map_err(|e| errors::to_py(py, e))?;
        Ok(PyMatcher {
            matcher,
            templates: objects,
            names,
            metric,
            tolerance,
        })
    }

    /// 生成した `find` / `find_all` が探索の設定を作るときの、Matcher が持つ値。
    pub(crate) fn metric(&self) -> Metric {
        self.metric
    }

    pub(crate) fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// 探す画像と、結果の座標に足す原点。コピー時に切り出した ROI は探索側で再適用しない。
    fn borrow(
        image: &Bound<'_, PyAny>,
        layout: Option<&Bound<'_, PyAny>>,
        options: &mut MatchOptions,
    ) -> PyResult<(Image, (u32, u32))> {
        let layout = layout.map(|v| enums::layout(v, "layout")).transpose()?;
        let (img, cropped) = buffer::borrow_region(image, "image", layout, options.roi)?;
        if let Some(r) = cropped {
            options.roi = None;
            Ok((img, (r.x, r.y)))
        } else {
            Ok((img, (0, 0)))
        }
    }

    fn named(&self, mut m: Match, origin: (u32, u32)) -> PyMatch {
        // 切り出した矩形は元画像内に収まり、一致はその矩形に収まる。
        m.x += origin.0;
        m.y += origin.1;
        PyMatch::named(m, &self.names)
    }

    /// 生成した `find` が呼ぶ。最良の 1 件。
    pub(crate) fn search_best(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        layout: Option<&Bound<'_, PyAny>>,
        mut options: MatchOptions,
    ) -> PyResult<Option<PyMatch>> {
        // 配列を取り込む時間も、制限時間に数える
        let call = run::Call::start();
        let (img, origin) = PyMatcher::borrow(image, layout, &mut options)?;
        let matcher = &self.matcher;
        let templates = matcher.templates().iter().map(|t| &t.image);
        let found = run::search(
            py,
            call,
            run::Search::Best,
            &img,
            options.roi,
            templates,
            |call| {
                call.limit(&mut options);
                matcher.find(&img, &options)
            },
        )?;
        // 借りたバッファは GIL を持って手放す
        drop(img);
        Ok(found.map(|m| self.named(m, origin)))
    }

    /// 生成した `find_all` が呼ぶ。しきい値を満たす全件。
    pub(crate) fn search_all(
        &self,
        py: Python<'_>,
        image: &Bound<'_, PyAny>,
        layout: Option<&Bound<'_, PyAny>>,
        mut options: MatchOptions,
    ) -> PyResult<Vec<PyMatch>> {
        let call = run::Call::start();
        let (img, origin) = PyMatcher::borrow(image, layout, &mut options)?;
        let matcher = &self.matcher;
        let templates = matcher.templates().iter().map(|t| &t.image);
        let found = run::search(
            py,
            call,
            run::Search::All,
            &img,
            options.roi,
            templates,
            |call| {
                call.limit(&mut options);
                matcher.find_all(&img, &options)
            },
        )?;
        drop(img);
        Ok(found.into_iter().map(|m| self.named(m, origin)).collect())
    }
}

#[pymethods]
impl PyMatcher {
    /// The templates, in order.
    #[getter]
    fn templates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.templates.iter().map(|t| t.clone_ref(py)))
    }

    /// Metric (its canonical name, for example "zncc").
    #[getter(metric)]
    fn metric_name(&self) -> &'static str {
        self.metric.name()
    }

    /// Allowed difference per sample for the exact metric.
    #[getter(tolerance)]
    fn tolerance_value(&self) -> f64 {
        self.tolerance
    }

    fn __len__(&self) -> usize {
        self.templates.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "<miwake.Matcher {} templates metric={}>",
            self.templates.len(),
            self.metric.name()
        )
    }

    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let args = PyTuple::new(py, [self.templates(py)?])?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("metric", self.metric.name())?;
        kwargs.set_item("tolerance", self.tolerance)?;
        Ok((args, kwargs))
    }
}
