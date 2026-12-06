//! `miwake.compat` の下回り。OpenCV の `matchTemplate` と `minMaxLoc` と同じ形で、同じ値を返す。
//!
//! 計算前に書き換え可能な入力をコピーする。miwake はアルファを照合しないので、
//! OpenCV が 4 番目のチャネルも値として照合する 2 チャネルと 4 チャネルの入力は、結果が
//! 食い違わないよう UnsupportedFormatError にする。

use miwake::{
    Cancel, Image, ImageBuf, Layout, MaskMode, MatchOptions, Metric, PixelFormat, SampleType,
    Threshold,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};

use crate::image::PyImage;
use crate::{buffer, convert, errors, run};

/// OpenCV の `TM_*` の値 (0〜5) の順の指標。
const METHODS: [Metric; 6] = [
    Metric::Ssd,
    Metric::SsdNormed,
    Metric::Ccorr,
    Metric::Ncc,
    Metric::Ccoeff,
    Metric::Zncc,
];

/// `method`: OpenCV の定数 (0〜5) か、指標の名前 (`"zncc"`、`"TM_CCOEFF_NORMED"` など)。
fn method(v: &Bound<'_, PyAny>) -> PyResult<Metric> {
    let py = v.py();
    if let Ok(s) = v.cast::<PyString>() {
        return Metric::parse(s.to_str()?).map_err(|e| errors::to_py(py, e));
    }
    if v.is_instance_of::<PyBool>() {
        return Err(convert::type_error("method", "an int or a str", v));
    }
    let i = convert::usize(v, "method")
        .map_err(|_| convert::type_error("method", "an int or a str", v))?;
    METHODS.get(i).copied().ok_or_else(|| {
        errors::invalid(
            py,
            format!("method must be one of the TM_* constants, 0 to 5 (got {i})"),
        )
    })
}

/// 照合する画像を借りる。1 チャネルか 3 チャネルだけ。
fn input(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Image> {
    let img = buffer::borrow(v, name, None)?;
    let layout = img.layout();
    if layout.has_alpha() {
        return Err(errors::unsupported(
            v.py(),
            format!(
                "{name} has {} channels; miwake does not match alpha, so the result would differ \
                 from OpenCV (drop the last channel first)",
                layout.channels()
            ),
        ));
    }
    Ok(img)
}

/// マスク: テンプレートと同じ大きさの 1 チャネルの uint8 (0 以外を使う) か、0 と 1 だけの
/// float32。
fn mask(v: &Bound<'_, PyAny>, templ: &Image) -> PyResult<MaskMode> {
    let py = v.py();
    let m = buffer::borrow(v, "mask", None)?;
    if m.layout() != Layout::Gray {
        return Err(errors::unsupported(py, "mask must have one channel"));
    }
    if (m.width(), m.height()) != (templ.width(), templ.height()) {
        return Err(errors::invalid(
            py,
            format!(
                "mask is {}x{} but templ is {}x{}",
                m.width(),
                m.height(),
                templ.width(),
                templ.height()
            ),
        ));
    }
    match m.sample_type() {
        SampleType::U8 => Ok(MaskMode::Image(m)),
        SampleType::F32 => {
            let mut out = ImageBuf::new(
                m.width(),
                m.height(),
                PixelFormat::new(SampleType::U8, Layout::Gray),
            )
            .map_err(|e| errors::to_py(py, e))?;
            for y in 0..m.height() {
                let src = m.row_f32(y);
                for (d, &s) in out.row_mut(y).iter_mut().zip(src) {
                    *d = if s == 0.0 {
                        0
                    } else if s == 1.0 {
                        255
                    } else {
                        return Err(errors::unsupported(
                            py,
                            "float32 masks must hold only 0 and 1 (weighted masks are not \
                             supported)",
                        ));
                    };
                }
            }
            Ok(MaskMode::Image(out.into_image()))
        }
        SampleType::U16 => Err(errors::unsupported(
            py,
            "mask must be uint8 or float32, as in OpenCV",
        )),
    }
}

/// `compat.match_template` の計算。スコアマップを f32 のグレーの画像で返す。
#[pyfunction]
#[pyo3(name = "_match_template", signature = (image, templ, method, mask = None))]
pub(crate) fn match_template(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    templ: &Bound<'_, PyAny>,
    method: &Bound<'_, PyAny>,
    mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyImage> {
    let metric = self::method(method)?;
    let img = input(image, "image")?;
    let tpl = input(templ, "templ")?;
    let mask = match mask {
        Some(m) => self::mask(m, &tpl)?,
        None => MaskMode::Off,
    };
    let cancel = Cancel::new();
    let options = MatchOptions {
        metric,
        // score_map は閾値を読まない (すべての位置のスコアを返す)
        threshold: Threshold::Off,
        mask,
        cancel: Some(cancel.clone()),
        ..MatchOptions::default()
    };
    let out = run::cancellable(py, &cancel, || {
        miwake::matching::score_map(&img, &tpl, &options)
    });
    // 借りたバッファは GIL を持って手放す
    drop((options, img, tpl));
    Ok(PyImage::new(out?))
}

/// 最小値と最大値と、その位置 `(x, y)`。
struct Extremes {
    min: f64,
    max: f64,
    min_at: (u32, u32),
    max_at: (u32, u32),
}

/// `min_max_loc` の戻り値: `(min_val, max_val, min_loc, max_loc)`。
type MinMaxLoc = (f64, f64, (i64, i64), (i64, i64));

/// 最小値・最大値の位置を探す (行優先で最初のもの。NaN とマスクが 0 の位置は飛ばす)。
fn extremes(img: &Image, mask: Option<&Image>) -> Option<Extremes> {
    let mut best: Option<Extremes> = None;
    for y in 0..img.height() {
        let keep = |x: usize| mask.is_none_or(|m| m.row(y)[x] != 0);
        let mut visit = |x: usize, v: f64| {
            if v.is_nan() || !keep(x) {
                return;
            }
            let at = (x as u32, y);
            match &mut best {
                None => {
                    best = Some(Extremes {
                        min: v,
                        max: v,
                        min_at: at,
                        max_at: at,
                    })
                }
                Some(e) => {
                    if v < e.min {
                        e.min = v;
                        e.min_at = at;
                    }
                    if v > e.max {
                        e.max = v;
                        e.max_at = at;
                    }
                }
            }
        };
        match img.sample_type() {
            SampleType::U8 => img
                .row(y)
                .iter()
                .enumerate()
                .for_each(|(x, &v)| visit(x, v as f64)),
            SampleType::U16 => img
                .row_u16(y)
                .iter()
                .enumerate()
                .for_each(|(x, &v)| visit(x, v as f64)),
            SampleType::F32 => img
                .row_f32(y)
                .iter()
                .enumerate()
                .for_each(|(x, &v)| visit(x, v as f64)),
        }
    }
    best
}

/// `compat.min_max_loc` の計算。`(min_val, max_val, min_loc, max_loc)`、位置は `(x, y)`。
/// 数える位置が無ければ OpenCV と同じく `(0.0, 0.0, (-1, -1), (-1, -1))`。
#[pyfunction]
#[pyo3(name = "_min_max_loc", signature = (src, mask = None))]
pub(crate) fn min_max_loc(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<MinMaxLoc> {
    let img = buffer::borrow(src, "src", None)?;
    if img.channels() != 1 {
        return Err(errors::unsupported(
            py,
            format!("src must have one channel (got {})", img.channels()),
        ));
    }
    let mask = match mask {
        Some(m) => {
            let m = buffer::borrow(m, "mask", None)?;
            if m.layout() != Layout::Gray || m.sample_type() != SampleType::U8 {
                return Err(errors::unsupported(
                    py,
                    "mask must be a one-channel uint8 array",
                ));
            }
            if (m.width(), m.height()) != (img.width(), img.height()) {
                return Err(errors::invalid(py, "mask must have the size of src"));
            }
            Some(m)
        }
        None => None,
    };
    let found = run::compute(py, || Ok(extremes(&img, mask.as_ref())));
    drop((img, mask));
    let loc = |(x, y): (u32, u32)| (i64::from(x), i64::from(y));
    Ok(match found? {
        Some(e) => (e.min, e.max, loc(e.min_at), loc(e.max_at)),
        None => (0.0, 0.0, (-1, -1), (-1, -1)),
    })
}
