"""Value semantics of recognition results."""

import copy
import pickle
from pathlib import Path

import miwake as mw
import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[3] / "crates/miwake-nn/tests/data"
MODEL = DATA / "tiny.mwk"


@pytest.fixture(scope="module")
def image() -> mw.Image:
    """A row of black blocks with a strip of ruby above it."""
    pixels = np.full((120, 240), 255, np.uint8)
    pixels[30:36, 90:122] = 0
    for x in range(65, 185, 25):
        pixels[40:58, x : x + 17] = 0
    return mw.Image.from_buffer(pixels)


def test_result_and_line_repr(image: mw.Image) -> None:
    """The page shows the lines and their text, boxes and ruby."""
    page = mw.OcrEngine(MODEL).recognize(
        image, roi=(40, 20, 200, 100), ruby_separation=True
    )
    [line] = page.lines
    assert page.lines[0] == page.lines[0]
    assert line.text
    assert line.ruby == [mw.Rect(90, 30, 32, 6)]
    assert repr(line) == (
        f"TextLine(text={line.text!r}, bbox={line.bbox!r}, direction={line.direction!r}, "
        f"confidence={line.confidence!r}, ruby={line.ruby!r})"
    )
    assert repr(page).startswith("OcrResult(width=240, height=120, detection='classic'")
    assert f"lines=[{line!r}]" in repr(page)


def test_empty_page_equality(image: mw.Image) -> None:
    """The detection method distinguishes otherwise identical empty pages."""
    engine = mw.OcrEngine(MODEL)
    blank = image.crop(0, 0, 16, 8)
    page = engine.recognize(blank)
    given = engine.recognize_lines(blank, [])
    assert given.lines == page.lines == []
    assert given != page
    assert given == engine.recognize_lines(blank, [])
    assert pickle.loads(pickle.dumps(page)) == page


def test_text_and_ruby_in_line_state() -> None:
    """Quotes and line breaks are escaped, and ruby participates in equality."""
    text = "保存'しました\n"
    bbox = mw.Rect(1, 5, 60, 12)
    ruby = [mw.Rect(1, 1, 20, 4)]
    line = mw.TextLine._from_state(text, bbox, "horizontal", 0.75, ruby)
    assert f"text={text!r}" in repr(line)
    assert line != mw.TextLine._from_state(text, bbox, "horizontal", 0.75, [])
    assert line != mw.TextLine._from_state(text, bbox, "horizontal", 0.5, ruby)
    assert pickle.loads(pickle.dumps(line)) == line
    with pytest.raises(mw.InvalidArgumentError, match="confidence"):
        mw.TextLine._from_state(text, bbox, "horizontal", float("nan"), ruby)


@pytest.mark.parametrize("detection", ["classic", "given", "learned"])
def test_copy_and_pickle(image: mw.Image, detection: str) -> None:
    """Every field survives shallow and deep copies and serialization."""
    if detection == "learned":
        engine = mw.OcrEngine(MODEL, detector=DATA / "tiny-det.mwk", detector_scale=1.5)
        page = engine.recognize(image)
        assert page.detector_scale == 1.5
    elif detection == "given":
        regions = [
            mw.LineRegion((65, 40, 120, 18)),
            mw.LineRegion((90, 30, 17, 28), direction="vertical"),
        ]
        page = mw.OcrEngine(MODEL).recognize_lines(image, regions)
        assert page.lines[0] != page.lines[1]
    else:
        page = mw.OcrEngine(MODEL).recognize(
            image, roi=(40, 20, 200, 100), ruby_separation=True
        )
        assert page.lines[0].ruby
    assert page.detection == detection

    for restored in (
        copy.copy(page),
        copy.deepcopy(page),
        pickle.loads(pickle.dumps(page)),
    ):
        assert restored == page
        assert (restored.width, restored.height) == (page.width, page.height)
        assert restored.detection == page.detection
        assert restored.detector_scale == page.detector_scale
        assert restored.effective_detector_scale == page.effective_detector_scale
        assert restored.lines == page.lines
        assert restored.full_text == page.full_text
    for line in page.lines:
        assert copy.copy(line) == copy.deepcopy(line) == line
        assert pickle.loads(pickle.dumps(line)) == line


def test_detector_scale_follows_the_area_read_and_survives_pickle() -> None:
    """The requested scale remains available when the detector shrinks or enlarges the page."""
    image = mw.Image.from_buffer(np.full((2176, 128), 255, np.uint8))
    engine = mw.OcrEngine(MODEL, detector=DATA / "tiny-det.mwk")
    page = engine.recognize(image)
    assert page.detector_scale == 1.0
    assert page.effective_detector_scale == 0.5
    assert "effective_detector_scale=0.5" in repr(page)
    assert pickle.loads(pickle.dumps(page)) == page
    # An area the size of part of a screen is enlarged, unless a scale is requested
    part = engine.recognize(image, roi=(0, 100, 120, 150))
    assert (part.detector_scale, part.effective_detector_scale) == (1.0, 1.5)
    assert pickle.loads(pickle.dumps(part)) == part
    fixed = mw.OcrEngine(MODEL, detector=DATA / "tiny-det.mwk", detector_scale=1)
    assert fixed.recognize(image, roi=(0, 100, 120, 150)).effective_detector_scale == 1
    assert engine.recognize(image, roi=(0, 0, 128, 64)).effective_detector_scale is None
    assert engine.recognize_lines(image, []).effective_detector_scale is None
    with pytest.raises(mw.InvalidArgumentError, match="effective_detector_scale"):
        mw.OcrResult._from_state(128, 2176, "learned", 1.0, 0.0, [])
