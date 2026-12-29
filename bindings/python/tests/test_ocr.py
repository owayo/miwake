"""Recognition through the Python extension."""

import copy
import hashlib
import inspect
import pickle
import re
import subprocess
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

import miwake as mw
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "crates/miwake-nn/tests/data/tiny.mwk"
#: A tiny detector model. It reports one box that covers the page, whatever the page.
DETECTOR = ROOT / "crates/miwake-nn/tests/data/tiny-det.mwk"
#: The default set that releases distribute.
RELEASED_SET = ROOT / ".github/model-inputs/OCR-DEFAULT-SET.txt"
#: A white page with nothing to read.
BLANK = mw.Image.from_buffer(bytes([255]) * 128, width=16, height=8, layout="gray")
#: The largest integer representable as a usize on 64-bit platforms.
USIZE_MAX = 2**64 - 1


def exactly(message: str) -> str:
    """Make a pattern that matches the whole message of an exception.

    Args:
        message: The message.

    Returns:
        A pattern for pytest.raises(match=...).

    """
    return f"^{re.escape(message)}$"


@pytest.fixture(scope="module")
def engine() -> mw.OcrEngine:
    """Engine with the tiny test model.

    Returns:
        An OcrEngine.

    """
    return mw.OcrEngine(MODEL)


def block_page(rows: int, width: int) -> mw.Image:
    """Make a white page with rows of black blocks, which are read as text lines.

    Args:
        rows: Number of rows.
        width: Width of the page in pixels.

    Returns:
        A gray u8 image.

    """
    pixels = np.full((20 + rows * 18, width), 255, np.uint8)
    for row in range(rows):
        y = 10 + row * 18
        for x in range(10, width - 16, 14):
            pixels[y : y + 8, x : x + 6] = 0
    return mw.Image.from_buffer(pixels)


def test_models_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The wheel installs both models and the settings used by OcrEngine()."""
    release = tmp_path / "release files"
    release.mkdir()
    sums = []
    for name, source in [
        ("miwake-ocr-ja.mwk", MODEL),
        ("miwake-det-db-small.mwk", DETECTOR),
        ("OCR-DEFAULT-SET.txt", RELEASED_SET),
    ]:
        data = source.read_bytes()
        (release / name).write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    (release / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")
    models = tmp_path / "models"
    monkeypatch.setenv("MIWAKE_OCR_RELEASE_URL", release.as_uri())
    monkeypatch.setenv("MIWAKE_MODEL_DIR", str(models))
    command = [sys.executable, "-m", "miwake", "models", "install"]
    subprocess.run(command, check=True)
    engine = mw.OcrEngine()
    assert engine.model_path == str(models / "miwake-ocr-ja.mwk")
    assert engine.detector_path == str(models / "miwake-det-db-small.mwk")
    assert engine.detector_scale == 1

    (release / "miwake-ocr-ja.mwk").write_bytes(b"corrupt")
    other = tmp_path / "other models"
    failed = subprocess.run(
        [*command, "--model-dir", str(other)], capture_output=True, check=False
    )
    assert failed.returncode == 2
    assert b"SHA-256 mismatch" in failed.stderr
    assert b"Traceback" not in failed.stderr
    assert not list(other.iterdir())


def test_ocr_model_paths_and_shared_engine(tmp_path: Path, monkeypatch) -> None:
    """Explicit and default model loading recognize the same page."""
    (tmp_path / "miwake-ocr-ja.mwk").write_bytes(MODEL.read_bytes())
    monkeypatch.setenv("MIWAKE_MODEL_DIR", str(tmp_path))
    engine = mw.OcrEngine()
    image = mw.Image.from_buffer(bytes([255]) * 128, width=16, height=8, layout="gray")
    page = engine.recognize(image)
    assert (page.width, page.height, page.lines, page.full_text) == (16, 8, [], "")
    assert (
        mw.OcrEngine(MODEL).recognize(image, mode="accurate").full_text
        == page.full_text
    )
    with pytest.raises(mw.InvalidArgumentError):
        engine.recognize(image, charset="unknown")
    with pytest.raises(mw.InvalidArgumentError, match="allowed_chars"):
        engine.recognize(image, allowed_chars="")
    with pytest.raises(mw.IoError):
        mw.OcrEngine(tmp_path / "missing.mwk")


@pytest.fixture
def installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Model directory as the installer leaves it, selected by MIWAKE_MODEL_DIR.

    Returns:
        The directory containing both models and the default set.

    """
    (tmp_path / "miwake-ocr-ja.mwk").write_bytes(MODEL.read_bytes())
    (tmp_path / "miwake-det-db-small.mwk").write_bytes(DETECTOR.read_bytes())
    (tmp_path / "miwake-ocr-default.txt").write_bytes(RELEASED_SET.read_bytes())
    monkeypatch.setenv("MIWAKE_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_install_help_is_specific_to_missing_default_models(installed: Path) -> None:
    """Invalid arguments and explicit file errors should point to their own cause."""
    with pytest.raises(mw.InvalidArgumentError, match="scale") as scale:
        mw.OcrEngine(detector_scale=0)
    with pytest.raises(mw.IoError, match="nowhere") as detector:
        mw.OcrEngine(detector=installed / "nowhere.mwk")
    for error in (scale, detector):
        assert "MIWAKE_MODEL_DIR" not in str(error.value)
        assert "miwake-ocr-default.txt" not in str(error.value)
        assert "models install" not in str(error.value)

    (installed / "miwake-ocr-default.txt").unlink()
    (installed / "miwake-ocr-ja.mwk").unlink()
    with pytest.raises(mw.IoError, match="python -m miwake models install"):
        mw.OcrEngine()


def test_the_default_set_selects_the_detector(installed: Path) -> None:
    """With no arguments the engine follows the set of the model directory."""
    recognition = str(installed / "miwake-ocr-ja.mwk")
    detector = str(installed / "miwake-det-db-small.mwk")
    page = block_page(6, 200)
    engine = mw.OcrEngine()
    assert (engine.model_path, engine.detector_path, engine.detector_scale) == (
        recognition,
        detector,
        1.0,
    )
    learned = engine.recognize(page)
    assert (learned.detection, learned.detector_scale) == ("learned", 1.0)
    assert len(learned.lines) == 1
    # an image too small for the detector model is read with classic detection
    small = engine.recognize(block_page(2, 120))
    assert (small.detection, small.detector_scale) == ("classic", None)

    classic = mw.OcrEngine(detector=False)
    assert (classic.model_path, classic.detector_path) == (recognition, None)
    assert classic.detector_scale is None
    lines = classic.recognize(page)
    assert (lines.detection, lines.detector_scale, len(lines.lines)) == (
        "classic",
        None,
        6,
    )
    # one recognition model alone reads the same lines
    alone = mw.OcrEngine(recognition)
    assert (alone.model_path, alone.detector_path) == (recognition, None)
    assert [(x.text, x.bbox) for x in alone.recognize(page).lines] == [
        (x.text, x.bbox) for x in lines.lines
    ]

    scaled = mw.OcrEngine(detector_scale=1.5)
    assert (scaled.detector_path, scaled.detector_scale) == (detector, 1.5)
    assert scaled.recognize(page).detector_scale == 1.5
    for explicit in (
        mw.OcrEngine(detector=True),
        mw.OcrEngine(detector=detector),
        mw.OcrEngine(recognition, detector=True),
        mw.OcrEngine(recognition, detector=Path(detector)),
    ):
        assert (explicit.detector_path, explicit.detector_scale) == (detector, 1.0)
        assert explicit.recognize(page).detection == "learned"


def test_a_directory_without_a_set_keeps_classic_detection(installed: Path) -> None:
    """A detector model in the directory is not used unless the set names it."""
    (installed / "miwake-ocr-default.txt").unlink()
    engine = mw.OcrEngine()
    assert engine.detector_path is None
    assert engine.recognize(block_page(6, 200)).detection == "classic"
    assert mw.OcrEngine(detector=True).detector_path is not None
    with pytest.raises(
        mw.InvalidArgumentError, match="detector_scale needs a detector"
    ):
        mw.OcrEngine(detector_scale=1.5)


def test_a_set_that_cannot_be_followed_is_an_error(installed: Path) -> None:
    """A missing detector model of the set is reported, not replaced."""
    (installed / "miwake-det-db-small.mwk").unlink()
    with pytest.raises(mw.IoError, match=re.escape("miwake-ocr-default.txt")):
        mw.OcrEngine()
    assert mw.OcrEngine(detector=False).detector_path is None
    (installed / "miwake-ocr-default.txt").write_text("format = 2\n")
    with pytest.raises(mw.UnsupportedFormatError, match="update miwake"):
        mw.OcrEngine()


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        pytest.param(
            (),
            {"detector": False, "detector_scale": 1.0},
            mw.InvalidArgumentError,
            "detector_scale needs a detector",
            id="classic with a scale",
        ),
        pytest.param(
            (MODEL,),
            {"detector_scale": 1.0},
            mw.InvalidArgumentError,
            "detector_scale needs a detector",
            id="one model with a scale",
        ),
        pytest.param(
            (),
            {"detector_scale": 0},
            mw.InvalidArgumentError,
            "detector scale must be positive and finite",
            id="detector_scale=0",
        ),
        pytest.param(
            (),
            {"detector": 1},
            TypeError,
            "detector must be a bool, a str or os.PathLike, not int",
            id="detector=1",
        ),
        pytest.param(
            (),
            {"detector_scale": "1"},
            TypeError,
            "detector_scale must be a number, not str",
            id="detector_scale='1'",
        ),
        pytest.param(
            (),
            {"detector_scale": True},
            TypeError,
            "detector_scale must be a number, not bool",
            id="detector_scale=True",
        ),
    ],
)
def test_the_detector_arguments_are_checked(
    installed: Path,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    """The detector and its scale follow the rules of every other argument."""
    with pytest.raises(error, match=re.escape(message)):
        mw.OcrEngine(*args, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        pytest.param(
            {"beam_width": -1},
            mw.InvalidArgumentError,
            f"beam_width must be between 0 and {USIZE_MAX} (got -1)",
            id="beam_width=-1",
        ),
        pytest.param(
            {"beam_width": 2**64},
            mw.InvalidArgumentError,
            f"beam_width must be between 0 and {USIZE_MAX} (got {2**64})",
            id="beam_width=2**64",
        ),
        pytest.param(
            {"beam_width": np.int64(-1)},
            mw.InvalidArgumentError,
            f"beam_width must be between 0 and {USIZE_MAX} (got -1)",
            id="beam_width=np.int64(-1)",
        ),
        pytest.param(
            {"beam_width": True},
            TypeError,
            "beam_width must be an int, not bool",
            id="beam_width=True",
        ),
        pytest.param(
            {"beam_width": 5.0},
            TypeError,
            "beam_width must be an int, not float",
            id="beam_width=5.0",
        ),
        pytest.param(
            {"beam_threshold": 10**400},
            mw.InvalidArgumentError,
            "beam_threshold is out of range",
            id="beam_threshold=10**400",
        ),
        pytest.param(
            {"beam_threshold": 1e300},
            mw.InvalidArgumentError,
            "beam_threshold is out of range",
            id="beam_threshold=1e300",
        ),
        pytest.param(
            {"beam_threshold": float("inf")},
            mw.InvalidArgumentError,
            "beam_threshold must be a finite value in 0..=1 (got inf)",
            id="beam_threshold=inf",
        ),
        pytest.param(
            {"beam_threshold": 2},
            mw.InvalidArgumentError,
            "beam_threshold must be a finite value in 0..=1 (got 2)",
            id="beam_threshold=2",
        ),
        pytest.param(
            {"beam_threshold": True},
            TypeError,
            "beam_threshold must be a number, not bool",
            id="beam_threshold=True",
        ),
        pytest.param(
            {"beam_threshold": "0.5"},
            TypeError,
            "beam_threshold must be a number, not str",
            id="beam_threshold='0.5'",
        ),
        pytest.param(
            {"ruby_separation": 1},
            TypeError,
            "ruby_separation must be a bool, not int",
            id="ruby_separation=1",
        ),
        pytest.param(
            {"mode": 1}, TypeError, "mode must be a str, not int", id="mode=1"
        ),
        pytest.param(
            {"charset": None},
            TypeError,
            "charset must not be None (omit it to use the default)",
            id="charset=None",
        ),
        pytest.param(
            {"allowed_chars": 1},
            TypeError,
            "allowed_chars must be a str, not int",
            id="allowed_chars=1",
        ),
        pytest.param(
            {"mode": "fast"},
            mw.InvalidArgumentError,
            'unknown mode "fast" (expected auto or accurate)',
            id="mode='fast'",
        ),
    ],
)
def test_recognize_checks_its_arguments(
    engine: mw.OcrEngine,
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    """Arguments of recognize follow the rules of every other argument."""
    with pytest.raises(error, match=exactly(message)):
        engine.recognize(BLANK, **kwargs)  # type: ignore[arg-type]


def test_the_image_and_the_model_are_checked(engine: mw.OcrEngine) -> None:
    """The image must be a miwake.Image and the model a path."""
    with pytest.raises(
        TypeError,
        match=exactly(
            "image must be a miwake.Image (wrap arrays with miwake.Image.from_buffer), "
            "not numpy.ndarray"
        ),
    ):
        engine.recognize(np.full((8, 16), 255, np.uint8))  # type: ignore[arg-type]
    with pytest.raises(
        TypeError, match=exactly("model must be a str or os.PathLike, not int")
    ):
        mw.OcrEngine(1)  # type: ignore[arg-type]


def test_recognize_takes_numbers_of_any_kind(engine: mw.OcrEngine) -> None:
    """Integers and floats of NumPy work as the built-in ones."""
    expected = engine.recognize(BLANK).full_text
    result = engine.recognize(
        BLANK,
        mode="accurate",
        ruby_separation=np.True_,
        beam_width=np.int64(3),
        beam_threshold=np.float32(0.25),
        allowed_chars=None,
    )
    assert result.full_text == expected
    assert engine.recognize(BLANK, beam_width=0, beam_threshold=1).full_text == expected
    assert engine.recognize(BLANK, beam_width=100).full_text == expected
    with pytest.raises(mw.InvalidArgumentError, match="beam_width"):
        engine.recognize(BLANK, beam_width=101)
    with pytest.raises(mw.InvalidArgumentError, match="beam_width"):
        engine.recognize_lines(BLANK, [], beam_width=101)
    with pytest.raises(mw.InvalidArgumentError, match="beam_width"):
        engine.recognize_line(BLANK, beam_width=100_000)


def seen(result: mw.OcrResult) -> list[tuple[object, ...]]:
    """List what a result holds for each line.

    Args:
        result: A recognition result.

    Returns:
        The text, rectangle, direction, confidence and ruby rectangles of each line.

    """
    return [
        (line.text, line.bbox, line.direction, line.confidence, line.ruby)
        for line in result.lines
    ]


def test_roi_detects_only_inside_the_crop() -> None:
    """A small crop uses classic detection even on a page read by the model."""
    engine = mw.OcrEngine(MODEL, detector=DETECTOR, detector_scale=1.5)
    image = block_page(6, 200)
    roi = mw.Rect(5, 21, 180, 40)
    cropped = engine.recognize(image.crop(*roi))
    page = engine.recognize(image, roi=roi)
    assert (page.width, page.height) == (image.width, image.height)
    assert (page.detection, page.detector_scale) == ("classic", None)
    assert len(page.lines) == 2
    for line, local in zip(page.lines, cropped.lines, strict=True):
        x, y, w, h = local.bbox
        assert line.bbox == mw.Rect(x + roi.x, y + roi.y, w, h)
        assert (line.text, line.confidence) == (local.text, local.confidence)

    whole = engine.recognize(image)
    for area in (None, (0, 0, image.width, image.height)):
        page = engine.recognize(image, roi=area)
        assert (page.detection, page.detector_scale) == ("learned", 1.5)
        assert seen(page) == seen(whole)


def test_roi_translates_ruby_and_vertical_lines(engine: mw.OcrEngine) -> None:
    """Clip at the right and bottom edges and offset every box exactly once."""
    pixels = np.full((120, 240), 255, np.uint8)
    pixels[30:36, 90:122] = 0
    for x in range(65, 185, 25):
        pixels[40:58, x : x + 17] = 0
    image = mw.Image.from_buffer(pixels)
    page = engine.recognize(image, roi=(40, 20, 2**32 - 1, 200), ruby_separation=True)
    [line] = page.lines
    assert line.ruby == [mw.Rect(90, 30, 32, 6)]
    # Leave only the body before transposing. Vertical ruby goes on the right.
    pixels[30:36, 90:122] = 255
    column = mw.Image.from_buffer(pixels.T.copy())
    [local] = engine.recognize(column.crop(20, 40, 100, 200)).lines
    [line] = engine.recognize(column, roi=(20, 40, 100, 200)).lines
    assert line.direction == "vertical"
    x, y, w, h = local.bbox
    assert line.bbox == mw.Rect(x + 20, y + 40, w, h)


def test_blank_and_invalid_roi(engine: mw.OcrEngine) -> None:
    """An empty intersection is invalid, a blank one still gives a page."""
    page = engine.recognize(BLANK, roi=(2, 3, 16, 8))
    assert (page.width, page.height, page.lines) == (16, 8, [])
    for roi in ((0, 0, 0, 1), (0, 0, 1, 0), (16, 0, 1, 1), (-1, 0, 2, 2)):
        with pytest.raises(mw.InvalidArgumentError, match="roi"):
            engine.recognize(BLANK, roi=roi)


def test_japanese_is_the_default_for_all_ocr_methods(engine: mw.OcrEngine) -> None:
    """The public signatures and default decoding select Japanese."""
    for method in (engine.recognize, engine.recognize_lines, engine.recognize_line):
        assert inspect.signature(method).parameters["charset"].default == "ja"
    image = block_page(6, 200)
    assert seen(engine.recognize(image)) == seen(engine.recognize(image, charset="ja"))


@pytest.mark.parametrize("charset", ["ja", "full", "jis"])
def test_charset_applies_to_pages_regions_and_lines(
    engine: mw.OcrEngine, charset: str
) -> None:
    """All recognition entry points accept the same character sets."""
    image = block_page(1, 200)
    page = engine.recognize(image, charset=charset)
    [line] = page.lines
    region = mw.LineRegion(line.bbox, direction=line.direction)
    assert seen(engine.recognize_lines(image, [region], charset=charset)) == seen(page)
    crop = image.crop(*line.bbox)
    single = engine.recognize_line(crop, direction=line.direction, charset=charset)
    assert (single.text, single.confidence) == (line.text, line.confidence)


def test_given_regions_are_read_like_the_detected_lines(engine: mw.OcrEngine) -> None:
    """The rectangles of the lines of a page read the same lines without detection."""
    image = block_page(6, 200)
    page = engine.recognize(image)
    assert (page.detection, len(page.lines)) == ("classic", 6)
    regions = [
        mw.LineRegion(line.bbox, direction=line.direction) for line in page.lines
    ]
    given = engine.recognize_lines(image, regions)
    assert (given.width, given.height) == (page.width, page.height)
    assert (given.detection, given.detector_scale) == ("given", None)
    assert seen(given) == seen(page)
    assert given.full_text == page.full_text
    # the lines come in the order of the regions, not of the page
    backwards = engine.recognize_lines(
        image, tuple(reversed(regions)), mode="accurate", charset="jis"
    )
    assert [line.bbox for line in backwards.lines] == [
        region.rect for region in reversed(regions)
    ]
    # a region that reads nothing still has its line
    empty = engine.recognize_lines(image, regions, allowed_chars="123")
    assert [line.text for line in empty.lines] == [""] * 6
    assert empty.full_text == "\n" * 5
    assert [line.bbox for line in empty.lines] == [region.rect for region in regions]
    # no regions, no lines
    none = engine.recognize_lines(image, [])
    assert (none.detection, none.lines, none.full_text) == ("given", [], "")


def test_a_whole_image_is_read_as_one_line(engine: mw.OcrEngine) -> None:
    """A crop of one line is read without detecting lines in it again."""
    image = block_page(6, 200)
    page = engine.recognize(image)
    line = page.lines[3]
    crop = image.crop(*line.bbox)
    alone = engine.recognize_line(crop)
    assert isinstance(alone, mw.TextLine)
    assert (alone.text, alone.confidence) == (line.text, line.confidence)
    assert (alone.bbox, alone.direction, alone.ruby) == (
        mw.Rect(0, 0, crop.width, crop.height),
        "horizontal",
        [],
    )
    # the same as one region that covers the image
    whole = mw.LineRegion((0, 0, image.width, image.height), direction="vertical")
    column = engine.recognize_line(image, direction="vertical", mode="accurate")
    assert (column.bbox, column.direction) == (whole.rect, "vertical")
    [expected] = engine.recognize_lines(image, [whole], mode="accurate").lines
    assert (column.text, column.confidence) == (expected.text, expected.confidence)
    # a blank image is still one line
    blank = engine.recognize_line(BLANK, allowed_chars="123")
    assert (blank.text, blank.bbox) == ("", mw.Rect(0, 0, 16, 8))


def test_a_line_region_is_a_rectangle_and_a_direction() -> None:
    """LineRegion is an immutable value that compares, hashes and pickles."""
    region = mw.LineRegion(mw.Rect(1, 2, 30, 4))
    assert (region.rect, region.direction) == (mw.Rect(1, 2, 30, 4), "horizontal")
    column = mw.LineRegion((1, 2, 30, 4), direction="vertical")
    assert (column.rect, column.direction) == (region.rect, "vertical")
    assert (
        repr(column)
        == "LineRegion(Rect(x=1, y=2, width=30, height=4), direction='vertical')"
    )
    assert region == mw.LineRegion([1, 2, 30, 4], direction="horizontal")
    assert region != column
    assert region != mw.LineRegion((1, 2, 30, 5))
    assert {region, column, mw.LineRegion((1, 2, 30, 4))} == {region, column}
    for value in (region, column):
        assert pickle.loads(pickle.dumps(value)) == value
        assert copy.deepcopy(value) == value
    with pytest.raises(AttributeError):
        region.direction = "vertical"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        pytest.param(
            (1,),
            {},
            TypeError,
            "rect must be a miwake.Rect or an (x, y, width, height) tuple, not int",
            id="rect=1",
        ),
        pytest.param(
            ((1, 2, 3),),
            {},
            mw.InvalidArgumentError,
            "rect must have 4 values (x, y, width, height), got 3",
            id="three values",
        ),
        pytest.param(
            ((1, 2, 3, 4),),
            {"direction": "up"},
            mw.InvalidArgumentError,
            'unknown direction "up" (expected horizontal or vertical)',
            id="direction='up'",
        ),
        pytest.param(
            ((1, 2, 3, 4),),
            {"direction": 1},
            TypeError,
            "direction must be a str, not int",
            id="direction=1",
        ),
        pytest.param(
            ((1, 2, 3, 4),),
            {"direction": None},
            TypeError,
            "direction must not be None (omit it to use the default)",
            id="direction=None",
        ),
    ],
)
def test_a_line_region_checks_its_arguments(
    args: tuple[object, ...],
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    """The rectangle and the direction follow the rules of every other argument."""
    with pytest.raises(error, match=exactly(message)):
        mw.LineRegion(*args, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("regions", "error", "message"),
    [
        pytest.param(
            mw.LineRegion((0, 0, 16, 8)),
            TypeError,
            "regions must be a sequence of miwake.LineRegion, not miwake.LineRegion",
            id="one region",
        ),
        pytest.param(
            [mw.LineRegion((0, 0, 16, 8)), mw.Rect(0, 0, 16, 8)],
            TypeError,
            "regions[1] must be a miwake.LineRegion, not miwake.Rect",
            id="a rectangle",
        ),
        pytest.param(
            [mw.LineRegion((0, 0, 16, 8)), mw.LineRegion((3, 2, 0, 5))],
            mw.InvalidArgumentError,
            "regions[1] is empty (0x5 at 3, 2)",
            id="an empty rectangle",
        ),
        pytest.param(
            [mw.LineRegion((10, 0, 7, 8))],
            mw.InvalidArgumentError,
            "regions[0] (7x8 at 10, 0) is outside the 16x8 image",
            id="outside the image",
        ),
    ],
)
def test_recognize_lines_checks_its_regions(
    engine: mw.OcrEngine,
    regions: object,
    error: type[Exception],
    message: str,
) -> None:
    """Regions must be LineRegion values inside the image."""
    with pytest.raises(error, match=exactly(message)):
        engine.recognize_lines(BLANK, regions)  # type: ignore[arg-type]


def test_reading_regions_takes_the_settings_of_recognize(engine: mw.OcrEngine) -> None:
    """The settings are checked as in recognize. Ruby separation is not offered."""
    whole = [mw.LineRegion((0, 0, 16, 8))]
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly('unknown mode "fast" (expected auto or accurate)'),
    ):
        engine.recognize_lines(BLANK, whole, mode="fast")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=exactly("beam_width must be an int, not bool")):
        engine.recognize_line(BLANK, beam_width=True)
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly('unknown direction "up" (expected horizontal or vertical)'),
    ):
        engine.recognize_line(BLANK, direction="up")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ruby_separation"):
        engine.recognize_lines(BLANK, whole, ruby_separation=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="ruby_separation"):
        engine.recognize_line(BLANK, ruby_separation=True)  # type: ignore[call-arg]
    result = engine.recognize_lines(
        BLANK,
        whole,
        beam_width=np.int64(3),
        beam_threshold=np.float32(0.25),
        allowed_chars=None,
    )
    assert len(result.lines) == 1


def test_ctrl_c_interrupts_reading_regions(
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """KeyboardInterrupt stops the reading of given regions on the main thread."""
    engine = mw.OcrEngine(MODEL)
    # Keep the tiny model busy past the first signal poll in release builds.
    rows = 400
    image = block_page(rows, 4000)
    regions = [mw.LineRegion((0, 10 + row * 18, 4000, 8)) for row in range(rows)]
    ctrl_c(lambda: engine.recognize_lines(image, regions, mode="accurate"))
    assert engine.recognize_lines(image, regions[:1]).lines


def test_ctrl_c_interrupts_recognition(
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """KeyboardInterrupt stops recognition on the main thread."""
    engine = mw.OcrEngine(MODEL)
    image = block_page(400, 4000)
    ctrl_c(lambda: engine.recognize(image, mode="accurate"))
    assert engine.recognize(block_page(1, 100)).lines


def test_ctrl_c_interrupts_recognition_that_waits_for_the_pool(
    busy_pool: Callable[[mw.Image, mw.Image, float], AbstractContextManager[None]],
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """KeyboardInterrupt also works while other threads keep the pool busy."""
    engine = mw.OcrEngine(MODEL)
    noise = np.random.default_rng(7).integers(0, 255, (3000, 3000), dtype=np.uint8)
    image = mw.Image.from_buffer(noise)
    template = image.crop(5, 5, 200, 200)
    with busy_pool(image, template, 3.0):
        page = block_page(400, 4000)
        ctrl_c(lambda: engine.recognize(page, mode="accurate"))


def test_ctrl_c_leaves_recognition_in_other_threads_alone(
    ctrl_c_in_thread: Callable[[Callable[[], object]], object],
) -> None:
    """Ctrl-C does not stop recognition in another thread."""
    engine = mw.OcrEngine(MODEL)
    image = block_page(20, 1000)
    expected = engine.recognize(image)
    assert expected.lines  # the page has lines to read
    result = ctrl_c_in_thread(lambda: engine.recognize(image))
    assert isinstance(result, mw.OcrResult)
    assert [(line.text, line.bbox) for line in result.lines] == [
        (line.text, line.bbox) for line in expected.lines
    ]
