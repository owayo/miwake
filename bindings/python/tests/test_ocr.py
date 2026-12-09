"""Recognition through the Python extension."""

import re
from collections.abc import Callable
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
#: The largest beam_width (usize on 64-bit platforms).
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
        The directory with the recognition model, the detector model and the default set.

    """
    (tmp_path / "miwake-ocr-ja-current.mwk").write_bytes(MODEL.read_bytes())
    (tmp_path / "miwake-det-db-small.mwk").write_bytes(DETECTOR.read_bytes())
    (tmp_path / "miwake-ocr-default.txt").write_bytes(RELEASED_SET.read_bytes())
    monkeypatch.setenv("MIWAKE_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_the_default_set_selects_the_detector(installed: Path) -> None:
    """With no arguments the engine follows the set of the model directory."""
    recognition = str(installed / "miwake-ocr-ja-current.mwk")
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


def test_ctrl_c_interrupts_recognition(
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """KeyboardInterrupt stops recognition on the main thread."""
    engine = mw.OcrEngine(MODEL)
    # seconds of work in accurate mode, so the interrupt surely comes during it
    image = block_page(100, 4000)
    ctrl_c(lambda: engine.recognize(image, mode="accurate"))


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
