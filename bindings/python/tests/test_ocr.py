"""Recognition through the Python extension."""

from collections.abc import Callable
from pathlib import Path

import miwake as mw
import numpy as np
import pytest

MODEL = Path(__file__).resolve().parents[3] / "crates/miwake-nn/tests/data/tiny.mwk"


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
