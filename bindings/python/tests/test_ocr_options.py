"""OCR model selection and line margins."""

import os
from pathlib import Path

import miwake as mw
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "crates/miwake-nn/tests/data/tiny.mwk"
DETECTOR = ROOT / "crates/miwake-nn/tests/data/tiny-det.mwk"


def test_model_dir_selects_its_own_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit directory takes precedence and leaves the environment alone."""
    default = str(tmp_path / "other")
    monkeypatch.setenv("MIWAKE_MODEL_DIR", default)
    recognition = tmp_path / "miwake-ocr-ja.mwk"
    detector = tmp_path / "miwake-det-db-small.mwk"
    recognition.write_bytes(MODEL.read_bytes())
    detector.write_bytes(DETECTOR.read_bytes())
    assert mw.OcrEngine(model_dir=tmp_path).detector_path is None

    released_set = ROOT / ".github/model-inputs/OCR-DEFAULT-SET.txt"
    (tmp_path / "miwake-ocr-default.txt").write_bytes(released_set.read_bytes())
    engine = mw.OcrEngine(model_dir=str(tmp_path), detector_scale=1.5)
    assert engine.model_path == str(recognition)
    assert engine.detector_path == str(detector)
    assert engine.detector_scale == 1.5
    assert mw.OcrEngine(model_dir=tmp_path, detector=False).detector_path is None
    assert os.environ["MIWAKE_MODEL_DIR"] == default


def test_model_file_and_directory_are_distinct(tmp_path: Path) -> None:
    """A directory passed as a model file points to the correct keyword."""
    with pytest.raises(mw.InvalidArgumentError, match="model_dir"):
        mw.OcrEngine(tmp_path)
    with pytest.raises(mw.InvalidArgumentError, match="model.*model_dir"):
        mw.OcrEngine(MODEL, model_dir=tmp_path)
    with pytest.raises(TypeError, match="model_dir must be a str or os.PathLike"):
        mw.OcrEngine(model_dir=1)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError, match="miwake-ocr-ja.mwk"):
        mw.OcrEngine(model_dir=tmp_path)


def test_trim_line_margins_only_affects_given_horizontal_lines() -> None:
    """Trim the input of horizontal lines while keeping the original boxes."""
    pixels = np.full((24, 64), 255, np.uint8)
    pixels[5:19, 3::8] = 0
    image = mw.Image.from_buffer(pixels)
    original = mw.OcrEngine(MODEL)
    trimmed = mw.OcrEngine(MODEL, trim_line_margins=True)
    expected = original.recognize_line(image.crop(0, 2, 64, 20))
    whole = mw.LineRegion((0, 0, 64, 24))
    line = trimmed.recognize_line(image)
    region = trimmed.recognize_lines(image, [whole]).lines[0]
    for result in (line, region):
        assert result.bbox == whole.rect
        assert (result.text, result.confidence) == (expected.text, expected.confidence)
    vertical = original.recognize_line(image, direction="vertical")
    column = trimmed.recognize_line(image, direction="vertical")
    assert (column.text, column.confidence) == (vertical.text, vertical.confidence)
    assert trimmed.recognize(image).full_text == original.recognize(image).full_text


@pytest.mark.parametrize("invalid", [1, None, "yes"])
def test_trim_line_margins_requires_a_bool(invalid: object) -> None:
    """Only a boolean enables or disables trimming."""
    with pytest.raises(TypeError, match="trim_line_margins"):
        mw.OcrEngine(MODEL, trim_line_margins=invalid)  # type: ignore[arg-type]
