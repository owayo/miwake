"""Recognition through the Python extension."""

from pathlib import Path

import miwake as mw
import pytest

MODEL = Path(__file__).resolve().parents[3] / "crates/miwake-ocr/tests/data/tiny.mwk"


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
