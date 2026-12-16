"""Pipeline: building, JSON, running and its JSON Schema."""

from __future__ import annotations

import json

import miwake as mw
import pytest


def test_build_run_and_save_as_json(rgb: mw.Image) -> None:
    """A pipeline gives what the Image methods give and survives JSON."""
    p = mw.Pipeline().crop(x=4, y=4, width=40, height=30).gray().resize(width=20)
    assert p.ops == ["crop", "gray", "resize"]
    assert len(p) == 3
    expected = rgb.crop(x=4, y=4, width=40, height=30).gray().resize(width=20)
    assert p.run(rgb).same_pixels(expected)
    text = p.to_json()
    data = json.loads(text)
    assert data["version"] == 1
    # Parameters that are None are left out, as the JSON of the other languages does.
    assert data["ops"][2] == {
        "op": "resize",
        "width": 20,
        "fit": "stretch",
        "filter": "lanczos3",
        "linear": False,
    }
    assert mw.Pipeline.from_json(text) == p
    assert "\n" in p.to_json(pretty=True)


def test_draw_circle_uses_the_match_center(rgb: mw.Image) -> None:
    """Draw inward from radius 12 and keep the input and the center unchanged."""
    template = rgb.crop(16, 12, 16, 16)
    hit = rgb.find(template, threshold=1.0)
    assert hit is not None
    center = hit.center_pixel
    red = (1.0, 0.0, 0.0)
    before = rgb.copy()
    marked = rgb.draw_circle(center, 12, red, thickness=3)
    assert rgb.same_pixels(before)
    x, y = center
    for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        for d in (0, 9, 10, 11, 12, 13):
            point = (x + dx * d, y + dy * d)
            expected = "#FF0000" if 10 <= d <= 12 else rgb.color_at(*point)
            assert marked.color_at(*point) == expected
    pipeline = mw.Pipeline().draw_circle(center, 12, red, thickness=3)
    assert mw.Pipeline.from_json(pipeline.to_json()).run(rgb).same_pixels(marked)


def test_draw_circle_clips_and_validates(rgb: mw.Image) -> None:
    """The top-left quarter stays in place on a cropped view."""
    view = rgb.crop(4, 3, 8, 7)
    marked = view.draw_circle((0, 0), 5, [1.0])
    assert marked.color_at(0, 0) == view.color_at(0, 0)
    assert marked.color_at(3, 4) == marked.color_at(5, 0) == "#FFFFFF"
    assert view.draw_circle((0, 0), 5, [1.0], thickness=5).color_at(0, 0) == "#FFFFFF"
    for center in [(-1, 0), (0,), (0, 1, 2), (0, 2**64)]:
        with pytest.raises(mw.InvalidArgumentError, match="center"):
            view.draw_circle(center, 1, [1.0])
    with pytest.raises(TypeError, match="center"):
        view.draw_circle((True, 0), 1, [1.0])
    with pytest.raises(mw.InvalidArgumentError, match="radius"):
        view.draw_circle((0, 0), 0, [1.0])
    with pytest.raises(mw.InvalidArgumentError, match="thickness"):
        view.draw_circle((0, 0), 1, [1.0], thickness=0)


def test_pipelines_are_immutable() -> None:
    """Each method returns a new pipeline."""
    empty = mw.Pipeline()
    gray = empty.gray()
    assert len(empty) == 0
    assert len(gray) == 1
    assert gray != empty


def test_values_are_checked_when_running(rgb: mw.Image) -> None:
    """Names and types are checked when adding; values when the pipeline runs."""
    with pytest.raises(TypeError):
        mw.Pipeline().gamma("2")  # type: ignore[arg-type]
    with pytest.raises(mw.InvalidArgumentError, match="filter"):
        mw.Pipeline().resize(width=3, filter="sinc")  # type: ignore[arg-type]
    with pytest.raises(mw.InvalidArgumentError, match="needs a width"):
        mw.Pipeline().resize()
    p = mw.Pipeline().gray().posterize(1)
    with pytest.raises(mw.InvalidArgumentError, match=r"ops\[1\]\.posterize"):
        p.run(rgb)


def test_json_errors() -> None:
    """Unknown versions, operations and keys are errors."""
    with pytest.raises(mw.UnsupportedFormatError, match="version 2"):
        mw.Pipeline.from_json('{"version": 2, "ops": []}')
    for text in (
        '{"version": 1, "ops": [{"op": "blur"}]}',
        '{"version": 1, "ops": [{"op": "gray", "weight": "bt709"}]}',
        "not json",
    ):
        with pytest.raises(mw.InvalidArgumentError):
            mw.Pipeline.from_json(text)
    with pytest.raises(TypeError):
        mw.Pipeline.from_json(b'{"version": 1, "ops": []}')  # type: ignore[arg-type]


def test_json_schema() -> None:
    """The JSON Schema of version 1 is a class attribute and lists every operation."""
    schema = json.loads(mw.Pipeline.JSON_SCHEMA_V1)
    assert schema["$schema"].startswith("https://json-schema.org/")
    text = json.dumps(schema)
    for op in ("crop", "resize", "levels", "draw_rect", "draw_circle"):
        assert f'"{op}"' in text
    center = schema["$defs"]["op_draw_circle"]["properties"]["center"]
    assert center["minItems"] == center["maxItems"] == 2
    assert center["items"]["maximum"] == 2**64 - 1
    assert '"find"' not in text
