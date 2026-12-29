"""Run the shared conformance cases (conformance/ at the root) with the Python binding.

The Rust facade runs the same cases (crates/miwake/tests/conformance.rs) and wrote the
expected results, so passing here means the binding gives the same pixels, matches and
errors as Rust. Pipelines run three ways (Pipeline.from_json, the Pipeline builder and
the Image methods) and all of them must give the expected result.
"""

from __future__ import annotations

import json
import math
import sys
import zlib
from array import array
from collections.abc import Callable
from pathlib import Path
from typing import Any

import miwake as mw
import pytest

CONFORMANCE = Path(__file__).resolve().parents[3] / "conformance"
IMAGES = CONFORMANCE / "images"
CASES: list[dict[str, Any]] = json.loads(
    (CONFORMANCE / "cases.json").read_text(encoding="utf-8")
)["cases"]
EXPECTED: dict[str, Any] = json.loads(
    (CONFORMANCE / "expected.json").read_text(encoding="utf-8")
)["results"]

#: Relative tolerance of numbers with a fraction (conformance/README.md).
TOLERANCE = 1e-6

#: Error kinds of expected.json and the exception classes that raise them.
KINDS: dict[type[Exception], str] = {
    mw.InvalidArgumentError: "invalid_argument",
    mw.UnsupportedFormatError: "unsupported_format",
    mw.DecodeError: "decode",
    mw.EncodeError: "encode",
    mw.LimitExceededError: "limit_exceeded",
    mw.IoError: "io",
    mw.TimeLimitError: "time_limit",
    mw.CancelledError: "cancelled",
    mw.InternalError: "internal",
}

Way = Callable[[mw.Image, dict[str, Any]], mw.Image]


def kind(error: Exception) -> str:
    """Name the kind of a miwake error.

    Args:
        error: An instance of a subclass of miwake.Error.

    Returns:
        The kind as written in expected.json.

    """
    for cls in type(error).__mro__:
        if cls in KINDS:
            return KINDS[cls]
    pytest.fail(f"{type(error).__qualname__} is not one of the error kinds")


def arguments(params: dict[str, Any]) -> dict[str, Any]:
    """Turn the keys of an operation into keyword arguments.

    Args:
        params: An operation of a pipeline in JSON, with "op".

    Returns:
        The other keys; rectangle objects become miwake.Rect.

    """
    return {
        key: mw.Rect(**value) if isinstance(value, dict) else value
        for key, value in params.items()
        if key != "op"
    }


def build(pipeline: dict[str, Any]) -> mw.Pipeline:
    """Build a pipeline with the methods of Pipeline.

    Args:
        pipeline: Pipeline version 1 as JSON data.

    Returns:
        The pipeline with the operations in order.

    """
    built = mw.Pipeline()
    for op in pipeline["ops"]:
        built = getattr(built, op["op"])(**arguments(op))
    return built


def by_json(image: mw.Image, pipeline: dict[str, Any]) -> mw.Image:
    """Run a pipeline read with Pipeline.from_json.

    Args:
        image: Input.
        pipeline: Pipeline version 1 as JSON data.

    Returns:
        The output image.

    """
    return mw.Pipeline.from_json(json.dumps(pipeline)).run(image)


def by_builder(image: mw.Image, pipeline: dict[str, Any]) -> mw.Image:
    """Run a pipeline built with the methods of Pipeline.

    Args:
        image: Input.
        pipeline: Pipeline version 1 as JSON data.

    Returns:
        The output image.

    """
    return build(pipeline).run(image)


def by_methods(image: mw.Image, pipeline: dict[str, Any]) -> mw.Image:
    """Run the operations of a pipeline as Image methods.

    Args:
        image: Input.
        pipeline: Pipeline version 1 as JSON data.

    Returns:
        The output image.

    """
    for op in pipeline["ops"]:
        image = getattr(image, op["op"])(**arguments(op))
    return image


WAYS: dict[str, Way] = {"json": by_json, "builder": by_builder, "methods": by_methods}


def describe(image: mw.Image) -> dict[str, Any]:
    """Describe an image as expected.json does.

    Args:
        image: The image.

    Returns:
        Size and format, with the CRC-32 of the pixels (u8, u16) or the values (f32).

    """
    out: dict[str, Any] = {
        "width": image.width,
        "height": image.height,
        "layout": image.layout,
        "sample_type": image.sample_type,
        "premultiplied": image.premultiplied,
    }
    data = image.to_bytes()
    if image.sample_type == "f32":
        values = memoryview(data).cast("f").tolist()
        out["values"] = [v if math.isfinite(v) else None for v in values]
        return out
    if image.sample_type == "u16" and sys.byteorder == "big":
        samples = array("H", data)
        samples.byteswap()
        data = samples.tobytes()
    out["crc32"] = f"{zlib.crc32(data):08x}"
    return out


def match_result(m: mw.Match | None) -> dict[str, Any] | None:
    """Describe a match as expected.json does.

    Args:
        m: A match, or None.

    Returns:
        Position, size, score and template index, or None.

    """
    if m is None:
        return None
    return {
        "x": m.x,
        "y": m.y,
        "width": m.width,
        "height": m.height,
        "score": m.score,
        "index": m.index,
    }


def load(ref: dict[str, Any], way: Way) -> mw.Image:
    """Read an image reference: a file in images/ and an optional pipeline.

    Args:
        ref: {"image": file, "pipeline": ...}.
        way: How to run the pipeline.

    Returns:
        The image.

    """
    image = mw.open(IMAGES / ref["image"])
    if "pipeline" in ref:
        image = way(image, ref["pipeline"])
    return image


def keyword(key: str, value: Any, way: Way) -> Any:
    """Turn one parameter of a call into a keyword argument.

    Args:
        key: Parameter name.
        value: Its JSON value.
        way: How to run the pipelines of image references.

    Returns:
        A Rect for a non-null roi, an Image for image references, otherwise the value.

    """
    if key == "roi" and value is not None:
        return mw.Rect(**value)
    if isinstance(value, dict):
        return load(value, way)
    return value


def call_image(image: mw.Image, call: dict[str, Any], way: Way) -> dict[str, Any]:
    """Call an operation that pipelines cannot hold.

    Args:
        image: Input.
        call: The call of the case.
        way: How to run the pipelines of image references.

    Returns:
        The result in the form of expected.json.

    """
    op = call["op"]
    kwargs = {k: keyword(k, v, way) for k, v in call.items() if k != "op"}
    if op == "find":
        m = image.find(kwargs.pop("template"), **kwargs)
        if m is not None:
            assert (m.template, m.index) == (0, 0)
        return {"match": match_result(m)}
    if op == "find_all":
        found = image.find_all(kwargs.pop("template"), **kwargs)
        return {"matches": [match_result(m) for m in found]}
    if op == "score_map":
        return {"image": describe(image.score_map(kwargs.pop("template"), **kwargs))}
    if op == "trim":
        trimmed, rect = image.trim(**kwargs)
        return {
            "trim": {
                "image": describe(trimmed),
                "rect": dict(zip(("x", "y", "width", "height"), rect, strict=True)),
            }
        }
    if op == "split":
        return {"images": [describe(plane) for plane in image.split(**kwargs)]}
    if op == "histogram":
        histogram = image.histogram(**kwargs)
        return {"histogram": {"bins": histogram.bins, "counts": histogram.counts}}
    assert op == "stats", f"unknown call {op!r}"
    return {
        "stats": [
            {
                "min": s.min,
                "max": s.max,
                "mean": s.mean,
                "stddev": s.stddev,
                "median": s.median,
            }
            for s in image.stats(**kwargs)
        ]
    }


def call_matcher(
    image: mw.Image,
    spec: dict[str, Any],
    call: dict[str, Any],
    way: Way,
    *,
    as_array: bool = False,
) -> dict[str, Any]:
    """Call find or find_all of a Matcher.

    Args:
        image: Image to search.
        spec: The matcher of the case.
        call: The call of the case.
        way: How to run the pipelines of image references.
        as_array: Give the image as a NumPy array (with its layout), borrowed.

    Returns:
        The result in the form of expected.json.

    """
    templates = []
    names = []
    for t in spec["templates"]:
        options = {k: keyword(k, t[k], way) for k in ("name", "mask") if k in t}
        templates.append(mw.Template(load(t, way), **options))
        names.append(t.get("name"))
    matcher = mw.Matcher(
        templates, **{k: v for k, v in spec.items() if k != "templates"}
    )
    kwargs = {k: keyword(k, v, way) for k, v in call.items() if k != "op"}
    target: Any = image
    if as_array:
        import numpy as np

        target = np.array(image)
        kwargs["layout"] = image.layout
    found = getattr(matcher, call["op"])(target, **kwargs)
    if call["op"] == "find":
        found = [] if found is None else [found]
    for m in found:
        name = names[m.index]
        assert m.template == (m.index if name is None else name)
    results = [match_result(m) for m in found]
    if call["op"] == "find":
        return {"match": results[0] if results else None}
    return {"matches": results}


def outcome(
    case: dict[str, Any], way: Way, *, as_array: bool = False
) -> dict[str, Any]:
    """Run a case.

    Args:
        case: The case.
        way: How to run its pipelines.
        as_array: Give the image to a Matcher as a NumPy array.

    Returns:
        The result in the form of expected.json, or {"error": kind}.

    """
    ref = {"image": case["input"]}
    if "pipeline" in case:
        ref["pipeline"] = case["pipeline"]
    try:
        image = load(ref, way)
        if "call" not in case:
            return {"image": describe(image)}
        if "matcher" in case:
            matcher, call = case["matcher"], case["call"]
            return call_matcher(image, matcher, call, way, as_array=as_array)
        return call_image(image, case["call"], way)
    except mw.Error as e:
        return {"error": kind(e)}


def same(expected: Any, actual: Any) -> bool:
    """Compare a result with the expected one (conformance/README.md).

    Args:
        expected: Value from expected.json.
        actual: Value computed here.

    Returns:
        Whether they agree: integers, strings, booleans and null exactly, numbers with a
        fraction within the tolerance, lists in order and objects key by key.

    """
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, float) or isinstance(actual, float):
        if not isinstance(expected, int | float) or not isinstance(actual, int | float):
            return False
        return abs(expected - actual) <= TOLERANCE * max(1.0, abs(expected))
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(same(e, a) for e, a in zip(expected, actual, strict=True))
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and expected.keys() == actual.keys()
            and all(same(expected[k], actual[k]) for k in expected)
        )
    return type(expected) is type(actual) and expected == actual


def has_pipeline(case: dict[str, Any]) -> bool:
    """Whether running the case runs a pipeline (of the input or of an image reference).

    Args:
        case: The case.

    Returns:
        True when the case holds a pipeline anywhere.

    """
    return '"pipeline"' in json.dumps(case)


PARAMS = [
    pytest.param(case, way, id=f"{case['name']}[{way}]")
    for case in CASES
    for way in (WAYS if has_pipeline(case) else ["methods"])
]


@pytest.mark.parametrize(("case", "way"), PARAMS)
def test_case(case: dict[str, Any], way: str) -> None:
    """Every case gives the expected result, whichever way its pipelines run."""
    expected = EXPECTED[case["name"]]
    actual = outcome(case, WAYS[way])
    assert same(expected, actual), f"\nexpected {expected}\nactual   {actual}"


@pytest.mark.parametrize(
    "case", [pytest.param(c, id=c["name"]) for c in CASES if "matcher" in c]
)
def test_matcher_case_with_an_array(case: dict[str, Any]) -> None:
    """Matcher cases give the same result when the image is a borrowed NumPy array."""
    pytest.importorskip("numpy")
    expected = EXPECTED[case["name"]]
    actual = outcome(case, by_methods, as_array=True)
    assert same(expected, actual), f"\nexpected {expected}\nactual   {actual}"


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, id=c["name"]) for c in CASES if "pipeline" in c],
)
def test_builder_and_json_make_equal_pipelines(case: dict[str, Any]) -> None:
    """A pipeline built with methods equals the one read from JSON."""
    pipeline = case["pipeline"]
    try:
        from_json = mw.Pipeline.from_json(json.dumps(pipeline))
    except mw.Error:
        return
    built = build(pipeline)
    assert built == from_json
    assert built.to_json() == from_json.to_json()
    assert mw.Pipeline.from_json(built.to_json()) == built
    assert built.ops == [op["op"] for op in pipeline["ops"]]


def test_every_case_has_one_expected_result() -> None:
    """expected.json has a result for every case, and nothing else."""
    names = [case["name"] for case in CASES]
    assert len(names) == len(set(names)), "two cases have the same name"
    assert set(names) == set(EXPECTED)
