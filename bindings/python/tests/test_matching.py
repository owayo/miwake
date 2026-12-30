"""Template matching: Image.find, Template, Matcher and interrupting a search."""

from __future__ import annotations

import _thread
import pickle
import re
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from functools import partial
from pathlib import Path

import miwake as mw
import numpy as np
import pytest

IMAGES = Path(__file__).resolve().parents[3] / "conformance" / "images"

#: Searches of a gray uint8 array for a gray uint8 template with ssd and no threshold,
#: through the generated Image methods and through Matcher. Each returns a value that
#: compares equal for equal results.
SEARCHES: dict[str, Callable[[np.ndarray, np.ndarray], object]] = {
    "Image.find": lambda image, template: mw.Image.from_buffer(image).find(
        mw.Image.from_buffer(template), metric="ssd", threshold=None, deadline=60
    ),
    "Image.find_all": lambda image, template: mw.Image.from_buffer(image).find_all(
        mw.Image.from_buffer(template), metric="ssd", threshold=None, deadline=60
    ),
    "Image.score_map": lambda image, template: (
        mw.Image.from_buffer(image)
        .score_map(mw.Image.from_buffer(template), metric="ssd", deadline=60)
        .to_bytes()
    ),
    "Matcher.find": lambda image, template: mw.Matcher(
        [mw.Image.from_buffer(template)], metric="ssd"
    ).find(image, threshold=None, deadline=60),
    "Matcher.find_all": lambda image, template: mw.Matcher(
        [mw.Image.from_buffer(template)], metric="ssd"
    ).find_all(image, threshold=None, deadline=60),
}


def exactly(message: str) -> str:
    """Make a pattern that matches the whole message of an exception.

    Args:
        message: The message.

    Returns:
        A pattern for pytest.raises(match=...).

    """
    return f"^{re.escape(message)}$"


def test_the_example_of_the_documentation(tmp_path: Path) -> None:
    """The usage example of docs/python.md runs as written."""
    screen = mw.open(IMAGES / "screen.png")
    icon = mw.open(IMAGES / "icon_a.png")

    hit = screen.find(icon, threshold=0.9)  # Match or None
    assert hit is not None
    assert (hit.x, hit.y) == (10, 8)
    assert hit.score == pytest.approx(1.0)

    found = screen.find_all(icon, threshold=0.9, limit=20)
    assert [m.rect for m in found] == [mw.Rect(10, 8, 12, 10), mw.Rect(60, 40, 12, 10)]
    assert [m.center_pixel for m in found] == [(16, 13), (66, 45)]

    matcher = mw.Matcher(
        [
            mw.Template(mw.open(IMAGES / "icon_a.png"), name="ok"),
            mw.Template(mw.open(IMAGES / "icon_b.png"), name="cancel"),
        ],
        metric="zncc",
    )
    frames = [np.array(screen.to("bgra"))]  # numpy.ndarray (H, W, 4), BGRA
    for frame in frames:
        seen = {
            (m.template, m.x, m.y)
            for m in matcher.find_all(frame, threshold=0.9, layout="bgra")
        }
        assert seen == {("ok", 10, 8), ("ok", 60, 40), ("cancel", 40, 20)}

    out = (
        screen.crop(x=8, y=6, width=80, height=50)
        .gray()
        .levels(black=0.05, white=0.95, gamma=1.2)
        .resize(width=32)
    )
    out.save(tmp_path / "out.png")
    assert (out.width, out.height, out.layout) == (32, 20, "gray")


def test_threshold_is_omitted_none_or_a_value(
    screen: mw.Image, icon_a: mw.Image
) -> None:
    """Omitted is the metric's default, None is no threshold, a number is that score."""
    flipped = icon_a.flip_horizontal()
    assert screen.find(flipped) is None  # zncc's default 0.8
    best = screen.find(flipped, threshold=None)
    assert best is not None
    assert best.score < 0.8
    assert screen.find(flipped, threshold=best.score) == best
    with pytest.raises(mw.InvalidArgumentError, match="threshold"):
        screen.find(icon_a, metric="ssd")
    assert screen.find(icon_a, metric="ssd", threshold=0) is not None
    assert screen.find(icon_a, metric="exact") is not None


def test_find_all_without_a_threshold_keeps_worse_scores() -> None:
    """With SSD, zero keeps only exact matches and None includes higher scores."""
    image = mw.Image.from_buffer(np.array([[20, 10, 12]], dtype=np.uint8))
    template = image.crop(1, 0, 1, 1)
    exact = image.find_all(template, metric="ssd", threshold=0)
    assert [m.x for m in exact] == [1]
    hits = image.find_all(template, metric="ssd", threshold=None)
    assert [m.x for m in hits] == [1, 2, 0]
    assert image.find(template, metric="ssd", threshold=None) == hits[0]
    assert image.find_all(template, metric="ssd", threshold=None, limit=2) == hits[:2]


def test_roi_accepts_rects_and_tuples(screen: mw.Image, icon_a: mw.Image) -> None:
    """The roi is a Rect or a tuple; results are in the coordinates of the image."""
    for roi in (mw.Rect(50, 30, 40, 30), (50, 30, 40, 30), [50, 30, 40, 30]):
        m = screen.find(icon_a, roi=roi)
        assert m is not None
        assert (m.x, m.y) == (60, 40)
        assert m.center_pixel == (66, 45)
    with pytest.raises(mw.InvalidArgumentError):
        screen.find(icon_a, roi=(0, 0, 5, 5))


def test_masks(screen: mw.Image, icon_a: mw.Image) -> None:
    """Transparent pixels of a template do not count unless mask="off"."""
    icon = mw.open(IMAGES / "icon_alpha.png")
    assert screen.find(icon, threshold=0.999) is not None
    assert screen.find(icon, threshold=0.999, mask="off") is None
    mask = mw.open(IMAGES / "mask.png")
    m = screen.find(icon_a, mask=mask)
    assert m is not None
    assert (m.x, m.y) == (10, 8)
    with pytest.raises(mw.InvalidArgumentError, match="mask"):
        screen.find(icon_a, mask="none")


def test_template_and_matcher_properties(icon_a: mw.Image, icon_b: mw.Image) -> None:
    """Templates and matchers show what they were made of."""
    t = mw.Template(icon_a, name="a", mask="off")
    assert (t.name, t.mask) == ("a", "off")
    assert t.image.same_pixels(icon_a)
    matcher = mw.Matcher([t, icon_b], metric="TM_SQDIFF", tolerance=0.1)
    assert matcher.metric == "ssd"
    assert matcher.tolerance == 0.1
    assert len(matcher) == 2
    assert [x.name for x in matcher.templates] == ["a", None]
    assert matcher.templates[1].mask == "alpha"
    with pytest.raises(mw.InvalidArgumentError):
        mw.Matcher([])
    with pytest.raises(TypeError):
        mw.Matcher([np.zeros((2, 2), np.uint8)])


def test_match_values(screen: mw.Image, icon_b: mw.Image) -> None:
    """Match has the rectangle, center, score and template."""
    m = screen.find(icon_b)
    assert m is not None
    assert m.rect == mw.Rect(40, 20, 9, 9)
    assert m.center == (44.5, 24.5)
    assert m.center_pixel == m.rect.center_pixel == (44, 24)
    assert all(type(v) is int for v in m.center_pixel)
    assert (m.template, m.index) == (0, 0)
    assert repr(m).startswith("Match(x=40, y=20, width=9, height=9, score=")


#: The largest number of a template, and of the coordinates and sizes of a Match.
U32_MAX = 2**32 - 1
#: Arguments of a Match before the template and the index.
VALUES = (1, 2, 3, 4, 0.5)


def mismatch(template: int, index: int) -> str:
    """Write the message of a Match whose template number is not its index.

    Args:
        template: The template given as a number.
        index: The index given.

    Returns:
        The message of the InvalidArgumentError.

    """
    return (
        f"template {template} does not match index {index} "
        "(a template given as a number is its index)"
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({}, (0, 0), id="omitted"),
        pytest.param({"template": None, "index": None}, (0, 0), id="None"),
        pytest.param({"index": 4}, (4, 4), id="index"),
        pytest.param({"template": None, "index": 4}, (4, 4), id="None-index"),
        pytest.param({"template": 3}, (3, 3), id="number"),
        pytest.param({"template": 3, "index": None}, (3, 3), id="number-None"),
        pytest.param({"template": 3, "index": 3}, (3, 3), id="number-same-index"),
        pytest.param(
            {"template": np.int64(3), "index": np.uint8(3)}, (3, 3), id="numpy"
        ),
        pytest.param({"template": "ok"}, ("ok", 0), id="name"),
        pytest.param({"template": "ok", "index": 2}, ("ok", 2), id="name-index"),
    ],
)
def test_match_takes_the_template_by_name_or_by_number(
    kwargs: dict[str, object], expected: tuple[str | int, int]
) -> None:
    """A template given as a number is the index; a name keeps the index given."""
    m = mw.Match(*VALUES, **kwargs)  # type: ignore[arg-type]
    assert (m.template, m.index) == expected
    assert [type(v) for v in (m.template, m.index)] == [type(v) for v in expected]


@pytest.mark.parametrize(
    ("template", "index"),
    [
        pytest.param(3, 5, id="3-5"),
        pytest.param(0, 1, id="0-1"),
        pytest.param(5, 0, id="5-0"),
        pytest.param(np.int64(2), np.uint8(7), id="numpy"),
    ],
)
def test_match_refuses_a_template_number_other_than_the_index(
    template: int, index: int
) -> None:
    """A template given as a number and another index raise InvalidArgumentError."""
    with pytest.raises(
        mw.InvalidArgumentError, match=exactly(mismatch(int(template), int(index)))
    ):
        mw.Match(*VALUES, template=template, index=index)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "message"),
    [
        pytest.param(
            VALUES,
            {"template": 1.5},
            TypeError,
            "template must be an int or a str, not float",
            id="template-float",
        ),
        pytest.param(
            VALUES,
            {"template": True},
            TypeError,
            "template must be an int or a str, not bool",
            id="template-bool",
        ),
        pytest.param(
            VALUES,
            {"template": b"ok"},
            TypeError,
            "template must be an int or a str, not bytes",
            id="template-bytes",
        ),
        pytest.param(
            VALUES,
            {"index": "2"},
            TypeError,
            "index must be an int, not str",
            id="index-str",
        ),
        pytest.param(
            VALUES,
            {"index": True},
            TypeError,
            "index must be an int, not bool",
            id="index-bool",
        ),
        pytest.param(
            VALUES,
            {"template": -1},
            mw.InvalidArgumentError,
            f"template must be between 0 and {U32_MAX} (got -1)",
            id="template-negative",
        ),
        pytest.param(
            VALUES,
            {"template": 2**70},
            mw.InvalidArgumentError,
            f"template must be between 0 and {U32_MAX} (got {2**70})",
            id="template-2**70",
        ),
        pytest.param(
            VALUES,
            {"index": -1},
            mw.InvalidArgumentError,
            f"index must be between 0 and {U32_MAX} (got -1)",
            id="index-negative",
        ),
        pytest.param(
            VALUES,
            {"template": 3, "index": True},
            TypeError,
            "index must be an int, not bool",
            id="type-before-comparison",
        ),
        pytest.param(
            VALUES,
            {"template": 3, "index": -1},
            mw.InvalidArgumentError,
            f"index must be between 0 and {U32_MAX} (got -1)",
            id="range-before-comparison",
        ),
        pytest.param(
            VALUES,
            {"template": -1, "index": True},
            mw.InvalidArgumentError,
            f"template must be between 0 and {U32_MAX} (got -1)",
            id="template-before-index",
        ),
        pytest.param(
            (-1, 2, 3, 4, 0.5),
            {"template": 1.5},
            mw.InvalidArgumentError,
            f"x must be between 0 and {U32_MAX} (got -1)",
            id="x-before-template",
        ),
        pytest.param(
            (1, 2, 3, 4, "high"),
            {"template": -1},
            TypeError,
            "score must be a number, not str",
            id="score-before-template",
        ),
    ],
)
def test_match_checks_its_arguments_in_order(
    args: tuple[object, ...],
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    """Each argument in turn is checked for its type and range, then the index."""
    with pytest.raises(error, match=exactly(message)):
        mw.Match(*args, **kwargs)  # type: ignore[arg-type]


def test_matches_of_searches_are_made_again_by_the_constructor(
    screen: mw.Image, icon_a: mw.Image, icon_b: mw.Image
) -> None:
    """A Match from a search equals the Match made from its values and its pickle."""
    matcher = mw.Matcher([mw.Template(icon_a, name="ok"), icon_b])
    found = [
        screen.find(icon_b),
        *screen.find_all(icon_a),
        matcher.find(screen),
        *matcher.find_all(screen),
    ]
    assert {(m.template, m.index) for m in found if m} == {(0, 0), ("ok", 0), (1, 1)}
    for m in found:
        assert m is not None
        values = (m.x, m.y, m.width, m.height, m.score)
        assert mw.Match(*values, template=m.template, index=m.index) == m
        cls, args = m.__reduce__()
        assert cls(*args) == m


class OldPickle:
    """A pickle of a Match whose template number is not its index (made by hand)."""

    def __reduce__(self) -> tuple[type[mw.Match], tuple[object, ...]]:
        """Give what pickle stores for a Match.

        Returns:
            The class and the arguments of its constructor.

        """
        return (mw.Match, (*VALUES, 3, 5))


def test_match_pickles_go_through_the_constructor() -> None:
    """Pickles of matches round-trip; one with another index than its number fails."""
    for m in (
        mw.Match(*VALUES),
        mw.Match(*VALUES, template=7),
        mw.Match(*VALUES, template="ok", index=2),
    ):
        assert pickle.loads(pickle.dumps(m)) == m
    assert mw.Match(*VALUES, template=7).__reduce__()[1] == (*VALUES, 7, 7)
    with pytest.raises(mw.InvalidArgumentError, match=exactly(mismatch(3, 5))):
        mw.Match(*VALUES, 3, 5)  # what unpickling calls
    with pytest.raises(mw.InvalidArgumentError, match=exactly(mismatch(3, 5))):
        pickle.loads(pickle.dumps(OldPickle()))


def test_matcher_accepts_arrays_with_explicit_layout(
    screen: mw.Image, icon_a: mw.Image
) -> None:
    """A Matcher accepts arrays and interprets the supplied layout."""
    matcher = mw.Matcher([icon_a])
    rgb = np.array(screen)
    found = matcher.find_all(rgb)
    assert [(m.x, m.y) for m in found] == [(10, 8), (60, 40)]
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    assert [(m.x, m.y) for m in matcher.find_all(bgr, layout="bgr")] == [
        (10, 8),
        (60, 40),
    ]
    assert matcher.find_all(bgr) != found  # read as RGB, the colors are swapped
    gray = mw.Matcher([icon_a.gray()])
    assert gray.find(np.array(screen.gray())) is not None
    with pytest.raises(mw.InvalidArgumentError, match="layout"):
        matcher.find(screen, layout="bgr")
    with pytest.raises(mw.UnsupportedFormatError):
        matcher.find(np.zeros((64, 96, 3), np.int32))


def test_matcher_roi_keeps_full_coordinates_scores_and_order(
    screen: mw.Image, icon_a: mw.Image, icon_b: mw.Image
) -> None:
    """An ROI on a buffer gives the same matches as on the full Image."""
    matcher = mw.Matcher([mw.Template(icon_a, name="a"), icon_b], metric="pixel")
    roi = mw.Rect(40, 20, 32, 30)
    expected = matcher.find_all(screen, roi=roi)
    assert [(m.x, m.y, m.template) for m in expected] == [
        (40, 20, 1),
        (60, 40, "a"),
    ]
    rgb = np.array(screen)
    shared = memoryview(rgb.tobytes()).cast("B", rgb.shape)
    readonly = memoryview(rgb).toreadonly()
    for source in (screen, rgb, shared, readonly, rgb[::-1].copy()[::-1]):
        assert matcher.find(source, roi=roi) == expected[0]
        assert matcher.find_all(source, roi=roi) == expected
        assert matcher.find_all(source, roi=roi, limit=1) == expected[:1]
    shared.release()
    rgb[:] = 0
    assert matcher.find(readonly, roi=roi) is None
    readonly.release()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_matcher_roi_uses_signed_strides_in_bytes(dtype: type) -> None:
    """Transposed, subsampled BGR with negative pixel and channel strides."""
    source = np.zeros((30, 10, 3), dtype=dtype).transpose(1, 0, 2)[:, ::-2, ::-1]
    source[-2:, -3:] = [0, 0, 1]
    template = mw.Image.from_buffer(np.full((2, 3, 3), [1, 0, 0], dtype=dtype))
    matcher = mw.Matcher([template], metric="exact")
    expected = mw.Match(12, 8, 3, 2, 1.0)
    roi = (5, 3, 10, 7)
    assert matcher.find(source, roi=roi, layout="bgr") == expected
    assert matcher.find_all(source, roi=roi, layout="bgr") == [expected]


def test_matcher_checks_the_buffer_before_the_roi() -> None:
    """Invalid ROIs preserve the search's errors, including expired deadlines."""
    gray = np.zeros((10, 12), dtype=np.uint8)
    matcher = mw.Matcher([mw.Image.from_buffer(gray[:2, :3])], metric="pixel")
    outside = (U32_MAX, 6, 3, 4)
    for search in (matcher.find, matcher.find_all):
        with pytest.raises(mw.InvalidArgumentError, match="layout"):
            search(gray, roi=outside, layout="rgb")
        with pytest.raises(mw.UnsupportedFormatError):
            search(gray.astype(np.int32), roi=outside)
        with pytest.raises(mw.InvalidArgumentError, match="outside the 12x10 image"):
            search(gray[:, ::-1], roi=outside)
        with pytest.raises(mw.InvalidArgumentError, match="empty"):
            search(gray, roi=(1, 1, 0, 2))
        with pytest.raises(mw.InvalidArgumentError, match="search area of 2x2"):
            search(gray, roi=(2, 3, 2, 2))
        for roi in (outside, (2, 3, 5, 4)):
            with pytest.raises(mw.TimeLimitError):
                search(gray, roi=roi, deadline=0)


def test_borrowed_buffers_are_released_after_the_call(
    screen: mw.Image, icon_a: mw.Image
) -> None:
    """A search borrows a bytearray only during the call; then it can be resized."""
    data = bytearray(np.array(screen).tobytes())
    array = np.frombuffer(data, np.uint8).reshape(64, 96, 3)
    matcher = mw.Matcher([icon_a])
    assert len(matcher.find_all(array)) == 2
    del array
    data.extend(b"\0")  # no export is left after the call


def test_buffers_are_released_after_failed_searches(
    screen: mw.Image, icon_a: mw.Image
) -> None:
    """A copied or a shared buffer is let go after the call, also when it fails."""
    matcher = mw.Matcher([icon_a])
    data = bytearray(np.array(screen).tobytes())
    array = np.frombuffer(data, np.uint8).reshape(64, 96, 3)
    assert matcher.find(array) is not None
    for search in (matcher.find, matcher.find_all):
        with pytest.raises(mw.TimeLimitError, match=exactly("time limit exceeded")):
            search(array, deadline=0)
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("template of 12x10 is larger than the search area of 5x5"),
    ):
        matcher.find(array[:5, :5])
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("layout rgba needs 4 channels, but the buffer has 3"),
    ):
        matcher.find_all(array, layout="rgba")
    del array
    data.extend(b"\0")  # no export is left after the calls
    view = memoryview(np.array(screen).tobytes()).cast("B", (64, 96, 3))
    assert matcher.find(view) is not None
    assert len(matcher.find_all(view)) == 2
    for search in (matcher.find, matcher.find_all):
        with pytest.raises(mw.TimeLimitError):
            search(view, deadline=0)
    with pytest.raises(mw.InvalidArgumentError):
        matcher.find(view, layout="rgba")
    view.release()


def test_the_layout_is_checked_before_the_image(
    screen: mw.Image, icon_a: mw.Image
) -> None:
    """The layout is read before the image, and only buffers take a layout."""
    matcher = mw.Matcher([icon_a])
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly(
            'layout must be one of "gray", "graya", "rgb", "rgba", "bgr", "bgra" '
            '(got "xyz")'
        ),
    ):
        matcher.find(object(), layout="xyz")
    with pytest.raises(
        TypeError,
        match=exactly(
            "image must be a buffer (bytes, bytearray, memoryview, numpy.ndarray, "
            "...), not str"
        ),
    ):
        matcher.find_all("text")
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly(
            "layout is for buffers; image is a miwake.Image of layout rgb "
            "(use relabel() to read it as bgr)"
        ),
    ):
        matcher.find(screen, layout="bgr")
    assert matcher.find(screen, layout="rgb") == matcher.find(screen)


def test_deadline(screen: mw.Image, icon_a: mw.Image) -> None:
    """A deadline that has passed raises TimeLimitError, which is a TimeoutError."""
    with pytest.raises(mw.TimeLimitError):
        screen.find(icon_a, deadline=0)
    with pytest.raises(mw.TimeLimitError):
        screen.find_all(icon_a, deadline=0)
    with pytest.raises(mw.TimeLimitError):
        mw.Matcher([icon_a]).find(screen, deadline=0)
    with pytest.raises(TimeoutError):
        mw.Matcher([icon_a]).find_all(screen, deadline=0)
    with pytest.raises(mw.InvalidArgumentError, match="deadline"):
        screen.find(icon_a, deadline=-1)


def test_searches_run_in_parallel_threads(screen: mw.Image, icon_a: mw.Image) -> None:
    """Searches from several threads give the same results (the GIL is released)."""
    expected = screen.find_all(icon_a)
    results: list[list[mw.Match]] = []

    def work() -> None:
        results.append(screen.find_all(icon_a))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [expected] * 8


def test_ctrl_c_interrupts_a_long_search() -> None:
    """KeyboardInterrupt stops a search on the main thread promptly."""
    # Use absolute differences so the interrupt arrives during the search.
    rng = np.random.default_rng(7)
    big = mw.Image.from_buffer(rng.integers(0, 255, (3000, 3000), dtype=np.uint8))
    template = mw.Image.from_buffer(rng.integers(0, 255, (200, 200), dtype=np.uint8))
    timer = threading.Timer(0.3, _thread.interrupt_main)
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            big.score_map(template, metric="sad", deadline=60)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 30
    # A cancelled job must leave the pool usable and its token behind.
    hit = template.find(template)
    assert hit is not None and (hit.x, hit.y, hit.score) == (0, 0, 1.0)


@pytest.fixture(scope="module")
def long_search() -> tuple[np.ndarray, np.ndarray]:
    """Noise and a template for a long search with ssd.

    Returns:
        A 3000x3000 and a 200x200 gray uint8 array.

    """
    rng = np.random.default_rng(7)
    return (
        rng.integers(0, 255, (3000, 3000), dtype=np.uint8),
        rng.integers(0, 255, (200, 200), dtype=np.uint8),
    )


@pytest.mark.parametrize("search", SEARCHES.values(), ids=list(SEARCHES))
def test_ctrl_c_interrupts_every_search(
    search: Callable[[np.ndarray, np.ndarray], object],
    long_search: tuple[np.ndarray, np.ndarray],
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """KeyboardInterrupt stops the searches of Image and Matcher on the main thread."""
    image, template = long_search
    ctrl_c(lambda: search(image, template))


def test_searches_do_not_wait_for_other_searches(
    busy_pool: Callable[[mw.Image, mw.Image, float], AbstractContextManager[None]],
    long_search: tuple[np.ndarray, np.ndarray],
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """While other searches keep the pool busy, a search starts at once.

    The deadline counts from the call and Ctrl-C works on the main thread.
    """
    image, template = (mw.Image.from_buffer(a) for a in long_search)
    screen = image.crop(100, 200, 160, 120)
    icon = screen.crop(40, 30, 16, 16)
    expected = screen.find(icon)
    assert expected is not None
    small = screen.crop(0, 0, 96, 96)
    tile = small.crop(30, 40, 8, 8)
    hit = mw.Match(30, 40, 8, 8, 1.0)
    matcher = mw.Matcher([tile])
    with busy_pool(image, template, 4.0):
        assert small.find(tile, deadline=2) == hit
        assert small.find_all(tile, limit=1, deadline=2) == [hit]
        assert matcher.find(small, deadline=2) == hit
        assert matcher.find_all(small, limit=1, deadline=2) == [hit]
        assert screen.find(icon, deadline=2) == expected
        assert mw.Matcher([icon]).find(screen, deadline=2) is not None
        found: list[mw.Match | None] = []
        worker = threading.Thread(
            target=lambda: found.append(screen.find(icon, deadline=2))
        )
        worker.start()
        worker.join()
        assert found == [expected]
        with pytest.raises(mw.TimeLimitError):
            image.score_map(template, metric="sad", deadline=0.1)
        ctrl_c(lambda: image.score_map(template, metric="ssd", deadline=60))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs __buffer__")
def test_the_deadline_of_a_matcher_counts_the_copy_of_the_image() -> None:
    """The time to take the image in counts for the deadline."""
    one = mw.Image.from_buffer(b"\x07", layout="gray", width=1, height=1)
    matcher = mw.Matcher([one], metric="pixel")

    class Slow:
        def __buffer__(self, flags: int) -> memoryview:
            time.sleep(0.2)
            return memoryview(b"\x07").cast("B", (1, 1))

    for search in (matcher.find, matcher.find_all):
        with pytest.raises(mw.TimeLimitError):
            search(Slow(), deadline=0.1)
        assert search(Slow(), deadline=30)
        assert search(Slow())


def test_ctrl_c_lets_the_buffers_of_a_search_go(
    long_search: tuple[np.ndarray, np.ndarray],
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """After KeyboardInterrupt, a shared and a copied buffer are let go."""
    image, template = long_search
    matcher = mw.Matcher([mw.Image.from_buffer(template)], metric="ssd")
    view = memoryview(image.tobytes()).cast("B", image.shape)  # shared by the search
    ctrl_c(lambda: matcher.find(view, threshold=None, deadline=60))
    view.release()  # no export is left
    data = bytearray(image.tobytes())
    array = np.frombuffer(data, np.uint8).reshape(image.shape)  # copied by the search
    ctrl_c(partial(matcher.find_all, array, threshold=None, deadline=60))
    for search in (matcher.find, matcher.find_all):
        ctrl_c(
            partial(search, array, roi=(1, 2, 2000, 2000), threshold=None, deadline=60)
        )
    del array
    data.extend(b"\0")  # no export is left


@pytest.mark.parametrize("search", SEARCHES.values(), ids=list(SEARCHES))
def test_ctrl_c_leaves_searches_in_other_threads_alone(
    search: Callable[[np.ndarray, np.ndarray], object],
    ctrl_c_in_thread: Callable[[Callable[[], object]], object],
) -> None:
    """Ctrl-C does not stop a search in another thread; the main thread handles it."""
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, (200, 200), dtype=np.uint8)
    template = rng.integers(0, 255, (20, 20), dtype=np.uint8)
    expected = search(image, template)
    assert ctrl_c_in_thread(lambda: search(image, template)) == expected


@pytest.mark.parametrize("size", [1, 2, 4, 8, 16])
def test_small_template_preserves_color_and_checks_the_last_position(size: int) -> None:
    """A shifted-color copy has perfect correlation but is the wrong icon."""
    template = np.full((size, size, 3), [50, 80, 100], dtype=np.uint8)
    template[0, 0, 0] = 65
    screen = np.zeros((2 * size + 4, 3 * size + 1, 3), dtype=np.uint8)
    screen[:size, :size] = template + 60
    ref = mw.Image.from_buffer(template, layout="rgb")
    assert mw.Image.from_buffer(screen.copy(), layout="rgb").find(ref) is None
    screen[-size:, -size:] = template + 2
    frame = mw.Image.from_buffer(screen, layout="rgb")
    x, y = frame.width - size, frame.height - size
    hit = frame.find(ref)
    assert hit and (hit.x, hit.y) == (x, y)
    assert hit.score == pytest.approx(1 - 2 / 255)
    assert [(m.x, m.y) for m in frame.find_all(ref)] == [(x, y)]
    assert np.asarray(frame.score_map(ref))[-1, -1] == pytest.approx(hit.score)
    cached = mw.Matcher([ref]).find(frame)
    assert cached and cached.rect == hit.rect


def test_sparse_alpha_uses_visible_pixels_for_auto_metric() -> None:
    """One colored dot remains a one-pixel template after transparent padding."""
    icon = np.zeros((24, 25, 4), dtype=np.uint8)
    icon[8, 11] = [50, 75, 125, 255]
    frame = np.zeros((26, 30, 3), dtype=np.uint8)
    frame[10, 16] = icon[8, 11, :3]
    hit = mw.Image.from_buffer(frame, layout="rgb").find(
        mw.Image.from_buffer(icon, layout="rgba")
    )
    assert hit and (hit.x, hit.y) == (5, 2) and hit.score == 1


def test_mask_selects_green_and_ignores_its_own_alpha() -> None:
    """The second pixel differs and only the green mask channel includes it."""
    image = mw.Image.from_buffer(np.array([[10, 10]], dtype=np.uint8))
    template = mw.Image.from_buffer(np.array([[10, 11]], dtype=np.uint8))
    for green in (0, 1):
        pixels = np.array([[[255, 0, 0, 0], [0, green, 0, 255]]], dtype=np.uint8)
        mask = mw.Image.from_buffer(pixels, layout="rgba")
        hit = image.find(template, metric="exact", mask=mask)
        assert (hit is None) == bool(green)
