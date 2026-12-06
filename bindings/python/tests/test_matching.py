"""Template matching: Image.find, Template, Matcher and interrupting a search."""

from __future__ import annotations

import _thread
import re
import threading
import time
from collections.abc import Callable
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
    # minutes of work, so the interrupt surely comes during the search
    rng = np.random.default_rng(7)
    big = mw.Image.from_buffer(rng.integers(0, 255, (3000, 3000), dtype=np.uint8))
    template = mw.Image.from_buffer(rng.integers(0, 255, (200, 200), dtype=np.uint8))
    timer = threading.Timer(0.3, _thread.interrupt_main)
    start = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            big.score_map(template, metric="ssd", deadline=60)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 30


@pytest.fixture(scope="module")
def long_search() -> tuple[np.ndarray, np.ndarray]:
    """Noise and a template of noise that take minutes to search with ssd.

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
