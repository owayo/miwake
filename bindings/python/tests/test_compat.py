"""miwake.compat gives the score maps of cv2.matchTemplate (checked against NumPy)."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable

import miwake as mw
import numpy as np
import pytest
from miwake import compat


@pytest.mark.skipif(not hasattr(bytes, "__buffer__"), reason="requires PEP 688")
def test_match_copies_readonly_view_of_mutable_pixels() -> None:
    """A write through another view cannot change the imported search image."""
    pixels = bytearray([7])
    image = memoryview(pixels).cast("B", (1, 1)).toreadonly()

    class Template:
        def __buffer__(self, flags: int) -> memoryview:
            # The first input was imported before the template was requested.
            pixels[0] = 19
            return memoryview(bytes([7])).cast("B", (1, 1))

    scores = compat.match_template(image, Template(), compat.TM_SQDIFF)
    assert pixels == bytearray([19])
    assert scores.item() == 0.0


def reference(image: np.ndarray, templ: np.ndarray, method: int) -> np.ndarray:
    """Compute a score map with the formulas of OpenCV's documentation.

    Args:
        image: (H, W) or (H, W, C) array.
        templ: (h, w) or (h, w, C) array.
        method: One of the TM_* constants.

    Returns:
        float64 array of shape (H - h + 1, W - w + 1).

    """
    img = image.astype(np.float64)
    tpl = templ.astype(np.float64)
    h, w = tpl.shape[:2]
    out = np.empty((img.shape[0] - h + 1, img.shape[1] - w + 1))
    tc = tpl - tpl.mean(axis=(0, 1))
    for y in range(out.shape[0]):
        for x in range(out.shape[1]):
            win = img[y : y + h, x : x + w]
            wc = win - win.mean(axis=(0, 1))
            if method == compat.TM_SQDIFF:
                v = ((win - tpl) ** 2).sum()
            elif method == compat.TM_SQDIFF_NORMED:
                v = ((win - tpl) ** 2).sum() / np.sqrt((win**2).sum() * (tpl**2).sum())
                v = min(v, 1.0)
            elif method == compat.TM_CCORR:
                v = (win * tpl).sum()
            elif method == compat.TM_CCORR_NORMED:
                v = (win * tpl).sum() / np.sqrt((win**2).sum() * (tpl**2).sum())
            elif method == compat.TM_CCOEFF:
                v = (wc * tc).sum()
            else:
                v = (wc * tc).sum() / np.sqrt((wc**2).sum() * (tc**2).sum())
            out[y, x] = v
    return out


METHODS = [
    compat.TM_SQDIFF,
    compat.TM_SQDIFF_NORMED,
    compat.TM_CCORR,
    compat.TM_CCORR_NORMED,
    compat.TM_CCOEFF,
    compat.TM_CCOEFF_NORMED,
]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("channels", [1, 3])
def test_match_template_matches_the_formulas(method: int, channels: int) -> None:
    """Every method gives OpenCV's values for uint8 inputs."""
    rng = np.random.default_rng(method * 10 + channels)
    shape = (20, 24) if channels == 1 else (20, 24, 3)
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    templ = image[5:11, 7:15].copy()
    templ[0, 0] = 17  # not an exact copy, so every score is finite
    result = compat.match_template(image, templ, method)
    assert result.dtype == np.float32
    assert result.shape == (15, 17)
    assert result.flags.writeable
    expected = reference(image, templ, method)
    scale = max(1.0, float(np.abs(expected).max()))
    assert np.allclose(result, expected, rtol=1e-4, atol=1e-5 * scale)


def test_sqdiff_normed_caps_only_unmasked_compat_scores() -> None:
    """OpenCV 5.1.0 returns 1.0 without a mask and 198.005 with an all-ones mask."""
    image = np.ones((4, 4), np.uint8)
    templ = np.full((2, 2), 200, np.uint8)
    method = compat.TM_SQDIFF_NORMED
    result = compat.match_template(image, templ, method)
    assert np.all(result == 1.0)

    masked = compat.match_template(image, templ, method, mask=np.ones_like(templ))
    native = mw.Image.from_buffer(image).score_map(
        mw.Image.from_buffer(templ), metric="ssd_normed"
    )
    assert np.allclose(masked, 198.005)
    assert np.allclose(np.asarray(native), 198.005)

    image[2:] = 100
    got = compat.match_template(image, templ, "ssd_normed", result=result)
    assert got is result
    assert np.allclose(got, reference(image, templ, method))
    assert np.all(got[-1] == 0.5)


def test_min_max_loc_finds_the_best_position() -> None:
    """min_max_loc returns values and (x, y) locations as cv2.minMaxLoc."""
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    templ = image[12:20, 25:33].copy()
    result = compat.match_template(image, templ, compat.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = compat.min_max_loc(result)
    assert (x, y) == (25, 12)
    assert score == pytest.approx(1.0, abs=1e-6)
    low, _, (lx, ly), _ = compat.min_max_loc(
        compat.match_template(image, templ, compat.TM_SQDIFF)
    )
    assert (lx, ly, low) == (25, 12, 0.0)


def test_new_scores_share_only_their_own_output_buffer() -> None:
    """The array keeps the Rust allocation alive, including through a sliced view."""
    image = mw.Image.from_buffer(np.arange(12, dtype=np.float32).reshape(3, 4))
    templ = np.array([[2]], dtype=np.float32)
    scores = compat.match_template(image, templ, compat.TM_CCORR)
    other = compat.match_template(image, templ, compat.TM_CCORR)
    assert scores.flags.c_contiguous and scores.flags.writeable
    assert not scores.flags.owndata
    assert np.shares_memory(scores, np.frombuffer(scores.base, dtype=np.float32))
    owner = weakref.ref(scores.base)
    scores[0, 1] = -1
    assert other[0, 1] == 2
    assert np.asarray(image)[0, 1] == 1
    assert not np.asarray(image).flags.writeable
    assert templ.item() == 2
    view = scores[:, 1::2]
    del scores, image, templ, other
    gc.collect()
    assert owner() is not None
    assert np.array_equal(view, [[-1, 6], [10, 14], [18, 22]])
    view[1, 1] = -5
    assert view[1, 1] == -5
    del view
    gc.collect()
    assert owner() is None


def test_score_buffer_is_released_if_array_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure after matching releases the temporary owner."""
    image = memoryview(bytes(range(12))).cast("B", (3, 4))
    templ = memoryview(bytes([1])).cast("B", (1, 1))
    owners = []

    class FailingNumpy:
        float32 = np.float32

        @staticmethod
        def ndarray(shape: tuple[int, int], dtype: object, buffer: object) -> None:
            owners.append(weakref.ref(buffer))
            raise MemoryError

    monkeypatch.setattr(compat, "_numpy", lambda: FailingNumpy)
    with pytest.raises(MemoryError):
        compat.match_template(image, templ, compat.TM_CCORR)
    image.release()
    templ.release()
    gc.collect()
    assert len(owners) == 1 and owners[0]() is None


def test_result_can_be_a_strided_view_of_the_input() -> None:
    """A write to a non-contiguous result is deferred until input reads are done."""
    image = np.arange(18, dtype=np.float32).reshape(3, 6)
    templ = np.ones((1, 4), dtype=np.float32)
    expected = reference(image, templ, compat.TM_CCORR)
    untouched = image[:, ::2].copy()
    out = image[:, ::-2]
    got = compat.match_template(image, templ, compat.TM_CCORR, result=out)
    assert got is out
    assert np.array_equal(got, expected)
    assert np.array_equal(image[:, ::2], untouched)


@pytest.mark.parametrize("mismatch", ["shape", "dtype", "readonly"])
def test_unusable_result_is_left_untouched(mismatch: str) -> None:
    """An incompatible output requests a fresh writable array."""
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    templ = np.ones((1, 1), dtype=np.uint8)
    shape = (4, 3) if mismatch == "shape" else image.shape
    out = np.full(shape, -1, np.float64 if mismatch == "dtype" else np.float32)
    if mismatch == "readonly":
        out.flags.writeable = False
    got = compat.match_template(image, templ, compat.TM_CCORR, result=out)
    assert got.dtype == np.float32 and got.flags.writeable
    assert np.array_equal(got, image)
    assert np.all(out == -1)


def test_result_argument_and_masks() -> None:
    """result= is filled when it fits; masks pick the pixels that count."""
    image = np.arange(10 * 12, dtype=np.uint8).reshape(10, 12)
    templ = image[2:5, 3:7].copy()
    out = np.zeros((8, 9), np.float32)
    got = compat.match_template(image, templ, "ssd", result=out)
    assert got is out
    mask = np.ones((3, 4), np.uint8)
    masked = compat.match_template(image, templ, compat.TM_SQDIFF, mask=mask)
    assert np.array_equal(masked, out)
    with pytest.raises(mw.UnsupportedFormatError, match="0 and 1"):
        compat.match_template(image, templ, 0, mask=np.full((3, 4), 0.5, np.float32))
    values = np.array([[3.0, 1.0], [np.nan, 5.0]], np.float32)
    assert compat.min_max_loc(values) == (1.0, 5.0, (1, 0), (1, 1))
    nothing = compat.min_max_loc(values, np.zeros((2, 2), np.uint8))
    assert nothing == (0.0, 0.0, (-1, -1), (-1, -1))


def test_inputs_without_energy() -> None:
    """Zero inputs score as in OpenCV, but zncc of a flat template raises."""
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, (12, 12), dtype=np.uint8)
    zero = np.zeros((4, 4), np.uint8)
    for img, tpl in ((image, zero), (np.zeros_like(image), image[:4, :4].copy())):
        assert np.all(compat.match_template(img, tpl, compat.TM_SQDIFF_NORMED) == 1)
        assert np.all(compat.match_template(img, tpl, compat.TM_CCORR_NORMED) == 0)
    flat_image = np.zeros_like(image)
    result = compat.match_template(flat_image, image[:4, :4], compat.TM_CCOEFF_NORMED)
    assert np.all(result == 0)
    flat = np.full((4, 4), 7, np.uint8)
    with pytest.raises(mw.InvalidArgumentError, match="zero variance"):
        compat.match_template(image, flat, compat.TM_CCOEFF_NORMED)


def test_alpha_channels_are_refused() -> None:
    """Four-channel inputs raise instead of giving results that differ from OpenCV."""
    image = np.zeros((8, 8, 4), np.uint8)
    with pytest.raises(mw.UnsupportedFormatError, match="alpha"):
        compat.match_template(image, image[:4, :4], compat.TM_SQDIFF)
    with pytest.raises(mw.InvalidArgumentError, match="TM_"):
        compat.match_template(image[:, :, 0], image[:4, :4, 0], 6)


def test_ctrl_c_interrupts_match_template_and_lets_the_buffers_go(
    ctrl_c: Callable[[Callable[[], object]], None],
) -> None:
    """KeyboardInterrupt stops match_template; the shared inputs are let go after it."""

    def shared(array: np.ndarray) -> memoryview:
        # a read-only view of bytes, which miwake shares instead of copying
        return memoryview(array.tobytes()).cast("B", array.shape)

    # minutes of work, so the interrupt surely comes during the search
    rng = np.random.default_rng(7)
    image = shared(rng.integers(0, 255, (3000, 3000), dtype=np.uint8))
    templ = shared(rng.integers(0, 255, (200, 200), dtype=np.uint8))
    mask = shared(np.ones((200, 200), np.uint8))
    ctrl_c(lambda: compat.match_template(image, templ, compat.TM_SQDIFF, mask=mask))
    for view in (image, templ, mask):
        view.release()  # no export is left


def test_ctrl_c_leaves_match_template_in_other_threads_alone(
    ctrl_c_in_thread: Callable[[Callable[[], object]], object],
) -> None:
    """Ctrl-C does not stop match_template in another thread."""
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, (200, 200), dtype=np.uint8)
    templ = rng.integers(0, 255, (20, 20), dtype=np.uint8)
    expected = compat.match_template(image, templ, compat.TM_SQDIFF)
    scores = ctrl_c_in_thread(
        lambda: compat.match_template(image, templ, compat.TM_SQDIFF)
    )
    assert np.array_equal(scores, expected)


def test_opencv_names_are_exported() -> None:
    """Both spellings of each function are public."""
    names = {"matchTemplate", "minMaxLoc", "match_template", "min_max_loc"}
    assert names <= set(compat.__all__)


def test_opencv_match_template_arguments() -> None:
    """The OpenCV alias accepts result and mask by position or keyword."""
    image = np.array([[1, 2, 4, 7]], np.uint8)
    templ = np.array([[2, 1]], np.uint8)
    mask = np.array([[1, 0]], np.uint8)
    out = np.empty((1, 3), np.float32)
    scores = compat.matchTemplate(image, templ, compat.TM_SQDIFF, out, mask)
    assert scores is out
    assert np.array_equal(scores, [[1, 0, 4]])

    out.fill(-1)
    scores = compat.matchTemplate(
        image=image, templ=templ, method=compat.TM_SQDIFF, result=out, mask=mask
    )
    assert scores is out
    assert np.array_equal(scores, [[1, 0, 4]])


def test_opencv_min_max_loc_arguments() -> None:
    """The OpenCV alias accepts src and mask by position or keyword."""
    src = np.array([[0, 2], [5, 7]], np.float32)
    mask = np.array([[0, 1], [1, 0]], np.uint8)
    expected = (2.0, 5.0, (1, 0), (0, 1))
    assert compat.minMaxLoc(src, mask) == expected
    assert compat.minMaxLoc(src=src, mask=mask) == expected


@pytest.mark.parametrize("layout", ["bgr", "rgb", "gray"])
def test_array_uses_the_image_layout(layout: str) -> None:
    """A mixed pair matches the array pair, whichever input is the Image."""
    shape = (40, 60) if layout == "gray" else (40, 60, 3)
    frame = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    icon = frame[12:20, 25:37].copy()
    expected = compat.match_template(frame, icon, compat.TM_SQDIFF)
    assert expected[12, 25] == expected.min() == 0

    image = mw.Image.from_buffer(frame, layout=layout)
    templ = mw.Image.from_buffer(icon, layout=layout)
    scores = compat.match_template(image, icon, compat.TM_SQDIFF)
    assert np.array_equal(scores, expected)
    out = np.empty_like(expected)
    compat.match_template(frame, templ, compat.TM_SQDIFF, result=out)
    assert np.array_equal(out, expected)


def test_two_images_keep_their_channel_orders() -> None:
    """Explicit BGR and RGB layouts still match by color."""
    frame = np.array([[[9, 5, 1], [1, 5, 9]]], dtype=np.uint8)
    image = mw.Image.from_buffer(frame, layout="bgr")
    templ = mw.Image.from_buffer(frame[:, 1:], layout="rgb")
    scores = compat.match_template(image, templ, compat.TM_SQDIFF)
    assert np.array_equal(scores, [[0, 128]])
