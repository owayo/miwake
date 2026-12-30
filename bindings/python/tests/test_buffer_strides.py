"""Import NumPy views with signed byte strides and unaligned samples."""

from __future__ import annotations

from itertools import product

import miwake as mw
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [1, 37])
@pytest.mark.parametrize("offset", [0, 1])
def test_strides_preserve_sample_bytes(
    dtype: type, channels: int, width: int, offset: int
) -> None:
    """Reverse and skip independently along each axis, keeping even NaN bits."""
    rng = np.random.default_rng(362)
    for dy, dx, dc in product((1, -1, 2, -2), repeat=3):
        shape = (5 * abs(dy), width * abs(dx), channels * abs(dc))
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        data = rng.bytes(size + offset)
        array = np.ndarray(shape, dtype, buffer=data, offset=offset)
        view = array[::dy, ::dx, ::dc]
        expected = np.ascontiguousarray(view).tobytes()
        image = mw.Image.from_buffer(view)
        assert (image.width, image.height) == (width, 5)
        assert image.to_bytes() == expected, view.strides
        if channels == 1:
            assert mw.Image.from_buffer(view[..., 0]).to_bytes() == expected


def test_zero_strides_repeat_the_same_samples() -> None:
    """Broadcast pixels and channels without reading beyond the original array."""
    rgb = np.array([[[10, 20, 30]]], dtype=np.uint16)
    for pixel in (rgb, rgb[..., ::-1], rgb[..., :1]):
        view = np.broadcast_to(pixel, (5, 17, 3))
        assert mw.Image.from_buffer(view).to_bytes() == view.tobytes()


@pytest.mark.parametrize("step", [-1, 2, -2])
@pytest.mark.parametrize("channel_step", [1, -1])
def test_matcher_roi_on_strided_pixels(step: int, channel_step: int) -> None:
    """Read the requested rectangle and report matches in the original coordinates."""
    rgba = np.zeros((7, 18, 4), dtype=np.uint8)
    view = rgba[::-1, ::step, :3][..., ::channel_step]
    view[:2, :2] = view[-2:, -2:] = (10, 20, 30)
    template = mw.Image.from_buffer(view[:2, :2].copy())
    matcher = mw.Matcher([template], metric="exact")
    width = view.shape[1]
    roi = (3, 2, width - 3, 5)
    expected = mw.Match(width - 2, 5, 2, 2, 1.0)
    assert matcher.find(view, roi=roi) == expected
    assert matcher.find_all(view, roi=roi) == [expected]
