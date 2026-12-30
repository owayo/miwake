"""Image: buffers and their copy rules, NumPy views, Pillow, files and pickling."""

from __future__ import annotations

import copy
import ctypes
import pickle
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import miwake as mw
import numpy as np
import pytest
from miwake import _miwake, compat
from PIL import Image as PILImage

RAW = bytes(range(256)) * 3  # 16x16 RGB

#: Message of copy=False for an input whose contents may change ({} is its type).
MUTABLE = (
    "copy=False cannot share a {}: its contents may change after the call (only bytes, "
    "read-only memoryviews of bytes and miwake.Image are shared); omit copy to copy it"
)
#: Message of copy=False for an input that cannot change, but whose strides or alignment
#: need a copy.
NEEDS_COPY = "copy=False cannot share this buffer: its strides or alignment need a copy"
#: Element types that miwake reads, as the error messages list them.
ELEMENTS = "(expected uint8 'B', uint16 'H' or float32 'f' in the native byte order)"
#: Byte order mark of u16 arrays in the other byte order than this machine's.
SWAPPED = ">" if sys.byteorder == "little" else "<"


def shares(image: mw.Image, data: object) -> bool:
    """Whether an image uses the memory of a buffer.

    Args:
        image: The image.
        data: A buffer.

    Returns:
        True when the pixels of the image are in the buffer's memory.

    """
    return bool(np.shares_memory(np.asarray(image), np.frombuffer(data, np.uint8)))


def exactly(message: str) -> str:
    """Make a pattern that matches the whole message of an exception.

    Args:
        message: The message.

    Returns:
        A pattern for pytest.raises(match=...).

    """
    return f"^{re.escape(message)}$"


def odd_view(size: int) -> memoryview:
    """Make a read-only view of bytes that starts at an odd address.

    Args:
        size: Length of the view in bytes.

    Returns:
        A memoryview of a bytes object, misaligned for u16 and f32 samples.

    """
    data = bytes(range(1, size + 2))
    start = 1 if np.frombuffer(data, np.uint8).ctypes.data % 2 == 0 else 0
    return memoryview(data)[start : start + size]


def huge(shape: tuple[int, ...]) -> np.ndarray:
    """Make a large array that takes no memory: every element is the same byte.

    Args:
        shape: Shape of the array.

    Returns:
        A uint8 array whose strides are all 0.

    """
    return np.lib.stride_tricks.as_strided(
        np.zeros(1, np.uint8), shape=shape, strides=(0,) * len(shape)
    )


class Raw(bytes):
    """A subclass of bytes. miwake shares only bytes itself, so this is copied."""


# Buffers ----------------------------------------------------------------------------


def test_bytes_are_shared_without_a_copy() -> None:
    """Bytes never change, so the image reads them in place."""
    img = mw.Image.from_buffer(RAW, layout="rgb", width=16, height=16)
    assert (img.width, img.height, img.layout, img.sample_type) == (16, 16, "rgb", "u8")
    assert img.to_bytes() == RAW
    assert shares(img, RAW)
    assert shares(
        mw.Image.from_buffer(RAW, layout="rgb", width=16, height=16, copy=False), RAW
    )
    assert not shares(
        mw.Image.from_buffer(RAW, layout="rgb", width=16, height=16, copy=True), RAW
    )


def test_read_only_memoryviews_of_bytes_are_shared() -> None:
    """A read-only memoryview of bytes cannot change either."""
    view = memoryview(RAW)
    img = mw.Image.from_buffer(view, layout="rgb", width=16, height=16, copy=False)
    assert shares(img, RAW)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(bytearray, id="bytearray"),
        pytest.param(lambda b: memoryview(bytearray(b)), id="memoryview"),
        pytest.param(lambda b: np.frombuffer(bytearray(b), np.uint8), id="ndarray"),
    ],
)
def test_mutable_buffers_are_copied(make: object) -> None:
    """Writable buffers are copied, so later writes do not change the image."""
    data = make(RAW)  # type: ignore[operator]
    img = mw.Image.from_buffer(data, layout="rgb", width=16, height=16)
    data[0] = 99
    assert img.to_bytes() == RAW
    with pytest.raises(mw.InvalidArgumentError, match="copy=False"):
        mw.Image.from_buffer(data, layout="rgb", width=16, height=16, copy=False)


def test_read_only_arrays_are_copied_too() -> None:
    """A read-only NumPy array may have a writable base, so it is copied."""
    base = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    view = base.view()
    view.flags.writeable = False
    img = mw.Image.from_buffer(view)
    base[0, 0, 0] = 200
    assert np.asarray(img)[0, 0, 0] == 0
    with pytest.raises(ValueError, match="copy=False"):
        mw.Image.from_buffer(view, copy=False)


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda a: a[::-1], id="negative-stride"),
        pytest.param(lambda a: a.transpose(1, 0, 2), id="transposed"),
        pytest.param(lambda a: a[:, ::2], id="every-other-pixel"),
        pytest.param(lambda a: a[1:3, 1:4], id="sub-array"),
        pytest.param(lambda a: a[:, :, ::-1], id="reversed-channels"),
    ],
)
def test_strided_arrays_are_read_correctly(transform: object) -> None:
    """Arrays with any strides give the pixels NumPy shows."""
    base = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    array = transform(base)  # type: ignore[operator]
    img = mw.Image.from_buffer(array)
    assert np.array_equal(np.asarray(img), array)


def test_array_shapes_and_element_types() -> None:
    """(H, W) is gray; (H, W, C) has C channels; uint16 and float32 keep their type."""
    assert mw.Image.from_buffer(np.zeros((3, 5), np.uint8)).layout == "gray"
    assert mw.Image.from_buffer(np.zeros((3, 5, 2), np.uint8)).layout == "graya"
    assert mw.Image.from_buffer(np.zeros((3, 5, 4), np.uint8)).layout == "rgba"
    bgra = mw.Image.from_buffer(np.zeros((3, 5, 4), np.uint8), layout="bgra")
    assert (bgra.layout, bgra.shape) == ("bgra", (3, 5, 4))
    u16 = mw.Image.from_buffer(np.full((2, 2), 65535, np.uint16))
    assert u16.sample_type == "u16"
    assert np.asarray(u16).dtype == np.uint16
    f32 = mw.Image.from_buffer(np.full((2, 2, 3), 0.5, np.float32))
    assert (f32.sample_type, f32.layout) == ("f32", "rgb")
    assert np.asarray(f32).dtype == np.float32


@pytest.mark.parametrize(
    ("array", "error"),
    [
        pytest.param(np.zeros((2, 2), np.int32), mw.UnsupportedFormatError, id="int32"),
        pytest.param(np.zeros((2, 2), np.float64), mw.UnsupportedFormatError, id="f64"),
        pytest.param(
            np.zeros((2, 2), np.dtype(">u2" if np.little_endian else "<u2")),
            mw.UnsupportedFormatError,
            id="byte-swapped",
        ),
        pytest.param(np.zeros((2, 2, 5), np.uint8), mw.InvalidArgumentError, id="5ch"),
        pytest.param(
            np.zeros((2, 2, 1, 1), np.uint8), mw.InvalidArgumentError, id="4d"
        ),
        pytest.param(np.zeros((0, 2), np.uint8), mw.InvalidArgumentError, id="empty"),
    ],
)
def test_unsupported_arrays(array: np.ndarray, error: type[Exception]) -> None:
    """Element types, byte orders and shapes miwake cannot read raise errors."""
    with pytest.raises(error):
        mw.Image.from_buffer(array)


def test_layout_must_fit_the_channels() -> None:
    """A layout with another number of channels is an error."""
    with pytest.raises(mw.InvalidArgumentError, match="channels"):
        mw.Image.from_buffer(np.zeros((2, 2, 3), np.uint8), layout="rgba")


def test_raw_bytes_with_a_stride_and_a_sample_type() -> None:
    """A 1-D buffer takes its size, row stride and sample type from the arguments."""
    rows = [
        bytes([1, 2, 3, 4, 5, 6]) + b"\xff\xff",
        bytes([7, 8, 9, 10, 11, 12]) + b"\xee\xee",
    ]
    img = mw.Image.from_buffer(
        b"".join(rows), layout="gray", width=3, height=2, stride=8, sample_type="u16"
    )
    assert img.sample_type == "u16"
    assert img.to_bytes() == bytes(range(1, 13))
    with pytest.raises(mw.InvalidArgumentError, match="layout, width and height"):
        mw.Image.from_buffer(RAW)
    with pytest.raises(mw.InvalidArgumentError, match="too small"):
        mw.Image.from_buffer(RAW, layout="rgb", width=16, height=17)
    with pytest.raises(mw.InvalidArgumentError, match="only for 1-D"):
        mw.Image.from_buffer(np.zeros((2, 2), np.uint8), width=2)


def test_an_image_is_a_buffer_too() -> None:
    """Image.from_buffer of an image shares it; relabel reads it as another layout."""
    img = mw.Image.from_buffer(RAW, layout="rgb", width=16, height=16)
    again = mw.Image.from_buffer(img)
    assert again.same_pixels(img)
    assert np.shares_memory(np.asarray(again), np.asarray(img))
    assert not np.shares_memory(
        np.asarray(mw.Image.from_buffer(img, copy=True)), np.asarray(img)
    )
    bgr = mw.Image.from_buffer(img, layout="bgr")
    assert bgr.layout == "bgr"
    assert bgr.to_bytes() == RAW


@pytest.mark.parametrize(
    ("data", "kwargs", "message"),
    [
        pytest.param(
            RAW, {}, "a 1-D buffer needs layout, width and height", id="no-layout"
        ),
        pytest.param(
            RAW,
            {"layout": "rgb", "width": 16},
            "a 1-D buffer needs layout, width and height",
            id="no-height",
        ),
        pytest.param(
            memoryview(RAW)[::2],
            {},
            "a 1-D buffer needs layout, width and height",
            id="size-before-strides",
        ),
        pytest.param(
            memoryview(bytes(16)).cast("H")[::2],
            {"layout": "gray", "width": 2, "height": 1, "sample_type": "f32"},
            "a 1-D buffer must be contiguous",
            id="strides-before-sample-type",
        ),
        pytest.param(
            memoryview(bytes(8)).cast("H"),
            {
                "layout": "gray",
                "width": 2,
                "height": 2,
                "stride": 1,
                "sample_type": "f32",
            },
            "sample_type f32 does not match the buffer's element type u16",
            id="sample-type-before-stride",
        ),
        pytest.param(
            memoryview(bytes(16)).cast("f"),
            {"layout": "gray", "width": 2, "height": 2, "sample_type": "u8"},
            "sample_type u8 does not match the buffer's element type f32",
            id="f32-as-u8",
        ),
        pytest.param(
            RAW,
            {"layout": "rgb", "width": 16, "height": 16, "stride": 47},
            "stride 47 must be at least the row size 48 and a multiple of the sample "
            "size 1",
            id="stride-too-small",
        ),
        pytest.param(
            bytes(16),
            {
                "layout": "gray",
                "width": 2,
                "height": 2,
                "stride": 5,
                "sample_type": "u16",
            },
            "stride 5 must be at least the row size 4 and a multiple of the sample "
            "size 2",
            id="stride-between-samples",
        ),
        pytest.param(
            b"abc",
            {"layout": "gray", "width": 3, "height": 1, "stride": 2},
            "stride 2 must be at least the row size 3 and a multiple of the sample "
            "size 1",
            id="stride-of-one-row",
        ),
        pytest.param(
            bytes(4),
            {
                "layout": "gray",
                "width": 0,
                "height": 1,
                "stride": 3,
                "sample_type": "u16",
            },
            "stride 3 must be at least the row size 0 and a multiple of the sample "
            "size 2",
            id="stride-before-size",
        ),
        pytest.param(
            RAW,
            {"layout": "rgb", "width": 0, "height": 1},
            "width and height must be positive",
            id="zero-width",
        ),
        pytest.param(
            RAW,
            {"layout": "rgb", "width": 1, "height": 0, "stride": 3},
            "width and height must be positive",
            id="zero-height",
        ),
        pytest.param(
            RAW,
            {"layout": "rgb", "width": 16, "height": 17},
            "a buffer of 768 bytes is too small for a 16x17 u8 rgb image",
            id="too-short",
        ),
        pytest.param(
            bytes(13),
            {
                "layout": "gray",
                "width": 3,
                "height": 2,
                "stride": 8,
                "sample_type": "u16",
            },
            "a buffer of 13 bytes is too small for a 3x2 u16 gray image",
            id="last-row-too-short",
        ),
        pytest.param(
            bytes(4),
            {"layout": "gray", "width": 1, "height": 2**32 - 1, "stride": 2**63},
            "a buffer of 4 bytes is too small for a 1x4294967295 u8 gray image",
            id="size-overflows",
        ),
    ],
)
def test_raw_buffers_are_checked_in_order(
    data: object, kwargs: dict[str, object], message: str
) -> None:
    """A 1-D buffer reports the first of its errors.

    The checks run in this order: the size arguments, the strides, the sample type,
    the stride, the width and height, and the length.
    """
    with pytest.raises(mw.InvalidArgumentError, match=exactly(message)):
        mw.Image.from_buffer(data, **kwargs)


def test_raw_buffers_read_u8_data_as_any_sample_type() -> None:
    """u8 data holds samples of the given type; other elements must be that type."""
    f32 = mw.Image.from_buffer(
        np.array([0.5, 2.0], np.float32).tobytes(),
        layout="gray",
        width=2,
        height=1,
        sample_type="f32",
    )
    assert np.asarray(f32).tolist() == [[0.5, 2.0]]
    u16 = memoryview(np.array([1, 2, 3, 4], np.uint16).tobytes()).cast("H")
    for kwargs in ({}, {"sample_type": "u16"}):
        img = mw.Image.from_buffer(u16, layout="gray", width=2, height=2, **kwargs)
        assert (img.sample_type, np.asarray(img).tolist()) == ("u16", [[1, 2], [3, 4]])
    # the last row needs no padding after it
    rows = mw.Image.from_buffer(
        bytes([1, 2, 3, 0, 4, 5, 6]), layout="gray", width=3, height=2, stride=4
    )
    assert rows.to_bytes() == bytes([1, 2, 3, 4, 5, 6])


def test_one_row_is_read_with_its_own_size_as_the_stride(rgb: mw.Image) -> None:
    """The row stride of one row does not matter: it is neither checked nor kept."""
    data = bytes([1, 2, 3])
    row = mw.Image.from_buffer(
        data, layout="gray", width=3, height=1, stride=1000, copy=False
    )
    assert shares(row, data)
    assert memoryview(row).strides == (3, 1)
    one = memoryview(rgb.crop(x=3, y=2, width=5, height=1))
    two = memoryview(rgb.crop(x=3, y=2, width=5, height=2))
    assert one.strides == two.strides == (64 * 3, 3, 1)
    shared_one = mw.Image.from_buffer(one, copy=False)
    shared_two = mw.Image.from_buffer(two, copy=False)
    for shared in (shared_one, shared_two):
        assert np.shares_memory(np.asarray(shared), np.asarray(rgb))
    assert memoryview(shared_one).strides == (5 * 3, 3, 1)
    assert memoryview(shared_two).strides == (64 * 3, 3, 1)
    base = np.arange(30, dtype=np.uint8)
    for stride in (-7, 0, 1):
        array = np.lib.stride_tricks.as_strided(
            base[10:], shape=(1, 4, 3), strides=(stride, 3, 1)
        )
        assert np.array_equal(np.asarray(mw.Image.from_buffer(array)), array)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_negative_strides_are_copied(dtype: type) -> None:
    """Arrays read backwards along any axis are copied, never shared."""
    base = np.arange(4 * 5 * 3).reshape(4, 5, 3).astype(dtype)
    arrays = [
        base[::-1],
        base[:, ::-1],
        base[:, :, ::-1],
        base[::-1, ::-2, ::-1],
        base[::-1, :, 0],
    ]
    for array in arrays:
        for copy_mode in (None, True):
            img = mw.Image.from_buffer(array, copy=copy_mode)
            assert np.array_equal(np.asarray(img), array)
            assert not np.shares_memory(np.asarray(img), base)
        with pytest.raises(
            mw.InvalidArgumentError, match=exactly(MUTABLE.format("numpy.ndarray"))
        ):
            mw.Image.from_buffer(array, copy=False)


@pytest.mark.parametrize(
    ("make", "kwargs", "error", "message"),
    [
        pytest.param(
            lambda: "text",
            {},
            TypeError,
            "data must be a buffer (bytes, bytearray, memoryview, numpy.ndarray, ...), "
            "not str",
            id="not-a-buffer",
        ),
        pytest.param(
            lambda: np.zeros((2, 2, 1, 1), np.float64),
            {},
            mw.UnsupportedFormatError,
            f'unsupported element format "d" of 8 bytes {ELEMENTS}',
            id="element-before-dimensions",
        ),
        pytest.param(
            lambda: np.zeros((2, 2), np.dtype(f"{SWAPPED}u2")),
            {},
            mw.UnsupportedFormatError,
            f'unsupported element format "{SWAPPED}H" of 2 bytes {ELEMENTS}',
            id="byte-swapped",
        ),
        pytest.param(
            lambda: np.array(5.0),
            {},
            mw.UnsupportedFormatError,
            f'unsupported element format "d" of 8 bytes {ELEMENTS}',
            id="element-before-0d",
        ),
        pytest.param(
            lambda: np.zeros((2, 2, 1, 1), np.uint8),
            {},
            mw.InvalidArgumentError,
            "a buffer must have 1, 2 or 3 dimensions (got 4)",
            id="4d",
        ),
        pytest.param(
            lambda: np.array(5, np.uint8),
            {},
            mw.InvalidArgumentError,
            "a buffer must have 1, 2 or 3 dimensions (got 0)",
            id="0d",
        ),
        pytest.param(
            lambda: np.zeros((2, 2), np.uint8),
            {"width": 2, "sample_type": "u16"},
            mw.InvalidArgumentError,
            "width, height and stride are only for 1-D buffers; the shape of the "
            "buffer gives them",
            id="size-before-sample-type",
        ),
        pytest.param(
            lambda: np.zeros((2, 2), np.uint8),
            {"stride": 2},
            mw.InvalidArgumentError,
            "width, height and stride are only for 1-D buffers; the shape of the "
            "buffer gives them",
            id="stride",
        ),
        pytest.param(
            lambda: np.zeros((2, 2), np.uint8),
            {"sample_type": "u16", "layout": "rgb"},
            mw.InvalidArgumentError,
            "sample_type u16 does not match the buffer's element type u8",
            id="sample-type-before-layout",
        ),
        pytest.param(
            lambda: np.zeros((0, 2, 5), np.uint8),
            {},
            mw.InvalidArgumentError,
            "the last axis must have 1 to 4 channels (got 5)",
            id="channels-before-size",
        ),
        pytest.param(
            lambda: np.zeros((0, 2, 3), np.uint8),
            {"layout": "rgba"},
            mw.InvalidArgumentError,
            "layout rgba needs 4 channels, but the buffer has 3",
            id="layout-before-size",
        ),
        pytest.param(
            lambda: np.zeros((0, 0), np.uint8),
            {},
            mw.InvalidArgumentError,
            "the buffer has no pixels (the height is 0)",
            id="height-before-width",
        ),
        pytest.param(
            lambda: np.zeros((2, 0), np.uint8),
            {},
            mw.InvalidArgumentError,
            "the buffer has no pixels (the width is 0)",
            id="no-width",
        ),
        pytest.param(
            lambda: huge((2**32, 0)),
            {},
            mw.LimitExceededError,
            "the buffer is too large (the height is 4294967296)",
            id="too-high",
        ),
        pytest.param(
            lambda: huge((1, 2**32)),
            {},
            mw.LimitExceededError,
            "the buffer is too large (the width is 4294967296)",
            id="too-wide",
        ),
    ],
)
def test_arrays_are_checked_in_order(
    make: object, kwargs: dict[str, object], error: type[Exception], message: str
) -> None:
    """An array reports the first of its errors, with copy=False too.

    The checks run in this order: the element type, the dimensions, the size
    arguments, the sample type, the channels and layout, the height and the width.
    """
    data = make()  # type: ignore[operator]
    with pytest.raises(error, match=exactly(message)):
        mw.Image.from_buffer(data, **kwargs)
    with pytest.raises(error, match=exactly(message)):
        mw.Image.from_buffer(data, copy=False, **kwargs)


def test_copy_false_reports_the_first_reason() -> None:
    """copy=False reports the first reason why it cannot share a buffer.

    A wrong buffer comes first, then contents that may change, then strides or an
    alignment that need a copy.
    """
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("a 1-D buffer needs layout, width and height"),
    ):
        mw.Image.from_buffer(bytearray(RAW), copy=False)
    reversed_rows = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)[::-1]
    with pytest.raises(
        mw.InvalidArgumentError, match=exactly(MUTABLE.format("numpy.ndarray"))
    ):
        mw.Image.from_buffer(reversed_rows, copy=False)
    rgb = {"layout": "rgb", "width": 16, "height": 16}
    for data, name in (
        (bytearray(RAW), "bytearray"),
        (memoryview(bytearray(RAW)), "memoryview"),
        (memoryview(bytearray(RAW)).toreadonly(), "memoryview"),
    ):
        with pytest.raises(
            mw.InvalidArgumentError, match=exactly(MUTABLE.format(name))
        ):
            mw.Image.from_buffer(data, copy=False, **rgb)
    odd = odd_view(8)
    for view, kwargs in (
        (odd, {"layout": "gray", "width": 2, "height": 2, "sample_type": "u16"}),
        (odd.cast("H", (2, 2)), {}),
    ):
        with pytest.raises(mw.InvalidArgumentError, match=exactly(NEEDS_COPY)):
            mw.Image.from_buffer(view, copy=False, **kwargs)
        img = mw.Image.from_buffer(view, **kwargs)
        assert (img.sample_type, img.to_bytes()) == ("u16", odd.tobytes())
        assert not shares(img, odd)


def test_only_inputs_that_cannot_change_are_shared(rgb: mw.Image) -> None:
    """Only bytes, read-only views of bytes and images are shared.

    Subclasses of bytes and read-only views of mutable buffers are copied.
    """
    view = memoryview(memoryview(RAW)).cast("B", (16, 16, 3))
    assert shares(mw.Image.from_buffer(view, copy=False), RAW)
    image_view = mw.Image.from_buffer(memoryview(rgb), copy=False)
    assert np.shares_memory(np.asarray(image_view), np.asarray(rgb))
    sub = Raw(RAW)
    for data, name in (
        (sub, f"{Raw.__module__}.{Raw.__qualname__}"),
        (memoryview(sub), "memoryview"),
    ):
        img = mw.Image.from_buffer(data, layout="rgb", width=16, height=16)
        assert img.to_bytes() == RAW
        assert not shares(img, sub)
        with pytest.raises(
            mw.InvalidArgumentError, match=exactly(MUTABLE.format(name))
        ):
            mw.Image.from_buffer(data, layout="rgb", width=16, height=16, copy=False)
    pixels = bytearray(RAW)
    copied = mw.Image.from_buffer(
        memoryview(pixels).toreadonly(), layout="rgb", width=16, height=16
    )
    pixels[0] = 99
    assert copied.to_bytes() == RAW


def test_images_keep_their_own_size_and_sample_type(rgb: mw.Image) -> None:
    """Image.from_buffer of an image takes only layout (and an equal sample_type)."""
    for kwargs in ({"width": 2}, {"stride": 3, "sample_type": "u16"}):
        with pytest.raises(
            mw.InvalidArgumentError,
            match=exactly("width, height and stride are only for 1-D buffers"),
        ):
            mw.Image.from_buffer(rgb, **kwargs)
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("sample_type u16 does not match the image's sample type u8"),
    ):
        mw.Image.from_buffer(rgb, sample_type="u16")
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("cannot relabel rgb as rgba: channel counts differ"),
    ):
        mw.Image.from_buffer(rgb, layout="rgba")
    same = mw.Image.from_buffer(rgb, sample_type="u8", copy=False)
    assert np.shares_memory(np.asarray(same), np.asarray(rgb))


def test_buffers_are_held_only_by_images_that_share_them() -> None:
    """Only an image that shares a buffer holds it, until the image is freed.

    A copy lets the buffer go at once, also after an error.
    """
    data = bytearray(RAW)
    mw.Image.from_buffer(data, layout="rgb", width=16, height=16)
    with pytest.raises(mw.InvalidArgumentError):
        mw.Image.from_buffer(data, layout="rgb", width=16, height=17)
    data.extend(b"\0")  # no export is left
    view = memoryview(RAW)
    img = mw.Image.from_buffer(view, layout="rgb", width=16, height=16)
    with pytest.raises(BufferError):
        view.release()
    del img
    view.release()


def test_byte_arguments_are_contiguous_buffers(rgb: mw.Image) -> None:
    """icc_profile and decode take any contiguous buffer, and copy mutable ones."""
    with pytest.raises(
        TypeError, match=exactly("icc_profile must be a bytes-like object, not str")
    ):
        rgb.with_icc_profile("profile")  # type: ignore[arg-type]
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("icc_profile must be a contiguous buffer"),
    ):
        rgb.with_icc_profile(memoryview(b"profile")[::2])
    with pytest.raises(
        mw.InvalidArgumentError, match=exactly("bytes must be a contiguous buffer")
    ):
        mw.decode(memoryview(b"profile")[::2])
    profile = bytearray(b"profile")
    img = rgb.with_icc_profile(profile)
    profile[0] = ord("P")
    assert img.icc_profile == b"profile"
    assert rgb.with_icc_profile(b"").icc_profile == b""
    assert img.with_icc_profile(None).icc_profile is None


#: A template for the Matcher of the buffer tests.
TILE = mw.Image.from_buffer(np.zeros((2, 2), np.uint8))
#: An image to search in the buffer tests.
PLAIN = np.zeros((8, 8), np.uint8)
#: The text of the type error of an argument that takes an image as a buffer.
A_BUFFER = "a buffer (bytes, bytearray, memoryview, numpy.ndarray, ...)"
#: Arguments that read an image from a buffer, and their names.
IMAGE_BUFFERS = [
    pytest.param(lambda v: mw.Image.from_buffer(v), "data", id="Image.from_buffer"),
    pytest.param(lambda v: mw.Matcher([TILE]).find(v), "image", id="Matcher.find"),
    pytest.param(
        lambda v: mw.Matcher([TILE]).find_all(v), "image", id="Matcher.find_all"
    ),
    pytest.param(
        lambda v: compat.match_template(v, PLAIN[:2, :2], compat.TM_SQDIFF),
        "image",
        id="match_template-image",
    ),
    pytest.param(
        lambda v: compat.match_template(PLAIN, v, compat.TM_SQDIFF),
        "templ",
        id="match_template-templ",
    ),
    pytest.param(
        lambda v: compat.match_template(PLAIN, PLAIN[:2, :2], compat.TM_SQDIFF, mask=v),
        "mask",
        id="match_template-mask",
    ),
    pytest.param(lambda v: compat.min_max_loc(v), "src", id="min_max_loc-src"),
    pytest.param(lambda v: compat.min_max_loc(PLAIN, v), "mask", id="min_max_loc-mask"),
]
#: Arguments that read bytes (the contents of a file or a profile) from a buffer.
BYTE_BUFFERS = [
    pytest.param(lambda v: mw.decode(v), "bytes", id="decode"),
    pytest.param(lambda v: TILE.with_icc_profile(v), "icc_profile", id="icc_profile"),
]
#: Buffers of 0 dimensions (a single uint8 value 5).
ZERO_DIMENSIONAL = [
    pytest.param(lambda: np.array(5, np.uint8), id="numpy"),
    pytest.param(lambda: memoryview(np.array(5, np.uint8)), id="memoryview"),
    pytest.param(lambda: ctypes.c_uint8(5), id="ctypes"),
]
#: Values without the buffer protocol, and the names of their types.
NOT_BUFFERS = [
    pytest.param(object(), "object", id="object"),
    pytest.param(5, "int", id="int"),
    pytest.param(5.0, "float", id="float"),
    pytest.param("text", "str", id="str"),
]


class RefusingExporter:
    """An object with the buffer protocol that refuses to give its buffer."""

    def __buffer__(self, flags: int) -> memoryview:
        """Refuse.

        Args:
            flags: The kind of buffer asked for.

        Raises:
            BufferError: Always.

        """
        raise BufferError("no buffer today")


def released_view() -> memoryview:
    """Make a memoryview that was released.

    Returns:
        A memoryview that no longer gives its buffer.

    """
    view = memoryview(b"\0" * 16)
    view.release()
    return view


@pytest.mark.parametrize("make", ZERO_DIMENSIONAL)
@pytest.mark.parametrize(("call", "name"), IMAGE_BUFFERS)
def test_zero_dimensional_images_have_the_wrong_dimensions(
    call: Callable[[object], object], name: str, make: Callable[[], object]
) -> None:
    """A 0-D buffer raises the error of the other wrong numbers of dimensions."""
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("a buffer must have 1, 2 or 3 dimensions (got 0)"),
    ):
        call(make())


def test_bytes_of_any_shape_are_read_in_memory_order(rgb: mw.Image) -> None:
    """Byte arguments read the bytes of any contiguous buffer, 0-D ones too."""
    png = rgb.encode("png")
    assert mw.decode(np.array(png)).same_pixels(rgb)  # 0-D, one item of all the bytes
    assert mw.decode(np.frombuffer(png, np.uint8).reshape(1, -1)).same_pixels(rgb)
    for case in ZERO_DIMENSIONAL:
        (make,) = case.values
        assert rgb.with_icc_profile(make()).icc_profile == b"\x05", case.id
    with pytest.raises(
        mw.UnsupportedFormatError,
        match=exactly("unrecognized image data (expected PNG, JPEG, WebP or BMP)"),
    ):
        mw.decode(np.array(5, np.uint8))


@pytest.mark.parametrize(("value", "type_name"), NOT_BUFFERS)
@pytest.mark.parametrize(("call", "name"), IMAGE_BUFFERS)
def test_values_without_the_buffer_protocol_are_not_images(
    call: Callable[[object], object], name: str, value: object, type_name: str
) -> None:
    """Only a value whose type has no buffer protocol raises the type error."""
    with pytest.raises(
        TypeError, match=exactly(f"{name} must be {A_BUFFER}, not {type_name}")
    ):
        call(value)


@pytest.mark.parametrize(("value", "type_name"), NOT_BUFFERS)
@pytest.mark.parametrize(("call", "name"), BYTE_BUFFERS)
def test_values_without_the_buffer_protocol_are_not_bytes(
    call: Callable[[object], object], name: str, value: object, type_name: str
) -> None:
    """Byte arguments take only values with the buffer protocol."""
    with pytest.raises(
        TypeError, match=exactly(f"{name} must be a bytes-like object, not {type_name}")
    ):
        call(value)


def test_none_is_not_a_buffer() -> None:
    """None is a type error where a buffer is required (an optional mask takes it)."""
    for call, name in (
        (mw.Image.from_buffer, "data"),
        (mw.Matcher([TILE]).find, "image"),
        (lambda v: compat.match_template(v, PLAIN, 0), "image"),
        (lambda v: compat.min_max_loc(v), "src"),
    ):
        with pytest.raises(
            TypeError, match=exactly(f"{name} must be {A_BUFFER}, not NoneType")
        ):
            call(None)  # type: ignore[operator]
    with pytest.raises(
        TypeError, match=exactly("bytes must be a bytes-like object, not NoneType")
    ):
        mw.decode(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        pytest.param(
            released_view,
            ValueError,
            "operation forbidden on released memoryview object",
            id="released",
        ),
        pytest.param(
            RefusingExporter,
            BufferError,
            "no buffer today",
            id="refusing",
            marks=pytest.mark.skipif(
                not hasattr(bytes, "__buffer__"), reason="requires PEP 688"
            ),
        ),
    ],
)
@pytest.mark.parametrize(("call", "name"), IMAGE_BUFFERS + BYTE_BUFFERS)
def test_errors_of_the_exporter_are_kept(
    call: Callable[[object], object],
    name: str,
    make: Callable[[], object],
    error: type[Exception],
    message: str,
) -> None:
    """A buffer that its exporter refuses to give raises the exporter's error."""
    with pytest.raises(error, match=exactly(message)) as caught:
        call(make())
    assert type(caught.value) is error


def test_image_find_takes_images_not_buffers() -> None:
    """Image.find takes its template as a miwake.Image, not as a buffer."""
    wrap = "wrap arrays with miwake.Image.from_buffer"
    with pytest.raises(
        TypeError,
        match=exactly(f"template must be a miwake.Image ({wrap}), not numpy.ndarray"),
    ):
        TILE.find(np.array(5, np.uint8))  # type: ignore[arg-type]


# NumPy views -------------------------------------------------------------------------


def test_asarray_is_a_read_only_view(rgb: mw.Image) -> None:
    """np.asarray(img) does not copy, and the array cannot be written."""
    first = np.asarray(rgb)
    assert first.shape == rgb.shape == (48, 64, 3)
    assert first.dtype == np.uint8
    assert not first.flags.writeable
    assert np.shares_memory(first, np.asarray(rgb))
    with pytest.raises(ValueError, match="read-only"):
        first[0, 0, 0] = 1
    view = memoryview(rgb)
    assert view.readonly
    assert (view.format, view.shape) == ("B", (48, 64, 3))
    assert np.array(rgb).flags.writeable  # np.array copies


def test_crop_is_a_view_of_the_same_pixels(rgb: mw.Image) -> None:
    """A crop shares the pixels of the source image."""
    part = rgb.crop(x=3, y=2, width=5, height=4)
    array = np.asarray(part)
    assert array.shape == (4, 5, 3)
    assert array.strides[0] == 64 * 3
    assert np.shares_memory(array, np.asarray(rgb))
    assert np.array_equal(array, np.asarray(rgb)[2:6, 3:8])
    assert part.copy().same_pixels(part)
    assert not np.shares_memory(np.asarray(part.copy()), np.asarray(rgb))


def test_gray_images_are_two_dimensional() -> None:
    """Gray images have the shape (H, W)."""
    gray = mw.open(
        Path(__file__).resolve().parents[3] / "conformance/images/gray16.png"
    )
    array = np.asarray(gray)
    assert gray.shape == array.shape == (24, 32)
    assert array.dtype == np.dtype("=u2")


# Pillow ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "layout", "sample_type"),
    [
        ("L", "gray", "u8"),
        ("LA", "graya", "u8"),
        ("RGB", "rgb", "u8"),
        ("RGBA", "rgba", "u8"),
        ("I;16", "gray", "u16"),
        ("F", "gray", "f32"),
    ],
)
def test_pillow_round_trip(mode: str, layout: str, sample_type: str) -> None:
    """Pillow images keep their pixels both ways."""
    rng = np.random.default_rng(1)
    rgba = PILImage.fromarray(rng.integers(0, 255, (5, 7, 4), dtype=np.uint8))
    assert rgba.mode == "RGBA"
    pil = rgba.convert(mode) if mode[0] in "LR" else rgba.convert("L").convert(mode)
    img = mw.Image.from_pil(pil)
    assert (img.layout, img.sample_type, img.width, img.height) == (
        layout,
        sample_type,
        7,
        5,
    )
    back = img.to_pil()
    assert back.mode == mode
    assert back.tobytes() == pil.tobytes()


def test_pillow_modes_that_are_expanded_or_refused() -> None:
    """Palette and bilevel images are expanded; CMYK is refused."""
    palette = PILImage.new("P", (4, 3))
    assert mw.Image.from_pil(palette).layout == "rgb"
    assert mw.Image.from_pil(PILImage.new("1", (4, 3))).layout == "gray"
    with pytest.raises(mw.UnsupportedFormatError, match="CMYK"):
        mw.Image.from_pil(PILImage.new("CMYK", (4, 3)))


def test_pillow_premultiplied_and_bgr() -> None:
    """RGBa is premultiplied alpha; BGR images are reordered for Pillow."""
    rgba = PILImage.new("RGBA", (2, 2), (200, 100, 50, 128)).convert("RGBa")
    img = mw.Image.from_pil(rgba)
    assert img.premultiplied
    assert img.to_pil().mode == "RGBa"
    bgr = mw.Image.from_buffer(np.array([[[1, 2, 3]]], np.uint8), layout="bgr")
    assert bgr.to_pil().getpixel((0, 0)) == (3, 2, 1)
    with pytest.raises(mw.UnsupportedFormatError, match="depth"):
        mw.Image.from_buffer(np.zeros((2, 2, 3), np.uint16)).to_pil()


def test_pillow_icc_profile() -> None:
    """The ICC profile goes both ways."""
    pil = PILImage.new("RGB", (2, 2))
    pil.info["icc_profile"] = b"profile"
    img = mw.Image.from_pil(pil)
    assert img.icc_profile == b"profile"
    assert img.to_pil().info["icc_profile"] == b"profile"


@pytest.mark.parametrize(
    ("mode", "layout", "sample_type", "premultiplied", "back"),
    [
        ("L", "gray", "u8", False, "L"),
        ("LA", "graya", "u8", False, "LA"),
        ("La", "graya", "u8", True, "La"),
        ("RGB", "rgb", "u8", False, "RGB"),
        ("RGBA", "rgba", "u8", False, "RGBA"),
        ("RGBa", "rgba", "u8", True, "RGBa"),
        ("I;16", "gray", "u16", False, "I;16"),
        ("I;16L", "gray", "u16", False, "I;16"),
        ("I;16B", "gray", "u16", False, "I;16"),
        ("I;16N", "gray", "u16", False, "I;16"),
        ("F", "gray", "f32", False, "F"),
    ],
)
def test_pillow_modes_that_are_read_directly(
    mode: str, layout: str, sample_type: str, premultiplied: bool, back: str
) -> None:
    """These modes keep their samples both ways.

    16-bit modes of any byte order come back as I;16.
    """
    if sample_type == "f32":
        raw = np.array([0.5, -1.25, 3.0, 1e-3, 7.0, 0.0], np.float32).tobytes()
    else:
        channels = {"gray": 1, "graya": 2, "rgb": 3, "rgba": 4}[layout]
        size = 2 if sample_type == "u16" else 1
        raw = bytes((i * 37 + 11) % 256 for i in range(3 * 2 * channels * size))
    pil = PILImage.frombytes(mode, (3, 2), raw)
    img = mw.Image.from_pil(pil)
    assert (img.layout, img.sample_type, img.premultiplied) == (
        layout,
        sample_type,
        premultiplied,
    )
    assert np.asarray(img).tolist() == np.asarray(pil).tolist()
    again = img.to_pil()
    assert (again.mode, again.size) == (back, (3, 2))
    assert np.asarray(again).tolist() == np.asarray(pil).tolist()


def test_pillow_modes_that_are_converted_first() -> None:
    """1, P, PA and RGBX are converted with Pillow first."""
    rng = np.random.default_rng(2)
    rgba = PILImage.fromarray(rng.integers(0, 255, (2, 3, 4), dtype=np.uint8))
    for mode, target, layout in (
        ("1", "L", "gray"),
        ("P", "RGBA", "rgba"),
        ("PA", "RGBA", "rgba"),
        ("RGBX", "RGB", "rgb"),
    ):
        pil = rgba.convert(mode)
        img = mw.Image.from_pil(pil)
        assert (img.layout, img.sample_type, img.premultiplied) == (layout, "u8", False)
        assert img.to_bytes() == pil.convert(target).tobytes()
    palette = PILImage.new("P", (3, 2))
    palette.putpalette([0, 0, 0, 255, 0, 0] + [0] * (256 * 3 - 6))
    palette.putpixel((1, 0), 1)
    img = mw.Image.from_pil(palette)
    assert (img.layout, img.to_bytes()) == ("rgb", palette.convert("RGB").tobytes())
    palette.info["transparency"] = 0
    img = mw.Image.from_pil(palette)
    assert (img.layout, img.to_bytes()) == ("rgba", palette.convert("RGBA").tobytes())


@pytest.mark.parametrize(
    ("mode", "pixels", "transparency", "layout"),
    [
        ("1", b"\x40", 0, "graya"),
        ("1", b"\x40", 1, "graya"),
        ("L", bytes([77, 82]), 77, "graya"),
        ("RGB", bytes([10, 20, 30, 10, 20, 31]), (10, 20, 30), "rgba"),
    ],
)
def test_from_pil_png_transparency(
    tmp_path: Path,
    mode: str,
    pixels: bytes,
    transparency: int | tuple[int, int, int],
    layout: str,
) -> None:
    """A PNG color key expands to the same alpha channel as in miwake.open."""
    path = tmp_path / "transparent.png"
    PILImage.frombytes(mode, (2, 1), pixels).save(path, transparency=transparency)
    with PILImage.open(path) as pil:
        assert pil.mode == mode
        img = mw.Image.from_pil(pil)
    assert img.layout == layout
    assert img.same_pixels(mw.open(path))


def test_from_pil_keeps_existing_alpha() -> None:
    """A transparency key does not override an explicit alpha channel."""
    for mode, color, transparency, layout in (
        ("LA", (0, 128), 0, "graya"),
        ("RGBA", (0, 0, 0, 128), (0, 0, 0), "rgba"),
    ):
        pil = PILImage.new(mode, (3, 2), color)
        pil.info["transparency"] = transparency
        img = mw.Image.from_pil(pil)
        assert (img.layout, img.to_bytes()) == (layout, pil.tobytes())


def test_pillow_quantized_rgba_palette_keeps_alpha() -> None:
    """Quantization stores alpha in the palette without a transparency key."""
    rgba = PILImage.new("RGBA", (2, 1))
    rgba.putdata([(255, 0, 0, 0), (0, 255, 0, 255)])
    palette = rgba.quantize(colors=2, method=PILImage.Quantize.FASTOCTREE)
    assert palette.mode == "P"
    assert palette.palette is not None and palette.palette.mode == "RGBA"
    assert "transparency" not in palette.info
    img = mw.Image.from_pil(palette)
    assert img.layout == "rgba"
    assert img.to_pil().tobytes() == palette.convert("RGBA").tobytes()


@pytest.mark.parametrize("mode", ["CMYK", "YCbCr", "I", "LAB", "HSV"])
def test_pillow_modes_that_are_refused(mode: str) -> None:
    """Modes that miwake has no layout for must be converted by the caller."""
    message = (
        f'Pillow mode "{mode}" is not supported; convert it first '
        '(for example im.convert("RGB"))'
    )
    with pytest.raises(mw.UnsupportedFormatError, match=exactly(message)):
        mw.Image.from_pil(PILImage.new(mode, (3, 2)))


def test_pillow_icc_profile_is_non_empty_bytes() -> None:
    """Only a non-empty bytes object in info is taken as the ICC profile.

    to_pil adds no profile when the image has none.
    """
    for icc in (b"", "profile", None, bytearray(b"profile")):
        pil = PILImage.new("RGB", (3, 2))
        pil.info["icc_profile"] = icc
        assert mw.Image.from_pil(pil).icc_profile is None
    plain = mw.Image.from_pil(PILImage.new("RGB", (3, 2)))
    assert "icc_profile" not in plain.to_pil().info


def assert_to_pil_copy(img: mw.Image, mode: str, expected: bytes) -> None:
    """Check the pixels and profile, then write through Pillow's pixel access."""
    img = img.with_icc_profile(b"profile")
    original = img.to_bytes()
    pil = img.to_pil()
    assert (pil.mode, pil.size) == (mode, (img.width, img.height))
    assert pil.tobytes() == expected
    assert pil.info["icc_profile"] == b"profile"
    pixels = pil.load()
    assert pixels[0, 0] != pixels[1, 0]
    pixels[0, 0] = pixels[1, 0]
    assert pixels[0, 0] == pixels[1, 0]
    assert img.to_bytes() == original


@pytest.mark.parametrize(
    ("layout", "premultiplied", "mode", "order"),
    [
        ("gray", False, "L", [0]),
        ("gray", True, "L", [0]),
        ("graya", False, "LA", [0, 1]),
        ("graya", True, "La", [0, 1]),
        ("rgb", False, "RGB", [0, 1, 2]),
        ("rgb", True, "RGB", [0, 1, 2]),
        ("rgba", False, "RGBA", [0, 1, 2, 3]),
        ("rgba", True, "RGBa", [0, 1, 2, 3]),
        ("bgr", False, "RGB", [2, 1, 0]),
        ("bgr", True, "RGB", [2, 1, 0]),
        ("bgra", False, "RGBA", [2, 1, 0, 3]),
        ("bgra", True, "RGBa", [2, 1, 0, 3]),
    ],
)
def test_to_pil_modes_of_u8_images(
    layout: str, premultiplied: bool, mode: str, order: list[int]
) -> None:
    """u8 images get the Pillow mode of their layout.

    BGR is reordered to RGB, and only images with alpha use the premultiplied modes.
    """
    array = (np.arange(2 * 3 * len(order)).reshape(2, 3, len(order)) * 7 + 1).astype(
        np.uint8
    )
    data = array[:, :, 0] if layout == "gray" else array
    img = mw.Image.from_buffer(data, layout=layout).with_premultiplied(premultiplied)
    assert_to_pil_copy(img, mode, array[:, :, order].tobytes())


def test_to_pil_of_u16_and_f32_images() -> None:
    """Only gray u16 and f32 images have a Pillow mode (I;16 and F)."""
    u16 = np.arange(6, dtype=np.uint16).reshape(2, 3) * 4000 + 1
    f32 = np.array([[0.5, -1.25, 3.0], [1e-3, 7.0, 0.0]], np.float32)
    for premultiplied in (False, True):
        gray16 = mw.Image.from_buffer(u16).with_premultiplied(premultiplied)
        assert_to_pil_copy(gray16, "I;16", u16.astype("<u2").tobytes())
        gray32 = mw.Image.from_buffer(f32).with_premultiplied(premultiplied)
        assert_to_pil_copy(gray32, "F", f32.tobytes())
    for sample_type, dtype in (("u16", np.uint16), ("f32", np.float32)):
        for layout, channels in (
            ("graya", 2),
            ("rgb", 3),
            ("rgba", 4),
            ("bgr", 3),
            ("bgra", 4),
        ):
            img = mw.Image.from_buffer(np.zeros((2, 3, channels), dtype), layout=layout)
            message = (
                f"Pillow has no mode for {layout} {sample_type} images; "
                'convert with depth(type="u8") first'
            )
            with pytest.raises(mw.UnsupportedFormatError, match=exactly(message)):
                img.to_pil()


def test_to_pil_of_a_view(rgb: mw.Image) -> None:
    """A crop with padded rows gives a Pillow image of its own pixels."""
    part = rgb.crop(x=3, y=2, width=5, height=4)
    assert_to_pil_copy(part, "RGB", part.to_bytes())
    bgr = mw.Image.from_buffer(part, layout="bgr")
    assert_to_pil_copy(bgr, "RGB", np.asarray(part)[:, :, ::-1].tobytes())


def test_to_pil_passes_packed_images_directly(
    rgb: mw.Image, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pillow receives the image itself and can request bytes on older versions."""
    frombytes = PILImage.frombytes
    inputs: list[object] = []

    def bytes_only(mode: str, size: tuple[int, int], data: object) -> PILImage.Image:
        inputs.append(data)
        if not isinstance(data, bytes):
            raise TypeError("expected bytes")
        return frombytes(mode, size, data)

    monkeypatch.setattr(PILImage, "frombytes", bytes_only)
    assert rgb.to_pil().tobytes() == rgb.to_bytes()
    assert inputs == [rgb, rgb.to_bytes()]

    inputs.clear()
    part = rgb.crop(x=3, y=2, width=5, height=4)
    assert part.to_pil().tobytes() == part.to_bytes()
    assert inputs == [part.to_bytes()]

    inputs.clear()
    bgr = part.relabel("bgr")
    expected = np.asarray(part)[:, :, ::-1].tobytes()
    assert bgr.to_pil().tobytes() == expected
    assert isinstance(inputs[0], mw.Image)
    assert inputs[0].layout == "rgb"
    assert inputs[0].to_bytes() == expected


class Info(dict):
    """The info of FakePillow, which logs the keys that are looked up."""

    def __init__(self, log: list[str], owner: str, items: dict[str, object]) -> None:
        """Make the info of an image.

        Args:
            log: List to append the lookups to.
            owner: Name of the image in the log.
            items: The entries.

        """
        super().__init__(items)
        self.log = log
        self.owner = owner

    def __contains__(self, key: object) -> bool:
        """Log `key in info`.

        Returns:
            Whether the key is in the info.

        """
        self.log.append(f"{key} in {self.owner}.info")
        return super().__contains__(key)

    def __getitem__(self, key: str) -> object:
        """Log `info[key]`.

        Returns:
            The value of the key.

        """
        self.log.append(f"{self.owner}.info[{key!r}]")
        return super().__getitem__(key)


class FakePillow:
    """An object with the attributes from_pil reads, which logs every access."""

    def __init__(
        self,
        log: list[str],
        name: str,
        mode: str,
        info: dict[str, object],
        data: object = b"\x01\x02",
        converted: FakePillow | None = None,
    ) -> None:
        """Make a 2x1 image.

        Args:
            log: List to append the accesses to.
            name: Name of the image in the log.
            mode: The Pillow mode.
            info: Entries of the info dict.
            data: What tobytes returns.
            converted: What convert returns.

        """
        self.log = log
        self.name = name
        self._mode = mode
        self._info = Info(log, name, info)
        self.data = data
        self.converted = converted

    @property
    def mode(self) -> str:
        """The Pillow mode."""
        self.log.append(f"{self.name}.mode")
        return self._mode

    @property
    def info(self) -> Info:
        """The info dict."""
        self.log.append(f"{self.name}.info")
        return self._info

    @property
    def size(self) -> tuple[int, int]:
        """The size, always 2x1."""
        self.log.append(f"{self.name}.size")
        return (2, 1)

    def tobytes(self) -> object:
        """The samples.

        Returns:
            The data given to the constructor.

        """
        self.log.append(f"{self.name}.tobytes()")
        return self.data

    def convert(self, mode: str) -> FakePillow | None:
        """Convert to another mode.

        Returns:
            The image given to the constructor as converted.

        """
        self.log.append(f"{self.name}.convert({mode!r})")
        return self.converted


@pytest.mark.parametrize("im", [None, 123])
def test_from_pil_rejects_objects_without_mode(im: object) -> None:
    """The type error names the argument and the type received."""
    message = f"im must be a PIL.Image.Image, not {type(im).__name__}"
    with pytest.raises(TypeError, match=exactly(message)):
        mw.Image.from_pil(im)


@pytest.mark.parametrize("error", [AttributeError, RuntimeError])
def test_from_pil_propagates_mode_errors(error: type[Exception]) -> None:
    """A mode property can raise its own exception."""

    class BrokenImage:
        @property
        def mode(self) -> str:
            raise error("cannot read mode")

    with pytest.raises(error, match=exactly("cannot read mode")):
        mw.Image.from_pil(BrokenImage())


def test_from_pil_reads_the_attributes_in_order() -> None:
    """from_pil reads the attributes of a Pillow image in a fixed order.

    It reads the mode and info, converts when needed, reads the size and bytes of the
    converted image, and takes the ICC profile from the original image.
    """
    log: list[str] = []
    for mode, transparency, target, layout, data in (
        ("P", 0, "RGBA", "rgba", bytes(8)),
        ("1", 0, "LA", "graya", bytes(4)),
        ("L", 0, "LA", "graya", bytes(4)),
        ("RGB", (0, 0, 0), "RGBA", "rgba", bytes(8)),
    ):
        converted = FakePillow(log, "dst", target, {"icc_profile": b"dst"}, data)
        info = {"transparency": transparency, "icc_profile": b"src"}
        img = mw.Image.from_pil(FakePillow(log, "src", mode, info, converted=converted))
        assert (img.layout, img.to_bytes(), img.icc_profile) == (layout, data, b"src")
        assert log == [
            "src.mode",
            "src.info",
            "transparency in src.info",
            f"src.convert({target!r})",
            "dst.size",
            "dst.tobytes()",
            "src.info['icc_profile']",
        ]
        log.clear()
    img = mw.Image.from_pil(FakePillow(log, "l", "L", {}, bytearray(b"\x05\x06")))
    assert (img.layout, img.to_bytes(), img.icc_profile) == ("gray", b"\x05\x06", None)
    assert log == [
        "l.mode",
        "l.info",
        "transparency in l.info",
        "l.size",
        "l.tobytes()",
        "l.info['icc_profile']",
    ]
    log.clear()
    with pytest.raises(mw.UnsupportedFormatError, match='"CMYK"'):
        mw.Image.from_pil(FakePillow(log, "cmyk", "CMYK", {}))
    assert log == ["cmyk.mode", "cmyk.info", "transparency in cmyk.info"]
    swapped = "I;16B" if sys.byteorder == "little" else "I;16L"
    with pytest.raises(
        mw.InvalidArgumentError, match=exactly("the Pillow image has too few bytes")
    ):
        mw.Image.from_pil(FakePillow(log, "u16", swapped, {}, b"\x01"))
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly("a buffer of 1 bytes is too small for a 2x1 u8 gray image"),
    ):
        mw.Image.from_pil(FakePillow(log, "l", "L", {}, b"\x01"))


def test_to_pil_imports_pillow_when_first_used() -> None:
    """to_pil imports PIL.Image when it is first used, and keeps the module.

    Without Pillow it raises ImportError.
    """
    code = textwrap.dedent(
        """
        import sys
        sys.modules["PIL.Image"] = None
        import miwake as mw
        img = mw.Image.from_buffer(bytes(1), layout="gray", width=1, height=1)
        try:
            img.to_pil()
        except ImportError as e:
            print(type(e).__name__, "|", e, "|", type(e.__cause__).__name__)
        del sys.modules["PIL.Image"]
        print(img.to_pil().mode)
        sys.modules["PIL.Image"] = None
        print(img.to_pil().mode)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == [
        (
            "ImportError | Image.to_pil needs Pillow (pip install pillow) "
            "| ModuleNotFoundError"
        ),
        "L",
        "L",
    ]


# Files -------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["png", "bmp", "webp"])
def test_lossless_files_keep_the_pixels(
    rgba: mw.Image, tmp_path: Path, fmt: str
) -> None:
    """Lossless formats read back the same pixels, from files and from bytes."""
    path = tmp_path / f"out.{fmt}"
    rgba.save(path)
    assert mw.open(path).same_pixels(rgba)
    assert mw.open(str(path)).same_pixels(rgba)
    another = tmp_path / f"another.{fmt}"
    rgba.save(another, sync_new_file=False)
    assert another.read_bytes() == path.read_bytes()
    rgba.save(another, sync_new_file=False)
    assert mw.open(another).same_pixels(rgba)
    data = rgba.encode(fmt)
    assert mw.decode(data).same_pixels(rgba)
    assert mw.decode(bytearray(data)).same_pixels(rgba)
    assert mw.decode(memoryview(data)).same_pixels(rgba)


def test_jpeg_and_open_options(rgb: mw.Image, tmp_path: Path) -> None:
    """JPEG takes a quality; open can read gray and refuse large images."""
    path = tmp_path / "out.jpg"
    rgb.save(path, quality=95)
    again = mw.open(path)
    assert (again.width, again.height, again.layout) == (64, 48, "rgb")
    assert mw.open(path, gray=True).layout == "gray"
    with pytest.raises(mw.LimitExceededError):
        mw.open(path, limit_pixels=100)
    rgb.save(tmp_path / "out.bin", format="png")
    assert mw.open(tmp_path / "out.bin").same_pixels(rgb)


def test_io_errors(tmp_path: Path) -> None:
    """Missing files raise IoError.FileNotFoundError, also the built-in one."""
    with pytest.raises(mw.IoError.FileNotFoundError) as info:
        mw.open(tmp_path / "missing.png")
    assert isinstance(info.value, FileNotFoundError)
    assert isinstance(info.value, mw.IoError)
    assert isinstance(info.value, OSError)
    assert info.value.errno is not None
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 20)
    with pytest.raises(mw.DecodeError):
        mw.open(broken)
    with pytest.raises(mw.UnsupportedFormatError):
        mw.decode(b"not an image at all")


# Values ------------------------------------------------------------------------------


def test_images_are_immutable_and_copy_to_themselves(rgb: mw.Image) -> None:
    """Images have no setters; copy and deepcopy return the same object."""
    with pytest.raises(AttributeError):
        rgb.width = 3  # type: ignore[misc]
    assert copy.copy(rgb) is rgb
    assert copy.deepcopy(rgb) is rgb
    assert repr(rgb) == "<miwake.Image 64x48 rgb u8>"


@pytest.mark.parametrize("fixture", ["rgb", "rgba"])
def test_pickle_keeps_everything(fixture: str, request: pytest.FixtureRequest) -> None:
    """Pickling keeps the pixels, format, labels and ICC profile."""
    img: mw.Image = request.getfixturevalue(fixture)
    img = img.premultiply().with_color_space("linear").with_icc_profile(b"icc")
    again = pickle.loads(pickle.dumps(img))
    assert again.same_pixels(img)
    assert (again.premultiplied, again.color_space, again.icc_profile) == (
        img.premultiplied,
        "linear",
        b"icc",
    )
    assert _miwake._image_from_state.__module__ == "miwake._miwake"
    f32 = img.depth("f32")
    assert pickle.loads(pickle.dumps(f32)).same_pixels(f32)


def test_premultiplied_metadata_requires_alpha(rgb: mw.Image) -> None:
    marked = rgb.with_premultiplied(True)
    assert not marked.premultiplied
    assert not pickle.loads(pickle.dumps(marked)).premultiplied
    restored = _miwake._image_from_state(2, 1, "gray", "u8", "srgb", True, None, b"ab")
    assert not restored.premultiplied
    assert restored.to_bytes() == b"ab"


def test_pickled_state_is_checked_in_order(rgb: mw.Image) -> None:
    """The state of a pickled image is checked from the layout to the ICC profile.

    It shares its bytes and keeps an empty ICC profile.
    """
    assert pickle.loads(pickle.dumps(rgb)).icc_profile is None
    data = b"ab"
    state: list[object] = [2, 1, "gray", "u8", "srgb", False, None, data]
    img = _miwake._image_from_state(*state)
    assert (img.layout, img.width, img.height, img.icc_profile) == ("gray", 2, 1, None)
    assert shares(img, data)
    empty = _miwake._image_from_state(*state[:6], b"", data)
    assert empty.icc_profile == b""
    # wrong values are set from the last one checked to the first
    for index, value, error, message in (
        (6, "nope", TypeError, "icc_profile must be a bytes-like object, not str"),
        (5, "nope", TypeError, "premultiplied must be a bool, not str"),
        (
            4,
            "nope",
            mw.InvalidArgumentError,
            'color_space must be one of "srgb", "linear", "unknown" (got "nope")',
        ),
        (
            7,
            b"a",
            mw.InvalidArgumentError,
            "a buffer of 1 bytes is too small for a 2x1 u8 gray image",
        ),
        (
            3,
            "u9",
            mw.InvalidArgumentError,
            'sample_type must be one of "u8", "u16", "f32" (got "u9")',
        ),
        (1, "nope", TypeError, "height must be an int, not str"),
        (0, "nope", TypeError, "width must be an int, not str"),
        (
            2,
            "nope",
            mw.InvalidArgumentError,
            (
                'layout must be one of "gray", "graya", "rgb", "rgba", "bgr", "bgra" '
                '(got "nope")'
            ),
        ),
    ):
        state[index] = value
        with pytest.raises(error, match=exactly(message)):
            _miwake._image_from_state(*state)


def test_pickle_of_the_value_classes() -> None:
    """Rect, Match, Histogram and ChannelStats pickle and compare by value."""
    values = [
        mw.Rect(1, 2, 3, 4),
        mw.Match(1, 2, 3, 4, 0.5, template="ok", index=2),
        mw.Histogram(2, [[1, 2], [3, 4]]),
        mw.ChannelStats(0.0, 1.0, 0.5, 0.25, 0.5),
    ]
    for value in values:
        assert pickle.loads(pickle.dumps(value)) == value


def test_rect() -> None:
    """Rect unpacks as a tuple and has derived values."""
    r = mw.Rect(1, 2, 3, 4)
    x, y, w, h = r
    assert (x, y, w, h) == (1, 2, 3, 4)
    assert (r.right, r.bottom, r.area, r.center) == (4, 6, 12, (2.5, 4.0))
    assert r == mw.Rect(1, 2, 3, 4)
    assert hash(r) == hash(mw.Rect(1, 2, 3, 4))
    assert repr(r) == "Rect(x=1, y=2, width=3, height=4)"


def test_type_errors_are_built_in() -> None:
    """Arguments of a wrong type raise TypeError, values out of range miwake errors."""
    img = mw.Image.from_buffer(RAW, layout="rgb", width=16, height=16)
    with pytest.raises(TypeError, match="width"):
        img.resize(width="8")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        img.resize(widht=8)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="bool"):
        img.gamma(True)
    with pytest.raises(mw.InvalidArgumentError, match="filter"):
        img.resize(width=8, filter="sinc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        img.resize(width=0)
    assert img.find(img, deadline=timedelta(seconds=10)) is not None
