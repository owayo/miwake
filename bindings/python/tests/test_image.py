"""Image: buffers and their copy rules, NumPy views, Pillow, files and pickling."""

from __future__ import annotations

import copy
import pickle
from datetime import timedelta
from pathlib import Path

import miwake as mw
import numpy as np
import pytest
from miwake import _miwake
from PIL import Image as PILImage

RAW = bytes(range(256)) * 3  # 16x16 RGB


def shares(image: mw.Image, data: object) -> bool:
    """Whether an image uses the memory of a buffer.

    Args:
        image: The image.
        data: A buffer.

    Returns:
        True when the pixels of the image are in the buffer's memory.

    """
    return bool(np.shares_memory(np.asarray(image), np.frombuffer(data, np.uint8)))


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
