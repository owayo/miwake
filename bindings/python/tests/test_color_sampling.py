"""Region color sampling, palette order and vertical image composition."""

import miwake as mw
import numpy as np
import pytest


def test_region_mean_ignores_alpha_and_clips_in_view_coordinates() -> None:
    """Read straight RGB from the intersection with a cropped view."""
    pixels = np.zeros((3, 6, 4), dtype=np.uint8)
    pixels[1, 2] = [10, 60, 30, 0]  # B, G, R, A
    pixels[1, 3] = [11, 71, 51, 255]
    view = mw.Image.from_buffer(pixels, layout="bgra").crop(x=2, y=1, width=2, height=1)
    assert view.get_pixel_color(0, 0) == "#1E3C0A"
    assert view.get_pixel_color(-1, -1, width=4, height=3) == "#28410A"
    assert view.get_pixel_color(2, 0) == ""
    assert view.get_pixel_color(0, 0, width=0) == ""
    assert view.get_pixel_color_label(0, 0, height=-1, quiet=True) == ""


def test_quantization_follows_the_floored_mean() -> None:
    """Round the region mean to the selected channel levels."""
    image = mw.Image.from_buffer(np.array([[127, 128]], dtype=np.uint8))
    assert image.get_pixel_color(0, 0, width=2) == "#7F7F7F"
    assert image.get_pixel_color(0, 0, width=2, levels=2) == "#000000"
    assert image.get_pixel_color(1, 0, levels=2) == "#FFFFFF"
    assert image.get_pixel_color(0, 0, levels=4) == "#555555"
    assert image.get_pixel_color_label(0, 0, levels=2) == "black"
    for invalid in (1, 257):
        with pytest.raises(mw.InvalidArgumentError, match="levels"):
            image.get_pixel_color(0, 0, levels=invalid)
        with pytest.raises(mw.InvalidArgumentError, match="levels"):
            image.get_pixel_color_label(0, 0, levels=invalid, quiet=True)


def test_nearest_name_and_tie_order() -> None:
    """Resolve equidistant colors in the order of the active palette."""
    image = mw.Image.from_buffer(
        np.array([[[0, 0, 64], [240, 128, 128], [50, 205, 50]]], dtype=np.uint8)
    )
    assert [image.get_pixel_color_label(x, 0) for x in range(3)] == [
        "black",
        "lightcoral",
        "limegreen",
    ]
    custom = {"dark blue": (0, 0, 128), "off": (0, 0, 0)}
    assert image.get_pixel_color_label(0, 0, palette=custom) == "dark blue"
    assert (
        image.get_pixel_color_label(0, 0, palette=dict(reversed(custom.items())))
        == "off"
    )
    with pytest.raises(mw.InvalidArgumentError, match="palette"):
        image.get_pixel_color_label(0, 0, palette={})
    with pytest.raises(mw.InvalidArgumentError):
        image.get_pixel_color_label(0, 0, palette={"red": (300, 0, 0)})


def test_wide_and_premultiplied_samples() -> None:
    """Interpret wide samples and premultiplied colors in straight 8-bit RGB."""
    gray = mw.Image.from_buffer(np.array([[32896]], dtype=np.uint16))
    assert gray.get_pixel_color(0, 0) == "#808080"
    gray = mw.Image.from_buffer(np.array([[0.25]], dtype=np.float32))
    assert gray.get_pixel_color(0, 0) == "#404040"
    rgba = mw.Image.from_buffer(np.array([[[128, 0, 0, 128]]], dtype=np.uint8))
    assert rgba.with_premultiplied(True).get_pixel_color(0, 0) == "#FF0000"


def test_vertical_join_pads_short_rows_and_converts_channels() -> None:
    """Keep source order and fill unused columns with black."""
    gray = mw.Image.from_buffer(np.array([[64, 192]], dtype=np.uint8))
    blue = mw.Image.from_buffer(
        np.array([[[255, 0, 0, 0]]], dtype=np.uint8), layout="bgra"
    )
    result = mw.vertical_join([gray, blue])
    assert result.layout == "rgb"
    assert np.asarray(result).tolist() == [
        [[64, 64, 64], [192, 192, 192]],
        [[0, 0, 255], [0, 0, 0]],
    ]
    with pytest.raises(mw.InvalidArgumentError):
        mw.vertical_join([])

    gray = gray.with_icc_profile(b"profile")
    blue = blue.with_icc_profile(b"profile")
    assert mw.vertical_join([blue, blue]).icc_profile == b"profile"
    for pair in ([blue, gray], [gray, blue]):
        assert mw.vertical_join(pair).icc_profile is None
