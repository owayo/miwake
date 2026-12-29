"""Conversion errors use the integer bounds of each generated operation."""

from collections.abc import Callable

import miwake as mw
import pytest

U32_MAX = 2**32 - 1


@pytest.mark.parametrize(
    ("call", "name", "lo", "hi", "value"),
    [
        (lambda i, n: i.encode("jpeg", quality=n), "quality", 1, 100, 300),
        (lambda i, n: i.encode("png", compression=n), "compression", 0, 9, 300),
        (lambda i, n: i.save("out.jpg", quality=n), "quality", 1, 100, -1),
        (lambda i, n: i.save("out.png", compression=n), "compression", 0, 9, -1),
        (lambda i, n: i.histogram(bins=n), "bins", 1, 1048576, -1),
        (lambda i, n: i.histogram(bins=n), "bins", 1, 1048576, 2**200),
        (lambda i, n: i.color_at(0, 0, levels=n), "levels", 2, 256, -1),
        (lambda i, n: i.color_name_at(0, 0, levels=n), "levels", 2, 256, -1),
        (
            lambda i, n: i.color_run_length(0, 0, 1, "red", levels=n),
            "levels",
            2,
            256,
            -1,
        ),
    ],
)
def test_image_integer_bounds(
    rgb: mw.Image,
    call: Callable[[mw.Image, int], object],
    name: str,
    lo: int,
    hi: int,
    value: int,
) -> None:
    """Report both ends, including for values too large for i128."""
    with pytest.raises(mw.InvalidArgumentError) as exc:
        call(rgb, value)
    assert str(exc.value) == f"{name} must be between {lo} and {hi} (got {value})"


@pytest.mark.parametrize(
    ("call", "name", "lo"),
    [
        (lambda i: i.posterize(-1), "levels", 2),
        (lambda i: i.draw_rect((0, 0, 1, 1), [1.0], thickness=-1), "thickness", 1),
        (lambda i: i.draw_circle((0, 0), -1, [1.0]), "radius", 1),
        (lambda i: i.draw_circle((0, 0), 1, [1.0], thickness=-1), "thickness", 1),
        (lambda i: i.resize(width=-1), "width", 1),
        (lambda i: i.resize(height=-1), "height", 1),
        (lambda i: i.crop(0, 0, -1, 1), "width", 0),
    ],
)
def test_image_and_pipeline_integer_bounds(
    rgb: mw.Image,
    call: Callable[[mw.Image | mw.Pipeline], object],
    name: str,
    lo: int,
) -> None:
    """Use the same range on both receivers, preserving undeclared bounds."""
    for receiver in (rgb, mw.Pipeline()):
        with pytest.raises(mw.InvalidArgumentError) as exc:
            call(receiver)
        assert str(exc.value) == f"{name} must be between {lo} and {U32_MAX} (got -1)"


def test_integer_conversion_leaves_validation_to_the_operation(rgb: mw.Image) -> None:
    """Keep the codec's own error for values representable in Rust."""
    with pytest.raises(mw.InvalidArgumentError) as exc:
        rgb.encode("jpeg", quality=101)
    assert str(exc.value) == "JPEG quality must be 1 to 100 (got 101)"
    # Other formats ignore JPEG quality once converted to u8.
    assert rgb.encode("png", quality=101) == rgb.encode("png")
    with pytest.raises(TypeError, match="quality must be an int"):
        rgb.encode("jpeg", quality=True)
