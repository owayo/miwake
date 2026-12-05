"""Row color sampling on Pillow images without copying the whole frame."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

from miwake._miwake import Image, InvalidArgumentError

if TYPE_CHECKING:
    from PIL.Image import Image as PillowImage


# An off-image coordinate on any nonempty Image has the empty label.
_OUTSIDE = Image.from_buffer(b"\0", width=1, height=1, layout="gray")


def _coordinate(value: int) -> int:
    if isinstance(value, bool):
        raise TypeError("expected an integer coordinate")
    value = index(value)
    if not -(2**31) <= value < 2**31:
        raise InvalidArgumentError("coordinate is outside the signed 32-bit range")
    return value


def color_run_length(
    image: PillowImage,
    x: int,
    y: int,
    length: int,
    color: str,
    *,
    invert: bool = False,
    levels: int = 256,
    palette: dict[str, tuple[int, int, int]] | None = None,
) -> int:
    """Count a horizontal color run using Pillow's RGB values.

    Start at (x, y) and count up to length pixels to the right. With invert=True,
    stop at the first pixel of the given color. Palette order, levels and off-image
    coordinates follow Image.color_run_length. Read only the requested part of the row.

    Returns:
        The number of consecutive pixels that satisfy the condition.

    """
    x, y = _coordinate(x), _coordinate(y)
    left, right = max(0, x), min(image.width, x + index(length))
    if left >= right or not 0 <= y < image.height:
        return _OUTSIDE.color_run_length(
            0, -1, length, color, invert=invert, levels=levels, palette=palette
        )

    if x == left and image.mode == "RGB":
        # For an immediately failing condition Pillow only needs to read one pixel.
        pixel = image.getpixel((x, y))
        assert isinstance(pixel, tuple)  # RGB mode
        first = Image.from_buffer(bytes(pixel), width=1, height=1, layout="rgb")
        count = first.color_run_length(
            0, 0, length, color, invert=invert, levels=levels, palette=palette
        )
        if count == 0 or length == 1:
            return count

    strip = image.crop((left, y, right, y + 1))
    if strip.mode != "RGB":
        strip = strip.convert("RGB")
    row = Image.from_buffer(strip.tobytes(), width=strip.width, height=1, layout="rgb")
    return row.color_run_length(
        x - left, 0, length, color, invert=invert, levels=levels, palette=palette
    )
