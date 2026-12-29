"""Type-check the wheel with mypy and pyright. Never run these calls."""

# mypy: warn_unused_ignores=True
# pyright: reportUnnecessaryTypeIgnoreComment=error

from typing import SupportsIndex, assert_type

import miwake as mw
import numpy as np

img = mw.Image.from_buffer(np.zeros((8, 8), np.uint8))
x = np.int64(2)
box = (x, np.uint8(0), np.int32(4), np.int16(4))
factor = np.float32(2)
crop = img.crop(*box)
img.gamma(factor, channels=np.uint8(1))
mw.Pipeline().crop(*box).gamma(factor)
img.find(crop, roi=box, deadline=factor)
img.draw_circle((x, x), x, [np.float32(1)])
img.curves([(0, 0), (np.float32(1), np.float32(1))])

# A saved dictionary must keep working even though dict is invariant in its values.
black = {"black": (0, 0, 0)}
rgb = (np.uint8(255), np.uint8(0), np.uint8(0))
red = {"red": rgb}
img.color_name_at(x, 0, palette=black)
img.color_name_at(x, 0, palette=red)
assert_type(img.count_color(box, rgb, rgb), int)

rect = mw.Rect(*box)
hit = mw.Match(*box, np.float32(0.5), template=x, index=x)
mw.LineRegion(box)
assert_type(rect.center_pixel, tuple[int, int])
assert_type(hit.x + 1, int)
assert_type(hit.score, float)


def check_index(value: SupportsIndex) -> None:
    # __index__ alone is sufficient, even for a floating-point argument.
    img.gamma(value)


# If either call becomes valid, both checkers must report an unused ignore.
img.crop(factor, 0, 4, 4)  # type: ignore[arg-type]
img.gamma("2")  # type: ignore[arg-type]
