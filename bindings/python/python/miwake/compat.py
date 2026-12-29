"""OpenCV-compatible template matching: cv2.matchTemplate and cv2.minMaxLoc.

This module supports only matchTemplate, minMaxLoc and the TM_* constants from
OpenCV. Functions such as imread are unavailable.

    from miwake import compat as cv2

    result = cv2.matchTemplate(frame, icon, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(result)

matchTemplate (also match_template) returns a float32 NumPy array of shape
(H - h + 1, W - w + 1). minMaxLoc (also min_max_loc) returns
(min_val, max_val, min_loc, max_loc) with locations as (x, y).

Inputs are NumPy arrays (or other buffers, or miwake.Image) of shape (H, W) or (H, W, 3)
with uint8 or float32 elements. Mutable inputs are copied before matching.
match_template needs NumPy for its result; the rest of miwake does not.

Differences from OpenCV: inputs with 2 or 4 channels raise UnsupportedFormatError
(miwake does not match alpha as a color channel; drop it first), masks must hold
only 0 and nonzero values (uint8) or 0 and 1 (float32), not weights, and
TM_CCOEFF_NORMED with a template of a single value raises InvalidArgumentError (its
score is undefined; unmasked OpenCV matching returns ones).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from miwake._miwake import _match_template, _match_template_buffer, _min_max_loc

if TYPE_CHECKING:
    import numpy as np
    from typing_extensions import Buffer

    from miwake._miwake import Image

__all__ = [
    "TM_CCOEFF",
    "TM_CCOEFF_NORMED",
    "TM_CCORR",
    "TM_CCORR_NORMED",
    "TM_SQDIFF",
    "TM_SQDIFF_NORMED",
    "matchTemplate",
    "match_template",
    "minMaxLoc",
    "min_max_loc",
]

#: Sum of squared differences (miwake "ssd"); lower is better.
TM_SQDIFF = 0
#: Normalized sum of squared differences (miwake "ssd_normed"); lower is better.
TM_SQDIFF_NORMED = 1
#: Cross correlation (miwake "ccorr").
TM_CCORR = 2
#: Normalized cross correlation (miwake "ncc").
TM_CCORR_NORMED = 3
#: Cross correlation of the mean-subtracted values (miwake "ccoeff").
TM_CCOEFF = 4
#: Zero-mean normalized cross correlation (miwake "zncc").
TM_CCOEFF_NORMED = 5


def _numpy() -> Any:
    try:
        import numpy
    except ImportError as e:
        raise ImportError(
            "miwake.compat.match_template returns a NumPy array and needs NumPy "
            "(pip install numpy)"
        ) from e
    return numpy


def match_template(
    image: Buffer | Image,
    templ: Buffer | Image,
    method: int | str,
    result: np.ndarray | None = None,
    mask: Buffer | Image | None = None,
) -> np.ndarray:
    """Score every position of templ in image, as cv2.matchTemplate.

    With one three-channel Image and one array, the array follows the Image's
    channel order. Two arrays must use the same order. Two Images keep their own
    layouts and are compared by color.

    Args:
        image: Image to search, shape (H, W) or (H, W, 3), uint8 or float32.
        templ: Template, with the same number of channels and element type, no larger
            than image.
        method: One of the TM_* constants (0 to 5), or a miwake metric name such as
            "zncc".
        result: An array to write the scores into, as in OpenCV. It is used when it is a
            writable float32 array of the result's shape; otherwise a new array is
            returned.
        mask: Which template pixels count: an array of the template's height and width
            with one channel, uint8 (nonzero counts) or float32 (0 or 1).

    Returns:
        The scores, a writable float32 array of shape (H - h + 1, W - w + 1).
        With result=None, the array holds the matching output buffer directly.
        TM_SQDIFF_NORMED caps the score at 1.0 only when mask is omitted or None.

    """
    numpy = _numpy()
    if result is None:
        storage, shape = _match_template_buffer(image, templ, method, mask)
        return numpy.ndarray(shape, dtype=numpy.float32, buffer=storage)
    scores = numpy.asarray(_match_template(image, templ, method, mask))
    if (
        isinstance(result, numpy.ndarray)
        and result.shape == scores.shape
        and result.dtype == numpy.float32
        and result.flags.writeable
    ):
        result[...] = scores
        return result
    # OpenCV の結果は書き換えられる配列なので、読み取り専用のビューをコピーする
    return scores.copy()


def min_max_loc(
    src: Buffer | Image, mask: Buffer | Image | None = None
) -> tuple[float, float, tuple[int, int], tuple[int, int]]:
    """Find the minimum and maximum of a one-channel array, as cv2.minMaxLoc.

    The first location in row-major order wins ties. NaN and the positions where mask is
    0 are skipped; when nothing is left, the result is (0.0, 0.0, (-1, -1), (-1, -1)).

    Args:
        src: Array with one channel (for example the result of match_template).
        mask: uint8 array of the same size; only nonzero positions count.

    Returns:
        (min_val, max_val, min_loc, max_loc), locations as (x, y).

    """
    return _min_max_loc(src, mask)


matchTemplate = match_template
minMaxLoc = min_max_loc
