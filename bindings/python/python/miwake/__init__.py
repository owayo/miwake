"""Image processing and template matching in pure Rust.

    import miwake as mw

    screen = mw.open("screen.png")
    m = screen.find(mw.open("icon.png"), threshold=0.9)
    if m is not None:
        print(m.rect, m.score)

Images are immutable; every operation returns a new image and releases the GIL while
it runs. numpy.asarray(img) gives a read-only view without copying, and Matcher.find_all
accepts NumPy arrays (for example OpenCV frames with layout="bgra").
miwake.compat has cv2.matchTemplate and cv2.minMaxLoc with the same arguments and
results.
"""

from miwake import compat
from miwake._miwake import (
    CancelledError,
    ChannelStats,
    DecodeError,
    EncodeError,
    Error,
    Histogram,
    Image,
    InternalError,
    InvalidArgumentError,
    IoError,
    LimitExceededError,
    LineRegion,
    Match,
    Matcher,
    OcrEngine,
    OcrResult,
    Pipeline,
    Rect,
    Template,
    TextLine,
    TimeLimitError,
    UnsupportedFormatError,
    __version__,
    decode,
    merge,
    open,
    vertical_join,
)

__all__ = [
    "CancelledError",
    "ChannelStats",
    "DecodeError",
    "EncodeError",
    "Error",
    "Histogram",
    "Image",
    "InternalError",
    "InvalidArgumentError",
    "IoError",
    "LimitExceededError",
    "LineRegion",
    "Match",
    "Matcher",
    "OcrEngine",
    "OcrResult",
    "Pipeline",
    "Rect",
    "Template",
    "TextLine",
    "TimeLimitError",
    "UnsupportedFormatError",
    "__version__",
    "compat",
    "decode",
    "merge",
    "open",
    "vertical_join",
]
