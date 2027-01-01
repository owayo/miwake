#@MARK@
# 元は xtask/src/ops/ の操作の宣言と、xtask/src/codegen/python_stub.pyi に書いた手書きの部分。

"""Type stubs of the extension module miwake._miwake (imported as miwake)."""

import builtins
from collections.abc import Iterator, Sequence
from datetime import timedelta
from os import PathLike
from typing import (
    Any,
    ClassVar,
    Literal,
    SupportsFloat,
    SupportsIndex,
    TypeAlias,
    TypeVar,
    final,
)

import PIL.Image
from typing_extensions import Buffer

__version__: str

#@ENUMS@
_ColorSpace: TypeAlias = Literal["srgb", "linear", "unknown"]
_Number: TypeAlias = SupportsFloat | SupportsIndex
_Channels: TypeAlias = str | SupportsIndex
_RectLike: TypeAlias = (
    Rect | tuple[SupportsIndex, SupportsIndex, SupportsIndex, SupportsIndex]
)
_Rgb8: TypeAlias = tuple[SupportsIndex, SupportsIndex, SupportsIndex]
_PaletteValue = TypeVar("_PaletteValue", bound=_Rgb8)
_Seconds: TypeAlias = _Number | timedelta
_Mask: TypeAlias = Literal["alpha", "off"] | Image
_StrPath: TypeAlias = str | PathLike[str]

@final
class Image:
    """An immutable image. Pixels are interleaved, row by row.

    Make one with miwake.open, miwake.decode, Image.from_buffer or Image.from_pil. Every
    operation returns a new image; copies share pixels, and crop returns a view without
    copying. numpy.asarray(img) gives a read-only array without copying.
    """

    @staticmethod
    def from_buffer(
        data: Buffer,
        *,
        layout: _Layout | None = None,
        width: SupportsIndex | None = None,
        height: SupportsIndex | None = None,
        stride: SupportsIndex | None = None,
        sample_type: _SampleType | None = None,
        copy: bool | None = None,
    ) -> Image:
        """Make an image from a buffer: bytes, bytearray, memoryview, numpy.ndarray and other
        objects with the buffer protocol.

        Arrays of shape (H, W) or (H, W, C) with uint8, uint16 or float32 elements in the
        native byte order are read as they are; layout defaults to gray, graya, rgb or rgba by
        the number of channels. A 1-D buffer of raw pixels needs layout, width and height, and
        takes stride (bytes from one row to the next) and sample_type.

        Only inputs that can never change are shared without a copy: bytes, read-only
        memoryviews of bytes, and miwake.Image. Other inputs (bytearray, writable memoryviews,
        numpy arrays) are copied. copy=True always copies; copy=False never copies and raises
        InvalidArgumentError when sharing would not be safe or the strides need a copy.
        """
    @staticmethod
    def from_pil(im: PIL.Image.Image) -> Image:
        """Make an image from a Pillow image without changing the pixels.

        Modes L, LA, RGB and RGBA are read as u8 (La and RGBa as premultiplied alpha), I;16 as
        gray u16 and F as gray f32. A transparent color in modes 1, L, P or RGB expands
        to an alpha channel. Modes 1, P, PA and RGBX are expanded to L, LA, RGB or RGBA.
        Other modes (CMYK, YCbCr, I, ...) raise UnsupportedFormatError. Convert them first.
        The ICC profile is kept.
        """
    def to_pil(self) -> PIL.Image.Image:
        """Make a Pillow image (a copy of the pixels). Needs Pillow.

        u8 images become L, LA, RGB or RGBA (La and RGBa when premultiplied); BGR and BGRA are
        reordered to RGB and RGBA. Gray u16 becomes I;16 and gray f32 becomes F. Pillow has no
        mode for color u16 or f32 images; convert them with depth(type="u8") first. The ICC
        profile is kept.
        """
    @property
    def width(self) -> int:
        """Width in pixels."""
    @property
    def height(self) -> int:
        """Height in pixels."""
    @property
    def shape(self) -> tuple[int, int] | tuple[int, int, int]:
        """Shape of the array view: (height, width) for gray, (height, width, channels) otherwise."""
    @property
    def layout(self) -> _Layout:
        """Channel layout: "gray", "graya", "rgb", "rgba", "bgr" or "bgra"."""
    @property
    def sample_type(self) -> _SampleType:
        """Sample type: "u8", "u16" or "f32"."""
    @property
    def channels(self) -> int:
        """Number of channels, alpha included."""
    @property
    def color_space(self) -> _ColorSpace:
        """Color space label: "srgb", "linear" or "unknown". It does not change the pixels."""
    @property
    def premultiplied(self) -> bool:
        """Whether the color is premultiplied by alpha."""
    @property
    def icc_profile(self) -> bytes | None:
        """ICC profile read from the file, or None. save and encode embed it."""
    def to_bytes(self) -> bytes:
        """The pixels as bytes, rows packed without padding (native byte order for u16 and f32)."""
    def same_pixels(self, other: Image) -> bool:
        """Whether the size, sample type, layout and pixels are all the same as other's."""
    def relabel(self, layout: _Layout) -> Image:
        """The same pixels read as another layout with the same number of channels, for example
        to fix an array that was BGR but passed as RGB.
        """
    def with_color_space(self, color_space: _ColorSpace) -> Image:
        """The same pixels with another color space label ("srgb", "linear" or "unknown")."""
    def with_premultiplied(self, premultiplied: bool) -> Image:
        """The same pixels marked as premultiplied by alpha or not. Use premultiply and
        unpremultiply to convert the pixels.
        """
    def with_icc_profile(self, icc_profile: Buffer | None) -> Image:
        """The same pixels with another ICC profile (bytes), or without one (None)."""
    def __buffer__(self, flags: SupportsIndex, /) -> memoryview: ...
    def __release_buffer__(self, buffer: memoryview, /) -> None: ...
    def __copy__(self) -> Image: ...
    def __deepcopy__(self, memo: Any, /) -> Image: ...
    #@IMAGE_OPS@

@final
class Rect:
    """A rectangle: the top-left corner (x, y) and the size. x grows to the right and y
    downwards. It unpacks as `x, y, width, height = rect`.
    """

    def __init__(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        width: SupportsIndex,
        height: SupportsIndex,
    ) -> None: ...
    @property
    def x(self) -> int:
        """Left edge."""
    @property
    def y(self) -> int:
        """Top edge."""
    @property
    def width(self) -> int:
        """Width."""
    @property
    def height(self) -> int:
        """Height."""
    @property
    def right(self) -> int:
        """Right edge, exclusive (x + width)."""
    @property
    def bottom(self) -> int:
        """Bottom edge, exclusive (y + height)."""
    @property
    def area(self) -> int:
        """Area (width × height)."""
    @property
    def center(self) -> tuple[float, float]:
        """Center (x, y)."""
    @property
    def center_pixel(self) -> tuple[int, int]:
        """Integer center (x + width // 2, y + height // 2)."""
    def __iter__(self) -> Iterator[int]: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Match:
    """One match: where a template was found and its score.

    `template` is the name given to the Template, or its index in the Matcher when it has no
    name (0 for Image.find). `index` is always the index. In the constructor, a template given
    as a number is the index too, so an index given with it must be the same; a template given
    as a name leaves index as given (0 when omitted).
    """

    def __init__(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        width: SupportsIndex,
        height: SupportsIndex,
        score: _Number,
        template: str | SupportsIndex | None = None,
        index: SupportsIndex | None = None,
    ) -> None: ...
    @property
    def x(self) -> int:
        """Left edge of the matched rectangle, in the coordinates of the whole image."""
    @property
    def y(self) -> int:
        """Top edge of the matched rectangle, in the coordinates of the whole image."""
    @property
    def width(self) -> int:
        """Width of the template."""
    @property
    def height(self) -> int:
        """Height of the template."""
    @property
    def score(self) -> float:
        """Score of the metric."""
    @property
    def template(self) -> str | int:
        """Name of the template, or its index when it has no name."""
    @property
    def index(self) -> int:
        """Index of the template in the Matcher (0 for Image.find)."""
    @property
    def rect(self) -> Rect:
        """The matched rectangle."""
    @property
    def center(self) -> tuple[float, float]:
        """Center (x, y) of the matched rectangle."""
    @property
    def center_pixel(self) -> tuple[int, int]:
        """Integer center of the match in the coordinates of the searched image."""
    def __eq__(self, other: object) -> bool: ...

@final
class Histogram:
    """Counts per channel, returned by Image.histogram."""

    def __init__(
        self, bins: SupportsIndex, counts: Sequence[Sequence[SupportsIndex]]
    ) -> None: ...
    @property
    def bins(self) -> int:
        """Number of bins."""
    @property
    def counts(self) -> list[list[int]]:
        """Counts per channel in memory order: one list of `bins` counts for each channel."""
    def __eq__(self, other: object) -> bool: ...

@final
class OcrEngine:
    """A reusable OCR engine.

    Pass a recognition model file as model or a directory as model_dir. With neither, use
    MIWAKE_MODEL_DIR or the user data directory. A directory selects its default set of
    recognition model, line detector and scale. Without a set, it selects miwake-ocr-ja.mwk
    with classic line detection (projection and connected components).

    detector chooses the line detector: None follows the set (classic detection with a model
    path), False is classic detection, True is the detector model installed in the model
    directory (or next to the model), and a path is that detector model. detector_scale scales
    the input of the detector. It defaults to the scale of the set, or 1 for a detector given
    here, and is an error without a detector. A default of 1 becomes 1.5 for images about the
    size of part of a screen; the OCR guide gives the exact condition.

    Images whose short side is 64 px or less, or whose long side is 96 px or less, always use
    classic detection. The detector model, if any, then checks where the text is.

    Use the default mode="auto" to read each line once. The deprecated mode="accurate" votes
    across three readings. This can increase both running time and recognition errors.

    beam_width (0 to 100, default 5) and beam_threshold (0 to 1, default 0.5) are deprecated.
    Beam search runs only below this confidence threshold. A width of 0 or 1, charset="jis"
    or allowed_chars disables it. Increasing either value costs time and rarely changes the
    text with the current models.

    Set trim_line_margins=True to reduce wide, uniform top and bottom margins of horizontal
    lines passed to recognize_line or recognize_lines. The reported boxes stay unchanged.
    """

    def __init__(
        self,
        model: str | PathLike[str] | None = None,
        *,
        model_dir: str | PathLike[str] | None = None,
        detector: bool | str | PathLike[str] | None = None,
        detector_scale: _Number | None = None,
        trim_line_margins: bool = False,
    ) -> None: ...
    @property
    def model_path(self) -> str | None:
        """File of the recognition model."""

    @property
    def detector_path(self) -> str | None:
        """File of the line detector model, or None when the engine uses classic line detection."""

    @property
    def detector_scale(self) -> float | None:
        """Requested input scale of the line detector, or None without a detector model."""

    def recognize(
        self,
        image: Image,
        *,
        roi: _RectLike | None = None,
        mode: Literal["auto", "accurate"] = "auto",
        charset: Literal["ja", "full", "jis"] = "ja",
        ruby_separation: bool = False,
        beam_width: SupportsIndex = 5,
        beam_threshold: _Number = 0.5,
        allowed_chars: str | None = None,
    ) -> OcrResult:
        """Read text lines from an image in reading order.

        With roi, detect lines only in the intersection with the image. An empty intersection
        raises InvalidArgumentError. Page dimensions and line and ruby boxes refer to the input
        image. Set allowed_chars to restrict the decoder to the characters of a counter or label.
        Include separators (comma, period, colon or slash) to keep them. With digits only,
        "2/2" becomes "22". Other unlisted characters may be read as similar listed ones.
        """

    def recognize_lines(
        self,
        image: Image,
        regions: Sequence[LineRegion],
        *,
        mode: Literal["auto", "accurate"] = "auto",
        charset: Literal["ja", "full", "jis"] = "ja",
        beam_width: SupportsIndex = 5,
        beam_threshold: _Number = 0.5,
        allowed_chars: str | None = None,
    ) -> OcrResult:
        """Read the given regions as one line each, without detecting lines.

        regions is a sequence of LineRegion. The result has one line for each region, in the
        same order. A region where nothing is read gives a line with an empty text. Use it when
        the positions are known: a subtitle area, the labels of a UI, the output of another
        detector.

        A region is cropped as given and read like a detected line. Ruby is not separated, and
        a single kana is not turned into its small form by its position. An empty rectangle, or
        one that leaves the image, raises InvalidArgumentError.
        """

    def recognize_line(
        self,
        image: Image,
        *,
        direction: Literal["horizontal", "vertical"] = "horizontal",
        mode: Literal["auto", "accurate"] = "auto",
        charset: Literal["ja", "full", "jis"] = "ja",
        beam_width: SupportsIndex = 5,
        beam_threshold: _Number = 0.5,
        allowed_chars: str | None = None,
    ) -> TextLine:
        """Read the whole image as one line, without detecting lines.

        Use it for an image that was cropped to one line: recognize detects lines again inside
        the crop. The rectangle of the line is the whole image, and its text is empty when
        nothing is read. direction is "horizontal" or "vertical".
        """

@final
class LineRegion:
    """A region of an image to read as one line: a rectangle and a writing direction.

    rect is a Rect or an (x, y, width, height) tuple, in pixels of the image passed to
    OcrEngine.recognize_lines. direction is "horizontal" or "vertical".
    """

    def __init__(
        self,
        rect: _RectLike,
        *,
        direction: Literal["horizontal", "vertical"] = "horizontal",
    ) -> None: ...
    @property
    def rect(self) -> Rect:
        """Rectangle of the line in image coordinates."""

    @property
    def direction(self) -> Literal["horizontal", "vertical"]:
        """Writing direction of the line."""

    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class OcrResult:
    """Text recognized in one image."""

    @property
    def width(self) -> int:
        """Width of the input image."""

    @property
    def height(self) -> int:
        """Height of the input image."""

    @property
    def detection(self) -> Literal["classic", "learned", "given"]:
        """How the lines of this image were found: "learned" with the detector model, "classic" by
        projection and connected components (also for small images of an engine with a detector
        model), or "given" when the regions were given to recognize_lines.
        """

    @property
    def detector_scale(self) -> float | None:
        """Requested detector scale for this image, or None for classic or given lines."""

    @property
    def effective_detector_scale(self) -> float | None:
        """Scale after enlarging a small image or ROI, or fitting a large one to the detector limits, before rounding each dimension. None for classic or given lines."""

    @property
    def lines(self) -> list[TextLine]:
        """Recognized lines in reading order. With recognize_lines, one line for each region in
        the order of the regions.
        """

    @property
    def full_text(self) -> str:
        """Line texts joined by a newline."""

    def __eq__(self, other: object) -> bool: ...
    @staticmethod
    def _from_state(
        width: int,
        height: int,
        detection: Literal["classic", "learned", "given"],
        detector_scale: float | None,
        effective_detector_scale: float | None,
        lines: list[TextLine],
    ) -> OcrResult:
        """Restore a pickled recognition result."""

@final
class TextLine:
    """One recognized line and its position in the image."""

    @property
    def text(self) -> str:
        """Recognized text."""

    @property
    def bbox(self) -> Rect:
        """Bounding rectangle in input image coordinates."""

    @property
    def direction(self) -> Literal["horizontal", "vertical"]:
        """Writing direction of this line."""

    @property
    def confidence(self) -> float:
        """Recognition confidence before dictionary correction."""

    @property
    def ruby(self) -> list[Rect]:
        """Bounding rectangles of ruby annotations."""

    def __eq__(self, other: object) -> bool: ...
    @staticmethod
    def _from_state(
        text: str,
        bbox: Rect,
        direction: Literal["horizontal", "vertical"],
        confidence: float,
        ruby: list[Rect],
    ) -> TextLine:
        """Restore a pickled text line."""

@final
class ChannelStats:
    """Statistics of one channel, returned by Image.stats. Integer images are normalized to 0 to
    1; f32 images use the raw values and skip NaN.
    """

    def __init__(
        self, min: _Number, max: _Number, mean: _Number, stddev: _Number, median: _Number
    ) -> None: ...
    @property
    def min(self) -> float:
        """Minimum."""
    @property
    def max(self) -> float:
        """Maximum."""
    @property
    def mean(self) -> float:
        """Mean."""
    @property
    def stddev(self) -> float:
        """Population standard deviation (divided by n)."""
    @property
    def median(self) -> float:
        """Median; the mean of the two middle values when the count is even, as numpy.median."""
    def __eq__(self, other: object) -> bool: ...

@final
class Template:
    """A template for Matcher: an image to look for, an optional name, and which of its pixels
    count (mask: "alpha", "off" or an image of the same size, as in Image.find).

    Matches report the name as Match.template; without a name they report the index.
    """

    #@TEMPLATE_INIT@
    @property
    def image(self) -> Image:
        """The template image."""
    @property
    def name(self) -> str | None:
        """Name reported as Match.template, or None."""
    @property
    def mask(self) -> _Mask:
        """Which template pixels count: "alpha", "off" or an image with a positive gray or color value at each pixel to include."""

@final
class Matcher:
    """Several templates searched together, with one metric. Overlaps are removed across all
    templates (non-maximum suppression).

    templates is a sequence of Template or Image (an Image is a Template with no name and the
    default mask). metric and tolerance are as in Image.find.
    """

    #@MATCHER_INIT@
    @property
    def templates(self) -> list[Template]:
        """The templates, in order."""
    @property
    def metric(self) -> _Metric:
        """Metric (its canonical name, for example "zncc")."""
    @property
    def tolerance(self) -> float:
        """Allowed difference per sample for the exact metric."""
    def __len__(self) -> int: ...
    #@MATCHER_OPS@

@final
class Pipeline:
    """A list of operations that take one image and return one, saved as JSON (version 1).

    Pipeline() is empty. Each operation method returns a new Pipeline with the operation
    appended, with the same parameters as the Image method of the same name:
    Pipeline().gray().resize(width=320). Adding an operation checks the names, the types and
    what making the operation checks (the size of resize); the other values are checked when
    the pipeline runs. from_json checks the same things at the same times.
    """

    JSON_SCHEMA_V1: ClassVar[str]
    def __init__(self) -> None: ...
    @staticmethod
    def from_json(text: str) -> Pipeline:
        """Read a pipeline from JSON (version 1). Omitted values take the defaults fixed for
        version 1. Another version raises UnsupportedFormatError; unknown operations and keys
        raise InvalidArgumentError.
        """
    def to_json(self, *, pretty: bool = False) -> str:
        """The pipeline as JSON (version 1), defaults included and None left out. pretty indents
        it. NaN and infinities raise InvalidArgumentError, as JSON cannot hold them.
        """
    def run(self, image: Image) -> Image:
        """Run the operations on image in order and return the result. Errors keep their kind
        and name the operation, as in "ops[2].resize: ...".
        """
    @property
    def ops(self) -> list[str]:
        """Names of the operations, in order."""
    def __len__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    #@PIPELINE_OPS@

class Error(Exception):
    """Base class of the errors raised by miwake.

    Arguments of a wrong type raise the built-in TypeError instead.
    """

class InvalidArgumentError(Error, ValueError):
    """An argument value is out of range or does not fit the image: a crop rectangle outside
    the image, a template larger than the image, an unknown name, zncc with a flat template,
    and so on.
    """

class UnsupportedFormatError(Error, ValueError):
    """The file format, or the combination of pixel formats, is not supported."""

class DecodeError(Error, ValueError):
    """The image file is broken."""

class EncodeError(Error, ValueError):
    """The image cannot be written in the requested format."""

class LimitExceededError(Error, ValueError):
    """The image is larger than the pixel limit (MIWAKE_LIMIT_PIXELS, or `limit_pixels`) or a
    buffer would be too large.
    """

class IoError(Error, OSError):
    """A file cannot be read or written. `errno` is set (and `winerror` on Windows when the
    system gave a code). Missing files and denied access raise the subclasses
    `IoError.FileNotFoundError`, `IoError.PermissionError` and so on, which are also the
    built-in exceptions of the same names.
    """

    class FileNotFoundError(IoError, builtins.FileNotFoundError):
        """A miwake.IoError that is also the built-in FileNotFoundError."""

    class FileExistsError(IoError, builtins.FileExistsError):
        """A miwake.IoError that is also the built-in FileExistsError."""

    class PermissionError(IoError, builtins.PermissionError):
        """A miwake.IoError that is also the built-in PermissionError."""

    class IsADirectoryError(IoError, builtins.IsADirectoryError):
        """A miwake.IoError that is also the built-in IsADirectoryError."""

    class NotADirectoryError(IoError, builtins.NotADirectoryError):
        """A miwake.IoError that is also the built-in NotADirectoryError."""

class TimeLimitError(Error, TimeoutError):
    """The `deadline` of a search ran out."""

class CancelledError(Error):
    """The operation was cancelled."""

class InternalError(Error, RuntimeError):
    """A bug in miwake. A Rust panic is reported as this error too."""

#@FUNCTIONS@
def _install_models(model_dir: _StrPath | None) -> str: ...
def _image_from_state(
    width: SupportsIndex,
    height: SupportsIndex,
    layout: _Layout,
    sample_type: _SampleType,
    color_space: _ColorSpace,
    premultiplied: bool,
    icc_profile: bytes | None,
    data: Buffer,
) -> Image: ...
def _match_template(
    image: Image | Buffer,
    templ: Image | Buffer,
    method: SupportsIndex | str,
    mask: Buffer | None = None,
) -> Image: ...
def _match_template_buffer(
    image: Image | Buffer,
    templ: Image | Buffer,
    method: SupportsIndex | str,
    mask: Image | Buffer | None = None,
) -> tuple[Buffer, tuple[int, int]]: ...
def _min_max_loc(
    src: Image | Buffer, mask: Buffer | None = None
) -> tuple[float, float, tuple[int, int], tuple[int, int]]: ...
