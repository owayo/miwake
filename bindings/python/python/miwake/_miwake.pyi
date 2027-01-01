# `cargo xtask codegen` が生成した。手で書き換えない。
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

_Layout: TypeAlias = Literal["gray", "graya", "rgb", "rgba", "bgr", "bgra"]
_SampleType: TypeAlias = Literal["u8", "u16", "f32"]
_GrayWeights: TypeAlias = Literal["bt601", "bt709", "average"]
_PadMode: TypeAlias = Literal["constant", "edge", "reflect"]
_Fit: TypeAlias = Literal["stretch", "contain", "cover"]
_Filter: TypeAlias = Literal[
    "nearest",
    "box",
    "bilinear",
    "bicubic",
    "mitchell",
    "lanczos3",
]
_Metric: TypeAlias = Literal[
    "auto",
    "pixel",
    "pixel_rms",
    "zncc",
    "ncc",
    "ssd",
    "ssd_normed",
    "ccorr",
    "ccoeff",
    "sad",
    "sad_normed",
    "exact",
]
_FileFormat: TypeAlias = Literal["png", "jpeg", "webp", "bmp"]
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
    def save(
        self,
        path: _StrPath,
        *,
        format: _FileFormat | None = None,
        quality: SupportsIndex | None = None,
        compression: SupportsIndex | None = None,
        sync_new_file: bool = True,
    ) -> None:
        """Write the image to a file, embedding its ICC profile.

        Args:
            path: File to write.
            format: File format. One of "png", "jpeg", "webp" or "bmp". Omitted or
                None: decided by the file extension.
            quality: JPEG quality. Below 90, color is stored at half the resolution in
                each direction (4:2:0). Ignored by the other formats. Range: 1 to 100.
                Omitted or None: 90.
            compression: PNG compression level. Level 0 stores pixels uncompressed, 1–2
                favor speed, and 3–9 use zlib-rs. Compared with miniz_oxide, photos
                usually encode faster. For large areas of solid color, 3–6 can produce
                larger files and 9 can take longer to produce a smaller file. Other
                formats ignore this setting. Range: 0 to 9. Omitted or None: the
                encoder's default (about 6).
            sync_new_file: Wait for disk sync on new files. With false, skip it where
                hard links work. A power loss can leave an incomplete file and delayed
                disk space errors may go undetected. Replacements always wait. Defaults
                to True.
        """
    def encode(
        self,
        format: _FileFormat,
        *,
        quality: SupportsIndex | None = None,
        compression: SupportsIndex | None = None,
    ) -> bytes:
        """Encode the image into the bytes of a file of the given format, embedding its
        ICC profile.

        Args:
            format: File format. One of "png", "jpeg", "webp" or "bmp".
            quality: JPEG quality. Below 90, color is stored at half the resolution in
                each direction (4:2:0). Ignored by the other formats. Range: 1 to 100.
                Omitted or None: 90.
            compression: PNG compression level. Level 0 stores pixels uncompressed, 1–2
                favor speed, and 3–9 use zlib-rs. Compared with miniz_oxide, photos
                usually encode faster. For large areas of solid color, 3–6 can produce
                larger files and 9 can take longer to produce a smaller file. Other
                formats ignore this setting. Range: 0 to 9. Omitted or None: the
                encoder's default (about 6).

        Returns:
            Contents of the file.
        """
    def crop(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        width: SupportsIndex,
        height: SupportsIndex,
    ) -> Image:
        """Crop a rectangle.

        The result is a view that shares the source buffer; no pixels are copied. An
        empty rectangle or one that reaches outside the image is an error.

        Args:
            x: Left edge. Unit: pixels.
            y: Top edge. Unit: pixels.
            width: Width. Unit: pixels.
            height: Height. Unit: pixels.

        Returns:
            The new image.
        """
    def copy(self) -> Image:
        """Copy the pixels into a new packed buffer, so that a small crop does not keep a
        large source image alive.

        Returns:
            The new image.
        """
    def pad(
        self,
        *,
        left: SupportsIndex = 0,
        top: SupportsIndex = 0,
        right: SupportsIndex = 0,
        bottom: SupportsIndex = 0,
        mode: _PadMode = "constant",
        fill: Sequence[_Number] = [0.0],
    ) -> Image:
        """Add borders.

        `mode` chooses how to fill them: a constant color, the edge pixels, or a
        reflection. Without any border the input is returned as is.

        Args:
            left: Pixels to add on the left. Defaults to 0.
            top: Pixels to add at the top. Defaults to 0.
            right: Pixels to add on the right. Defaults to 0.
            bottom: Pixels to add at the bottom. Defaults to 0.
            mode: How to fill the border. One of "constant", "edge" or "reflect".
                Defaults to "constant".
            fill: Border color for `constant`; the default is opaque black. One value
                sets every color channel and makes alpha opaque; otherwise give one
                value per channel in memory order (B, G, R for BGR). Ignored by the
                other modes. Unit: normalized (0 to 1). Defaults to [0.0].

        Returns:
            The new image.
        """
    def trim(
        self,
        *,
        fuzz: _Number = 0.0,
        background: Sequence[_Number] | None = None,
    ) -> tuple[Image, Rect]:
        """Cut away a uniform border.

        Pixels that differ from the background color by at most `fuzz` on every channel
        (alpha included) count as background. Returns the cropped view and its
        rectangle in the input; when everything is background, the top-left 1x1 pixel.

        Args:
            fuzz: Largest difference from the background that still counts as
                background. Unit: normalized (0 to 1). Range: at least 0. Defaults to
                0.0.
            background: Background color; same rules as `fill` of `pad`. Unit:
                normalized (0 to 1). Omitted or None: the color of the top-left pixel.

        Returns:
            The cropped view and its rectangle in the input.
        """
    def flip_vertical(self) -> Image:
        """Flip upside down.

        Returns:
            The new image.
        """
    def flip_horizontal(self) -> Image:
        """Flip left to right.

        Returns:
            The new image.
        """
    def rotate90(self, *, turns: SupportsIndex = 1) -> Image:
        """Rotate by a multiple of 90 degrees.

        Positive turns are clockwise, negative ones counterclockwise; only the
        remainder of 4 matters.

        Args:
            turns: Number of quarter turns clockwise. Defaults to 1.

        Returns:
            The new image.
        """
    def resize(
        self,
        *,
        width: SupportsIndex | None = None,
        height: SupportsIndex | None = None,
        fit: _Fit = "stretch",
        filter: _Filter = "lanczos3",
        linear: bool = False,
    ) -> Image:
        """Scale up or down.

        With only `width` or only `height`, the other side keeps the aspect ratio; with
        both, `fit` decides. At least one of them is required, and 0 is an error.
        Images with straight alpha are resampled with color weighted by alpha.

        Args:
            width: Output width. Unit: pixels. Range: at least 1. Omitted or None:
                decided from `height`, keeping the aspect ratio.
            height: Output height. Unit: pixels. Range: at least 1. Omitted or None:
                decided from `width`, keeping the aspect ratio.
            fit: How to fit when both width and height are given. One of "stretch",
                "contain" or "cover". Defaults to "stretch".
            filter: Resampling filter. One of "nearest", "box", "bilinear", "bicubic",
                "mitchell" or "lanczos3". Defaults to "lanczos3".
            linear: Convert sRGB values to linear light before resampling and back
                afterwards. Defaults to False.

        Returns:
            The new image.
        """
    def gray(self, *, weights: _GrayWeights = "bt601") -> Image:
        """Convert to gray.

        Alpha is kept (the result is GrayA); a gray input is returned as is.

        Args:
            weights: Weights of R, G and B. One of "bt601", "bt709" or "average".
                Defaults to "bt601".

        Returns:
            The new image.
        """
    def to(self, layout: _Layout) -> Image:
        """Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it,
        and convert between gray (BT.601) and color.

        The same layout is returned as is.

        Args:
            layout: Target layout. One of "gray", "graya", "rgb", "rgba", "bgr" or
                "bgra".

        Returns:
            The new image.
        """
    def premultiply(self) -> Image:
        """Multiply color by alpha (premultiplied alpha).

        Images without alpha and images that are already premultiplied are returned as
        is.

        Returns:
            The new image.
        """
    def unpremultiply(self) -> Image:
        """Divide premultiplied color by alpha (straight alpha); color becomes 0 where
        alpha is 0.

        Images without alpha and images that are not premultiplied are returned as is.

        Returns:
            The new image.
        """
    def depth(self, type: _SampleType) -> Image:
        """Convert the sample type.

        u8 to u16 is v × 257, u16 to u8 is round(v / 257), integers to f32 divide by
        the maximum, and f32 to integers clamp to 0–1 and round half up.

        Args:
            type: Target sample type. One of "u8", "u16" or "f32".

        Returns:
            The new image.
        """
    def channel(self, i: SupportsIndex) -> Image:
        """Extract one channel as a gray image.

        The index is in memory order (0 is blue for BGR).

        Args:
            i: Channel index in memory order.

        Returns:
            The new image.
        """
    def split(self) -> list[Image]:
        """Split into one gray image per channel, in memory order.

        Returns:
            One gray image per channel.
        """
    def color_at(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        *,
        width: SupportsIndex = 1,
        height: SupportsIndex = 1,
        levels: SupportsIndex = 256,
    ) -> str:
        """Sample the mean RGB color of a point or rectangle.

        Clip to the image, convert to straight 8-bit RGB and round the mean down per
        channel. Alpha is excluded from the average.

        Args:
            x: Left edge.
            y: Top edge.
            width: Width in pixels. Defaults to 1.
            height: Height in pixels. Defaults to 1.
            levels: Levels per RGB channel, from 2 to 256. Round each averaged channel
                to the nearest equally spaced level. Range: 2 to 256. Defaults to 256.

        Returns:
            Uppercase #RRGGBB, or an empty string if there are no pixels in the
                intersection.
        """
    def color_name_at(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        *,
        width: SupportsIndex = 1,
        height: SupportsIndex = 1,
        levels: SupportsIndex = 256,
        palette: dict[str, _PaletteValue] | None = None,
        quiet: bool = False,
    ) -> str:
        """Name the mean RGB color sampled by color_at.

        Choose the nearest palette entry by Euclidean RGB distance. The first entry
        wins a tie.

        Args:
            x: Left edge.
            y: Top edge.
            width: Width in pixels. Defaults to 1.
            height: Height in pixels. Defaults to 1.
            levels: Levels per RGB channel, from 2 to 256. Round each averaged channel
                to the nearest equally spaced level. Range: 2 to 256. Defaults to 256.
            palette: Ordered color names and their RGB triples (0 to 255). Omitted or
                None: the built-in 19 colors.
            quiet: Return an empty string if sampling fails. Defaults to False.

        Returns:
            Color name, or an empty string for an empty region.
        """
    def count_color(self, rect: _RectLike, lower: _Rgb8, upper: _Rgb8) -> int:
        """Count pixels whose R, G and B values all lie within the inclusive bounds.

        Use straight 8-bit RGB as in color_at and ignore alpha. Each lower bound must
        be at most its upper bound.

        Args:
            rect: (x, y, width, height) in signed 32-bit pixels. Clip to the image.
                Python also accepts a Rect.
            lower: Minimum (R, G, B), each from 0 to 255.
            upper: Maximum (R, G, B), each from 0 to 255.

        Returns:
            Number of matching pixels, zero for an empty intersection.
        """
    def color_run_length(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        length: SupportsIndex,
        color: str,
        *,
        invert: bool = False,
        levels: SupportsIndex = 256,
        palette: dict[str, _PaletteValue] | None = None,
    ) -> int:
        """Count consecutive pixels of a given color from left to right.

        Stop at the first mismatch or after length pixels. Use invert to count until
        the first match. Pixels outside the image have the empty color name.

        Args:
            x: Left edge.
            y: Top edge.
            length: Maximum number of pixels to scan.
            color: Color name to compare.
            invert: Count consecutive pixels with a different color. Defaults to False.
            levels: Levels per RGB channel, from 2 to 256. Round each averaged channel
                to the nearest equally spaced level. Range: 2 to 256. Defaults to 256.
            palette: Ordered color names and their RGB triples (0 to 255). Omitted or
                None: the built-in 19 colors.

        Returns:
            Number of consecutive pixels, from zero to length.
        """
    def levels(
        self,
        *,
        black: _Number = 0.0,
        white: _Number = 1.0,
        gamma: _Number = 1.0,
        out_black: _Number = 0.0,
        out_white: _Number = 1.0,
        channels: _Channels = "color",
    ) -> Image:
        """Levels (ImageMagick's -level with an output range).

        With t = clamp((v - black) / (white - black), 0, 1) and s = t^(1/gamma), the
        result is out_black × (1 - s) + out_white × s. `white` must be greater than
        `black` and `gamma` must be positive.

        Args:
            black: Input black point; values at or below it become `out_black`. Unit:
                normalized (0 to 1). Defaults to 0.0.
            white: Input white point; values at or above it become `out_white`. Unit:
                normalized (0 to 1). Defaults to 1.0.
            gamma: Gamma; above 1 brightens the midtones. Range: greater than 0.
                Defaults to 1.0.
            out_black: Output black point. Unit: normalized (0 to 1). Defaults to 0.0.
            out_white: Output white point. It may be below `out_black` (the result is
                inverted). Unit: normalized (0 to 1). Defaults to 1.0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def gamma(self, g: _Number, *, channels: _Channels = "color") -> Image:
        """Gamma correction, v' = v^(1/g).

        Setting `g` above 1 brightens the midtones. For f32 images, this formula also
        applies to inputs above 1 without clamping. Negative inputs keep their sign
        with v' = -(-v)^(1/g).

        Args:
            g: Gamma. Range: greater than 0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def brightness_contrast(
        self,
        *,
        brightness: _Number = 0.0,
        contrast: _Number = 0.0,
        channels: _Channels = "color",
    ) -> Image:
        """Brightness and contrast with the formula of ImageMagick 7.1.2-36's
        -brightness-contrast (BrightnessContrastImage; the arguments are its
        percentages divided by 100).

        The slope is 1 + contrast for a negative contrast and 1 / (1 - contrast)
        otherwise (1e14 at 1), and v' = slope × (v - 0.5 + brightness) + 0.5, so the
        slope also scales the brightness. With contrast 0, brightness is simply added.
        Integer images are rounded to the nearest value (halves up) and clamped to
        their range; f32 images are not clamped.

        Args:
            brightness: Brightness. Range: -1 to 1. Defaults to 0.0.
            contrast: Contrast. Range: -1 to 1. Defaults to 0.0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def curves(
        self,
        points: Sequence[tuple[_Number, _Number]],
        *,
        channels: _Channels = "color",
    ) -> Image:
        """Tone curve through the given points (monotone cubic interpolation,
        Fritsch-Carlson).

        Points are sorted by x; at least 2 are needed and x must not repeat. Left of
        the first point and right of the last, the curve stays flat.

        Args:
            points: Control points (x, y). Unit: normalized (0 to 1).
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def auto_level(self, *, channels: _Channels = "color") -> Image:
        """Stretch the minimum and maximum of the chosen channels (taken together) to 0
        and 1, keeping the balance between channels.

        A uniform image is returned as is.

        Args:
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def contrast_stretch(
        self,
        *,
        black: _Number = 0.0,
        white: _Number = 0.0,
        channels: _Channels = "color",
    ) -> Image:
        """Stretch contrast like ImageMagick's -contrast-stretch: the given fractions of
        the darkest and the brightest pixels are saturated, and the rest is stretched
        to 0 to 1.

        `black` + `white` must be below 1.

        Args:
            black: Fraction of pixels saturated to black. Range: at least 0. Defaults
                to 0.0.
            white: Fraction of pixels saturated to white. Range: at least 0. Defaults
                to 0.0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def normalize(self, *, channels: _Channels = "color") -> Image:
        """`contrast_stretch` with black = 0.02 and white = 0.01, as ImageMagick's
        -normalize.

        These fractions are part of pipeline version 1.

        Args:
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def invert(self, *, channels: _Channels = "color") -> Image:
        """Invert, v' = 1 - v (maximum - v for integer samples).

        Args:
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def threshold(self, value: _Number, *, channels: _Channels = "color") -> Image:
        """Binarize: values above `value` become the maximum (1 for f32), the others 0.

        Args:
            value: Threshold. Unit: normalized (0 to 1).
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def posterize(
        self,
        levels: SupportsIndex,
        *,
        channels: _Channels = "color",
    ) -> Image:
        """Reduce each channel to `levels` steps.

        With L = `levels`, the result is round(v × (L - 1)) / (L - 1). For f32 images,
        clamp v to the range 0 to 1 first.

        Args:
            levels: Number of steps. Range: at least 2.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def lut(self, table: Sequence[_Number], *, channels: _Channels = "color") -> Image:
        """Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear
        interpolation in between).

        Inputs below 0 or above 1 take the end values. One table is shared by all
        chosen channels.

        Args:
            table: Output values. Unit: normalized (0 to 1).
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            The new image.
        """
    def draw_rect(
        self,
        rect: _RectLike,
        color: Sequence[_Number],
        *,
        thickness: SupportsIndex = 1,
    ) -> Image:
        """Draw the outline of a rectangle, `thickness` pixels wide inside the rectangle
        (a thickness of half the width or height or more fills it).

        Parts outside the image are cut off; pixels are replaced, not blended.

        Args:
            rect: Rectangle to draw. An empty one is an error. A Rect or an (x, y,
                width, height) tuple.
            color: Color, with the rules of `fill` of `pad`. Values are written as they
                are, so give premultiplied values to a premultiplied image. Unit:
                normalized (0 to 1).
            thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.

        Returns:
            The new image.
        """
    def draw_circle(
        self,
        center: tuple[SupportsIndex, SupportsIndex],
        radius: SupportsIndex,
        color: Sequence[_Number],
        *,
        thickness: SupportsIndex = 1,
    ) -> Image:
        """Draw a circle with its outline inside the radius.

        Replace pixels at distances greater than radius minus thickness and at most
        radius from the center. A thickness of at least the radius fills the disk. Clip
        at the image edges without moving the center.

        Args:
            center: Nonnegative pixel coordinates (x, y), such as a match's
                center_pixel.
            radius: Outer radius. Unit: pixels. Range: at least 1.
            color: Color, with the rules of `fill` of `pad`. Values are written as they
                are, so give premultiplied values to a premultiplied image. Unit:
                normalized (0 to 1).
            thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.

        Returns:
            The new image.
        """
    def histogram(self, *, bins: SupportsIndex = 256) -> Histogram:
        """Count a histogram per channel.

        0 to 1 (normalized) is split into `bins` equal bins; with u8 and 256 bins, the
        value is the bin index. NaN is not counted.

        Args:
            bins: Number of bins. Range: 1 to 1048576. Defaults to 256.

        Returns:
            Counts per channel in memory order.
        """
    def stats(self) -> list[ChannelStats]:
        """Minimum, maximum, mean, standard deviation and median per channel.

        Integer images are normalized to 0 to 1; f32 images use the raw values and skip
        NaN.

        Returns:
            Statistics per channel in memory order.
        """
    def find(
        self,
        template: Image,
        *,
        metric: _Metric | str = "auto",
        threshold: _Number | None = ...,
        tolerance: _Number = 0.0,
        roi: _RectLike | None = None,
        mask: _Mask = "alpha",
        deadline: _Seconds | None = None,
    ) -> Match | None:
        """Find the best match of a template.

        Returns None when no position reaches the threshold; with no threshold (None),
        the best position is always returned.

        Args:
            template: Template to look for. It must not be larger than the image (or
                `roi`).
            metric: Metric. One of "auto", "pixel", "pixel_rms", "zncc", "ncc", "ssd",
                "ssd_normed", "ccorr", "ccoeff", "sad", "sad_normed" or "exact". OpenCV
                names such as "TM_CCOEFF_NORMED" are accepted too. Defaults to "auto".
            threshold: Score a match must reach (at least for higher-is-better metrics,
                at most for lower-is-better ones). Omitted: the default of the metric:
                0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
                exact; auto uses the selected metric; the other metrics need a value.
                None: no threshold: the best position is a match whatever its score.
            tolerance: Allowed difference per sample for `exact`, as a fraction of the
                maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when
                difference / maximum ≤ tolerance (tolerance × maximum is not rounded).
                Unit: normalized (0 to 1). Range: at least 0. Defaults to 0.0.
            roi: Area to search. Results are in the coordinates of the whole image. A
                Rect or an (x, y, width, height) tuple. Omitted or None: the whole
                image.
            mask: With "alpha", use positive template alpha (all pixels if absent).
                With "off", use all pixels. A mask image must match the template size.
                Use a pixel if any color or gray channel is positive. Ignore the mask's
                alpha. NaN and negative f32 values do not count. Defaults to "alpha".
            deadline: Time limit, counted from the call. When it passes, the search
                stops at whatever stage it is in with a TimeLimit error and returns no
                partial result. A cancel request comes first. A number of seconds or a
                datetime.timedelta. Range: at least 0. Omitted or None: no time limit.

        Returns:
            The best match, if any.
        """
    def find_all(
        self,
        template: Image,
        *,
        metric: _Metric | str = "auto",
        threshold: _Number | None = ...,
        tolerance: _Number = 0.0,
        roi: _RectLike | None = None,
        mask: _Mask = "alpha",
        max_overlap: _Number = 0.3,
        limit: SupportsIndex | None = None,
        deadline: _Seconds | None = None,
    ) -> list[Match]:
        """Find every match that reaches the threshold, remove overlaps with non-maximum
        suppression, and return them best first.

        Args:
            template: Template to look for. It must not be larger than the image (or
                `roi`).
            metric: Metric. One of "auto", "pixel", "pixel_rms", "zncc", "ncc", "ssd",
                "ssd_normed", "ccorr", "ccoeff", "sad", "sad_normed" or "exact". OpenCV
                names such as "TM_CCOEFF_NORMED" are accepted too. Defaults to "auto".
            threshold: Score a match must reach (at least for higher-is-better metrics,
                at most for lower-is-better ones). Omitted: the default of the metric:
                0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
                exact; auto uses the selected metric; the other metrics need a value.
                None: every position is a candidate regardless of score. Only overlap
                suppression and `limit` restrict the results.
            tolerance: Allowed difference per sample for `exact`, as a fraction of the
                maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when
                difference / maximum ≤ tolerance (tolerance × maximum is not rounded).
                Unit: normalized (0 to 1). Range: at least 0. Defaults to 0.0.
            roi: Area to search. Results are in the coordinates of the whole image. A
                Rect or an (x, y, width, height) tuple. Omitted or None: the whole
                image.
            mask: With "alpha", use positive template alpha (all pixels if absent).
                With "off", use all pixels. A mask image must match the template size.
                Use a pixel if any color or gray channel is positive. Ignore the mask's
                alpha. NaN and negative f32 values do not count. Defaults to "alpha".
            max_overlap: Largest overlap kept by non-maximum suppression; 1 or more
                keeps every match. Unit: IoU. Range: at least 0. Defaults to 0.3.
            limit: Most matches to return, best first. Omitted or None: no limit.
            deadline: Time limit, counted from the call. When it passes, the search
                stops at whatever stage it is in with a TimeLimit error and returns no
                partial result. A cancel request comes first. A number of seconds or a
                datetime.timedelta. Range: at least 0. Omitted or None: no time limit.

        Returns:
            Matches, best first.
        """
    def score_map(
        self,
        template: Image,
        *,
        metric: _Metric | str = "auto",
        tolerance: _Number = 0.0,
        roi: _RectLike | None = None,
        mask: _Mask = "alpha",
        deadline: _Seconds | None = None,
    ) -> Image:
        """Score of every position as a (W - w + 1) × (H - h + 1) gray f32 image (of the
        `roi` when given).

        Args:
            template: Template to look for. It must not be larger than the image (or
                `roi`).
            metric: Metric. One of "auto", "pixel", "pixel_rms", "zncc", "ncc", "ssd",
                "ssd_normed", "ccorr", "ccoeff", "sad", "sad_normed" or "exact". OpenCV
                names such as "TM_CCOEFF_NORMED" are accepted too. Defaults to "auto".
            tolerance: Allowed difference per sample for `exact`, as a fraction of the
                maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when
                difference / maximum ≤ tolerance (tolerance × maximum is not rounded).
                Unit: normalized (0 to 1). Range: at least 0. Defaults to 0.0.
            roi: Area to search. Results are in the coordinates of the whole image. A
                Rect or an (x, y, width, height) tuple. Omitted or None: the whole
                image.
            mask: With "alpha", use positive template alpha (all pixels if absent).
                With "off", use all pixels. A mask image must match the template size.
                Use a pixel if any color or gray channel is positive. Ignore the mask's
                alpha. NaN and negative f32 values do not count. Defaults to "alpha".
            deadline: Time limit, counted from the call. When it passes, the search
                stops at whatever stage it is in with a TimeLimit error and returns no
                partial result. A cancel request comes first. A number of seconds or a
                datetime.timedelta. Range: at least 0. Omitted or None: no time limit.

        Returns:
            The new image.
        """
    get_pixel_color = color_at
    get_pixel_color_label = color_name_at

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

    def __init__(
        self,
        image: Image,
        *,
        name: str | None = None,
        mask: _Mask = "alpha",
    ) -> None: ...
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

    def __init__(
        self,
        templates: Sequence[Template | Image],
        *,
        metric: _Metric | str = "auto",
        tolerance: _Number = 0.0,
    ) -> None: ...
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
    def find(
        self,
        image: Image | Buffer,
        *,
        threshold: _Number | None = ...,
        roi: _RectLike | None = None,
        deadline: _Seconds | None = None,
        layout: _Layout | None = None,
    ) -> Match | None:
        """Find the best match among the templates.

        Among equal scores, the smaller mean squared difference wins for the pixel and
        pixel_rms metrics, then the topmost position, then the leftmost, then the lower
        template index. Matches of other metrics count as a mean squared difference of
        0: when metric="auto" picks pixel for one template and zncc for another, a zncc
        match comes before a pixel match of the same score unless that match is exact.
        Returns None when no position reaches the threshold; with threshold=None, the
        best position is always returned.

        Args:
            image: Image to search: a miwake.Image, or a buffer such as a numpy array
                of shape (H, W) or (H, W, C) with uint8, uint16 or float32 elements.
                Mutable buffers are copied before the search.
            threshold: Score a match must reach (at least for higher-is-better metrics,
                at most for lower-is-better ones). Omitted: the default of the metric:
                0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
                exact; auto uses the selected metric; the other metrics need a value.
                None: no threshold: the best position is a match whatever its score.
            roi: Area to search. Results are in the coordinates of the whole image. A
                Rect or an (x, y, width, height) tuple. Omitted or None: the whole
                image.
            deadline: Time limit, counted from the call. When it passes, the search
                stops at whatever stage it is in with a TimeLimit error and returns no
                partial result. A cancel request comes first. A number of seconds or a
                datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
            layout: Channel layout of a buffer image. Omitted or None: gray, graya, rgb
                or rgba by the number of channels; give "bgr" or "bgra" for OpenCV
                arrays. A miwake.Image keeps its own layout.

        Returns:
            The best match, if any.
        """
    def find_all(
        self,
        image: Image | Buffer,
        *,
        threshold: _Number | None = ...,
        roi: _RectLike | None = None,
        max_overlap: _Number = 0.3,
        limit: SupportsIndex | None = None,
        deadline: _Seconds | None = None,
        layout: _Layout | None = None,
    ) -> list[Match]:
        """Find every match of every template that reaches the threshold, remove overlaps
        across the templates with non-maximum suppression, and return them best first.

        Args:
            image: Image to search: a miwake.Image, or a buffer such as a numpy array
                of shape (H, W) or (H, W, C) with uint8, uint16 or float32 elements.
                Mutable buffers are copied before the search.
            threshold: Score a match must reach (at least for higher-is-better metrics,
                at most for lower-is-better ones). Omitted: the default of the metric:
                0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
                exact; auto uses the selected metric; the other metrics need a value.
                None: every position is a candidate regardless of score. Only overlap
                suppression and `limit` restrict the results.
            roi: Area to search. Results are in the coordinates of the whole image. A
                Rect or an (x, y, width, height) tuple. Omitted or None: the whole
                image.
            max_overlap: Largest overlap kept by non-maximum suppression; 1 or more
                keeps every match. Unit: IoU. Range: at least 0. Defaults to 0.3.
            limit: Most matches to return, best first. Omitted or None: no limit.
            deadline: Time limit, counted from the call. When it passes, the search
                stops at whatever stage it is in with a TimeLimit error and returns no
                partial result. A cancel request comes first. A number of seconds or a
                datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
            layout: Channel layout of a buffer image. Omitted or None: gray, graya, rgb
                or rgba by the number of channels; give "bgr" or "bgra" for OpenCV
                arrays. A miwake.Image keeps its own layout.

        Returns:
            Matches, best first.
        """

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
    def crop(
        self,
        x: SupportsIndex,
        y: SupportsIndex,
        width: SupportsIndex,
        height: SupportsIndex,
    ) -> Pipeline:
        """Crop a rectangle.

        The result is a view that shares the source buffer; no pixels are copied. An
        empty rectangle or one that reaches outside the image is an error.

        Args:
            x: Left edge. Unit: pixels.
            y: Top edge. Unit: pixels.
            width: Width. Unit: pixels.
            height: Height. Unit: pixels.

        Returns:
            A new Pipeline with the operation appended.
        """
    def pad(
        self,
        *,
        left: SupportsIndex = 0,
        top: SupportsIndex = 0,
        right: SupportsIndex = 0,
        bottom: SupportsIndex = 0,
        mode: _PadMode = "constant",
        fill: Sequence[_Number] = [0.0],
    ) -> Pipeline:
        """Add borders.

        `mode` chooses how to fill them: a constant color, the edge pixels, or a
        reflection. Without any border the input is returned as is.

        Args:
            left: Pixels to add on the left. Defaults to 0.
            top: Pixels to add at the top. Defaults to 0.
            right: Pixels to add on the right. Defaults to 0.
            bottom: Pixels to add at the bottom. Defaults to 0.
            mode: How to fill the border. One of "constant", "edge" or "reflect".
                Defaults to "constant".
            fill: Border color for `constant`; the default is opaque black. One value
                sets every color channel and makes alpha opaque; otherwise give one
                value per channel in memory order (B, G, R for BGR). Ignored by the
                other modes. Unit: normalized (0 to 1). Defaults to [0.0].

        Returns:
            A new Pipeline with the operation appended.
        """
    def flip_vertical(self) -> Pipeline:
        """Flip upside down.

        Returns:
            A new Pipeline with the operation appended.
        """
    def flip_horizontal(self) -> Pipeline:
        """Flip left to right.

        Returns:
            A new Pipeline with the operation appended.
        """
    def rotate90(self, *, turns: SupportsIndex = 1) -> Pipeline:
        """Rotate by a multiple of 90 degrees.

        Positive turns are clockwise, negative ones counterclockwise; only the
        remainder of 4 matters.

        Args:
            turns: Number of quarter turns clockwise. Defaults to 1.

        Returns:
            A new Pipeline with the operation appended.
        """
    def resize(
        self,
        *,
        width: SupportsIndex | None = None,
        height: SupportsIndex | None = None,
        fit: _Fit = "stretch",
        filter: _Filter = "lanczos3",
        linear: bool = False,
    ) -> Pipeline:
        """Scale up or down.

        With only `width` or only `height`, the other side keeps the aspect ratio; with
        both, `fit` decides. At least one of them is required, and 0 is an error.
        Images with straight alpha are resampled with color weighted by alpha.

        Args:
            width: Output width. Unit: pixels. Range: at least 1. Omitted or None:
                decided from `height`, keeping the aspect ratio.
            height: Output height. Unit: pixels. Range: at least 1. Omitted or None:
                decided from `width`, keeping the aspect ratio.
            fit: How to fit when both width and height are given. One of "stretch",
                "contain" or "cover". Defaults to "stretch".
            filter: Resampling filter. One of "nearest", "box", "bilinear", "bicubic",
                "mitchell" or "lanczos3". Defaults to "lanczos3".
            linear: Convert sRGB values to linear light before resampling and back
                afterwards. Defaults to False.

        Returns:
            A new Pipeline with the operation appended.
        """
    def gray(self, *, weights: _GrayWeights = "bt601") -> Pipeline:
        """Convert to gray.

        Alpha is kept (the result is GrayA); a gray input is returned as is.

        Args:
            weights: Weights of R, G and B. One of "bt601", "bt709" or "average".
                Defaults to "bt601".

        Returns:
            A new Pipeline with the operation appended.
        """
    def to(self, layout: _Layout) -> Pipeline:
        """Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it,
        and convert between gray (BT.601) and color.

        The same layout is returned as is.

        Args:
            layout: Target layout. One of "gray", "graya", "rgb", "rgba", "bgr" or
                "bgra".

        Returns:
            A new Pipeline with the operation appended.
        """
    def premultiply(self) -> Pipeline:
        """Multiply color by alpha (premultiplied alpha).

        Images without alpha and images that are already premultiplied are returned as
        is.

        Returns:
            A new Pipeline with the operation appended.
        """
    def unpremultiply(self) -> Pipeline:
        """Divide premultiplied color by alpha (straight alpha); color becomes 0 where
        alpha is 0.

        Images without alpha and images that are not premultiplied are returned as is.

        Returns:
            A new Pipeline with the operation appended.
        """
    def depth(self, type: _SampleType) -> Pipeline:
        """Convert the sample type.

        u8 to u16 is v × 257, u16 to u8 is round(v / 257), integers to f32 divide by
        the maximum, and f32 to integers clamp to 0–1 and round half up.

        Args:
            type: Target sample type. One of "u8", "u16" or "f32".

        Returns:
            A new Pipeline with the operation appended.
        """
    def channel(self, i: SupportsIndex) -> Pipeline:
        """Extract one channel as a gray image.

        The index is in memory order (0 is blue for BGR).

        Args:
            i: Channel index in memory order.

        Returns:
            A new Pipeline with the operation appended.
        """
    def levels(
        self,
        *,
        black: _Number = 0.0,
        white: _Number = 1.0,
        gamma: _Number = 1.0,
        out_black: _Number = 0.0,
        out_white: _Number = 1.0,
        channels: _Channels = "color",
    ) -> Pipeline:
        """Levels (ImageMagick's -level with an output range).

        With t = clamp((v - black) / (white - black), 0, 1) and s = t^(1/gamma), the
        result is out_black × (1 - s) + out_white × s. `white` must be greater than
        `black` and `gamma` must be positive.

        Args:
            black: Input black point; values at or below it become `out_black`. Unit:
                normalized (0 to 1). Defaults to 0.0.
            white: Input white point; values at or above it become `out_white`. Unit:
                normalized (0 to 1). Defaults to 1.0.
            gamma: Gamma; above 1 brightens the midtones. Range: greater than 0.
                Defaults to 1.0.
            out_black: Output black point. Unit: normalized (0 to 1). Defaults to 0.0.
            out_white: Output white point. It may be below `out_black` (the result is
                inverted). Unit: normalized (0 to 1). Defaults to 1.0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def gamma(self, g: _Number, *, channels: _Channels = "color") -> Pipeline:
        """Gamma correction, v' = v^(1/g).

        Setting `g` above 1 brightens the midtones. For f32 images, this formula also
        applies to inputs above 1 without clamping. Negative inputs keep their sign
        with v' = -(-v)^(1/g).

        Args:
            g: Gamma. Range: greater than 0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def brightness_contrast(
        self,
        *,
        brightness: _Number = 0.0,
        contrast: _Number = 0.0,
        channels: _Channels = "color",
    ) -> Pipeline:
        """Brightness and contrast with the formula of ImageMagick 7.1.2-36's
        -brightness-contrast (BrightnessContrastImage; the arguments are its
        percentages divided by 100).

        The slope is 1 + contrast for a negative contrast and 1 / (1 - contrast)
        otherwise (1e14 at 1), and v' = slope × (v - 0.5 + brightness) + 0.5, so the
        slope also scales the brightness. With contrast 0, brightness is simply added.
        Integer images are rounded to the nearest value (halves up) and clamped to
        their range; f32 images are not clamped.

        Args:
            brightness: Brightness. Range: -1 to 1. Defaults to 0.0.
            contrast: Contrast. Range: -1 to 1. Defaults to 0.0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def curves(
        self,
        points: Sequence[tuple[_Number, _Number]],
        *,
        channels: _Channels = "color",
    ) -> Pipeline:
        """Tone curve through the given points (monotone cubic interpolation,
        Fritsch-Carlson).

        Points are sorted by x; at least 2 are needed and x must not repeat. Left of
        the first point and right of the last, the curve stays flat.

        Args:
            points: Control points (x, y). Unit: normalized (0 to 1).
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def auto_level(self, *, channels: _Channels = "color") -> Pipeline:
        """Stretch the minimum and maximum of the chosen channels (taken together) to 0
        and 1, keeping the balance between channels.

        A uniform image is returned as is.

        Args:
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def contrast_stretch(
        self,
        *,
        black: _Number = 0.0,
        white: _Number = 0.0,
        channels: _Channels = "color",
    ) -> Pipeline:
        """Stretch contrast like ImageMagick's -contrast-stretch: the given fractions of
        the darkest and the brightest pixels are saturated, and the rest is stretched
        to 0 to 1.

        `black` + `white` must be below 1.

        Args:
            black: Fraction of pixels saturated to black. Range: at least 0. Defaults
                to 0.0.
            white: Fraction of pixels saturated to white. Range: at least 0. Defaults
                to 0.0.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def normalize(self, *, channels: _Channels = "color") -> Pipeline:
        """`contrast_stretch` with black = 0.02 and white = 0.01, as ImageMagick's
        -normalize.

        These fractions are part of pipeline version 1.

        Args:
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def invert(self, *, channels: _Channels = "color") -> Pipeline:
        """Invert, v' = 1 - v (maximum - v for integer samples).

        Args:
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def threshold(self, value: _Number, *, channels: _Channels = "color") -> Pipeline:
        """Binarize: values above `value` become the maximum (1 for f32), the others 0.

        Args:
            value: Threshold. Unit: normalized (0 to 1).
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def posterize(
        self,
        levels: SupportsIndex,
        *,
        channels: _Channels = "color",
    ) -> Pipeline:
        """Reduce each channel to `levels` steps.

        With L = `levels`, the result is round(v × (L - 1)) / (L - 1). For f32 images,
        clamp v to the range 0 to 1 first.

        Args:
            levels: Number of steps. Range: at least 2.
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def lut(
        self,
        table: Sequence[_Number],
        *,
        channels: _Channels = "color",
    ) -> Pipeline:
        """Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear
        interpolation in between).

        Inputs below 0 or above 1 take the end values. One table is shared by all
        chosen channels.

        Args:
            table: Output values. Unit: normalized (0 to 1).
            channels: Channels to change: "color" (the color channels; alpha is left as
                is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
                for both RGB and BGR), or a bit mask of channel indices in memory
                order. Defaults to "color".

        Returns:
            A new Pipeline with the operation appended.
        """
    def draw_rect(
        self,
        rect: _RectLike,
        color: Sequence[_Number],
        *,
        thickness: SupportsIndex = 1,
    ) -> Pipeline:
        """Draw the outline of a rectangle, `thickness` pixels wide inside the rectangle
        (a thickness of half the width or height or more fills it).

        Parts outside the image are cut off; pixels are replaced, not blended.

        Args:
            rect: Rectangle to draw. An empty one is an error. A Rect or an (x, y,
                width, height) tuple.
            color: Color, with the rules of `fill` of `pad`. Values are written as they
                are, so give premultiplied values to a premultiplied image. Unit:
                normalized (0 to 1).
            thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.

        Returns:
            A new Pipeline with the operation appended.
        """
    def draw_circle(
        self,
        center: tuple[SupportsIndex, SupportsIndex],
        radius: SupportsIndex,
        color: Sequence[_Number],
        *,
        thickness: SupportsIndex = 1,
    ) -> Pipeline:
        """Draw a circle with its outline inside the radius.

        Replace pixels at distances greater than radius minus thickness and at most
        radius from the center. A thickness of at least the radius fills the disk. Clip
        at the image edges without moving the center.

        Args:
            center: Nonnegative pixel coordinates (x, y), such as a match's
                center_pixel.
            radius: Outer radius. Unit: pixels. Range: at least 1.
            color: Color, with the rules of `fill` of `pad`. Values are written as they
                are, so give premultiplied values to a premultiplied image. Unit:
                normalized (0 to 1).
            thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.

        Returns:
            A new Pipeline with the operation appended.
        """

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

def open(
    path: _StrPath,
    *,
    gray: bool = False,
    orient: bool = True,
    limit_pixels: SupportsIndex | None = None,
) -> Image:
    """Read an image file.

    The format is decided by the contents, not the file name.

    Args:
        path: File to read.
        gray: Read as gray (BT.601; alpha is kept). JPEG decodes only the luma.
            Defaults to False.
        orient: Apply the EXIF orientation to the pixels. Defaults to True.
        limit_pixels: Largest number of pixels; larger images are an error before
            decoding. It cannot loosen the global limit. Omitted or None: only the
            global limit (MIWAKE_LIMIT_PIXELS, 2^28 by default).

    Returns:
        The new image.
    """

def decode(
    bytes: Buffer,
    *,
    gray: bool = False,
    orient: bool = True,
    limit_pixels: SupportsIndex | None = None,
) -> Image:
    """Read an image from the bytes of a file.

    The format is decided by the contents.

    Args:
        bytes: Contents of an image file.
        gray: Read as gray (BT.601; alpha is kept). JPEG decodes only the luma.
            Defaults to False.
        orient: Apply the EXIF orientation to the pixels. Defaults to True.
        limit_pixels: Largest number of pixels; larger images are an error before
            decoding. It cannot loosen the global limit. Omitted or None: only the
            global limit (MIWAKE_LIMIT_PIXELS, 2^28 by default).

    Returns:
        The new image.
    """

def vertical_join(images: Sequence[Image]) -> Image:
    """Stack images from top to bottom, aligned to the left.

    Return an 8-bit RGB image as wide as the widest input, padding shorter rows
    with black.

    Args:
        images: One or more images in display order.

    Returns:
        The new image.
    """

def merge(planes: Sequence[Image], layout: _Layout) -> Image:
    """Build one image from gray planes, one per channel in memory order (the inverse
    of `split`).

    The result has straight alpha.

    Args:
        planes: Gray images of the same size and sample type, as many as the
            channels of `layout`.
        layout: Layout of the result. One of "gray", "graya", "rgb", "rgba", "bgr"
            or "bgra".

    Returns:
        The new image.
    """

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
