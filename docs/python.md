# Python

The Python package `miwake` (`import miwake as mw`) wraps the Rust library with
[PyO3](https://pyo3.rs). The operations, their parameters and their defaults are the same as in
Rust and in pipeline JSON; see the [operation reference](reference/operations.md). [日本語](python.ja.md)

- CPython 3.11 or later. One `abi3` build works on every later version.
- No runtime dependencies. NumPy and Pillow are used only when you pass their objects.
- Type stubs (`.pyi`) and docstrings are included; `py.typed` marks the package as typed.

```bash
python -m pip install miwake
```

To build from a checkout, install Rust and run `python -m pip install ./bindings/python` at the repository root.

## Usage

```python
import miwake as mw

screen = mw.open("screen.png")
icon = mw.open("icon.png")

hit = screen.find(icon, threshold=0.9)          # Match or None
if hit:
    print(hit.x, hit.y, hit.score)

for m in screen.find_all(icon, threshold=0.9, limit=20):
    print(m.rect, m.score)

# Search several templates together
matcher = mw.Matcher(
    [mw.Template(mw.open("ok.png"), name="ok"),
     mw.Template(mw.open("cancel.png"), name="cancel")],
    metric="auto",
)
for frame in frames:                             # numpy.ndarray (H, W, 4), BGRA
    for m in matcher.find_all(frame, threshold=0.9, layout="bgra"):
        print(m.template, m.x, m.y)

# Processing
out = (screen.crop(x=100, y=80, width=640, height=360)
             .gray()
             .levels(black=0.05, white=0.95, gamma=1.2)
             .resize(width=320))
out.save("out.png")
```

The default `auto` metric uses the largest channel difference for templates with up to 256 visible pixels or very low contrast. The default score threshold of 0.95 permits a difference of up to 12 per channel for 8-bit images. Among positions with the same largest difference, the one with the smaller mean squared difference wins. Other templates use zero-mean normalized cross-correlation (threshold 0.8). Use `metric="zncc"` to request correlation explicitly.

`metric="pixel_rms"` scores a position by the smaller of the largest channel difference and three times the root mean square (RMS) of the differences. Its default threshold is also 0.95. For 8-bit images it matches positions where every channel differs by at most 12, and positions whose RMS difference is at most 4.25. Use it when a few pixels may exceed the tolerance, such as an anti-aliased edge that moved slightly when the screen was redrawn. A different glyph or icon still fails, because its large differences add up. `auto` never selects this metric.

### Small-template results

We searched 96×96 RGB regions from 175 pairs of frames (336 distinct screenshots) for square templates 1, 2, 4, 8 or 16 pixels across. The table shows correct results by case. OpenCV 4.14.0 and 5.1.0 had the same counts in every category.

| Case | Cases | miwake 26.12.128 `auto` | OpenCV normalized correlation | OpenCV squared difference |
|---|---:|---:|---:|---:|
| Unique location in the source frame | 2,803 | 2,803 | 2,613 | 2,803 |
| Repeated identical patches, any exact location accepted | 2,377 | 2,377 | 986 | 2,377 |
| Same appearance in another frame | 306 | 306 | 284 | 306 |
| Changed appearance in another frame | 122 | 101 | 96 | 101 |
| Correct rejection after a brightness shift | 802 | 802 | 0 | 768 |

For cross-frame cases, pixels outside the template identified a unique location. For rejection cases, we shifted each channel by +50 or −50 and verified that no location differed by at most 12 in every channel of every pixel.

miwake's `auto` accepted a maximum channel difference of 12. OpenCV's `TM_CCOEFF_NORMED` required a correlation of at least 0.8. For `TM_SQDIFF` we required an RMS difference of at most 12.75 across all pixels and channels. [Time per search by version](benchmarks.md#small-template-accuracy-and-speed) · [Earlier measurements including full score maps](https://github.com/owayo/miwake/blob/v26.12.112/docs/python.md#small-template-results)

## Images and operations

`mw.Image` is immutable: every operation returns a new image, and copies share their pixels
(`crop` returns a view without copying). Make one with `mw.open(path)`, `mw.decode(bytes)`,
`mw.Image.from_buffer(data)` or `mw.Image.from_pil(im)`.

| Member | Meaning |
|---|---|
| `width`, `height`, `shape` | Size; `shape` is `(height, width)` for gray and `(height, width, channels)` otherwise |
| `layout`, `sample_type`, `channels` | `"gray"`, `"graya"`, `"rgb"`, `"rgba"`, `"bgr"`, `"bgra"`; `"u8"`, `"u16"`, `"f32"` |
| `color_space`, `premultiplied`, `icc_profile` | Labels that do not change the pixels |
| `to_bytes()`, `same_pixels(other)` | The packed pixels; comparison of size, format and pixels |
| `relabel(layout)`, `with_color_space(...)`, `with_premultiplied(...)`, `with_icc_profile(...)` | The same pixels with other labels |
| `save(path)`, `encode(format)` | Write a file or its bytes (PNG, JPEG, WebP, BMP) |

Every operation of the reference is a method with the same name. Required parameters can be
passed by position or keyword; the others are keyword-only.

- An omitted keyword takes the default of the reference.
- `None` means what the reference says for null. Where null is not allowed, `None` is a
  `TypeError`.
- Omitting `threshold` selects the metric's default (0.8 for zncc) when it has one.
  A number sets the maximum score for `ssd`, `ssd_normed` and `sad`, and the minimum
  score for the other metrics. For example, `metric="ssd", threshold=0` accepts only
  exact matches. With `threshold=None`, `find` returns the best position. `find_all`
  considers every position regardless of score, then removes overlaps and applies `limit`.
- For a mask image in `find` or `find_all`, the gray value or any color channel must be
  positive for the pixel to count. The mask's alpha is ignored. With `mask="alpha"`,
  miwake uses positive alpha in the template itself, or all pixels if it has no alpha.
- Rectangles (`roi`, `rect`) are a `mw.Rect` or an `(x, y, width, height)` tuple.
  `deadline` is a number of seconds or a `datetime.timedelta`.

Operations release the GIL while they run, so several threads can process images at once.
Template matching and text recognition on the main thread respond to Ctrl-C (`KeyboardInterrupt`).
Short `find` and `find_all` calls check for signals just before and after the search. Longer searches
also check while they run. Template matching starts even when other threads are busy, and its
`deadline` counts from the call. It takes longer while few threads are free.

### Sampling screen colors

`color_at` returns uppercase `#RRGGBB`. For a rectangle it averages the pixels
inside the image, ignoring alpha and rounding each channel down. An empty intersection
returns `""`. `color_name_at` selects the closest named color in RGB space.

```python
screen = mw.open("screen.png")
rgb = screen.color_at(20, 30, width=3, height=3)
label = screen.color_name_at(20, 30)
coarse = screen.color_at(20, 30, levels=4)  # 0, 85, 170, 255 per channel
state = screen.color_name_at(20, 30, palette={"off": (64, 64, 64), "on": (0, 200, 80)})
```

Existing scripts can still use the 26.12.102 spellings `get_pixel_color` and `get_pixel_color_label`.

The default uses all 256 levels per channel. Ties favor the first of the following 19 names.
white, olive, yellow, fuchsia, silver, aqua, lime, red, gray, blue, green, purple,
black, navy, teal, maroon, orange, lightcoral, limegreen. `levels` accepts 2–256 and
quantizes the sampled mean before comparison. A custom palette replaces the names and
reference colors. Its insertion order breaks ties.

`screen.color_run_length(20, 30, 100, "lime")` counts consecutive lime pixels to the
right, up to 100. To stop at the first gray pixel, use
`screen.color_run_length(20, 30, 100, "gray", invert=True)`. Both forms accept
`levels` and `palette` and return a pixel count.
For a Pillow image, import `color_run_length` from `miwake.pil` and call
`color_run_length(im, 20, 30, 100, "lime")`. Only the requested row segment is copied.

Count scattered red pixels with inclusive RGB bounds on each pixel.

```python
count = screen.count_color((10, 20, 5, 5), lower=(220, 0, 0), upper=(255, 60, 60))
```

All three components must be in range after the same straight 8-bit RGB conversion
as `color_at`. Pass a `Rect` or an `(x, y, width, height)` tuple. Tuples allow negative
coordinates. Only pixels inside the image count. An empty intersection returns zero.
For Pillow, `miwake.pil.count_color(im, rect, lower, upper)` copies and converts only
the intersection.

## Template matching

| Call | Returns |
|---|---|
| `img.find(template, ...)` | The best `Match`, or `None` when nothing reaches the threshold |
| `img.find_all(template, ...)` | Every match, overlaps removed, best first |
| `img.score_map(template, ...)` | The score of every position as a gray f32 image |
| `mw.Template(image, name=None, mask="alpha")` | A template for a matcher |
| `mw.Matcher(templates, metric="auto", tolerance=0.0)` | Several templates searched together (`find`, `find_all`) |

A `Match` has `x`, `y`, `width`, `height`, `score`, `rect`, `center`, `template` (the name of
the template, or its index when it has no name) and `index`. To make a `Match` yourself, give
`template` as a name or a number; a number is the index too, so an `index` given with it must be
the same (`InvalidArgumentError` otherwise). `Matcher.find` and
`Matcher.find_all` also take a NumPy array (or any buffer) as the input image; give `layout="bgr"` or `layout="bgra"` for OpenCV frames.

For large templates, `auto` usually selects `zncc`.
For correlation metrics such as `zncc`, `find` and `find_all` can skip positions on 8-bit images
when the best possible score there is too low. This works with templates up to about 210,000 pixels
in color (463×463) and 370,000 pixels in gray (610×610). With transparency or a mask, the limit is
65,536 pixels (256×256).

Larger templates and 16-bit images are scored at every position. On 8-bit images, miwake can use a
fast Fourier transform (FFT) to compute many scores together. This helps when few positions can be
skipped or when you ask for a full `score_map`. To reduce the amount of work, set `roi` to the area
where you expect a match or crop the template to a distinctive part.

Use `hit.center_pixel` for integer click coordinates. It gives
`(hit.x + hit.width // 2, hit.y + hit.height // 2)` in the searched image, including
the offset of an `roi` passed to `find` or `find_all`.

Mark a match on an RGB image with a circle.

```python
hit = screen.find(template, threshold=0.95)
if hit is not None:
    marked = screen.draw_circle(hit.center_pixel, 12, (1.0, 0.0, 0.0), thickness=3)
    marked.save("marked.png")
```

The original image stays unchanged. In this example the red pixels are more than 9
and at most 12 pixels from the center. Radius and thickness are positive integers.
Thickness defaults to 1 and fills the disk when it reaches or exceeds the radius.
Colors replace pixels as in `draw_rect`. Clipping at the image edges keeps the center fixed.

## Text recognition

The wheel ships without OCR models. Run this once in the same Python environment to download the matching models and install them where `OcrEngine()` looks for them.

```bash
python -m miwake models install
```

Set `MIWAKE_MODEL_DIR` for both commands and Python programs to use another directory. The installer also accepts `--model-dir DIR` for a single installation. [Manual installation and default paths](ocr.md#download-and-install-the-ocr-models)

| Operation | CLI | Python | Rust |
|---|---|---|---|
| Detection area | `--roi X,Y,WIDTH,HEIGHT` | `recognize(roi=...)` | `Engine::recognize_in` |
| Allowed characters | `--allowed-chars TEXT` | `allowed_chars` | `Options::allowed_chars` |
| Model directory | `--model-dir DIR` | `OcrEngine(model_dir=...)` | `Engine::open_dir` |
| Trim vertical margins of supplied horizontal lines | `--trim-line-margins` | `OcrEngine(trim_line_margins=True)` | `Engine::with_trimmed_line_margins` |
| Correction dictionary | Unavailable | Unavailable | `Engine::with_dictionary` |

Use `mw.OcrEngine(model_dir="models")` to select a directory for one engine. Choose either a file with `model` or a directory with `model_dir`. Set `trim_line_margins=True` on the engine to reduce wide, uniform top and bottom margins on horizontal lines passed to `recognize_lines` or `recognize_line`. The reported boxes stay unchanged.

Load the models once and reuse them for multiple images. With no path, `OcrEngine()` reads the default set that the installer placed in `MIWAKE_MODEL_DIR` or the platform’s user data directory under `miwake/models`: the recognition model, the line detector and its scale. A directory without the set file (`miwake-ocr-default.txt`) loads its recognition model alone and finds lines by projection and connected components.

```python
engine = mw.OcrEngine()
page = engine.recognize(mw.open("page.png"))
for line in page.lines:
    print(line.text, line.bbox, line.confidence)
print(page.detection, engine.model_path, engine.detector_path)
```

`beam_width` (0 to 100, default 5) and `beam_threshold` (0 to 1, default 0.5) are deprecated. Only lines below the confidence threshold enter beam search. A width of 0 or 1, `charset="jis"` or `allowed_chars` disables the search. Increasing either value takes more time and rarely changes the text with current models. A width above 100 raises `InvalidArgumentError`.

Use the default `mode="auto"` to read each line once. The deprecated `mode="accurate"` takes a majority vote across the original image and versions with thicker and thinner strokes. [On 605 lines](https://github.com/owayo/miwake/issues/298), this took about four times as long and increased character errors from 33 to 40.

`detector` chooses how lines are found, and `detector_scale` scales the input of the detector (default: the scale of the set, or 1 for a detector given here). When no scale is given and the default is 1, images about the size of part of a screen, such as 853×480 or 1000×200, are enlarged by 1.5 ([conditions](ocr.md#line-detection-and-model-selection)). A scale without a detector is an error.

| Arguments | Line detection |
|---|---|
| `OcrEngine()` | Follows the default set. Projection and connected components without a set |
| `OcrEngine(detector=False)` | Projection and connected components. No detector model is loaded |
| `OcrEngine(detector=True)` | `miwake-det-db-small.mwk` of the model directory |
| `OcrEngine(detector="det.mwk")` | That detector model |
| `OcrEngine("rec.mwk")` | Loads one recognition model without the set, with projection and connected components (`detector=True` is the detector in the same directory) |

Images whose short side is 64 px or less, or whose long side is 96 px or less, use projection and connected components even with a detector model, which then only checks where the text is. `page.detection` is the method used for the image (`"learned"` or `"classic"`), and `page.detector_scale` is the requested scale for learned detection. `page.effective_detector_scale` is the scale after enlarging the image or clipped ROI by 1.5 or fitting it to the detector input limits, before rounding each dimension to a multiple of 32. Both values are `None` for classic detection and supplied regions. For [large or tall pages](ocr.md#reading-specific-regions-and-lines), detect lines in smaller areas to avoid shrinking the text.

`OcrResult` and `TextLine` compare by value. Their `repr` shows the fields, including ruby boxes. You can copy them or save and restore them with `pickle` without loading the models again.

Every line in the `page.lines` of `recognize` has text. A detected box in which nothing is read (a box on an icon or a frame, for example) is left out. `recognize_lines`, which reads given regions, keeps one line per region, as described below.

To detect lines inside a dialog, use `engine.recognize(image, roi=(120, 80, 360, 180))`.
Pass a `Rect` or a nonnegative `(x, y, width, height)` tuple. The right and bottom edges
are clipped to the image. An empty rectangle or one entirely outside the image raises
`InvalidArgumentError`. A blank area returns a page with no lines.

Detection and scale selection use only the clipped area, just as for a manual crop.
`page.width` and `page.height` describe the input image. Line and ruby boxes use its
coordinates, so a box at (8, 12) in the example crop starts at (128, 92) in the result.
Omit `roi` or pass `None` to read the whole image.

The `charset` argument to `recognize`, `recognize_lines` and `recognize_line` selects the decoding candidates.
The default `"ja"` keeps Japanese kanji (JIS X 0213 and Windows Japanese extensions), kana, English letters, numbers, symbols and spaces.
Of the Greek letters, it keeps the ones used in units and symbols that do not look like English letters (α β γ δ θ λ μ π σ φ ω Γ Δ Θ Λ Π Σ Φ Ω).
Use `charset="full"` for all model classes, for example when a name contains a rare kanji outside that list.
The older `"jis"` uses a separate list that excludes spaces and some symbols, and disables beam search.

`"ja"` also leaves out some old forms of kanji (kyūjitai): 95 of the forms that the Jōyō kanji table gives next to
the current forms, such as 戰, 步 and 學. This keeps a small 戦 from being read as 戰. The list has the old forms
that are confused with their current forms, and those that are still read as the current form without them.
Old forms that look very different from the current form (龍, 澤, 國) stay available with `"ja"`.
A character written in an excluded old form ([list](../crates/miwake-ocr/src/ja_old_forms.txt)) is usually read as
its current form, but it can also become another character or be dropped; use `charset="full"` to keep the old
forms available. `"jis"` keeps the old forms.

For a counter, use `engine.recognize(image, allowed_chars="0123456789/")`. Decoding
keeps the listed characters in the selected `charset` and the CTC blank. It skips automatic spacing and the small-kana correction. The decoder skips unlisted separators (`,`, `.`, `:`, `/` and their full-width forms).
With digits only, `1,000` becomes `1000` and `2/2` becomes `22`. Include a separator in the list to keep it.
The decoder may read other unlisted characters as similar listed ones, such as `o` as `0` when only digits are listed.
Symbols that look the same match whichever code point the list uses (`・` and `·`, `〜` and `～`, `−` and `-`, `µ` and `μ`). `–`, `—` and `ー` stay separate characters. The text can come back with another code point than the listed one (`10・20` read with `・` in the list is `10·20`).
Character widths are still normalized (narrow Latin letters, digits and punctuation, full-width katakana).
An old form that `"ja"` leaves out is not selected even when `allowed_chars` lists it. To allow old forms,
combine the list with `charset="full"`, as in `engine.recognize(image, charset="full", allowed_chars="挑戦戰")`.

### Reading given regions

When the positions of the lines are known (a subtitle area, the labels of a UI, the output of
another detector), pass them to `recognize_lines`. It reads each region as one line, without
detecting lines.

```python
regions = [
    mw.LineRegion((40, 600, 1200, 48)),
    mw.LineRegion(mw.Rect(1180, 80, 40, 400), direction="vertical"),
]
page = engine.recognize_lines(mw.open("page.png"), regions)
for region, line in zip(regions, page.lines):
    print(region.rect, repr(line.text))

# an image that was cropped to one line is read as one line
line = engine.recognize_line(mw.open("line.png"))
print(line.text, line.confidence)
```

- `page.lines` has one line for each region, in the same order. A region where nothing is read
  gives a line with an empty `text`. `page.detection` is `"given"`.
- In `LineRegion(rect, direction="horizontal")`, `rect` is a `Rect` or `(x, y, width, height)`.
  The direction is horizontal when omitted. To read a line again, use
  `mw.LineRegion(line.bbox, direction=line.direction)`.
- A rectangle is cropped as given. For a horizontal region of two or more glyphs, leave about
  one eighth of the line height blank above and below them: small text in a rectangle that ends
  at the ink is misread as similar glyphs more often (the boxes that `recognize` returns include
  the margins that detection added). A vertical region is prepared like a detected vertical line
  (punctuation and corner brackets in their vertical forms are turned into the forms the model
  reads, and margins in the background color are added on both sides of the column; pixels
  outside the rectangle are not copied), so the rectangle may be tight around the ink. An empty
  rectangle, or one that leaves the image, raises `InvalidArgumentError` and names the region
  (`regions[2] ...`).
- Regions are read like the lines of `recognize`: `mode`, `charset`, `beam_width`,
  `beam_threshold` and `allowed_chars` apply. Ruby is not separated (there is no
  `ruby_separation`), and a single kana is not turned into its small form by its position.
- `recognize_line(image, direction="horizontal")` is the same as passing the whole image as one
  region, and returns a `TextLine`. `recognize` detects lines again inside an image that was
  cropped to one line, and may read a border or the edge of the next line as a line.

## Pipelines

```python
recipe = mw.Pipeline().gray().resize(width=320)
text = recipe.to_json()                  # JSON version 1: defaults written, None left out
out = mw.Pipeline.from_json(text).run(img)
```

`Pipeline` methods take the same parameters as the `Image` methods and return a new pipeline.
Adding an operation checks the names, the types and what making the operation checks (such as
a resize without a size); the other values (such as the levels of `posterize`) are checked when
the pipeline runs. `from_json` checks the same things at the same times, and raises
`UnsupportedFormatError` for a version other than 1. `to_json` raises `InvalidArgumentError`
for NaN and infinities, which JSON cannot hold. `mw.Pipeline.JSON_SCHEMA_V1` is the JSON Schema.

## NumPy and other buffers

`np.asarray(img)` is a read-only view of the pixels, without a copy. Use `np.array(img)` for a
writable copy. Inputs are objects with the buffer protocol: `bytes`, `bytearray`,
`memoryview`, `numpy.ndarray` and others, with uint8, uint16 or float32 elements in the native
byte order, of shape (H, W) or (H, W, C).

Mutable inputs are copied before image processing, matching and decoding.

| Input | `Image.from_buffer` (kept) | `Matcher.find_all` etc. (one call) |
|---|---|---|
| `bytes`, a read-only `memoryview` of `bytes`, `mw.Image` | Shared, no copy | No copy |
| `bytearray`, a writable `memoryview` | Copied | Copied |
| `numpy.ndarray` (read-only ones too) | Copied | Copied |

When you pass `roi` to `Matcher.find` or `Matcher.find_all`, inputs that need a copy
are copied only within that rectangle. Coordinates still refer to the original image.

- `copy=True` always copies. `copy=False` never copies: it raises `InvalidArgumentError` when
  the input could change later or its strides need a copy. A read-only NumPy array can still
  change through another view, so it is copied too.
- Synchronize writers to an array or external buffer while its input snapshot is being taken.
- Arrays with negative strides, transposed arrays and other non-packed arrays are copied.
- A 1-D buffer of raw pixels needs `layout`, `width` and `height`, and takes `stride` (bytes
  from one row to the next) and `sample_type`.
- Buffers of other numbers of dimensions (0, or 4 and more) raise `InvalidArgumentError`; values
  without the buffer protocol raise `TypeError`.
- `decode` and `icc_profile` read the bytes of any C-contiguous buffer in memory order, whatever
  its number of dimensions (0 included).

## Pillow

`mw.Image.from_pil(im)` and `img.to_pil()` convert without changing the pixels. Modes `L`,
`LA`, `RGB`, `RGBA` (and `La`, `RGBa` as premultiplied alpha), `I;16` and `F` map directly;
`1`, `P`, `PA` and `RGBX` are expanded first; other modes raise `UnsupportedFormatError`. BGR
images are reordered to RGB for Pillow. The ICC profile is kept.
If the Pillow image has a transparent color (for example, from a PNG with a `tRNS` chunk),
`from_pil` expands `1` and `L` to gray with alpha and `RGB` and `P` to RGBA.
An existing alpha channel takes precedence.

## OpenCV compatibility

`miwake.compat` has `cv2.matchTemplate` and `cv2.minMaxLoc` with the same arguments and
results (it needs NumPy):

```python
from miwake import compat as cv2

result = cv2.matchTemplate(frame, icon, cv2.TM_CCOEFF_NORMED)
_, score, _, (x, y) = cv2.minMaxLoc(result)
```

The same functions are available as `match_template` and `min_max_loc`.

When you omit `result`, `matchTemplate` returns a writable `float32` array backed by the
score buffer. The array has `OWNDATA=False`. Views keep the buffer alive, and each call
uses storage independent of the inputs and other results. If you pass `result`, the
function writes the scores to that array after the computation finishes.

When you mix an `Image` and a three-channel array, the array follows the order of the
`Image`. For example, use `layout="bgr"` for a template paired with an OpenCV BGR frame.
Two arrays must use the same order. Two `Image` inputs retain their own layouts.

Inputs with 2 or 4 channels raise `UnsupportedFormatError`, because miwake does not match alpha
as a color channel; drop it first. Masks hold 0 and nonzero (uint8) or 0 and 1 (float32), not
weights. `TM_CCOEFF_NORMED` with a template of a single value raises `InvalidArgumentError`,
because its score is undefined (unmasked OpenCV matching returns one at every position).

Without a mask, `TM_SQDIFF_NORMED` caps the score at 1.0. With a mask, even one that
includes every pixel, scores may exceed 1.0. The native `Image.score_map` method with
`metric="ssd_normed"` has no such cap.

## Exceptions

Every error of miwake is a subclass of `mw.Error`, one class per kind. Each also derives from
the built-in exception that code catching built-in errors expects. Arguments of a wrong type
raise the built-in `TypeError`. Integer parameters take `int` and NumPy integers (any value with
`__index__`) but not `bool`, and an integer out of range raises `InvalidArgumentError`, however
large it is. Number parameters take `int`, `float` and NumPy numbers but not `bool`, and a number
too large to represent raises `InvalidArgumentError` too.

| Class | Also | Raised when |
|---|---|---|
| `InvalidArgumentError` | `ValueError` | A value is out of range or does not fit the image |
| `UnsupportedFormatError` | `ValueError` | A file format or a combination of pixel formats is not supported |
| `DecodeError` | `ValueError` | An image file is broken |
| `EncodeError` | `ValueError` | An image cannot be written in the requested format |
| `LimitExceededError` | `ValueError` | An image is larger than the pixel limit |
| `IoError` | `OSError` | A file cannot be read or written (`errno` is set) |
| `IoError.FileNotFoundError` and others | `FileNotFoundError`, ... | The same for missing files, denied access, ... |
| `TimeLimitError` | `TimeoutError` | The `deadline` of a search ran out |
| `CancelledError` | | The operation was cancelled |
| `InternalError` | `RuntimeError` | A bug in miwake (a Rust panic included) |

## Development

The operation methods (`bindings/python/src/generated/ops.rs`) and the type stubs
(`bindings/python/python/miwake/_miwake.pyi`) are generated by `cargo xtask codegen` from the
operation declarations; do not edit them by hand. The hand-written classes of the stubs (the
attributes of `Image`, `Rect`, `Match` and so on) are declared in the template
`xtask/src/codegen/python_stub.pyi`, with the same docstrings as the doc comments in
`bindings/python/src/`. The tests run the shared
[conformance cases](../conformance/README.md) and check the stubs against the module.

With [mise](https://mise.jdx.dev) (Python, uv, maturin and mypy are pinned in `mise.toml`):

```bash
cd bindings/python
mise exec -- uv sync                       # test dependencies into .venv
mise exec -- maturin develop --uv          # build the extension into .venv
mise exec -- uv run --no-sync pytest
mise exec -- mypy --strict --python-executable .venv/bin/python typechecks/numeric_inputs.py
```

On Windows, replace `.venv/bin/python` with `.venv/Scripts/python.exe`. The type checks cover NumPy numeric arguments, invalid inputs and the types of returned values.
