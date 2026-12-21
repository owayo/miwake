<p align="center">
  <img src="docs/images/app.png" alt="miwake logo" width="128" height="128">
</p>

<h1 align="center">miwake</h1>

<p align="center">Image processing, template matching and Japanese OCR in pure Rust, with a CLI and Python bindings.</p>

<h3 align="center">Supported platforms</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Linux-FCC624?logo=linux&amp;logoColor=black" alt="Linux">
  <img src="https://img.shields.io/badge/macOS-000000?logo=apple&amp;logoColor=white" alt="macOS">
  <img src="https://img.shields.io/badge/Windows-0078D6" alt="Windows">
</p>

<p align="center">
  <a href="https://github.com/owayo/miwake/actions/workflows/ci.yml"><img src="https://github.com/owayo/miwake/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/owayo/miwake/releases/latest"><img src="https://img.shields.io/github/v/release/owayo/miwake" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="MIT OR Apache-2.0"></a>
  <a href="https://pypi.org/project/miwake/"><img src="https://img.shields.io/pypi/v/miwake" alt="PyPI"></a>
  <a href="https://crates.io/crates/miwake"><img src="https://img.shields.io/crates/v/miwake" alt="crates.io"></a>
</p>

<p align="center">
  <a href="README.en.md">English</a> |
  <a href="README.md">日本語</a>
</p>

---

## Features

- Locate templates in a screenshot, return the best match or its center pixel, and compute a score for every candidate position.
- Crop, quantize colors, resize and convert images. Save a processing pipeline as JSON to reuse the same operations from the CLI or a binding.
- Recognize text offline with a local recognition model. The CLI, Python package and Rust library share the inference engine.

## Benchmarks

### Japanese OCR speed

We measured OCR on 23 screenshots and on 605 individual lines cropped from those screens. Times are medians with four CPU threads.

| Task | miwake 26.12.118 | PaddleOCR 3.8.0 |
|---|---:|---:|
| Detect and recognize all lines on a screen | 0.73 s/screen | 2.40 s/screen |
| Recognize one cropped line | 17.6 ms/line | 59.2 ms/line |

Both libraries used PP-OCRv6 small for detection and PP-OCRv6 medium for recognition. miwake's classifier is fine-tuned for Japanese kanji. The full-screen runs returned 786 lines for miwake and 757 for PaddleOCR. The second row isolates recognition by giving both libraries identical crops.

### Full-screen template matching

We cropped templates from 19 screens at 1,280×720 and searched the entire screen after JPEG compression. All three implementations used normalized correlation with a threshold of 0.8. A result counted as correct only if the best match landed at the exact original coordinates. Times are medians per search with four CPU threads.

| Template | Correct (all three) | miwake 26.12.118 | OpenCV 4.14.0 | OpenCV 5.1.0 |
|---|---:|---:|---:|---:|
| 32×32 | 54 / 59 | 3.14 ms | 33.23 ms | 23.68 ms |
| 64×64 | 63 / 69 | 3.82 ms | 39.95 ms | 27.22 ms |
| Overall | 117 / 128 (91.4%) | 3.58 ms | 39.42 ms | 26.57 ms |

### Small-template accuracy and speed

We searched 96×96 RGB regions from 336 screenshots for square templates 1, 2, 4, 8 or 16 pixels across. Of the 6,410 cases, 5,608 required a correct location. The remaining 802 required rejecting a region after a brightness shift left no candidate within the color tolerance. Each library used one thread.

| Method | Correct locations | Correct rejections | Overall accuracy | Median per search |
|---|---:|---:|---:|---:|
| miwake 26.12.118 `auto` | 5,587 / 5,608 | 802 / 802 | 99.67% | 0.022 ms |
| OpenCV 4.14.0 `TM_CCOEFF_NORMED` | 3,979 / 5,608 | 0 / 802 | 62.07% | 0.245 ms |
| OpenCV 5.1.0 `TM_CCOEFF_NORMED` | 3,979 / 5,608 | 0 / 802 | 62.07% | 0.251 ms |
| OpenCV 4.14.0 `TM_SQDIFF` | 5,587 / 5,608 | 768 / 802 | 99.14% | 0.288 ms |
| OpenCV 5.1.0 `TM_SQDIFF` | 5,587 / 5,608 | 768 / 802 | 99.14% | 0.275 ms |

At these sizes, miwake's `auto` uses the maximum absolute channel difference and breaks ties by choosing the lowest mean squared difference. Normalized correlation can remain high after a brightness shift, which puts it at a disadvantage when a color change should count as a mismatch. [Thresholds and results by case](docs/python.md#small-template-results)

<details>
<summary>Hardware and measurement procedure</summary>

- On December 20, 2026, we benchmarked the PyPI build of miwake 26.12.118 and the other libraries on Windows 11 x64 with a Ryzen 7 5700X and Python 3.12.14. We limited every benchmark process to one logical CPU per physical core.
- For each input we ran one warm-up and took the median of three timed calls. The tables show the median across inputs from the first of two runs. All reported times were within 2% of the second run. We excluded model loading, image loading, cropping and input conversion.
- OCR used 19 screens at 1,280×720 and two each at 1,136×640 and 960×640. We reused the engines and passed one screen at a time to `OcrEngine.recognize` and `PaddleOCR.predict`. For recognition alone, we expanded each annotated box by 2 px on all sides and passed one crop at a time to `recognize_line` and `TextRecognition.predict`.
- PaddleOCR used PaddlePaddle 3.2.2 with oneDNN. We capped the long side at 1,280 px for detection and set the recognition batch size to six for full screens. We disabled document orientation, text line orientation and document unwarping.
- We took full-screen templates from the center of each screen and the centers of its four quadrants. We excluded repeated patches and patches where the square root of the mean of the three channel variances was at most 2. We encoded each search image as JPEG with Pillow 13.0.0 (quality 80, 4:2:0).
- Matching times include finding the best location or rejecting the match using miwake's `find` and OpenCV's `matchTemplate` plus `minMaxLoc`. Full-screen searches used `zncc` and `TM_CCOEFF_NORMED`, respectively.

</details>

<details>
<summary>CPU performance before and after optimization</summary>

We tested thread reuse, early rejection of template candidates and smaller convolution buffers together. We alternated between release builds of the [baseline](https://github.com/owayo/miwake/commit/8a329dc001e99a6dc0fb95194480690aa3d430bf) and the optimized code, calling the Python API on identical inputs. The last column shows the reduction in median latency.

| Operation | Inputs | Before | After | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 1,355.1 ms | 1,235.4 ms | 8.8% |
| Recognition of cropped lines | 605 lines | 35.47 ms | 32.80 ms | 7.5% |
| Full-screen matching (normalized correlation) | 128 cases | 4.218 ms | 3.929 ms | 6.9% |
| Small-template matching (maximum color difference) | 1,427 cases | 0.2504 ms | 0.0300 ms | 88.0% |

Both builds returned the same OCR text, boxes, directions and confidence scores, and the same match coordinates, scores and no-match decisions on every input. We used the same hardware, thread counts and repetitions as above. We regenerated the small-template inputs using the same procedure, so some differ from those in the OpenCV comparison.

After 26.12.114 we reworked how inference buffers are allocated and how matrix products are laid out, the depthwise convolution, GELU and pooling kernels, and how short lines are read together. This table compares [26.12.114](https://github.com/owayo/miwake/commit/ee56ec0661a8ed2c0d2f381a393b25a8bb743974) with the reworked code using the same procedure. Its last column is the median of the per-input reductions.

| Operation | Inputs | Before | After | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 1,288.6 ms | 831.7 ms | 31.0% |
| Recognition of cropped lines | 605 lines | 31.94 ms | 21.48 ms | 31.9% |

Both builds returned the same text, boxes, directions and confidence scores on every input. The full-screen row was measured without two changes: a region without text no longer yields a single weakly supported character, and lines where nothing was read are left out of the page result. With them, the 23 screens return 786 lines instead of 789 (three one-character lines disappear and the other 786 lines are unchanged). Template matching was not changed.

After 26.12.116 we made four changes, released in 26.12.117: recognition reuses its workspaces from line to line, the AVX2 matrix product computes each strip in one call, the detector input is built in parallel from a normalization lookup table, and the next line starts as soon as any line finishes. This table compares the [code before](https://github.com/owayo/miwake/commit/06c26e9738ca56a269b19764b229ee4ee2d8f17f) and [after](https://github.com/owayo/miwake/commit/8d7cafd05f6e2e9f6bc7a8c72f33efffa7ce1acb) these changes using the same procedure. Its last column is also the median of the per-input reductions.

| Operation | Inputs | Before | After | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 822.6 ms | 730.3 ms | 10.6% |
| Recognition of cropped lines | 605 lines | 21.39 ms | 18.11 ms | 12.4% |

Both builds returned the same text, boxes, directions and confidence scores on every input. Template matching was not changed.

#### Faster OCR and template matching in 26.12.119

OCR now processes more rows per matrix multiplication step and reduces work in convolution and character selection. Full-screen matching computes pixel sums for adjacent positions together. Small searches check for an exact match first. Python's `find` runs short, single-threaded searches on the calling thread.

On December 20, 2026, we built [26.12.118 from source](https://github.com/owayo/miwake/commit/57cb5ee352f345a990e07750243e5e8dde83948d) and [the optimized code](https://github.com/owayo/miwake/commit/ea7ed0bb0f893d28f09577cbf09df6ca2ab6f6f8) with the same release settings. We alternated between builds in Python using the same inputs and thread counts as above. The table shows the first of two runs. Times are medians across inputs. The last column gives the median of the reductions calculated separately for each input.

| Operation | Inputs | 26.12.118 | Updated | Reduction |
|---|---:|---:|---:|---:|
| Full-screen line detection and recognition | 23 screens | 728.4 ms | 686.2 ms | 5.7% |
| Recognition of cropped lines | 605 lines | 18.29 ms | 16.25 ms | 10.7% |
| Full-screen matching (`zncc`) | 128 cases | 3.62 ms | 3.10 ms | 12.9% |
| Small-template matching (`auto`) | 6,410 cases | 22.7 µs | 4.3 µs | 82.5% |

Both runs gave identical OCR text, boxes, directions, confidence scores and ruby positions. Match locations, scores and no-match decisions also agreed on every input. We verified the same outputs on additional inputs. Median reductions were 5.7% for OCR on 11 screens, 12.8% for 96 full-screen searches and 82.5% for 5,445 small-template searches from 298 frames.

</details>

## Installation

| Package | Install |
|---|---|
| Python library (CPython 3.11+) | `python -m pip install miwake` |
| Rust library with Japanese OCR | `cargo add miwake --features ocr` |
| Command-line tool | `cargo install miwake-cli --locked` |

### Download and install the OCR models

**OCR requires a separate model download.** The Rust crates, Python package and CLI ship without the weights. Skip this step for image processing and template matching.

Run the installer once with the CLI. For Rust, use the CLI version matching your library.

```bash
miwake models install
```

For Python, run the installer in the environment where you installed `miwake`.

```bash
python -m miwake models install
```

Either command downloads the recognition model, line detector and settings from the matching [GitHub Release](https://github.com/owayo/miwake/releases). It checks `SHA256SUMS` and skips files that already match. Rust's `miwake::ocr::Engine::load_default()`, Python's `miwake.OcrEngine()` and `miwake recognize` share the installed files and work offline.

| System | Default model directory |
|---|---|
| Windows | `%LOCALAPPDATA%\miwake\models` |
| macOS | `~/Library/Application Support/miwake/models` |
| Linux | `$XDG_DATA_HOME/miwake/models` or `~/.local/share/miwake/models` if unset |

To use another directory, set `MIWAKE_MODEL_DIR` for both installation and OCR. Use `--model-dir DIR` to override it for a single command.

**Manual installation.** Create the directory above. Download these three files from the [release matching your version](https://github.com/owayo/miwake/releases), verify them against its `SHA256SUMS` and save them together. Rename only the settings file.

| Release asset | Save as | Purpose |
|---|---|---|
| `miwake-ocr-ja.mwk` | `miwake-ocr-ja.mwk` | Recognition model that reads Japanese text one line at a time |
| `miwake-det-db-small.mwk` | `miwake-det-db-small.mwk` | Line detector that locates lines of text in an image |
| `OCR-DEFAULT-SET.txt` | `miwake-ocr-default.txt` | Settings file that specifies the default recognition model, line detector and image scale for line detection |

### Prebuilt packages

Download the archive for your OS and CPU from [GitHub Releases](https://github.com/owayo/miwake/releases/latest), check it against `SHA256SUMS`, then extract it. Put `miwake` (`miwake.exe` on Windows) on your `PATH`. The release also includes Python wheels. The Linux wheels require glibc.

| System | CLI archive |
|---|---|
| Linux x86-64 / ARM64 | `miwake-{x86_64,aarch64}-unknown-linux-gnu.tar.gz` |
| macOS Intel / Apple silicon | `miwake-{x86_64,aarch64}-apple-darwin.tar.gz` |
| Windows x64 | `miwake-x86_64-pc-windows-msvc.zip` |

The standalone [Windows](https://github.com/owayo/miwake/blob/main/install_ocr_model.bat) and [macOS](https://github.com/owayo/miwake/blob/main/install_ocr_model.sh) scripts use the latest release by default. To choose a specific release for the scripts or `models install`, set `MIWAKE_OCR_RELEASE_URL` to `https://github.com/owayo/miwake/releases/download/<tag>`.

## Usage

### Command line

```bash
# Apply operations in the order given, and write the result
miwake convert in.jpg out.png --crop 100,80,640,360 --levels 0.05,0.95,1.2 --resize 320x
# Operations from a pipeline JSON file, mixed with options
miwake convert in.jpg out.png --pipeline recipe.json --gray
# The best match (exit code 0 when found, 1 when not), or every match as JSON
miwake find screen.png icon.png --threshold 0.9
miwake find screen.png icon.png --all --json
# Format, size, channel layout and EXIF orientation
miwake info photo.jpg
# Read the text and return line positions and confidence scores
miwake recognize page.png --format json
```

The operation options are generated from the same declarations as the methods, and the result is pixel-for-pixel the same as calling the methods in the same order. See the [command-line reference](docs/reference/cli.md) ([日本語](docs/reference/cli.ja.md)) for the value syntax, every option, the output formats and the errors.

### Japanese OCR

Once the model is installed, run `miwake recognize page.png` for plain text or add `--format json` for line positions and confidence scores. Rust callers can reuse loaded models with `miwake::ocr::Engine::load_default()` and `engine.recognize(&image, &options)`. `Engine::open(path)` loads one recognition model without the default set. OCR returns narrow Latin letters, digits, spaces and punctuation with narrow equivalents, and full-width katakana. For example, `￥９，０００　ﾎﾟｲﾝﾄ` becomes `¥9,000 ポイント`.

The default `--charset ja` keeps Japanese kanji (JIS X 0213 and Windows Japanese extensions), kana, English letters, numbers, symbols and spaces. This helps prevent misreading 縮 as 缩 while retaining kanji shared with Chinese. For names or other text with characters outside this set, use `--charset full` (`charset="full"` in Python or `Charset::Full` in Rust) to enable all model classes.

`ja` also leaves out some old forms of kanji (kyūjitai): 95 of the forms that the Jōyō kanji table gives next to the current forms, such as 戰, 步 and 學. This keeps a small 戦 from being read as 戰. The list has the old forms that are confused with their current forms, and those that are still read as the current form without them. Old forms that look very different from the current form (龍, 澤, 國) stay available with `ja`. A character written in an excluded old form ([list](crates/miwake-ocr/src/ja_old_forms.txt)) is usually read as its current form, but it can also become another character or be dropped; use `--charset full` to keep the old forms available.

When the positions of the lines are known (a subtitle area, the labels of a UI, the output of another detector), read them without detecting lines. `miwake recognize page.png --regions regions.json` reads each listed region as one line, and `miwake recognize line.png --line` reads the whole image as one line (`--line=vertical` for a vertical line). The output has one line per region, in the order given. Rust callers use `engine.recognize_lines(&image, &regions, &options)` and `engine.recognize_line(&image, direction, &options)`, and Python callers `engine.recognize_lines(image, regions)` and `engine.recognize_line(image)`.

If wide margins make the text in a horizontal label too small, add `--trim-line-margins` to `--line` or `--regions`. This reduces the top and bottom margins slightly when both have a nearly uniform background. The output boxes stay the same. In Rust, use `engine.with_trimmed_line_margins()`.

### Line detection and model selection

Both models use MWK v2.0. PP-OCRv6 small (`miwake-det-db-small.mwk`) locates text lines. PP-OCRv6 medium (`miwake-ocr-ja.mwk`) reads them with a classifier fine-tuned for Japanese kanji. On 605 lines from 23 screens with annotated line positions, the character error rate fell from 1.56% to 1.50% after fine-tuning. Scoring normalizes character widths and ignores spaces. [Evaluation (Japanese)](docs/model-format-design.ja.md#pp-ocrv6-medium-の追加学習) · [Model format](docs/model-format.md)

The CLI (with or without `--model-dir`), Rust's `Engine::load_default()` and `Engine::open_dir()`, and Python's `OcrEngine()` read `miwake-ocr-default.txt` in the model directory.

| Condition | Line detection |
|---|---|
| Page with the default settings | PP-OCRv6 small at scale 1 |
| Short side at most 64 px or long side at most 96 px | Projection and connected components |
| No settings file | Projection and connected components, even with a detector file present |
| `--no-detector` or Python's `OcrEngine(detector=False)` | Projection and connected components even for full pages |

If the settings name a missing or broken model, miwake returns an error without switching models.

Pass `--detector=FILE` or `OcrEngine(detector=path)` for a specific detector file. The detector reads at the original scale, rounded to multiples of 32 and capped at 1920×1088. Use `--detector-scale 1.5` for small text. With `--format json`, the output names the loaded models (`models`) and the detection method and scale used for the image (`pages[0].detection`).

To get the bounding boxes of furigana attached to each line, run `miwake recognize page.png --ruby --format json`. The learned detector can also attach furigana inside a dark panel on a light page or a light panel on a dark page. When a vertical column and its final punctuation get separate boxes, the learned detector can join them if the outline and reading agree. Ambiguous symbols keep their own line. When the detector leaves a `一` or `ー` at the start or end of a horizontal line out of the box, the line is also read with the box extended to the bar, and the extended box is used only when the bar reads as a bar character (`一`, `ー`, or a hyphen or dash) and the rest of the reading is unchanged.

With projection and connected components, a horizontal line at least 8 px tall whose ink is wider than 1.5 times its height gets a box that includes the same number of ink-free rows above and below it. The usual limit on each side is one eighth of the original box height, rounded up. Two exceptions apply when the binarized strokes reach both the top and bottom of the box. A 6–7 px line with a glyph gets up to 1 px on each side. A 10–12 px line gets up to 4 px on each side if it has at least two glyphs and the ink covers at least half of its bounding box. A line taken as a single glyph (ink no wider than 1.5 times its height), a line with no ink-free row on one of the two sides, the band of a panel whose brightness is the reverse of the page's, and a line with an input image of its own (such as a label taken from a color panel) keep their boxes. A box that ends at the ink makes small text easier to misread as similar glyphs. This method skips long solid rules separated from the text. This method recognizes vertical text beside rules even on wide pages. When a frame encloses multiple columns and its lines are separated from the text, it returns each column separately from right to left. On vertical pages it can also separate columns inside a panel with inverted contrast. On a dark page with a wide light panel, it looks for lines of light text above the panel as well. A small row above a line (a column to its right, in vertical text) is taken out as furigana only when the line has a glyph that the small row is not over, when the line is long, or when the ink of the small row has the shape of glyphs (kana furigana, or a small caption over a value). In an image made only of glyphs with an upper and a lower part (the single glyph 岩, or the word 草花), the upper parts form such a small row, so the row is kept in the line. For the same reason, furigana over every glyph of a short line is not separated when its glyphs are so small that they touch, or when it is a single glyph over two or more glyphs of text, and `--ruby` returns no box for it.

OCR can invert light text on a uniform dark background even when JPEG compression leaves shallow dark fringes around the strokes.

For historical reference, we compared the two detection methods on 23 screens with miwake 26.12.105 and the PP-OCRv6 small recognizer (Ryzen 7 5700X, 4 threads). These times include CLI startup and model loading.

| Detector | Median time per screen | Peak working set |
|---|---|---|
| Projection and connected components | 0.26 s | 97 MiB |
| PP-OCRv6 small | 0.79 s | 259 MiB |

### Python

```python
import miwake as mw

screen = mw.open("screen.png")
hit = screen.find(mw.open("icon.png"), threshold=0.9)  # Match or None
if hit:
    print(hit.x, hit.y, hit.center_pixel, hit.score)

out = screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320)
out.save("out.png")
```

`center_pixel` gives integer coordinates for a click. The Python package (`bindings/python`, CPython 3.11 or later) has the same operations, parameters and defaults as keyword arguments, copies mutable NumPy input before processing, and raises one exception class per error kind. See the [Python guide](docs/python.md) ([日本語](docs/python.ja.md)).

### Rust

```rust
use miwake::prelude::*;
use miwake::{Levels, ResizeOptions};

fn main() -> miwake::Result<()> {
    // The EXIF orientation is applied to the pixels.
    let img = miwake::open("photo.jpg")?;
    let levels = Levels { black: 0.1, white: 0.9, ..Levels::default() };
    let out = img
        .crop(Rect::new(0, 0, 640, 480))?
        .gray()?
        .levels(&levels)?
        .resize(&ResizeOptions::width(320)?)?;
    out.save("out.png")?;
    Ok(())
}
```

Every operation is a method of `miwake::ImageExt` (brought in by `use miwake::prelude::*`). `name(required arguments)` uses the defaults for the optional arguments, and `name_with(all arguments)` exists for operations that have optional arguments (`gray()` and `gray_with(weights)`). The methods call the implementing crates directly (`miwake-ops`, `miwake-codec`, `miwake-match`).

See the [operation reference](docs/reference/operations.md) ([日本語](docs/reference/operations.ja.md)) for every operation, its parameters and defaults.

### Pipelines

A `Pipeline` stores operations that take one image and return one, runs them in order, and saves them as JSON.

```rust
use miwake::prelude::*;
use miwake::ResizeOptions;

fn main() -> miwake::Result<()> {
    let img = miwake::open("photo.jpg")?;
    let recipe = Pipeline::new().gray().resize(&ResizeOptions::width(320)?);
    // {"version":1,"ops":[{"op":"gray","weights":"bt601"},
    //   {"op":"resize","width":320,"fit":"stretch","filter":"lanczos3","linear":false}]}
    let json = recipe.to_json()?;
    let out = Pipeline::from_json(&json)?.run(&img)?;
    assert!(out.same_pixels(&img.gray()?.resize(&ResizeOptions::width(320)?)?));
    Ok(())
}
```

- Running a pipeline calls the same functions as the methods, one operation at a time, so the result is pixel-for-pixel the same as calling the methods in order.
- Errors keep their kind and identify the operation, for example `ops[2].resize`.
- In JSON version 1, omitted values take defaults that are fixed for version 1, so a saved recipe keeps its meaning. Unknown versions, operations and keys are errors. The JSON Schema is [`pipeline_v1.schema.json`](crates/miwake/src/generated/pipeline_v1.schema.json).

### OCR examples

Build the OCR examples with `cargo build --release -p miwake-cli --examples`.

`recognize_batch MODEL_DIR THREADS` reads a JSON array of image paths from standard input and returns an array of recognition results in the same order.

`prepare_inputs PATHS.json OUTPUT_DIR` uses the default model (`MIWAKE_MODEL_DIR` can select its directory) and writes one little-endian float32 tensor per line. The new directory contains a manifest with each tensor's filename, NCHW shape, direction, content width and bounding box as `[left, top, right, bottom]`, with exclusive right and bottom coordinates. An entry of `PATHS.json` is an image path, whose lines are detected, or `{"image": PATH, "regions": [...]}` with regions in the form of `recognize --regions`, which writes the inputs of those regions.

### Cargo features

| Feature | Default | What it adds |
|---|---|---|
| `codec` | yes | Reading and writing files (`open`, `decode`, `save`, `encode`) |
| `ocr` | no | Text recognition using a local .mwk model |
| `model-install` | no | Enables `ocr` and `miwake::ocr::install_models(None)` for explicit downloads from Rust |
| `match` | yes | Template matching (`find`, `find_all`, `score_map`) |
| `json` | yes | Pipeline JSON (`Pipeline::from_json`, `Pipeline::to_json`) |

## Development

Activate [mise](https://mise.jdx.dev/) and run these commands at the repository root. [mise.toml](mise.toml) pins the tool versions, including GNU Make.

```bash
mise install
make setup
make ci
```

Run `make` to list every target. The default installation directory is `/usr/local/bin` on Linux and macOS and `%USERPROFILE%\.local\bin` on Windows.

| Command | Description |
|---|---|
| `make setup` | Install the toolchain and dependencies with mise |
| `make build` | Build a debug binary |
| `make release` | Build a release binary |
| `make run` | Run the debug binary (arguments via `ARGS="..."`) |
| `make test` | Run the tests |
| `make lint` | Run Clippy with warnings as errors |
| `make fmt` | Format the code (rewrites files) |
| `make fmt-check` | Check the formatting (no changes) |
| `make codegen-check` | Check that the generated APIs and references are up to date |
| `make check` | Check formatting, generated files and lint (no changes) |
| `make ci` | Run the same checks as CI (no changes) |
| `make install` | Install the release binary to `INSTALL_PATH` |
| `make uninstall` | Remove the binary from `INSTALL_PATH` |
| `make clean` | Remove build artifacts |
| `make help` | Show this help |

Declare image operations in [xtask/src/ops/](xtask/src/ops). After changing a declaration, run `cargo xtask codegen` and commit the generated files with the change. Avoid editing these files by hand.

| Generated code and documentation | Output |
|---|---|
| `ImageExt` methods, pipeline operations, JSON types and schema | `crates/miwake/src/generated/` |
| CLI options | `crates/miwake-cli/src/generated/` |
| Python methods and type stubs | `bindings/python/src/generated/`, `bindings/python/python/miwake/_miwake.pyi` |
| Operation and command-line references | `docs/reference/` |

`make test` runs the Rust, model converter and release script tests. The converter uses Python 3.14 from `mise.toml`. Rust and Python share the [conformance cases](conformance/README.md) and expected results. Build and test the Python extension separately as described in the [Python guide](docs/python.md#development).

### Measuring histograms

Run `cargo run --locked --profile test -p miwake-ops --example bench_histogram` to time histogram computation. The benchmark varies image size and bin count for integer RGB images. At 512×256 it compares grayscale, grayscale with alpha, RGB and RGBA for each of `u8`, `u16` and `f32`.

Each run uses the same inputs and one worker. The CSV column `us_per_call` gives the average time in microseconds per call, excluding image creation and the first call. Group rows by sample type, image dimensions, bin count and `layout`, then compare the median of the seven batches in each group.

On x86_64, [`.cargo/config.toml`](.cargo/config.toml) aligns the start of loops to 64-byte boundaries (`-C llvm-args=-align-loops=64`). Without it, the speed of the tight per-pixel loops depended on where a loop landed in the executable (measured on a Zen 3 CPU), so an unrelated change could look faster or slower ([#28](https://github.com/owayo/miwake/issues/28)). Setting `RUSTFLAGS` drops the flag. To add flags, use `CARGO_TARGET_<TRIPLE>_RUSTFLAGS`. Projects that depend on miwake do not inherit the flag. Copy the table into their own Cargo configuration to build the same way.

To publish a version, select **Run workflow** in [GitHub Actions → Release](https://github.com/owayo/miwake/actions/workflows/release.yml). See [Model verification and package publication](docs/release.md).

## License

miwake is available under either MIT or Apache-2.0. The distributed OCR models are licensed under Apache-2.0. [MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [Model attribution](MODEL-NOTICE.txt)
