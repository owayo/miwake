<p align="center">
  <img src="docs/images/app.png" alt="miwake logo" width="128" height="128">
</p>

<h1 align="center">miwake</h1>

<p align="center">
  Image processing, template matching and Japanese OCR in pure Rust.
</p>

<!-- standard:badges:start -->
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
</p>
<!-- standard:badges:end -->

---

[日本語](README.ja.md)

## Features

- Locate templates in a screenshot, return the best match or its center pixel, and compute a score for every candidate position.
- Crop, quantize colors, resize and convert images. Save a processing pipeline as JSON to reuse the same operations from the CLI or a binding.
- Recognize text offline with a local recognition model. The CLI, Python package and Rust library share the inference engine.

## Installation

| Package | Install |
|---|---|
| Python library (CPython 3.11+) | `python -m pip install miwake` |
| Rust library with Japanese OCR | `cargo add miwake --features ocr` |
| Command-line tool | `cargo install miwake-cli --locked` |

### Download and install the OCR models

**OCR requires a separate model download.** The Rust crates, Python package and CLI ship without the weights. Skip this step for image processing and template matching.

For Rust, install the CLI matching your library version and run the installer once.

```sh
cargo install miwake-cli --locked
miwake models install
```

For Python, run the installer in the environment where you installed `miwake`.

```sh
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

| Release asset | Save as |
|---|---|
| `miwake-ocr-ja.mwk` | `miwake-ocr-ja.mwk` |
| `miwake-det-db-small.mwk` | `miwake-det-db-small.mwk` |
| `OCR-DEFAULT-SET.txt` | `miwake-ocr-default.txt` |

### Prebuilt packages

Prebuilt CLI archives and Python wheels are also available for the platforms below. The Linux wheels require glibc. [GitHub Releases](https://github.com/owayo/miwake/releases/latest)

| System | CLI archive |
|---|---|
| Linux x86-64 / ARM64 | `miwake-{x86_64,aarch64}-unknown-linux-gnu.tar.gz` |
| macOS Intel / Apple silicon | `miwake-{x86_64,aarch64}-apple-darwin.tar.gz` |
| Windows x64 | `miwake-x86_64-pc-windows-msvc.zip` |

### Japanese OCR

```sh
miwake recognize page.png --format json
```

Both models use MWK v2.0. PP-OCRv6 small (`miwake-det-db-small.mwk`) locates text lines. PP-OCRv6 medium (`miwake-ocr-ja.mwk`) reads them with a classifier fine-tuned for Japanese kanji. On 605 lines from 23 screens with annotated line positions, the character error rate fell from 1.56% to 1.50% after fine-tuning. Scoring normalizes character widths and ignores spaces. [Evaluation (Japanese)](docs/model-format-design.ja.md#pp-ocrv6-medium-の追加学習) · [Model format](docs/model-format.md)

In a directory with the default set (`miwake-ocr-default.txt`), the lines of a page are found by the learned detector (`miwake-det-db-small.mwk`, input scale 1). The CLI without detector options or with `--model-dir`, `Engine::load_default()` and `Engine::open_dir()` in Rust, and `OcrEngine()` in Python read the same set. Images whose short side is 64 px or less, or whose long side is 96 px or less, use projection and connected components. Pass `--no-detector` (`OcrEngine(detector=False)` in Python) to use them for pages as well. On a dark page with a wide light panel, this detector also looks for lines of light text above the panel. On wide pages this detector can recognize vertical text beside rules. When a frame encloses multiple columns and its lines are separated from the text, it returns the columns individually from right to left. Pass `--detector=FILE` or `OcrEngine(detector=path)` for a specific detector file. The detector reads at the original scale, rounded to multiples of 32 and capped at 1920×1088. Use `--detector-scale 1.5` for small text. With `--format json`, the output names the loaded models (`models`) and the detection method and scale used for the image (`pages[0].detection`).

OCR can invert light text on a uniform dark background even when JPEG compression leaves shallow dark fringes around the strokes.

To get the bounding boxes of furigana attached to each line, run `miwake recognize page.png --ruby --format json`. The learned detector can also attach furigana inside a dark panel on a light page or a light panel on a dark page. When a vertical column and its final punctuation get separate boxes, the learned detector can join them if the outline and reading agree. Ambiguous symbols keep their own line.

On vertical pages, classic detection can separate columns inside a dark panel on a light page or a light panel on a dark page.

A directory without the set uses projection and connected components even when it has a detector file. With projection-based detection, long solid rules separated from the text are omitted from the OCR output. When the set names a model that is missing or broken, miwake reports an error and does not switch to another set.

The learned detector takes more time and memory than projection and connected components. On 23 screens, most of them 1,280×720, the median time per screen went from 0.26 s to 0.79 s and the peak working set from 97 MiB to 259 MiB (Ryzen 7 5700X, 4 threads, PP-OCRv6 small).

The standalone [Windows](https://github.com/owayo/miwake/blob/main/install_ocr_model.bat) and [macOS](https://github.com/owayo/miwake/blob/main/install_ocr_model.sh) scripts use the latest release by default. To choose a specific release for the scripts or `models install`, set `MIWAKE_OCR_RELEASE_URL` to `https://github.com/owayo/miwake/releases/download/<tag>`.

## Usage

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

Every operation is a method of `miwake::ImageExt` (brought in by `use miwake::prelude::*`).
`name(required arguments)` uses the defaults for the optional arguments, and
`name_with(all arguments)` exists for operations that have optional arguments
(`gray()` and `gray_with(weights)`). The methods call the implementing crates directly
(`miwake-ops`, `miwake-codec`, `miwake-match`).

See the [operation reference](docs/reference/operations.md)
([日本語](docs/reference/operations.ja.md)) for every operation, its parameters and defaults.

### Python

```python
import miwake as mw

screen = mw.open("screen.png")
hit = screen.find(mw.open("icon.png"), threshold=0.9)  # Match or None
if hit:
    print(hit.x, hit.y, hit.score)

out = screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320)
out.save("out.png")
```

The Python package (`bindings/python`, CPython 3.11 or later) has the same operations,
parameters and defaults as keyword arguments, copies mutable NumPy input before processing, and raises
one exception class per error kind. See the [Python guide](docs/python.md)
([日本語](docs/python.ja.md)).

## Pipelines

A `Pipeline` stores operations that take one image and return one, runs them in order, and
saves them as JSON.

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

- Running a pipeline calls the same functions as the methods, one operation at a time, so the
  result is pixel-for-pixel the same as calling the methods in order.
- Errors keep their kind and name the operation: `ops[2].resize: ...`.
- In JSON version 1, omitted values take defaults that are fixed for version 1, so a saved
  recipe keeps its meaning. Unknown versions, operations and keys are errors. The JSON Schema
  is [`pipeline_v1.schema.json`](crates/miwake/src/generated/pipeline_v1.schema.json).

## Command line

The `miwake` command (`cargo install --path crates/miwake-cli`) converts images, finds
templates and shows image information.

```sh
# Apply operations in the order given, and write the result
miwake convert in.jpg out.png --crop 100,80,640,360 --levels 0.05,0.95,1.2 --resize 320x
# Operations from a pipeline JSON file, mixed with options
miwake convert in.jpg out.png --pipeline recipe.json --gray
# The best match (exit code 0 when found, 1 when not), or every match as JSON
miwake find screen.png icon.png --threshold 0.9
miwake find screen.png icon.png --all --json
# Format, size, channel layout and EXIF orientation
miwake info photo.jpg
```

The operation options are generated from the same declarations as the methods, and the result
is pixel-for-pixel the same as calling the methods in the same order. See the
[command-line reference](docs/reference/cli.md) ([日本語](docs/reference/cli.ja.md)) for the
value syntax, every option, the output formats and the errors.

### Text recognition

Once the model is installed, run `miwake recognize page.png` for plain text or add
`--format json` for line positions and confidence scores. Rust callers can reuse
loaded models with `miwake::ocr::Engine::load_default()` and `engine.recognize(&image, &options)`.
`Engine::open(path)` loads one recognition model without the default set.
OCR returns narrow Latin letters, digits, spaces and punctuation with narrow equivalents,
and full-width katakana. For example, `￥９，０００　ﾎﾟｲﾝﾄ` becomes `¥9,000 ポイント`.

When the positions of the lines are known (a subtitle area, the labels of a UI, the output
of another detector), read them without detecting lines. `miwake recognize page.png --regions
regions.json` reads each listed region as one line, and `miwake recognize line.png --line`
reads the whole image as one line (`--line=vertical` for a vertical line). The output has one
line per region, in the order given. Rust callers use `engine.recognize_lines(&image, &regions,
&options)` and `engine.recognize_line(&image, direction, &options)`, and Python callers
`engine.recognize_lines(image, regions)` and `engine.recognize_line(image)`.

Build the OCR examples with `cargo build --release -p miwake-cli --examples`.
`recognize_batch MODEL_DIR THREADS` reads a JSON array of image paths from standard input
and returns an array of recognition results in the same order.
`prepare_inputs PATHS.json OUTPUT_DIR` uses the default model (`MIWAKE_MODEL_DIR` can
select its directory) and writes one little-endian float32 tensor per line. The new
directory contains a manifest with each tensor's filename, NCHW shape, direction, content
width and bounding box as `[left, top, right, bottom]`, with exclusive right and bottom
coordinates. An entry of `PATHS.json` is an image path, whose lines are detected, or
`{"image": PATH, "regions": [...]}` with regions in the form of `recognize --regions`,
which writes the inputs of those regions.

## Cargo features

| Feature | Default | What it adds |
|---|---|---|
| `codec` | yes | Reading and writing files (`open`, `decode`, `save`, `encode`) |
| `ocr` | no | Text recognition using a local .mwk model |
| `model-install` | no | Enables `ocr` and `miwake::ocr::install_models(None)` for explicit downloads from Rust |
| `match` | yes | Template matching (`find`, `find_all`, `score_map`) |
| `json` | yes | Pipeline JSON (`Pipeline::from_json`, `Pipeline::to_json`) |

## Development

The operations are declared once, as data, in [`xtask/src/ops/`](xtask/src/ops). From the
declarations, `cargo xtask codegen` generates the `ImageExt` methods, the pipeline operations,
the JSON types and JSON Schema (all in `crates/miwake/src/generated/`), the options of the
command (`crates/miwake-cli/src/generated/`), the methods and type stubs of the Python package
(`bindings/python/src/generated/`, `bindings/python/python/miwake/_miwake.pyi`) and the
operation and command-line references (`docs/reference/`). The generated files are committed;
do not edit them by hand.

The [conformance cases](conformance/README.md) in `conformance/` are shared by every language:
`cargo test` and the Python tests run the same cases against the same expected results. The
Python package is built and tested as described in the [Python guide](docs/python.md#development).

```sh
cargo xtask codegen          # regenerate after changing a declaration
cargo xtask codegen --check  # fail if the generated files are out of date
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --all --check
uv run --locked --project tools/model-convert pytest tools/model-convert/tests
python -m unittest discover -s .github/scripts/tests
```

Use the Python 3.14 interpreter pinned in `mise.toml` for the model converter.
To measure integer histograms, run
`cargo run --locked --profile test -p miwake-ops --example bench_histogram`.
It uses one worker and fixed RGB inputs. Each CSV row gives the average time in
microseconds per call for one batch. Compare the median of the seven batches for
each input. Image creation and the first call are excluded.

On x86_64, [`.cargo/config.toml`](.cargo/config.toml) aligns the start of loops to 64-byte
boundaries (`-C llvm-args=-align-loops=64`). Without it, the speed of the tight per-pixel loops
depended on where a loop landed in the executable (measured on a Zen 3 CPU), so an unrelated
change could look faster or slower ([#28](https://github.com/owayo/miwake/issues/28)). Setting
`RUSTFLAGS` drops the flag; to add flags, use `CARGO_TARGET_<TRIPLE>_RUSTFLAGS`. Projects that
depend on miwake do not inherit the flag: copy the table into their own Cargo configuration to
build the same way.

The **Release** workflow numbers builds by year and month in Japan time, starting each month at 100. It builds the CLI and wheels and downloads the recognition weights from a pinned upstream revision. The medium recognition recipe pins the official ONNX graph and dictionary, the commit containing the kanji classifier patch, and the SHA-256 digests of the patch, fine-tuned ONNX, converted weights and final MWK. The workflow checks the model against ONNX Runtime and tests recognition and detection in Rust. Each release ships one recognizer and one line detector. The default set (`.github/model-inputs/OCR-DEFAULT-SET.txt`) is published as `OCR-DEFAULT-SET.txt`. The distributed CLI and Python package run the MWK model in Rust. After all targets pass, the workflow pushes the version commit and tag and publishes the checked assets. Select `dry_run` to verify the assets before publication. Select `use_manifest_version` to tag an existing version commit. [Release workflow](https://github.com/owayo/miwake/actions/workflows/release.yml) · [Model format](docs/model-format.md)

After the GitHub Release is public, the workflow uploads those wheels to PyPI and publishes the tagged crates to crates.io in dependency order. PyPI trusts the `PyPI` environment of `release.yml`. On crates.io, use a scoped `CARGO_REGISTRY_TOKEN` environment secret in `crates-io` for the first publication. Once the crates exist, configure their trusted publisher for the same workflow and the `crates-io` environment, then remove the bootstrap secret. Failed publish jobs can be rerun for the same release.

## License

miwake is available under either MIT or Apache-2.0. The distributed recognition model is licensed under Apache-2.0. [MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [Model attribution](MODEL-NOTICE.txt)
