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

When the positions of the lines are known (a subtitle area, the labels of a UI, the output of another detector), read them without detecting lines. `miwake recognize page.png --regions regions.json` reads each listed region as one line, and `miwake recognize line.png --line` reads the whole image as one line (`--line=vertical` for a vertical line). The output has one line per region, in the order given. Rust callers use `engine.recognize_lines(&image, &regions, &options)` and `engine.recognize_line(&image, direction, &options)`, and Python callers `engine.recognize_lines(image, regions)` and `engine.recognize_line(image)`.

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

To get the bounding boxes of furigana attached to each line, run `miwake recognize page.png --ruby --format json`. The learned detector can also attach furigana inside a dark panel on a light page or a light panel on a dark page. When a vertical column and its final punctuation get separate boxes, the learned detector can join them if the outline and reading agree. Ambiguous symbols keep their own line.

Projection and connected components skip long solid rules separated from the text. This method recognizes vertical text beside rules even on wide pages. When a frame encloses multiple columns and its lines are separated from the text, it returns each column separately from right to left. On vertical pages it can also separate columns inside a panel with inverted contrast. On a dark page with a wide light panel, it looks for lines of light text above the panel as well.

OCR can invert light text on a uniform dark background even when JPEG compression leaves shallow dark fringes around the strokes.

The learned detector takes more time and memory than projection and connected components. We compared both methods on 23 screens, most of them 1,280×720 (Ryzen 7 5700X, 4 threads).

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

To measure integer histograms, run `cargo run --locked --profile test -p miwake-ops --example bench_histogram`. It uses one worker and fixed RGB inputs. Each CSV row gives the average time in microseconds per call for one batch. Compare the median of the seven batches for each input. Image creation and the first call are excluded.

On x86_64, [`.cargo/config.toml`](.cargo/config.toml) aligns the start of loops to 64-byte boundaries (`-C llvm-args=-align-loops=64`). Without it, the speed of the tight per-pixel loops depended on where a loop landed in the executable (measured on a Zen 3 CPU), so an unrelated change could look faster or slower ([#28](https://github.com/owayo/miwake/issues/28)). Setting `RUSTFLAGS` drops the flag. To add flags, use `CARGO_TARGET_<TRIPLE>_RUSTFLAGS`. Projects that depend on miwake do not inherit the flag. Copy the table into their own Cargo configuration to build the same way.

To publish a version, select **Run workflow** in [GitHub Actions → Release](https://github.com/owayo/miwake/actions/workflows/release.yml). See [Model verification and package publication](docs/release.md).

## License

miwake is available under either MIT or Apache-2.0. The distributed OCR models are licensed under Apache-2.0. [MIT](LICENSE) · [Apache-2.0](LICENSE-APACHE-2.0) · [Model attribution](MODEL-NOTICE.txt)
