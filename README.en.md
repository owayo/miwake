<p align="center">
  <img src="docs/images/app.png" width="128" alt="miwake">
</p>

<h1 align="center">miwake</h1>

<p align="center">
  Rust library for image processing, template matching and Japanese OCR, with a CLI and Python bindings
</p>

<!-- standard:badges:start -->
<h3 align="center">Supported Platforms</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Linux-FCC624?logo=linux&amp;logoColor=black" alt="Linux">
  <img src="https://img.shields.io/badge/macOS-000000?logo=apple&amp;logoColor=white" alt="macOS">
  <img src="https://img.shields.io/badge/Windows-0078D6" alt="Windows">
</p>

<p align="center">
  <a href="https://github.com/owayo/miwake/actions/workflows/ci.yml"><img src="https://github.com/owayo/miwake/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/owayo/miwake/releases/latest"><img src="https://img.shields.io/github/v/release/owayo/miwake" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/owayo/miwake" alt="License"></a>
  <a href="https://crates.io/crates/miwake-cli"><img src="https://img.shields.io/crates/v/miwake-cli" alt="crates.io"></a>
</p>

<p align="center">
  <a href="README.md">日本語</a> |
  <a href="README.en.md">English</a>
</p>
<!-- standard:badges:end -->

---

Find a button in a screenshot or read Japanese text inside a selected area. Image processing and OCR run on your CPU. Once you download the OCR models, you can work offline.

[CLI reference](docs/reference/cli.md) · [Python guide](docs/python.md) · [Rust API](https://docs.rs/miwake)

## Features

| Operation | What you can do |
|---|---|
| Template matching | Locate a template in an image, get the center pixel and score, or return multiple candidates and a score map. |
| Image processing | Crop, adjust levels, quantize colors and resize in sequence. Save the pipeline as JSON to reuse it on other images. |
| Japanese OCR | Read vertical or horizontal text. Get plain text or JSON with line positions, confidence scores and furigana boxes. |

## Benchmarks

We measured the Python APIs on a Ryzen 7 5700X. The table shows median times per screen, line or search from the second run.

| Task | Inputs | [miwake 26.12.128](https://github.com/owayo/miwake/releases/tag/v26.12.128) | Comparison |
|---|---:|---:|---|
| Japanese OCR per screen | 23 screens | 0.68 s | PaddleOCR 3.8.0 (2.42 s) |
| Recognition per cropped line | 605 lines | 16.2 ms | PaddleOCR 3.8.0 (59.5 ms) |
| Full-screen search | 128 searches | 3.16 ms | OpenCV 4.14.0 (39.66 ms) / OpenCV 5.1.0 (26.67 ms) |
| Small-template search | 6,410 searches | 4.3 µs | OpenCV 4.14.0 (287.6 µs) / OpenCV 5.1.0 (275.3 µs) |

OCR and full-screen searches used four threads. Small-template searches used one thread with miwake’s `auto` and OpenCV’s squared difference.

Across three runs, miwake’s median OCR time ranged from 0.68 to 0.77 seconds per screen. Its character error rate on cropped lines was **1.73%**. It returned the correct result for **91.4%** of full-screen searches and **99.67%** of small-template searches. [Accuracy breakdown and test conditions](docs/benchmarks.md)

## Requirements

| System | Supported CPUs and libraries |
|---|---|
| Linux | x86-64 and ARM64. The CLI supports GNU and musl. Python wheels require glibc 2.28 or later (Debian 10, Ubuntu 20.04, RHEL 8 or newer). |
| macOS | Apple Silicon (ARM64) |
| Windows | x64 (MSVC) |

The Rust library requires Rust 1.100 or later. The [Python package](https://pypi.org/project/miwake/) requires a standard build of CPython 3.11 or later.

## Installation

<!-- standard:install:start -->
### Cargo

```bash
cargo install miwake-cli --bin miwake --locked
```

### PyPI

```bash
pip install miwake
```

### From GitHub Releases

Download the archive for your platform from [Releases](https://github.com/owayo/miwake/releases/latest), extract it, and put `miwake` on your `PATH`. Each release also includes `SHA256SUMS-<version>.txt` for checking the downloads.

| Platform | Archive |
|---|---|
| Linux (x86_64, GNU) | `miwake-<version>-x86_64-unknown-linux-gnu.tar.gz` |
| Linux (x86_64, musl) | `miwake-<version>-x86_64-unknown-linux-musl.tar.gz` |
| Linux (ARM64, GNU) | `miwake-<version>-aarch64-unknown-linux-gnu.tar.gz` |
| Linux (ARM64, musl) | `miwake-<version>-aarch64-unknown-linux-musl.tar.gz` |
| macOS (Apple Silicon) | `miwake-<version>-aarch64-apple-darwin.tar.gz` |
| Windows (x86_64) | `miwake-<version>-x86_64-pc-windows-msvc.zip` |

On macOS, if you downloaded the archive with a browser, remove the quarantine attribute before running it: `xattr -d com.apple.quarantine miwake`.

### From Source

Requires [mise](https://mise.jdx.dev/) (the Rust toolchain is pinned in `mise.toml`).

```bash
git clone https://github.com/owayo/miwake.git
cd miwake
make install
```

`make install` installs to `/usr/local/bin`. Set `INSTALL_PATH` to change it (for example `make install INSTALL_PATH="$HOME/.local/bin"`).
<!-- standard:install:end -->

On Windows, `make install` defaults to `%USERPROFILE%\.local\bin`.

### Rust library

Add the [miwake crate](https://crates.io/crates/miwake) to your project. You can omit `--features ocr` for image processing and template matching.

```bash
cargo add miwake --features ocr
```

## Quickstart

Save an image as `screen.png`. Inspect the image, then convert it to grayscale and save a 320-pixel-wide preview.

```bash
miwake info screen.png
miwake convert screen.png preview.png --gray --resize 320x
```

### Download and install the OCR models

OCR requires a separate download of the recognition model, line detector and settings. For Rust, use the CLI version that matches the library.

```bash
miwake models install
miwake recognize screen.png
```

For Python, run the installer in the environment where you installed `miwake`.

```bash
python -m miwake models install
```

The CLI, Python and Rust share the same models. The installer verifies SHA-256 checksums and skips files that already match. See [default paths and manual installation](docs/ocr.md#download-and-install-the-ocr-models).

## Usage

### Command line

```bash
miwake info photo.jpg
miwake convert in.jpg out.png --crop 100,80,640,360 --resize 320x
miwake convert in.jpg out.png --pipeline recipe.json --gray
miwake find screen.png icon.png --threshold 0.9
miwake find screen.png icon.png --all --json
miwake recognize page.png --format json
```

The CLI applies options in the order you give them. It uses the same definitions as the Rust methods and produces the same pixels. To adjust levels after cropping, add `--levels 0.05,0.95,1.2` before `--resize`. The `find` command returns exit code 0 for a match and 1 when no match meets the threshold. See the [command-line reference](docs/reference/cli.md).

### Japanese OCR

```bash
miwake recognize page.png
miwake recognize page.png --ruby --format json
miwake recognize line.png --line --trim-line-margins
miwake recognize page.png --regions regions.json
```

Use `--line` to read the entire image as one line, or `--regions` to read known text areas. Add `--trim-line-margins` when a horizontal line has wide margins above and below it.

OCR returns narrow Latin letters, digits, spaces and punctuation with narrow equivalents, and full-width katakana. For example, `￥９，０００　ﾎﾟｲﾝﾄ` becomes `¥9,000 ポイント`. Try `--charset full` for names written with older kanji forms. See [character sets and line detection](docs/ocr.md).

### Python

```python
import miwake as mw

screen = mw.open("screen.png")
icon = mw.open("icon.png")
hit = screen.find(icon, threshold=0.9)
if hit:
    print(hit.x, hit.y, hit.center_pixel, hit.score)
    marked = screen.draw_circle(hit.center_pixel, 12, (1.0, 0.0, 0.0), thickness=3)
    marked.save("marked.png")

screen.crop(x=0, y=0, width=640, height=480).gray().resize(width=320).save("out.png")
```

Use `screen.score_map(icon, metric="pixel_rms")` to check every position. Each pixel in the returned 32-bit floating-point grayscale image gives the score for placing the top-left corner of the icon at that point.

To check for a red notification dot, use `screen.count_color((10, 20, 5, 5), lower=(220, 0, 0), upper=(255, 60, 60))`. It counts pixels in the 5×5 region whose RGB channels fall within the specified ranges.

`center_pixel` gives integer coordinates for a click. The [Python guide](docs/python.md) covers NumPy and Pillow, matching multiple templates and reusing an OCR engine. The package copies mutable NumPy inputs before processing and raises a distinct exception for each error kind.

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

See the [operation reference](docs/reference/operations.md) for every operation, its parameters and defaults.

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

### Cargo features

| Feature | Default | What it adds |
|---|---|---|
| `codec` | yes | Reading and writing files (`open`, `decode`, `save`, `encode`) |
| `ocr` | no | Text recognition using a local .mwk model |
| `model-install` | no | Enables `ocr` and `miwake::ocr::install_models(None)` for explicit downloads from Rust |
| `match` | yes | Template matching (`find`, `find_all`, `score_map`) |
| `json` | yes | Pipeline JSON (`Pipeline::from_json`, `Pipeline::to_json`) |

## More documentation

[Development](docs/development.md) · [Model format](docs/model-format.md) · [Model selection and evaluation](docs/ocr.md#line-detection-and-model-selection)

## License

<!-- standard:license:start -->
[MIT](LICENSE)
<!-- standard:license:end -->

miwake is available under MIT or [Apache-2.0](LICENSE-APACHE-2.0). The distributed OCR models use Apache-2.0. [Model attribution](MODEL-NOTICE.txt)
