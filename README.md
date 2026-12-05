<p align="center">
  <img src="docs/images/app.png" alt="miwake logo" width="128" height="128">
</p>

<h1 align="center">miwake</h1>

<p align="center">
  Fast template matching and OpenCV / ImageMagick-style image processing in pure Rust.
</p>

The Rust library, the command-line tool and the Python package are in early development. The
Ruby bindings are not available yet.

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

Run `miwake recognize page.png --model-dir models --format json` with a recognition model
named `rec.mwk` in that directory. The default output is plain text. Rust callers can reuse
a loaded model with `miwake::ocr::Engine::open(path)` and `engine.recognize(&image, &options)`.

Build the OCR examples with `cargo build --release -p miwake-cli --examples`.
`recognize_batch MODEL_DIR THREADS` reads a JSON array of image paths from standard input
and returns an array of recognition results in the same order.
`prepare_inputs PATHS.json OUTPUT_DIR` uses the default model (`MIWAKE_MODEL_DIR` can
select its directory) and writes one little-endian float32 tensor per line. The new
directory contains a manifest with each tensor's filename, NCHW shape and bounding box
as `[left, top, right, bottom]`, with exclusive right and bottom coordinates.

## Cargo features

| Feature | Default | What it adds |
|---|---|---|
| `codec` | yes | Reading and writing files (`open`, `decode`, `save`, `encode`) |
| `ocr` | no | Text recognition using a local .mwk model |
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
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

## License

Licensed under either of the MIT license or the Apache License, Version 2.0, at your option.
