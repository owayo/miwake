# Development

[日本語](development.ja.md) · [README](../README.en.md) · [Design decisions](adr/README.md)

Activate [mise](https://mise.jdx.dev/) and run these commands at the repository root. [mise.toml](../mise.toml) pins the tool versions, including GNU Make.

```bash
mise install
make setup
make ci
```

CI also runs Clippy on the Python extension and its tests, with a wheel built the way it is released. To run them locally, see [Development in the Python guide](python.md#development).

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

Declare image operations in [xtask/src/ops/](../xtask/src/ops). After changing a declaration, run `cargo xtask codegen` and commit the generated files with the change. Avoid editing these files by hand.

| Generated code and documentation | Output |
|---|---|
| `ImageExt` methods, pipeline operations, JSON types and schema | `crates/miwake/src/generated/` |
| CLI options | `crates/miwake-cli/src/generated/` |
| Python methods and type stubs | `bindings/python/src/generated/`, `bindings/python/python/miwake/_miwake.pyi` |
| Operation and command-line references | `docs/reference/` |

`make test` runs the Rust, model converter and release script tests. The converter uses Python 3.14 from `mise.toml`. Rust and Python share the [conformance cases](../conformance/README.md) and expected results. Build and test the Python extension separately as described in the [Python guide](python.md#development).

## Measuring histograms

Run `cargo run --locked --profile test -p miwake-ops --example bench_histogram` to time histogram computation. The benchmark varies image size and bin count for integer RGB images. At 512×256 it compares grayscale, grayscale with alpha, RGB and RGBA for each of `u8`, `u16` and `f32`.

Each run uses the same inputs and one worker. The CSV column `us_per_call` gives the average time in microseconds per call, excluding image creation and the first call. Group rows by sample type, image dimensions, bin count and `layout`, then compare the median of the seven batches in each group.

On x86_64, [`.cargo/config.toml`](../.cargo/config.toml) aligns the start of loops to 64-byte boundaries (`-C llvm-args=-align-loops=64`). Without it, the speed of the tight per-pixel loops depended on where a loop landed in the executable (measured on a Zen 3 CPU), so an unrelated change could look faster or slower ([#28](https://github.com/owayo/miwake/issues/28)). Setting `RUSTFLAGS` drops the flag. To add flags, use `CARGO_TARGET_<TRIPLE>_RUSTFLAGS`. Projects that depend on miwake do not inherit the flag. Copy the table into their own Cargo configuration to build the same way.

## OCR examples

Build the OCR examples with `cargo build --locked --release -p miwake-cli --examples`.

`recognize_batch MODEL_DIR THREADS` reads a JSON array of image paths from standard input and returns an array of recognition results in the same order.

`prepare_inputs PATHS.json OUTPUT_DIR` uses the default model (`MIWAKE_MODEL_DIR` can select its directory) and writes one little-endian float32 tensor per line. The new directory contains a manifest with each tensor's filename, NCHW shape, direction, content width and bounding box as `[left, top, right, bottom]`, with exclusive right and bottom coordinates. An entry of `PATHS.json` is an image path, whose lines are detected, or `{"image": PATH, "regions": [...]}` with regions in the form of `recognize --regions`, which writes the inputs of those regions.

## Publication

To publish a version, select **Run workflow** in [GitHub Actions → Release](https://github.com/owayo/miwake/actions/workflows/release.yml). See [Model verification and package publication](release.md).
