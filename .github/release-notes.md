## Install

Download `miwake-<version>-<target>.tar.gz` for Linux (GNU or musl on x86-64 or ARM64) or macOS (Apple Silicon). For Windows x64, use `miwake-<version>-x86_64-pc-windows-msvc.zip`. Check the archive against `SHA256SUMS-<version>.txt`, extract it and put the executable on your `PATH`.

| Package | Install the latest version |
|---|---|
| CLI | `cargo install miwake-cli --locked` |
| Python (CPython 3.11+) | `python -m pip install miwake` |
| Rust library with OCR | `cargo add miwake --features ocr` |

### OCR models

Run `miwake models install` or `python -m miwake models install` to download the models for your installed version. Image processing and template matching work without them.

The installer removes the version from the downloaded filenames. The PP-OCRv6 medium recognizer (`miwake-ocr-ja.mwk`) includes a CTC classifier fine-tuned for Japanese kanji. The line detector uses PP-OCRv6 small (`miwake-det-db-small.mwk`). Both files use MWK v2.0.
