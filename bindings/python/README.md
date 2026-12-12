# miwake

miwake provides image processing, template matching and offline Japanese OCR for CPython 3.11 and later. The package includes a Rust extension. NumPy and Pillow are optional.

```sh
python -m pip install miwake
```

## Download and install the OCR models

**The Python package does not include the OCR models.** Before using `miwake.OcrEngine()`, run this command once in the same Python environment. Image processing and template matching work without the models.

```sh
python -m miwake models install
```

The command downloads the Japanese recognition model, line detector and settings from the [GitHub Release](https://github.com/owayo/miwake/releases) matching your package version. It verifies the SHA-256 checksums and skips files that already match. No separate CLI is required.

| System | Default model directory |
|---|---|
| Windows | `%LOCALAPPDATA%\miwake\models` |
| macOS | `~/Library/Application Support/miwake/models` |
| Linux | `$XDG_DATA_HOME/miwake/models` or `~/.local/share/miwake/models` if unset |

For a custom location, set `MIWAKE_MODEL_DIR` before running both the installer and your Python program.

For manual installation, download `miwake-ocr-ja.mwk`, `miwake-det-db-small.mwk` and `OCR-DEFAULT-SET.txt` from the same release. Check them against its `SHA256SUMS` and place them in the model directory. Rename `OCR-DEFAULT-SET.txt` to `miwake-ocr-default.txt` so the engine uses the line detector.

```python
import miwake as mw

engine = mw.OcrEngine()
print(engine.recognize(mw.open("page.png")).full_text)
```

## Template matching

```python
import miwake as mw

screen = mw.open("screen.png")
hit = screen.find(mw.open("icon.png"), threshold=0.9)
if hit:
    print(hit.center_pixel, hit.score)
```

See the [installation guide](https://github.com/owayo/miwake#installation) and [Python API examples](https://github.com/owayo/miwake/blob/main/docs/python.md).
