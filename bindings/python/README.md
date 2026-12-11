# miwake

miwake provides image processing, template matching and offline Japanese OCR for CPython 3.11 and later. The package includes a Rust extension. NumPy and Pillow are optional.

```python
import miwake as mw

screen = mw.open("screen.png")
hit = screen.find(mw.open("icon.png"), threshold=0.9)
if hit:
    print(hit.center_pixel, hit.score)
```

For OCR, install the recognition and line detection models from the matching GitHub release. See the [installation guide](https://github.com/owayo/miwake#installation) and [Python API examples](https://github.com/owayo/miwake/blob/main/docs/python.md).
