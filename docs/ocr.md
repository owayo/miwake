# Japanese OCR

[README](../README.en.md) · [日本語](ocr.ja.md) · [CLI reference](reference/cli.md) · [Python guide](python.md)

## Download and install the OCR models

**OCR requires a separate model download.** The Rust crates, Python package and CLI ship without the weights. Skip this step for image processing and template matching.

Run the installer once with the CLI. For Rust, use the CLI version matching your library.

```bash
miwake models install
```

For Python, run the installer in the environment where you installed `miwake`.

```bash
python -m miwake models install
```

Either command downloads the recognition model, line detector and settings from the matching [GitHub Release](https://github.com/owayo/miwake/releases). It checks `SHA256SUMS-<version>.txt` and skips files that already match. Rust's `miwake::ocr::Engine::load_default()`, Python's `miwake.OcrEngine()` and `miwake recognize` share the installed files and work offline.

| System | Default model directory |
|---|---|
| Windows | `%LOCALAPPDATA%\miwake\models` |
| macOS | `~/Library/Application Support/miwake/models` |
| Linux | `$XDG_DATA_HOME/miwake/models` if `XDG_DATA_HOME` is an absolute path, otherwise `~/.local/share/miwake/models` |

To use another directory, set `MIWAKE_MODEL_DIR` for both installation and OCR. Use `--model-dir DIR` to override it for a single command.

**Manual installation.** Create the directory above. Download these three files from the [release matching your version](https://github.com/owayo/miwake/releases), verify them against its `SHA256SUMS-<version>.txt` and save them together. Use the local names shown below.

| Release asset | Save as | Purpose |
|---|---|---|
| `miwake-ocr-ja-<version>.mwk` | `miwake-ocr-ja.mwk` | Recognition model that reads Japanese text one line at a time |
| `miwake-det-db-small-<version>.mwk` | `miwake-det-db-small.mwk` | Line detector that locates lines of text in an image |
| `OCR-DEFAULT-SET-<version>.txt` | `miwake-ocr-default.txt` | Settings file that specifies the default recognition model, line detector and image scale for line detection |

Older releases use `SHA256SUMS` and omit the version from the model and settings filenames. The installers support both layouts.

The [Windows script](../install_ocr_model.bat) and the [shell script for macOS and Linux](../install_ocr_model.sh) use the latest release by default. To choose a specific release for the scripts or `models install`, set `MIWAKE_OCR_RELEASE_URL` to `https://github.com/owayo/miwake/releases/download/<tag>`.

## Reading text

Once the model is installed, run `miwake recognize page.png` for plain text or add `--format json` for line positions and confidence scores. Rust callers can reuse loaded models with `miwake::ocr::Engine::load_default()` and `engine.recognize(&image, &options)`. `Engine::open(path)` loads one recognition model without the default set. OCR returns narrow Latin letters, digits, spaces and punctuation with narrow equivalents, and full-width katakana. For example, `￥９，０００　ﾎﾟｲﾝﾄ` becomes `¥9,000 ポイント`.

When consecutive pages have the same detector input dimensions, the engine saves the second run’s workspace for reuse from the third run onward. Each detector keeps at most one idle workspace of up to 64 MiB. A single run, the first run after a size change, and calls made while another call is using the workspace release their buffers after inference.

The default `--charset ja` keeps Japanese kanji (JIS X 0213 and Windows Japanese extensions), kana, English letters, numbers, symbols and spaces. Of the Greek letters, it keeps the ones used in units and symbols that do not look like English letters (α β γ δ θ λ μ π σ φ ω Γ Δ Θ Λ Π Σ Φ Ω). This helps prevent misreading 縮 as 缩 while retaining kanji shared with Chinese. For names or other text with characters outside this set, use `--charset full` (`charset="full"` in Python or `Charset::Full` in Rust) to enable all model classes.

`ja` also leaves out some old forms of kanji (kyūjitai). It excludes 95 forms listed alongside modern forms in the Jōyō kanji table, including 戰, 步 and 學. This keeps a small 戦 from being read as 戰. The list has the old forms that are confused with their current forms, and those that are still read as the current form without them. Old forms that look very different from the current form (龍, 澤, 國) stay available with `ja`. A character written in an excluded old form ([list](../crates/miwake-ocr/src/ja_old_forms.txt)) is usually read as its current form, but it can also become another character or be dropped. Use `--charset full` to keep the old forms available.

Use the default `auto` mode to read each line once. The deprecated `accurate` mode takes a majority vote across the original image and versions with thicker and thinner strokes. In [a comparison on 605 lines from 23 screens](https://github.com/owayo/miwake/issues/298), this increased reading time from 28 to 117 seconds and character errors from 33 to 40.

## Reading specific regions and lines

| Operation | CLI | Python | Rust |
|---|---|---|---|
| Detection area | `--roi X,Y,WIDTH,HEIGHT` | `recognize(roi=...)` | `Engine::recognize_in` |
| Allowed characters | `--allowed-chars TEXT` | `allowed_chars` | `Options::allowed_chars` |
| Model directory | `--model-dir DIR` | `OcrEngine(model_dir=...)` | `Engine::open_dir` |
| Trim vertical margins of supplied horizontal lines | `--trim-line-margins` | `OcrEngine(trim_line_margins=True)` | `Engine::with_trimmed_line_margins` |
| Correction dictionary | Unavailable | Unavailable | `Engine::with_dictionary` |

Use `miwake recognize page.png --roi 120,80,360,180 --allowed-chars 0123456789/` to detect lines in part of the image and read digits and slashes. In Python, use `engine.recognize(image, roi=(120, 80, 360, 180), allowed_chars="0123456789/")`. The area is clipped to the image and must overlap it. Boxes retain image coordinates. Choose just one of `--roi`, `--regions` and `--line`.

Long lines are read without squeezing them. A line image is scaled to a height of 48 pixels for the model. A line with an aspect ratio above about 43 (860 pixels or wider at a height of 20 pixels) is read in overlapping windows and joined into one line; the number of lines and their boxes do not change. A line with an aspect ratio above about 170 is squeezed to that length. Whatever the length, lines of fine print have more errors: as a guide, lines whose characters are narrower than 1/4 of the height of the line image. If the line has wide margins above and below, pass a tighter region or use `--trim-line-margins`.

When the positions of the lines are known (a subtitle area, the labels of a UI, the output of another detector), read them without detecting lines. `miwake recognize page.png --regions regions.json` reads each listed region as one line, and `miwake recognize line.png --line` reads the whole image as one line (`--line=vertical` for a vertical line). The output has one line per region, in the order given. Rust callers use `engine.recognize_lines(&image, &regions, &options)` and `engine.recognize_line(&image, direction, &options)`, and Python callers `engine.recognize_lines(image, regions)` and `engine.recognize_line(image)`.

If a small character sits below its neighbors in a supplied horizontal line, the engine may read the line again with the character aligned to its neighbors. It accepts the second reading only if it adds a single small kana inside the original text. The output box stays the same. Restricting the allowed characters disables this check.

If wide margins make the text in a horizontal label too small, add `--trim-line-margins` to `--line` or `--regions`. This reduces the top and bottom margins slightly when both have a nearly uniform background. The output boxes stay the same. Use `mw.OcrEngine(trim_line_margins=True)` in Python or `engine.with_trimmed_line_margins()` in Rust.

At requested scale 1, the distributed detector shrinks a 3840×2160 image to scale 0.5 and a 1080×12000 image to about 0.09. Small text can disappear. To keep scale 1, split at gaps between lines, for example with `--roi 0,0,1080,1000` followed by `--roi 0,1000,1080,1000`. The engine does not split automatically. If areas overlap, check boxes in image coordinates for duplicate lines.

## Line detection and model selection

Both models use MWK v2.0. PP-OCRv6 small (`miwake-det-db-small.mwk`) locates text lines. PP-OCRv6 medium (`miwake-ocr-ja.mwk`) reads them after fine-tuning on images of Japanese characters and text lines. On 605 lines from 23 screens with annotated line positions, the character error rate is 0.86%, against 1.20% for the official model. Scoring normalizes character widths and ignores spaces. [Evaluation (Japanese)](model-format-design.ja.md#pp-ocrv6-medium-の追加学習) · [Model format](model-format.md)

The CLI (with or without `--model-dir`), Rust's `Engine::load_default()` and `Engine::open_dir()`, and Python's `OcrEngine()` read `miwake-ocr-default.txt` in the model directory.

| Condition | Line detection |
|---|---|
| Page with the default settings | PP-OCRv6 small at scale 1 (1.5 for images about the size of part of a screen) |
| Short side at most 64 px or long side at most 96 px | Projection and connected components. PP-OCRv6 small then checks where the text is |
| No settings file | Projection and connected components, even with a detector file present |
| `--no-detector` or Python's `OcrEngine(detector=False)` | Projection and connected components even for full pages |

On small images, projection and connected components decide how many lines there are and where they break. The detector model then checks which of them hold text and how far the text extends. Lines made only of a border, the edge of a neighboring line or a background pattern are dropped. Patterns around the text are left out of the line box, and missed lines are added. Two lines joined by a decoration or a pattern are split. An icon about one character wide, set apart from the text, is left out unless it reads as a character. When the detector finds no text anywhere on a patterned background, only lines that read with high certainty are returned. This check always runs at scale 1, whatever scale is requested. It adds a 24 px margin on each side, so it is skipped for narrow images wider than 1,872 px or taller than 1,040 px. `--no-detector` and `OcrEngine(detector=False)` skip it too. The method is reported as `classic` in every case.

Larger images are enlarged by 1.5 before detection when 1.5 times the width and height stays within the detector limits (1920×1088) and the input, with each side rounded to a multiple of 32, has no more pixels than 1280×704 (the input of a 1280×720 screen at scale 1), for example 853×480, 480×640 or 1000×200. Small text in part of a screen is then missed less often. An explicit `--detector-scale` or `detector_scale`, or a scale other than 1 in the settings file, is used as given.

On wide crops up to 64 px high, projection and connected components filter out background gradients, even those with small fluctuations in brightness, and thin horizontal rules above or below the text. Consistent edges help distinguish faint strokes and short marks from the background. For small horizontal headings, classic detection checks inside detached borders when the border and the strokes fall on opposite sides of the background brightness. Small variations in the background are allowed. It filters out small corner fragments and the tip of a triangle extending from the bottom edge. If it finds no text or only a tiny speck on a faint vertical gradient, it looks for groups of strokes that stand out against both the top and bottom margins. A tapered side decoration is ignored only if removing it reveals at least two lines of text. If very faint, blurry text disappears, use `--line` or `--regions` to read a known text area directly.

If the settings name a missing or broken model, miwake returns an error without switching models.

Pass `--detector=FILE` or `OcrEngine(detector=path)` for a specific detector file. Use `--detector-scale 1.5` for small text if the scaled area fits the model. With `--format json`, `models` lists the loaded files. For learned detection, `pages[0].detection.scale` gives the requested scale and `effective_scale` gives the scale after enlarging a small image by 1.5 or fitting a large one to 1920×1088, before rounding each dimension to a multiple of 32. Python and Rust report this second value as `effective_detector_scale`. The requested value remains in Python’s `page.detector_scale` and Rust’s `Detection::Learned { scale }`.

## Furigana and line boundaries

To get the bounding boxes of furigana attached to each line, run `miwake recognize page.png --ruby --format json`. The learned detector can also attach furigana inside a dark panel on a light page or a light panel on a dark page.

When a vertical column and its final punctuation get separate boxes, the learned detector can join them if the outline and reading agree. Ambiguous symbols keep their own line. When the detector leaves a `一` or `ー` at the start or end of a horizontal line out of the box, the line is also read with the box extended to the bar, and the extended box is used only when the bar reads as a bar character (`一`, `ー`, or a hyphen or dash) and the rest of the reading is unchanged. A bar that got a box of its own is handled the same way. When the extended box is used and the bar's box read alone gives at most one character, the line of the bar's box is not returned (if the bars at both ends got a box each, both boxes must read as at most one character). When the extended box is not used, but the edge of the original box cut the bar and both the original and the extended line read a bar character at that end, the line of that end's box is not returned either if it reads as at most one character (each end is decided by itself). Otherwise the line of the original box and the line of the bar's box are both returned. The bar of outlined text, where the outline forms a ring around a thin face, counts as the same bar. When the box of a line breaks at a `ー` inside a word (`リーダー` detected as the boxes `リ` and `ダ`, or `サーバー` as `サ` alone), the pieces are joined into one line if the detector also responded to the glyph beyond the bar. When the box of a line ends right after such a `ー` and only the next glyph is left out (`スタート` detected as `スター` and a box on `ト`, or as `スター` alone), the line is also read with the box extended to that glyph, and the extended box is used only when its reading is the original reading with one kana added (`スター` to `スタート`); a glyph shaped like a mark (`□`, `≡`) is left alone.

## Projection and connected components

With projection and connected components, a horizontal line at least 8 px tall whose ink is wider than 1.5 times its height gets a box that includes the same number of ink-free rows above and below it. The usual limit on each side is one eighth of the original box height, rounded up.

Two exceptions apply when the binarized strokes reach both the top and bottom of the box. A 6–7 px line with a glyph gets up to 1 px on each side. A 10–12 px line gets up to 4 px on each side if it has at least two glyphs and the ink covers at least half of its bounding box.

A line taken as a single glyph (ink no wider than 1.5 times its height), a line with no ink-free row on one of the two sides, the band of a panel whose brightness is the reverse of the page's, and a line with an input image of its own (such as a label taken from a color panel) keep their boxes. A box that ends at the ink makes small text easier to misread as similar glyphs.

This method skips long solid rules separated from the text. This method recognizes vertical text beside rules even on wide pages. When a frame encloses multiple columns and its lines are separated from the text, it returns each column separately from right to left. On vertical pages it can also separate columns inside a panel with inverted contrast. On a dark page with a wide light panel, it looks for lines of light text above the panel as well.

A small row above a line (a column to its right, in vertical text) is taken out as furigana only when the line has a glyph that the small row is not over, when the line is long, or when the ink of the small row has the shape of glyphs (kana furigana, or a small caption over a value). In an image made only of glyphs with an upper and a lower part (the single glyph 岩, or the word 草花), the upper parts form such a small row, so the row is kept in the line. For the same reason, furigana over every glyph of a short line is not separated when its glyphs are so small that they touch, or when it is a single glyph over two or more glyphs of text, and `--ruby` returns no box for it.

OCR can invert light text on a uniform dark background even when JPEG compression leaves shallow dark fringes around the strokes.

## Timing by detection method

We compared the two detection methods on 23 screens with miwake 26.12.105 and the PP-OCRv6 small recognizer (Ryzen 7 5700X, 4 threads). These times include CLI startup and model loading.

| Detector | Median time per screen | Peak working set |
|---|---|---|
| Projection and connected components | 0.26 s | 97 MiB |
| PP-OCRv6 small | 0.79 s | 259 MiB |
