# The `.mwk` model format

`.mwk` is the file format of the neural network models that miwake runs. One file holds the computation graph, the weights, how to prepare the input and read the output, records for a self-test (golden), and where the model comes from. `crates/miwake-nn` reads and runs the files, and `tools/model-convert` converts ONNX models to them. Releases and the converter use version 2.0. The engine requires an MWK v2 model from the matching release. [日本語](model-format.ja.md)

## Contents

- [File layout](#file-layout)
- [Versions](#versions)
- [Metadata](#metadata)
- [Operations](#operations)
- [Limits](#limits)
- [Text recognition models](#text-recognition-models)
- [Golden records](#golden-records)
- [Provenance](#provenance)
- [Using a model from Rust](#using-a-model-from-rust)
- [Converting ONNX models](#converting-onnx-models)

## File layout

### Version 2

All numbers are little-endian. The 64-byte header contains the magic `MWK\0`, major, minor and header size (four 32-bit fields), exact file length and directory offset (two 64-bit fields), entry count and entry size (two 32-bit fields), required feature bits (64-bit), header and directory CRCs (32-bit each), then eight reserved zero bytes. The directory starts at 64 and contains 1 to 64 entries of 40 bytes each. Feature bits are currently zero. CRC-32 is IEEE CRC-32. Clear bytes 48–51 before computing the header CRC.

Each directory entry contains kind and flags (32 bits each), absolute offset, stored size and decoded size (64 bits each), section CRC and a reserved zero field (32 bits each). Each section starts on the first 64-byte boundary after the preceding section or directory. Gaps are zero. Stored and decoded lengths must match. Section kinds are unique. Flag bit 0 marks a section required for understanding the file. Readers validate unknown optional sections before skipping them and reject unknown required sections and flag bits.

| ID | Contents |
|---:|---|
| 1 | GRAPH, a JSON object containing the graph fields and additional top-level metadata |
| 2 | TENSORS, the JSON `tensors` array |
| 3 | OCR, the JSON `recognition` object |
| 4 | GOLDEN, the JSON `golden` value |
| 5 | PROVENANCE, the JSON `provenance` value |
| 6 | WEIGHTS, the final section, containing raw tensor data |

GRAPH, TENSORS and WEIGHTS are mandatory. The graph kind determines which other fields are required. Each JSON section uses the schema below. The four fields assigned to separate sections cannot appear in GRAPH. The 64 MiB metadata limit applies across all non-weight sections combined. The 4 GiB weight limit and tensor alignment apply to WEIGHTS. It ends exactly at EOF. Tensor offsets are relative to WEIGHTS. Each release ships one recognizer and one line detector in this format. PP-OCRv6 medium recognition uses `miwake-ocr-ja.mwk`. PP-OCRv6 small line detection uses `miwake-det-db-small.mwk`. The release records the recognition model, line detector and detector scale in `OCR-DEFAULT-SET-<version>.txt`. The installers place the set in the model directory as `miwake-ocr-default.txt`. Upgrade the engine before installing a v2 model. [Storage and measurements (Japanese)](model-format-design.ja.md)

## Versions

- **major** changes when old readers cannot read the files correctly. A reader reads only its own major version (2 for this crate).
- **minor** changes when something is added that old readers can ignore. A reader reads every minor version of its major version. Additions in a minor version only appear where unknown keys are ignored: the top level of the metadata and `provenance`.
- **`required_features`** lists the features a reader must implement to use the file. A reader rejects a file that lists a feature it does not implement (`UnsupportedFormat`), before checking anything else in the metadata. Models with `gelu`, `hard_sigmoid`, `global_avg_pool2d`, `relu` or `resize_nearest2d` list the corresponding operator names. A detector also lists `ocr.detection.db`. A model using only baseline operators can declare `[]`.

## Metadata

The metadata is a JSON object. These rules apply everywhere:

- Each JSON section is UTF-8 without a byte order mark and follows RFC 8259 strictly (no comments, trailing commas or unescaped control characters), nested at most 127 levels deep.
- A number is read as an integer when it is an integer from -2^63 to 2^64 - 1, and otherwise as the `f64` nearest to the decimal that is written (an `f32` item is that `f64` rounded to the nearest `f32`). `-0` is the `f64` -0.0, so it is not an integer. A number beyond the `f64` range and a `\u` escape of an unpaired surrogate make the file invalid, even under a key that is ignored.
- Duplicate keys are rejected at every depth. Keys are compared after unescaping.
- Every key in this document is required unless it is marked optional. There are no default values.
- Unknown keys are ignored at the top level and anywhere inside `provenance`, which only carries information. Anywhere else, an unknown key is `UnsupportedFormat`, so that an old reader does not skip something that changes the meaning. Unknown names (kinds, data types, operations, activations, color conversions, resize rules, output values) are `UnsupportedFormat` too. This includes unrecognized strings in `detection.color`, `detection.normalize`, `detection.resize` and `detection.output`. A value of the wrong type is `Decode`.
- Numbers that stand for `f32` values are read by rounding to the nearest `f32`, which must be finite. JSON has no NaN or infinity.
- IDs are 0-based indexes into `symbols`, `values`, `tensors` and `classes`. Counts and sizes are non-negative integers.
- Any other inconsistency is `Decode`.

The keys at the top level:

| Key | Type | Meaning |
|---|---|---|
| `required_features` | array of strings | Names of required operator extensions |
| `kind` | string | `"ocr.recognition.ctc"` for a text line or `"ocr.detection.db"` for a page |
| `symbols` | array | Sizes known only when the model runs, such as the input width |
| `values` | array | The values (activations) of the graph |
| `tensors` | array | The constant tensors stored in the payload |
| `nodes` | array | The operations, in the order they run |
| `inputs` | array of one value ID | The input of the graph |
| `outputs` | array of one value ID | The output of the graph |
| `recognition` | object | How to prepare the input and read the output; required for `ocr.recognition.ctc` |
| `detection` | object | BGR preprocessing and probability map contract for `ocr.detection.db` |
| `golden` | object | Records for a self-test |
| `provenance` | object | Where the model comes from |

### Symbols

```json
{"name": "W", "min": 8, "max": 2048, "multiple_of": 8}
```

A symbol is a size known only when the model runs. It accepts the integers `v` with `min <= v <= max` that are multiples of `multiple_of`. The name is not empty, `1 <= min <= max <= 2^20`, `1 <= multiple_of <= 2^20`, and at least one value is accepted.

### Dimensions

A dimension is an integer from 0 to 2^28, or an expression of one symbol:

```json
{"sym": 0, "mul": 1, "add": 0, "div": 8}
```

This means `floor((S * mul + add) / div)`, where `S` is the value of the symbol `sym`. `mul >= 0`, `div >= 1`, and `add` is any 64-bit integer. With `mul` 1, `add` 0 and `div` 1, the dimension is the symbol itself (a plain symbol). The example is the number of frames of the base text recognition model, `W / 8`.

### Values

```json
{"name": "x", "shape": [1, 3, 48, {"sym": 0, "mul": 1, "add": 0, "div": 1}]}
```

A value is the input of the graph or the result of a node. The shape is an array of up to 8 dimensions, and the name is only for messages. The dimensions of the graph input are constants or plain symbols, and every symbol appears in the graph input, so the shape of an input gives the values of all symbols.

### Tensors

```json
{"name": "conv2d_0.w_0", "dtype": "f16", "shape": [32, 3, 3, 3], "offset": 0, "length": 1728}
```

A tensor is a constant stored in the payload, as `f16` (IEEE 754 binary16) or `f32` (binary32) in little-endian and row-major order. `offset` counts from the start of the payload, and `length` is the number of bytes (the number of elements times 2 or 4). The shape has up to 8 dimensions.

Tensors are packed in one canonical way: in ID order, each at the first multiple of 64 at or after the end of the previous one (the first at 0), with zero bytes in the gaps, and the payload ends where the last tensor ends. Every element is finite. `f16` elements are widened to `f32` before they are used, which is exact.

### Nodes

```json
{"name": "Conv.0", "op": "conv2d",
 "inputs": [{"value": 0}, {"tensor": 0}, {"tensor": 1}],
 "output": 1,
 "params": {"stride": [2, 2], "pad": [1, 1, 1, 1], "groups": 1, "activation": "relu"}}
```

A node runs one operation. Each input is `{"value": ID}` or `{"tensor": ID}`, and `output` is the ID of the value it writes. `params` has exactly the keys of the operation (`{}` for operations without parameters). The name is only for messages. The graph follows these rules:

- The nodes run in array order. A node reads only the graph input and values written by earlier nodes. Every value is written once: the graph input by the caller and every other value by one node.
- Every value except the graph output is read by some node, every tensor is read, and the output is not the input.
- The weight and bias of `conv2d` and the scale and bias of `layer_norm` are tensors.

When a model is loaded, the reader evaluates the declared shapes for every combination of symbol values, infers the output shape of every node by the rules in [Operations](#operations), and requires the two to match. It also checks the memory at every combination (see [Limits](#limits)). After that, running the model on an accepted input fails only when it is cancelled or past its deadline.

## Operations

Computation is in `f32`. A product and a sum are rounded separately (no fused multiply-add), and sums are taken in the order given below, so the results do not depend on the number of threads or on SIMD. `exp` is the `f32` exponential of the platform's math library, so results can differ in the last bit between platforms. Two-dimensional operations use the NCHW layout.

| Operation | Inputs | `params` |
|---|---|---|
| `conv2d` | x, weight (tensor), bias (tensor, optional) | `stride`, `pad`, `groups`, `activation` |
| `max_pool2d`, `avg_pool2d` | x | `kernel`, `stride`, `pad` |
| `matmul` | a, b | none |
| `layer_norm` | x, scale (tensor), bias (tensor) | `axis`, `epsilon` |
| `softmax` | x | `axis` |
| `reshape` | x | none |
| `transpose` | x | `perm` |
| `concat` | one or more | `axis` |
| `slice` | x | `axis`, `start`, `end`, `step` |
| `add`, `mul` | a, b | none |
| `sigmoid` | x | none |
| `gelu` | x | none |
| `hard_sigmoid` | x | `alpha`, `beta` (finite f32) |
| `global_avg_pool2d` | x | none |

For the windows of `conv2d` and the pooling operations, `kernel` and `stride` are `[vertical, horizontal]` and at least 1, and `pad` is `[top, left, bottom, right]`. The output size along an axis is `(size + pad_before + pad_after - kernel) / stride + 1`, rounded down; the padded size must be at least the kernel.

### `conv2d`

x is `[N, C, H, W]`, the weight is `[M, C / groups, kh, kw]`, and the bias is `[M]`. `groups` is 1, or equal to both C and M with a weight of `[C, 1, kh, kw]` (a depthwise convolution). `activation` is `"none"` or `"relu"`. The output is `[N, M, oh, ow]`.

Each output starts from the bias (0 without one) and adds `x[n][c][oy * sh + ky - top][ox * sw + kx - left] * w[m][c][ky][kx]` in the order of `(c, ky, kx)`. With `groups` 1, a position in the padding adds a product with 0. In a depthwise convolution (`c = m`), positions in the padding are skipped. The two ways differ only in the sign of an exact zero. `relu` then gives `y` if `y > 0` and `+0` otherwise (also for `-0` and NaN).

### `max_pool2d`, `avg_pool2d`

x is `[N, C, H, W]`, and each `pad` is smaller than the kernel along its axis. The output is `[N, C, oh, ow]`. Positions in the padding are not part of the window. The maximum starts from negative infinity, visits the window in the order of `(ky, kx)`, and replaces the maximum only with a larger value. The average is the sum in the same order divided by the number of positions inside the input. An average that is NaN (a NaN in the window, or both infinities) is written as the NaN whose sign bit is 0 and whose only mantissa bit is the top one (`0x7fc00000`).

### `global_avg_pool2d`

For each plane of an `[N, C, H, W]` input, accumulate its values from +0 in row-major order in f32, then divide by `H * W` in f32. Both spatial dimensions must be positive. The output shape is `[N, C, 1, 1]`. Right-padding pixels in the input count towards the mean. A mean that is NaN is written as the same NaN as in `avg_pool2d` (`0x7fc00000`).

### `matmul`

a is `[..., m, k]`. b is `[k, n]`, shared by all batch items, or `[..., k, n]` with the same leading dimensions as a. The output is `[..., m, n]`, and each element is 0 plus the products `a[..., i, p] * b[..., p, j]` added in increasing `p`.

### `layer_norm`

Normalizes x over the axes from `axis` to the last, taken together as rows of `inner` elements (the product of those dimensions). The scale and bias have `inner` elements each, in any shape, read in row-major order. `epsilon` is positive. For each row, the mean and the population variance are computed in `f64` with Welford's method (for `i = 1, 2, ...`: `d = x_i - mean`, `mean += d / i`, `m2 += d * (x_i - mean)`; then `var = m2 / inner`), and `y_i = f32((x_i - mean) * inv * scale_i + bias_i)` with `inv = 1 / sqrt(var + epsilon)`, all in `f64`.

### `softmax`

Along `axis`, for each position of the other axes: the maximum `mx`, `e_a = exp(x_a - mx)`, the sum of the `e_a` in order, and `y_a = e_a * (1 / sum)`.

### `reshape`, `transpose`, `concat`, `slice`

These only move values, so the bits do not change.

- `reshape`: the output has the declared shape of its value and the same number of elements.
- `transpose`: `perm` is a permutation of the axes; output axis `i` is input axis `perm[i]`.
- `concat`: the inputs have the same rank and the same dimensions except along `axis`, and are joined along `axis` in input order.
- `slice`: `start` and `end` are dimensions (they can depend on symbols) with `0 <= start <= end <=` the size of `axis`, and `step` is at least 1. The output keeps the indexes `start`, `start + step`, ... below `end`, `ceil((end - start) / step)` of them.

### `add`, `mul`, `sigmoid`

`add` and `mul` are `a + b` and `a * b` for each element, with NumPy broadcasting: the shapes are aligned at the last axis, and a dimension of 1 or a missing dimension is repeated. `sigmoid` is `1 / (1 + exp(-x))`.

### `gelu`, `hard_sigmoid`

Both preserve the input shape. GELU computes `x Φ(x)`, where Φ is the standard normal CDF. The Rust kernels compute Φ in f64. Between −6 and 6 they use a fifth-degree Taylor expansion around the nearest multiple of 1/32, with coefficients from libm. Below −6 they evaluate `0.5 * x * erfc(-x / √2)` directly. Above 6 the result rounds to the input f32. This preserves small negative results and signed zero. Negative infinity maps to −0. HardSigmoid computes `clamp(alpha * x + beta, 0, 1)` with a separate f32 rounding after the product and sum. Both propagate NaN. Worker count and kernel selection preserve the result bits on a given platform. NaN payloads can vary across platforms.

## Limits

| Item | Limit |
|---|---|
| Metadata | 64 MiB |
| Payload | 4 GiB |
| Rank of a value or a tensor | 8 |
| Elements of one value, and of the work area of one node | 2^28 |
| Elements alive at once | 2^30 |
| Value of a symbol | 2^20 |
| Combinations of symbol values | 4096 |
| Combinations times (nodes + values) | 2^26 |
| Kernel size, stride, padding, and the channels and height of a recognition input | 2^16 |

Memory is counted in elements, for every combination of symbol values. Starting with the input alive, the reader walks the nodes in order. The peak is the largest `alive + output + work area + widened` over the nodes; after each node, its output is added to `alive`, and the values that it read for the last time are removed. The work area is `k * ceil(n / 16) * 16` for a `conv2d` with `groups` 1 (`k = C * kh * kw`, `n = oh * ow`), the same for a `matmul` (`k` and `n` of the product) times the number of batch items when b is not a matrix, and 0 for the other operations. `widened` covers the `f16` tensors of at least 4096 elements, which stay `f16` in memory and are widened to `f32` while a node reads them; smaller `f16` tensors are widened when the model is loaded and count 0. It is added for each input slot that reads such a tensor: the weight of a `conv2d` with `groups` 1 counts `max(K, M * min(K, 256) * ceil(P / 16))` (`M` output channels, `K = C * kh * kw`, `P = oh * ow`), the weight of a depthwise `conv2d` counts its elements times `N`, and any other slot counts the tensor's elements. Going over a limit is `LimitExceeded`.

## Text recognition models

A model of kind `ocr.recognition.ctc` reads one line of text. Its input is `[1, C, H, W]` with `W` a plain symbol, and its output is `[1, T, K]`: `T` frames, each with a value for each of the `K` classes. The `recognition` object tells how to prepare the input and read the output. The values here are those of the base model, with a short class table:

```json
"recognition": {
  "input": {
    "channels": 3,
    "height": 48,
    "color": "gray_bt601_q8",
    "resize": "bilinear_asymmetric",
    "normalize": {"scale": 0.007843137718737125, "offset": -1.0},
    "pad_value": -1.0
  },
  "output": {"values": "probabilities", "blank": 0},
  "classes": [null, "a", "b", "c", " "]
}
```

`channels` and `height` match the graph input (at most 2^16). The minimum and maximum of the width symbol are multiples of its `multiple_of`, so that the input width computed below is always accepted. `classes` has `K` entries. The blank is `null` and is the only `null`; every other entry is a non-empty string.

### Preparing the input

The input is made from a line image, a crop of `crop_w` by `crop_h` pixels (both at least 1). The arithmetic is `f32`, with products and sums rounded separately. `height`, `channels` and the other names are from `recognition.input`, and `min_width`, `max_width` and `multiple` are those of the width symbol.

1. **Color** (`gray_bt601_q8`): from 8-bit RGB samples, `p = (77 * R + 150 * G + 29 * B) >> 8` in integers. A gray image is used as it is, since `R = G = B` gives the same value. When reading a page with alpha, the OCR engine composites this intensity over white before detecting and cropping lines.
2. **Content width**: `cw = round(crop_w * (height / crop_h))`, rounding halfway cases away from zero, limited to `1..=max_width`. A line of 100 by 32 pixels gives 150 for a height of 48. `InputSpec::content_width` computes this. The text recognition of miwake does not squeeze a line that exceeds the limit: it runs the model on windows of at most `max_width` and joins the outputs ([OCR guide](ocr.md#reading-specific-regions-and-lines)).
3. **Input width**: `W = max(min_width, ceil(cw / multiple) * multiple)`. `InputSpec::input_width` computes this, and the result is always accepted. For more frames, pass a width larger than `cw`; the extra columns are padding.
4. **Resize** (`bilinear_asymmetric`) to `height` by `cw`. For the pixel at row `y` and column `x`:
   - `sy = y * crop_h / height` and `sx = x * crop_w / cw` (multiply, then divide)
   - `y0 = min(floor(sy), crop_h - 1)` and `y1 = min(y0 + 1, crop_h - 1)`, and `x0`, `x1` in the same way
   - `fy = sy - y0` and `fx = sx - x0`
   - `top = p[y0][x0] + (p[y0][x1] - p[y0][x0]) * fx` and `bottom = p[y1][x0] + (p[y1][x1] - p[y1][x0]) * fx`
   - `v = top + (bottom - top) * fy`, not rounded to an integer
5. **Normalize**: `v * scale + offset`. With the values above, `scale` is `f32(1 / 127.5)` and the result is in `[-1, 1]`.
6. **Layout**: the same value goes to every channel, and the columns from `cw` to `W - 1` hold `pad_value`. The tensor is `[1, channels, height, W]` in row-major order.

A crop without pixels has no content width (`content_width` returns `None`); the caller decides what to do with it.

### Reading the output

`output.values` is `probabilities` (after a softmax), `logits` (before it) or `log_probabilities` (the natural logarithm of the probabilities). The converter writes `probabilities`. `output.blank` is the class ID of the CTC blank.

Greedy CTC decoding takes the class with the largest value in each frame (the lowest ID on ties), merges runs of the same ID, drops the blank, and looks up the other IDs in `classes`. For example, the frames `a a blank a` give `aa`, and `a a a` gives `a`. Compare IDs, not strings: the table can hold the same string under more than one ID.

### Class table from a charset file

The converter builds `classes` once from a PaddleOCR charset file (one class per line), and readers use the table as stored:

1. The file is read as UTF-8. A byte order mark at the start is removed.
2. The text is split into lines at `\n`, and one `\r` at the end of each line is removed. The text after the last `\n` is a line only if it is not empty.
3. Each line is one class, even if it has more than one character (a flag emoji is two regional indicator symbols). An empty line gives a space (U+0020); PaddleOCR gives an empty string there, but a class cannot be empty.
4. The blank (`null`, ID 0) is added before the lines, and a space after them.

For example, `a\r\nあ\n\nxy\n` gives `[null, "a", "あ", " ", "xy", " "]`. The converter prints a note that lists the lines with more than one character; in the base model, they are 10 flag emoji.

## DB text detection

The required feature `ocr.detection.db` selects a page detector with input `[1,3,H,W]` and output `[1,1,H,W]`. Its two independent symbols are height first and width second. Both use multiples of 32. The converter accepts heights from 32 through 1,088 and widths from 32 through 1,920, and checks the graph at every supported size.

`detection` specifies `color="bgr"`, `normalize="imagenet_255"`, `resize="bilinear_half_pixel_round32"` and `output="probability_map"`. Choose a uniform scale that fits the model and round each scaled dimension to the nearest allowed multiple of 32 (ties to an even multiple).

1. Sample the 8-bit BGR image bilinearly at half-pixel centers with edge replication. On each axis, map destination index `i` to source coordinate `p = (i + 0.5) * source_size / destination_size - 0.5` in `f64`. Clamp `p` to `[0, source_size - 1]` and convert its fractional part to `f32` to get the interpolation weight `f`.
2. For each channel, interpolate horizontally and then vertically. Compute `(1 - f) * a + f * b` in `f32` using adjacent values `a` and `b` and the weight for that axis. Round the result to the nearest integer only after vertical interpolation, rounding ties up (for example, `100.5` becomes `101`).
3. Use the rounded pixel value in `(pixel / 255 - mean) / std`, computed in `f32`. The means are `[0.485,0.456,0.406]` and the standard deviations are `[0.229,0.224,0.225]`, both in BGR order.

Each output cell gives the text probability at the corresponding input pixel. Map rectangle edges back to the source using its actual width and height divided by the respective model dimensions.

The `resize_nearest2d` operator takes positive integer scales `[sy,sx]`. Output pixel `(y,x)` copies input pixel `(y / sy,x / sx)` using integer division. The `relu` operator applies `max(x,0)`. Both operators require their names in `required_features`. The converter lowers an unpadded 2×2 stride-2 transposed convolution to a 1×1 convolution followed by reshape, transpose and reshape.

Each detection golden record contains a `seed`, `symbols: [H,W]`, `output_shape: [1,1,H,W]` and a row-major `probabilities` array. The converter records two non-square maps with transposed dimensions and checks every pixel against the source ONNX using the recorded absolute and relative tolerances.

```bash
miwake-model-convert convert-detection inference.onnx --license Apache-2.0 -o detector.mwk
miwake-model-convert verify detector.mwk --onnx inference.onnx
cargo run --release -p miwake-nn --example model_check -- detector.mwk --threads 4 --bench 1280x736,1920x1088
```

## Golden records

The converter runs the converted model with ONNX Runtime on a few inputs and stores, for each frame, the two classes with the largest values. A reader checks its own results against them with `Model::verify_golden`.

```json
"golden": {
  "tolerance": {"abs": 0.0001, "rel": 0.001},
  "records": [
    {"seed": 12345, "width": 8, "output_shape": [1, 1, 18710],
     "top2": [[[0, 0.5945010781288147], [76, 0.005537169519811869]]]}
  ]
}
```

- Recognition records use one symbol, the input width. Detection records use the height and width as described above. Each model contains at least one record.
- The tolerance band of a recorded value `v` is `abs + rel * |v|`, in `f32`, with `abs >= 0` and `0 <= rel < 1`.
- A record has a 32-bit seed, a width the model accepts, the output shape at that width (`[1, T, K]`), and one entry for each frame, `[[c1, v1], [c2, v2]]`. `c1` is the class with the largest value (the lowest ID on ties), and `c2` is the class with the largest value among the others. `c1` is not `c2`, and `v1 - v2` is larger than `band(v1) + band(v2)`, so no tolerated error can swap the two.
- The input of a record comes from a linear congruential generator. Starting from `state = seed`, for each element in row-major (NCHW) order, `state = (state * 1664525 + 1013904223) mod 2^32`, and the element is `(state >> 8) / 2^24 * 2 - 1`, a value in `[-1, 1)` that `f32` represents exactly. For the seed 12345, the first four elements are -0.95919466 (`0xbf758dc8`), -0.9669044 (`0xbf77870c`), 0.08631158 (`0x3db0c420`) and 0.26980805 (`0x3e8a2448`).
- A frame matches when the class with the largest value (the lowest ID on ties) is `c1`, and the values of `c1` and `c2` are within the bands of the recorded values.

## Provenance

```json
"provenance": {
  "repository": "huggingface:monkt/paddleocr-onnx",
  "revision": "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65",
  "model": {"path": "languages/chinese/rec.onnx", "sha256": "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a"},
  "charset": {"path": "languages/chinese/dict.txt", "sha256": "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"},
  "license": "Apache-2.0",
  "converter": {"name": "miwake-model-convert", "version": "0.1.0", "options": {"dtype": "f16", "...": "..."}}
}
```

| Key | Meaning |
|---|---|
| `repository` | Optional. The public ID of the upstream, such as `huggingface:org/name` |
| `revision` | Optional. The upstream revision |
| `model` | The original weights: `path` in the upstream and `sha256` (64 lowercase hexadecimal digits) |
| `charset` | Optional. The original charset, in the same form |
| `license` | The SPDX identifier of the model's license |
| `converter` | The `name` and `version` of the converter, and the `options` that affect the result (an object) |

Paths are locations in the upstream, never local paths. Unknown keys are ignored anywhere in `provenance`.

For an ONNX model with external tensor data, `provenance.external_data` is an array of objects such as `{"path":"weights/conv.data","sha256":"..."}`. Each distinct ONNX `location` appears once, sorted by its relative path from the ONNX file. The digest covers the entire file, including unused bytes, and uses 64 lowercase hexadecimal digits. `model.sha256` still covers the ONNX file itself. The converter omits `external_data` for a single-file model.

`verify --onnx` compares the recorded list and digests with the supplied model. A mismatch fails verification even when the output classes match. For older files without this list, the converter warns if the supplied ONNX uses external data and continues the other checks. The Rust reader can run a converted file without the source data.

## Using a model from Rust

```rust
use miwake_nn::{Model, RunOptions, Tensor};

let model = Model::open("miwake-ocr-ja.mwk")?;
let rec = model.meta().recognition().ok_or("not a recognition model")?;

// The input width of a crop of crop_w by crop_h pixels
let cw = rec.input.content_width(crop_w, crop_h).ok_or("empty crop")?;
let width = rec.input.input_width(cw);
let shape = rec.input.shape(width);
let mut data = vec![rec.input.pad_value; shape.iter().product()];
// ... fill columns 0..cw of every channel as in "Preparing the input"

let output = model.run(&Tensor::new(shape.to_vec(), data)?, &RunOptions::default())?;
// output.shape() is [1, T, K]; decode with rec.classes as in "Reading the output"
```

- `Model::open` and `Model::from_bytes` check everything described above and copy the weights out of the file. Large `f16` tensors stay `f16` in memory and are widened to `f32` as the nodes that read them run (a two-dimensional tensor that is only the right operand of `matmul` nodes is kept in the 16-column strips the product reads, and only the strips in use are widened; the one tensor whose packed form is shared stays row-major and is packed into `f32` strips on the first run of the fast path); the other tensors are held as `f32`. The bytes can be dropped after loading.
- `Model::meta` gives the kind, the symbols, the input and output, `recognition` (`InputSpec`, `OutputSpec`, `ClassTable`), the provenance and the golden records.
- `Model::run` takes an input of the declared shape (otherwise `InvalidArgument`) and returns the output. It reuses the buffers of intermediate values within the run and never holds more than the peak counted in "Limits" (besides that, each thread that computes matrix products keeps a work buffer of a little over 1 MiB at most; a product whose single strip is larger than that lays its strips in the work area that the count includes). When the same model runs many times, pass a `Workspace` to `Model::run_with` to reuse the buffers across runs as well (the result is the same; an output that has been read can be handed back with `Workspace::recycle`). `RunOptions` has `path` and `execution` (a `miwake_core::Execution`). The `cancel` of `execution` gives `Cancelled` and its `deadline` gives `TimeLimit`; both are checked before the work, between nodes, inside large operations and before returning. The deadline is a point in time, so passing the same `execution` to several runs shares one deadline.
- `Path::Auto` uses AVX2 when the CPU has it; `Path::Reference` runs the plain scalar code on one thread. With `Path::Auto`, `execution.parallelism` chooses between the thread pool (`Parallelism::Auto`) and the calling thread alone (`Parallelism::Serial`). Every combination gives the same bits.
- The work runs on the thread pool of `miwake_core::parallel` (`MIWAKE_THREADS` or `set_threads`), and `MIWAKE_SIMD` can lower the SIMD level. A `&Model` can run on several threads at once.
- `Model::run_profiled` also returns the time of each node, and `Model::verify_golden` checks the golden records.

## Converting ONNX models

`tools/model-convert` is a Python package. The versions of Python and uv are pinned by `mise.toml`, and those of the libraries (including ONNX Runtime 1.32.0) by `pyproject.toml` and `uv.lock`.

```bash
cd tools/model-convert
mise exec -- uv run miwake-model-convert convert rec.onnx --charset dict.txt -o miwake-ocr-ja.mwk \
    --license Apache-2.0 \
    --upstream-repo huggingface:monkt/paddleocr-onnx \
    --upstream-revision 7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65 \
    --upstream-model-path languages/chinese/rec.onnx \
    --upstream-charset-path languages/chinese/dict.txt
mise exec -- uv run miwake-model-convert verify miwake-ocr-ja.mwk --onnx rec.onnx --charset dict.txt
mise exec -- uv run miwake-model-convert inspect miwake-ocr-ja.mwk
```

`convert` writes the file. `verify` and `inspect` first check the file with the same rules as the Rust reader: the container, the keys, types and values of the [metadata](#metadata), and the graph at every accepted width. A file that breaks a rule stops with an error that names the item, such as `invalid metadata: meta: the key "golden" is required`. Then `verify` checks the golden records with ONNX Runtime (and, with `--onnx` and `--charset`, that the file comes from those files and that the original model gives the same argmax), and `inspect` prints a summary. `inspect --json` prints the metadata as stored, without these checks, so that metadata with missing or invalid items can still be examined. Only the container has to be valid: the header, the sections and their checksums, and JSON that the reader can parse (see [Metadata](#metadata)). Numbers are shown as the reader reads them, so `-0` appears as `-0.0`. If the reader closes the output pipe early, the command stops printing. `verify` still completes its checks, and `convert` and `convert-detection` still write the file. The exit status reflects the result even when the pipe closed during the final flush. The exit status is 0 on success, 1 when a verification fails, and 2 on an error. An error is one line `error: ...` on standard error that names the file and what failed: a file that cannot be read or written (`cannot read rec.onnx: No such file or directory`), a file that is not an ONNX model, a model that ONNX Runtime rejects or fails to run, or a file that breaks a rule.

The options of `convert`:

| Option | Default | Meaning |
|---|---|---|
| `--charset FILE` | required | The charset, one class per line |
| `-o`, `--output FILE` | required | The file to write |
| `--license ID` | required | The SPDX identifier of the model's license |
| `--dtype` | `f16` | How weights are stored: `f16` or `f32` |
| `--min-width`, `--max-width`, `--width-multiple` | 8, 2048, 8 | The input widths the model accepts; the minimum and maximum must be multiples of `--width-multiple` |
| `--probe-widths` | 8,16,24,32,48,64,104,160,320 | The widths at which ONNX Runtime runs the model to measure shapes and constants |
| `--golden-widths` | 8,104,320,2048 | The widths of the golden records |
| `--seed`, `--seed-tries` | 12345, 64 | The seed of the golden inputs; when a frame's top two classes are too close, the next seeds are tried |
| `--abs-tol`, `--rel-tol` | 0.0001, 0.001 | The golden tolerance |
| `--upstream-repo`, `--upstream-revision` | none | `provenance.repository` and `revision` |
| `--upstream-model-path`, `--upstream-charset-path` | the file names | The paths in `provenance` |

### What `convert` does

1. Reads the ONNX model. The file is binary protobuf whatever its extension (ONNX text formats are not read), and external data is read from the directory of the model. ONNX Runtime must accept the model at this point. The model has one NCHW input with fixed C and H, one output, and only the default operator domain. `Constant` nodes become constants.
2. Runs ONNX Runtime at the probe widths and records every intermediate value.
3. Folds the nodes whose inputs are all constants into constants, when the result is the same at every probe width.
4. Folds the shape computations that start from `Shape` (`Shape`, `Gather`, `Concat`, `Unsqueeze`, `Squeeze`, `Slice`, `Cast`, `Add`, `Sub`, `Mul`, `Div`) into dimensions `floor((W * mul + add) / div)` that fit the measured values. A node is folded only when every input comes from a shape or is a constant.
5. Fuses a `BatchNormalization` that follows a `Conv` into the weights, in `float32`: `factor = scale / sqrt(var + eps)`, `W' = W * factor`, `b' = (b - mean) * factor + beta`. Fuses a `Relu` that follows a `Conv` into its activation.
6. Fuses a LayerNorm written as `ReduceMean`, `Sub`, `Pow` (2), `ReduceMean`, `Add` (epsilon), `Sqrt`, `Div`, `Mul` (scale), `Add` (bias) over the last axis into `layer_norm`.
7. Maps the remaining operators (table below) and fits the shape of every value to dimensions.
8. Checks the graph at every accepted width with the same rules as the reader, requires a softmax over the last axis that gives `[1, T, K]`, and builds the class table, which must have `K` entries.
9. Records the golden outputs: for each golden width, ONNX Runtime runs an ONNX graph rebuilt from the converted graph and its stored weights (opset 20, `CPUExecutionProvider`, graph optimizations disabled, one thread). The original ONNX model runs on the same input, and every frame must keep its argmax.
10. Writes the file, reads it back with the same checks as `verify`, and checks that the tensors are unchanged.

The converter stops with an error rather than guess. The same model, charset and options give the same file, byte for byte; the file has no time stamps or local paths.

| ONNX | `.mwk` | Conditions |
|---|---|---|
| `Conv` | `conv2d` | 2-D, constant weight and bias, no dilation, `group` 1 or depthwise. `auto_pad` `NOTSET`, `VALID`, `SAME_UPPER` or `SAME_LOWER`; `SAME_*` must give the same padding at every accepted width |
| `MaxPool`, `AveragePool` | `max_pool2d`, `avg_pool2d` | 2-D, no dilation. `ceil_mode` 1 only if it does not change the output size at any accepted width; `count_include_pad` 1 only without padding |
| `MatMul` | `matmul` | b with the same leading dimensions, or a matrix |
| `LayerNormalization` | `layer_norm` | Constant scale and bias |
| `Softmax` | `softmax` | Before opset 13, only over the last axis |
| `Reshape`, `Squeeze`, `Unsqueeze` | `reshape` | The target shape does not depend on the data |
| `Transpose`, `Concat` | `transpose`, `concat` | |
| `Slice` | `slice` | Opset 10 or later, one axis, a positive step, bounds that are constants or come from shapes. After clamping, each bound must be one dimension formula at every accepted size, so a bound that bends such as `min(400, W)` is rejected. The axis and the step are constants, or come from shapes and are the same at every width |
| `Add`, `Mul`, `Sigmoid` | `add`, `mul`, `sigmoid` | |
| `BatchNormalization`, `Relu` | fused | Only right after a `Conv` |
| `Identity` | forwards its input | Includes chains and the model output |
| `Conv` followed by `Add` | convolution bias | Bias-free convolution, single consumer, constant of shape `[1, C_out, 1, 1]` |
| `Gelu` or its erf decomposition | `gelu` | Exact GELU. The decomposition divides by √2, takes erf, adds 1, multiplies by the original input and scales by 0.5. Each intermediate has one consumer |
| `HardSigmoid` | `hard_sigmoid` | Finite alpha and beta |
| `GlobalAveragePool` or `ReduceMean` | `global_avg_pool2d` | NCHW, both spatial axes, keep dimensions |

### PP-OCRv6 recognizers

For the official small and medium ONNX files, extract the character list from the matching revision of `inference.yml` using PyYAML. Preserve its order and pass the resulting UTF-8 file to `--charset`. The converter adds the CTC blank and trailing space.

```python
from pathlib import Path
import yaml

settings = yaml.safe_load(Path("inference.yml").read_text(encoding="utf-8"))
chars = settings["PostProcess"]["character_dict"]
Path("charset.txt").write_text("".join(f"{c}\n" for c in chars), encoding="utf-8", newline="\n")
```

### Tests

```bash
cd tools/model-convert
mise exec -- uv run pytest
```

The Rust tests read `crates/miwake-nn/tests/data/tiny.mwk`, which the converter tests make from a small ONNX model built in `tests/tiny.py`. After changing the converter or the format, update it with `MIWAKE_UPDATE_FIXTURE=1 mise exec -- uv run pytest tests/test_fixture.py`.

The Rust tests and the converter tests both read `crates/miwake-nn/tests/data/metadata-cases.json`. Each row is a change to the metadata of `tiny.mwk` (JSON Patch `add`, `remove` and `replace`) and whether the file is accepted, so both readers accept the same files. When a rule changes, add rows there. `metadata-json-cases.json` next to it does the same for the JSON text as stored, for what a change of values cannot express (number syntax, escapes, invalid UTF-8): each row replaces a string that occurs exactly once in the stored JSON sections.

To check a converted model with the Rust reader:

```bash
mise exec -- cargo run --release -p miwake-nn --example model_check -- miwake-ocr-ja.mwk --bench 104,320
MIWAKE_MODEL_DIR=<directory with miwake-ocr-ja.mwk> mise exec -- cargo test --release -p miwake-nn --test real_model -- --ignored
```
