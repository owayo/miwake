"""ONNX の文字認識モデルと文字表から `.mwk` を作る。"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from miwake_model_convert import (
    CONVERTER_NAME,
    __version__,
    golden,
    mwk,
    ortexec,
    schema,
)
from miwake_model_convert.charset import read_charset
from miwake_model_convert.errors import read_file
from miwake_model_convert.golden import Tolerance
from miwake_model_convert.graph import (
    OP_FEATURES,
    Graph,
    GraphError,
    Symbol,
    check_symbols,
)
from miwake_model_convert.onnx_import import (
    ConversionError,
    import_onnx,
    load,
    probe,
    read_onnx,
)

#: 前処理の正規化 `p * (1 / 127.5) - 1` (float32)。
NORMALIZE_SCALE = float(np.float32(1.0) / np.float32(127.5))
NORMALIZE_OFFSET = -1.0
#: 本体より右の埋め草 (正規化の後の値)。
PAD_VALUE = -1.0
#: 誤りの文で、変換したグラフを指す名前。
_CONVERTED = "the converted graph"


@dataclass
class Options:
    """変換のオプション。"""

    #: 重みを保存する型 (f16 か f32)。
    dtype: str = "f16"
    min_width: int = 8
    max_width: int = 2048
    width_multiple: int = 8
    #: 形の当てはめと定数の畳み込みのために ONNX Runtime を動かす幅。
    probe_widths: list[int] = field(
        default_factory=lambda: [8, 16, 24, 32, 48, 64, 104, 160, 320]
    )
    #: golden を記録する幅。
    golden_widths: list[int] = field(default_factory=lambda: [8, 104, 320, 2048])
    #: golden の入力の種 (順位の差が小さすぎるフレームがあれば次の種を試す)。
    seed: int = 12345
    seed_tries: int = 64
    tolerance: Tolerance = field(default_factory=lambda: Tolerance(1e-4, 1e-3))
    #: 上流の公開 ID (例: `huggingface:org/name`)。
    repository: str | None = None
    revision: str | None = None
    #: 上流のリポジトリの中での重みと文字表の場所 (省略時はファイル名)。
    model_path: str | None = None
    charset_path: str | None = None
    license: str = ""

    def recorded(self) -> dict[str, Any]:
        """provenance.converter.options に記録する値を返す。

        Returns:
            結果に効くオプション (ローカルのパスは含めない)。

        """
        return {
            "dtype": self.dtype,
            "probe_widths": self.probe_widths,
            "golden_widths": self.golden_widths,
            "seed": self.seed,
            "tolerance": self.tolerance.to_json(),
            "golden_reference": f"onnxruntime {ort.__version__} "
            "CPUExecutionProvider, graph optimizations disabled, 1 thread",
        }


@dataclass
class Result:
    """変換の結果。"""

    data: bytes
    meta: dict[str, Any]
    graph: Graph
    notes: list[str]


def _sha256(path: Path) -> str:
    return hashlib.sha256(read_file(path)).hexdigest()


def _golden(
    graph: Graph,
    original: ort.InferenceSession,
    original_name: str,
    options: Options,
    log: Callable[[str], None],
) -> list[dict[str, Any]]:
    """Golden を記録し、元の ONNX と argmax が一致することを確かめる。

    ONNX Runtime がグラフを受け付けないか、実行に失敗すれば `OnnxRuntimeError` になる。

    Args:
        graph: 変換したグラフ。
        original: 元の ONNX のセッション。
        original_name: 元の ONNX のファイルの名前。
        options: オプション。
        log: 経過を書く関数。

    Returns:
        幅ごとの golden の記録。

    Raises:
        ConversionError: 幅を受けないか、argmax が変わるか、余裕のある種がない。

    """
    records = []
    worst = 0.0
    for width in options.golden_widths:
        if not graph.symbols[0].accepts(width):
            raise ConversionError(f"golden width {width} is not accepted by the model")
        # 種を変えて試すあいだ、同じ幅のセッションを使い回す
        sess = ortexec.session_for(graph, width, _CONVERTED)
        for k in range(options.seed_tries):
            seed = (options.seed + k) & 0xFFFFFFFF
            x = golden.input_for(graph, seed, width)
            y = ortexec.run(sess, x, f"{_CONVERTED} at width {width}")
            rec = golden.record(seed, width, y, options.tolerance)
            if rec is None:
                continue
            # 変換の確認: 元の ONNX (float32 の重み) と順位が変わらないこと
            y0 = ortexec.run(original, x, f"{original_name} at width {width}")
            changed = golden.argmax_changes(y0, y)
            if changed.size:
                raise ConversionError(
                    f"width {width} seed {seed}: the converted model changes the "
                    f"argmax of {changed.size} frames (first {int(changed[0])}) "
                    "compared with the original model; try --dtype f32"
                )
            worst = max(worst, float(np.max(np.abs(y0 - y))))
            records.append(rec)
            log(f"  golden: width {width} seed {seed} ({y.shape[1]} frames)")
            break
        else:
            raise ConversionError(
                f"width {width}: no seed in {options.seed_tries} tries gives frames "
                "whose top two classes differ by more than the tolerance"
            )
    log(f"  max |original - converted| on the golden inputs: {worst:.3g}")
    return records


def convert(
    onnx_path: Path,
    charset_path: Path,
    options: Options,
    log: Callable[[str], None] = print,
) -> Result:
    """文字認識の ONNX と文字表を `.mwk` にする。

    ConversionError のほか、ファイルを読めなければ `FileAccessError`、ONNX Runtime が
    モデルを受け付けないか実行に失敗すれば `OnnxRuntimeError`、文字表を UTF-8 として
    読めなければ `CharsetError` になる (どれも `InputError`)。

    Args:
        onnx_path: ONNX のファイル。
        charset_path: 文字表 (1 行 1 文字)。
        options: オプション。
        log: 経過を書く関数。

    Returns:
        ファイルのバイト列と meta。

    Raises:
        ConversionError: 変換できない。

    """
    if options.dtype not in mwk.DTYPES:
        raise ConversionError(f"unknown dtype {options.dtype!r}")
    if not options.license:
        raise ConversionError("the license (an SPDX identifier) is required")
    if not options.golden_widths:
        raise ConversionError("at least one golden width is required")
    width = Symbol("W", options.min_width, options.max_width, options.width_multiple)
    try:
        check_symbols([width])
    except GraphError as e:
        raise ConversionError(f"the width limits are not supported: {e}") from None
    # 前処理で決める入力の幅 (内容の幅を倍数に切り上げた幅) をいつも受けるように
    if width.min % width.multiple_of or width.max % width.multiple_of:
        raise ConversionError(
            "the minimum and maximum widths must be multiples of the width multiple"
        )

    model = read_onnx(onnx_path)
    # 変換器が定数を読む前に、ONNX Runtime がモデルを受け付けることを確かめる (壊れた
    # テンソルや属性は、ここで ONNX Runtime の文で報告する)。golden の確認にも使う
    original = ortexec.session(model, onnx_path.name)
    onnx_graph = load(model)
    log(
        f"read {onnx_path.name}: {len(onnx_graph.nodes)} operators, "
        f"opset {onnx_graph.opset}"
    )
    for w in options.probe_widths:
        if not width.accepts(w):
            raise ConversionError(f"probe width {w} is not accepted by the model")
    probes = probe(
        model, onnx_graph, options.probe_widths, options.seed, onnx_path.name
    )
    imported = import_onnx(onnx_graph, probes, options.dtype, width)
    graph = imported.graph
    log(
        f"  folded {imported.folded} constants and {imported.shape_values} shape "
        f"values; fused {imported.batchnorms} batch norms, {imported.relus} ReLUs, "
        f"{imported.layernorms} layer norms"
    )
    log(
        f"  removed {imported.identities} Identity nodes; fused {imported.biases} channel biases "
        f"and {imported.gelus} erf GELUs; imported "
        f"{sum(n.op == 'hard_sigmoid' for n in graph.nodes)} HardSigmoids and "
        f"{sum(n.op == 'global_avg_pool2d' for n in graph.nodes)} global average pools"
    )
    log(
        f"  {len(graph.nodes)} operators, {len(graph.tensors)} tensors "
        f"({options.dtype})"
    )
    try:
        graph.validate()
    except GraphError as e:
        raise ConversionError(f"the converted graph is inconsistent: {e}") from None

    # 出力は Softmax の後の確率 [1, T, C]
    last = next(n for n in graph.nodes if n.output == graph.output)
    out_dims = graph.values[graph.output].dims
    if last.op != "softmax" or last.params["axis"] != len(out_dims) - 1:
        raise ConversionError("the model must end with a softmax over the last axis")
    if len(out_dims) != 3 or not out_dims[2].is_const() or out_dims[0].const != 1:
        raise ConversionError("the model output must be [1, T, C]")
    charset = read_charset(charset_path)
    classes = out_dims[2].const
    if len(charset.labels) != classes:
        raise ConversionError(
            f"the charset gives {len(charset.labels)} classes "
            f"but the model outputs {classes}"
        )
    notes = []
    if charset.long_lines:
        more = " ..." if len(charset.long_lines) > 10 else ""
        notes.append(
            "charset lines with more than one character (each is one class): "
            f"{charset.long_lines[:10]}{more}"
        )

    records = _golden(graph, original, onnx_path.name, options, log)

    graph_part, payload = mwk.graph_meta(graph)
    meta: dict[str, Any] = {
        "required_features": sorted(
            OP_FEATURES.intersection(n.op for n in graph.nodes)
        ),
        "kind": "ocr.recognition.ctc",
        **graph_part,
        "recognition": {
            "input": {
                "channels": onnx_graph.channels,
                "height": onnx_graph.height,
                "color": "gray_bt601_q8",
                "resize": "bilinear_asymmetric",
                "normalize": {"scale": NORMALIZE_SCALE, "offset": NORMALIZE_OFFSET},
                "pad_value": PAD_VALUE,
            },
            "output": {"values": "probabilities", "blank": 0},
            "classes": charset.labels,
        },
        "golden": {
            "tolerance": options.tolerance.to_json(),
            "records": records,
        },
        "provenance": {
            **({"repository": options.repository} if options.repository else {}),
            **({"revision": options.revision} if options.revision else {}),
            "model": {
                "path": options.model_path or onnx_path.name,
                "sha256": _sha256(onnx_path),
            },
            "charset": {
                "path": options.charset_path or charset_path.name,
                "sha256": charset.sha256,
            },
            "license": options.license,
            "converter": {
                "name": CONVERTER_NAME,
                "version": __version__,
                "options": options.recorded(),
            },
        },
    }
    data = mwk.pack(meta, payload)
    # 書いたものを読み手と同じ検査を通して読み直し、同じグラフになることを確かめる
    again = schema.read_model(mwk.unpack(data)).graph
    for a, b in zip(again.tensors, graph.tensors, strict=True):
        if a.array.tobytes() != b.array.tobytes():
            raise ConversionError(f"tensor {a.name!r} does not round-trip")
    return Result(data, meta, graph, notes)
