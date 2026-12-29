"""ONNX のグラフを `.mwk` のグラフにする。

形は記号で推論しない。いくつかの幅で ONNX Runtime を実際に動かし、すべての中間値を
測ってから、次の順に書き換える。

1. Identity の参照を元の入力につなぎ、入力がすべて定数のノードを、測った値の定数に畳む (どの幅でも同じ値のときだけ)
2. `Shape` から派生する形の計算を、幅の一次式 `floor((W * mul + add) / div)` に畳む
3. 畳み込みの直後のチャネル別加算をバイアスに、BatchNormalization を重みに、ReLU を活性化に取り込む
4. 分解された LayerNorm (ReduceMean, Sub, Pow, ReduceMean, Add, Sqrt, Div, Mul, Add)
   と erf 形式の GELU を、それぞれ 1 つの演算にまとめる
5. 残った演算を `.mwk` の演算に置き換え、値の形を測った形に当てはめる

当てはまらない形や、扱えない演算・属性があれば変換を止める。推測で通すより止まる方がよい。
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import external_data_helper as external
from onnx import helper, numpy_helper
from onnx.checker import ValidationError

from miwake_model_convert import golden, ortexec
from miwake_model_convert.errors import InputError, first_line, read_file
from miwake_model_convert.graph import (
    MAX_VALUE_ELEMENTS,
    Dim,
    Graph,
    Node,
    Symbol,
    Tensor,
    Value,
    fit_dim,
)

ProbeSize = int | tuple[int, int]
Probes = dict[ProbeSize, dict[str, np.ndarray]]


class ConversionError(InputError, RuntimeError):
    """変換を続けられない。壊れたモデルを黙って書き出すより、ここで止める。"""


def attr(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    """ノードの属性を取り出す。

    Args:
        node: ノード。
        name: 属性の名前。
        default: 無いときの値。

    Returns:
        属性の値 (文字列は str にする)。

    """
    for a in node.attribute:
        if a.name == name:
            v = helper.get_attribute_value(a)
            return v.decode() if isinstance(v, bytes) else v
    return default


def label(node: onnx.NodeProto) -> str:
    """ノードの表示名を返す。

    Args:
        node: ノード。

    Returns:
        名前 (無ければ最初の出力の名前)。

    """
    return node.name or node.output[0]


@dataclass
class OnnxGraph:
    """書き換え途中の ONNX のグラフ。"""

    nodes: list[onnx.NodeProto]
    consts: dict[str, np.ndarray]
    input_name: str
    output_name: str
    opset: int
    #: 入力の形 `[チャネル, 高さ]` (N と W を除く)。
    channels: int
    height: int
    producer: dict[str, onnx.NodeProto] = field(default_factory=dict)
    consumers: dict[str, list[onnx.NodeProto]] = field(default_factory=dict)

    def reindex(self) -> None:
        """生産者と消費者の索引を作り直す。"""
        self.producer = {}
        self.consumers = {}
        for node in self.nodes:
            for out in node.output:
                self.producer[out] = node
            for inp in node.input:
                self.consumers.setdefault(inp, []).append(node)

    def users(self, name: str) -> list[onnx.NodeProto]:
        """値を読むノード。

        Args:
            name: 値の名前。

        Returns:
            読むノード (同じノードが 2 回読むなら 2 回並ぶ)。

        """
        return self.consumers.get(name, [])

    def only_user(self, value: str, op_type: str) -> onnx.NodeProto | None:
        """途中の値が指定した演算だけに渡る場合に、そのノードを返す。"""
        users = self.users(value)
        if (
            value != self.output_name
            and len(users) == 1
            and users[0].op_type == op_type
        ):
            return users[0]
        return None

    def redirect(self, old: str, new: str) -> None:
        """値 `old` を読む箇所を `new` に付け替える。

        Args:
            old: 元の値の名前。
            new: 新しい値の名前。

        """
        for node in self.users(old):
            for i, name in enumerate(node.input):
                if name == old:
                    node.input[i] = new
        if self.output_name == old:
            self.output_name = new

    def remove(self, removed: list[onnx.NodeProto]) -> None:
        """ノードを取り除き、索引を作り直す。

        Args:
            removed: 取り除くノード。

        """
        ids = {id(n) for n in removed}
        self.nodes = [n for n in self.nodes if id(n) not in ids]
        self.reindex()


# ---- 読み込みと実測


def _tensor_array(tensor: onnx.TensorProto) -> np.ndarray:
    try:
        return numpy_helper.to_array(tensor)
    except (ValueError, TypeError) as e:
        raise ConversionError(
            f"invalid ONNX tensor {tensor.name!r}: {first_line(e)}"
        ) from None


def _check_names(model: onnx.ModelProto, filename: str) -> None:
    graph = model.graph
    for fields in (graph.input, graph.output, graph.initializer):
        if any(not isinstance(field.name, str) for field in fields):
            raise ConversionError(f"{filename}: a tensor name is not valid UTF-8")
    for index, node in enumerate(graph.node):
        names = (node.name, *node.input, *node.output)
        if any(not isinstance(name, str) for name in names):
            raise ConversionError(
                f"{filename}: a name in node {index} is not valid UTF-8"
            )


def _constant_value(node: onnx.NodeProto) -> np.ndarray:
    for a in node.attribute:
        v = helper.get_attribute_value(a)
        if a.name == "value":
            return _tensor_array(v)
        if a.name in ("value_float", "value_floats"):
            return np.asarray(v, dtype=np.float32)
        if a.name in ("value_int", "value_ints"):
            return np.asarray(v, dtype=np.int64)
    raise ConversionError(f"Constant {label(node)} has an unsupported value attribute")


def _load_external_data(
    model: onnx.ModelProto, directory: Path
) -> list[dict[str, str]]:
    """外部データを読み、ファイルごとに相対パスと SHA-256 を返す。"""
    # onnx 1.24 の load_external_data_for_model と同じ列挙・パス検査・範囲検査を使う。
    # 通常の読み込みでは location が消えるため、ファイル単位でまとめてから開く。
    files: dict[str, list[tuple[onnx.TensorProto, external.ExternalDataInfo]]] = {}
    for tensor in external._get_all_tensors(model):
        if external.uses_external_data(tensor):
            info = external.ExternalDataInfo(tensor)
            if not isinstance(info.location, str):
                raise ValueError("an external data location is not valid UTF-8")
            files.setdefault(info.location, []).append((tensor, info))

    records = []
    for location, tensors in sorted(files.items()):
        fd = external._open_external_data_fd(
            str(directory), location, tensors[0][0].name, True
        )
        with os.fdopen(fd, "rb") as stream:
            for tensor, info in tensors:
                # offset が無いテンソルも、直前の読み取り位置によらず先頭から読む。
                if info.offset is None:
                    stream.seek(0)
                tensor.raw_data = external._validate_external_data_file_bounds(
                    stream, info, tensor.name
                )
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records.append({"path": location, "sha256": digest})
    if files:
        external.convert_model_from_external_data(model)
    return records


def read_onnx(path: Path) -> tuple[onnx.ModelProto, str, list[dict[str, str]]]:
    """ONNX のファイルを読む。

    拡張子によらず、ONNX の正式な形 (protobuf) として読む。外部データがあれば、
    ファイルと同じディレクトリから読む。ファイルを読めなければ `FileAccessError`
    になる。外部データはモデルの一部なので、読めなければ ONNX として読めないのと
    同じに扱う。

    Args:
        path: ONNX のファイル。

    Returns:
        ONNX のモデル、本体の SHA-256、外部ファイルごとの相対パスと SHA-256。

    Raises:
        ConversionError: ONNX のモデルとして読めないか、外部データを読めない。

    """
    data = read_file(path)
    try:
        model = onnx.load_model_from_string(data)
    except DecodeError as e:
        raise ConversionError(
            f"{path.name} is not an ONNX model: {first_line(e)}"
        ) from None
    _check_names(model, path.name)
    try:
        external_data = _load_external_data(model, path.parent)
    except (OSError, ValueError, ValidationError) as e:
        # 場所が無い・ディレクトリの外 (ValidationError)、範囲が合わない (ValueError)、
        # 開けない (OSError)
        raise ConversionError(
            f"cannot read the external data of {path.name}: {first_line(e)}"
        ) from None
    return model, hashlib.sha256(data).hexdigest(), external_data


def load(model: onnx.ModelProto, *, detection: bool = False) -> OnnxGraph:
    """ONNX のモデルから書き換え用のグラフを作る。

    Constant ノードと initializer は定数の表にまとめる。定数の中身はここで初めて配列に
    するので、壊れたテンソルや属性は、先に ONNX Runtime のセッションを作って
    (`ortexec.session`) 報告しておく。

    Args:
        model: ONNX のモデル (書き換えない)。

    Returns:
        書き換え用のグラフ。

    Raises:
        ConversionError: 入力か出力が 1 つでない、ほかの domain の演算がある、など。

    """
    # 融合はノードを書き換えるので、元のモデルは触らずに写しを書き換える
    work = onnx.ModelProto()
    work.CopyFrom(model)
    g = work.graph
    opset = next(
        (o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None
    )
    if opset is None:
        raise ConversionError("the model does not import the default ONNX domain")
    consts = {init.name: _tensor_array(init) for init in g.initializer}
    nodes = []
    for node in g.node:
        if node.domain not in ("", "ai.onnx"):
            raise ConversionError(f"{label(node)}: operator domain {node.domain!r}")
        if node.op_type == "Constant":
            consts[node.output[0]] = _constant_value(node)
        else:
            nodes.append(node)
    inputs = [i for i in g.input if i.name not in consts]
    if len(inputs) != 1 or len(g.output) != 1:
        raise ConversionError(
            f"only models with one input and one output are supported "
            f"(found {len(inputs)} inputs and {len(g.output)} outputs)"
        )
    dims = inputs[0].type.tensor_type.shape.dim
    if (
        len(dims) != 4
        or not dims[1].dim_value
        or (not detection and not dims[2].dim_value)
    ):
        raise ConversionError(
            "the input must be [N, C, H, W] with fixed C and H (an NCHW image)"
        )
    if detection and (dims[1].dim_value != 3 or dims[2].dim_value or dims[3].dim_value):
        raise ConversionError(
            "detection needs a [1, 3, H, W] input with dynamic H and W"
        )
    graph = OnnxGraph(
        nodes=nodes,
        consts=consts,
        input_name=inputs[0].name,
        output_name=g.output[0].name,
        opset=opset,
        channels=dims[1].dim_value,
        height=dims[2].dim_value,
    )
    graph.reindex()
    return graph


def probe(
    model: onnx.ModelProto,
    graph: OnnxGraph,
    widths: list[ProbeSize],
    seed: int,
    name: str,
) -> Probes:
    """すべての中間値を出力にした ONNX を幅ごとに実行し、値を集める。

    ONNX Runtime がモデルを受け付けないか、実行に失敗すれば `OnnxRuntimeError` になる。

    Args:
        model: ONNX のモデル。
        graph: 書き換え用のグラフ (Constant を除いたノード)。
        widths: 実行する幅。
        seed: 入力の乱数の種。
        name: 誤りの文でモデルを指す名前 (ファイルの名前)。

    Returns:
        幅 -> {値の名前: 値}。

    """
    for width in widths:
        h, w = width if isinstance(width, tuple) else (graph.height, width)
        elements = graph.channels * h * w
        if elements > MAX_VALUE_ELEMENTS:
            raise ConversionError(
                f"{name}: probe input at width {width} needs {elements} elements "
                f"(limit {MAX_VALUE_ELEMENTS})"
            )
    exposed = onnx.ModelProto()
    exposed.CopyFrom(model)
    names = {o.name for o in exposed.graph.output}
    for node in graph.nodes:
        for out in node.output:
            if out and out not in names:
                exposed.graph.output.append(onnx.ValueInfoProto(name=out))
                names.add(out)
    sess = ortexec.session(exposed, name)
    outputs = [o.name for o in sess.get_outputs()]
    result: Probes = {}
    for w in widths:
        h, cols = w if isinstance(w, tuple) else (graph.height, w)
        x = golden.lcg_input(seed, [1, graph.channels, h, cols])
        values = ortexec.run_all(sess, x, f"{name} at width {w}")
        result[w] = dict(zip(outputs, values, strict=True))
        result[w][graph.input_name] = x
    return result


# ---- 定数と形の計算


def fold_constants(graph: OnnxGraph, probes: Probes) -> int:
    """入力がすべて定数のノードを、実測した値の定数に畳む。

    どの幅でも同じ値であることを確かめてから畳むので、入力に依存する値は畳まない。

    Args:
        graph: グラフ (書き換える)。
        probes: 幅ごとの実測値。

    Returns:
        畳んだノードの数。

    """
    widths = sorted(probes)
    folded = []
    for node in graph.nodes:
        inputs = [i for i in node.input if i]
        if not inputs or not all(i in graph.consts for i in inputs):
            continue
        if len(node.output) != 1 or any(
            node.output[0] not in probes[w] for w in widths
        ):
            continue
        values = [probes[w][node.output[0]] for w in widths]
        if all(
            v.shape == values[0].shape and np.array_equal(v, values[0]) for v in values
        ):
            graph.consts[node.output[0]] = values[0]
            folded.append(node)
    graph.remove(folded)
    return len(folded)


#: 形の計算に現れる演算。
SHAPE_OPS = {
    "Shape",
    "Gather",
    "Concat",
    "Unsqueeze",
    "Squeeze",
    "Slice",
    "Cast",
    "Add",
    "Sub",
    "Mul",
    "Div",
}


def shape_values(graph: OnnxGraph, probes: Probes) -> dict[str, list[Dim]]:
    """`Shape` から派生した小さな整数の配列を見つけ、要素ごとに幅の式を当てはめる。

    Args:
        graph: グラフ。
        probes: 幅ごとの実測値。

    Returns:
        値の名前 -> 要素ごとの式。

    """
    widths = sorted(probes)
    found: dict[str, list[Dim]] = {}
    for node in graph.nodes:
        if node.op_type not in SHAPE_OPS:
            continue
        # 入力が 1 つでもデータから決まるなら、測った値が形と同じでも、形からは決まらない
        if node.op_type != "Shape" and not (
            any(i in found for i in node.input)
            and all(not i or i in found or i in graph.consts for i in node.input)
        ):
            continue
        out = node.output[0]
        if any(out not in probes[w] for w in widths):
            continue
        sample = probes[widths[0]][out]
        if sample.dtype.kind not in "iu" or sample.ndim > 1 or sample.size > 8:
            continue
        dims = []
        for k in range(sample.size):
            fitted = _fit_probe_dim(
                {w: int(np.ravel(probes[w][out])[k]) for w in widths}
            )
            if fitted is None:
                break
            dims.append(fitted)
        else:
            found[out] = dims
    return found


# ---- 融合


def remove_identities(graph: OnnxGraph) -> int:
    """Identity の鎖をたどり、各入力名とグラフ出力を元の値に戻す。"""
    aliases = {}
    remaining = []
    for node in graph.nodes:
        for slot, name in enumerate(node.input):
            if name in aliases:
                node.input[slot] = aliases[name]
        if node.op_type == "Identity":
            aliases[node.output[0]] = node.input[0]
        else:
            remaining.append(node)
    graph.output_name = aliases.get(graph.output_name, graph.output_name)
    graph.nodes = remaining
    graph.reindex()
    return len(aliases)


def fuse_conv_bias(graph: OnnxGraph) -> int:
    """バイアスの無い畳み込みに、直後のチャネル別の加算を取り込む。"""
    removed = []
    for conv in graph.nodes:
        if conv.op_type != "Conv" or (len(conv.input) > 2 and conv.input[2]):
            continue
        add = graph.only_user(conv.output[0], "Add")
        weight = graph.consts.get(conv.input[1])
        if add is None or weight is None or weight.ndim != 4:
            continue
        bias = _other_constant(graph, add, conv.output[0])
        if bias is None or bias.shape != (1, weight.shape[0], 1, 1):
            continue
        # 取り除く出力名を定数に再利用する。他の重み (共有される場合もある) は書き換えない。
        name = add.output[0]
        graph.redirect(name, conv.output[0])
        graph.consts[name] = bias.reshape(-1)
        del conv.input[2:]
        conv.input.append(name)
        removed.append(add)
    graph.remove(removed)
    return len(removed)


def fuse_batchnorm(graph: OnnxGraph) -> int:
    """畳み込みの直後の BatchNormalization を、畳み込みの重みとバイアスに畳む。

    `factor = scale / sqrt(var + eps)`、`W' = W * factor`、
    `b' = (b - mean) * factor + beta` を float32 で計算する。

    Args:
        graph: グラフ (書き換える)。

    Returns:
        畳んだ数。

    Raises:
        ConversionError: 畳めない BatchNormalization がある。

    """
    removed = []
    for bn in graph.nodes:
        if bn.op_type != "BatchNormalization":
            continue
        name = label(bn)
        conv = graph.producer.get(bn.input[0])
        if conv is None or conv.op_type != "Conv" or len(graph.users(bn.input[0])) != 1:
            raise ConversionError(f"{name}: BatchNormalization must follow a Conv")
        if len([o for o in bn.output if o]) != 1 or attr(bn, "training_mode", 0):
            raise ConversionError(
                f"{name}: only inference BatchNormalization is supported"
            )
        params = [graph.consts.get(i) for i in bn.input[1:5]]
        weight = graph.consts.get(conv.input[1])
        if any(p is None for p in params) or weight is None:
            raise ConversionError(
                f"{name}: BatchNormalization parameters must be constants"
            )
        if len(graph.users(conv.input[1])) != 1:
            raise ConversionError(f"{label(conv)}: shared convolution weights")
        scale, beta, mean, var = (p.astype(np.float32) for p in params)
        eps = float(attr(bn, "epsilon", 1e-5))
        w = weight.astype(np.float32)
        if len(conv.input) > 2 and conv.input[2]:
            bias = graph.consts.get(conv.input[2])
            if bias is None:
                raise ConversionError(f"{label(conv)}: the bias must be a constant")
            b = bias.astype(np.float32)
        else:
            b = np.zeros(w.shape[0], dtype=np.float32)
        factor = scale / np.sqrt(var + eps)
        graph.consts[conv.input[1]] = w * factor.reshape(-1, 1, 1, 1)
        bias_name = f"{label(conv)}.bias"
        graph.consts[bias_name] = ((b - mean) * factor + beta).astype(np.float32)
        while len(conv.input) < 3:
            conv.input.append("")
        conv.input[2] = bias_name
        graph.redirect(bn.output[0], conv.output[0])
        removed.append(bn)
    graph.remove(removed)
    return len(removed)


def fuse_relu(graph: OnnxGraph) -> set[str]:
    """畳み込みの直後の ReLU を畳み込みに取り込む。

    Args:
        graph: グラフ (書き換える)。

    Returns:
        ReLU を取り込んだ畳み込みの出力の名前。

    """
    fused = set()
    removed = []
    for relu in graph.nodes:
        if relu.op_type != "Relu":
            continue
        conv = graph.producer.get(relu.input[0])
        if (
            conv is None
            or conv.op_type != "Conv"
            or len(graph.users(relu.input[0])) != 1
        ):
            continue
        fused.add(conv.output[0])
        graph.redirect(relu.output[0], conv.output[0])
        removed.append(relu)
    graph.remove(removed)
    return fused


def _reduce_axes(node: onnx.NodeProto, graph: OnnxGraph) -> list[int] | None:
    if len(node.input) > 1 and node.input[1]:
        axes = graph.consts.get(node.input[1])
        return None if axes is None else [int(a) for a in np.ravel(axes)]
    return attr(node, "axes")


def _other_constant(
    graph: OnnxGraph, node: onnx.NodeProto, known: str
) -> np.ndarray | None:
    """2 入力のノードの、`known` でない方の入力が定数ならその値を返す。

    Args:
        graph: グラフ。
        node: 2 入力のノード。
        known: 分かっている方の入力の名前。

    Returns:
        もう一方の入力の定数。定数でなければ None。

    """
    others = [i for i in node.input if i != known]
    if len(node.input) != 2 or len(others) != 1:
        return None
    return graph.consts.get(others[0])


def fuse_gelu(graph: OnnxGraph, probes: Probes) -> int:
    """定数と途中の値の用途が一致する erf 形式の GELU を一つにする。"""

    def scalar(array: np.ndarray | None, expected: float, rank: int) -> bool:
        return (
            array is not None
            and array.size == 1
            and array.ndim <= rank
            and array.dtype.kind == "f"
            and array.item() == array.dtype.type(expected)
        )

    removed = []
    sample = probes[min(probes)]
    for div in graph.nodes:
        if div.op_type != "Div" or len(div.input) != 2:
            continue
        x = div.input[0]
        if x not in sample or not scalar(
            graph.consts.get(div.input[1]), np.sqrt(2), sample[x].ndim
        ):
            continue
        rank = sample[x].ndim
        erf = graph.only_user(div.output[0], "Erf")
        if erf is None:
            continue
        add = graph.only_user(erf.output[0], "Add")
        if add is None or not scalar(
            _other_constant(graph, add, erf.output[0]), 1, rank
        ):
            continue
        mul = graph.only_user(add.output[0], "Mul")
        if mul is None or sorted(mul.input) != sorted([x, add.output[0]]):
            continue
        half = graph.only_user(mul.output[0], "Mul")
        if half is None or not scalar(
            _other_constant(graph, half, mul.output[0]), 0.5, rank
        ):
            continue
        div.CopyFrom(helper.make_node("Gelu", [x], [half.output[0]], name=label(div)))
        removed.extend([erf, add, mul, half])
    graph.remove(removed)
    return len(removed) // 4


def fuse_layernorm(graph: OnnxGraph, probes: Probes) -> int:
    """分解された LayerNorm を LayerNormalization にまとめる。

    `ReduceMean, Sub, Pow(2), ReduceMean, Add(eps), Sqrt, Div, Mul(gamma), Add(beta)`
    の並びで、最後の軸について正規化し、途中の値をほかで使わないものだけをまとめる。

    Args:
        graph: グラフ (書き換える)。
        probes: 幅ごとの実測値 (軸の数を知るのに使う)。

    Returns:
        まとめた数。

    """
    sample = probes[min(probes)]
    removed: list[onnx.NodeProto] = []
    fused = 0

    for mean1 in list(graph.nodes):
        if mean1.op_type != "ReduceMean":
            continue
        x = mean1.input[0]
        axes = _reduce_axes(mean1, graph)
        if axes is None or len(axes) != 1 or axes[0] not in (-1, sample[x].ndim - 1):
            continue
        sub = graph.only_user(mean1.output[0], "Sub")
        if sub is None or list(sub.input) != [x, mean1.output[0]]:
            continue
        users = graph.users(sub.output[0])
        pow_node = next((u for u in users if u.op_type == "Pow"), None)
        div = next((u for u in users if u.op_type == "Div"), None)
        if len(users) != 2 or pow_node is None or div is None:
            continue
        exponent = _other_constant(graph, pow_node, sub.output[0])
        if exponent is None or pow_node.input[0] != sub.output[0]:
            continue
        if not np.all(exponent == 2):
            continue
        mean2 = graph.only_user(pow_node.output[0], "ReduceMean")
        if mean2 is None or _reduce_axes(mean2, graph) != _reduce_axes(mean1, graph):
            continue
        if attr(mean1, "keepdims", 1) != 1 or attr(mean2, "keepdims", 1) != 1:
            continue
        add_eps = graph.only_user(mean2.output[0], "Add")
        eps = (
            None
            if add_eps is None
            else _other_constant(graph, add_eps, mean2.output[0])
        )
        if eps is None or eps.size != 1:
            continue
        sqrt = graph.only_user(add_eps.output[0], "Sqrt")
        if sqrt is None or graph.only_user(sqrt.output[0], "Div") is not div:
            continue
        if list(div.input) != [sub.output[0], sqrt.output[0]]:
            continue
        mul = graph.only_user(div.output[0], "Mul")
        gamma = None if mul is None else _other_constant(graph, mul, div.output[0])
        if gamma is None:
            continue
        add_beta = graph.only_user(mul.output[0], "Add")
        beta = (
            None
            if add_beta is None
            else _other_constant(graph, add_beta, mul.output[0])
        )
        if beta is None:
            continue
        gamma_name = next(i for i in mul.input if i != div.output[0])
        beta_name = next(i for i in add_beta.input if i != mul.output[0])
        ln = helper.make_node(
            "LayerNormalization",
            inputs=[x, gamma_name, beta_name],
            outputs=[add_beta.output[0]],
            name=f"{label(mean1)}.layer_norm",
            axis=-1,
            epsilon=float(np.ravel(eps)[0]),
        )
        graph.nodes.insert(graph.nodes.index(mean1), ln)
        removed += [mean1, sub, pow_node, mean2, add_eps, sqrt, div, mul, add_beta]
        fused += 1
        graph.reindex()
    graph.remove(removed)
    return fused


# ---- 組み立て


def _same_pad(
    size: int, kernel: int, stride: int, lower: bool
) -> tuple[int, int] | None:
    """`auto_pad=SAME_*` の 1 つの軸の埋め草 (前, 後) を ONNX Runtime の式で求める。

    出力を `ceil(size / stride)` にする量を前後に分ける。量が負になるとき (窓が
    ストライドより小さい) の後ろの埋め草は、切り捨ての出力の大きさにも値にも
    効かないので 0 にする。

    Args:
        size: 入力の大きさ。
        kernel: 窓の大きさ。
        stride: ストライド。
        lower: SAME_LOWER なら True (余りの 1 を前に置く)。

    Returns:
        (前, 後) の埋め草。前が負になる (窓がずれる) ときは None。

    """
    needed = (-(-size // stride) - 1) * stride + kernel - size
    # C++ の整数の割り算 (0 への切り捨て) で前の量を決める
    head = int((needed + 1 if lower else needed) / 2)
    if head < 0:
        return None
    return head, max(needed - head, 0)


def _sizes(width: Symbol, height: Symbol | None) -> Iterator[tuple[int, ...]]:
    """受ける入力の大きさを順に返す。

    Args:
        width: 幅の記号。
        height: 高さの記号。文字認識のモデルでは None。

    Returns:
        幅だけの組か、高さと幅の組。

    """
    if height is None:
        return ((w,) for w in width.values())
    return product(height.values(), width.values())


def _window_params(
    node: onnx.NodeProto,
    kernel: list[int],
    src: list[Dim],
    width: Symbol,
    height: Symbol | None = None,
) -> dict[str, list[int]]:
    """畳み込みとプーリングのストライドと埋め草 `[上, 左, 下, 右]` を決める。

    `auto_pad=SAME_*` は、受けるすべての幅で入力の大きさから埋め草を求め、幅に
    よらず同じことを確かめる。プーリングの `ceil_mode=1` は、受けるすべての幅で
    出力の大きさが切り捨てと変わらないときだけ受ける。

    Args:
        node: 畳み込みかプーリングのノード。
        kernel: 窓の大きさ `[高さ, 幅]`。
        src: 入力の形。
        width: 幅の記号。

    Returns:
        `{"stride": [縦, 横], "pad": [上, 左, 下, 右]}`。

    Raises:
        ConversionError: 2 次元の窓でないか、埋め草が負になるか幅によって変わるか、
            `ceil_mode=1` で出力の大きさが変わる。

    """
    name = label(node)
    stride = [int(s) for s in attr(node, "strides", [1, 1])]
    if len(kernel) != 2 or len(stride) != 2:
        raise ConversionError(f"{name}: only 2-D windows are supported")
    if min(stride) < 1 or min(kernel) < 1:
        raise ConversionError(f"{name}: strides and the kernel must be positive")
    sizes = _sizes(width, height)
    auto = attr(node, "auto_pad", "NOTSET")
    if auto in ("NOTSET", "VALID"):
        pad = [0] * 4 if auto == "VALID" else list(attr(node, "pads", [0] * 4))
        if len(pad) != 4 or min(pad) < 0:
            raise ConversionError(f"{name}: pads must be 4 non-negative values")
        for dims in sizes if attr(node, "ceil_mode", 0) else ():
            for axis in (0, 1):
                span = src[2 + axis].eval(dims) + pad[axis] + pad[axis + 2]
                if (span - kernel[axis]) % stride[axis]:
                    raise ConversionError(
                        f"{name}: ceil_mode=1 changes the output size at {dims}"
                    )
        return {"stride": stride, "pad": [int(p) for p in pad]}
    if auto not in ("SAME_UPPER", "SAME_LOWER"):
        raise ConversionError(f"{name}: auto_pad={auto!r} is not supported")
    resolved = set()
    for dims in sizes:
        h, x = (
            _same_pad(src[2 + a].eval(dims), kernel[a], stride[a], auto == "SAME_LOWER")
            for a in (0, 1)
        )
        if h is None or x is None:
            raise ConversionError(f"{name}: auto_pad={auto} gives negative padding")
        resolved.add((h[0], x[0], h[1], x[1]))
    if len(resolved) != 1:
        raise ConversionError(f"{name}: auto_pad={auto} gives padding varying with W")
    return {"stride": stride, "pad": list(resolved.pop())}


def _fit_probe_dim(observed: dict[ProbeSize, int]) -> Dim | None:
    if isinstance(next(iter(observed)), int):
        return fit_dim(observed)
    for sym in (0, 1):
        points = {size[sym]: value for size, value in observed.items()}
        if all(points[size[sym]] == value for size, value in observed.items()):
            fitted = fit_dim(points, sym)
            if fitted is not None:
                return fitted
    return None


def _dims_of(name: str, probes: Probes) -> list[Dim]:
    widths = sorted(probes)
    rank = probes[widths[0]][name].ndim
    dims = []
    for axis in range(rank):
        fitted = _fit_probe_dim({w: int(probes[w][name].shape[axis]) for w in widths})
        if fitted is None:
            raise ConversionError(
                f"the shape of {name!r} is not a linear function of W"
            )
        dims.append(fitted)
    return dims


#: ONNX の演算ごとに、データとして読む入力の位置 (None はすべて)。
DATA_INPUTS: dict[str, list[int] | None] = {
    "Conv": [0],
    "ConvTranspose": [0],
    "Resize": [0],
    "Relu": [0],
    "MaxPool": [0],
    "AveragePool": [0],
    "MatMul": None,
    "LayerNormalization": [0],
    "Softmax": [0],
    "Reshape": [0],
    "Squeeze": [0],
    "Unsqueeze": [0],
    "Transpose": [0],
    "Concat": None,
    "Slice": [0],
    "Add": None,
    "Mul": None,
    "Sigmoid": [0],
    "HardSigmoid": [0],
    "Gelu": [0],
    "GlobalAveragePool": [0],
    "ReduceMean": [0],
}


def _data_inputs(node: onnx.NodeProto) -> list[str]:
    slots = DATA_INPUTS.get(node.op_type)
    names = list(node.input)
    picked = names if slots is None else [names[i] for i in slots if i < len(names)]
    return [n for n in picked if n]


def _live_nodes(graph: OnnxGraph, shapes: dict[str, list[Dim]]) -> list[onnx.NodeProto]:
    """出力から辿れるノードを、グラフの順のまま返す。

    出力から入力へ逆向きに辿り、形の計算に畳んだ値を作るノードと、出力に届かないノードを
    落とす (形の計算にしか使わない値が消える)。

    Args:
        graph: 融合を済ませたグラフ。
        shapes: 形の計算に畳んだ値。

    Returns:
        残すノード (`graph.nodes` の順)。

    Raises:
        ConversionError: 残すノードに、扱えない演算がある。

    """
    live_values = {graph.output_name}
    live = []
    for node in reversed(graph.nodes):
        if node.output[0] in shapes or not any(o in live_values for o in node.output):
            continue
        if node.op_type not in DATA_INPUTS:
            raise ConversionError(
                f"{label(node)}: operator {node.op_type} is not supported"
            )
        live.append(node)
        live_values.update(_data_inputs(node))
    live.reverse()
    return live


@dataclass
class Imported:
    """変換したグラフと、書き換えの記録。"""

    graph: Graph
    folded: int = 0
    shape_values: int = 0
    batchnorms: int = 0
    relus: int = 0
    layernorms: int = 0
    identities: int = 0
    biases: int = 0
    gelus: int = 0


class _Builder:
    """生きているノードを順に `.mwk` の演算にし、値とテンソルに番号を付ける。

    番号は初めて現れた順に付ける。値は、グラフの入力が 0 で、あとは足したノードの
    出力の順。テンソルは、ノードの入力として初めて参照した順 (`ref`)。
    """

    def __init__(
        self,
        graph: OnnxGraph,
        probes: Probes,
        shapes: dict[str, list[Dim]],
        relus: set[str],
        dtype: str,
        width: Symbol,
        height: Symbol | None = None,
    ) -> None:
        """グラフの入力の値だけがある状態から始める。

        Args:
            graph: 融合を済ませたグラフ。
            probes: 幅ごとの実測値。
            shapes: 形の計算に畳んだ値。
            relus: ReLU を取り込んだ畳み込みの出力。
            dtype: 重みを保存する型 (f16 か f32)。
            width: 幅の記号。

        """
        self.graph = graph
        self.probes = probes
        self.shapes = shapes
        self.relus = relus
        self.dtype = dtype
        self.storage = np.float16 if dtype == "f16" else np.float32
        self.width = width
        self.height = height
        self.values: list[Value] = [
            Value(
                graph.input_name,
                [
                    Dim(const=1),
                    Dim(const=graph.channels),
                    Dim(const=graph.height) if graph.height else Dim.symbol(0),
                    Dim.symbol(0 if graph.height else 1),
                ],
            )
        ]
        self.value_id = {graph.input_name: 0}
        self.tensors: list[Tensor] = []
        self.tensor_id: dict[str, int] = {}
        self.nodes: list[Node] = []

    def ref(self, name: str) -> tuple[str, int]:
        """入力の名前を、値かテンソルの参照にする。

        定数は、初めて参照したときに保存する型にしてテンソルに足し、番号を付ける。

        Args:
            name: 値か定数の名前。

        Returns:
            `("value", 番号)` か `("tensor", 番号)`。

        Raises:
            ConversionError: 定数が浮動小数点数でないか、保存する型に収まらない。
                または、値がまだ作られていない。

        """
        if name in self.value_id:
            return ("value", self.value_id[name])
        if name in self.graph.consts:
            if name not in self.tensor_id:
                array = self.graph.consts[name]
                if array.dtype.kind != "f":
                    raise ConversionError(f"constant {name!r} is not a float tensor")
                with np.errstate(over="ignore"):
                    stored = array.astype(self.storage)
                if not np.all(np.isfinite(stored)):
                    raise ConversionError(
                        f"constant {name!r} does not fit in {self.dtype}; "
                        "use --dtype f32"
                    )
                self.tensor_id[name] = len(self.tensors)
                self.tensors.append(Tensor(name, stored))
            return ("tensor", self.tensor_id[name])
        raise ConversionError(f"value {name!r} is read before it is produced")

    def src_dims(self, node: onnx.NodeProto) -> list[Dim]:
        """ノードの最初の入力の形を返す。

        Args:
            node: ノード。

        Returns:
            最初の入力 (値または定数) の形。

        """
        name = node.input[0]
        if name in self.graph.consts:
            return [Dim(const=n) for n in self.graph.consts[name].shape]
        return self.values[self.value_id[name]].dims

    def axis_of(self, node: onnx.NodeProto, axis: int) -> int:
        """最初の入力の軸の数で軸の番号を確かめて 0 以上にする。

        Args:
            node: 軸を指定したノード。
            axis: 軸 (負なら後ろから数える)。

        Returns:
            0 以上の軸の番号。

        Raises:
            ConversionError: 軸が範囲の外。

        """
        r = len(self.src_dims(node))
        if not -r <= axis < r:
            raise ConversionError(f"{label(node)}: axis {axis} is out of range")
        return axis % r

    def add(self, node: onnx.NodeProto) -> None:
        """ノードを `.mwk` の演算にして足し、出力の値に次の番号を付ける。

        入力は、データとして読む入力 (`DATA_INPUTS`) を先に、重みや係数の定数を後に
        参照する。テンソルの番号はこの順で決まる。

        Args:
            node: 出力から辿れるノード (グラフの順に渡す)。

        Raises:
            ConversionError: 扱えない演算や属性、形がある。

        """
        graph = self.graph
        op = node.op_type
        name = label(node)
        if len([o for o in node.output if o]) != 1:
            raise ConversionError(f"{name}: only single-output operators are supported")
        params: dict[str, Any] = {}
        inputs = [self.ref(i) for i in _data_inputs(node)]
        if op == "Conv":
            weight = node.input[1]
            if weight not in graph.consts or graph.consts[weight].ndim != 4:
                raise ConversionError(f"{name}: the weight must be a rank-4 constant")
            # kernel_shape は省略でき、そのときは重みの形から決まる
            kernel = [int(k) for k in graph.consts[weight].shape[2:]]
            if list(attr(node, "kernel_shape", kernel)) != kernel:
                raise ConversionError(f"{name}: kernel_shape does not match the weight")
            if list(attr(node, "dilations", [1, 1])) != [1, 1]:
                raise ConversionError(f"{name}: dilated convolutions are not supported")
            inputs.append(self.ref(weight))
            if len(node.input) > 2 and node.input[2]:
                if node.input[2] not in graph.consts:
                    raise ConversionError(f"{name}: the bias must be a constant")
                inputs.append(self.ref(node.input[2]))
            params = {
                **_window_params(
                    node, kernel, self.src_dims(node), self.width, self.height
                ),
                "groups": int(attr(node, "group", 1)),
                "activation": "relu" if node.output[0] in self.relus else "none",
            }
            mwk_op = "conv2d"
        elif op == "ConvTranspose":
            self.add_transpose_conv(node, inputs)
            return
        elif op == "Resize":
            scales = graph.consts.get(node.input[2]) if len(node.input) >= 3 else None
            if (
                attr(node, "mode", "nearest") != "nearest"
                or attr(node, "coordinate_transformation_mode", "half_pixel")
                != "asymmetric"
                or attr(node, "nearest_mode", "round_prefer_floor") != "floor"
                or any(node.input[3:])
                or scales is None
                or scales.shape != (4,)
                or not np.all(np.isfinite(scales))
                or not np.all(scales[:2] == 1)
                or not np.all((scales[2:] >= 1) & (scales[2:] <= 65536))
                or not np.all(scales[2:] == np.floor(scales[2:]))
            ):
                raise ConversionError(
                    f"{name}: Resize needs integer nearest asymmetric/floor NCHW scales"
                )
            params = {"scale": [int(x) for x in scales[2:]]}
            mwk_op = "resize_nearest2d"
        elif op == "Relu":
            mwk_op = "relu"
        elif op in ("MaxPool", "AveragePool"):
            # storage_order は 2 つ目の出力 (位置) にしか効かないので見ない
            if list(attr(node, "dilations", [1, 1])) != [1, 1]:
                raise ConversionError(f"{name}: dilated pooling is not supported")
            kernel = [int(k) for k in attr(node, "kernel_shape", [])]
            params = {
                "kernel": kernel,
                **_window_params(
                    node, kernel, self.src_dims(node), self.width, self.height
                ),
            }
            if (
                op == "AveragePool"
                and attr(node, "count_include_pad", 0)
                and any(params["pad"])
            ):
                raise ConversionError(f"{name}: count_include_pad=1 is not supported")
            mwk_op = "max_pool2d" if op == "MaxPool" else "avg_pool2d"
        elif op in ("ReduceMean", "GlobalAveragePool"):
            if len(self.src_dims(node)) != 4:
                raise ConversionError(f"{name}: global pooling needs a rank-4 input")
            if op == "ReduceMean":
                axes = _reduce_axes(node, graph)
                if (
                    not axes
                    or sorted(a + 4 if a < 0 else a for a in axes) != [2, 3]
                    or attr(node, "keepdims", 1) != 1
                ):
                    raise ConversionError(
                        f"{name}: ReduceMean must keep spatial axes [2, 3]"
                    )
            mwk_op = "global_avg_pool2d"
        elif op == "HardSigmoid":
            params = {
                "alpha": float(attr(node, "alpha", 0.2)),
                "beta": float(attr(node, "beta", 0.5)),
            }
            if not all(np.isfinite(v) for v in params.values()):
                raise ConversionError(
                    f"{name}: HardSigmoid needs finite alpha and beta"
                )
            mwk_op = "hard_sigmoid"
        elif op == "Gelu":
            if attr(node, "approximate", "none") != "none":
                raise ConversionError(f"{name}: only the erf form of Gelu is supported")
            mwk_op = "gelu"
        elif op == "MatMul":
            mwk_op = "matmul"
        elif op == "LayerNormalization":
            for slot in (1, 2):
                if len(node.input) <= slot or node.input[slot] not in graph.consts:
                    raise ConversionError(f"{name}: scale and bias must be constants")
                inputs.append(self.ref(node.input[slot]))
            params = {
                "axis": self.axis_of(node, int(attr(node, "axis", -1))),
                "epsilon": float(np.float32(attr(node, "epsilon", 1e-5))),
            }
            mwk_op = "layer_norm"
        elif op == "Softmax":
            axis = self.axis_of(
                node, int(attr(node, "axis", 1 if graph.opset < 13 else -1))
            )
            # opset 12 までの Softmax は axis 以降を平らにして正規化するので、
            # 最後の軸に限る
            if graph.opset < 13 and axis != len(self.src_dims(node)) - 1:
                raise ConversionError(
                    f"{name}: Softmax before opset 13 must use the last axis"
                )
            params = {"axis": axis}
            mwk_op = "softmax"
        elif op in ("Reshape", "Squeeze", "Unsqueeze"):
            for extra in node.input[1:]:
                if extra and extra not in graph.consts and extra not in self.shapes:
                    raise ConversionError(
                        f"{name}: the target shape depends on the data"
                    )
            mwk_op = "reshape"
        elif op == "Transpose":
            r = len(self.src_dims(node))
            perm = attr(node, "perm", list(range(r - 1, -1, -1)))
            params = {"perm": [int(p) for p in perm]}
            mwk_op = "transpose"
        elif op == "Concat":
            params = {"axis": self.axis_of(node, int(attr(node, "axis")))}
            mwk_op = "concat"
        elif op == "Slice":
            params = self.slice_params(node)
            mwk_op = "slice"
        elif op in ("Add", "Mul", "Sigmoid"):
            mwk_op = op.lower()
        else:
            # DATA_INPUTS にあってここで扱わない演算 (表と変換のずれ) を通さない
            raise ConversionError(f"{name}: operator {op} is not supported")
        out = node.output[0]
        self.value_id[out] = len(self.values)
        self.values.append(Value(out, _dims_of(out, self.probes)))
        self.nodes.append(Node(name, mwk_op, inputs, self.value_id[out], params))

    def add_transpose_conv(
        self, node: onnx.NodeProto, inputs: list[tuple[str, int]]
    ) -> None:
        """重ならない 2×2 の転置畳み込みを、1×1 の畳み込みと並べ替えにする。"""
        weight = self.graph.consts.get(node.input[1])
        if (
            weight is None
            or weight.ndim != 4
            or weight.shape[2:] != (2, 2)
            or len(node.input) != 2
            or list(attr(node, "strides", [1, 1])) != [2, 2]
            or list(attr(node, "kernel_shape", [2, 2])) != [2, 2]
            or any(attr(node, "pads", [0] * 4))
            or any(attr(node, "output_padding", [0, 0]))
            or attr(node, "output_shape") is not None
            or attr(node, "group", 1) != 1
            or list(attr(node, "dilations", [1, 1])) != [1, 1]
            or attr(node, "auto_pad", "NOTSET") not in ("NOTSET", "VALID")
        ):
            raise ConversionError(
                f"{label(node)}: expected a non-overlapping 2x2 stride-2 ConvTranspose"
            )
        cin, cout = weight.shape[:2]
        arranged = weight.transpose(1, 2, 3, 0).reshape(4 * cout, cin, 1, 1)
        with np.errstate(over="ignore"):
            weights = arranged.astype(self.storage)
        if not np.all(np.isfinite(weights)):
            raise ConversionError(
                f"{label(node)}: transposed weights do not fit {self.dtype}"
            )
        inputs.append(("tensor", len(self.tensors)))
        self.tensors.append(Tensor(node.input[1], weights))
        n, _, h, w = self.src_dims(node)
        c, two = Dim(const=cout), Dim(const=2)
        name = label(node)
        out = node.output[0]

        def emit(
            op: str, dims: list[Dim], params: dict, *, final: bool = False
        ) -> None:
            key = out if final else f"{out}/{op}"
            idx = len(self.values)
            self.values.append(Value(key, dims))
            self.nodes.append(
                Node(name if final else key, op, list(inputs), idx, params)
            )
            inputs[:] = [("value", idx)]
            if final:
                self.value_id[out] = idx

        emit(
            "conv2d",
            [n, Dim(const=4 * cout), h, w],
            {"stride": [1, 1], "pad": [0, 0, 0, 0], "groups": 1, "activation": "none"},
        )
        emit("reshape", [n, c, two, two, h, w], {})
        emit("transpose", [n, c, h, two, w, two], {"perm": [0, 1, 4, 2, 5, 3]})
        emit("reshape", _dims_of(out, self.probes), {}, final=True)

    def slice_params(self, node: onnx.NodeProto) -> dict[str, Any]:
        """Slice を 1 つの軸の `[start, end)` と step にする。

        端は幅ごとに正規化してから、次元の式に当てはめる。式は、受けるすべての大きさで
        実際の端と比べる。

        Args:
            node: Slice のノード。

        Returns:
            slice の params。

        Raises:
            ConversionError: 対応しない形の Slice。

        """
        graph = self.graph
        name = label(node)
        if graph.opset < 10:
            raise ConversionError(f"{name}: Slice before opset 10 is not supported")

        def bound(slot: int, what: str) -> list[Dim]:
            # 定数か、形から決まる値 (幅の式)
            src = node.input[slot]
            if src in self.shapes:
                return self.shapes[src]
            if src in graph.consts:
                return [Dim(const=int(v)) for v in np.ravel(graph.consts[src])]
            raise ConversionError(f"{name}: the slice {what} depend on the data")

        def fixed(slot: int, what: str) -> list[int] | None:
            # 省略できる入力。`.mwk` の slice は軸と step を定数で持つので、どの幅でも
            # 同じ値になるものだけを受ける (定数か、形から決まって幅で変わらない値)
            if len(node.input) <= slot or not node.input[slot]:
                return None
            dims = bound(slot, what)
            if not all(d.is_const() for d in dims):
                raise ConversionError(f"{name}: the slice {what} depend on W")
            return [d.eval([]) for d in dims]

        starts, ends = bound(1, "bounds"), bound(2, "bounds")
        axes = fixed(3, "axes")
        if axes is None:
            axes = list(range(len(starts)))
        steps = fixed(4, "steps")
        if steps is None:
            steps = [1] * len(starts)
        if not (len(axes) == len(starts) == len(ends) == len(steps) == 1):
            raise ConversionError(f"{name}: only single-axis slices are supported")
        if steps[0] < 1:
            raise ConversionError(f"{name}: only positive steps are supported")
        axis = self.axis_of(node, axes[0])
        length = self.src_dims(node)[axis]

        def clamped(dims: list[int]) -> tuple[int, int]:
            # 負の端は後ろから数え、軸の外にはみ出す端は切り詰める
            n = length.eval(dims)
            s, e = starts[0].eval(dims), ends[0].eval(dims)
            s = min(max(s + n if s < 0 else s, 0), n)
            e = min(max(e + n if e < 0 else e, 0), n)
            return s, max(e, s)

        begin, stop = {}, {}
        for w in sorted(self.probes):
            begin[w], stop[w] = clamped(list(w) if isinstance(w, tuple) else [w])
        start_dim, end_dim = _fit_probe_dim(begin), _fit_probe_dim(stop)
        if start_dim is None or end_dim is None:
            raise ConversionError(f"{name}: the slice bounds are not linear in W")
        # 定数の端は、軸がそれより長くなる大きさで初めて効く。測った大きさだけでは、`min(400, W)`
        # が `W` に見える
        for size in _sizes(self.width, self.height):
            dims = list(size)
            if clamped(dims) != (start_dim.eval(dims), end_dim.eval(dims)):
                raise ConversionError(
                    f"{name}: the slice bounds are not linear at {size}"
                )
        return {
            "axis": axis,
            "start": start_dim.to_json(),
            "end": end_dim.to_json(),
            "step": steps[0],
        }


def build(
    graph: OnnxGraph,
    probes: Probes,
    shapes: dict[str, list[Dim]],
    relus: set[str],
    dtype: str,
    width: Symbol,
    height: Symbol | None = None,
) -> Graph:
    """書き換えたグラフを `.mwk` のグラフにする。

    Args:
        graph: 融合を済ませたグラフ。
        probes: 幅ごとの実測値。
        shapes: 形の計算に畳んだ値。
        relus: ReLU を取り込んだ畳み込みの出力。
        dtype: 重みを保存する型 (f16 か f32)。
        width: 幅の記号。

    Returns:
        `.mwk` のグラフ。

    Raises:
        ConversionError: 扱えない演算や属性、形がある。

    """
    live = _live_nodes(graph, shapes)
    builder = _Builder(graph, probes, shapes, relus, dtype, width, height)
    for node in live:
        builder.add(node)
    # 番号 0 はグラフの入力 (入力をそのまま出力にするグラフも通さない)
    output = builder.value_id.get(graph.output_name, 0)
    if output == 0:
        raise ConversionError("the graph output is not produced by an operator")
    return Graph(
        symbols=[height, width] if height is not None else [width],
        values=builder.values,
        tensors=builder.tensors,
        nodes=builder.nodes,
        input=0,
        output=output,
    )


def import_onnx(
    graph: OnnxGraph,
    probes: Probes,
    dtype: str,
    width: Symbol,
    height: Symbol | None = None,
) -> Imported:
    """ONNX のグラフを書き換えて `.mwk` のグラフにする。

    Args:
        graph: 読み込んだグラフ (書き換える)。
        probes: 幅ごとの実測値。
        dtype: 重みを保存する型。
        width: 幅の記号。

    Returns:
        変換したグラフと書き換えの記録。

    """
    identities = remove_identities(graph)
    folded = fold_constants(graph, probes)
    shapes = shape_values(graph, probes)
    biases = fuse_conv_bias(graph)
    batchnorms = fuse_batchnorm(graph)
    relus = fuse_relu(graph)
    layernorms = fuse_layernorm(graph, probes)
    gelus = fuse_gelu(graph, probes)
    out = build(graph, probes, shapes, relus, dtype, width, height)
    return Imported(
        out,
        folded,
        len(shapes),
        batchnorms,
        len(relus),
        layernorms,
        identities,
        biases,
        gelus,
    )
