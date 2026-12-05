"""試験用の小さな文字認識モデル (ONNX) と文字表を作る。

本物のモデル (PaddleOCR の認識モデル) と同じ書き方の部分を一通り含む。

- 重みは initializer と Constant ノードの両方に置く
- Conv の直後の BatchNormalization と ReLU、depthwise の畳み込み
- `auto_pad=SAME_UPPER` の畳み込みと MaxPool (ceil_mode=1)、`[1, 3]` の畳み込み
- AveragePool (count_include_pad=0)、swish (`x * sigmoid(x)`)
- Squeeze・Transpose・Concat・Slice、分解された LayerNorm
- `Shape -> Slice -> Concat -> Reshape` で形を作る注意機構、最後の軸の Softmax
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from miwake_model_convert.convert import Options

#: 入力の高さ。
HEIGHT = 8
#: 文字表の行 (旗の絵文字は 2 文字で 1 クラス)。
CHARSET_LINES = ["a", "あ", "\U0001f1ef\U0001f1f5"]
#: クラスの数 (blank + 行 + 末尾の空白)。
CLASSES = 1 + len(CHARSET_LINES) + 1


class _Builder:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self.count = 0

    def name(self, prefix: str) -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def const(self, array: np.ndarray, as_node: bool = False) -> str:
        name = self.name("c")
        tensor = numpy_helper.from_array(np.asarray(array), name)
        if as_node:
            self.nodes.append(helper.make_node("Constant", [], [name], value=tensor))
        else:
            self.inits.append(tensor)
        return name

    def weight(self, *shape: int, scale: float = 0.5) -> str:
        w = (self.rng.standard_normal(shape) * scale).astype(np.float32)
        return self.const(w, as_node=self.count % 2 == 0)

    def node(self, op: str, inputs: list[str], **attrs: object) -> str:
        out = self.name("t")
        name = f"{op}.{self.count}"
        self.nodes.append(helper.make_node(op, inputs, [out], name=name, **attrs))
        return out

    def bn(self, x: str, c: int) -> str:
        rng = self.rng
        params = [
            (1.0 + 0.1 * rng.standard_normal(c)).astype(np.float32),
            (0.1 * rng.standard_normal(c)).astype(np.float32),
            (0.1 * rng.standard_normal(c)).astype(np.float32),
            (0.5 + rng.random(c)).astype(np.float32),
        ]
        return self.node(
            "BatchNormalization", [x, *map(self.const, params)], epsilon=1e-5
        )

    def ints(self, values: list[int]) -> str:
        return self.const(np.asarray(values, dtype=np.int64))

    def slice0(self, x: str, start: int) -> str:
        sl = self.node(
            "Slice", [x, self.ints([start]), self.ints([start + 1]), self.ints([0])]
        )
        return self.node("Squeeze", [sl], axes=[0])

    def layer_norm(self, x: str, c: int) -> str:
        mean = self.node("ReduceMean", [x], axes=[-1], keepdims=1)
        d = self.node("Sub", [x, mean])
        sq = self.node("Pow", [d, self.const(np.float32(2.0))])
        var = self.node("ReduceMean", [sq], axes=[-1], keepdims=1)
        std = self.node("Sqrt", [self.node("Add", [var, self.const(np.float32(1e-6))])])
        norm = self.node("Div", [d, std])
        gamma = (1.0 + 0.1 * self.rng.standard_normal(c)).astype(np.float32)
        beta = (0.1 * self.rng.standard_normal(c)).astype(np.float32)
        scaled = self.node("Mul", [norm, self.const(gamma)])
        return self.node("Add", [scaled, self.const(beta)])


def build(seed: int = 7) -> onnx.ModelProto:
    """モデルを作る。

    入力は `x` `[N, 3, 8, W]`、出力は `[N, W / 2, CLASSES]` の確率。

    Args:
        seed: 重みの乱数の種。

    Returns:
        ONNX のモデル (opset 11)。

    """
    b = _Builder(seed)
    a = b.node(
        "Relu",
        [b.bn(b.node("Conv", ["x", b.weight(8, 3, 3, 3)], pads=[1, 1, 1, 1]), 8)],
    )
    dw = b.node(
        "Conv",
        [a, b.weight(8, 1, 3, 3)],
        group=8,
        strides=[2, 1],
        pads=[1, 1, 1, 1],
    )
    dw = b.bn(dw, 8)
    c = b.node("Conv", [dw, b.weight(8, 8, 2, 2)], auto_pad="SAME_UPPER")
    c = b.node("Relu", [b.bn(c, 8)])
    d = b.node(
        "MaxPool",
        [c],
        kernel_shape=[2, 2],
        strides=[1, 1],
        auto_pad="SAME_UPPER",
        ceil_mode=1,
    )
    e = b.node("Concat", [d, dw], axis=1)
    bias = (0.1 * b.rng.standard_normal(16)).astype(np.float32)
    f = b.node("Conv", [e, b.weight(16, 16, 1, 3), b.const(bias)], pads=[0, 1, 0, 1])
    g = b.node(
        "AveragePool", [f], kernel_shape=[2, 2], strides=[2, 2], count_include_pad=0
    )
    h = b.node("Mul", [g, b.node("Sigmoid", [g])])
    i = b.bn(b.node("Conv", [h, b.weight(12, 16, 1, 1)]), 12)
    j = b.node("AveragePool", [i], kernel_shape=[2, 1], strides=[2, 1])
    k = b.node("Squeeze", [j], axes=[2])
    seq = b.layer_norm(b.node("Transpose", [k], perm=[0, 2, 1]), 12)

    # 注意機構 (頭 2 つ、頭の次元 6)。形は入力の形から作る
    qkv = b.node("MatMul", [seq, b.weight(12, 36)])
    qkv = b.node("Add", [qkv, b.const((0.1 * b.rng.standard_normal(36)).astype("f4"))])
    shape = b.node("Shape", [seq])
    nt = b.node("Slice", [shape, b.ints([0]), b.ints([2]), b.ints([0])])
    target = b.node("Concat", [nt, b.ints([3, 2, 6])], axis=0)
    heads = b.node(
        "Transpose", [b.node("Reshape", [qkv, target])], perm=[2, 0, 3, 1, 4]
    )
    q, kk, v = (b.slice0(heads, s) for s in range(3))
    kt = b.node("Transpose", [kk], perm=[0, 1, 3, 2])
    scores = b.node("Mul", [b.node("MatMul", [q, kt]), b.const(np.float32(6**-0.5))])
    att = b.node("Softmax", [scores], axis=3)
    o = b.node("Transpose", [b.node("MatMul", [att, v])], perm=[0, 2, 1, 3])
    o = b.node("Reshape", [o, b.ints([0, -1, 12])])
    y = b.node("Add", [seq, o])

    logits = b.node("MatMul", [y, b.weight(12, CLASSES, scale=2.0)])
    logits = b.node("Add", [logits, b.const(np.zeros(CLASSES, dtype=np.float32))])
    b.nodes.append(helper.make_node("Softmax", [logits], ["y"], name="out", axis=2))

    graph = helper.make_graph(
        b.nodes,
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, HEIGHT, "W"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", "T", CLASSES])],
        b.inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 6
    onnx.checker.check_model(model)
    return model


def write(directory: Path, seed: int = 7) -> tuple[Path, Path]:
    """モデルと文字表をファイルに書く。

    Args:
        directory: 書く場所。
        seed: 重みの乱数の種。

    Returns:
        (ONNX のファイル, 文字表のファイル)。

    """
    model_path = directory / "tiny.onnx"
    onnx.save(build(seed), str(model_path))
    charset_path = directory / "tiny.txt"
    charset_path.write_bytes(("\n".join(CHARSET_LINES) + "\n").encode("utf-8"))
    return model_path, charset_path


def options(**changes: Any) -> Options:
    """このモデルの変換のオプションを返す。

    幅は 8 から 64 までの 8 の倍数で、ONNX Runtime はそのすべての幅で動かす。

    Args:
        **changes: 既定の値から変える項目。

    Returns:
        変換のオプション。

    """
    base = Options(
        min_width=8,
        max_width=64,
        width_multiple=8,
        probe_widths=list(range(8, 65, 8)),
        golden_widths=[8, 32, 64],
        license="MIT OR Apache-2.0",
    )
    return dataclasses.replace(base, **changes)
