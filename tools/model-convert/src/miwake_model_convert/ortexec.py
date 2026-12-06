"""`.mwk` のグラフを ONNX Runtime で動かす。

記号の値 (幅) ごとに、すべての形を定数にした ONNX のグラフを組み立てる。
重みは `.mwk` に保存した値 (float16 なら float32 に広げた値) をそのまま使うので、
Rust の実行系と同じ重みで比べられる。グラフの最適化は切り、演算を書いたとおりに
実行させる。
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from miwake_model_convert.graph import Dim, Graph

#: 組み立てる ONNX の opset (LayerNormalization に 17 が要る)。
OPSET = 17


def _const(name: str, values: list[int]) -> TensorProto:
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name)


def to_onnx(graph: Graph, symbols: list[int]) -> onnx.ModelProto:
    """記号の値を決めて、グラフを ONNX のモデルにする。

    Args:
        graph: `.mwk` のグラフ。
        symbols: 記号の値。

    Returns:
        ONNX のモデル (入力 `x`、出力 `y`)。

    Raises:
        ValueError: 知らない演算がある。

    """
    shapes = graph.shapes(symbols)
    inits: list[TensorProto] = []
    nodes: list[onnx.NodeProto] = []

    def vname(v: int) -> str:
        if v == graph.input:
            return "x"
        if v == graph.output:
            return "y"
        return f"v{v}"

    used: set[int] = set()

    def ref(r: tuple[str, int]) -> str:
        kind, idx = r
        if kind == "value":
            return vname(idx)
        if idx not in used:
            used.add(idx)
            array = graph.tensors[idx].array.astype(np.float32)
            inits.append(numpy_helper.from_array(array, f"t{idx}"))
        return f"t{idx}"

    for i, node in enumerate(graph.nodes):
        p = node.params
        op = node.op
        # LayerNorm の係数は下で形をそろえた写しを作るので、ここでは参照しない
        refs = node.inputs[:1] if op == "layer_norm" else node.inputs
        ins = [ref(r) for r in refs]
        out = vname(node.output)
        if op == "conv2d":
            w = graph.tensors[node.inputs[1][1]].array.shape
            relu = p["activation"] == "relu"
            conv_out = f"c{i}" if relu else out
            nodes.append(
                helper.make_node(
                    "Conv",
                    ins,
                    [conv_out],
                    kernel_shape=[int(w[2]), int(w[3])],
                    strides=p["stride"],
                    pads=p["pad"],
                    group=p["groups"],
                )
            )
            if relu:
                nodes.append(helper.make_node("Relu", [conv_out], [out]))
        elif op in ("max_pool2d", "avg_pool2d"):
            kwargs = {"count_include_pad": 0} if op == "avg_pool2d" else {}
            nodes.append(
                helper.make_node(
                    "MaxPool" if op == "max_pool2d" else "AveragePool",
                    ins,
                    [out],
                    kernel_shape=p["kernel"],
                    strides=p["stride"],
                    pads=p["pad"],
                    **kwargs,
                )
            )
        elif op == "matmul":
            nodes.append(helper.make_node("MatMul", ins, [out]))
        elif op == "layer_norm":
            # 係数は、正規化する軸の形にそろえた写しを使う
            axes = graph.input_shape(node.inputs[0], shapes)[p["axis"] :]
            coeffs = []
            for slot in (1, 2):
                name = f"ln{i}_{slot}"
                array = graph.tensors[node.inputs[slot][1]].array.astype(np.float32)
                inits.append(numpy_helper.from_array(array.reshape(axes), name))
                coeffs.append(name)
            nodes.append(
                helper.make_node(
                    "LayerNormalization",
                    [*ins, *coeffs],
                    [out],
                    axis=p["axis"],
                    epsilon=float(np.float32(p["epsilon"])),
                )
            )
        elif op == "softmax":
            nodes.append(helper.make_node("Softmax", ins, [out], axis=p["axis"]))
        elif op == "reshape":
            inits.append(_const(f"s{i}", shapes[node.output]))
            nodes.append(helper.make_node("Reshape", [ins[0], f"s{i}"], [out]))
        elif op == "transpose":
            nodes.append(helper.make_node("Transpose", ins, [out], perm=p["perm"]))
        elif op == "concat":
            nodes.append(helper.make_node("Concat", ins, [out], axis=p["axis"]))
        elif op == "slice":
            start = Dim.from_json(p["start"]).eval(symbols)
            end = Dim.from_json(p["end"]).eval(symbols)
            names = [f"s{i}_{k}" for k in ("starts", "ends", "axes", "steps")]
            for name, v in zip(names, (start, end, p["axis"], p["step"]), strict=True):
                inits.append(_const(name, [v]))
            nodes.append(helper.make_node("Slice", [ins[0], *names], [out]))
        elif op in ("add", "mul", "sigmoid"):
            onnx_op = {"add": "Add", "mul": "Mul", "sigmoid": "Sigmoid"}[op]
            nodes.append(helper.make_node(onnx_op, ins, [out]))
        else:
            raise ValueError(f"unknown operator {op!r}")

    g = helper.make_graph(
        nodes,
        "mwk",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shapes[graph.input])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shapes[graph.output])],
        inits,
    )
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8
    return model


def session(model: onnx.ModelProto | bytes) -> ort.InferenceSession:
    """最適化を切った 1 スレッドのセッションを作る。

    Args:
        model: ONNX のモデルかそのバイト列。

    Returns:
        セッション。

    """
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    data = model if isinstance(model, bytes) else model.SerializeToString()
    return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])


def session_for(graph: Graph, width: int) -> ort.InferenceSession:
    """幅を決めた `.mwk` のグラフのセッションを作る。

    Args:
        graph: `.mwk` のグラフ。
        width: 幅 (記号の値)。

    Returns:
        セッション。

    """
    return session(to_onnx(graph, [width]))


def run(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """1 入力 1 出力のモデルを実行する。

    Args:
        sess: セッション。
        x: 入力。

    Returns:
        出力。

    """
    name = sess.get_inputs()[0].name
    return np.asarray(sess.run(None, {name: x})[0])
