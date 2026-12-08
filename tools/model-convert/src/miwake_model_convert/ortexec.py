"""`.mwk` のグラフを ONNX Runtime で動かす。

記号の値 (幅) ごとに、すべての形を定数にした ONNX のグラフを組み立てる。
重みは `.mwk` に保存した値 (float16 なら float32 に広げた値) をそのまま使うので、
Rust の実行系と同じ重みで比べられる。グラフの最適化は切り、演算を書いたとおりに
実行させる。

ONNX Runtime がモデルを受け付けないときと、実行に失敗したときは、`OnnxRuntimeError`
にする。文には、どのモデル (ファイルの名前など) の何が失敗したかと、ONNX Runtime の
文の先頭の行を入れる。
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.capi import onnxruntime_pybind11_state as ort_state

from miwake_model_convert.errors import OnnxRuntimeError, first_line
from miwake_model_convert.graph import Dim, Graph

#: 組み立てる ONNX の opset (Gelu に 20 が要る)。
OPSET = 20

#: ONNX Runtime がモデルか入力を受け付けないときの例外。失敗の状態ごとに型があり、
#: 共通の基底は Exception しかない (onnxruntime 1.32.0)。ここに無い状態
#: (NoModel・ModelLoaded・EPFail など) は呼び方か実行環境の誤りなので、捕まえない。
#: UnicodeDecodeError は、ONNX Runtime の文に UTF-8 でないバイトがある (モデルの中の
#: 名前から来る) ときに、文を str にできずに上がる。
REJECTIONS: tuple[type[Exception], ...] = (
    ort_state.Fail,
    ort_state.InvalidArgument,
    ort_state.InvalidGraph,
    ort_state.InvalidProtobuf,
    ort_state.NotImplemented,
    ort_state.RuntimeException,
    UnicodeDecodeError,
)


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
        elif op == "gelu":
            nodes.append(helper.make_node("Gelu", ins, [out], approximate="none"))
        elif op == "resize_nearest2d":
            scale_name = f"scale{i}"
            scales = np.array([1, 1, *p["scale"]], dtype=np.float32)
            inits.append(numpy_helper.from_array(scales, scale_name))
            nodes.append(
                helper.make_node(
                    "Resize",
                    [ins[0], "", scale_name],
                    [out],
                    mode="nearest",
                    coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor",
                )
            )
        elif op == "relu":
            nodes.append(helper.make_node("Relu", ins, [out]))
        elif op == "hard_sigmoid":
            nodes.append(
                helper.make_node(
                    "HardSigmoid",
                    ins,
                    [out],
                    alpha=float(p["alpha"]),
                    beta=float(p["beta"]),
                )
            )
        elif op == "global_avg_pool2d":
            nodes.append(helper.make_node("GlobalAveragePool", ins, [out]))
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


def session(model: onnx.ModelProto | bytes, name: str) -> ort.InferenceSession:
    """最適化を切った 1 スレッドのセッションを作る。

    Args:
        model: ONNX のモデルかそのバイト列。
        name: 誤りの文でモデルを指す名前 (ファイルの名前など)。

    Returns:
        セッション。

    Raises:
        OnnxRuntimeError: ONNX Runtime がモデルを受け付けない。

    """
    opts = ort.SessionOptions()
    # 失敗は例外の文で報告するので、同じ内容を ONNX Runtime の記録 (ERROR) として
    # 標準エラーに書かせない
    opts.log_severity_level = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    data = model if isinstance(model, bytes) else model.SerializeToString()
    try:
        return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    except REJECTIONS as e:
        raise OnnxRuntimeError(
            f"ONNX Runtime rejected {name}: {first_line(e)}"
        ) from None


def session_for(graph: Graph, width: int, name: str) -> ort.InferenceSession:
    """幅を決めた `.mwk` のグラフのセッションを作る。

    ONNX Runtime がグラフを受け付けなければ `OnnxRuntimeError` になる。

    Args:
        graph: `.mwk` のグラフ。
        width: 幅 (記号の値)。
        name: 誤りの文でグラフを指す名前。

    Returns:
        セッション。

    """
    return session(to_onnx(graph, [width]), f"{name} at width {width}")


def run_all(sess: ort.InferenceSession, x: np.ndarray, name: str) -> list[np.ndarray]:
    """1 入力のモデルを実行し、すべての出力を返す。

    Args:
        sess: セッション。
        x: 入力。
        name: 誤りの文で、何を実行したかを指す名前 (モデルの名前と幅など)。

    Returns:
        出力 (セッションの出力の順)。

    Raises:
        OnnxRuntimeError: ONNX Runtime が実行に失敗した。

    """
    feed = {sess.get_inputs()[0].name: x}
    try:
        values = sess.run(None, feed)
    except REJECTIONS as e:
        raise OnnxRuntimeError(
            f"ONNX Runtime failed to run {name}: {first_line(e)}"
        ) from None
    return [np.asarray(v) for v in values]


def run(sess: ort.InferenceSession, x: np.ndarray, name: str) -> np.ndarray:
    """1 入力 1 出力のモデルを実行する。

    ONNX Runtime が実行に失敗すれば `OnnxRuntimeError` になる。

    Args:
        sess: セッション。
        x: 入力。
        name: 誤りの文で、何を実行したかを指す名前 (モデルの名前と幅など)。

    Returns:
        出力。

    """
    return run_all(sess, x, name)[0]
