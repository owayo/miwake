"""定数をデータとして読む Concat と Slice の変換。"""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

import tiny
from miwake_model_convert import golden, ortexec
from miwake_model_convert.convert import convert
from miwake_model_convert.onnx_import import ConversionError


def _model(op: str, source: str, length: int) -> onnx.ModelProto:
    nodes = [
        helper.make_node("Squeeze", ["x"], ["squeezed"], axes=[1]),
        helper.make_node("Transpose", ["squeezed"], ["seq"], perm=[0, 2, 1]),
    ]
    data = np.random.default_rng(7).standard_normal((1, length, tiny.CLASSES))
    const = numpy_helper.from_array(data.astype(np.float32), "k")
    inits = []
    if source == "initializer":
        inits.append(const)
    else:
        nodes.append(helper.make_node("Constant", [], ["k"], value=const))
    if op == "slice":
        for name, value in [("index", 1), ("start", 0), ("axis", -2)]:
            inits.append(numpy_helper.from_array(np.array([value], np.int64), name))
        nodes.extend(
            [
                helper.make_node("Shape", ["seq"], ["shape"]),
                helper.make_node("Gather", ["shape", "index"], ["end"]),
                helper.make_node("Slice", ["k", "start", "end", "axis"], ["pos"]),
                helper.make_node("Add", ["seq", "pos"], ["logits"]),
            ]
        )
    else:
        inputs = ["k", "seq"] if op == "prefix" else ["seq", "k"]
        nodes.append(helper.make_node("Concat", inputs, ["logits"], axis=-2))
    nodes.append(helper.make_node("Softmax", ["logits"], ["y"], axis=2))
    image = helper.make_tensor_value_info(
        "x", TensorProto.FLOAT, [1, 1, tiny.CLASSES, "W"]
    )
    probs = helper.make_tensor_value_info(
        "y", TensorProto.FLOAT, [1, "T", tiny.CLASSES]
    )
    graph = helper.make_graph(nodes, op, [image], [probs], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 8
    return model


@pytest.mark.parametrize("op", ["prefix", "suffix", "slice"])
@pytest.mark.parametrize("source", ["initializer", "Constant"])
def test_constant_input_matches_onnx(
    tmp_path: Path, tiny_files: tuple[Path, Path], op: str, source: str
) -> None:
    """定数のトークンを前後につなぐ場合と、位置の埋め込みを切って足す場合を比べる。"""
    model = _model(op, source, 2048 if op == "slice" else 1)
    path = tmp_path / "constant.onnx"
    onnx.save(model, path)
    options = tiny.options(dtype="f32", max_width=2048)
    result = convert(path, tiny_files[1], options)
    original = ortexec.session(model, "original")
    for width in (8, 400, 1000, 2048):
        x = golden.input_for(result.graph, 17, width)
        converted = ortexec.session_for(result.graph, width, "converted")
        np.testing.assert_array_equal(
            ortexec.run(converted, x, "converted"), ortexec.run(original, x, "original")
        )


def test_constant_slice_checks_unprobed_widths(
    tmp_path: Path, tiny_files: tuple[Path, Path]
) -> None:
    """測る幅では足りる定数でも、ほかの幅で端が切り詰められるなら拒む。"""
    path = tmp_path / "short.onnx"
    onnx.save(_model("slice", "initializer", 400), path)
    options = tiny.options(dtype="f32", max_width=2048)
    with pytest.raises(
        ConversionError, match=r"slice bounds are not linear at \(408,\)"
    ):
        convert(path, tiny_files[1], options)
