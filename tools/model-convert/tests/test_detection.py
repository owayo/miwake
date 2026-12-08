"""縦横を入れ替えたページで DB 検出器の変換と検証を試す。"""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from miwake_model_convert import mwk, schema
from miwake_model_convert.cli import main
from miwake_model_convert.detection import convert_detection
from miwake_model_convert.onnx_import import ConversionError


def db_model(mode="nearest"):
    weights = np.arange(12, dtype=np.float32).reshape(3, 1, 2, 2) / 12
    graph = helper.make_graph(
        [
            helper.make_node(
                "AveragePool", ["x"], ["quarters"], kernel_shape=[4, 4], strides=[4, 4]
            ),
            helper.make_node(
                "ConvTranspose", ["quarters", "w"], ["halves"], strides=[2, 2]
            ),
            helper.make_node(
                "Resize",
                ["halves", "", "s"],
                ["full"],
                mode=mode,
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            ),
            helper.make_node("Relu", ["full"], ["positive"]),
            helper.make_node("Sigmoid", ["positive"], ["y"]),
        ],
        "db",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, "H", "W"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, "H", "W"])],
        [
            numpy_helper.from_array(weights, "w"),
            numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "s"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    return model


def test_detection_round_trip(tmp_path):
    source = tmp_path / "db.onnx"
    output = tmp_path / "db.mwk"
    onnx.save(db_model(), source)
    assert (
        main(["convert-detection", str(source), "-o", str(output), "--license", "MIT"])
        == 0
    )
    assert main(["verify", str(output), "--onnx", str(source)]) == 0
    assert main(["inspect", str(output)]) == 0
    blob = mwk.unpack(output.read_bytes())
    assert set(blob.meta["required_features"]) == {
        "ocr.detection.db",
        "relu",
        "resize_nearest2d",
    }
    records = blob.meta["golden"]["records"]
    assert [r["symbols"] for r in records] == [[64, 96], [96, 64]]
    assert all(len(r["probabilities"]) == 6144 for r in records)
    records[0]["output_shape"][-2:] = [96, 64]
    with pytest.raises(mwk.FormatError, match="shape or length"):
        schema.read_model(blob)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_transposed_weights_must_fit_storage(tmp_path):
    model = db_model()
    weight = model.graph.initializer[0]
    values = numpy_helper.to_array(weight).copy()
    values.flat[0] = 1.0e6
    weight.CopyFrom(numpy_helper.from_array(values, weight.name))
    source = tmp_path / "db.onnx"
    onnx.save(model, source)
    with pytest.raises(ConversionError, match="transposed weights do not fit f16"):
        convert_detection(source, dtype="f16", license="MIT")


def test_bilinear_resize_is_not_converted_to_nearest(tmp_path):
    source = tmp_path / "linear.onnx"
    onnx.save(db_model("linear"), source)
    with pytest.raises(ConversionError, match="Resize needs integer nearest"):
        convert_detection(source, dtype="f32", license="MIT")
