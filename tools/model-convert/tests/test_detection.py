"""縦横を入れ替えたページで DB 検出器の変換と検証を試す。

Rust の試験が読む検出モデル (crates/miwake-nn/tests/data/tiny-det.mwk) は、ここの小さなモデルを
f16 にしたもの。変換器かモデルを変えたら、`MIWAKE_UPDATE_FIXTURE=1` を付けてこの試験を実行し、
作り直す。
"""

import os
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from miwake_model_convert import mwk, schema
from miwake_model_convert.cli import main
from miwake_model_convert.detection import convert_detection
from miwake_model_convert.onnx_import import ConversionError

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "crates"
    / "miwake-nn"
    / "tests"
    / "data"
    / "tiny-det.mwk"
)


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


def test_fixture_matches_the_converter(tmp_path):
    """置いてあるファイルは、いまの変換器で作るものと同じグラフと重みを持つ。

    Golden の値は ONNX Runtime の計算 (CPU の命令) で最後の桁が変わりうるので、
    バイト列では比べず、この環境の ONNX Runtime で照らす。
    """
    source = tmp_path / "db.onnx"
    onnx.save(db_model(), source)
    result = convert_detection(source, dtype="f16", license="MIT", log=lambda _: None)
    if os.environ.get("MIWAKE_UPDATE_FIXTURE") == "1":
        FIXTURE.write_bytes(result.data)
    stored = mwk.unpack(FIXTURE.read_bytes())
    fresh = mwk.unpack(result.data)
    for key in fresh.meta:
        if key != "golden":
            assert stored.meta[key] == fresh.meta[key], key
    assert stored.meta.keys() == fresh.meta.keys()
    assert stored.meta["golden"]["tolerance"] == fresh.meta["golden"]["tolerance"]
    assert stored.payload == fresh.payload
    assert main(["verify", str(FIXTURE), "--onnx", str(source)]) == 0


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


@pytest.mark.parametrize(("end", "accepted"), [(200, False), (4000, True)])
def test_a_slice_shorter_than_the_widest_page_is_rejected(
    tmp_path, capsys, end, accepted
):
    model = db_model()
    for name, value in (("zero", 0), ("end", end), ("axis", 3)):
        model.graph.initializer.append(
            numpy_helper.from_array(np.array([value], np.int64), name)
        )
    cut = helper.make_node(
        "Slice", ["positive", "zero", "end", "axis"], ["cut"], name="cut"
    )
    model.graph.node.insert(4, cut)
    model.graph.node[5].input[0] = "cut"
    source, output = tmp_path / "db.onnx", tmp_path / "db.mwk"
    onnx.save(model, source)
    code = main(
        ["convert-detection", str(source), "-o", str(output), "--license", "MIT"]
    )
    assert output.exists() == accepted
    if accepted:
        assert code == 0
    else:
        assert code == 2
        assert "error: cut: the slice bounds are not linear at (" in (
            capsys.readouterr().err
        )


def test_bilinear_resize_is_not_converted_to_nearest(tmp_path):
    source = tmp_path / "linear.onnx"
    onnx.save(db_model("linear"), source)
    with pytest.raises(ConversionError, match="Resize needs integer nearest"):
        convert_detection(source, dtype="f32", license="MIT")
