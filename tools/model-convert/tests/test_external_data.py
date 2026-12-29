"""ONNX の外部ファイルも出自に記録し、重みだけの違いを検出する。"""

import hashlib
from pathlib import Path

import onnx
import pytest
from onnx import numpy_helper
from onnx.external_data_helper import set_external_data

import tiny
from miwake_model_convert import mwk
from miwake_model_convert.cli import main
from miwake_model_convert.convert import convert
from miwake_model_convert.detection import convert_detection
from miwake_model_convert.verify import verify
from test_detection import db_model


def _save(directory: Path, scale: float = 1.0) -> Path:
    (directory / "weights").mkdir(parents=True)
    model = tiny.build()
    # initializer は 1 ファイルを共有し、最初の Conv の重みは
    # Constant ノードの属性から別のファイルを参照する。
    for tensor in model.graph.initializer:
        set_external_data(tensor, "weights/shared.data")
    weight = model.graph.node[0].attribute[0].t
    weight.CopyFrom(
        numpy_helper.from_array(numpy_helper.to_array(weight) * scale, weight.name)
    )
    set_external_data(weight, "weights/conv.data")
    path = directory / "model.onnx"
    onnx.save_model(model, path)
    return path


def test_verify_detects_different_external_weights(
    tmp_path: Path, tiny_files: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """本体と argmax が同じでも、外部の重みが違えば検証を失敗させる。"""
    source = _save(tmp_path / "a")
    other = _save(tmp_path / "b", scale=1.0001)
    assert source.read_bytes() == other.read_bytes()
    result = convert(source, tiny_files[1], tiny.options(), log=lambda _: None)
    output = tmp_path / "model.mwk"
    output.write_bytes(result.data)
    assert main(["verify", str(output), "--onnx", str(source)]) == 0
    assert "warning" not in capsys.readouterr().out
    assert main(["verify", str(output), "--onnx", str(other)]) == 1
    log = capsys.readouterr().out
    assert "NG: model.onnx is not the model this file was converted from" in log
    assert "verification failed" in log
    assert log.count("(0 argmax changes,") == len(tiny.options().golden_widths)
    assert result.meta["provenance"]["external_data"] == [
        {
            "path": name,
            "sha256": hashlib.sha256((source.parent / name).read_bytes()).hexdigest(),
        }
        for name in ("weights/conv.data", "weights/shared.data")
    ]


def test_legacy_external_data_is_unverified(
    tmp_path: Path, tiny_files: tuple[Path, Path]
) -> None:
    """外部データの記録がない旧形式では、未照合を伝えて検証を続ける。"""
    source = _save(tmp_path / "a")
    result = convert(source, tiny_files[1], tiny.options(), log=lambda _: None)
    blob = mwk.unpack(result.data)
    del blob.meta["provenance"]["external_data"]
    output = tmp_path / "old.mwk"
    output.write_bytes(mwk.pack(blob.meta, blob.payload))
    log = []
    assert verify(output, source, log=log.append)
    assert any("warning: external data was not verified" in line for line in log)


def test_external_records_must_match(
    tmp_path: Path, tiny_files: tuple[Path, Path]
) -> None:
    """未知のキーは無視するが、記録したパスの違いやファイルの不足は見逃さない。"""
    source = _save(tmp_path / "a")
    result = convert(source, tiny_files[1], tiny.options(), log=lambda _: None)
    blob = mwk.unpack(result.data)
    records = blob.meta["provenance"]["external_data"]
    output = tmp_path / "model.mwk"
    records[0]["extra"] = 1
    output.write_bytes(mwk.pack(blob.meta, blob.payload))
    assert verify(output, source)
    records[1]["path"] = "other.data"
    output.write_bytes(mwk.pack(blob.meta, blob.payload))
    assert not verify(output, source)
    records.pop()
    output.write_bytes(mwk.pack(blob.meta, blob.payload))
    assert not verify(output, source)


def test_detector_hashes_the_whole_external_file(tmp_path: Path) -> None:
    """検出モデルでも、外部ファイル全体のハッシュを照合する。"""
    source = tmp_path / "model.onnx"
    onnx.save_model(
        db_model(),
        source,
        save_as_external_data=True,
        location="weights.data",
        size_threshold=0,
    )
    result = convert_detection(source, dtype="f16", license="MIT", log=lambda _: None)
    output = tmp_path / "model.mwk"
    output.write_bytes(result.data)
    assert verify(output, source)
    # テンソルが参照しない末尾の違いもファイルのハッシュに含める。
    with (tmp_path / "weights.data").open("ab") as stream:
        stream.write(b"padding")
    assert not verify(output, source)
