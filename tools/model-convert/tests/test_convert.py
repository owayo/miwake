"""ONNX からの変換・検証・コマンドラインの試験 (試験用の小さなモデルを使う)。"""

from __future__ import annotations

import errno
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

import tiny
from miwake_model_convert import mwk, ortexec, schema
from miwake_model_convert.cli import main
from miwake_model_convert.convert import Result, convert
from miwake_model_convert.errors import (
    FileAccessError,
    InputError,
    OnnxRuntimeError,
    write_file,
)
from miwake_model_convert.graph import Symbol
from miwake_model_convert.onnx_import import ConversionError, import_onnx, load, probe
from miwake_model_convert.verify import verify

#: 試験用のモデルに含まれる演算 (変換後)。
TINY_OPS = {
    "add",
    "avg_pool2d",
    "concat",
    "conv2d",
    "layer_norm",
    "matmul",
    "max_pool2d",
    "mul",
    "reshape",
    "sigmoid",
    "slice",
    "softmax",
    "transpose",
}


def _quiet(_: str) -> None:
    """経過を捨てる。"""


def _strings(value: Any) -> Iterator[str]:
    """JSON の値に含まれる文字列 (キーを含む) をすべて返す。

    Args:
        value: JSON の値。

    Yields:
        文字列。

    """
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _variant(directory: Path, edit: Any) -> Path:
    """小さなモデルのノードを書き換えた ONNX を書く。

    Args:
        directory: 書く場所。
        edit: ノードの並びを受けて書き換える関数。

    Returns:
        ONNX のファイル。

    """
    model = tiny.build()
    edit(model.graph.node)
    path = directory / "variant.onnx"
    onnx.save(model, str(path))
    return path


def test_f16_conversion(
    tiny_f16: tuple[Result, Path], tiny_files: tuple[Path, Path]
) -> None:
    """F16 で変換し、golden を記録し、ONNX Runtime での照合が通る。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。

    """
    result, path = tiny_f16
    meta = result.meta
    assert meta["kind"] == "ocr.recognition.ctc"
    assert meta["required_features"] == []
    assert meta["symbols"] == [{"name": "W", "min": 8, "max": 64, "multiple_of": 8}]
    assert {e["dtype"] for e in meta["tensors"]} == {"f16"}
    assert {n["op"] for n in meta["nodes"]} == TINY_OPS
    flag = chr(0x1F1EF) + chr(0x1F1F5)
    assert meta["recognition"]["classes"] == [None, "a", "あ", flag, " "]
    assert meta["recognition"]["output"] == {"values": "probabilities", "blank": 0}
    assert [r["width"] for r in meta["golden"]["records"]] == [8, 32, 64]
    assert [r["output_shape"] for r in meta["golden"]["records"]] == [
        [1, 4, tiny.CLASSES],
        [1, 16, tiny.CLASSES],
        [1, 32, tiny.CLASSES],
    ]
    assert result.notes == [
        "charset lines with more than one character (each is one class): [3]"
    ]
    # BatchNormalization と ReLU は畳み込みに取り込まれる
    convs = [n for n in meta["nodes"] if n["op"] == "conv2d"]
    assert len(convs) == 5
    assert sum(n["params"]["activation"] == "relu" for n in convs) == 2
    assert sum(n["params"]["groups"] == 8 for n in convs) == 1
    # auto_pad=SAME_UPPER の 2x2 の窓は、下と右に 1 つ埋める
    same = [n for n in meta["nodes"] if n["params"].get("pad") == [0, 0, 1, 1]]
    assert sorted(n["op"] for n in same) == ["conv2d", "max_pool2d"]
    assert verify(path, *tiny_files, log=_quiet)


def test_f32_conversion_records_the_upstream(
    tiny_files: tuple[Path, Path], tmp_path: Path
) -> None:
    """F32 でも変換でき、上流の情報を provenance に書く。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。

    """
    options = tiny.options(
        dtype="f32",
        repository="huggingface:example/tiny",
        revision="0123456789abcdef",
        model_path="models/tiny.onnx",
        charset_path="models/tiny.txt",
    )
    result = convert(*tiny_files, options, log=_quiet)
    assert {e["dtype"] for e in result.meta["tensors"]} == {"f32"}
    provenance = result.meta["provenance"]
    assert provenance["repository"] == "huggingface:example/tiny"
    assert provenance["revision"] == "0123456789abcdef"
    assert provenance["model"]["path"] == "models/tiny.onnx"
    assert provenance["charset"]["path"] == "models/tiny.txt"
    assert provenance["converter"]["options"]["dtype"] == "f32"
    path = tmp_path / "tiny-f32.mwk"
    path.write_bytes(result.data)
    assert verify(path, *tiny_files, log=_quiet)


def test_conversion_is_deterministic(
    tiny_f16: tuple[Result, Path], tiny_files: tuple[Path, Path]
) -> None:
    """同じ入力とオプションなら、同じバイト列になる。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。

    """
    again = convert(*tiny_files, tiny.options(), log=_quiet)
    assert again.data == tiny_f16[0].data


def test_meta_has_no_local_paths(
    tiny_f16: tuple[Result, Path], tiny_files: tuple[Path, Path]
) -> None:
    """Meta にはファイル名だけを書き、手元のパスは書かない。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。

    """
    meta = tiny_f16[0].meta
    provenance = meta["provenance"]
    assert provenance["model"]["path"] == "tiny.onnx"
    assert provenance["charset"]["path"] == "tiny.txt"
    assert "repository" not in provenance
    assert "revision" not in provenance
    local = [
        str(tiny_files[0].parent),
        str(Path.home()),
        os.getcwd(),
    ]
    local += [p.replace("\\", "/") for p in local]
    for s in _strings(meta):
        for p in local:
            assert p not in s, f"{s!r} contains a local path"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"license": ""}, "license"),
        ({"dtype": "bf16"}, "unknown dtype"),
        ({"golden_widths": []}, "at least one golden width"),
        ({"probe_widths": []}, "at least one probe width"),
        ({"min_width": 9, "max_width": 15}, "no value of symbol 'W'"),
        ({"max_width": 60}, "multiples of the width multiple"),
        ({"min_width": 4}, "multiples of the width multiple"),
        ({"min_width": 0}, "1 <= min <= max"),
        ({"max_width": 1 << 21}, "1 <= min <= max"),
        # Rust の読み手は 4096 通りより多い入力の大きさを受けない
        ({"width_multiple": 1, "max_width": 5000}, "4993 input sizes"),
        ({"probe_widths": [8, 12]}, "probe width 12"),
        ({"golden_widths": [12]}, "golden width 12"),
    ],
)
def test_invalid_options_are_rejected(
    tiny_files: tuple[Path, Path], changes: dict[str, Any], message: str
) -> None:
    """オプションが規則に合わなければ変換しない。

    Args:
        tiny_files: ONNX と文字表。
        changes: 既定から変えるオプション。
        message: エラーの文に含まれる語句。

    """
    with pytest.raises(ConversionError, match=message):
        convert(*tiny_files, tiny.options(**changes), log=_quiet)


def test_class_count_must_match_the_model(
    tiny_files: tuple[Path, Path], tmp_path: Path
) -> None:
    """文字表のクラスの数がモデルの出力と違えば変換しない。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。

    """
    charset = tmp_path / "short.txt"
    charset.write_text("a\nb\n", encoding="utf-8")
    with pytest.raises(
        ConversionError, match="gives 4 classes but the model outputs 5"
    ):
        convert(tiny_files[0], charset, tiny.options(), log=_quiet)


def test_unsupported_operators_are_rejected(
    tiny_files: tuple[Path, Path], tmp_path: Path
) -> None:
    """扱えない演算があれば、推測で通さずに止まる。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。

    """

    def to_tanh(nodes: Any) -> None:
        for n in nodes:
            if n.op_type == "Sigmoid":
                n.op_type = "Tanh"

    model = _variant(tmp_path, to_tanh)
    with pytest.raises(ConversionError, match="operator Tanh is not supported"):
        convert(model, tiny_files[1], tiny.options(), log=_quiet)


def _v6_block(mode: str) -> onnx.ModelProto:
    """小さな画像に畳み込み・GELU・SE を順に掛ける opset 11 の試料。"""
    constants = {
        "weight": np.arange(6, dtype=np.float32).reshape(2, 3, 1, 1) / 8,
        "bias": np.array([0.25, -0.25], dtype=np.float32).reshape(1, 2, 1, 1),
        "sqrt2": np.float32(1.4 if mode == "wrong-divisor" else np.sqrt(2)),
        "one": np.float32(2 if mode == "wrong-offset" else 1),
        "half": np.float32(0.25 if mode == "wrong-scale" else 0.5),
    }
    nodes = []

    def add(op: str, inputs: list[str], output: str, **attrs: Any) -> None:
        nodes.append(helper.make_node(op, inputs, [output], **attrs))

    add("Identity", ["x"], "alias")
    add("Identity", ["alias"], "image")
    add("Conv", ["image", "weight"], "conv")
    add("Add", ["bias", "conv"], "biased")
    add("Div", ["biased", "sqrt2"], "d")
    add("Erf", ["d"], "erf")
    add("Add", ["one", "erf"], "offset")
    add("Mul", ["offset", "d" if mode == "wrong-input" else "biased"], "m")
    add("Mul", ["half", "m"], "g")
    if mode == "global-average-pool":
        add("GlobalAveragePool", ["g"], "mean")
    else:
        add(
            "ReduceMean",
            ["g"],
            "mean",
            axes=[1, 2] if mode == "wrong-axes" else [2, 3],
            keepdims=1,
        )
    add("HardSigmoid", ["mean"], "gate", alpha=1 / 6, beta=0.5)
    add("Mul", ["g", "gate"], "gated")
    if mode == "shared-intermediate":
        add("Add", ["gated", "offset"], "y")
    elif mode == "shared-conv":
        add("Add", ["gated", "conv"], "y")
    else:
        add("Identity", ["gated"], "y")

    def image(name: str, c: int) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, [1, c, 4, "W"]
        )

    graph = helper.make_graph(
        nodes,
        "v6",
        [image("x", 3)],
        [image("y", 2)],
        [numpy_helper.from_array(np.asarray(v), k) for k, v in constants.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 8
    return model


@pytest.mark.parametrize("mode", ["spatial-mean", "global-average-pool", "shared-conv"])
def test_import_v6_block_matches_onnx(mode: str) -> None:
    model = _v6_block(mode)
    source = load(model)
    probes = probe(model, source, [8, 16], 1, "v6")
    imported = import_onnx(source, probes, "f32", Symbol("W", 8, 16, 8))
    assert imported.identities == (2 if mode == "shared-conv" else 3)
    assert imported.biases == (0 if mode == "shared-conv" else 1)
    assert imported.gelus == 1
    imported.graph.validate()
    for width, values in probes.items():
        session = ortexec.session(ortexec.to_onnx(imported.graph, [width]), "converted")
        got = ortexec.run(session, values["x"], "v6")
        np.testing.assert_allclose(got, values["y"], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize(
    "mode",
    [
        "wrong-divisor",
        "wrong-offset",
        "wrong-scale",
        "wrong-input",
        "shared-intermediate",
        "wrong-axes",
    ],
)
def test_import_rejects_different_v6_expressions(mode: str) -> None:
    model = _v6_block(mode)
    source = load(model)
    probes = probe(model, source, [8, 16], 1, "v6")
    with pytest.raises(
        ConversionError,
        match="operator (Erf|Div) is not supported|ReduceMean must keep spatial axes",
    ):
        import_onnx(source, probes, "f32", Symbol("W", 8, 16, 8))


def test_the_output_must_be_a_softmax(
    tiny_files: tuple[Path, Path], tmp_path: Path
) -> None:
    """出力が最後の軸の Softmax でなければ (確率でなければ) 変換しない。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。

    """

    def to_sigmoid(nodes: Any) -> None:
        last = nodes[len(nodes) - 1]
        nodes.remove(last)
        nodes.append(helper.make_node("Sigmoid", list(last.input), list(last.output)))

    model = _variant(tmp_path, to_sigmoid)
    with pytest.raises(ConversionError, match="must end with a softmax"):
        convert(model, tiny_files[1], tiny.options(), log=_quiet)


class _Extra:
    """試験用のモデルに足すノードと定数。"""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.graph = model.graph
        self.nodes: list[onnx.NodeProto] = []
        self.count = 0
        shape = next(n for n in model.graph.node if n.op_type == "Shape")
        #: `Shape` の出力 (`[N, T, 12]`。N は 1、T は幅の半分) と、その入力
        self.shape, self.seq = shape.output[0], shape.input[0]

    def _name(self) -> str:
        self.count += 1
        return f"extra{self.count}"

    def ints(self, *values: int) -> str:
        """整数の定数を足す。

        Args:
            *values: 値。

        Returns:
            定数の名前。

        """
        name = self._name()
        array = np.asarray(values, dtype=np.int64)
        self.graph.initializer.append(numpy_helper.from_array(array, name))
        return name

    def node(self, op: str, inputs: list[str], **attrs: Any) -> str:
        """ノードを足す。

        Args:
            op: 演算。
            inputs: 入力の名前。
            **attrs: 属性。

        Returns:
            出力の名前 (ノードの名前も同じ)。

        """
        out = self._name()
        self.nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        return out

    def dim(self, index: int) -> str:
        """`Shape` の出力の 1 要素を、長さ 1 の配列で取り出す。

        Args:
            index: 要素の番号。

        Returns:
            取り出した値の名前。

        """
        bounds = [self.ints(index), self.ints(index + 1), self.ints(0)]
        return self.node("Slice", [self.shape, *bounds])

    def one_from_the_data(self) -> str:
        """データから計算した、長さ 1 の配列 `[1]` を作る (形からは決まらない)。

        Returns:
            値の名前。

        """
        top = self.node("ReduceMax", [self.seq], keepdims=0)
        floor = self.node(
            "Constant", [], value=numpy_helper.from_array(np.float32(-1e30))
        )
        above = self.node("Greater", [top, floor])
        one = self.node("Cast", [above], to=onnx.TensorProto.INT64)
        return self.node("Unsqueeze", [one], axes=[0])


def _through(directory: Path, name: str, make: Any) -> Path:
    """`seq` を最後の Add が読む前に、足したノードに通した ONNX を書く。

    Args:
        directory: 書く場所。
        name: ファイルの名前。
        make: `_Extra` を受けて `seq` を読むノードを足し、Add に読ませる値の名前を
            返す関数。

    Returns:
        ONNX のファイル。

    """
    model = tiny.build()
    extra = _Extra(model)
    value = make(extra)
    nodes = list(model.graph.node)
    add = [n for n in nodes if n.op_type == "Add" and extra.seq in n.input][-1]
    add.input[list(add.input).index(extra.seq)] = value
    at = nodes.index(add)
    nodes[at:at] = extra.nodes
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    path = directory / name
    onnx.save(model, str(path))
    return path


def _sliced(directory: Path, inputs: Any) -> Path:
    """`seq` を最後の Add が読む前に Slice に通した ONNX を書く。

    Slice のノードの名前は `probe`。端は `[0, 2**40)` で、axes と steps は
    `inputs` が決める。

    Args:
        directory: 書く場所。
        inputs: `_Extra` を受けて、Slice の axes と steps の入力の名前を返す関数。

    Returns:
        ONNX のファイル。

    """

    def make(extra: _Extra) -> str:
        axes, steps = inputs(extra)
        bounds = [extra.ints(0), extra.ints(2**40)]
        extra.nodes.append(
            helper.make_node(
                "Slice", [extra.seq, *bounds, axes, steps], ["sliced"], name="probe"
            )
        )
        return "sliced"

    return _through(directory, "sliced.onnx", make)


def test_slice_axes_and_steps_can_come_from_the_shape(
    tiny_files: tuple[Path, Path], tiny_f16: tuple[Result, Path], tmp_path: Path
) -> None:
    """Slice の axes と steps は、形から決まって幅で変わらない値なら読む。

    Args:
        tiny_files: ONNX と文字表。
        tiny_f16: 元のモデルの変換の結果。
        tmp_path: 一時ディレクトリ。

    """
    # N は 1 なので、axes は [1] (軸 1 の全範囲)、steps は [1]。モデルの出力は変わらない
    model = _sliced(tmp_path, lambda extra: (extra.dim(0), extra.dim(0)))
    result = convert(model, tiny_files[1], tiny.options(), log=_quiet)
    meta = mwk.unpack(result.data).meta
    [probe] = [n for n in meta["nodes"] if n["name"] == "probe"]
    assert probe["op"] == "slice"
    half_width = {"sym": 0, "mul": 1, "add": 0, "div": 2}
    assert probe["params"] == {"axis": 1, "start": 0, "end": half_width, "step": 1}
    assert meta["golden"] == mwk.unpack(tiny_f16[0].data).meta["golden"]


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        # T (幅の半分) を 16 で割った値は、幅によって 0・1・2 になる (どれも正しい軸)
        pytest.param(
            lambda extra: (
                extra.node("Div", [extra.dim(1), extra.ints(16)]),
                extra.ints(1),
            ),
            "probe: the slice axes depend on W",
            id="axes-vary-with-the-width",
        ),
        pytest.param(
            lambda extra: (extra.ints(1), extra.dim(1)),
            "probe: the slice steps depend on W",
            id="steps-vary-with-the-width",
        ),
        pytest.param(
            lambda extra: (extra.one_from_the_data(), extra.ints(1)),
            "probe: the slice axes depend on the data",
            id="axes-from-the-data",
        ),
        pytest.param(
            lambda extra: (extra.ints(1), extra.one_from_the_data()),
            "probe: the slice steps depend on the data",
            id="steps-from-the-data",
        ),
    ],
)
def test_slice_axes_and_steps_must_not_change_with_the_input(
    tiny_files: tuple[Path, Path], tmp_path: Path, inputs: Any, message: str
) -> None:
    """Slice の axes と steps が幅やデータで変わるなら、対応しない形として止まる。

    どのモデルも ONNX としては正しく、ONNX Runtime ではすべての幅で動く。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。
        inputs: Slice の axes と steps の入力を作る関数。
        message: エラーの文。

    """
    model = _sliced(tmp_path, inputs)
    with pytest.raises(ConversionError, match=message):
        convert(model, tiny_files[1], tiny.options(), log=_quiet)


def _cut(directory: Path, end: Any) -> Path:
    """`seq` (`[1, T, 12]`。T は幅の半分) を軸 1 の `[0, 端)` で切る ONNX を書く。

    Args:
        directory: 書く場所。
        end: `_Extra` を受けて、端の入力の名前を返す関数。

    Returns:
        ONNX のファイル。Slice のノードの名前は `probe`。

    """

    def make(extra: _Extra) -> str:
        bounds = [extra.ints(0), end(extra), extra.ints(1)]
        extra.nodes.append(
            helper.make_node("Slice", [extra.seq, *bounds], ["cut"], name="probe")
        )
        return "cut"

    return _through(directory, "cut.onnx", make)


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(lambda extra: extra.ints(4000), id="past-the-longest-input"),
        pytest.param(lambda extra: extra.dim(1), id="from-the-shape"),
    ],
)
def test_slice_ends_that_hold_at_every_width_are_read(
    tiny_files: tuple[Path, Path],
    tiny_f16: tuple[Result, Path],
    tmp_path: Path,
    end: Any,
) -> None:
    """端が、受けるすべての幅で幅の一次式になる Slice は変換できる。

    Args:
        tiny_files: ONNX と文字表。
        tiny_f16: 元のモデルの変換の結果。
        tmp_path: 一時ディレクトリ。
        end: Slice の端の入力を作る関数。

    """
    result = convert(_cut(tmp_path, end), tiny_files[1], tiny.options(), log=_quiet)
    meta = mwk.unpack(result.data).meta
    [probe] = [n for n in meta["nodes"] if n["name"] == "probe"]
    half_width = {"sym": 0, "mul": 1, "add": 0, "div": 2}
    assert probe["params"] == {"axis": 1, "start": 0, "end": half_width, "step": 1}
    assert meta["golden"] == mwk.unpack(tiny_f16[0].data).meta["golden"]


@pytest.mark.parametrize("widths", [None, "8,104,320"], ids=["default", "narrow"])
@pytest.mark.parametrize(
    ("end", "message"),
    [
        # T が 400 を超えるのは幅 808 から。変換のときに測る幅では、いつも T と同じ
        pytest.param(
            lambda extra: extra.ints(400),
            "probe: the slice bounds are not linear at (808,)",
            id="a-constant-shorter-than-the-longest-input",
        ),
        pytest.param(
            lambda extra: extra.node(
                "Mul", [extra.dim(1), extra.one_from_the_data()]
            ),
            "probe: the slice bounds depend on the data",
            id="the-shape-times-the-data",
        ),
    ],
)
def test_slice_ends_that_change_the_length_are_rejected(
    tiny_files: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    end: Any,
    message: str,
    widths: str | None,
) -> None:
    """測った幅の外で長さが変わる Slice は、違うモデルを書かずに `error:` で止まる。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力と標準エラーの記録。
        end: Slice の端の入力を作る関数。
        message: エラーの文。
        widths: `--golden-widths` の値。None なら付けない。

    """
    out = tmp_path / "out.mwk"
    args = ["convert", str(_cut(tmp_path, end)), "--charset", str(tiny_files[1])]
    args += ["-o", str(out), "--license", "MIT"]
    if widths is not None:
        args += ["--golden-widths", widths]
    assert main(args) == 2
    assert capsys.readouterr().err.strip().splitlines()[-1] == f"error: {message}"
    assert not out.exists()


def test_verify_detects_a_changed_record(
    tiny_f16: tuple[Result, Path], tmp_path: Path
) -> None:
    """記録と実測が許容幅を超えて違えば、照合は通らない。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tmp_path: 一時ディレクトリ。

    """
    container = mwk.unpack(tiny_f16[0].data)
    meta = container.meta
    meta["golden"]["records"][1]["top2"][3][0][1] += 0.01
    path = tmp_path / "changed.mwk"
    path.write_bytes(mwk.pack(meta, container.payload))
    assert not verify(path, log=_quiet)


def test_verify_detects_a_different_source(
    tiny_f16: tuple[Result, Path], tiny_files: tuple[Path, Path], tmp_path: Path
) -> None:
    """元の ONNX や文字表が違えば、照合は通らない。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。

    """
    other_model, other_charset = tiny.write(tmp_path, seed=8)
    lines: list[str] = []
    assert not verify(tiny_f16[1], other_model, tiny_files[1], log=lines.append)
    assert any("is not the model" in line for line in lines)
    other_charset.write_text("x\ny\nz\n", encoding="utf-8")
    lines.clear()
    assert not verify(tiny_f16[1], tiny_files[0], other_charset, log=lines.append)
    assert any("is not the charset" in line for line in lines)


@pytest.mark.parametrize(
    ("inputs", "outputs", "shape", "message"),
    [
        (1, 1, [1, 4, 7], "output shape (1, 4, 7)"),
        (1, 1, [1, 8, 5], "output shape (1, 8, 5)"),
        (1, 1, [1, 1, 5], "output shape (1, 1, 5)"),
        (2, 1, [1, 4, 5], "inputs: 2, outputs: 1"),
        (0, 1, [1, 4, 5], "inputs: 0, outputs: 1"),
        (1, 2, [1, 4, 5], "inputs: 1, outputs: 2"),
    ],
)
def test_cli_verify_reports_a_different_onnx_graph(
    tiny_f16: tuple[Result, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    inputs: int,
    outputs: int,
    shape: list[int],
    message: str,
) -> None:
    """入出力の数や出力の形が違う ONNX は、検証の不一致として報告する。"""
    # 入力を使わず、指定した形の定数を返す。1 フレームは NumPy が自動で繰り返せても不一致。
    tensor = helper.make_tensor_value_info
    input_shape = [1, 3, tiny.HEIGHT, "W"]
    value = np.zeros(shape, dtype=np.float32)
    graph = helper.make_graph(
        [],
        "other",
        [tensor(f"x{i}", onnx.TensorProto.FLOAT, input_shape) for i in range(inputs)],
        [tensor(f"y{i}", onnx.TensorProto.FLOAT, shape) for i in range(outputs)],
        [numpy_helper.from_array(value, f"y{i}") for i in range(outputs)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path = tmp_path / "other.onnx"
    onnx.save(model, path)
    assert main(["verify", str(tiny_f16[1]), "--onnx", str(path)]) == 1
    out, err = capsys.readouterr()
    assert not err
    assert any("NG" in line and message in line for line in out.splitlines())
    assert out.rstrip().endswith("verification failed")


#: CLI の convert に付ける、試験用のモデルの変換のオプション (`tiny.options()` と同じ)。
TINY_CONVERT_OPTIONS = [
    "--max-width",
    "64",
    "--probe-widths",
    ",".join(str(w) for w in range(8, 65, 8)),
    "--golden-widths",
    "8,32,64",
    "--license",
    "MIT OR Apache-2.0",
]


@pytest.mark.parametrize("args", [["--help"], ["convert", "--help"], ["inspect"]])
def test_read_only_cli_does_not_import_runtime(
    tiny_f16: tuple[Result, Path], args: list[str]
) -> None:
    """引数処理とモデル情報の表示は推論ランタイムを必要としない。"""
    if args == ["inspect"]:
        args = [*args, str(tiny_f16[1])]
    script = """
import sys
sys.modules["onnxruntime"] = None
from miwake_model_convert.cli import entrypoint
sys.exit(entrypoint())
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert (result.returncode, result.stderr) == (0, b"")
    assert result.stdout


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_closed_output_pipe(
    tiny_f16: tuple[Result, Path], tmp_path: Path, as_json: bool
) -> None:
    """短い概要の flush と、大きな JSON の書き込みで、読み手が閉じても静かに終わる。"""
    _, path = tiny_f16
    args = ["inspect", str(path)]
    if as_json:
        container = mwk.unpack(path.read_bytes())
        model = tmp_path / "large.mwk"
        meta = {**container.meta, "note": "x" * 262144}
        model.write_bytes(mwk.pack(meta, container.payload))
        args = ["inspect", "--json", str(model)]
    # 子の起動前に読み手を閉じるため、書き込みと競合しない。
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as pipe:
        result = subprocess.run(
            [sys.executable, "-m", "miwake_model_convert", *args],
            stdout=pipe,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
    assert (result.returncode, result.stderr) == (0, b"")


def test_cli_rejects_empty_probe_widths(
    tiny_files: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """調べる幅が空なら、変換を始める前に止まる。"""
    out = tmp_path / "out.mwk"
    args = ["convert", str(tiny_files[0]), "--charset", str(tiny_files[1])]
    args += ["-o", str(out), "--license", "MIT", "--probe-widths", ","]
    assert main(args) == 2
    assert capsys.readouterr().err.splitlines() == [
        "error: at least one probe width is required"
    ]
    assert not out.exists()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_cli_reports_weight_overflow(
    tiny_files: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """f16 を超える有限の定数を、型の範囲のエラー 1 行で知らせる。"""
    source, charset = tiny_files
    model = onnx.load(source)
    bias_name = model.graph.node[-2].input[1]
    bias = next(t for t in model.graph.initializer if t.name == bias_name)
    values = numpy_helper.to_array(bias).copy()
    values.flat[1] = 1.0e6
    bias.CopyFrom(numpy_helper.from_array(values, bias_name))
    altered = tmp_path / "large-bias.onnx"
    onnx.save(model, altered)
    args = [
        "convert",
        str(altered),
        "--charset",
        str(charset),
        "-o",
        str(tmp_path / "out.mwk"),
        *TINY_CONVERT_OPTIONS,
    ]
    assert main(args) == 2
    assert capsys.readouterr().err.splitlines() == [
        f"error: constant {bias_name!r} does not fit in f16; use --dtype f32"
    ]
    assert main([*args, "--dtype", "f32"]) == 0


def test_cli(
    tiny_f16: tuple[Result, Path],
    tiny_files: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """コマンドラインの convert・verify・inspect。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力を捕まえる。

    """
    onnx_path, charset_path = (str(p) for p in tiny_files)
    out = tmp_path / "out" / "tiny.mwk"
    code = main(
        [
            "convert",
            onnx_path,
            "--charset",
            charset_path,
            "-o",
            str(out),
            *TINY_CONVERT_OPTIONS,
        ]
    )
    assert code == 0
    # オプションの対応が関数の呼び出しと同じなら、同じファイルになる
    assert out.read_bytes() == tiny_f16[0].data
    capsys.readouterr()

    assert (
        main(["verify", str(out), "--onnx", onnx_path, "--charset", charset_path]) == 0
    )
    assert capsys.readouterr().out.rstrip().endswith("verified")

    assert main(["inspect", str(out)]) == 0
    text = capsys.readouterr().out
    assert "kind      ocr.recognition.ctc" in text
    assert "classes   5:" in text
    assert main(["inspect", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == tiny_f16[0].meta

    broken = bytearray(out.read_bytes())
    broken[-1] ^= 1
    bad = tmp_path / "broken.mwk"
    bad.write_bytes(bytes(broken))
    assert main(["verify", str(bad)]) == 2
    assert "error: section checksum mismatch" in capsys.readouterr().err


def _garbage(directory: Path) -> Path:
    """ONNX として読めないファイルを書く。

    0 から 255 のバイトを 4 回繰り返した 1024 バイト。

    Args:
        directory: 書く場所。

    Returns:
        ファイル。

    """
    path = directory / "garbage.bin"
    path.write_bytes(bytes(range(256)) * 4)
    return path


def _broken_tensor(directory: Path) -> Path:
    """壊れたテンソルのある ONNX を書く。

    initializer の 1 つの中身を、形より 4 バイト短くする。ONNX Runtime は受け付けない。

    Args:
        directory: 書く場所。

    Returns:
        ONNX のファイル。

    """
    model = tiny.build()
    tensor = next(t for t in model.graph.initializer if t.raw_data)
    tensor.raw_data = tensor.raw_data[:-4]
    path = directory / "broken.onnx"
    onnx.save(model, str(path))
    return path


def _non_utf8_operator(directory: Path) -> Path:
    """演算の名前 (op_type) に UTF-8 でないバイトがある ONNX を書く。

    ONNX Runtime はモデルを受け付けず、そのバイトを含む文を返す。文は str に
    できないので、ONNX Runtime の例外の代わりに UnicodeDecodeError が上がる。

    Args:
        directory: 書く場所。

    Returns:
        ONNX のファイル。

    """
    data = tiny.build().SerializeToString()
    # NodeProto.op_type (フィールド 4、長さ 4) の Relu
    relu = b"\x22\x04Relu"
    assert relu in data
    path = directory / "operator.onnx"
    path.write_bytes(data.replace(relu, b"\x22\x04R\xfflu", 1))
    return path


def _empty(directory: Path) -> Path:
    """空のファイルを書く。

    Args:
        directory: 書く場所。

    Returns:
        ファイル。

    """
    path = directory / "empty.mwk"
    path.write_bytes(b"")
    return path


def _dynamic_bias(directory: Path) -> Path:
    """最初の Conv のバイアスを、入力の高さごとの平均値 (8 要素) にする。"""

    def edit(nodes: Any) -> None:
        conv = next(n for n in nodes if n.op_type == "Conv")
        conv.input.append("bias")
        nodes.insert(
            0,
            helper.make_node("ReduceMean", ["x"], ["bias"], axes=[0, 1, 3], keepdims=0),
        )

    return _variant(directory, edit)


def _fixed_length(directory: Path) -> Path:
    """幅 8 (T = 4) でしか動かない ONNX を書く。

    `seq` を固定の形 `[1, 4, 12]` に Reshape する。ONNX Runtime はセッションを作れるが、
    幅 16 から先の実行に失敗する。

    Args:
        directory: 書く場所。

    Returns:
        ONNX のファイル。

    """
    return _through(
        directory,
        "fixed.onnx",
        lambda extra: extra.node("Reshape", [extra.seq, extra.ints(1, 4, 12)]),
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        pytest.param(
            ["convert", "{tmp}/no.onnx", "--charset", "{charset}", "-o", "{out}"],
            r"cannot read no\.onnx: No such file or directory",
            id="convert-missing-model",
        ),
        pytest.param(
            ["convert", "{folder}", "--charset", "{charset}", "-o", "{out}"],
            "cannot read folder: Is a directory",
            id="convert-model-directory",
        ),
        pytest.param(
            ["convert", "{garbage}", "--charset", "{charset}", "-o", "{out}"],
            r"garbage\.bin is not an ONNX model: .+",
            id="convert-not-onnx",
        ),
        pytest.param(
            ["convert", "{onnx}", "--charset", "{tmp}/no.txt", "-o", "{out}"],
            r"cannot read no\.txt: No such file or directory",
            id="convert-missing-charset",
        ),
        pytest.param(
            ["convert", "{onnx}", "--charset", "{folder}", "-o", "{out}"],
            "cannot read folder: Is a directory",
            id="convert-charset-directory",
        ),
        pytest.param(
            ["convert", "{sliced}", "--charset", "{charset}", "-o", "{out}"],
            r"ONNX Runtime rejected sliced\.onnx: .*Slice.*",
            id="convert-rejected-by-onnx-runtime",
        ),
        pytest.param(
            ["convert", "{dynamic_bias}", "--charset", "{charset}", "-o", "{out}"],
            r"Conv\.\d+: the bias must be a constant",
            id="convert-dynamic-bias-before-batchnorm",
        ),
        pytest.param(
            ["convert", "{fixed}", "--charset", "{charset}", "-o", "{out}"],
            r"ONNX Runtime failed to run fixed\.onnx at width 16: .*Reshape.*",
            id="convert-fails-in-onnx-runtime",
        ),
        # 変換器が定数を配列にする前に、ONNX Runtime が壊れたテンソルを報告する
        pytest.param(
            ["convert", "{broken}", "--charset", "{charset}", "-o", "{out}"],
            r"ONNX Runtime rejected broken\.onnx: .*tensor.*",
            id="convert-broken-tensor",
        ),
        pytest.param(
            ["convert", "{operator}", "--charset", "{charset}", "-o", "{out}"],
            r"ONNX Runtime rejected operator\.onnx: 'utf-8' codec can't decode .+",
            id="convert-non-utf8-operator",
        ),
        pytest.param(
            ["convert", "{onnx}", "--charset", "{charset}", "-o", "{folder}"],
            "cannot write folder: Is a directory",
            id="convert-output-directory",
        ),
        pytest.param(
            ["convert", "{onnx}", "--charset", "{charset}", "-o", "{charset}/a.mwk"],
            r"cannot create the directory of a\.mwk: File exists",
            id="convert-output-under-a-file",
        ),
        pytest.param(
            ["verify", "{tmp}/no.mwk"],
            r"cannot read no\.mwk: No such file or directory",
            id="verify-missing",
        ),
        pytest.param(
            ["verify", "{folder}"],
            "cannot read folder: Is a directory",
            id="verify-directory",
        ),
        pytest.param(
            ["verify", "{mwk}", "--onnx", "{tmp}/no.onnx"],
            r"cannot read no\.onnx: No such file or directory",
            id="verify-missing-model",
        ),
        pytest.param(
            ["verify", "{mwk}", "--onnx", "{garbage}"],
            r"garbage\.bin is not an ONNX model: .+",
            id="verify-not-onnx",
        ),
        pytest.param(
            ["verify", "{mwk}", "--onnx", "{sliced}"],
            r"ONNX Runtime rejected sliced\.onnx: .*Slice.*",
            id="verify-rejected-by-onnx-runtime",
        ),
        pytest.param(
            ["verify", "{mwk}", "--charset", "{tmp}/no.txt"],
            r"cannot read no\.txt: No such file or directory",
            id="verify-missing-charset",
        ),
        pytest.param(
            ["inspect", "{tmp}/no.mwk"],
            r"cannot read no\.mwk: No such file or directory",
            id="inspect-missing",
        ),
        pytest.param(
            ["inspect", "{folder}", "--json"],
            "cannot read folder: Is a directory",
            id="inspect-directory",
        ),
        # 読めるが中身が正しくないファイルは、前と同じ文で報告する
        pytest.param(
            ["verify", "{garbage}"],
            r"not a \.mwk model: the magic bytes do not match",
            id="verify-not-mwk",
        ),
        pytest.param(
            ["inspect", "{empty}"], r"truncated \.mwk model", id="inspect-empty"
        ),
    ],
)
def test_cli_reports_unusable_files(
    args: list[str],
    message: str,
    tiny_files: tuple[Path, Path],
    tiny_f16: tuple[Result, Path],
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """使えない入力と書けない出力は、`error: ...` の 1 行と終了コード 2 で報告する。

    読めないファイル、ONNX として読めないファイル、ONNX Runtime が拒むモデル
    (セッションを作るときと実行するとき)、書けない出力先のどれも、トレースバックに
    しない。ディレクトリを開くと Windows は PermissionError、Linux は
    IsADirectoryError になるが、どちらも同じ文にする。ONNX Runtime が自分で書く記録も
    混ぜないことを、標準エラーをファイル記述子で捕まえて確かめる。

    Args:
        args: 引数 (`{名前}` を下のファイルに置き換える)。
        message: 標準エラーの行の `error: ` より後 (正規表現)。
        tiny_files: ONNX と文字表。
        tiny_f16: f16 の変換の結果とファイル。
        tmp_path: 一時ディレクトリ。
        capfd: 標準出力と標準エラーをファイル記述子で捕まえる。

    """
    folder = tmp_path / "folder"
    folder.mkdir()
    files = {
        "tmp": lambda: tmp_path,
        "onnx": lambda: tiny_files[0],
        "charset": lambda: tiny_files[1],
        "mwk": lambda: tiny_f16[1],
        "out": lambda: tmp_path / "out.mwk",
        "folder": lambda: folder,
        "garbage": lambda: _garbage(tmp_path),
        # 軸が 3 つの値を、範囲の外の軸 3 で切り出す
        "sliced": lambda: _sliced(
            tmp_path, lambda extra: (extra.ints(3), extra.ints(1))
        ),
        "fixed": lambda: _fixed_length(tmp_path),
        "dynamic_bias": lambda: _dynamic_bias(tmp_path),
        "broken": lambda: _broken_tensor(tmp_path),
        "operator": lambda: _non_utf8_operator(tmp_path),
        "empty": lambda: _empty(tmp_path),
    }

    def resolve(arg: str) -> str:
        for name, make in files.items():
            if f"{{{name}}}" in arg:
                arg = arg.replace(f"{{{name}}}", str(make()))
        return arg

    argv = [resolve(arg) for arg in args]
    if args[0] == "convert":
        argv += TINY_CONVERT_OPTIONS
    assert main(argv) == 2
    err = capfd.readouterr().err
    assert err.count("\n") == 1, err
    assert re.fullmatch(f"error: {message}\n", err), err


@pytest.mark.parametrize("case", ["node name", "unused tensor"])
def test_cli_reports_malformed_graph_fields(
    case: str,
    tiny_files: tuple[Path, Path],
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
) -> None:
    model = tiny.build()
    if case == "node name":
        model.graph.node[0].name = "utf8-test-node"
        data = model.SerializeToString().replace(
            b"utf8-test-node", b"\xfftf8-test-node"
        )
        message = "not valid UTF-8"
    else:
        tensor = numpy_helper.from_array(np.array([1], dtype=np.float32), "unused")
        tensor.dims[0] = 2
        model.graph.initializer.append(tensor)
        data = model.SerializeToString()
        message = "invalid ONNX tensor 'unused'"
    source = tmp_path / "input.onnx"
    source.write_bytes(data)
    output = tmp_path / "result.mwk"
    args = ["convert", str(source), "--charset", str(tiny_files[1]), "-o", str(output)]
    assert main([*args, "--license", "MIT"]) == 2
    lines = capfd.readouterr().err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("error: ") and message in lines[0]
    assert not output.exists()


def test_probe_rejects_an_oversize_shape_before_allocating() -> None:
    model = tiny.build()
    graph = load(model)
    graph.height = 1 << 20
    with pytest.raises(ConversionError, match="probe input.*elements.*limit"):
        probe(model, graph, [8, 1024], 17, "test.onnx")


def test_source_is_read_once_per_conversion_or_verification(
    tiny_files: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, charset = tiny_files
    original = Path.read_bytes
    reads = 0

    def count_read(path: Path) -> bytes:
        nonlocal reads
        if path == source:
            reads += 1
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", count_read)
    result = convert(source, charset, tiny.options(), log=_quiet)
    assert reads == 1
    output = tmp_path / "out.mwk"
    output.write_bytes(result.data)
    assert verify(output, source, charset, log=_quiet)
    assert reads == 2


def test_external_data_is_read_with_the_model(
    tiny_f16: tuple[Result, Path], tiny_files: tuple[Path, Path], tmp_path: Path
) -> None:
    """重みを外部データに置いた ONNX も同じ重みに変換し、外部データが無ければ止まる。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。
        tmp_path: 一時ディレクトリ。

    """
    path = tmp_path / "external.onnx"
    onnx.save_model(
        tiny.build(),
        str(path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="external.data",
        size_threshold=0,
    )
    result = convert(path, tiny_files[1], tiny.options(), log=_quiet)
    tensors = [t.array.tobytes() for t in result.graph.tensors]
    assert tensors == [t.array.tobytes() for t in tiny_f16[0].graph.tensors]

    (tmp_path / "external.data").unlink()
    with pytest.raises(
        ConversionError, match=r"^cannot read the external data of external\.onnx: "
    ):
        convert(path, tiny_files[1], tiny.options(), log=_quiet)


@pytest.mark.parametrize("failure", ["write", "sync", "replace"])
def test_write_file_keeps_previous_model_on_failure(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """書き込み、同期、置換のどこで失敗しても元のモデルだけが残る。"""
    path = tmp_path / "model.mwk"
    path.write_bytes(b"previous model")
    original_open = Path.open

    def interrupted_open(file: Path, mode: str) -> Any:
        stream = original_open(file, mode)
        write = stream.write

        def interrupted_write(data: bytes) -> None:
            write(data[:4])
            raise OSError(errno.ENOSPC, "disk full")

        stream.write = interrupted_write
        return stream

    def failed_sync(fd: int) -> None:
        assert os.fstat(fd).st_size == len(b"new model")
        raise OSError(errno.ENOSPC, "disk full")

    def denied_replace(source: Path, target: Path) -> None:
        assert source.parent == target.parent == tmp_path
        assert source.read_bytes() == b"new model"
        raise PermissionError(errno.EACCES, "cannot replace")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(Path, "open", interrupted_open)
        elif failure == "sync":
            patch.setattr(os, "fsync", failed_sync)
        else:
            patch.setattr(Path, "replace", denied_replace)
        with pytest.raises(FileAccessError, match=r"cannot write model\.mwk: "):
            write_file(path, b"new model")
    assert path.read_bytes() == b"previous model"
    assert list(tmp_path.iterdir()) == [path]


def test_write_file_replaces_model(
    tiny_f16: tuple[Result, Path], tmp_path: Path
) -> None:
    """正常に書き終えたら、新しいモデルだけが残り、以前の権限を保つ。"""
    path = tmp_path / "model.mwk"
    path.write_bytes(b"previous model")
    path.chmod(0o640)
    mode = path.stat().st_mode
    write_file(path, tiny_f16[0].data)
    assert path.read_bytes() == tiny_f16[0].data
    assert path.stat().st_mode == mode
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("error", [RuntimeError, OSError])
@pytest.mark.parametrize("command", ["convert", "verify", "inspect"])
def test_cli_does_not_hide_converter_bugs(
    command: str,
    error: type[Exception],
    tiny_files: tuple[Path, Path],
    tiny_f16: tuple[Result, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """変換器の中の誤り (バグ) は、`error: ...` に読み替えずに外へ出す。

    ファイルの検査 (`schema.read_model`) を、例外を出す関数に差し替えて試す。
    convert は書く前の読み直しで、verify と inspect はファイルの検査で呼ぶ。
    OSError も、ファイルを読み書きする所の外で出たものは読み替えない。

    Args:
        command: サブコマンド。
        error: 差し替えた関数が出す例外の型。
        tiny_files: ONNX と文字表。
        tiny_f16: f16 の変換の結果とファイル。
        tmp_path: 一時ディレクトリ。
        monkeypatch: 関数を差し替える。

    """

    def broken(*_: Any) -> None:
        raise error("a bug in the converter")

    monkeypatch.setattr(schema, "read_model", broken)
    onnx_path, charset_path = (str(p) for p in tiny_files)
    args = {
        "convert": [
            "convert",
            onnx_path,
            "--charset",
            charset_path,
            "-o",
            str(tmp_path / "out.mwk"),
            *TINY_CONVERT_OPTIONS,
        ],
        "verify": ["verify", str(tiny_f16[1])],
        "inspect": ["inspect", str(tiny_f16[1])],
    }[command]
    with pytest.raises(error, match="a bug in the converter") as raised:
        main(args)
    assert type(raised.value) is error


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        pytest.param(
            "convert-missing-model",
            FileAccessError,
            r"cannot read no\.onnx: No such file or directory",
            id="convert-missing-model",
        ),
        pytest.param(
            "convert-not-onnx",
            ConversionError,
            r"garbage\.bin is not an ONNX model: .+",
            id="convert-not-onnx",
        ),
        pytest.param(
            "convert-missing-charset",
            FileAccessError,
            r"cannot read no\.txt: No such file or directory",
            id="convert-missing-charset",
        ),
        pytest.param(
            "convert-rejected-by-onnx-runtime",
            OnnxRuntimeError,
            r"ONNX Runtime rejected sliced\.onnx: .+",
            id="convert-rejected-by-onnx-runtime",
        ),
        pytest.param(
            "convert-fails-in-onnx-runtime",
            OnnxRuntimeError,
            r"ONNX Runtime failed to run fixed\.onnx at width 16: .+",
            id="convert-fails-in-onnx-runtime",
        ),
        pytest.param(
            "verify-missing",
            FileAccessError,
            r"cannot read no\.mwk: No such file or directory",
            id="verify-missing",
        ),
        pytest.param(
            "verify-not-onnx",
            ConversionError,
            r"garbage\.bin is not an ONNX model: .+",
            id="verify-not-onnx",
        ),
        pytest.param(
            "verify-charset-directory",
            FileAccessError,
            "cannot read folder: Is a directory",
            id="verify-charset-directory",
        ),
    ],
)
def test_library_raises_what_the_cli_reports(
    call: str,
    error: type[InputError],
    message: str,
    tiny_files: tuple[Path, Path],
    tiny_f16: tuple[Result, Path],
    tmp_path: Path,
) -> None:
    """`convert` と `verify` を直接呼んでも、コマンドラインと同じ誤りになる。

    型と文は、コマンドラインが `error: ...` で報告するものと同じ。どの型も
    `InputError` の派生。

    Args:
        call: 呼び方。
        error: 例外の型。
        message: 例外の文 (正規表現)。
        tiny_files: ONNX と文字表。
        tiny_f16: f16 の変換の結果とファイル。
        tmp_path: 一時ディレクトリ。

    """
    onnx_path, charset_path = tiny_files
    folder = tmp_path / "folder"
    folder.mkdir()
    options = tiny.options()
    calls = {
        "convert-missing-model": lambda: convert(
            tmp_path / "no.onnx", charset_path, options, log=_quiet
        ),
        "convert-not-onnx": lambda: convert(
            _garbage(tmp_path), charset_path, options, log=_quiet
        ),
        "convert-missing-charset": lambda: convert(
            onnx_path, tmp_path / "no.txt", options, log=_quiet
        ),
        "convert-rejected-by-onnx-runtime": lambda: convert(
            _sliced(tmp_path, lambda extra: (extra.ints(3), extra.ints(1))),
            charset_path,
            options,
            log=_quiet,
        ),
        "convert-fails-in-onnx-runtime": lambda: convert(
            _fixed_length(tmp_path), charset_path, options, log=_quiet
        ),
        "verify-missing": lambda: verify(tmp_path / "no.mwk", log=_quiet),
        "verify-not-onnx": lambda: verify(tiny_f16[1], _garbage(tmp_path), log=_quiet),
        "verify-charset-directory": lambda: verify(
            tiny_f16[1], charset_path=folder, log=_quiet
        ),
    }
    with pytest.raises(error) as raised:
        calls[call]()
    assert isinstance(raised.value, InputError)
    assert re.fullmatch(message, str(raised.value)), raised.value
