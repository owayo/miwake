"""ONNX からの変換・検証・コマンドラインの試験 (試験用の小さなモデルを使う)。"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import onnx
import pytest
from onnx import helper

import tiny
from miwake_model_convert import mwk
from miwake_model_convert.cli import main
from miwake_model_convert.convert import Result, convert
from miwake_model_convert.onnx_import import ConversionError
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
    widths = ",".join(str(w) for w in range(8, 65, 8))
    code = main(
        [
            "convert",
            onnx_path,
            "--charset",
            charset_path,
            "-o",
            str(out),
            "--max-width",
            "64",
            "--probe-widths",
            widths,
            "--golden-widths",
            "8,32,64",
            "--license",
            "MIT OR Apache-2.0",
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
