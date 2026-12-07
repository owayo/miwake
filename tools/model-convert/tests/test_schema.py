"""Meta の検査 (Rust の読み手と同じ規則) と、検査を通す入口 (inspect・verify) の試験。

受け付ける・拒む meta の表 (crates/miwake-nn/tests/data/metadata-cases.json) は
Rust の試験と共有する。各行の `patch` (JSON Patch の add・remove・replace) を
`tiny.mwk` の meta に当てて組み直したファイルの読み込みが、`accept` のとおりに
通るか拒まれるかを確かめる。エラーの文は表に入れず、項目の名指しはここで確かめる。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from miwake_model_convert import mwk, schema
from miwake_model_convert.cli import main
from miwake_model_convert.graph import GraphError, Symbol

#: Rust の試験と共有するファイルの場所。
DATA = Path(__file__).resolve().parents[3] / "crates" / "miwake-nn" / "tests" / "data"
#: 変換器が試験用の小さなモデルから作ったファイル。
TINY = DATA / "tiny.mwk"
#: 受け付ける・拒む meta の表。
CASES: list[dict[str, Any]] = json.loads(
    (DATA / "metadata-cases.json").read_text(encoding="utf-8")
)
#: 読み込みを拒むときの例外 (meta の誤りと、グラフの誤り)。
REJECTED = (mwk.FormatError, GraphError)


def _add(path: str, value: Any) -> dict[str, Any]:
    return {"op": "add", "path": path, "value": value}


def _replace(path: str, value: Any) -> dict[str, Any]:
    return {"op": "replace", "path": path, "value": value}


def _remove(path: str) -> dict[str, Any]:
    return {"op": "remove", "path": path}


def _apply(meta: dict[str, Any], patch: list[dict[str, Any]]) -> None:
    """Meta に JSON Patch (RFC 6902) の add・remove・replace を当てる。

    当てられない変更 (無い場所の remove など) は、表の誤りとして止まる。

    Args:
        meta: 書き換える meta。
        patch: 変更の並び。場所は JSON Pointer。

    """
    for op in patch:
        kind = op["op"]
        assert kind in {"add", "remove", "replace"}, op
        *parents, last = (
            p.replace("~1", "/").replace("~0", "~") for p in op["path"].split("/")[1:]
        )
        target: Any = meta
        for p in parents:
            target = target[int(p)] if isinstance(target, list) else target[p]
        # 値は表の行と共有しないように写す
        value = json.loads(json.dumps(op.get("value")))
        if isinstance(target, list):
            at = len(target) if kind == "add" and last == "-" else int(last)
            if kind == "add":
                assert 0 <= at <= len(target), op
                target.insert(at, value)
                continue
            assert 0 <= at < len(target), op
        else:
            at = last
            assert kind == "add" or at in target, op
        if kind == "remove":
            del target[at]
        else:
            target[at] = value


def _patched(patch: list[dict[str, Any]]) -> tuple[dict[str, Any], bytes]:
    """`tiny.mwk` の meta に変更を当て、元の payload と組み直す。

    Args:
        patch: 変更の並び。

    Returns:
        (変更した meta, CRC の正しいファイルのバイト列)。

    """
    container = mwk.unpack(TINY.read_bytes())
    meta = container.meta
    _apply(meta, patch)
    return meta, mwk.pack(meta, container.payload)


def _read(patch: list[dict[str, Any]]) -> schema.Model:
    """変更を当てたファイルを、読み手と同じ検査を通して読む。

    Args:
        patch: 変更の並び。

    Returns:
        検査済みのモデル。

    """
    return schema.read_model(mwk.unpack(_patched(patch)[1]))


def test_the_cases_have_distinct_ids() -> None:
    """表の行の名前 (試験の名前になる) は重ならない。"""
    ids = [case["id"] for case in CASES]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in CASES])
def test_the_shared_metadata_cases_load_as_listed(case: dict[str, Any]) -> None:
    """表の各行の読み込みは、Rust の読み手と同じく通るか拒まれる。

    tensors を消した行は pack が書かない (TENSORS の節のないファイルは、読み手も
    コンテナの段階で拒む)。

    Args:
        case: 表の行。

    """
    if case["accept"]:
        _read(case["patch"])
    else:
        with pytest.raises(REJECTED):
            _read(case["patch"])


def test_read_model_returns_the_checked_model() -> None:
    """検査済みのモデルは、版、meta、グラフを持つ。"""
    model = schema.read_model(mwk.unpack(TINY.read_bytes()))
    assert (model.major, model.minor) == (2, 0)
    assert model.meta["kind"] == "ocr.recognition.ctc"
    assert model.graph.symbols == [Symbol("W", 8, 64, 8)]
    assert len(model.graph.nodes) == 35


#: 欠かした節と、それを名指しするエラーの文 (Rust の読み手と同じ)。
MISSING = [
    ("kind", 'invalid metadata: meta: the key "kind" is required'),
    ("golden", 'invalid metadata: meta: the key "golden" is required'),
    ("provenance", 'invalid metadata: meta: the key "provenance" is required'),
    (
        "recognition",
        'invalid metadata: meta.recognition is required for kind "ocr.recognition.ctc"',
    ),
]


@pytest.mark.parametrize(("key", "message"), MISSING)
def test_inspect_and_verify_name_a_missing_section(
    key: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """節を欠かしたファイルは、inspect と verify が項目を名指しして止まる。

    トレースバックではなく `error: ...` を標準エラーに書き、終了コードは 2。
    `inspect --json` は検査の前の生のメタデータを表示する (欠けた項目を調べる入口)。

    Args:
        key: 欠かす節。
        message: エラーの文。
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力と標準エラーを捕まえる。

    """
    meta, data = _patched([_remove(f"/{key}")])
    path = tmp_path / f"no_{key}.mwk"
    path.write_bytes(data)
    for command in ("inspect", "verify"):
        assert main([command, str(path)]) == 2, command
        assert capsys.readouterr() == ("", f"error: {message}\n"), command
    assert main(["inspect", str(path), "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert key not in shown
    assert shown == meta


def test_verify_ignores_unknown_keys_in_informational_sections(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """最上位と provenance に足した知らないキーは、読み飛ばして照合を続ける。

    リリースの手順 (.github/scripts/build_model.py) は provenance に節を足してから
    verify を通す。

    Args:
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力を捕まえる。

    """
    _, data = _patched(
        [
            _add("/comment", "a key a newer writer may add"),
            _add("/provenance/fine_tuning", {"method": "x", "base_model": {}}),
            _add("/provenance/converter/host", "x"),
        ]
    )
    path = tmp_path / "extended.mwk"
    path.write_bytes(data)
    assert main(["verify", str(path)]) == 0
    assert capsys.readouterr().out.rstrip().endswith("verified")


def _unknown_key(path: str) -> str:
    return f"unknown metadata key {path} (the model may need a newer reader)"


#: 試験用の小さなモデルの入力と出力の宣言 (エラーの文に出る形)。
_INPUT_DIMS = '[1, 3, 8, {"sym": 0, "mul": 1, "add": 0, "div": 1}]'
_OUTPUT_DIMS = '[1, {"sym": 0, "mul": 1, "add": 0, "div": 2}, 5]'


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        # 必須の機能は、ほかの検査より先に報告する
        pytest.param(
            [
                _replace("/required_features", ["sparse_weights"]),
                _replace("/kind", "unknown"),
            ],
            'the model requires the feature "sparse_weights", which this reader '
            "does not support; use a newer miwake",
            id="a-feature-before-the-kind",
        ),
        pytest.param(
            [_replace("/required_features", [1])],
            'the model requires the feature "?", which this reader does not '
            "support; use a newer miwake",
            id="a-feature-that-is-not-a-string",
        ),
        pytest.param(
            [_replace("/required_features", None)],
            "invalid metadata: meta.required_features: expected an array",
            id="features-null",
        ),
        pytest.param(
            [_replace("/kind", None)],
            "invalid metadata: meta.kind: expected a string",
            id="kind-null",
        ),
        pytest.param(
            [_replace("/kind", "ocr.detection")],
            'unknown model kind "ocr.detection"',
            id="kind-unknown",
        ),
        pytest.param(
            [_replace("/values", {})],
            "invalid metadata: meta.values: expected an array",
            id="graph-field-object",
        ),
        pytest.param(
            [_replace("/recognition", None)],
            "invalid metadata: meta.recognition: expected an object",
            id="recognition-null",
        ),
        pytest.param(
            [_replace("/golden", None)],
            "invalid metadata: meta.golden: expected an object",
            id="golden-null",
        ),
        pytest.param(
            [_replace("/provenance", None)],
            "invalid metadata: meta.provenance: expected an object",
            id="provenance-null",
        ),
        # golden の有無は provenance より先、provenance の中身はグラフより先
        pytest.param(
            [_remove("/golden"), _remove("/provenance")],
            'invalid metadata: meta: the key "golden" is required',
            id="the-golden-key-before-the-provenance",
        ),
        pytest.param(
            [_remove("/recognition"), _replace("/provenance/license", None)],
            "invalid metadata: meta.provenance.license: expected a string",
            id="the-provenance-before-the-recognition",
        ),
        pytest.param(
            [_remove("/recognition"), _replace("/golden/records", [])],
            "invalid metadata: meta.recognition is required for kind "
            '"ocr.recognition.ctc"',
            id="the-recognition-before-the-golden",
        ),
        # recognition (Rust の the_recognition_section_reports_its_first_error と同じ)
        pytest.param(
            [_add("/recognition/zz", 1), _replace("/recognition/input/color", "rgb")],
            _unknown_key("meta.recognition.zz"),
            id="an-unknown-key-before-the-input",
        ),
        pytest.param(
            [_add("/recognition/zz", 1), _add("/recognition/aa", 1)],
            _unknown_key("meta.recognition.aa"),
            id="unknown-keys-in-the-order-of-their-names",
        ),
        pytest.param(
            [
                _add("/recognition/input/zz", 1),
                _replace("/recognition/input/color", "rgb"),
            ],
            'meta.recognition.input.color: unknown color conversion "rgb"',
            id="the-color-before-an-unknown-key",
        ),
        pytest.param(
            [
                _replace("/recognition/input/color", "rgb"),
                _replace("/recognition/input/resize", "lanczos"),
            ],
            'meta.recognition.input.color: unknown color conversion "rgb"',
            id="the-color-before-the-resize-rule",
        ),
        pytest.param(
            [
                _add("/recognition/input/normalize/zz", 1),
                _replace("/recognition/input/pad_value", "x"),
            ],
            _unknown_key("meta.recognition.input.normalize.zz"),
            id="the-normalization-before-the-pad-value",
        ),
        pytest.param(
            [
                _add("/recognition/input/zz", 1),
                _replace("/recognition/input/channels", 4),
            ],
            _unknown_key("meta.recognition.input.zz"),
            id="an-unknown-key-before-the-graph-input",
        ),
        pytest.param(
            [
                _replace("/symbols/0/max", 60),
                _replace("/recognition/output/values", "scores"),
            ],
            "invalid metadata: meta.recognition.input: the width limits 8..=60 "
            "must be multiples of 8",
            id="the-width-limits-before-the-output",
        ),
        pytest.param(
            [
                _replace("/recognition/output/values", "scores"),
                _replace("/recognition/output/blank", "x"),
            ],
            'meta.recognition.output.values: unknown output values "scores"',
            id="the-output-values-before-the-blank",
        ),
        pytest.param(
            [
                _add("/recognition/output/zz", 1),
                _replace("/recognition/output/blank", "x"),
            ],
            "invalid metadata: meta.recognition.output.blank: "
            "expected a non-negative integer",
            id="the-blank-before-an-unknown-key",
        ),
        pytest.param(
            [
                _replace("/recognition/output/values", "scores"),
                _replace("/recognition/classes/1", ""),
            ],
            'meta.recognition.output.values: unknown output values "scores"',
            id="the-output-before-the-classes",
        ),
        pytest.param(
            [
                _replace("/recognition/classes/1", None),
                _replace("/recognition/classes/2", ""),
            ],
            "invalid metadata: meta.recognition.classes[2]: "
            "expected a non-empty string or null",
            id="the-entries-before-the-blank",
        ),
        pytest.param(
            [
                _replace("/recognition/classes/1", None),
                _remove("/recognition/classes/4"),
            ],
            "invalid metadata: meta.recognition.classes: "
            "the blank class 0 must be the only null entry",
            id="the-blank-before-the-class-count",
        ),
        # 真偽値は数ではない (Python の bool は int の派生)
        pytest.param(
            [_replace("/recognition/output/blank", False)],
            "invalid metadata: meta.recognition.output.blank: "
            "expected a non-negative integer",
            id="blank-false",
        ),
        pytest.param(
            [_replace("/recognition/input/normalize/scale", True)],
            "invalid metadata: meta.recognition.input.normalize.scale: "
            "expected a number",
            id="scale-true",
        ),
        pytest.param(
            [_replace("/recognition/input/channels", 65537)],
            "invalid metadata: meta.recognition.input.channels: "
            "65537 is larger than 65536",
            id="channels-above-the-limit",
        ),
        pytest.param(
            [_replace("/recognition/input/normalize/scale", 1e39)],
            "invalid metadata: meta.recognition.input.normalize.scale: "
            "expected a finite f32 value",
            id="scale-above-f32",
        ),
        pytest.param(
            [_replace("/recognition/input/channels", 4)],
            "invalid metadata: meta.recognition.input: the graph input must be "
            f"[1, 4, 8, W] with W a symbol, not {_INPUT_DIMS}",
            id="channels-not-the-graph-input",
        ),
        pytest.param(
            [_remove("/recognition/classes/4")],
            "invalid metadata: meta.recognition.classes: 4 classes do not match "
            f"the graph output {_OUTPUT_DIMS} (expected [1, T, 4])",
            id="classes-fewer-than-the-output",
        ),
        # golden (Rust の the_golden_section_reports_its_first_error と同じ)
        pytest.param(
            [_add("/golden/zz", 1), _replace("/golden/tolerance/abs", -1.0)],
            _unknown_key("meta.golden.zz"),
            id="an-unknown-key-before-the-tolerance",
        ),
        pytest.param(
            [_add("/golden/tolerance/zz", 1), _replace("/golden/tolerance/abs", -1.0)],
            _unknown_key("meta.golden.tolerance.zz"),
            id="an-unknown-key-before-the-tolerance-range",
        ),
        pytest.param(
            [_replace("/golden/tolerance/abs", -1.0), _replace("/golden/records", [])],
            "invalid metadata: meta.golden.tolerance: needs abs >= 0 and 0 <= rel < 1",
            id="the-tolerance-before-the-records",
        ),
        pytest.param(
            [
                _add("/golden/records/0/zz", 1),
                _replace("/golden/records/0/width", 12),
            ],
            _unknown_key("meta.golden.records[0].zz"),
            id="an-unknown-key-before-the-width",
        ),
        pytest.param(
            [
                _replace("/golden/records/0/width", 12),
                _replace("/golden/records/0/output_shape", [1, 5, 5]),
            ],
            "invalid metadata: meta.golden.records[0].width: "
            "the width is not accepted by the model",
            id="the-width-before-the-output-shape",
        ),
        pytest.param(
            [
                _replace("/golden/records/0/output_shape", [1, 5, 5]),
                _remove("/golden/records/0/top2/3"),
            ],
            "invalid metadata: meta.golden.records[0].output_shape: "
            "does not match the model output [1, 4, 5]",
            id="the-output-shape-before-the-frames",
        ),
        pytest.param(
            [
                _replace("/golden/records/0/top2/0/0/0", 9),
                _add("/golden/records/0/top2/-", []),
            ],
            "invalid metadata: meta.golden.records[0].top2: "
            "5 frames recorded for 4 output frames",
            id="the-frame-count-before-a-frame",
        ),
        pytest.param(
            [
                _replace("/golden/records/1/width", 12),
                _replace("/golden/records/0/top2/0/0/0", 9),
            ],
            "invalid metadata: meta.golden.records[0].top2[0][0][0]: "
            "class is out of range",
            id="records-in-order",
        ),
        pytest.param(
            [
                _replace("/golden/records/0/top2/0/0/1", "x"),
                _replace("/golden/records/0/top2/0/1/0", 9),
            ],
            "invalid metadata: meta.golden.records[0].top2[0][0][1]: expected a number",
            id="the-pairs-in-order",
        ),
        pytest.param(
            [
                _replace("/golden/records/0/top2/0/0/1", 0.0),
                _replace("/golden/records/0/top2/0/1/0", 9),
            ],
            "invalid metadata: meta.golden.records[0].top2[0][1][0]: "
            "class is out of range",
            id="the-classes-before-the-margin",
        ),
        pytest.param(
            [_replace("/golden/tolerance/abs", False)],
            "invalid metadata: meta.golden.tolerance.abs: expected a number",
            id="abs-false",
        ),
        pytest.param(
            [_replace("/golden/records/0/seed", True)],
            "invalid metadata: meta.golden.records[0].seed: "
            "expected a non-negative integer",
            id="seed-true",
        ),
        pytest.param(
            [_replace("/golden/records/0/output_shape/0", True)],
            "invalid metadata: meta.golden.records[0].output_shape[0]: "
            "expected a non-negative integer",
            id="output-shape-true",
        ),
        pytest.param(
            [_replace("/golden/records", [])],
            "invalid metadata: meta.golden.records: at least one record is required",
            id="no-records",
        ),
        pytest.param(
            [_replace("/golden/records/0/top2/0", [[3, 0.5], [4, 0.5]])],
            "invalid metadata: meta.golden.records[0].top2[0]: "
            "the top two classes must differ by more than the tolerance",
            id="a-margin-within-the-tolerance",
        ),
        # provenance
        pytest.param(
            [_add("/provenance/repository", None)],
            "invalid metadata: meta.provenance.repository: expected a string",
            id="repository-null",
        ),
        pytest.param(
            [_replace("/provenance/model/sha256", "0123456789ABCDEF" * 4)],
            "invalid metadata: meta.provenance.model.sha256: "
            "expected 64 lowercase hex digits",
            id="sha256-uppercase",
        ),
        pytest.param(
            [_replace("/provenance/charset", None)],
            "invalid metadata: meta.provenance.charset: expected an object",
            id="charset-null",
        ),
        pytest.param(
            [_remove("/provenance/license")],
            'invalid metadata: meta.provenance: the key "license" is required',
            id="missing-license",
        ),
        pytest.param(
            [_remove("/provenance/converter/name")],
            'invalid metadata: meta.provenance.converter: the key "name" is required',
            id="missing-converter-name",
        ),
        pytest.param(
            [_replace("/provenance/converter/options", [])],
            "invalid metadata: meta.provenance.converter.options: expected an object",
            id="options-array",
        ),
    ],
)
def test_the_first_error_names_the_item(
    patch: list[dict[str, Any]], message: str
) -> None:
    """読み込みの誤りは、Rust の読み手と同じ順に見つけ、項目を名指しする。

    Args:
        patch: 変更の並び (誤りを 1 つ以上含む)。
        message: 最初に報告する誤りの文。

    """
    with pytest.raises(mwk.FormatError) as e:
        _read(patch)
    assert str(e.value) == message
