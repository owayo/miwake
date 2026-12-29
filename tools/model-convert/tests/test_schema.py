"""Meta の検査 (Rust の読み手と同じ規則) と、検査を通す入口 (inspect・verify) の試験。

受け付ける・拒む meta の表 (crates/miwake-nn/tests/data/metadata-cases.json) は
Rust の試験と共有する。各行の `patch` (JSON Patch の add・remove・replace) を
`model` (省略時は `tiny.mwk`) の meta に当てて組み直したファイルを、`accept` のとおりに
読めるか拒まれるかを確かめる。エラーの文は表に入れず、項目の名指しはここで確かめる。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from miwake_model_convert import mwk, schema
from miwake_model_convert.cli import main
from miwake_model_convert.graph import OPS, GraphError, Symbol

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


def _patched(
    patch: list[dict[str, Any]], model: Path = TINY
) -> tuple[dict[str, Any], bytes]:
    """試験用のモデルの meta に変更を当て、元の payload と組み直す。

    Args:
        patch: 変更の並び。
        model: 変更を当てるモデルのファイル。

    Returns:
        (変更した meta, CRC の正しいファイルのバイト列)。

    """
    container = mwk.unpack(model.read_bytes())
    meta = container.meta
    _apply(meta, patch)
    return meta, mwk.pack(meta, container.payload)


def _read(patch: list[dict[str, Any]], model: Path = TINY) -> schema.Model:
    """変更を当てたファイルを、読み手と同じ検査を通して読む。

    Args:
        patch: 変更の並び。
        model: 変更を当てるモデルのファイル。

    Returns:
        検査済みのモデル。

    """
    return schema.read_model(mwk.unpack(_patched(patch, model)[1]))


def test_the_cases_have_distinct_ids() -> None:
    """表の行の名前 (試験の名前になる) は重ならない。"""
    ids = [case["id"] for case in CASES]
    assert len(set(ids)) == len(ids)


def test_every_operator_has_its_parameters() -> None:
    """引数を読む演算の一覧は、グラフの演算の規則 (形の推論) と同じ。"""
    assert set(schema._PARAMS) == set(OPS)


@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in CASES])
def test_the_shared_metadata_cases_load_as_listed(case: dict[str, Any]) -> None:
    """表の各行の読み込みは、Rust の読み手と同じく通るか拒まれる。

    tensors を消した行は pack が書かない (TENSORS の節のないファイルは、読み手も
    コンテナの段階で拒む)。

    Args:
        case: 表の行。

    """
    model = DATA / case.get("model", TINY.name)
    if case["accept"]:
        _read(case["patch"], model)
    else:
        with pytest.raises(REJECTED):
            _read(case["patch"], model)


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


#: グラフの壊し方と、それを名指しするエラーの文 (Rust の読み手と同じ)。
BROKEN_GRAPHS = [
    pytest.param(
        [_replace("/nodes/0/op", "bogus")],
        'meta.nodes[0].op: unknown operator "bogus"',
        id="unknown-operator",
    ),
    pytest.param(
        [_replace("/nodes/0/inputs/0", {"value": 10_000})],
        'node 0 (conv2d "Conv.2"): input 0 refers to unknown value 10000',
        id="unknown-value",
    ),
    pytest.param(
        [_replace("/inputs", [0, 0])],
        "invalid metadata: meta.inputs: exactly one entry is required, not 2",
        id="two-graph-inputs",
    ),
    pytest.param(
        [_replace("/inputs", [10_000])],
        "graph input refers to unknown value 10000",
        id="unknown-graph-input",
    ),
]


@pytest.mark.parametrize(("patch", "message"), BROKEN_GRAPHS)
def test_inspect_and_verify_name_a_broken_graph(
    patch: list[dict[str, Any]],
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """グラフの壊れたファイルは、inspect と verify が壊れた箇所を名指しして止まる。

    トレースバックではなく `error: ...` を標準エラーに書き、終了コードは 2。

    Args:
        patch: 変更の並び。
        message: エラーの文。
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力と標準エラーを捕まえる。

    """
    path = tmp_path / "broken.mwk"
    path.write_bytes(_patched(patch)[1])
    for command in ("inspect", "verify"):
        assert main([command, str(path)]) == 2, command
        assert capsys.readouterr() == ("", f"error: {message}\n"), command


def _patch_of(case_id: str) -> list[dict[str, Any]]:
    """共有の表の行の変更を返す。

    Args:
        case_id: 行の名前。

    Returns:
        変更の並び。

    """
    return next(c["patch"] for c in CASES if c["id"] == case_id)


@pytest.mark.parametrize(
    ("case_id", "message"),
    [
        ("detection-color-unknown", 'meta.detection.color: unknown color "rgb"'),
        (
            "detection-normalize-unknown",
            'meta.detection.normalize: unknown normalize "imagenet_256"',
        ),
        (
            "detection-resize-unknown",
            'meta.detection.resize: unknown resize "bilinear_half_pixel_round64"',
        ),
        ("detection-output-unknown", 'meta.detection.output: unknown output "logits"'),
        (
            "detection-color-number",
            "invalid metadata: meta.detection.color: expected a string",
        ),
        (
            "detection-resize-array",
            "invalid metadata: meta.detection.resize: expected a string",
        ),
    ],
)
def test_inspect_and_verify_report_detection_errors(
    case_id: str,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """検出の知らない名前と型の誤りを、inspect と verify が区別して報告する。"""
    path = tmp_path / f"{case_id}.mwk"
    path.write_bytes(_patched(_patch_of(case_id), DATA / "tiny-det.mwk")[1])
    for command in ("inspect", "verify"):
        assert main([command, str(path)]) == 2, command
        assert capsys.readouterr() == ("", f"error: {message}\n"), command


@pytest.mark.parametrize(
    ("case_id", "message"),
    [
        ("value-rank-8", None),
        ("tensor-rank-8", None),
        (
            "value-rank-9",
            "invalid metadata: meta.values[36].shape: rank is above 8",
        ),
        (
            "tensor-rank-9",
            "invalid metadata: meta.tensors[14].shape: rank is above 8",
        ),
    ],
)
def test_verify_accepts_8_axes_and_rejects_9(
    case_id: str,
    message: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """軸が 8 個の値と定数は照合まで通り、9 個なら inspect と verify が止まる。

    Args:
        case_id: 共有の表の行 (値か定数の軸の数を変えたもの)。
        message: エラーの文 (受け付けるなら None)。
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力と標準エラーを捕まえる。

    """
    path = tmp_path / f"{case_id}.mwk"
    path.write_bytes(_patched(_patch_of(case_id))[1])
    if message is None:
        assert main(["verify", str(path)]) == 0
        assert capsys.readouterr().out.rstrip().endswith("verified")
        return
    for command in ("inspect", "verify"):
        assert main([command, str(path)]) == 2, command
        assert capsys.readouterr() == ("", f"error: {message}\n"), command


@pytest.mark.parametrize(
    ("pointer", "message"),
    [
        ("/symbols/0/min", "meta.symbols[0].min: expected a non-negative integer"),
        ("/symbols/0/max", "meta.symbols[0].max: expected a non-negative integer"),
        (
            "/symbols/0/multiple_of",
            "meta.symbols[0].multiple_of: expected a non-negative integer",
        ),
        (
            "/values/1/shape/1",
            "meta.values[1].shape[1]: expected a non-negative integer",
        ),
        (
            "/values/1/shape/3/sym",
            "meta.values[1].shape[3].sym: expected a non-negative integer",
        ),
        (
            "/values/1/shape/3/mul",
            "meta.values[1].shape[3]: needs mul >= 0 and div >= 1",
        ),
        (
            "/values/1/shape/3/div",
            "meta.values[1].shape[3]: needs mul >= 0 and div >= 1",
        ),
        (
            "/tensors/1/shape/0",
            "meta.tensors[1].shape[0]: expected a non-negative integer",
        ),
        (
            "/tensors/1/offset",
            "meta.tensors[1].offset: expected a non-negative integer",
        ),
        (
            "/tensors/1/length",
            "meta.tensors[1].length: expected a non-negative integer",
        ),
        (
            "/nodes/1/inputs/0/value",
            "meta.nodes[1].inputs[0].value: expected a non-negative integer",
        ),
        (
            "/nodes/33/inputs/1/tensor",
            "meta.nodes[33].inputs[1].tensor: expected a non-negative integer",
        ),
        ("/nodes/0/output", "meta.nodes[0].output: expected a non-negative integer"),
        (
            "/nodes/0/params/stride/0",
            "meta.nodes[0].params.stride[0]: expected a non-negative integer",
        ),
        (
            "/nodes/0/params/pad/0",
            "meta.nodes[0].params.pad[0]: expected a non-negative integer",
        ),
        (
            "/nodes/0/params/groups",
            "meta.nodes[0].params.groups: expected a non-negative integer",
        ),
        (
            "/nodes/3/params/kernel/0",
            "meta.nodes[3].params.kernel[0]: expected a non-negative integer",
        ),
        (
            "/nodes/13/params/axis",
            "meta.nodes[13].params.axis: expected a non-negative integer",
        ),
        (
            "/nodes/12/params/perm/1",
            "meta.nodes[12].params.perm[1]: expected a non-negative integer",
        ),
        (
            "/nodes/18/params/start",
            "meta.nodes[18].params.start: expected a non-negative integer",
        ),
        (
            "/nodes/18/params/step",
            "meta.nodes[18].params.step: expected a non-negative integer",
        ),
        ("/inputs/0", "meta.inputs[0]: expected a non-negative integer"),
        ("/outputs/0", "meta.outputs[0]: expected a non-negative integer"),
        (
            "/recognition/input/channels",
            "meta.recognition.input.channels: expected a non-negative integer",
        ),
        (
            "/recognition/output/blank",
            "meta.recognition.output.blank: expected a non-negative integer",
        ),
        (
            "/golden/records/0/seed",
            "meta.golden.records[0].seed: expected a non-negative integer",
        ),
        (
            "/golden/records/0/top2/0/0/0",
            "meta.golden.records[0].top2[0][0][0]: expected a non-negative integer",
        ),
    ],
)
def test_negative_numbers_are_rejected_everywhere(pointer: str, message: str) -> None:
    """負の番号・個数・大きさは、どこでも配列の末尾からの参照などとして読まない。

    Args:
        pointer: -1 にする場所 (JSON Pointer)。
        message: エラーの文の場所と内容。

    """
    with pytest.raises(mwk.FormatError) as e:
        _read([_replace(pointer, -1)])
    assert str(e.value) == f"invalid metadata: {message}"


def _first_payload_error(edit: Any) -> str:
    """Meta と payload を書き換えたファイルを読み、最初に報告される誤りの文を返す。

    Args:
        edit: (meta, payload の bytearray) を受けて書き換える関数。

    Returns:
        誤りの文。

    """
    container = mwk.unpack(TINY.read_bytes())
    payload = bytearray(container.payload)
    edit(container.meta, payload)
    data = mwk.pack(container.meta, bytes(payload))
    with pytest.raises(mwk.FormatError) as e:
        schema.read_model(mwk.unpack(data))
    return str(e.value)


def test_the_payload_of_each_tensor_is_checked_in_order() -> None:
    """Payload は、テンソルの番号の順に、終わり・埋め草・値の有限性の順で確かめる。

    Rust の the_payload_of_each_tensor_is_checked_in_order と同じ。
    """
    tensors = mwk.unpack(TINY.read_bytes()).meta["tensors"]
    last = len(tensors) - 1
    offset = tensors[last]["offset"]
    # 最後のテンソルの手前の埋め草 (前のテンソルの終わりから)
    padding = tensors[last - 1]["offset"] + tensors[last - 1]["length"]
    nan = (0x7E00).to_bytes(2, "little")

    def runs_past(_: dict[str, Any], p: bytearray) -> None:
        p[padding] = 1
        del p[offset + 2 :]

    def dirty_padding(_: dict[str, Any], p: bytearray) -> None:
        p[padding] = 1
        p[offset : offset + 2] = nan

    def not_finite(_: dict[str, Any], p: bytearray) -> None:
        p[offset : offset + 2] = nan
        p.extend(bytes(64))

    def trailing(_: dict[str, Any], p: bytearray) -> None:
        p.extend(bytes(64))

    def in_order(meta: dict[str, Any], p: bytearray) -> None:
        first = meta["tensors"][1]["offset"]
        p[first : first + 2] = nan
        meta["tensors"][2]["length"] = 2

    at_last = f"invalid metadata: meta.tensors[{last}]"
    assert (
        _first_payload_error(runs_past)
        == f"{at_last}: the tensor runs past the end of the payload"
    )
    assert (
        _first_payload_error(dirty_padding)
        == f"{at_last}: padding before the tensor is not zero"
    )
    assert _first_payload_error(not_finite) == f"{at_last}: contains a non-finite value"
    end = offset + tensors[last]["length"]
    assert _first_payload_error(trailing) == (
        f"invalid metadata: the tensors end at byte {end} of the payload "
        f"but it has {end + 64} bytes"
    )
    assert (
        _first_payload_error(in_order)
        == "invalid metadata: meta.tensors[1]: contains a non-finite value"
    )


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
        # グラフの節は symbols・values・tensors・nodes・inputs・outputs の順に、
        # 節ごとにキーの有無、配列か、中身の順で見る
        pytest.param(
            [_remove("/values"), _replace("/symbols/0/name", "")],
            "invalid metadata: meta.symbols[0]: "
            "needs a name, 1 <= min <= max and multiple_of >= 1",
            id="the-symbols-before-the-values-key",
        ),
        pytest.param(
            [_replace("/nodes/0/op", "bogus"), _replace("/tensors/0/length", 2)],
            "invalid metadata: meta.tensors[0]: "
            "length is 2 bytes but the shape needs 432",
            id="the-tensors-before-the-nodes",
        ),
        pytest.param(
            [_replace("/inputs", [0, 0]), _replace("/nodes/0/op", "bogus")],
            'meta.nodes[0].op: unknown operator "bogus"',
            id="the-nodes-before-the-inputs",
        ),
        pytest.param(
            [_replace("/outputs", []), _add("/golden/zz", 1)],
            "invalid metadata: meta.outputs: exactly one entry is required, not 0",
            id="the-outputs-before-the-golden",
        ),
        # 参照の範囲は、provenance を読んだ後にグラフで確かめる
        pytest.param(
            [_replace("/inputs", [10_000]), _replace("/provenance/license", None)],
            "invalid metadata: meta.provenance.license: expected a string",
            id="the-provenance-before-the-references",
        ),
        pytest.param(
            [_replace("/symbols/0/name", "")],
            "invalid metadata: meta.symbols[0]: "
            "needs a name, 1 <= min <= max and multiple_of >= 1",
            id="symbol-without-a-name",
        ),
        pytest.param(
            [_replace("/symbols/0/min", 9), _replace("/symbols/0/max", 15)],
            "invalid metadata: meta.symbols[0]: no value satisfies the constraints",
            id="symbol-without-a-value",
        ),
        pytest.param(
            [_replace("/symbols/0/min", True)],
            "invalid metadata: meta.symbols[0].min: expected a non-negative integer",
            id="symbol-min-true",
        ),
        pytest.param(
            [_add("/symbols/0/step", 1)],
            _unknown_key("meta.symbols[0].step"),
            id="symbol-unknown-key",
        ),
        pytest.param(
            [_replace("/values/1/shape/3/sym", 1)],
            "invalid metadata: meta.values[1].shape[3]: refers to unknown symbol 1",
            id="value-unknown-symbol",
        ),
        pytest.param(
            [_replace("/values/1/shape/3/mul", 1.0)],
            "invalid metadata: meta.values[1].shape[3].mul: expected an integer",
            id="value-dim-mul-float",
        ),
        pytest.param(
            [_replace("/values/1/shape/3/add", 1 << 63)],
            "invalid metadata: meta.values[1].shape[3].add: expected an integer",
            id="value-dim-add-above-64-bits",
        ),
        pytest.param(
            [_replace("/values/0/shape/0", True)],
            "invalid metadata: meta.values[0].shape[0]: "
            "expected a non-negative integer",
            id="value-dim-true",
        ),
        pytest.param(
            [_add("/values/1/shape/3/zz", 1)],
            _unknown_key("meta.values[1].shape[3].zz"),
            id="value-dim-unknown-key",
        ),
        # テンソル (Rust の a_tensor_entry_reports_its_first_error と同じ)
        pytest.param(
            [_add("/tensors/1/zz", 1), _replace("/tensors/1/offset", "x")],
            "invalid metadata: meta.tensors[1].offset: expected a non-negative integer",
            id="a-field-type-before-an-unknown-key",
        ),
        pytest.param(
            [_add("/tensors/1/zz", 1), _replace("/tensors/1/dtype", "bf16")],
            _unknown_key("meta.tensors[1].zz"),
            id="an-unknown-key-before-the-dtype",
        ),
        pytest.param(
            [_replace("/tensors/1/dtype", "bf16"), _replace("/tensors/1/shape", "x")],
            'meta.tensors[1].dtype: unknown tensor dtype "bf16"',
            id="the-dtype-before-the-shape",
        ),
        pytest.param(
            [_replace("/tensors/1/length", 2), _replace("/tensors/1/offset", 0)],
            "invalid metadata: meta.tensors[1]: "
            "length is 2 bytes but the shape needs 16",
            id="the-length-before-the-offset",
        ),
        pytest.param(
            [_replace("/tensors/16/offset", 1 << 20)],
            "invalid metadata: meta.tensors[16]: offset must be 4736 "
            "(tensors are packed in order at 64-byte boundaries)",
            id="the-offset-before-the-end-of-the-payload",
        ),
        pytest.param(
            [_replace("/tensors/2/length", 2), _replace("/tensors/1/length", 2)],
            "invalid metadata: meta.tensors[1]: "
            "length is 2 bytes but the shape needs 16",
            id="tensors-in-order",
        ),
        pytest.param(
            [_replace("/tensors/14/shape", [1 << 32, 1 << 32, 0])],
            "invalid metadata: meta.tensors[14].shape: the element count overflows",
            id="the-element-count-overflows",
        ),
        pytest.param(
            [_replace("/tensors/14/shape", [True])],
            "invalid metadata: meta.tensors[14].shape[0]: "
            "expected a non-negative integer",
            id="tensor-dim-true",
        ),
        # 軸の数の上限。テンソルは次元より先、値は次元の後に見る (Rust と同じ)
        pytest.param(
            [_replace("/tensors/1/shape", [1, 1, 1, 1, 1, 1, 1, 1, "x"])],
            "invalid metadata: meta.tensors[1].shape: rank is above 8",
            id="the-rank-before-the-dimensions",
        ),
        pytest.param(
            [_replace("/values/1/shape", [1, 1, 1, 1, 1, 1, 8, 8, 8])],
            "invalid metadata: meta.values[1].shape: rank is above 8",
            id="a-value-rank-above-8",
        ),
        pytest.param(
            [_replace("/values/1/shape", [1, 1, 1, 1, 1, 1, 1, 1, "x"])],
            "invalid metadata: meta.values[1].shape[8]: "
            "expected a non-negative integer",
            id="the-dimensions-before-the-value-rank",
        ),
        # 次元の式は 64 bit の整数で計算する (記号の値が 8 だけのモデルで)
        pytest.param(
            _patch_of("value-dim-overflows-64-bits"),
            "value 1 (t2) has an invalid dimension (with W=8)",
            id="a-dimension-that-overflows-64-bits",
        ),
        pytest.param(
            _patch_of("slice-end-overflows-64-bits"),
            'node 18 (slice "Slice.71"): slice bounds overflow (with W=8)',
            id="a-slice-end-that-overflows-64-bits",
        ),
        # 形の誤りは記号の値を添える
        pytest.param(
            [_replace("/values/1/shape/1", 9)],
            'node 0 (conv2d "Conv.2"): the output shape is [1, 8, 8, 8] but the '
            "model declares [1, 9, 8, 8] (with W=8)",
            id="a-declared-shape-that-differs",
        ),
        pytest.param(
            [_replace("/nodes/18/params/end", 4)],
            'node 18 (slice "Slice.71"): slice [0, 4) is outside axis 0 of size 3 '
            "(with W=8)",
            id="a-slice-outside-the-axis",
        ),
        # ノード (Rust の a_node_reports_its_first_error と同じ)
        pytest.param(
            [_add("/nodes/0/zz", 1), _replace("/nodes/0/op", "unknown_activation")],
            _unknown_key("meta.nodes[0].zz"),
            id="an-unknown-key-before-the-operator",
        ),
        pytest.param(
            [
                _replace("/nodes/0/inputs/0", {"value": 0, "tensor": 0}),
                _replace("/nodes/0/output", "x"),
            ],
            "invalid metadata: meta.nodes[0].inputs[0]: "
            'expected exactly one of "value" and "tensor"',
            id="the-inputs-before-the-output",
        ),
        pytest.param(
            [_replace("/nodes/0/params", "x"), _replace("/nodes/0/op", "unknown_activation")],
            "invalid metadata: meta.nodes[0].params: expected an object",
            id="the-parameters-object-before-the-operator",
        ),
        pytest.param(
            [_add("/nodes/1/zz", 1), _replace("/nodes/0/op", "unknown_activation")],
            'meta.nodes[0].op: unknown operator "unknown_activation"',
            id="nodes-in-order",
        ),
        pytest.param(
            [
                _replace("/nodes/0/params/stride", [0, 1]),
                _replace("/nodes/0/params/pad", [1]),
            ],
            "invalid metadata: meta.nodes[0].params.stride[0]: must be at least 1",
            id="the-stride-before-the-padding",
        ),
        pytest.param(
            [
                _replace("/nodes/0/params/activation", "swish"),
                _replace("/nodes/0/params/groups", 0),
            ],
            'meta.nodes[0].params.activation: unknown activation "swish"',
            id="the-activation-before-the-groups",
        ),
        pytest.param(
            [_add("/nodes/0/params/zz", 1), _replace("/nodes/0/params/groups", 0)],
            "invalid metadata: meta.nodes[0].params: groups must be at least 1",
            id="the-groups-before-an-unknown-parameter",
        ),
        pytest.param(
            [
                _replace("/nodes/3/params/kernel", [0, 2]),
                _replace("/nodes/3/params/stride", "x"),
            ],
            "invalid metadata: meta.nodes[3].params.kernel[0]: must be at least 1",
            id="the-pooling-window-before-the-stride",
        ),
        pytest.param(
            [
                _replace("/nodes/13/params/axis", 99),
                _replace("/nodes/13/params/epsilon", -1.0),
            ],
            "invalid metadata: meta.nodes[13].params.axis: 99 is larger than 8",
            id="the-axis-before-the-epsilon",
        ),
        pytest.param(
            [
                _add("/nodes/13/params/zz", 1),
                _replace("/nodes/13/params/epsilon", 0.0),
            ],
            "invalid metadata: meta.nodes[13].params.epsilon: must be positive",
            id="the-epsilon-before-an-unknown-parameter",
        ),
        pytest.param(
            [
                _add("/nodes/12/params/zz", 1),
                _replace("/nodes/12/params/perm", [0, 0, 1]),
            ],
            "invalid metadata: meta.nodes[12].params.perm: is not a permutation",
            id="the-permutation-before-an-unknown-parameter",
        ),
        pytest.param(
            [
                _replace("/nodes/18/params/start", "x"),
                _replace("/nodes/18/params/step", 0),
            ],
            "invalid metadata: meta.nodes[18].params.start: "
            "expected a non-negative integer",
            id="the-slice-start-before-the-step",
        ),
        pytest.param(
            [
                _replace(
                    "/nodes/18/params/end", {"sym": 5, "mul": 1, "add": 0, "div": 1}
                ),
                _replace("/nodes/18/params/step", 0),
            ],
            "invalid metadata: meta.nodes[18].params.end: refers to unknown symbol 5",
            id="the-slice-end-before-the-step",
        ),
        pytest.param(
            [
                _add("/nodes/18/params/zz", 1),
                _replace("/nodes/18/params/step", 0),
            ],
            "invalid metadata: meta.nodes[18].params.step: must be at least 1",
            id="the-slice-step-before-an-unknown-parameter",
        ),
        pytest.param(
            [_add("/nodes/7/params/axis", 1)],
            _unknown_key("meta.nodes[7].params.axis"),
            id="parameters-for-an-operator-without-them",
        ),
        pytest.param(
            [_replace("/nodes/0/params/groups", True)],
            "invalid metadata: meta.nodes[0].params.groups: "
            "expected a non-negative integer",
            id="groups-true",
        ),
        pytest.param(
            [_replace("/nodes/12/params/perm", [0, 2, True])],
            "invalid metadata: meta.nodes[12].params.perm[2]: "
            "expected a non-negative integer",
            id="perm-true",
        ),
        pytest.param(
            [_replace("/nodes/1/inputs/0", {"value": True})],
            "invalid metadata: meta.nodes[1].inputs[0].value: "
            "expected a non-negative integer",
            id="input-value-true",
        ),
        # 参照の範囲・順序・個数 (読み込んだグラフの検証)
        pytest.param(
            [_replace("/outputs", [10_000])],
            "graph output refers to unknown value 10000",
            id="unknown-graph-output",
        ),
        pytest.param(
            [_replace("/nodes/0/inputs/1", {"tensor": 10_000})],
            'node 0 (conv2d "Conv.2"): input 1 refers to unknown tensor 10000',
            id="unknown-tensor",
        ),
        pytest.param(
            [
                _replace("/nodes/0/name", ""),
                _replace("/nodes/0/inputs/0", {"value": 10_000}),
            ],
            "node 0 (conv2d): input 0 refers to unknown value 10000",
            id="a-node-without-a-name",
        ),
        pytest.param(
            [_replace("/nodes/3/inputs/0", {"value": 5})],
            'node 3 (max_pool2d "MaxPool.24"): input 0 reads value 5 before it is '
            "produced (nodes must be in topological order)",
            id="a-value-not-yet-produced",
        ),
        pytest.param(
            [_replace("/nodes/0/inputs/1", {"value": 0})],
            'node 0 (conv2d "Conv.2"): input 1 of conv2d must be a tensor',
            id="a-weight-from-a-value",
        ),
        pytest.param(
            [_replace("/nodes/0/output", 10_000)],
            'node 0 (conv2d "Conv.2"): output refers to unknown value 10000',
            id="unknown-node-output",
        ),
        pytest.param(
            [_replace("/nodes/1/output", 1)],
            'node 1 (conv2d "Conv.10"): value 1 is written twice '
            "(values are single-assignment)",
            id="a-value-written-twice",
        ),
        pytest.param(
            [_remove("/nodes/14/inputs/1")],
            'node 14 (matmul "MatMul.56"): matmul takes 2 inputs, not 1',
            id="too-few-inputs",
        ),
        pytest.param(
            [_replace("/nodes/0/inputs", [])],
            'node 0 (conv2d "Conv.2"): conv2d takes 2 to 3 inputs, not 0',
            id="no-inputs",
        ),
        pytest.param(
            [_replace("/nodes/4/inputs", [])],
            'node 4 (concat "Concat.25"): concat takes at least 1 inputs, not 0',
            id="no-inputs-to-concatenate",
        ),
        pytest.param(
            [_replace("/nodes/26/inputs/1", {"tensor": 16})],
            "tensor 14 is never used",
            id="a-tensor-never-read",
        ),
        pytest.param(
            [_replace("/outputs", [0])],
            "graph output is the graph input",
            id="the-output-is-the-input",
        ),
        pytest.param(
            [_replace("/outputs", [34])],
            "value 35 is never used",
            id="a-value-never-read",
        ),
        pytest.param(
            [_replace("/nodes", [])],
            "value 0 is never used",
            id="no-nodes",
        ),
        pytest.param(
            [_replace("/values/0/shape/3", {"sym": 0, "mul": 2, "add": 0, "div": 2})],
            "graph input dimensions must be constants or plain symbols",
            id="an-input-dimension-that-is-not-a-plain-symbol",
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
    """読み込みの誤りは、Rust の読み手と同じ順に見つけ、同じ文で項目を名指しする。

    meta の誤りは FormatError、読み込んだグラフの参照・順序の誤りは GraphError。

    Args:
        patch: 変更の並び (誤りを 1 つ以上含む)。
        message: 最初に報告する誤りの文。

    """
    with pytest.raises(REJECTED) as e:
        _read(patch)
    assert str(e.value) == message
