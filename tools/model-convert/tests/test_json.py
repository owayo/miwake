"""メタデータの JSON の読み方 (Rust の読み手の serde_json と同じ規則) の試験。

JSON の文字列の違いの表 (crates/miwake-nn/tests/data/metadata-json-cases.json) は
Rust の試験と共有する。各行は、`tiny.mwk` に保存されている JSON のセクションの
バイト列で `find` にちょうど 1 か所当たる所を `replace` (UTF-8) か `replace_hex`
(16 進のバイト列) に置き換え、読み込みが `accept` のとおりに通るか拒まれるかを
確かめる。
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest

from miwake_model_convert import mwk, schema
from miwake_model_convert.cli import main
from miwake_model_convert.graph import GraphError

#: Rust の試験と共有するファイルの場所。
DATA = Path(__file__).resolve().parents[3] / "crates" / "miwake-nn" / "tests" / "data"
#: 変換器が試験用の小さなモデルから作ったファイル。
TINY = DATA / "tiny.mwk"
#: JSON の文字列の違いの表。
CASES: list[dict[str, Any]] = json.loads(
    (DATA / "metadata-json-cases.json").read_text(encoding="utf-8")
)
#: 読み込みを拒むときの例外。
REJECTED = (mwk.FormatError, GraphError)
#: 重みのセクションの種類。
_WEIGHTS = 6


def _sections(data: bytes) -> list[tuple[int, bytes]]:
    """ファイルのセクション表を読み、セクションの種類と中身を並びの順に返す。

    Args:
        data: ファイルのバイト列。

    Returns:
        セクションの種類と、保存されている中身のバイト列。

    """
    count = struct.unpack_from("<I", data, 32)[0]
    entry = struct.Struct("<IIQQQII")
    out = []
    for i in range(count):
        kind, _, offset, stored, _, _, _ = entry.unpack_from(data, 64 + i * entry.size)
        out.append((kind, data[offset : offset + stored]))
    return out


def _replacement(case: dict[str, Any]) -> bytes:
    """表の行の置き換えのバイト列を返す。

    Args:
        case: 表の行。

    Returns:
        `replace` の UTF-8 か、`replace_hex` のバイト列。

    """
    if "replace" in case:
        return case["replace"].encode("utf-8")
    return bytes.fromhex(case["replace_hex"])


def _replace_once(find: bytes, replace: bytes) -> bytes:
    """`tiny.mwk` の JSON のセクションで、`find` にちょうど 1 か所当たる所を置き換える。

    Args:
        find: 探すバイト列。
        replace: 置き換えるバイト列。

    Returns:
        CRC を計算し直したファイルのバイト列。

    """
    sections = _sections(TINY.read_bytes())
    hits = [
        (s, at)
        for s, (kind, body) in enumerate(sections)
        if kind != _WEIGHTS
        for at in range(len(body))
        if body.startswith(find, at)
    ]
    assert len(hits) == 1, f"{find!r} must occur exactly once"
    s, at = hits[0]
    kind, body = sections[s]
    sections[s] = (kind, body[:at] + replace + body[at + len(find) :])
    return mwk.pack_sections(sections)


def test_the_cases_have_distinct_ids() -> None:
    """表の行の名前 (試験の名前になる) は重ならない。"""
    ids = [case["id"] for case in CASES]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("case", [pytest.param(c, id=c["id"]) for c in CASES])
def test_the_shared_metadata_json_cases_load_as_listed(case: dict[str, Any]) -> None:
    """表の各行の読み込みは、Rust の読み手と同じく通るか拒まれる。

    Args:
        case: 表の行。

    """
    data = _replace_once(case["find"].encode("utf-8"), _replacement(case))
    if case["accept"]:
        schema.read_model(mwk.unpack(data))
    else:
        with pytest.raises(REJECTED):
            schema.read_model(mwk.unpack(data))


def _case(case_id: str) -> bytes:
    """共有の表の行の置き換えを当てたファイルを返す。

    Args:
        case_id: 行の名前。

    Returns:
        ファイルのバイト列。

    """
    case = next(c for c in CASES if c["id"] == case_id)
    return _replace_once(case["find"].encode("utf-8"), _replacement(case))


@pytest.mark.parametrize(
    ("case_id", "message", "raw"),
    [
        # -0 は JSON としては読める (浮動小数点数の -0.0)。整数の欄でメタデータの
        # 検査が拒む
        (
            "blank-negative-zero",
            "invalid metadata: meta.recognition.output.blank: "
            "expected a non-negative integer",
            '"blank": -0.0',
        ),
        (
            "seed-negative-zero",
            "invalid metadata: meta.golden.records[0].seed: "
            "expected a non-negative integer",
            '"seed": -0.0',
        ),
        # 読み手が JSON として読めない
        ("provenance-number-above-f64", "invalid metadata: number out of range", None),
        (
            "top-level-integer-of-401-digits",
            "invalid metadata: number out of range",
            None,
        ),
        (
            "provenance-lone-surrogate",
            "invalid metadata: lone surrogate \\ud800 in a string",
            None,
        ),
    ],
)
def test_the_cli_reads_json_like_the_reader(
    case_id: str,
    message: str,
    raw: str | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Issue の 5 つのファイルを、inspect と verify は `error: ...` で拒む。

    `inspect --json` は、読み手が JSON として読めないファイルを同じく拒み、JSON と
    して読めるファイル (-0) は、読み手と同じ値 (-0.0) で表示する。

    Args:
        case_id: 共有の表の行。
        message: エラーの文 (の始め)。
        raw: `inspect --json` が表示する値 (JSON として読めないなら None)。
        tmp_path: 一時ディレクトリ。
        capsys: 標準出力と標準エラーを捕まえる。

    """
    path = tmp_path / f"{case_id}.mwk"
    path.write_bytes(_case(case_id))
    for command in ("inspect", "verify"):
        assert main([command, str(path)]) == 2, command
        out, err = capsys.readouterr()
        assert out == "", command
        assert err.startswith(f"error: {message}"), (command, err)
    code = main(["inspect", str(path), "--json"])
    out, err = capsys.readouterr()
    if raw is None:
        assert code == 2
        assert (out, err.startswith(f"error: {message}")) == ("", True), err
    else:
        assert (code, err) == (0, "")
        assert raw in out


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("0", 0),
        ("-0", -0.0),
        ("-0.0", -0.0),
        ("1e2", 100.0),
        ("18446744073709551615", (1 << 64) - 1),
        ("18446744073709551616", float(1 << 64)),
        ("-9223372036854775808", -(1 << 63)),
        ("-9223372036854775809", -float(1 << 63)),
        ("1" + "0" * 308, 1e308),
        ("1e-400", 0.0),
    ],
)
def test_numbers_are_read_as_64_bit_integers_or_f64(text: str, value: float) -> None:
    """数は読み手と同じく、u64 か i64 に入る整数は整数、ほかは f64 として読む。

    `-0` は浮動小数点数の -0.0 (整数の欄では、メタデータの検査が拒む)。

    Args:
        text: JSON の数。
        value: 読んだ値。

    """
    read = mwk._decode_json(f"[{text}]".encode())[0]
    assert type(read) is type(value)
    assert read == value
    assert math.copysign(1, read) == math.copysign(1, value)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        # Python の int にすると桁の上限 (4300 桁) にかかる長さの整数
        ("[1" + "0" * 5000 + "]", "number out of range"),
        # Python の json では深すぎて RecursionError になる入れ子
        ("[" * 100_000 + "]" * 100_000, "recursion limit exceeded"),
        ("[" * 128 + "]" * 128, "recursion limit exceeded"),
    ],
)
def test_json_that_python_cannot_hold_is_a_format_error(
    text: str, message: str
) -> None:
    """Python の json が ValueError や RecursionError にする入力も、FormatError で拒む。

    Args:
        text: JSON。
        message: エラーの文に含まれる語句。

    """
    with pytest.raises(mwk.FormatError, match=message):
        mwk._decode_json(text.encode())


def test_127_levels_of_nesting_are_read() -> None:
    """入れ子は 127 段まで読む (読み手の serde_json と同じ)。"""
    value = mwk._decode_json(("[" * 127 + "]" * 127).encode())
    depth = 0
    while isinstance(value, list):
        depth += 1
        value = value[0] if value else None
    assert depth == 127


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (10**400, "number out of range"),
        (-(10**400), "number out of range"),
        (json.loads("[" * 127 + "]" * 127), "recursion limit exceeded"),
        ("\ud800", "surrogate"),
        (float("nan"), "JSON compliant"),
        (float("inf"), "JSON compliant"),
    ],
)
def test_pack_writes_only_json_the_reader_can_read(value: Any, message: str) -> None:
    """Pack は、読み手が JSON として読めないメタデータを書かない。

    最上位の知らないキー (読み手が無視する場所) に置いても書かない。

    Args:
        value: メタデータに入れる値。
        message: エラーの文に含まれる語句。

    """
    container = mwk.unpack(TINY.read_bytes())
    meta = dict(container.meta, extra=value)
    with pytest.raises(mwk.FormatError, match=message):
        mwk.pack(meta, container.payload)
