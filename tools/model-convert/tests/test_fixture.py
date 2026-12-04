"""Rust の試験が読む `.mwk` (crates/miwake-nn/tests/data/tiny.mwk) の試験。

ファイルは、試験用の小さなモデルをこの変換器で f16 にしたもの。変換器かモデルを
変えたら、`MIWAKE_UPDATE_FIXTURE=1` を付けてこの試験を実行し、作り直す。
"""

from __future__ import annotations

import os
from pathlib import Path

from miwake_model_convert import mwk
from miwake_model_convert.convert import Result
from miwake_model_convert.verify import verify

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "crates"
    / "miwake-nn"
    / "tests"
    / "data"
    / "tiny.mwk"
)


def test_fixture_matches_the_converter(
    tiny_f16: tuple[Result, Path], tiny_files: tuple[Path, Path]
) -> None:
    """置いてあるファイルは、いまの変換器で作るものと同じグラフと重みを持つ。

    Golden の値は ONNX Runtime の計算 (CPU の命令) で最後の桁が変わりうるので、
    バイト列では比べず、この環境の ONNX Runtime で照らす。

    Args:
        tiny_f16: f16 の変換の結果とファイル。
        tiny_files: ONNX と文字表。

    """
    result, _ = tiny_f16
    if os.environ.get("MIWAKE_UPDATE_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_bytes(result.data)
    stored = mwk.unpack(FIXTURE.read_bytes())
    fresh = mwk.unpack(result.data)
    for key in fresh.meta:
        if key != "golden":
            assert stored.meta[key] == fresh.meta[key], key
    assert stored.meta.keys() == fresh.meta.keys()
    assert stored.meta["golden"]["tolerance"] == fresh.meta["golden"]["tolerance"]
    assert stored.payload == fresh.payload
    assert verify(FIXTURE, *tiny_files, log=lambda _: None)
