"""標準出力の読み手が先に閉じても、変換と検証を最後まで実行する。"""

import os
import subprocess
import sys
from pathlib import Path

import onnx
import pytest

from miwake_model_convert import mwk
from miwake_model_convert.convert import Result
from miwake_model_convert.verify import verify
from test_detection import db_model


def _closed_pipe(
    *args: str | Path, unbuffered: bool = True
) -> subprocess.CompletedProcess[bytes]:
    # 子の起動前に読み手を閉じ、出力との競合を避ける。
    reader, writer = os.pipe()
    os.close(reader)
    with os.fdopen(writer, "wb") as pipe:
        return subprocess.run(
            [sys.executable, "-m", "miwake_model_convert", *args],
            env={**os.environ, "PYTHONUNBUFFERED": "1" if unbuffered else ""},
            stdout=pipe,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )


@pytest.mark.parametrize("unbuffered", [False, True])
def test_verify_reports_mismatch(
    tiny_f16: tuple[Result, Path], tmp_path: Path, unbuffered: bool
) -> None:
    """終了時の flush と、検証中の書き込みのどちらで切れても、不一致は 1。"""
    container = mwk.unpack(tiny_f16[0].data)
    container.meta["golden"]["records"][1]["top2"][3][0][1] += 0.01
    path = tmp_path / "changed.mwk"
    path.write_bytes(mwk.pack(container.meta, container.payload))
    result = _closed_pipe("verify", path, unbuffered=unbuffered)
    assert (result.returncode, result.stderr) == (1, b"")


@pytest.mark.parametrize("writable", [True, False])
def test_convert_writes_model_or_reports_error(
    tiny_files: tuple[Path, Path], tmp_path: Path, writable: bool
) -> None:
    """進捗を表示できなくてもファイルを書き、書けなければ 2 を返す。"""
    model, charset = tiny_files
    output = tmp_path / "out.mwk"
    if not writable:
        output.mkdir()
    result = _closed_pipe(
        "convert",
        model,
        "--charset",
        charset,
        "-o",
        output,
        "--license",
        "MIT",
        "--golden-widths",
        "8,32,64",
    )
    if writable:
        assert (result.returncode, result.stderr) == (0, b"")
        assert verify(output, model, charset)
    else:
        assert result.returncode == 2
        assert result.stderr.startswith(b"error: cannot write out.mwk:")
        assert len(result.stderr.splitlines()) == 1


def test_convert_detection_writes_model(tmp_path: Path) -> None:
    """検出モデルも、進捗を表示できなくても最後まで変換する。"""
    model = tmp_path / "db.onnx"
    output = tmp_path / "db.mwk"
    onnx.save(db_model(), model)
    result = _closed_pipe("convert-detection", model, "-o", output, "--license", "MIT")
    assert (result.returncode, result.stderr) == (0, b"")
    assert verify(output, model)


def test_help_exits_quietly() -> None:
    """ヘルプは読み手がいなければ、何も表示せず成功する。"""
    result = _closed_pipe("--help")
    assert (result.returncode, result.stderr) == (0, b"")
