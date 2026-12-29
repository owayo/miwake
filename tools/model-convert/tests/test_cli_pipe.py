"""標準出力の読み手が先に閉じても、変換と検証を最後まで実行する。"""

import os
import re
import subprocess
import sys
from pathlib import Path

import onnx
import pytest

from miwake_model_convert import mwk
from miwake_model_convert.convert import Result
from miwake_model_convert.verify import verify
from test_detection import db_model


# 一部の Linux ランナーでは、セッション作成前に機器の検出が出す警告が混ざる。
# パイプの切断や変換器のエラーと区別し、この 1 種類の警告だけを試験の比較から外す。
_PCI_WARNING = re.compile(
    rb"(?:\x1b\[[0-9;]*m)?\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+ "
    rb"\[W:onnxruntime:Default, device_discovery\.cc:\d+ GetPciBusId\] "
    rb'Skipping pci_bus_id for PCI path at "[^"]+" because filename "[^"]+" '
    rb"did not match expected pattern of "
    + re.escape(b"[0-9a-f]+:[0-9a-f]+:[0-9a-f]+[.][0-9a-f]+")
    + rb"(?:\x1b\[[0-9;]*m)?\r?\n"
)


def _cli_stderr(stderr: bytes) -> bytes:
    return b"".join(
        line
        for line in stderr.splitlines(keepends=True)
        if not _PCI_WARNING.fullmatch(line)
    )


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


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_device_warning_keeps_other_diagnostics(color: bool, ending: bytes) -> None:
    """機器の有無にかかわらず、パイプのエラーや例外などの余分な出力は見落とさない。"""
    warning = (
        b"2026-01-01 00:00:00.123456789 [W:onnxruntime:Default, "
        b"device_discovery.cc:95 GetPciBusId] Skipping pci_bus_id for PCI path "
        b'at "/sys/devices/example" because filename "example" did not match '
        b"expected pattern of [0-9a-f]+:[0-9a-f]+:[0-9a-f]+[.][0-9a-f]+"
    )
    if color:
        warning = b"\x1b[0;93m" + warning + b"\x1b[m"
    warning += ending
    error = b"error: cannot write out.mwk: example\n"
    assert _cli_stderr(warning) == b""
    assert _cli_stderr(warning + error + warning) == error
    for other in (
        b"Traceback (most recent call last):\n",
        b"BrokenPipeError: [Errno 32] Broken pipe\n",
        warning.replace(b"[W:", b"[E:"),
        warning.replace(b"GetPciBusId", b"OtherWarning"),
        b"error: unexpected message\n",
        b"unexpected prefix " + warning,
        warning.removesuffix(ending) + b" unexpected suffix" + ending,
        b"\n",
    ):
        assert _cli_stderr(warning + other + error) == other + error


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
    assert (result.returncode, _cli_stderr(result.stderr)) == (1, b"")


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
        assert (result.returncode, _cli_stderr(result.stderr)) == (0, b"")
        assert verify(output, model, charset)
    else:
        assert result.returncode == 2
        diagnostics = _cli_stderr(result.stderr)
        assert diagnostics.startswith(b"error: cannot write out.mwk:")
        assert len(diagnostics.splitlines()) == 1


def test_convert_detection_writes_model(tmp_path: Path) -> None:
    """検出モデルも、進捗を表示できなくても最後まで変換する。"""
    model = tmp_path / "db.onnx"
    output = tmp_path / "db.mwk"
    onnx.save(db_model(), model)
    result = _closed_pipe("convert-detection", model, "-o", output, "--license", "MIT")
    assert (result.returncode, _cli_stderr(result.stderr)) == (0, b"")
    assert verify(output, model)


def test_help_exits_quietly() -> None:
    """ヘルプは読み手がいなければ、何も表示せず成功する。"""
    result = _closed_pipe("--help")
    assert (result.returncode, result.stderr) == (0, b"")
