"""試験の共通の準備。試験用の小さなモデルは一度だけ作って変換する。"""

from __future__ import annotations

from pathlib import Path

import pytest

import tiny
from miwake_model_convert.convert import Result, convert


@pytest.fixture(scope="session")
def tiny_files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """小さなモデルの ONNX と文字表を書く。

    Args:
        tmp_path_factory: 一時ディレクトリを作る。

    Returns:
        (ONNX のファイル, 文字表のファイル)。

    """
    return tiny.write(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(scope="session")
def tiny_f16(
    tiny_files: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Result, Path]:
    """小さなモデルを f16 で変換し、ファイルに書く。

    Args:
        tiny_files: ONNX と文字表。
        tmp_path_factory: 一時ディレクトリを作る。

    Returns:
        (変換の結果, `.mwk` のファイル)。

    """
    result = convert(*tiny_files, tiny.options(), log=lambda _: None)
    path = tmp_path_factory.mktemp("mwk") / "tiny.mwk"
    path.write_bytes(result.data)
    return result, path
