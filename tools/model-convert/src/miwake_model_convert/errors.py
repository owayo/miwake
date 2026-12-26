"""利用者に報告する誤りの型と、ファイルの読み書き。

`InputError` の派生は、利用者が渡したもの (ファイル・モデル・文字表・オプション) を
扱えないことを表す。コマンドラインは、これを `error: ...` の 1 行と終了コード 2 で
報告する。ほかの例外は変換器の中の誤り (バグ) なので、捕まえずにトレースバックの
まま出す。

- `FileAccessError`: ファイルを読めないか、書けない (`read_file`・`write_file`)
- `OnnxRuntimeError`: ONNX Runtime がモデルを受け付けないか、実行に失敗した (`ortexec`)
- `ConversionError` (`onnx_import`): ONNX のモデルとして読めないか、変換できない
- `CharsetError` (`charset`): 文字表を UTF-8 として読めない
- `FormatError` (`mwk`): `.mwk` が壊れているか、対応しない
- `GraphError` (`graph`): グラフが規則に合わない

例外は、ファイルを開く所、ONNX を読む所、ONNX Runtime を呼ぶ所で、その失敗だけを捕まえて
これらの型に変える。
"""

from __future__ import annotations

import errno
import os
from contextlib import suppress
from pathlib import Path
from uuid import uuid4


class InputError(Exception):
    """利用者が渡したものを扱えない。"""


class FileAccessError(InputError):
    """ファイルを読めないか、書けない (存在しない、ディレクトリ、権限が無い、など)。"""


class OnnxRuntimeError(InputError):
    """ONNX Runtime がモデルを受け付けないか、実行に失敗した。"""


def first_line(error: BaseException) -> str:
    """例外の文の先頭の行を返す。

    Args:
        error: 例外。

    Returns:
        先頭の行 (文が空なら型の名前)。

    """
    text = str(error).strip()
    return text.splitlines()[0] if text else type(error).__name__


def _name(path: Path) -> str:
    return path.name or str(path)


def _reason(path: Path, error: OSError) -> str:
    """ファイルを開けなかった理由を、OS によらない英語の文にする。

    Windows はディレクトリを開くと PermissionError に、Linux は IsADirectoryError に
    なるので、ディレクトリはどちらも同じ文にする。Windows の API の誤りの文は表示の
    言語で書かれるので、errno があれば C の実行時ライブラリの文 (英語) を使う。

    Args:
        path: 開こうとしたファイル。
        error: 例外。

    Returns:
        理由。

    """
    if path.is_dir():
        return os.strerror(errno.EISDIR)
    if error.errno is not None:
        return os.strerror(error.errno)
    return first_line(error)


def read_file(path: Path) -> bytes:
    """ファイルを読む。

    Args:
        path: ファイル。

    Returns:
        中身。

    Raises:
        FileAccessError: 読めない。

    """
    try:
        return path.read_bytes()
    except OSError as e:
        raise FileAccessError(
            f"cannot read {_name(path)}: {_reason(path, e)}"
        ) from None


def write_file(path: Path, data: bytes) -> None:
    """ディレクトリが無ければ作り、書き終えてから出力先を置き換える。

    Args:
        path: ファイル。
        data: 中身。

    Raises:
        FileAccessError: ディレクトリを作れないか、書けない。

    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise FileAccessError(
            f"cannot create the directory of {_name(path)}: {_reason(path.parent, e)}"
        ) from None
    try:
        target = path.resolve() if path.is_symlink() else path
        temporary = target.parent / f".miwake-{uuid4().hex}.tmp"
        # 排他作成に失敗したら、同名のファイルは消さない。
        stream = temporary.open("xb")
        try:
            with stream:
                if target.exists():
                    if not target.is_file() or not os.access(target, os.W_OK):
                        raise PermissionError(errno.EACCES, "cannot overwrite")
                    temporary.chmod(target.stat().st_mode & 0o777)
                stream.write(data)
                # 容量不足が同期時に分かった場合も、以前のモデルを残す。
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(target)
        except BaseException:
            # 後始末の失敗で書き込みや置換のエラーを隠さない。
            with suppress(OSError):
                temporary.unlink()
            raise
    except OSError as e:
        raise FileAccessError(
            f"cannot write {_name(path)}: {_reason(path, e)}"
        ) from None
