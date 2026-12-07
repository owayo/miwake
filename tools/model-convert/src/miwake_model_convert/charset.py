r"""文字表 (1 行 1 クラスのテキスト) からクラスの表を作る。

PaddleOCR の CTC の表 `[blank] + 文字表の行 + [空白]` を、次の規則で作る。

- UTF-8 として読む。先頭の BOM は符号化の印なので取り除く
- 行は `\n` で分け、各行の末尾の `\r` を 1 つ取り除く。末尾の `\n` の後ろは行にしない
- 行全体を 1 つのクラスにする (国旗の絵文字のように 2 文字以上のこともある)。
  空の行は空白 (U+0020)。PaddleOCR では空の文字列だが、`.mwk` のクラスは空にできない
- 先頭に blank (ID 0)、末尾に空白 (U+0020) を足す

この規則は変換時に一度だけ適用し、結果の表をそのまま `.mwk` に書く。
読み手は表を加工しない。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from miwake_model_convert.errors import InputError, read_file

#: BOM (U+FEFF)。
BOM = chr(0xFEFF)


class CharsetError(InputError, ValueError):
    """文字表を UTF-8 として読めない。"""


@dataclass(frozen=True)
class Charset:
    """クラスの表。`labels[0]` は blank (None)。"""

    labels: list[str | None]
    sha256: str
    #: 2 文字以上のクラスになった行の番号 (1 始まり)。
    long_lines: list[int]


def lines(text: str) -> list[str]:
    r"""本文を行に分ける。

    `\n` で分け、各行の末尾の `\r` を 1 つ取り除く。末尾の `\n` の後ろは行にしない。

    Args:
        text: 本文。

    Returns:
        行の並び (改行を含まない)。

    """
    parts = text.split("\n")
    if parts[-1] == "":
        parts.pop()
    return [p.removesuffix("\r") for p in parts]


def classes_from_text(text: str) -> tuple[list[str | None], list[int]]:
    """文字表の本文 (BOM を除いたもの) からクラスの表を作る。

    Args:
        text: 文字表の本文。

    Returns:
        (クラスの表, 2 文字以上のクラスになった行の番号 (1 始まり))。

    """
    labels: list[str | None] = [None]
    long_lines = []
    for number, line in enumerate(lines(text), start=1):
        labels.append(line or " ")
        if len(line) > 1:
            long_lines.append(number)
    labels.append(" ")
    return labels, long_lines


def read_charset(path: Path) -> Charset:
    """文字表のファイルを読む。

    ファイルを読めなければ `FileAccessError` になる。

    Args:
        path: 文字表のファイル。

    Returns:
        クラスの表と、ファイルの SHA-256。

    Raises:
        CharsetError: UTF-8 として読めない。

    """
    raw = read_file(path)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise CharsetError(f"{path.name} is not UTF-8 (byte {e.start})") from None
    labels, long_lines = classes_from_text(text.removeprefix(BOM))
    return Charset(labels, hashlib.sha256(raw).hexdigest(), long_lines)
