"""文字表からクラスの表を作る規則の試験。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from miwake_model_convert.charset import (
    BOM,
    CharsetError,
    classes_from_text,
    lines,
    read_charset,
)

FLAG = chr(0x1F1EF) + chr(0x1F1F5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("a", ["a"]),
        ("a\n", ["a"]),
        ("\n", [""]),
        ("a\n\n", ["a", ""]),
        ("a\r\nb\r\n", ["a", "b"]),
        # \n で終わらない最後の行も、末尾の \r を取り除く
        ("a\r\nb\r", ["a", "b"]),
        ("a\n\r", ["a", ""]),
        # 行の途中の \r は区切りではなく、末尾の \r は 1 つだけ取り除く
        ("a\rb\n", ["a\rb"]),
        ("a\r\r\nb", ["a\r", "b"]),
    ],
)
def test_lines_split_at_newlines(text: str, expected: list[str]) -> None:
    r"""行は `\n` で分け、各行の末尾の `\r` を 1 つ取り除く。

    Args:
        text: 本文。
        expected: 行。

    """
    assert lines(text) == expected


def test_classes_add_blank_and_space_and_keep_whole_lines() -> None:
    """先頭に blank、末尾に空白を足し、行全体を 1 つのクラスにする。"""
    labels, long_lines = classes_from_text(f"a\n\nあ\n{FLAG}\nb \n")
    assert labels == [None, "a", " ", "あ", FLAG, "b ", " "]
    assert long_lines == [4, 5]


def test_crlf_gives_the_same_classes_as_lf() -> None:
    """CRLF の文字表も LF と同じ表になる。"""
    assert classes_from_text("a\r\nb\r\n") == classes_from_text("a\nb\n")


def test_read_charset_drops_the_byte_order_mark_and_hashes_the_raw_bytes(
    tmp_path: Path,
) -> None:
    """先頭の BOM は取り除き、ハッシュは元のバイト列で取る。

    Args:
        tmp_path: 一時ディレクトリ。

    """
    raw = f"{BOM}a\nb{BOM}\r\n".encode()
    path = tmp_path / "bom.txt"
    path.write_bytes(raw)
    charset = read_charset(path)
    # 先頭のものだけが符号化の印で、行の途中のものは文字として残す
    assert charset.labels == [None, "a", f"b{BOM}", " "]
    assert charset.long_lines == [2]
    assert charset.sha256 == hashlib.sha256(raw).hexdigest()


def test_read_charset_rejects_invalid_utf8(tmp_path: Path) -> None:
    """UTF-8 として読めない文字表は使わない。

    Args:
        tmp_path: 一時ディレクトリ。

    """
    path = tmp_path / "latin1.txt"
    path.write_bytes(b"a\n\xe9\n")
    with pytest.raises(CharsetError, match="byte 2"):
        read_charset(path)
