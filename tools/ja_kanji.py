"""Regenerate the Japanese OCR kanji list with the project's Python."""

import unicodedata
from pathlib import Path


def kanji() -> str:
    """Include JIS X 0213:2004 and Windows Japanese name variants.

    Returns:
        Unique ideographs in code point order.

    """
    chars = set()
    for codec in ("shift_jis_2004", "cp932"):
        for code in range(0x8100, 0xFD00):
            text = code.to_bytes(2).decode(codec, errors="ignore")
            if len(text) == 1 and unicodedata.name(text, "").startswith(
                ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
            ):
                chars.add(text)
    return "".join(sorted(chars))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "crates/miwake-ocr/src/ja_kanji.txt"
    chars = kanji()
    path.write_text(
        "".join(chars[i : i + 64] + "\n" for i in range(0, len(chars), 64)),
        encoding="utf-8",
        newline="\n",
    )
