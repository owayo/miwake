"""`.mwk` の物理形式 (ヘッダ・meta・payload) とテンソルの詰め方の試験。"""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from miwake_model_convert import mwk
from miwake_model_convert.graph import Tensor

META = {"kind": "test", "values": [1, 2.5, None], "name": "文字"}
PAYLOAD = bytes(range(70))


def _patch_header(data: bytes, offset: int, fmt: str, *values: int) -> bytes:
    """ヘッダの欄を書き換え、ヘッダの CRC を計算し直す。

    Args:
        data: ファイルのバイト列。
        offset: 欄の位置。
        fmt: `struct` の書式。
        *values: 書く値。

    Returns:
        書き換えたバイト列。

    """
    out = bytearray(data)
    struct.pack_into(fmt, out, offset, *values)
    out[12:16] = bytes(4)
    struct.pack_into("<I", out, 12, mwk.crc32(bytes(out[:64])))
    return bytes(out)


def test_crc32_matches_the_standard_check_value() -> None:
    """CRC-32 は zlib と同じ (CRC-32/ISO-HDLC の検査値)。"""
    assert mwk.crc32(b"123456789") == 0xCBF43926
    assert mwk.crc32(b"") == 0


def test_pack_writes_the_canonical_layout() -> None:
    """Meta は 64 から、payload は meta の直後の 64 バイト境界から始まる。"""
    data = mwk.pack(META, PAYLOAD)
    assert data[:4] == b"MWK\0"
    assert struct.unpack_from("<II", data, 4) == (1, 0)
    meta_offset, meta_len, data_offset, data_len = struct.unpack_from("<QQQQ", data, 16)
    meta_crc, data_crc = struct.unpack_from("<II", data, 48)
    assert meta_offset == 64
    assert data_offset == mwk.align_up(64 + meta_len)
    assert data_offset % 64 == 0
    assert len(data) == data_offset + data_len
    assert data_len == len(PAYLOAD)
    meta_bytes = data[64 : 64 + meta_len]
    # 空白のない UTF-8 の JSON (ASCII に逃がさない)
    assert meta_bytes == json.dumps(
        META, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    assert not any(data[64 + meta_len : data_offset])
    assert meta_crc == mwk.crc32(meta_bytes)
    assert data_crc == mwk.crc32(PAYLOAD)
    assert data[56:64] == bytes(8)


def test_unpack_returns_what_was_packed() -> None:
    """読み直すと、同じ meta と payload になる。"""
    c = mwk.unpack(mwk.pack(META, PAYLOAD))
    assert (c.major, c.minor) == (1, 0)
    assert c.meta == META
    assert c.payload == PAYLOAD


def test_every_truncation_and_single_bit_flip_is_rejected() -> None:
    """どこを切り詰めても、どの 1 ビットを反転しても、読まずに止まる。"""
    data = mwk.pack(META, PAYLOAD)
    for n in range(len(data)):
        with pytest.raises(mwk.FormatError):
            mwk.unpack(data[:n])
    with pytest.raises(mwk.FormatError, match="length"):
        mwk.unpack(data + b"\0")
    for i in range(len(data)):
        for bit in range(8):
            bad = bytearray(data)
            bad[i] ^= 1 << bit
            with pytest.raises(mwk.FormatError):
                mwk.unpack(bytes(bad))


def test_versions() -> None:
    """新しい minor は読み、違う major はヘッダの CRC より先に報告する。"""
    data = mwk.pack(META, PAYLOAD)
    assert mwk.unpack(_patch_header(data, 8, "<I", 7)).minor == 7
    with pytest.raises(mwk.FormatError, match="2.0 is not supported"):
        mwk.unpack(_patch_header(data, 4, "<I", 2))
    # CRC を直さなくても、版の違いが先に分かる
    bad = bytearray(data)
    bad[4] = 0
    with pytest.raises(mwk.FormatError, match="0.0 is not supported"):
        mwk.unpack(bytes(bad))
    with pytest.raises(mwk.FormatError, match="magic"):
        mwk.unpack(b"MWX\0" + data[4:])


def test_non_canonical_headers_are_rejected() -> None:
    """CRC が合っていても、予約領域や区間の位置が規則に合わなければ拒む。"""
    data = mwk.pack(META, PAYLOAD)
    with pytest.raises(mwk.FormatError, match="reserved"):
        mwk.unpack(_patch_header(data, 56, "<Q", 1))
    with pytest.raises(mwk.FormatError, match="metadata must start at 64"):
        mwk.unpack(_patch_header(data, 16, "<Q", 128))
    # payload を 64 バイト後ろにずらしても、正準の位置でなければ拒む
    (data_offset,) = struct.unpack_from("<Q", data, 32)
    shifted = data[:data_offset] + bytes(64) + data[data_offset:]
    with pytest.raises(mwk.FormatError, match="first 64-byte boundary"):
        mwk.unpack(_patch_header(shifted, 32, "<Q", data_offset + 64))


@pytest.mark.parametrize(
    ("meta_bytes", "message"),
    [
        (b"", "must not be empty"),
        (b'{"a":1,"a":2}', "duplicate key"),
        (b'{"a":{"b":1,"b":1}}', "duplicate key"),
        (b'{"a":NaN}', "not valid JSON"),
        (b'{"a":-Infinity}', "not valid JSON"),
        (b'{"a":', "invalid metadata"),
        (b'{"a":"\xff"}', "invalid metadata"),
    ],
)
def test_metadata_must_be_strict_json(meta_bytes: bytes, message: str) -> None:
    """Meta は重複したキーも NaN もない UTF-8 の JSON。

    Args:
        meta_bytes: meta のバイト列。
        message: エラーの文に含まれる語句。

    """
    with pytest.raises(mwk.FormatError, match=message):
        mwk.unpack(mwk.frame(meta_bytes, b""))


def test_pack_refuses_non_finite_numbers() -> None:
    """NaN は JSON に書けない。"""
    with pytest.raises(ValueError, match="JSON compliant"):
        mwk.pack({"a": float("nan")}, b"")


def _tensors() -> list[Tensor]:
    return [
        Tensor("a", np.arange(3, dtype="<f2")),
        Tensor("b", np.full((2, 3), -1.5, dtype="<f4")),
        Tensor("c", np.asarray(2.5, dtype="<f4")),
    ]


def test_tensors_are_packed_in_order_at_64_byte_boundaries() -> None:
    """テンソルは ID の順に 64 バイト境界から詰め、読み直すと同じ値になる。"""
    tensors = _tensors()
    entries, payload = mwk.pack_tensors(tensors)
    assert [e["offset"] for e in entries] == [0, 64, 128]
    assert [e["length"] for e in entries] == [6, 24, 4]
    assert [e["dtype"] for e in entries] == ["f16", "f32", "f32"]
    assert [e["shape"] for e in entries] == [[3], [2, 3], []]
    assert len(payload) == 132
    assert not any(payload[6:64]) and not any(payload[88:128])
    for t, back in zip(tensors, mwk.unpack_tensors(entries, payload), strict=True):
        assert back.name == t.name
        assert back.array.dtype == t.array.dtype
        assert back.array.shape == t.array.shape
        assert back.array.tobytes() == t.array.tobytes()


def test_non_canonical_tensors_are_rejected() -> None:
    """位置・長さ・埋め草・型・末尾が規則に合わなければ拒む。"""
    entries, payload = mwk.pack_tensors(_tensors())
    bad_offset = [dict(e) for e in entries]
    bad_offset[1]["offset"] = 8
    with pytest.raises(mwk.FormatError, match="canonically"):
        mwk.unpack_tensors(bad_offset, payload)
    bad_length = [dict(e) for e in entries]
    bad_length[0]["length"] = 8
    with pytest.raises(mwk.FormatError, match="canonically"):
        mwk.unpack_tensors(bad_length, payload)
    bad_dtype = [dict(e) for e in entries]
    bad_dtype[2]["dtype"] = "bf16"
    with pytest.raises(mwk.FormatError, match="dtype"):
        mwk.unpack_tensors(bad_dtype, payload)
    dirty = bytearray(payload)
    dirty[10] = 1
    with pytest.raises(mwk.FormatError, match="padding"):
        mwk.unpack_tensors(entries, bytes(dirty))
    with pytest.raises(mwk.FormatError, match="after the last tensor"):
        mwk.unpack_tensors(entries, payload + b"\0")
    with pytest.raises(mwk.FormatError, match="runs past"):
        mwk.unpack_tensors(entries, payload[:-1])


def test_only_finite_float_tensors_can_be_packed() -> None:
    """整数や有限でない値のテンソルは書かない。"""
    with pytest.raises(mwk.FormatError, match="unsupported dtype"):
        mwk.pack_tensors([Tensor("i", np.arange(3, dtype=np.int32))])
    with pytest.raises(mwk.FormatError, match="non-finite"):
        mwk.pack_tensors([Tensor("n", np.asarray([1.0, np.inf], dtype="<f4"))])
