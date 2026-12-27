"""`.mwk` の物理形式 (ヘッダ・meta・payload) とテンソルの詰め方の試験。"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from miwake_model_convert import mwk, schema
from miwake_model_convert.graph import Tensor

META = {"tensors": [], "kind": "test", "values": [1, 2.5, None], "name": "文字"}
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
    out[48:52] = bytes(4)
    struct.pack_into("<I", out, 48, mwk.crc32(bytes(out[:64])))
    return bytes(out)


def test_crc32_matches_the_standard_check_value() -> None:
    """CRC-32 は zlib と同じ (CRC-32/ISO-HDLC の検査値)。"""
    assert mwk.crc32(b"123456789") == 0xCBF43926
    assert mwk.crc32(b"") == 0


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
    with pytest.raises(mwk.FormatError, match="3.0 is not supported"):
        mwk.unpack(_patch_header(data, 4, "<I", 3))
    with pytest.raises(mwk.FormatError, match="1.0 is not supported"):
        mwk.unpack(_patch_header(data, 4, "<I", 1))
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
    with pytest.raises(mwk.FormatError, match="flags"):
        mwk.unpack(_patch_header(data, 56, "<Q", 1))
    with pytest.raises(mwk.FormatError, match="directory"):
        mwk.unpack(_patch_header(data, 24, "<Q", 128))


@pytest.mark.parametrize(
    ("meta_bytes", "message"),
    [
        (b"", "invalid metadata"),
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
        mwk._decode_json(meta_bytes)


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
    for t, back in zip(tensors, schema.read_tensors(entries, payload), strict=True):
        assert back.name == t.name
        assert back.array.dtype == t.array.dtype
        assert back.array.shape == t.array.shape
        assert back.array.tobytes() == t.array.tobytes()


@pytest.mark.parametrize(("dtype", "name"), [("<f2", "f16"), ("<f4", "f32")])
def test_pack_tensors_preserves_c_order_and_empty_shapes(dtype: str, name: str) -> None:
    """非連続の配列も C 順で詰め、空の次元とスカラーの形を区別する。

    Args:
        dtype: NumPy の型。
        name: 目録に書く型名。

    """
    matrix = np.arange(24, dtype=dtype).reshape(4, 6)
    matrix.flags.writeable = False
    arrays = [
        matrix[::-1, ::2],
        np.empty((2, 0, 3), dtype=dtype),
        np.asarray(-0.0, dtype=dtype),
        matrix.T,
        np.empty(0, dtype=dtype),
    ]
    tensors = [Tensor(str(i), a) for i, a in enumerate(arrays)]
    entries, payload = mwk.pack_tensors(tensors)
    expected = bytearray()
    for entry, t in zip(entries, tensors, strict=True):
        expected.extend(bytes(-len(expected) % 64))
        assert entry == {
            "name": t.name,
            "dtype": name,
            "shape": list(t.array.shape),
            "offset": len(expected),
            "length": t.array.nbytes,
        }
        expected.extend(t.array.tobytes(order="C"))
    assert isinstance(payload, bytes)
    assert payload == expected
    for t, back in zip(tensors, schema.read_tensors(entries, payload), strict=True):
        assert back.array.shape == t.array.shape
        assert back.array.tobytes() == t.array.tobytes()


def test_non_canonical_tensors_are_rejected() -> None:
    """位置・長さ・埋め草・型・末尾・値が規則に合わなければ、項目を名指しして拒む。"""
    entries, payload = mwk.pack_tensors(_tensors())
    bad_offset = [dict(e) for e in entries]
    bad_offset[1]["offset"] = 8
    with pytest.raises(mwk.FormatError, match="tensors.1.: offset must be 64 "):
        schema.read_tensors(bad_offset, payload)
    bad_length = [dict(e) for e in entries]
    bad_length[0]["length"] = 8
    with pytest.raises(
        mwk.FormatError, match="length is 8 bytes but the shape needs 6"
    ):
        schema.read_tensors(bad_length, payload)
    bad_dtype = [dict(e) for e in entries]
    bad_dtype[2]["dtype"] = "bf16"
    with pytest.raises(mwk.FormatError, match='unknown tensor dtype "bf16"'):
        schema.read_tensors(bad_dtype, payload)
    dirty = bytearray(payload)
    dirty[10] = 1
    with pytest.raises(mwk.FormatError, match="padding before the tensor is not zero"):
        schema.read_tensors(entries, bytes(dirty))
    with pytest.raises(mwk.FormatError, match="end at byte 132 .* has 133 bytes"):
        schema.read_tensors(entries, payload + b"\0")
    with pytest.raises(mwk.FormatError, match="runs past the end of the payload"):
        schema.read_tensors(entries, payload[:-1])
    # 有限でない値は、書くときだけでなく読むときも拒む
    nan = bytearray(payload)
    nan[64:68] = np.float32(np.nan).tobytes()
    with pytest.raises(mwk.FormatError, match=r"tensors\[1\]: contains a non-finite"):
        schema.read_tensors(entries, bytes(nan))


def test_only_finite_float_tensors_can_be_packed() -> None:
    """整数や有限でない値のテンソルは書かない。"""
    with pytest.raises(mwk.FormatError, match="unsupported dtype"):
        mwk.pack_tensors([Tensor("i", np.arange(3, dtype=np.int32))])
    for dtype in ("<f2", "<f4"):
        for value in (np.inf, -np.inf, np.nan):
            tensor = Tensor("n", np.asarray([1.0, value], dtype=dtype))
            with pytest.raises(
                mwk.FormatError, match="tensor 'n' contains a non-finite"
            ):
                mwk.pack_tensors([tensor])


def test_v2_sections_and_integrity() -> None:
    """Round-trip every section and reject changes even in alignment gaps."""
    meta = dict(META, tensors=[], recognition={"height": 48}, golden={}, provenance={})
    data = mwk.pack(meta, PAYLOAD)
    restored = mwk.unpack(data)
    assert (restored.major, restored.minor, restored.meta, restored.payload) == (
        2,
        0,
        meta,
        PAYLOAD,
    )
    assert struct.unpack_from("<IQ", data, 12) == (64, len(data))
    for i in range(len(data)):
        bad = bytearray(data)
        bad[i] ^= 1
        with pytest.raises(mwk.FormatError):
            mwk.unpack(bytes(bad))
    for i in range(len(data)):
        with pytest.raises(mwk.FormatError):
            mwk.unpack(data[:i])


@pytest.mark.parametrize(
    ("entry", "field", "value"),
    [
        (1, 0, 1),
        (0, 1, 4),
        (1, 2, 0xFFFFFFFFFFFFFFFF),
        (0, 3, 0xFFFFFFFFFFFFFF00),
        (2, 4, 7),
        (0, 6, 1),
        (0, 0, 99),
    ],
)
def test_v2_rejects_invalid_directory_with_valid_crc(
    entry: int, field: int, value: int
) -> None:
    """Valid CRCs do not bypass section bounds, uniqueness or required feature checks."""
    bad = bytearray(mwk.pack(dict(META, tensors=[]), PAYLOAD))
    layout = struct.Struct("<IIQQQII")
    pos = 64 + entry * layout.size
    record = list(layout.unpack_from(bad, pos))
    record[field] = value
    layout.pack_into(bad, pos, *record)
    struct.pack_into("<I", bad, 52, mwk.crc32(bad[64 : 64 + 3 * layout.size]))
    struct.pack_into("<I", bad, 48, 0)
    struct.pack_into("<I", bad, 48, mwk.crc32(bad[:64]))
    with pytest.raises(mwk.FormatError):
        mwk.unpack(bytes(bad))
