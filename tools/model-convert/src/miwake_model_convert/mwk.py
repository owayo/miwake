"""`.mwk` の物理形式の読み書きと、グラフを meta と payload に書く処理。

物理形式は、64 バイトのヘッダ、セクション表、個別の JSON と 64 バイト境界の
重み。`unpack` は Rust の読み手 (crates/miwake-nn/src/format.rs) と同じ配置の
規則を確かめる。meta を読んでグラフにするのは `schema.read_model`。
"""

from __future__ import annotations

import json
import math
import re
import struct
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from miwake_model_convert.errors import InputError
from miwake_model_convert.graph import Graph, Tensor

MAGIC = b"MWK\0"
HEADER_LEN = 64
ALIGN = 64
FORMAT_MAJOR = 2
FORMAT_MINOR = 0

#: dtype の名前と numpy の型 (little-endian)。
DTYPES = {"f16": np.dtype("<f2"), "f32": np.dtype("<f4")}

#: メタデータの JSON の入れ子 (配列とオブジェクト) の深さの上限。この段の数の入れ子は
#: 読み手 (serde_json の既定) が拒む。
_MAX_JSON_DEPTH = 128
#: 読み手が JSON の整数を整数のまま読む範囲 (i64 の最小から u64 の最大まで)。
_I64_MIN = -(1 << 63)
_U64_MAX = (1 << 64) - 1
#: 対にならないサロゲート (Python の json は文字列に残す。読み手は拒む)。
_SURROGATE = re.compile("[\ud800-\udfff]")


class FormatError(InputError, ValueError):
    """壊れた、または対応しない `.mwk`。"""


def align_up(n: int) -> int:
    """`ALIGN` の倍数に切り上げる。

    Args:
        n: 値。

    Returns:
        `n` 以上で最小の `ALIGN` の倍数。

    """
    return (n + ALIGN - 1) // ALIGN * ALIGN


def crc32(data: bytes) -> int:
    """CRC-32 (IEEE 802.3、zlib と同じ) を計算する。

    Args:
        data: バイト列。

    Returns:
        CRC-32 の値。

    """
    return zlib.crc32(data) & 0xFFFFFFFF


# ---- 物理形式


#: v2 のヘッダ (64 バイト): magic、版 (major, minor)、ヘッダの長さ、ファイルの長さ、
#: セクション表の位置、セクションの数、セクション表の 1 項目の長さ、機能の印、
#: ヘッダの CRC、セクション表の CRC、予約。
_HEADER = struct.Struct("<4sIIIQQIIQIIQ")
#: ヘッダの CRC の位置。CRC は、この欄を 0 にしたヘッダで計算する。
_HEADER_CRC_AT = 48
#: セクション表の 1 項目: 種類、印、位置、保存した長さ、展開した長さ、CRC、予約。
_SECTION = struct.Struct("<IIQQQII")
#: セクションの印: 必須 (種類を知らない読み手は、ファイルを読めない)。
_FLAG_REQUIRED = 1
#: セクションの数の上限。
_MAX_SECTIONS = 64
#: 重みのほかのセクションの長さの合計の上限。
_MAX_METADATA_LEN = 64 << 20
#: 重みのセクションの長さの上限。
_MAX_WEIGHTS_LEN = 4 << 30

# セクションの種類 (個別に CRC を持つ)。番号は minor の版が変わっても変えない
_GRAPH = 1
_TENSORS = 2
_RECOGNITION = 3
_GOLDEN = 4
_PROVENANCE = 5
_WEIGHTS = 6
#: グラフのほかの JSON のセクションと、それを入れる meta の項目。
_FIELDS = {
    _TENSORS: "tensors",
    _RECOGNITION: "recognition",
    _GOLDEN: "golden",
    _PROVENANCE: "provenance",
}


def _json(value: Any) -> bytes:
    """メタデータの値を JSON の UTF-8 のバイト列にする。

    読み手が読めない JSON (NaN・無限大、対にならないサロゲート、f64 に入らない数、
    深すぎる入れ子) は書かない。書いたものを読み手と同じ規則で読み直して確かめる。

    Args:
        value: メタデータの値。

    Returns:
        JSON のバイト列。

    Raises:
        FormatError: 読み手が読めない JSON になる。

    """
    try:
        data = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (ValueError, RecursionError) as e:
        # NaN・無限大 (JSON にない) と、UTF-8 にできないサロゲート
        raise FormatError(f"the metadata cannot be written as JSON: {e}") from None
    try:
        _decode_json(data)
    except FormatError as e:
        raise FormatError(f"the metadata would not be readable: {e}") from None
    return data


def pack(meta: dict[str, Any], payload: bytes) -> bytes:
    """`.mwk` v2 のファイルを正準の順に書く。生の重み (行優先) は最後に置く。

    Args:
        meta: グラフの項目と、tensors・recognition・golden・provenance。
        payload: 重みのバイト列。

    Returns:
        ファイルのバイト列。

    Raises:
        FormatError: meta に tensors がない。

    """
    graph = {k: v for k, v in meta.items() if k not in _FIELDS.values()}
    sections = [(_GRAPH, _json(graph))]
    sections.extend(
        (kind, _json(meta[key])) for kind, key in _FIELDS.items() if key in meta
    )
    if "tensors" not in meta:
        raise FormatError("missing tensor directory")
    sections.append((_WEIGHTS, payload))
    return pack_sections(sections)


def pack_sections(sections: list[tuple[int, bytes]]) -> bytes:
    """セクションを並びの順に 64 バイト境界で詰め、ヘッダとセクション表を付ける。

    ヘッダ、セクション表と各セクションの CRC を計算する。セクションの中身は確かめない
    (`pack` が正準の中身を作る。試験は、保存されたバイト列を書き換えて組み直すのに
    使う)。

    Args:
        sections: セクションの種類と中身。重みのセクションは最後に置く。

    Returns:
        ファイルのバイト列。

    """
    directory = bytearray()
    offset = HEADER_LEN + _SECTION.size * len(sections)
    chunks = []
    for kind, section in sections:
        aligned = align_up(offset)
        chunks.extend((bytes(aligned - offset), section))
        directory.extend(
            _SECTION.pack(
                kind,
                _FLAG_REQUIRED,
                aligned,
                len(section),
                len(section),
                crc32(section),
                0,
            )
        )
        offset = aligned + len(section)
    header = bytearray(
        _HEADER.pack(
            MAGIC,
            FORMAT_MAJOR,
            FORMAT_MINOR,
            HEADER_LEN,
            offset,
            HEADER_LEN,
            len(sections),
            _SECTION.size,
            0,  # 機能の印
            0,  # ヘッダの CRC (下で入れる)
            crc32(directory),
            0,  # 予約
        )
    )
    struct.pack_into("<I", header, _HEADER_CRC_AT, crc32(header))
    return b"".join((header, directory, *chunks))


def _unpack_v2(data: bytes, minor: int) -> Container:
    """ヘッダとセクション表、各セクションを確かめ、meta と payload を取り出す (v2)。

    知らない optional のセクションも、位置・埋め草・CRC を確かめてから読み飛ばす。
    重みのセクションは最後でなければならない。

    Args:
        data: ファイルのバイト列 (magic と版は確かめてある)。
        minor: 版の minor。

    Returns:
        検証済みの区間。

    Raises:
        FormatError: 形式に合わない。

    """
    if len(data) < HEADER_LEN:
        raise FormatError("truncated v2 header")
    header = bytearray(data[:HEADER_LEN])
    # 先頭の magic と版は unpack が確かめてある
    size, length, directory, count, stride, features, checksum, toc_crc, reserved = (
        _HEADER.unpack(header)[3:]
    )
    struct.pack_into("<I", header, _HEADER_CRC_AT, 0)
    if crc32(header) != checksum:
        raise FormatError("header checksum mismatch")
    if (
        size != HEADER_LEN
        or directory != HEADER_LEN
        or length != len(data)
        or not 1 <= count <= _MAX_SECTIONS
        or stride != _SECTION.size
    ):
        raise FormatError("invalid v2 file length or directory")
    if features or reserved:
        raise FormatError("unsupported v2 header flags")
    end = HEADER_LEN + count * stride
    toc = data[HEADER_LEN:end]
    if len(toc) != count * stride or crc32(toc) != toc_crc:
        raise FormatError("directory checksum mismatch")
    seen = set()
    meta = {}
    payload = b""
    metadata_bytes = 0
    for kind, flags, offset, stored, decoded, check, reserved in _SECTION.iter_unpack(
        toc
    ):
        if kind in seen or flags & ~_FLAG_REQUIRED or reserved or stored != decoded:
            raise FormatError("duplicate or invalid section")
        seen.add(kind)
        if offset != align_up(end) or offset + stored > length or any(data[end:offset]):
            raise FormatError("invalid section bounds or padding")
        end = offset + stored
        if kind != _WEIGHTS:
            metadata_bytes += stored
            if metadata_bytes > _MAX_METADATA_LEN:
                raise FormatError("metadata exceeds size limit")
        elif stored > _MAX_WEIGHTS_LEN:
            raise FormatError("weight section exceeds size limit")
        raw = data[offset:end]
        if crc32(raw) != check:
            raise FormatError("section checksum mismatch")
        if kind == _WEIGHTS:
            if len(seen) != count or end != length:
                raise FormatError("weights must be last")
            payload = raw
        elif kind == _GRAPH:
            graph = _decode_json(raw)
            if not isinstance(graph, dict) or set(_FIELDS.values()) & graph.keys():
                raise FormatError("invalid graph section")
            meta.update(graph)
        elif kind in _FIELDS:
            meta[_FIELDS[kind]] = _decode_json(raw)
        elif flags & _FLAG_REQUIRED:
            raise FormatError("unsupported required section")
    if not {_GRAPH, _TENSORS, _WEIGHTS} <= seen or end != length:
        raise FormatError("missing required section or trailing bytes")
    return Container(FORMAT_MAJOR, minor, meta, payload)


@dataclass
class Container:
    """検証済みの区間。"""

    major: int
    minor: int
    meta: dict[str, Any]
    payload: bytes


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise FormatError(f"duplicate key {k!r} in the metadata")
        out[k] = v
    return out


def _no_constants(name: str) -> Any:
    raise FormatError(f"{name} is not valid JSON")


def _number_out_of_range(text: str) -> str:
    """F64 に入らない数の誤りの文を作る (長い数は先頭だけを文に入れる)。

    Args:
        text: JSON の数。

    Returns:
        誤りの文。

    """
    shown = text if len(text) <= 32 else f"{text[:24]}... ({len(text)} characters)"
    return f"invalid metadata: number out of range: {shown}"


def _json_float(text: str) -> float:
    """JSON の小数か指数のある数を、読み手と同じく f64 として読む。

    Args:
        text: JSON の数。

    Returns:
        最も近い f64 (小さすぎる数は 0)。

    Raises:
        FormatError: f64 に入らない (無限大になる)。

    """
    value = float(text)
    if math.isinf(value):
        raise FormatError(_number_out_of_range(text))
    return value


def _json_int(text: str) -> int | float:
    """JSON の整数を、読み手 (serde_json) と同じく 64 bit の整数か f64 として読む。

    u64 か i64 に入る整数は整数のまま、`-0` と、入らない整数は f64 にする (整数の
    欄では、メタデータの検査が拒む)。

    Args:
        text: JSON の整数。

    Returns:
        整数か f64。

    """
    if text == "-0":
        return -0.0
    # 20 文字を超える整数は 64 bit に入らない (int にすると桁の上限にもかかりうる)
    if len(text) <= 20:
        value = int(text)
        if _I64_MIN <= value <= _U64_MAX:
            return value
    return _json_float(text)


def _check_json_values(value: Any) -> None:
    """読み手が JSON として読めない値を拒む。

    入れ子 (配列とオブジェクト) は `_MAX_JSON_DEPTH` 段未満で、文字列 (キーを含む) に
    対にならないサロゲートを含まないこと。どちらも読み手の serde_json の既定の規則。

    Args:
        value: 読んだ JSON の値。

    Raises:
        FormatError: 入れ子が深すぎるか、対にならないサロゲートがある。

    """
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, str):
            strings = [item]
        elif isinstance(item, list | dict):
            if depth >= _MAX_JSON_DEPTH:
                raise FormatError("invalid metadata: recursion limit exceeded")
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
            strings = list(item) if isinstance(item, dict) else []
        else:
            continue
        for s in strings:
            found = _SURROGATE.search(s)
            if found:
                raise FormatError(
                    f"invalid metadata: lone surrogate \\u{ord(found.group()):04x} "
                    "in a string"
                )


def unpack(data: bytes) -> Container:
    """ファイルを検証し、meta と payload を取り出す。

    Args:
        data: ファイルのバイト列。

    Returns:
        検証済みの区間。

    Raises:
        FormatError: 形式に合わない。

    """
    if len(data) >= 4 and data[:4] != MAGIC:
        raise FormatError("not a .mwk model: the magic bytes do not match")
    if len(data) < 12:
        raise FormatError("truncated .mwk model")
    # 版はヘッダの CRC より先に見る (将来の major でヘッダの配置が変わっても、版が
    # 違うと報告するため)
    major, minor = struct.unpack_from("<II", data, 4)
    if major != FORMAT_MAJOR:
        raise FormatError(f"model format version {major}.{minor} is not supported")
    return _unpack_v2(data, minor)


def _decode_json(meta_bytes: bytes) -> Any:
    """メタデータの JSON を、読み手 (serde_json の既定) と同じ規則で読む。

    UTF-8 で、重複したキー、NaN・Infinity、f64 に入らない数、対にならないサロゲート、
    `_MAX_JSON_DEPTH` 段以上の入れ子を拒む。数は、u64 か i64 に入る整数は整数、ほかは
    f64 として読む (`-0` も f64)。

    Args:
        meta_bytes: JSON のバイト列。

    Returns:
        読んだ値。

    Raises:
        FormatError: 読み手が JSON として読めない。

    """
    try:
        value = json.loads(
            meta_bytes.decode("utf-8"),
            object_pairs_hook=_no_duplicates,
            parse_constant=_no_constants,
            parse_int=_json_int,
            parse_float=_json_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FormatError(f"invalid metadata: {e}") from None
    except RecursionError:
        # Python の json が読めないほど深い入れ子 (読み手の上限よりずっと深い)
        raise FormatError("invalid metadata: recursion limit exceeded") from None
    _check_json_values(value)
    return value


# ---- テンソル


def pack_tensors(tensors: list[Tensor]) -> tuple[list[dict[str, Any]], bytes]:
    """テンソルを ID の順に 64 バイト境界で詰め、meta の項目と payload を作る。

    Args:
        tensors: テンソル。

    Returns:
        meta の `tensors` の項目と、payload。

    Raises:
        FormatError: 対応しない型か、有限でない値がある。

    """
    entries = []
    chunks: list[bytes | memoryview] = []
    end = 0
    for t in tensors:
        dtype = next((k for k, v in DTYPES.items() if v == t.array.dtype), None)
        if dtype is None:
            raise FormatError(
                f"tensor {t.name!r} has an unsupported dtype {t.array.dtype}"
            )
        if not np.all(np.isfinite(t.array)):
            raise FormatError(f"tensor {t.name!r} contains a non-finite value")
        start = align_up(end)
        chunks.append(b"\0" * (start - end))
        # 結合まで配列を参照し、個別の bytes には複製しない。join は C 連続なら
        # 多次元のまま読めるので、空の次元で失敗する cast("B") は不要。
        blob = memoryview(np.ascontiguousarray(t.array, dtype=DTYPES[dtype]))
        entries.append(
            {
                "name": t.name,
                "dtype": dtype,
                "shape": [int(d) for d in t.array.shape],
                "offset": start,
                "length": blob.nbytes,
            }
        )
        chunks.append(blob)
        end = start + blob.nbytes
    return entries, b"".join(chunks)


# ---- グラフと meta


def _ref_json(ref: tuple[str, int]) -> dict[str, int]:
    return {ref[0]: ref[1]}


def graph_meta(graph: Graph) -> tuple[dict[str, Any], bytes]:
    """グラフを meta の項目と payload にする。

    Args:
        graph: グラフ。

    Returns:
        meta の項目 (symbols, values, tensors, nodes, inputs, outputs) と payload。

    """
    entries, payload = pack_tensors(graph.tensors)
    meta = {
        "symbols": [
            {"name": s.name, "min": s.min, "max": s.max, "multiple_of": s.multiple_of}
            for s in graph.symbols
        ],
        "values": [
            {"name": v.name, "shape": [d.to_json() for d in v.dims]}
            for v in graph.values
        ],
        "tensors": entries,
        "nodes": [
            {
                "name": n.name,
                "op": n.op,
                "inputs": [_ref_json(r) for r in n.inputs],
                "output": n.output,
                "params": n.params,
            }
            for n in graph.nodes
        ],
        "inputs": [graph.input],
        "outputs": [graph.output],
    }
    return meta, payload
