"""`.mwk` の物理形式と meta の読み書き。

物理形式は、64 バイトのヘッダ、JSON の meta、64 バイト境界の payload。読み手は、
Rust の読み手 (crates/miwake-nn/src/format.rs と schema.rs) と同じ配置の規則を
確かめる。
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from miwake_model_convert.graph import Dim, Graph, Node, Symbol, Tensor, Value

MAGIC = b"MWK\0"
HEADER_LEN = 64
ALIGN = 64
FORMAT_MAJOR = 1
FORMAT_MINOR = 0

#: dtype の名前と numpy の型 (little-endian)。
DTYPES = {"f16": np.dtype("<f2"), "f32": np.dtype("<f4")}


class FormatError(ValueError):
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


def pack(meta: dict[str, Any], payload: bytes) -> bytes:
    """Meta と payload からファイルのバイト列を作る (正準配置)。

    Meta は空白のない UTF-8 の JSON にする (NaN と無限大は書けない)。

    Args:
        meta: meta の JSON オブジェクト。
        payload: テンソルを詰めた payload。

    Returns:
        ファイルのバイト列。

    """
    meta_bytes = json.dumps(
        meta, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return frame(meta_bytes, payload)


def frame(meta_bytes: bytes, payload: bytes) -> bytes:
    """Meta のバイト列と payload に、ヘッダと埋め草を付ける (正準配置)。

    Args:
        meta_bytes: meta (UTF-8 の JSON)。
        payload: テンソルを詰めた payload。

    Returns:
        ファイルのバイト列。

    """
    data_offset = align_up(HEADER_LEN + len(meta_bytes))
    header = bytearray(HEADER_LEN)
    header[0:4] = MAGIC
    struct.pack_into("<II", header, 4, FORMAT_MAJOR, FORMAT_MINOR)
    struct.pack_into(
        "<QQQQ", header, 16, HEADER_LEN, len(meta_bytes), data_offset, len(payload)
    )
    struct.pack_into("<II", header, 48, crc32(meta_bytes), crc32(payload))
    # ヘッダの CRC は、CRC の欄を 0 にしたヘッダ全体で計算する
    struct.pack_into("<I", header, 12, crc32(bytes(header)))
    gap = data_offset - HEADER_LEN - len(meta_bytes)
    return bytes(header) + meta_bytes + b"\0" * gap + payload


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
    major, minor = struct.unpack_from("<II", data, 4)
    if major != FORMAT_MAJOR:
        raise FormatError(f"model format version {major}.{minor} is not supported")
    if len(data) < HEADER_LEN:
        raise FormatError("truncated .mwk model")
    header = bytearray(data[:HEADER_LEN])
    (header_crc,) = struct.unpack_from("<I", header, 12)
    header[12:16] = b"\0\0\0\0"
    if crc32(bytes(header)) != header_crc:
        raise FormatError("header checksum mismatch")
    if any(header[56:64]):
        raise FormatError("reserved header bytes are not zero")
    meta_offset, meta_len, data_offset, data_len = struct.unpack_from(
        "<QQQQ", header, 16
    )
    meta_crc, data_crc = struct.unpack_from("<II", header, 48)
    if meta_offset != HEADER_LEN or meta_len == 0:
        raise FormatError("the metadata must start at 64 and must not be empty")
    if data_offset != align_up(HEADER_LEN + meta_len):
        raise FormatError(
            "the payload must start at the first 64-byte boundary after the metadata"
        )
    if len(data) != data_offset + data_len:
        raise FormatError("the file length does not match the sections")
    meta_bytes = data[HEADER_LEN : HEADER_LEN + meta_len]
    if any(data[HEADER_LEN + meta_len : data_offset]):
        raise FormatError("padding before the payload is not zero")
    payload = data[data_offset:]
    if crc32(meta_bytes) != meta_crc:
        raise FormatError("metadata checksum mismatch")
    if crc32(payload) != data_crc:
        raise FormatError("payload checksum mismatch")
    try:
        meta = json.loads(
            meta_bytes.decode("utf-8"),
            object_pairs_hook=_no_duplicates,
            parse_constant=_no_constants,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FormatError(f"invalid metadata: {e}") from None
    return Container(major, minor, meta, payload)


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
    chunks = []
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
        blob = np.ascontiguousarray(t.array, dtype=DTYPES[dtype]).tobytes()
        entries.append(
            {
                "name": t.name,
                "dtype": dtype,
                "shape": [int(d) for d in t.array.shape],
                "offset": start,
                "length": len(blob),
            }
        )
        chunks.append(blob)
        end = start + len(blob)
    return entries, b"".join(chunks)


def unpack_tensors(entries: list[dict[str, Any]], payload: bytes) -> list[Tensor]:
    """Meta の項目と payload からテンソルを取り出す (正準配置を確かめる)。

    Args:
        entries: meta の `tensors` の項目。
        payload: payload。

    Returns:
        テンソル。

    Raises:
        FormatError: 型が分からないか、正準配置でない。

    """
    out = []
    end = 0
    for e in entries:
        dtype = DTYPES.get(e["dtype"])
        if dtype is None:
            raise FormatError(f"unknown tensor dtype {e['dtype']!r}")
        count = int(np.prod(e["shape"], dtype=np.int64)) if e["shape"] else 1
        if e["length"] != count * dtype.itemsize or e["offset"] != align_up(end):
            raise FormatError(f"tensor {e['name']!r} is not packed canonically")
        if any(payload[end : e["offset"]]):
            raise FormatError(f"padding before tensor {e['name']!r} is not zero")
        blob = payload[e["offset"] : e["offset"] + e["length"]]
        if len(blob) != e["length"]:
            raise FormatError(f"tensor {e['name']!r} runs past the payload")
        array = np.frombuffer(blob, dtype=dtype).reshape(e["shape"]).copy()
        out.append(Tensor(e["name"], array))
        end = e["offset"] + e["length"]
    if end != len(payload):
        raise FormatError("the payload has bytes after the last tensor")
    return out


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


def _ref(v: dict[str, int]) -> tuple[str, int]:
    if set(v) == {"value"}:
        return ("value", v["value"])
    if set(v) == {"tensor"}:
        return ("tensor", v["tensor"])
    raise FormatError(f"invalid input reference {v!r}")


def read_graph(container: Container) -> Graph:
    """Meta と payload からグラフを作る。

    Args:
        container: 検証済みの区間。

    Returns:
        グラフ。

    Raises:
        FormatError: 必須の機能に対応しないか、meta の項目が足りない。

    """
    meta = container.meta
    if meta.get("required_features"):
        raise FormatError(
            f"unsupported required features {meta['required_features']!r}"
        )
    try:
        graph = Graph(
            symbols=[
                Symbol(s["name"], s["min"], s["max"], s["multiple_of"])
                for s in meta["symbols"]
            ],
            values=[
                Value(v["name"], [Dim.from_json(d) for d in v["shape"]])
                for v in meta["values"]
            ],
            tensors=unpack_tensors(meta["tensors"], container.payload),
            nodes=[
                Node(
                    n["name"],
                    n["op"],
                    [_ref(r) for r in n["inputs"]],
                    n["output"],
                    n["params"],
                )
                for n in meta["nodes"]
            ],
            input=meta["inputs"][0],
            output=meta["outputs"][0],
        )
    except (KeyError, IndexError, TypeError) as e:
        raise FormatError(f"invalid metadata: {e!r}") from None
    return graph
