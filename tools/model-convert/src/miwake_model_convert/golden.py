"""検証用の入力 (golden) と、その出力の記録。

入力は種から決まる乱数で、Rust の読み手 (crates/miwake-nn/src/golden.rs) と
同じ列を作る。記録はフレームごとの上位 2 クラスの ID と値。比べる計算は
Rust と同じく float32 で行う。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from miwake_model_convert.graph import Graph

f32 = np.float32


@dataclass(frozen=True)
class Tolerance:
    """許容誤差。`|実測 - 記録| <= abs + rel * |記録|` なら一致。"""

    abs: float
    rel: float

    def band(self, expected: float) -> np.float32:
        """記録した値に対する許容幅を返す。

        Args:
            expected: 記録した値。

        Returns:
            許容幅 (float32 で計算する)。

        """
        return f32(self.abs) + f32(self.rel) * abs(f32(expected))

    def to_json(self) -> dict[str, float]:
        """Meta の表現にする。

        Returns:
            `{"abs", "rel"}`。

        """
        return {"abs": self.abs, "rel": self.rel}


def lcg_input(seed: int, shape: list[int]) -> np.ndarray:
    """検証用の入力を作る。

    状態を `state = state * 1664525 + 1013904223 (mod 2^32)` で進めてから、
    `(state >> 8) / 2^24 * 2 - 1` を行優先 (NCHW) の順に並べる。値は [-1, 1) で、
    float32 で正確に表せる。

    Args:
        seed: 乱数の種 (32 bit)。
        shape: 形。

    Returns:
        float32 の配列。

    """
    count = int(np.prod(shape))
    out = np.empty(count, dtype=np.float32)
    state = seed & 0xFFFFFFFF
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32((state >> 8) / 16777216.0 * 2.0 - 1.0)
    return out.reshape(shape)


def input_for(graph: Graph, seed: int, width: int) -> np.ndarray:
    """幅を決めたグラフの入力の形で、検証用の入力を作る。

    Args:
        graph: `.mwk` のグラフ。
        seed: 乱数の種 (32 bit)。
        width: 幅 (記号の値)。

    Returns:
        float32 の配列。

    """
    return lcg_input(seed, graph.shapes([width])[graph.input])


def argmax_changes(original: np.ndarray, converted: np.ndarray) -> np.ndarray:
    """2 つの `[1, T, C]` の出力で、1 位のクラスが違うフレームの位置を返す。

    Args:
        original: 元の ONNX の出力。
        converted: 変換したグラフの出力。

    Returns:
        フレームの番号 (小さい順)。

    """
    return np.flatnonzero(np.argmax(original[0], -1) != np.argmax(converted[0], -1))


def top2(row: np.ndarray) -> list[tuple[int, float]]:
    """1 フレームの上位 2 クラスを返す (同じ値なら小さい ID が先)。

    Args:
        row: 1 フレームのクラスごとの値。

    Returns:
        `[(ID, 値), (ID, 値)]`。

    """
    first = int(np.argmax(row))
    rest = row.copy()
    rest[first] = -np.inf
    second = int(np.argmax(rest))
    return [(first, float(row[first])), (second, float(row[second]))]


def record(
    seed: int, width: int, output: np.ndarray, tol: Tolerance
) -> dict[str, Any] | None:
    """出力から記録を作る。

    1 位と 2 位の差が許容幅の和以下のフレームが 1 つでもあれば None
    (誤差の範囲で順位が入れ替わりうるので、記録に使えない)。

    Args:
        seed: 入力の種。
        width: 入力の幅。
        output: `[1, T, C]` の出力。
        tol: 許容誤差。

    Returns:
        meta の golden.records の 1 項目か None。

    """
    frames = []
    for row in output[0]:
        (c1, v1), (c2, v2) = top2(row)
        if not f32(v1) - f32(v2) > tol.band(v1) + tol.band(v2):
            return None
        frames.append([[c1, v1], [c2, v2]])
    return {
        "seed": seed,
        "width": width,
        "output_shape": [int(d) for d in output.shape],
        "top2": frames,
    }


@dataclass
class Check:
    """記録と実測の照合の結果。"""

    frames: int = 0
    mismatches: int = 0
    max_abs_error: float = 0.0


def check(rec: dict[str, Any], output: np.ndarray, tol: Tolerance) -> Check:
    """記録と実測を照らす (Rust の `Model::verify_golden` と同じ規則)。

    Args:
        rec: golden.records の 1 項目。
        output: 実測の出力。
        tol: 許容誤差。

    Returns:
        照合の結果。

    """
    result = Check()
    if list(output.shape) != rec["output_shape"]:
        result.mismatches += 1
        return result
    for row, pairs in zip(output[0], rec["top2"], strict=True):
        result.frames += 1
        ok = int(np.argmax(row)) == pairs[0][0]
        for cls, expected in pairs:
            err = abs(f32(row[cls]) - f32(expected))
            result.max_abs_error = max(result.max_abs_error, float(err))
            if not err <= tol.band(expected):
                ok = False
        if not ok:
            result.mismatches += 1
    return result
