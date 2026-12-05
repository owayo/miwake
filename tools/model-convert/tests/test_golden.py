"""Golden の入力・記録・照合の試験。"""

from __future__ import annotations

import numpy as np

from miwake_model_convert.golden import Tolerance, check, lcg_input, record, top2

TOL = Tolerance(1e-4, 1e-3)


def test_lcg_input_is_the_documented_sequence() -> None:
    """入力の列は仕様に書いた値 (Rust の読み手と同じ) になる。"""
    x = lcg_input(12345, [1, 1, 1, 4])
    assert x.dtype == np.float32
    assert x.shape == (1, 1, 1, 4)
    # docs/model-format.md に載せた最初の 4 つの値 (float32 のビット列)
    assert [hex(v) for v in x.view(np.uint32).ravel()] == [
        "0xbf758dc8",
        "0xbf77870c",
        "0x3db0c420",
        "0x3e8a2448",
    ]
    state = 0
    for v in lcg_input(0, [64]):
        state = (state * 1664525 + 1013904223) % 2**32
        assert v == np.float32(((state >> 8) - 2**23) / 2**23)
    big = lcg_input(7, [10000])
    assert big.min() >= -1.0
    assert big.max() < 1.0


def test_top2_prefers_the_lowest_id_on_ties() -> None:
    """同じ値なら小さい ID が先。"""
    assert top2(np.asarray([0.1, 0.7, 0.7, 0.2], dtype=np.float32)) == [
        (1, np.float32(0.7)),
        (2, np.float32(0.7)),
    ]


def _output(rows: list[list[float]]) -> np.ndarray:
    return np.asarray([rows], dtype=np.float32)


def test_record_needs_a_margin_larger_than_the_tolerance() -> None:
    """1 位と 2 位の差が許容幅の和以下のフレームがあれば記録しない。"""
    out = _output([[0.1, 0.8, 0.1], [0.6, 0.3, 0.1]])
    rec = record(5, 16, out, TOL)
    assert rec is not None
    assert rec["seed"] == 5
    assert rec["width"] == 16
    assert rec["output_shape"] == [1, 2, 3]
    assert [[p[0] for p in f] for f in rec["top2"]] == [[1, 0], [0, 1]]
    # 差 0.0002 は許容幅の和 (約 0.0002 + 0.001) 以下
    close = _output([[0.5, 0.5002, 0.0]])
    assert record(5, 16, close, TOL) is None


def test_check_compares_argmax_and_values_within_the_tolerance() -> None:
    """Argmax が同じで、記録した 2 つの値が許容幅に収まれば一致。"""
    out = _output([[0.1, 0.8, 0.1], [0.6, 0.3, 0.1]])
    rec = record(5, 16, out, TOL)
    assert rec is not None
    same = check(rec, out, TOL)
    assert (same.frames, same.mismatches, same.max_abs_error) == (2, 0, 0.0)
    # 許容幅 (1e-4 + 1e-3 * 0.8) の内側と外側
    inside = out.copy()
    inside[0, 0, 1] += 5e-4
    assert check(rec, inside, TOL).mismatches == 0
    outside = out.copy()
    outside[0, 0, 1] += 2e-3
    result = check(rec, outside, TOL)
    assert result.mismatches == 1
    assert abs(result.max_abs_error - 2e-3) < 1e-6
    # 記録していないクラスが 1 位になれば、記録した値が合っていても食い違い
    swapped = out.copy()
    swapped[0, 0, 2] = 0.9
    assert check(rec, swapped, TOL).mismatches == 1
    # 形が違えば記録全体で 1 つの食い違い
    assert check(rec, out[:, :1], TOL).mismatches == 1
