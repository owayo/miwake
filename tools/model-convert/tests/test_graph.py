"""次元の式・記号・形の推論・グラフの検証の試験。"""

from __future__ import annotations

import numpy as np
import pytest

from miwake_model_convert.graph import (
    Dim,
    Graph,
    GraphError,
    Node,
    Symbol,
    Tensor,
    Value,
    broadcast,
    fit_dim,
    packed_len,
)


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        ({8: 3, 16: 3}, Dim(const=3)),
        ({8: 8, 16: 16}, Dim()),
        ({8: 9, 16: 17}, Dim(add=1)),
        ({8: 4, 16: 8, 24: 12}, Dim(div=2)),
        ({8: 2, 16: 4, 24: 6, 32: 8}, Dim(div=4)),
        # 奇数の幅を半分にして切り上げる (floor((W + 1) / 2))
        ({8: 4, 9: 5, 10: 5, 11: 6}, Dim(add=1, div=2)),
        ({8: 17, 16: 33}, Dim(mul=2, add=1)),
        ({1: 1, 2: 4, 3: 9, 4: 16}, None),
    ],
)
def test_fit_dim(observed: dict[int, int], expected: Dim | None) -> None:
    """実測値に合う最も簡単な式を見つける (無ければ None)。

    Args:
        observed: 幅ごとの値。
        expected: 期待する式。

    """
    assert fit_dim(observed) == expected


def test_dim_evaluates_with_floor_division_and_round_trips_through_json() -> None:
    """`floor((S * mul + add) / div)` を評価し、meta の表現と行き来できる。"""
    d = Dim(sym=0, mul=3, add=-5, div=4)
    assert [d.eval([w]) for w in (0, 1, 2, 3)] == [-2, -1, 0, 1]
    assert d.plus(2) == Dim(sym=0, mul=3, add=3, div=4)
    assert Dim(const=4).plus(-1) == Dim(const=3)
    for dim in (d, Dim(const=7)):
        assert Dim.from_json(dim.to_json()) == dim
    assert Dim(const=7).to_json() == 7
    assert d.to_json() == {"sym": 0, "mul": 3, "add": -5, "div": 4}


def test_symbol_values() -> None:
    """記号は範囲の中の倍数だけを受ける。"""
    s = Symbol("W", 5, 30, 8)
    assert s.values() == [8, 16, 24]
    assert s.accepts(16)
    assert not s.accepts(12)
    assert not s.accepts(32)
    assert Symbol("W", 9, 15, 8).values() == []


def test_packed_len_rounds_columns_up_to_whole_strips() -> None:
    """作業領域は列を 16 の倍数に切り上げた大きさ (Rust と同じ規則)。"""
    assert packed_len(3, 1) == 48
    assert packed_len(3, 16) == 48
    assert packed_len(3, 17) == 96
    assert packed_len(0, 5) == 0
    assert packed_len(5, 0) == 0


def test_broadcast() -> None:
    """NumPy の規則で形をそろえ、そろえられなければ止まる。"""
    assert broadcast([2, 1, 3], [4, 3]) == [2, 4, 3]
    assert broadcast([1], [5]) == [5]
    assert broadcast([], [2, 2]) == [2, 2]
    with pytest.raises(GraphError, match="cannot be broadcast"):
        broadcast([3], [4])


def _graph(output_dims: list[Dim]) -> Graph:
    """`[1, 2, 4, W]` を 1x1 の畳み込みで 3 チャネルにするグラフを作る。

    Args:
        output_dims: 出力の宣言された形。

    Returns:
        グラフ。

    """
    w = Dim.symbol(0)
    return Graph(
        symbols=[Symbol("W", 8, 32, 8)],
        values=[
            Value("x", [Dim(const=1), Dim(const=2), Dim(const=4), w]),
            Value("y", output_dims),
        ],
        tensors=[Tensor("w", np.ones((3, 2, 1, 1), dtype=np.float32))],
        nodes=[
            Node(
                "conv",
                "conv2d",
                [("value", 0), ("tensor", 0)],
                1,
                {"stride": [1, 1], "pad": [0, 0, 0, 0], "groups": 1},
            )
        ],
        input=0,
        output=1,
    )


def test_validate_checks_every_symbol_value() -> None:
    """宣言した形は、記号が取りうるすべての値で推論と照らす。"""
    good = [Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)]
    _graph(good).validate()
    # 幅 8 では合うが、16 以上で合わない宣言
    bad = [Dim(const=1), Dim(const=3), Dim(const=4), Dim(const=8)]
    with pytest.raises(GraphError, match=r"\[1, 3, 4, 16\]"):
        _graph(bad).validate()


def test_validate_checks_the_input_and_symbols() -> None:
    """入力の次元は定数か記号そのもので、記号はすべて入力に現れる。"""
    out = [Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)]
    g = _graph(out)
    g.values[0].dims[3] = Dim(div=2)
    with pytest.raises(GraphError, match="plain symbols"):
        g.validate()
    g = _graph(out)
    g.symbols.append(Symbol("H", 1, 4, 1))
    with pytest.raises(GraphError, match="every symbol"):
        g.validate()
    g = _graph(out)
    g.symbols[0] = Symbol("W", 1, 5000, 1)
    with pytest.raises(GraphError, match="5000 input sizes"):
        g.validate()


def test_validate_checks_references() -> None:
    """使われない値・テンソルや、作られる前に読む値を拒む。"""
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)])
    g.tensors.append(Tensor("unused", np.zeros(1, dtype=np.float32)))
    with pytest.raises(GraphError, match="tensor 1 is never used"):
        g.validate()
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)])
    g.nodes[0].inputs[0] = ("value", 1)
    with pytest.raises(GraphError, match="before it is produced"):
        g.validate()
