"""次元の式・記号・形の推論・グラフの検証の試験。"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from miwake_model_convert import ortexec
from miwake_model_convert.graph import (
    MAX_LIVE_ELEMENTS,
    MAX_VALUE_ELEMENTS,
    Dim,
    Graph,
    GraphError,
    Node,
    Symbol,
    Tensor,
    Value,
    broadcast,
    fit_dim,
    infer,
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


def test_activation_and_global_pool_match_onnx_with_variable_right_padding() -> None:
    """同じ 2 列の右に埋め草を加え、平均の分母に含むことを ORT と照らす。"""
    shape = [Dim(const=1), Dim(const=2), Dim(const=2), Dim.symbol(0)]
    pooled = [Dim(const=k) for k in (1, 2, 1, 1)]
    g = Graph(
        [Symbol("W", 2, 16, 2)],
        [Value("x", shape), Value("g", shape), Value("h", shape), Value("y", pooled)],
        [],
        [
            Node("g", "gelu", [("value", 0)], 1),
            Node("h", "hard_sigmoid", [("value", 1)], 2, {"alpha": 0.2, "beta": 0.5}),
            Node("avg", "global_avg_pool2d", [("value", 2)], 3),
        ],
        0,
        3,
    )
    g.validate()
    for w in (2, 8, 16):
        x = np.full((1, 2, 2, w), -1, dtype=np.float32)
        x[..., :2] = np.array([[[[-8, 0], [-2, 1]], [[8, -5], [1, 2]]]])
        activations = np.vectorize(lambda v: 0.5 * v * math.erfc(-v / math.sqrt(2)))(x)
        expected = np.clip(0.2 * activations + 0.5, 0, 1).mean(
            axis=(2, 3), keepdims=True
        )
        sess = ortexec.session(ortexec.to_onnx(g, [w]), "activation and pooling")
        got = ortexec.run(sess, x, "padded input")
        np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-4)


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
    with pytest.raises(GraphError, match=r"symbol 1 \(H\) does not appear"):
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


def _set_input(value: int | bool) -> Callable[[Graph], None]:
    def edit(g: Graph) -> None:
        g.input = value

    return edit


def _set_output(value: int | bool) -> Callable[[Graph], None]:
    def edit(g: Graph) -> None:
        g.output = value

    return edit


def _set_ref(slot: int, kind: str, value: int | bool) -> Callable[[Graph], None]:
    def edit(g: Graph) -> None:
        g.nodes[0].inputs[slot] = (kind, value)

    return edit


def _set_node_output(value: int | bool) -> Callable[[Graph], None]:
    def edit(g: Graph) -> None:
        g.nodes[0].output = value

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set_input(2), "graph input refers to unknown value 2"),
        (_set_input(-1), "graph input refers to unknown value -1"),
        (_set_output(2), "graph output refers to unknown value 2"),
        (_set_output(-1), "graph output refers to unknown value -1"),
        (
            _set_ref(0, "value", 2),
            'node 0 (conv2d "conv"): input 0 refers to unknown value 2',
        ),
        (
            _set_ref(0, "value", -2),
            'node 0 (conv2d "conv"): input 0 refers to unknown value -2',
        ),
        (
            _set_ref(0, "value", True),
            'node 0 (conv2d "conv"): input 0 refers to unknown value True',
        ),
        (
            _set_ref(1, "tensor", 1),
            'node 0 (conv2d "conv"): input 1 refers to unknown tensor 1',
        ),
        (
            _set_ref(1, "tensor", -1),
            'node 0 (conv2d "conv"): input 1 refers to unknown tensor -1',
        ),
        (
            _set_ref(1, "weight", 0),
            'node 0 (conv2d "conv"): input 1 is neither a value nor a tensor',
        ),
        (
            _set_node_output(2),
            'node 0 (conv2d "conv"): output refers to unknown value 2',
        ),
        (
            _set_node_output(-1),
            'node 0 (conv2d "conv"): output refers to unknown value -1',
        ),
    ],
)
def test_validate_checks_numbers_before_using_them(
    edit: Callable[[Graph], None], message: str
) -> None:
    """変換の途中で作ったグラフでも、範囲の外の番号 (負の番号を含む) は添字に使わない。

    `IndexError` や末尾からの参照ではなく、GraphError で名指しする。

    Args:
        edit: グラフを書き換える関数。
        message: エラーの文。

    """
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)])
    edit(g)
    with pytest.raises(GraphError) as e:
        g.validate()
    assert str(e.value) == message


def test_validate_checks_the_operator_before_its_inputs() -> None:
    """知らない演算と入力の数の違いは、入力を読む前に GraphError で止まる。"""
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)])
    g.nodes[0].op = "bogus"
    with pytest.raises(GraphError) as e:
        g.validate()
    assert str(e.value) == 'node 0 (bogus "conv"): unknown operator "bogus"'
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)])
    g.nodes[0].inputs.clear()
    with pytest.raises(GraphError) as e:
        g.validate()
    assert str(e.value) == 'node 0 (conv2d "conv"): conv2d takes 2 to 3 inputs, not 0'
    # 推論を直接呼んでも、先頭の入力を読む前に演算と入力の数を確かめる
    shapes = g.shapes([8])
    with pytest.raises(GraphError, match="conv2d takes 2 to 3 inputs, not 0"):
        infer(g, g.nodes[0], shapes, [8])
    g.nodes[0].op = "bogus"
    with pytest.raises(GraphError, match='unknown operator "bogus"'):
        infer(g, g.nodes[0], shapes, [8])


def test_messages_name_the_symbol_values() -> None:
    """形の誤りは、記号の値を `W=16` の形で添える (Rust の読み手と同じ文)。"""
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim(const=8)])
    with pytest.raises(GraphError) as e:
        g.validate()
    assert str(e.value) == (
        'node 0 (conv2d "conv"): the output shape is [1, 3, 4, 16] but the model '
        "declares [1, 3, 4, 8] (with W=16)"
    )


def test_validate_checks_the_rank_of_values_and_constants() -> None:
    """値と定数の軸の数は 8 まで (Rust の読み手と同じ)。形の推論より前に確かめる。"""

    def build(value_rank: int, tensor_rank: int) -> Graph:
        # 入力 x と、定数を形の付け替えで [6] にした値を足す
        return Graph(
            symbols=[],
            values=[
                Value("x", [Dim(const=1)] * (value_rank - 1) + [Dim(const=6)]),
                Value("c", [Dim(const=6)]),
                Value("y", [Dim(const=1)] * (value_rank - 1) + [Dim(const=6)]),
            ],
            tensors=[
                Tensor("t", np.zeros([1] * (tensor_rank - 1) + [6], dtype=np.float32))
            ],
            nodes=[
                Node("", "reshape", [("tensor", 0)], 1),
                Node("", "add", [("value", 0), ("value", 1)], 2),
            ],
            input=0,
            output=2,
        )

    build(8, 8).validate()
    with pytest.raises(GraphError) as e:
        build(9, 8).validate()
    assert str(e.value) == "value 0 (x): rank is above 8"
    with pytest.raises(GraphError) as e:
        build(8, 9).validate()
    assert str(e.value) == "tensor 0 (t): rank is above 8"


def test_dimensions_are_evaluated_with_64_bit_integers() -> None:
    """次元の式は Rust の読み手と同じく 64 bit の整数で計算し、途中であふれたら拒む。

    `8 × 2^60` は 64 bit の範囲の外なので、`8 × 2^60 - 2^63 + 8 = 8` は次元にならない。
    """
    g = _graph([Dim(const=1), Dim(const=3), Dim(const=4), Dim.symbol(0)])
    g.symbols[0] = Symbol("W", 8, 8, 8)
    g.values[1].dims[3] = Dim(sym=0, mul=1 << 60, add=8 - (1 << 63), div=1)
    with pytest.raises(GraphError) as e:
        g.validate()
    assert str(e.value) == "value 1 (y) has an invalid dimension (with W=8)"
    # 切り出しの端も同じ
    end = {"sym": 0, "mul": 1 << 60, "add": 1 - (1 << 63), "div": 1}
    g = Graph(
        symbols=[Symbol("W", 8, 8, 8)],
        values=[
            Value("x", [Dim(const=2), Dim.symbol(0)]),
            Value("y", [Dim(const=1), Dim.symbol(0)]),
        ],
        tensors=[],
        nodes=[
            Node(
                "",
                "slice",
                [("value", 0)],
                1,
                {"axis": 0, "start": 0, "end": end, "step": 1},
            )
        ],
        input=0,
        output=1,
    )
    with pytest.raises(GraphError) as e:
        g.validate()
    assert str(e.value) == "node 0 (slice): slice bounds overflow (with W=8)"


# ---- 同時に要る要素の数 (Rust の graph.rs の試験と同じ形)


#: 4 つの値 (入力、2 つのシグモイド、演算の出力) が 2^28 要素ずつのときの要素の数。
FULL = 4 << 28
_V0 = ("value", 0)
_T0 = ("tensor", 0)
_T1 = ("tensor", 1)


def _constant(shape: list[int], half: bool) -> Tensor:
    """形 `shape` の定数。`half` なら f16 (ファイルに f16 で書く定数)。

    Args:
        shape: 形。
        half: f16 にするかどうか。

    Returns:
        定数。

    """
    return Tensor("c", np.zeros(shape, dtype=np.float16 if half else np.float32))


def _around(
    x: list[int],
    op: str,
    inputs: list[tuple[str, int]],
    tensors: list[Tensor],
    params: dict[str, Any] | None = None,
    sigmoids: int = 2,
) -> Graph:
    """入力 x のシグモイドを `sigmoids` 個作ってから `op` を実行し、最後にすべてを足す。

    記号のないグラフで、`op` の出力は x と同じ形。`op` が動くときに生きている値
    (x、シグモイド、`op` の出力) の要素の数は x の `sigmoids + 2` 倍で、ほかのノードが
    動くときより多い。`sigmoids` が 2 なら Rust の graph.rs の試験の `around` と同じ。

    Args:
        x: 入力の形。
        op: 演算。
        inputs: `op` の入力。
        tensors: 定数。
        params: `op` の引数。
        sigmoids: シグモイドの数。

    Returns:
        グラフ。

    """
    nodes = [Node("", "sigmoid", [("value", 0)], 1 + i) for i in range(sigmoids)]
    nodes.append(Node("", op, inputs, sigmoids + 1, params or {}))
    total = 1
    for v in range(2, sigmoids + 2):
        nodes.append(Node("", "add", [("value", total), ("value", v)], len(nodes) + 1))
        total = len(nodes)
    values = [Value(f"v{i}", [Dim(const=d) for d in x]) for i in range(len(nodes) + 1)]
    return Graph([], values, tensors, nodes, input=0, output=len(values) - 1)


_PEAK = re.compile(
    rf"running the model needs (\d+) elements at once \(limit {MAX_LIVE_ELEMENTS}\) "
    "with "
)


def _peak(g: Graph) -> int | None:
    """検証が報告する、同時に要る要素の数を返す (Rust の試験の `peak` と同じ)。

    Args:
        g: グラフ。

    Returns:
        上限を超えたときの要素の数。上限以内で検証が通れば None。

    """
    try:
        g.validate()
    except GraphError as e:
        match = _PEAK.fullmatch(str(e))
        assert match, str(e)
        return int(match.group(1))
    return None


def test_the_peak_memory_counts_work_areas_and_widened_constants() -> None:
    """同時に要る要素の数は、生きている値、出力、作業領域と、f16 の定数を広げる量の和。

    値は Rust の graph.rs の同じ名前の試験と同じ。Rust の試験は小さい定数も f16 のまま
    持つ内部の形で数えるが、ここはファイルから読む形 (f16 で 4096 要素以上の定数だけを
    広げる) なので、300 要素の f16 のバイアスは数えない (Rust の値より 300 少ない)。
    """
    # 行列の積の右辺 [64, 64]。作業領域は右辺を詰めた 64 × 64
    for half, widened in ((False, 0), (True, 4096)):
        g = _around([1 << 22, 64], "matmul", [_V0, _T0], [_constant([64, 64], half)])
        assert _peak(g) == FULL + 64 * 64 + widened
    # 前の軸がある右辺 [2, 64, 64]。作業領域は積ごと (2 つ)
    for half, widened in ((False, 0), (True, 8192)):
        tensors = [_constant([2, 64, 64], half)]
        g = _around([2, 1 << 21, 64], "matmul", [_V0, _T0], tensors)
        assert _peak(g) == FULL + 2 * 64 * 64 + widened
    # 左辺の定数 [64, 64]。作業領域は値の右辺 [64, 2^22] を詰めた分
    for half, widened in ((False, 0), (True, 4096)):
        g = _around([64, 1 << 22], "matmul", [_T0, _V0], [_constant([64, 64], half)])
        assert _peak(g) == FULL + 64 * (1 << 22) + widened

    # 1×1 の畳み込み (300 → 300 チャネル、幅 894783)。重みを広げる量は、出力のチャネル
    # × k の区間 (256 で打ち切る) × 帯の数 (55924)
    w = 894_783
    conv = {"stride": [1, 1], "pad": [0, 0, 0, 0], "groups": 1, "activation": "relu"}
    base = 4 * 300 * w + 300 * 894_784
    for half, widened in ((False, 0), (True, 300 * 256 * 55_924)):
        tensors = [_constant([300, 300, 1, 1], half), _constant([300], half)]
        g = _around([1, 300, 1, w], "conv2d", [_V0, _T0, _T1], tensors, conv)
        assert _peak(g) == base + widened

    # depthwise の 3×3 (512 チャネル、バッチ 2)。重みを広げる量は、重みの要素の数
    # × バッチ。
    # f32 の重みならちょうど上限 (受け付ける)
    conv = dict(conv, pad=[1, 1, 1, 1], groups=512)
    tensors = [_constant([512, 1, 3, 3], False)]
    assert (
        _peak(_around([2, 512, 1, 1 << 18], "conv2d", [_V0, _T0], tensors, conv))
        is None
    )
    tensors = [_constant([512, 1, 3, 3], True)]
    g = _around([2, 512, 1, 1 << 18], "conv2d", [_V0, _T0], tensors, conv)
    assert _peak(g) == FULL + 512 * 9 * 2

    # 同じ定数を係数とバイアスの 2 つの枠で読む LayerNorm。広げる量は枠ごとに数える
    norm = {"axis": 1, "epsilon": 1e-5}
    for half, peak in ((False, None), (True, FULL + 2 * 4096)):
        tensors = [_constant([4096], half)]
        g = _around([1 << 16, 4096], "layer_norm", [_V0, _T0, _T0], tensors, norm)
        assert _peak(g) == peak
    # ほかの演算が読む定数は要素の数
    for half, peak in ((False, None), (True, FULL + 4096)):
        g = _around([1 << 16, 4096], "add", [_V0, _T0], [_constant([4096], half)])
        assert _peak(g) == peak
    # 上限をちょうど 1 つ超える (4 × 20145 × 13325 + 13325 = 2^30 + 1)。Rust の試験と
    # 同じ形
    for half, peak in ((False, None), (True, FULL + 1)):
        g = _around([20_145, 13_325], "add", [_V0, _T0], [_constant([13_325], half)])
        assert _peak(g) == peak


def test_only_f16_constants_of_4096_elements_or_more_are_widened() -> None:
    """ファイルの f16 の定数は、4096 要素以上のときだけ読むノードが f32 に広げる。

    4095 要素以下の f16 の定数は、Rust の読み手が読み込むときに f32 にするので数えない。
    シグモイドを 3 つにして、広げる量がなくても上限を超える形で要素の数を比べる。
    """
    for size, half, widened in ((4095, True, 0), (4096, True, 4096), (4096, False, 0)):
        tensors = [_constant([size], half)]
        g = _around([1 << 16, size], "add", [_V0, _T0], tensors, sigmoids=3)
        assert _peak(g) == 5 * (1 << 16) * size + widened


def test_a_node_whose_work_area_is_too_large_is_rejected() -> None:
    """1 つのノードの作業領域は 2^28 要素まで (Rust の graph.rs の同じ名前の試験)。"""

    def build(width: int) -> Graph:
        # 2×2 の畳み込み。作業領域は 4 × (出力の幅を 16 の倍数に切り上げた数)
        conv = {
            "stride": [1, 1],
            "pad": [0, 0, 0, 0],
            "groups": 1,
            "activation": "none",
        }
        return Graph(
            symbols=[],
            values=[
                Value("v0", [Dim(const=d) for d in (1, 1, 2, width + 1)]),
                Value("v1", [Dim(const=d) for d in (1, 1, 1, width)]),
            ],
            tensors=[_constant([1, 1, 2, 2], False)],
            nodes=[Node("", "conv2d", [_V0, _T0], 1, conv)],
            input=0,
            output=1,
        )

    build(1 << 26).validate()
    with pytest.raises(GraphError) as e:
        build((1 << 26) + 1).validate()
    assert str(e.value) == (
        f"node 0 (conv2d): needs {4 * ((1 << 26) + 16)} work elements "
        f"(limit {MAX_VALUE_ELEMENTS}) with "
    )
