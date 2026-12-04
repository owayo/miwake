"""`.mwk` のグラフ (記号・値・テンソル・ノード) と、形の推論。

形の規則は Rust の読み手 (crates/miwake-nn/src/graph.rs) と同じ。変換器は書き出す
前に、記号が取りうるすべての値でこの推論を回し、宣言した形と照らす。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: 値とテンソルの軸の数の上限。
MAX_RANK = 8
#: 1 つの値 (と作業領域) の要素数の上限。
MAX_VALUE_ELEMENTS = 1 << 28
#: 同時に生きている値と作業領域の要素数の上限。
MAX_LIVE_ELEMENTS = 1 << 30
#: 記号の値の上限。
MAX_SYMBOL_VALUE = 1 << 20
#: 形を推論する記号の値の組の数の上限。
MAX_SYMBOL_COMBINATIONS = 4096
#: 読み込み時の形の推論の量 (記号の値の組の数 × (ノード数 + 値の数)) の上限。
MAX_SHAPE_CHECKS = 1 << 26
#: 行列の積で右の行列を並べ直す帯の幅 (作業領域の列はこの倍数に切り上げる)。
PACK_WIDTH = 16

#: 演算の名前と入力の数 (最小, 最大)。
OPS: dict[str, tuple[int, int]] = {
    "conv2d": (2, 3),
    "max_pool2d": (1, 1),
    "avg_pool2d": (1, 1),
    "matmul": (2, 2),
    "layer_norm": (3, 3),
    "softmax": (1, 1),
    "reshape": (1, 1),
    "transpose": (1, 1),
    "concat": (1, 1 << 30),
    "slice": (1, 1),
    "add": (2, 2),
    "mul": (2, 2),
    "sigmoid": (1, 1),
}


class GraphError(ValueError):
    """グラフが規則に合わない。"""


@dataclass(frozen=True)
class Dim:
    """定数か、記号の一次式 `floor((S * mul + add) / div)`。"""

    const: int | None = None
    sym: int = 0
    mul: int = 1
    add: int = 0
    div: int = 1

    @staticmethod
    def symbol(sym: int) -> Dim:
        """記号そのものを作る。

        Args:
            sym: 記号の番号。

        Returns:
            `S` を表す次元。

        """
        return Dim(sym=sym)

    def is_const(self) -> bool:
        """定数かどうかを返す。

        Returns:
            定数なら True。

        """
        return self.const is not None

    def eval(self, symbols: list[int]) -> int:
        """記号の値を入れて評価する。

        Args:
            symbols: 記号の値。

        Returns:
            次元の値。

        """
        if self.const is not None:
            return self.const
        return (symbols[self.sym] * self.mul + self.add) // self.div

    def plus(self, offset: int) -> Dim:
        """定数を足した次元を作る。

        Args:
            offset: 足す値。

        Returns:
            `self + offset` を表す次元。

        """
        if self.const is not None:
            return Dim(const=self.const + offset)
        add = self.add + offset * self.div
        return Dim(sym=self.sym, mul=self.mul, add=add, div=self.div)

    def to_json(self) -> Any:
        """Meta の表現にする。

        Returns:
            整数か `{"sym", "mul", "add", "div"}`。

        """
        if self.const is not None:
            return int(self.const)
        return {"sym": self.sym, "mul": self.mul, "add": self.add, "div": self.div}

    @staticmethod
    def from_json(v: Any) -> Dim:
        """Meta の表現から作る。

        Args:
            v: 整数か `{"sym", "mul", "add", "div"}`。

        Returns:
            次元。

        """
        if isinstance(v, dict):
            return Dim(sym=v["sym"], mul=v["mul"], add=v["add"], div=v["div"])
        return Dim(const=int(v))


def fit_dim(observed: dict[int, int], sym: int = 0) -> Dim | None:
    """幅ごとの実測値に合う次元の式を探す。

    幅によらず同じなら定数。そうでなければ `floor((W * mul + add) / div)` を、
    div の小さい順、mul の小さい順に探す (畳み込みのストライドと連結で出てくる形)。

    Args:
        observed: 幅と、その幅での次元の値。
        sym: 幅を表す記号の番号。

    Returns:
        すべての幅で値が合う次元。見つからなければ None。

    """
    items = sorted(observed.items())
    if len({v for _, v in items}) == 1:
        return Dim(const=items[0][1])
    w0, v0 = items[0]
    for div in (1, 2, 4, 8, 16, 32, 64):
        for mul in range(1, 65):
            # 最小の幅で add の候補を決め (floor の幅は div 通り)、ほかの幅で確かめる
            base = v0 * div - w0 * mul
            for add in range(base, base + div):
                cand = Dim(sym=sym, mul=mul, add=add, div=div)
                if all(cand.eval([w]) == v for w, v in items):
                    return cand
    return None


@dataclass(frozen=True)
class Symbol:
    """入力の大きさを表す記号。"""

    name: str
    min: int
    max: int
    multiple_of: int

    def values(self) -> list[int]:
        """受ける値をすべて返す。

        Returns:
            受ける値 (小さい順)。

        """
        first = -(-self.min // self.multiple_of) * self.multiple_of
        return list(range(first, self.max + 1, self.multiple_of))

    def accepts(self, v: int) -> bool:
        """値を受けるかどうかを返す。

        Args:
            v: 値。

        Returns:
            範囲の中にあり、`multiple_of` の倍数なら True。

        """
        return self.min <= v <= self.max and v % self.multiple_of == 0


def check_symbols(symbols: list[Symbol]) -> int:
    """記号が Rust の読み手の受ける範囲にあることを確かめる。

    Args:
        symbols: 記号。

    Returns:
        記号の値の組の数。

    Raises:
        GraphError: 範囲が規則に合わないか、受ける値がないか、組が多すぎる。

    """
    for s in symbols:
        if not (
            s.name
            and 1 <= s.min <= s.max <= MAX_SYMBOL_VALUE
            and 1 <= s.multiple_of <= MAX_SYMBOL_VALUE
        ):
            raise GraphError(
                f"symbol {s.name!r} needs a name, 1 <= min <= max <= "
                f"{MAX_SYMBOL_VALUE} and 1 <= multiple_of <= {MAX_SYMBOL_VALUE}"
            )
        if not s.values():
            raise GraphError(f"no value of symbol {s.name!r} satisfies the limits")
    combos = math.prod(len(s.values()) for s in symbols)
    if combos > MAX_SYMBOL_COMBINATIONS:
        raise GraphError(
            f"the symbols allow {combos} input sizes; "
            f"at most {MAX_SYMBOL_COMBINATIONS} are supported"
        )
    return combos


@dataclass
class Value:
    """グラフの値の宣言。"""

    name: str
    dims: list[Dim]


@dataclass
class Tensor:
    """定数のテンソル。`array` は保存する型 (float16 か float32) の配列。"""

    name: str
    array: np.ndarray


@dataclass
class Node:
    """演算のノード。入力は `("value", id)` か `("tensor", id)`。"""

    name: str
    op: str
    inputs: list[tuple[str, int]]
    output: int
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    """実行するグラフ。"""

    symbols: list[Symbol]
    values: list[Value]
    tensors: list[Tensor]
    nodes: list[Node]
    input: int
    output: int

    def shapes(self, symbols: list[int]) -> list[list[int]]:
        """記号の値を入れて、すべての値の宣言された形を求める。

        Args:
            symbols: 記号の値。

        Returns:
            値ごとの形。

        Raises:
            GraphError: 次元か要素数が上限を超える。

        """
        out = []
        for v in self.values:
            dims = [d.eval(symbols) for d in v.dims]
            if any(d < 0 or d > MAX_VALUE_ELEMENTS for d in dims):
                raise GraphError(
                    f"value {v.name!r} has an invalid dimension {dims} at {symbols}"
                )
            if math.prod(dims) > MAX_VALUE_ELEMENTS:
                raise GraphError(f"value {v.name!r} has too many elements at {symbols}")
            out.append(dims)
        return out

    def symbol_values(self) -> list[list[int]]:
        """記号が取りうる値の組をすべて返す。

        Returns:
            値の組。

        """
        combos: list[list[int]] = [[]]
        for s in self.symbols:
            combos = [c + [v] for c in combos for v in s.values()]
        return combos

    def input_shape(self, ref: tuple[str, int], shapes: list[list[int]]) -> list[int]:
        """ノードの入力の形を返す。

        Args:
            ref: 入力 (`("value", id)` か `("tensor", id)`)。
            shapes: 値ごとの形。

        Returns:
            形。

        """
        kind, idx = ref
        if kind == "value":
            return shapes[idx]
        return list(self.tensors[idx].array.shape)

    def validate(self) -> None:
        """参照・順序と、すべての記号の値での形とメモリの量を確かめる。

        規則は Rust の読み手と同じ。

        Raises:
            GraphError: 規則に合わない。

        """
        self._check_references()
        self._check_symbols()
        last = self._last_uses()
        for symbols in self.symbol_values():
            declared = self.shapes(symbols)
            live = math.prod(declared[self.input])
            peak = live
            for i, node in enumerate(self.nodes):
                label = f"node {i} ({node.op} {node.name!r})"
                try:
                    shape, scratch = infer(self, node, declared, symbols)
                except GraphError as e:
                    raise GraphError(f"{label}: {e} (at {symbols})") from None
                if shape != declared[node.output]:
                    raise GraphError(
                        f"{label}: the output shape is {shape} but "
                        f"{declared[node.output]} is declared (at {symbols})"
                    )
                if scratch > MAX_VALUE_ELEMENTS:
                    raise GraphError(
                        f"{label}: needs too much work memory at {symbols}"
                    )
                out = math.prod(declared[node.output])
                peak = max(peak, live + out + scratch)
                live += out
                for v, at in enumerate(last):
                    if at == i and v != self.output:
                        live -= math.prod(declared[v])
            if peak > MAX_LIVE_ELEMENTS:
                raise GraphError(
                    f"running the model needs too much memory at {symbols}"
                )

    def _check_references(self) -> None:
        written = [False] * len(self.values)
        read = [False] * len(self.values)
        tensor_read = [False] * len(self.tensors)
        written[self.input] = True
        for i, node in enumerate(self.nodes):
            lo, hi = OPS[node.op]
            if not lo <= len(node.inputs) <= hi:
                raise GraphError(f"node {i} ({node.op}) has {len(node.inputs)} inputs")
            for slot, (kind, idx) in enumerate(node.inputs):
                if kind == "value":
                    if not written[idx]:
                        raise GraphError(
                            f"node {i} reads value {idx} before it is produced"
                        )
                    read[idx] = True
                else:
                    tensor_read[idx] = True
                    continue
                if node.op in ("conv2d", "layer_norm") and slot >= 1:
                    raise GraphError(
                        f"node {i}: input {slot} of {node.op} must be a tensor"
                    )
            if written[node.output]:
                raise GraphError(f"node {i} writes value {node.output} twice")
            written[node.output] = True
        if self.output == self.input:
            raise GraphError("the graph output is the graph input")
        for v in range(len(self.values)):
            if not written[v]:
                raise GraphError(f"value {v} is never produced")
            if not read[v] and v != self.output:
                raise GraphError(f"value {v} ({self.values[v].name!r}) is never used")
        if not all(tensor_read):
            raise GraphError(f"tensor {tensor_read.index(False)} is never used")

    def _check_symbols(self) -> None:
        combos = check_symbols(self.symbols)
        # 入力の次元は定数か記号そのもの (実行時に入力の形から記号の値を決めるため)
        bound = set()
        for d in self.values[self.input].dims:
            if not d.is_const():
                if (d.mul, d.add, d.div) != (1, 0, 1):
                    raise GraphError("graph input dimensions must be plain symbols")
                bound.add(d.sym)
        if bound != set(range(len(self.symbols))):
            raise GraphError("every symbol must appear in the graph input")
        if combos * (len(self.nodes) + len(self.values)) > MAX_SHAPE_CHECKS:
            raise GraphError("checking the shapes would take too many steps")

    def _last_uses(self) -> list[int]:
        last = [0] * len(self.values)
        for i, node in enumerate(self.nodes):
            for kind, idx in node.inputs:
                if kind == "value":
                    last[idx] = i
        last[self.output] = len(self.nodes)
        return last


def _window(size: int, before: int, after: int, kernel: int, stride: int) -> int:
    padded = size + before + after
    if padded < kernel:
        raise GraphError(
            f"the window {kernel} is larger than the padded input {padded}"
        )
    return (padded - kernel) // stride + 1


def broadcast(a: list[int], b: list[int]) -> list[int]:
    """NumPy の規則で 2 つの形をそろえる。

    Args:
        a: 左の形。
        b: 右の形。

    Returns:
        そろえた形。

    Raises:
        GraphError: そろえられない。

    """
    rank = max(len(a), len(b))
    a2 = [1] * (rank - len(a)) + a
    b2 = [1] * (rank - len(b)) + b
    out = []
    for x, y in zip(a2, b2, strict=True):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise GraphError(f"shapes {a} and {b} cannot be broadcast")
    return out


def packed_len(k: int, n: int) -> int:
    """行列の積 1 つで、右の行列 (`k × n`) を並べ直す作業領域の要素数を返す。

    Args:
        k: 右の行列の行数。
        n: 右の行列の列数。

    Returns:
        `k × n` の列を `PACK_WIDTH` の倍数に切り上げた要素数。

    """
    return k * (-(-n // PACK_WIDTH) * PACK_WIDTH)


def infer(
    g: Graph, node: Node, values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """演算の規則で、出力の形と作業領域の要素数を求める。

    Args:
        g: グラフ。
        node: ノード。
        values: 値ごとの宣言された形。
        symbols: 記号の値。

    Returns:
        出力の形と、作業領域の要素数。

    Raises:
        GraphError: 入力の形が演算の規則に合わない。

    """
    x = g.input_shape(node.inputs[0], values)
    p = node.params
    op = node.op
    if op == "conv2d":
        w = g.input_shape(node.inputs[1], values)
        if len(x) != 4 or len(w) != 4:
            raise GraphError("conv2d needs rank-4 input and weight")
        n, c, h, wd = x
        m, cg, kh, kw = w
        if len(node.inputs) == 3 and g.input_shape(node.inputs[2], values) != [m]:
            raise GraphError("bias does not match the output channels")
        groups = p["groups"]
        if groups == 1:
            if cg != c:
                raise GraphError(
                    f"weight expects {cg} input channels but the input has {c}"
                )
        elif not (groups == c == m and cg == 1):
            raise GraphError(
                f"groups={groups} is only supported as a depthwise convolution"
            )
        top, left, bottom, right = p["pad"]
        oh = _window(h, top, bottom, kh, p["stride"][0])
        ow = _window(wd, left, right, kw, p["stride"][1])
        scratch = packed_len(c * kh * kw, oh * ow) if groups == 1 else 0
        return [n, m, oh, ow], scratch
    if op in ("max_pool2d", "avg_pool2d"):
        if len(x) != 4:
            raise GraphError("pooling needs a rank-4 input")
        n, c, h, wd = x
        kh, kw = p["kernel"]
        top, left, bottom, right = p["pad"]
        if top >= kh or bottom >= kh or left >= kw or right >= kw:
            raise GraphError("pooling padding must be smaller than the kernel")
        oh = _window(h, top, bottom, kh, p["stride"][0])
        ow = _window(wd, left, right, kw, p["stride"][1])
        return [n, c, oh, ow], 0
    if op == "matmul":
        b = g.input_shape(node.inputs[1], values)
        if len(x) < 2 or len(b) < 2:
            raise GraphError("matmul needs rank >= 2")
        if x[-1] != b[-2]:
            raise GraphError(f"inner dimensions differ: {x} x {b}")
        if len(b) != 2 and (len(x) != len(b) or x[:-2] != b[:-2]):
            raise GraphError(
                "batch dimensions must match, or the right side must be a matrix: "
                f"{x} x {b}"
            )
        # 右が共通の行列なら並べ直しは 1 回、そうでなければ積ごと (同時に並ぶこともある)
        items = 1 if len(b) == 2 else math.prod(x[:-2])
        return x[:-2] + [x[-2], b[-1]], items * packed_len(x[-1], b[-1])
    if op == "layer_norm":
        axis = p["axis"]
        if axis >= len(x):
            raise GraphError("axis is out of range")
        inner = math.prod(x[axis:])
        for slot in (1, 2):
            if math.prod(g.input_shape(node.inputs[slot], values)) != inner:
                raise GraphError("scale or bias does not match the normalized axes")
        return list(x), 0
    if op == "softmax":
        if p["axis"] >= len(x):
            raise GraphError("axis is out of range")
        return list(x), 0
    if op == "reshape":
        out = values[node.output]
        if math.prod(out) != math.prod(x):
            raise GraphError(f"cannot reshape {x} to {out}")
        return list(out), 0
    if op == "transpose":
        perm = p["perm"]
        if sorted(perm) != list(range(len(x))):
            raise GraphError(f"perm {perm} does not match rank {len(x)}")
        return [x[a] for a in perm], 0
    if op == "concat":
        axis = p["axis"]
        if axis >= len(x):
            raise GraphError("axis is out of range")
        out = list(x)
        for ref in node.inputs[1:]:
            s = g.input_shape(ref, values)
            same_rest = len(s) == len(x) and all(
                a == b for d, (a, b) in enumerate(zip(s, x, strict=True)) if d != axis
            )
            if not same_rest:
                raise GraphError(f"cannot concatenate {s} with {x} on axis {axis}")
            out[axis] += s[axis]
        return out, 0
    if op == "slice":
        axis = p["axis"]
        if axis >= len(x):
            raise GraphError("axis is out of range")
        s = Dim.from_json(p["start"]).eval(symbols)
        e = Dim.from_json(p["end"]).eval(symbols)
        if not 0 <= s <= e <= x[axis]:
            raise GraphError(
                f"slice [{s}, {e}) is outside axis {axis} of size {x[axis]}"
            )
        out = list(x)
        out[axis] = -(-(e - s) // p["step"])
        return out, 0
    if op in ("add", "mul"):
        return broadcast(x, g.input_shape(node.inputs[1], values)), 0
    if op == "sigmoid":
        return list(x), 0
    raise GraphError(f"unknown operator {op!r}")
