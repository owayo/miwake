"""`.mwk` のグラフ (記号・値・テンソル・ノード) と、形の推論。

形の規則は Rust の読み手 (crates/miwake-nn/src/graph.rs) と同じ。変換器は書き出す
前に、記号が取りうるすべての値でこの推論を回し、宣言した形と照らす。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from miwake_model_convert.errors import InputError

#: metadata に同じ名前の機能宣言が必要な演算。
OP_FEATURES = frozenset(
    {"gelu", "hard_sigmoid", "global_avg_pool2d", "relu", "resize_nearest2d"}
)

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
#: 行列の積で k を区切る長さ (畳み込みが f16 の重みを区間ごとに広げる)。
PANEL_DEPTH = 256
#: この要素の数以上の f16 の定数は、読み手が f16 のまま持ち、読むノードが動くときに
#: f32 に広げる (少ない定数は、読み込むときに f32 にする)。
COMPACT_HALF_MIN_ELEMENTS = 4096
#: 次元の式を計算する整数 (64 bit の符号つき) の範囲。
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
#: 読み手が要素の数を数える整数 (64 bit の符号なし) の最大。超える数はこの値で止まる。
_U64_MAX = (1 << 64) - 1


class GraphError(InputError, ValueError):
    """グラフが規則に合わない。"""


def quote(text: str) -> str:
    """名前を二重引用符で囲む (Rust の `{:?}` と同じ表し方)。

    Args:
        text: 名前。

    Returns:
        JSON の文字列の表し方。

    """
    return json.dumps(text, ensure_ascii=False)


def _is_index(n: object, count: int) -> bool:
    """`n` が長さ `count` の表の番号かどうかを返す。

    負の番号 (Python では末尾からの参照) と真偽値は、番号として扱わない。

    Args:
        n: 番号。
        count: 表の長さ。

    Returns:
        `0 <= n < count` の整数なら True。

    """
    return isinstance(n, int) and not isinstance(n, bool) and 0 <= n < count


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

        変換の途中で式を当てはめるための計算で、桁があふれない。読み手と同じ規則で
        確かめるときは `eval_checked` を使う。

        Args:
            symbols: 記号の値。

        Returns:
            次元の値。

        """
        if self.const is not None:
            return self.const
        return (symbols[self.sym] * self.mul + self.add) // self.div

    def eval_checked(self, symbols: list[int]) -> int | None:
        """Rust の読み手と同じく、64 bit の符号つき整数で評価する。

        Args:
            symbols: 記号の値。

        Returns:
            次元の値。記号がないか、`S * mul` か `+ add` が 64 bit の範囲を出るか、
            `div` が 1 未満なら None。

        """
        if self.const is not None:
            return self.const
        if not _is_index(self.sym, len(symbols)) or self.div < 1:
            return None
        v = symbols[self.sym] * self.mul
        if not _I64_MIN <= v <= _I64_MAX:
            return None
        v += self.add
        if not _I64_MIN <= v <= _I64_MAX:
            return None
        return v // self.div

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
                if all(cand.eval([w] * (sym + 1)) == v for w, v in items):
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

        次元は Rust の読み手と同じく 64 bit の整数で計算する (`Dim.eval_checked`)。

        Args:
            symbols: 記号の値。

        Returns:
            値ごとの形。

        Raises:
            GraphError: 次元が計算できないか上限を超えるか、要素の数が上限を超える。

        """
        out = []
        for v, value in enumerate(self.values):
            dims = []
            for d in value.dims:
                n = d.eval_checked(symbols)
                if n is None or not 0 <= n <= MAX_VALUE_ELEMENTS:
                    raise GraphError(
                        f"value {v} ({value.name}) has an invalid dimension"
                    )
                dims.append(n)
            # 読み手と同じく、64 bit を超える数は 64 bit の最大で止めて報告する
            count = min(math.prod(dims), _U64_MAX)
            if count > MAX_VALUE_ELEMENTS:
                raise GraphError(
                    f"value {v} ({value.name}) has {count} elements "
                    f"(limit {MAX_VALUE_ELEMENTS})"
                )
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
        """軸の数、参照・順序と、すべての記号の値での形とメモリの量を確かめる。

        規則と順は Rust の読み手と同じ (schema.rs の軸の数の上限と、graph.rs の
        validate)。メモリの量は、生きている値、ノードの出力と作業領域に、f16 のまま持つ
        定数をノードが f32 に広げる量を足して、ノードごとに見積もる。規則に合わなければ
        GraphError になる。
        """
        self._check_ranks()
        self._check_references()
        frees = self._frees()
        self._check_symbols()
        for symbols in self.symbol_values():
            self._check_shapes_for(symbols, frees)

    def _check_ranks(self) -> None:
        """値と定数の軸の数が `MAX_RANK` 以下であることを確かめる。

        Raises:
            GraphError: 軸の数が上限を超える。

        """
        for v, value in enumerate(self.values):
            if len(value.dims) > MAX_RANK:
                raise GraphError(f"value {v} ({value.name}): rank is above {MAX_RANK}")
        for t, tensor in enumerate(self.tensors):
            if tensor.array.ndim > MAX_RANK:
                raise GraphError(
                    f"tensor {t} ({tensor.name}): rank is above {MAX_RANK}"
                )

    def _frees(self) -> list[list[int]]:
        """ノードごとに、そのノードの後で要らなくなる値を返す。

        値は、最後に読むノードの後で要らなくなる。グラフの出力は残す。Rust の読み手
        (graph.rs の compute_lifetimes) と同じ。

        Returns:
            ノードごとの値の番号。

        """
        last = [0] * len(self.values)
        for i, node in enumerate(self.nodes):
            for kind, idx in node.inputs:
                if kind == "value":
                    last[idx] = i
        frees: list[list[int]] = [[] for _ in self.nodes]
        for v, at in enumerate(last):
            if v != self.output:
                frees[at].append(v)
        return frees

    def _check_shapes_for(self, symbols: list[int], frees: list[list[int]]) -> None:
        """記号の値の 1 つの組で、形を推論して宣言と照らし、メモリの量を確かめる。

        Args:
            symbols: 記号の値。
            frees: ノードごとに、そのノードの後で要らなくなる値。

        Raises:
            GraphError: 形が宣言と合わないか、作業領域か同時に要る要素の数が上限を
                超える。

        """
        at = ", ".join(
            f"{s.name}={v}" for s, v in zip(self.symbols, symbols, strict=True)
        )
        try:
            declared = self.shapes(symbols)
        except GraphError as e:
            raise GraphError(f"{e} (with {at})") from None
        live = math.prod(declared[self.input])
        peak = live
        for i, node in enumerate(self.nodes):
            label = _node_label(i, node)
            try:
                shape, scratch = infer(self, node, declared, symbols)
            except GraphError as e:
                raise GraphError(f"{label}: {e} (with {at})") from None
            out = declared[node.output]
            if shape != out:
                raise GraphError(
                    f"{label}: the output shape is {shape} but the model declares "
                    f"{out} (with {at})"
                )
            if scratch > MAX_VALUE_ELEMENTS:
                raise GraphError(
                    f"{label}: needs {scratch} work elements "
                    f"(limit {MAX_VALUE_ELEMENTS}) with {at}"
                )
            out_elements = math.prod(out)
            peak = max(peak, live + out_elements + scratch + self._widened(node, out))
            live += out_elements
            for v in frees[i]:
                live -= math.prod(declared[v])
        if peak > MAX_LIVE_ELEMENTS:
            raise GraphError(
                f"running the model needs {peak} elements at once "
                f"(limit {MAX_LIVE_ELEMENTS}) with {at}"
            )

    def _widened(self, node: Node, out: list[int]) -> int:
        """ノードが f16 のまま持つ定数を f32 に広げる量 (要素の数) を返す。

        読み手は、f16 で `COMPACT_HALF_MIN_ELEMENTS` 要素以上の定数を f16 のまま持ち、
        読むノードが動くあいだだけ f32 に広げる。入力の枠ごとに数える (同じ定数を
        2 つの枠で読めば 2 回)。畳み込みの重みは畳み込みが自分で広げる量で、通常の
        畳み込みは `half_panel_scratch`、depthwise は重みの要素の数 × バッチ。ほかは
        定数の要素の数。Rust の読み手 (graph.rs の validate) と同じ。

        Args:
            node: ノード。
            out: ノードの出力の形。

        Returns:
            要素の数。

        """
        total = 0
        for slot, (kind, idx) in enumerate(node.inputs):
            if kind != "tensor":
                continue
            array = self.tensors[idx].array
            if array.dtype != np.float16 or array.size < COMPACT_HALF_MIN_ELEMENTS:
                continue
            if node.op == "conv2d" and slot == 1 and node.params["groups"] == 1:
                rows, k = array.shape[0], math.prod(array.shape[1:])
                total += half_panel_scratch(rows, k, math.prod(out[2:]))
            elif node.op == "conv2d" and slot == 1:
                total += array.size * out[0]
            else:
                total += array.size
        return total

    def _check_references(self) -> None:
        """参照先、単一代入、生成の順、使われない値とテンソルを確かめる。

        番号は、添字に使う前に範囲を確かめる (負の番号を末尾からの参照として
        読まない)。順と文は Rust の読み手 (graph.rs の check_references) と同じ。

        Raises:
            GraphError: 規則に合わない。

        """
        nvalues = len(self.values)
        ntensors = len(self.tensors)
        if not _is_index(self.input, nvalues):
            raise GraphError(f"graph input refers to unknown value {self.input}")
        if not _is_index(self.output, nvalues):
            raise GraphError(f"graph output refers to unknown value {self.output}")
        written = [False] * nvalues
        read = [False] * nvalues
        tensor_read = [False] * ntensors
        written[self.input] = True
        for i, node in enumerate(self.nodes):
            at = _node_label(i, node)
            try:
                rule = _rule_for(node)
            except GraphError as e:
                raise GraphError(f"{at}: {e}") from None
            for slot, (kind, idx) in enumerate(node.inputs):
                if kind == "value":
                    if not _is_index(idx, nvalues):
                        raise GraphError(
                            f"{at}: input {slot} refers to unknown value {idx}"
                        )
                    if not written[idx]:
                        raise GraphError(
                            f"{at}: input {slot} reads value {idx} before it is "
                            "produced (nodes must be in topological order)"
                        )
                    read[idx] = True
                elif kind == "tensor":
                    if not _is_index(idx, ntensors):
                        raise GraphError(
                            f"{at}: input {slot} refers to unknown tensor {idx}"
                        )
                    tensor_read[idx] = True
                else:
                    raise GraphError(
                        f"{at}: input {slot} is neither a value nor a tensor"
                    )
            for slot in rule.constant_slots:
                if slot < len(node.inputs) and node.inputs[slot][0] == "value":
                    raise GraphError(
                        f"{at}: input {slot} of {node.op} must be a tensor"
                    )
            if not _is_index(node.output, nvalues):
                raise GraphError(f"{at}: output refers to unknown value {node.output}")
            if written[node.output]:
                raise GraphError(
                    f"{at}: value {node.output} is written twice "
                    "(values are single-assignment)"
                )
            written[node.output] = True
        if self.output == self.input:
            raise GraphError("graph output is the graph input")
        for v in range(nvalues):
            if not written[v]:
                raise GraphError(f"value {v} is never produced")
            if not read[v] and v != self.output:
                raise GraphError(f"value {v} is never used")
        if not all(tensor_read):
            raise GraphError(f"tensor {tensor_read.index(False)} is never used")

    def _check_symbols(self) -> None:
        """記号と、それを決めるグラフの入力の次元を確かめる。

        順と文は Rust の読み手 (graph.rs の check_shapes) と同じ。入力の次元は定数か
        記号そのもので (実行時に入力の形から記号の値を決めるため)、どの記号も入力に
        現れる。記号の値の組の数と、形の推論の量には上限がある。

        Raises:
            GraphError: 規則に合わない。

        """
        nsymbols = len(self.symbols)
        for v, value in enumerate(self.values):
            for d in value.dims:
                if not d.is_const() and not _is_index(d.sym, nsymbols):
                    raise GraphError(
                        f"value {v} ({value.name}) refers to unknown symbol {d.sym}"
                    )
        bound = set()
        for d in self.values[self.input].dims:
            if not d.is_const():
                if (d.mul, d.add, d.div) != (1, 0, 1):
                    raise GraphError(
                        "graph input dimensions must be constants or plain symbols"
                    )
                bound.add(d.sym)
        for s, symbol in enumerate(self.symbols):
            if s not in bound:
                raise GraphError(
                    f"symbol {s} ({symbol.name}) does not appear in the graph input"
                )
        combos = check_symbols(self.symbols)
        items = len(self.nodes) + len(self.values)
        if combos * items > MAX_SHAPE_CHECKS:
            raise GraphError(
                f"checking the shapes needs {combos * items} steps ({combos} input "
                f"sizes x {items} nodes and values); at most {MAX_SHAPE_CHECKS} "
                "are supported"
            )


def _window(size: int, before: int, after: int, kernel: int, stride: int) -> int:
    padded = size + before + after
    if padded < kernel:
        raise GraphError(
            f"the window {kernel} is larger than the padded input {padded}"
        )
    return (padded - kernel) // stride + 1


def _window2d(
    h: int, w: int, kernel: tuple[int, int], p: dict[str, Any]
) -> tuple[int, int]:
    """窓を動かす演算 (畳み込みとプーリング) の出力の高さと幅を求める。

    Args:
        h: 入力の高さ。
        w: 入力の幅。
        kernel: 窓の高さと幅。
        p: ノードの params (`pad` と `stride` を読む)。

    Returns:
        出力の高さと幅。

    """
    kh, kw = kernel
    top, left, bottom, right = p["pad"]
    return (
        _window(h, top, bottom, kh, p["stride"][0]),
        _window(w, left, right, kw, p["stride"][1]),
    )


def _check_axis(axis: int, x: list[int]) -> None:
    """軸が入力の軸の数より小さいことを確かめる。

    Args:
        axis: 軸。
        x: 入力の形。

    Raises:
        GraphError: 軸が範囲の外。

    """
    if axis >= len(x):
        raise GraphError("axis is out of range")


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


def half_panel_scratch(rows: int, k: int, columns: int) -> int:
    """畳み込みが f16 の重みを f32 に広げる作業領域の要素数の上限を返す。

    重みの行 (出力のチャネル) ごとに k の区間 (`PANEL_DEPTH` まで) を、出力の列の帯
    (`PACK_WIDTH` 列ずつ) ごとに広げる。すべての帯が同時に動いても足りる量で、重みの
    1 行 (k) を下回らない。Rust の読み手 (kernels/gemm.rs の half_panel_scratch) と
    同じ。

    Args:
        rows: 重みの行数 (出力のチャネル数)。
        k: 重みの 1 行の要素数 (入力のチャネル × 窓)。
        columns: 出力の列数 (出力の高さ × 幅)。

    Returns:
        要素数。

    """
    return max(k, rows * min(k, PANEL_DEPTH) * -(-columns // PACK_WIDTH))


def _infer_conv2d(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """畳み込み。groups=1 のときは、入力の窓を並べ直す作業領域が要る。

    Returns:
        出力の形と、作業領域の要素数。

    Raises:
        GraphError: 入力・重み・bias の形か groups が規則に合わないか、窓が
            埋め草を足した入力より大きい。

    """
    p = node.params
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
    oh, ow = _window2d(h, wd, (kh, kw), p)
    scratch = packed_len(c * kh * kw, oh * ow) if groups == 1 else 0
    return [n, m, oh, ow], scratch


def _infer_global_avg_pool2d(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """各 (n, c) の面全体を一つの値にする。"""
    if len(x) != 4:
        raise GraphError(f"input must have rank 4, not {x}")
    n, c, h, w = x
    if h == 0 or w == 0:
        raise GraphError("global_avg_pool2d needs a nonempty spatial plane")
    return [n, c, 1, 1], 0


def _infer_pool2d(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """最大値と平均のプーリング。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    Raises:
        GraphError: 入力が 4 次元でないか、埋め草が窓の大きさ以上か、窓が
            埋め草を足した入力より大きい。

    """
    p = node.params
    if len(x) != 4:
        raise GraphError("pooling needs a rank-4 input")
    n, c, h, wd = x
    kh, kw = p["kernel"]
    top, left, bottom, right = p["pad"]
    if top >= kh or bottom >= kh or left >= kw or right >= kw:
        raise GraphError("pooling padding must be smaller than the kernel")
    oh, ow = _window2d(h, wd, (kh, kw), p)
    return [n, c, oh, ow], 0


def _infer_matmul(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """行列の積。右の行列を並べ直す作業領域が要る。

    Returns:
        出力の形と、作業領域の要素数。

    Raises:
        GraphError: 軸の数か、内側の次元か、バッチの次元が合わない。

    """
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


def _infer_layer_norm(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """層の正規化。形を変えない。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    Raises:
        GraphError: 軸が範囲の外か、係数の要素数が正規化する軸の要素数と合わない。

    """
    axis = node.params["axis"]
    _check_axis(axis, x)
    inner = math.prod(x[axis:])
    for slot in (1, 2):
        if math.prod(g.input_shape(node.inputs[slot], values)) != inner:
            raise GraphError("scale or bias does not match the normalized axes")
    return list(x), 0


def _infer_softmax(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """Softmax。形を変えない。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    """
    _check_axis(node.params["axis"], x)
    return list(x), 0


def _infer_reshape(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """形の付け替え。出力の形は宣言のとおりで、要素数が変わらないことだけを見る。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    Raises:
        GraphError: 要素数が変わる。

    """
    out = values[node.output]
    if math.prod(out) != math.prod(x):
        raise GraphError(f"cannot reshape {x} to {out}")
    return list(out), 0


def _infer_transpose(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """軸の並べ替え。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    Raises:
        GraphError: perm が入力の軸の並べ替えになっていない。

    """
    perm = node.params["perm"]
    if sorted(perm) != list(range(len(x))):
        raise GraphError(f"perm {perm} does not match rank {len(x)}")
    return [x[a] for a in perm], 0


def _infer_concat(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """連結。つなぐ軸のほかは、すべての入力の形が同じでなければならない。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    Raises:
        GraphError: 軸が範囲の外か、入力の形が連結できない。

    """
    axis = node.params["axis"]
    _check_axis(axis, x)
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


def _infer_slice(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """1 つの軸の切り出し。端は記号の値を入れて求める。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    Raises:
        GraphError: 軸が範囲の外か、切り出す範囲が軸の外にある。

    """
    p = node.params
    axis = p["axis"]
    _check_axis(axis, x)
    s = Dim.from_json(p["start"]).eval_checked(symbols)
    e = Dim.from_json(p["end"]).eval_checked(symbols)
    if s is None or e is None:
        raise GraphError("slice bounds overflow")
    if not 0 <= s <= e <= x[axis]:
        raise GraphError(f"slice [{s}, {e}) is outside axis {axis} of size {x[axis]}")
    out = list(x)
    out[axis] = -(-(e - s) // p["step"])
    return out, 0


def _infer_binary(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """要素ごとの和と積。2 つの入力の形を NumPy の規則でそろえる。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    """
    return broadcast(x, g.input_shape(node.inputs[1], values)), 0


def _infer_resize_nearest2d(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    if len(x) != 4:
        raise GraphError("resize_nearest2d needs an NCHW input")
    sy, sx = node.params["scale"]
    return [x[0], x[1], x[2] * sy, x[3] * sx], 0


def _infer_same(
    g: Graph, node: Node, x: list[int], values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """形を変えない要素ごとの演算。

    Returns:
        出力の形と、作業領域の要素数 (0)。

    """
    return list(x), 0


@dataclass(frozen=True)
class _OpRule:
    """演算の規則: 入力の数、テンソルを読む入力の位置、形の推論。

    `infer` は (グラフ, ノード, 最初の入力の形, 値ごとの宣言された形, 記号の値) を
    受け、出力の形と作業領域の要素数を返す。
    """

    #: 入力の数 (最小, 最大)。
    arity: tuple[int, int]
    infer: Callable[
        [Graph, Node, list[int], list[list[int]], list[int]], tuple[list[int], int]
    ]
    #: 値ではなくテンソル (重みや係数) でなければならない入力の位置。
    constant_slots: tuple[int, ...] = ()


#: 入力の数に上限のない演算 (concat) の最大。
_MANY = 1 << 30

#: 演算の名前と規則。
_RULES: dict[str, _OpRule] = {
    "resize_nearest2d": _OpRule((1, 1), _infer_resize_nearest2d),
    "relu": _OpRule((1, 1), _infer_same),
    "conv2d": _OpRule((2, 3), _infer_conv2d, constant_slots=(1, 2)),
    "max_pool2d": _OpRule((1, 1), _infer_pool2d),
    "avg_pool2d": _OpRule((1, 1), _infer_pool2d),
    "matmul": _OpRule((2, 2), _infer_matmul),
    "layer_norm": _OpRule((3, 3), _infer_layer_norm, constant_slots=(1, 2)),
    "softmax": _OpRule((1, 1), _infer_softmax),
    "reshape": _OpRule((1, 1), _infer_reshape),
    "transpose": _OpRule((1, 1), _infer_transpose),
    "concat": _OpRule((1, _MANY), _infer_concat),
    "slice": _OpRule((1, 1), _infer_slice),
    "add": _OpRule((2, 2), _infer_binary),
    "mul": _OpRule((2, 2), _infer_binary),
    "sigmoid": _OpRule((1, 1), _infer_same),
    "gelu": _OpRule((1, 1), _infer_same),
    "hard_sigmoid": _OpRule((1, 1), _infer_same),
    "global_avg_pool2d": _OpRule((1, 1), _infer_global_avg_pool2d),
}

#: 演算の名前と入力の数 (最小, 最大)。
OPS: dict[str, tuple[int, int]] = {op: rule.arity for op, rule in _RULES.items()}


def _node_label(i: int, node: Node) -> str:
    """エラーの文でノードを名指しする形 (Rust の読み手と同じ)。

    Args:
        i: ノードの番号。
        node: ノード。

    Returns:
        `node 0 (conv2d "Conv.2")` (名前が空なら `node 0 (conv2d)`)。

    """
    if node.name:
        return f"node {i} ({node.op} {quote(str(node.name))})"
    return f"node {i} ({node.op})"


def _rule_for(node: Node) -> _OpRule:
    """ノードの演算の規則を引き、入力の数を確かめる。

    Args:
        node: ノード。

    Returns:
        演算の規則。

    Raises:
        GraphError: 知らない演算 (名前が文字列でないときも) か、入力の数が合わない。

    """
    rule = _RULES.get(node.op) if isinstance(node.op, str) else None
    if rule is None:
        raise GraphError(f"unknown operator {quote(str(node.op))}")
    lo, hi = rule.arity
    if not lo <= len(node.inputs) <= hi:
        if lo == hi:
            takes = str(lo)
        elif hi >= _MANY:
            takes = f"at least {lo}"
        else:
            takes = f"{lo} to {hi}"
        raise GraphError(f"{node.op} takes {takes} inputs, not {len(node.inputs)}")
    return rule


def infer(
    g: Graph, node: Node, values: list[list[int]], symbols: list[int]
) -> tuple[list[int], int]:
    """演算の規則で、出力の形と作業領域の要素数を求める。

    知らない演算か、入力の数か形が演算の規則に合わなければ GraphError になる。
    入力の番号は確かめてあること (`Graph.validate` は先に参照を確かめる)。

    Args:
        g: グラフ。
        node: ノード。
        values: 値ごとの宣言された形。
        symbols: 記号の値。

    Returns:
        出力の形と、作業領域の要素数。

    """
    # 演算と入力の数を確かめてから、最初の入力の形を求める
    rule = _rule_for(node)
    x = g.input_shape(node.inputs[0], values)
    return rule.infer(g, node, x, values, symbols)
