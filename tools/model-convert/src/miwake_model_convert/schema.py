"""`.mwk` の meta を検査し、読み手が受け付けるモデルにする。

規則は Rust の読み手 (crates/miwake-nn/src/schema.rs) と同じ。`inspect` と `verify`、
変換の直後の読み直しは、この検査を通してからファイルを使う。

知らないキーは、最上位と `provenance` (情報だけの節) では無視し、ほかの節では拒む。
意味を変えるキーを古い読み手が黙って読み飛ばさないように。意味のある値には既定値を
置かず、すべて必須にする。誤りは Rust の読み手と同じ順に見つけ、同じ文で場所
(`meta.golden.records[0].width` など) を名指しする。JSON の型も Rust と同じく厳しく
見る (真偽値は数ではなく、`3.0` は整数ではなく、番号は 0 以上)。

グラフの節は symbols・values・tensors・nodes・inputs・outputs の順に、節ごとに
キーの有無、配列か、中身の順で読み、グラフを組み立てる。参照の範囲・生成の順・形・
メモリの量は、組み立てたグラフの `Graph.validate` が確かめる。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from miwake_model_convert.golden import Tolerance
from miwake_model_convert.graph import (
    MAX_RANK,
    MAX_SYMBOL_VALUE,
    MAX_VALUE_ELEMENTS,
    OP_FEATURES,
    Dim,
    Graph,
    GraphError,
    Node,
    Symbol,
    Tensor,
    Value,
    quote,
)
from miwake_model_convert.mwk import ALIGN, DTYPES, Container, FormatError, align_up

#: 文字認識 (CTC) のモデルの種類。
OCR_RECOGNITION_CTC = "ocr.recognition.ctc"
#: この読み手が知っているモデルの種類。
OCR_DETECTION_DB = "ocr.detection.db"
KINDS = (OCR_RECOGNITION_CTC, OCR_DETECTION_DB)
DB_SPEC = {
    "color": "bgr",
    "normalize": "imagenet_255",
    "resize": "bilinear_half_pixel_round32",
    "output": "probability_map",
}

#: 色の変換。
_COLOR_CONVERSIONS = ("gray_bt601_q8",)
#: 縮尺の規則。
_RESIZE_RULES = ("bilinear_asymmetric",)
#: 出力の値の意味。
_OUTPUT_VALUES = ("probabilities", "logits", "log_probabilities")
#: 畳み込みの活性化。
_ACTIVATIONS = ("none", "relu")
#: 窓・ストライド・埋め草と、文字認識の入力のチャネル数と高さの上限。
_MAX_WINDOW = 1 << 16
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
#: SHA-256 (小文字の 16 進 64 桁)。
_SHA256 = re.compile("[0-9a-f]{64}")


@dataclass(frozen=True)
class Model:
    """検査済みのモデル (Rust の読み手が受け付けるもの)。"""

    major: int
    minor: int
    #: 検査済みの meta。kind・golden・provenance と、文字認識なら recognition がある。
    meta: dict[str, Any]
    #: 参照・順序と、すべての記号の値での形とメモリの量を確かめたグラフ。
    graph: Graph


def read_model(container: Container) -> Model:
    """検証済みの区間の meta を読み手と同じ規則で検査し、グラフを作る。

    検査の順は Rust の読み手と同じ。必須の機能、種類、グラフの節 (symbols・values・
    tensors・nodes・inputs・outputs)、golden の有無、provenance、グラフ (参照・順序・
    形・メモリの量)、recognition、golden の順に見る。グラフの参照・順序・形の誤りは
    `Graph.validate` の `GraphError` になる。

    Args:
        container: 検証済みの区間 (`mwk.unpack` の結果)。

    Returns:
        検査済みのモデル。

    Raises:
        FormatError: meta が規則に合わないか、対応しない機能や種類を使う。

    """
    root = _Obj("meta", container.meta, strict=False)
    # 必須の機能を最初に見る。新しい機能を使うモデルは、ほかの検査より先に報告する
    features: set[str] = set()
    for field in root.req("required_features").array():
        name = field.value if isinstance(field.value, str) else "?"
        if name in OP_FEATURES or name == OCR_DETECTION_DB:
            features.add(name)
            continue
        raise FormatError(
            f"the model requires the feature {quote(name)}, which this reader "
            "does not support; use a newer miwake"
        )
    kind = root.req("kind").string()
    if kind not in KINDS:
        raise FormatError(f"unknown model kind {quote(kind)}")
    symbols = [_parse_symbol(f) for f in root.req("symbols").array()]
    values = [_parse_value(f, len(symbols)) for f in root.req("values").array()]
    tensors = _parse_tensors(root.req("tensors"), container.payload)
    nodes = [_parse_node(f, len(symbols), features) for f in root.req("nodes").array()]
    graph_input = _single_id(root.req("inputs"))
    graph_output = _single_id(root.req("outputs"))
    recognition = root.opt("recognition")
    golden = root.req("golden")
    _check_provenance(root.req("provenance"))
    graph = Graph(symbols, values, tensors, nodes, graph_input, graph_output)
    graph.validate()
    if kind == OCR_RECOGNITION_CTC:
        if recognition is None:
            raise FormatError(
                f"invalid metadata: meta.recognition is required for kind {quote(kind)}"
            )
        _check_recognition(recognition, graph)
        _check_golden(golden, graph)
    elif kind == OCR_DETECTION_DB:
        if recognition is not None:
            raise FormatError("unexpected recognition metadata in a detection model")
        if OCR_DETECTION_DB not in features:
            raise FormatError("detection must declare the ocr.detection.db feature")
        _check_detection(root.req("detection"), golden, graph)
    return Model(container.major, container.minor, container.meta, graph)


def read_tensors(entries: Any, payload: bytes) -> list[Tensor]:
    """Meta の `tensors` と payload からテンソルを読む (読み手と同じ規則)。

    テンソルは ID の順に 64 バイト境界で隙間なく並び (正準形)、値はすべて有限。

    Args:
        entries: meta の `tensors` の値。
        payload: payload。

    Returns:
        テンソル (保存した型の配列)。

    """
    return _parse_tensors(_Field("meta.tensors", entries), payload)


# ---- JSON の取り出し


def _invalid(path: str, what: str) -> str:
    """規則に合わない値の誤りの文を、場所を名指しして作る。

    Args:
        path: 値の場所 (`meta.golden.tolerance` など)。
        what: 合わない点。

    Returns:
        誤りの文。

    """
    return f"invalid metadata: {path}: {what}"


@dataclass(frozen=True)
class _Field:
    """JSON の値と、その場所 (エラーの表示用)。

    読む型ごとのメソッドは、型や範囲が合わなければ場所を名指しして FormatError に
    する。
    """

    path: str
    value: Any

    def array(self) -> list[_Field]:
        """配列として読む。

        Returns:
            要素 (場所は `path[i]`)。

        Raises:
            FormatError: 配列でない。

        """
        if not isinstance(self.value, list):
            raise FormatError(_invalid(self.path, "expected an array"))
        return [_Field(f"{self.path}[{i}]", v) for i, v in enumerate(self.value)]

    def obj(self, strict: bool) -> _Obj:
        """オブジェクトとして読む。

        Args:
            strict: 読まなかったキーを `_Obj.finish` で拒むかどうか。

        Returns:
            オブジェクト。

        """
        return _Obj(self.path, self.value, strict)

    def string(self) -> str:
        """文字列として読む。

        Returns:
            文字列。

        Raises:
            FormatError: 文字列でない。

        """
        if not isinstance(self.value, str):
            raise FormatError(_invalid(self.path, "expected a string"))
        return self.value

    def u64(self) -> int:
        """64 bit に収まる 0 以上の整数として読む。

        Returns:
            整数。

        Raises:
            FormatError: 0 以上の整数でない (真偽値と `3.0` も整数ではない)。

        """
        v = self.value
        # bool は int の派生だが、JSON では数ではない
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= _U64_MAX:
            raise FormatError(_invalid(self.path, "expected a non-negative integer"))
        return v

    def uint(self, limit: int) -> int:
        """`limit` 以下の 0 以上の整数として読む。

        Args:
            limit: 上限。

        Returns:
            整数。

        Raises:
            FormatError: 0 以上の整数でないか、上限を超える。

        """
        v = self.u64()
        if v > limit:
            raise FormatError(_invalid(self.path, f"{v} is larger than {limit}"))
        return v

    def index(self) -> int:
        """値・テンソル・記号・クラスの番号 (32 bit の範囲) として読む。

        Returns:
            番号。

        """
        return self.uint(_U32_MAX)

    def i64(self) -> int:
        """64 bit の符号つき整数として読む。

        Returns:
            整数。

        Raises:
            FormatError: 64 bit に収まる整数でない (真偽値と `3.0` も整数ではない)。

        """
        v = self.value
        if (
            isinstance(v, bool)
            or not isinstance(v, int)
            or not _I64_MIN <= v <= _I64_MAX
        ):
            raise FormatError(_invalid(self.path, "expected an integer"))
        return v

    def f32(self) -> float:
        """有限の `f32` として読む。JSON の数を最も近い `f32` に丸める。

        Returns:
            丸めた値。

        Raises:
            FormatError: 数でないか、`f32` で有限にならない。

        """
        v = self.value
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise FormatError(_invalid(self.path, "expected a number"))
        try:
            with np.errstate(over="ignore"):
                rounded = np.float32(float(v))
        except OverflowError:
            # float にも収まらない整数
            rounded = np.float32(np.inf)
        if not np.isfinite(rounded):
            raise FormatError(_invalid(self.path, "expected a finite f32 value"))
        return float(rounded)

    def choice(self, what: str, names: tuple[str, ...]) -> str:
        """名前の表 `names` のどれかとして読む。

        Args:
            what: 名前の種類 (エラーの表示用)。
            names: 知っている名前。

        Returns:
            名前。

        Raises:
            FormatError: 知らない名前 (新しい読み手が要る形式)。

        """
        name = self.string()
        if name not in names:
            raise FormatError(f"{self.path}: unknown {what} {quote(name)}")
        return name


class _Obj:
    """JSON のオブジェクト。読んだキーを覚え、`finish` で残りを調べる。"""

    def __init__(self, path: str, value: Any, strict: bool) -> None:
        if not isinstance(value, dict):
            raise FormatError(_invalid(path, "expected an object"))
        self.path = path
        self.members: dict[str, Any] = value
        self.used: set[str] = set()
        self.strict = strict

    def opt(self, key: str) -> _Field | None:
        """省略できるキーを読む。

        Args:
            key: キー。

        Returns:
            値 (無ければ None)。

        """
        if key not in self.members:
            return None
        self.used.add(key)
        return _Field(f"{self.path}.{key}", self.members[key])

    def req(self, key: str) -> _Field:
        """必須のキーを読む。

        Args:
            key: キー。

        Returns:
            値。

        Raises:
            FormatError: キーが無い。

        """
        field = self.opt(key)
        if field is None:
            raise FormatError(_invalid(self.path, f"the key {quote(key)} is required"))
        return field

    def finish(self) -> None:
        """厳格な節では、読まなかったキーを拒む (名前の順で最初のキーを報告する)。

        Raises:
            FormatError: 知らないキー (新しい読み手が要る形式)。

        """
        if not self.strict:
            return
        for key in sorted(self.members):
            if key not in self.used:
                raise FormatError(
                    f"unknown metadata key {self.path}.{key} "
                    "(the model may need a newer reader)"
                )


def _symbol_of(dim: Dim) -> int | None:
    """記号そのもの (`mul = 1`、`add = 0`、`div = 1`) なら、その番号を返す。

    Args:
        dim: 次元。

    Returns:
        記号の番号 (記号そのものでなければ None)。

    """
    if dim.is_const() or (dim.mul, dim.add, dim.div) != (1, 0, 1):
        return None
    return dim.sym


def _dims(dims: list[Dim]) -> str:
    """宣言された形を meta の表し方で書く (エラーの表示用)。

    Args:
        dims: 次元。

    Returns:
        JSON の配列。

    """
    return json.dumps([d.to_json() for d in dims])


def _ints(field: _Field, count: int, least: int) -> list[int]:
    """窓・ストライド・埋め草の `count` 個の整数 (それぞれ `least` 以上) を読む。

    Args:
        field: 整数の配列。
        count: 個数。
        least: 下限。

    Returns:
        整数。

    Raises:
        FormatError: 個数が違うか、整数が範囲の外。

    """
    items = field.array()
    if len(items) != count:
        raise FormatError(_invalid(field.path, f"expected {count} integers"))
    out = []
    for item in items:
        v = item.uint(_MAX_WINDOW)
        if v < least:
            raise FormatError(_invalid(item.path, f"must be at least {least}"))
        out.append(v)
    return out


def _single_id(field: _Field) -> int:
    """グラフの入力か出力 (値の番号ちょうど 1 つの配列) を読む。

    Args:
        field: `meta.inputs` か `meta.outputs`。

    Returns:
        値の番号 (範囲は `Graph.validate` が確かめる)。

    Raises:
        FormatError: 配列の要素が 1 つでない。

    """
    items = field.array()
    if len(items) != 1:
        raise FormatError(
            _invalid(field.path, f"exactly one entry is required, not {len(items)}")
        )
    return items[0].index()


# ---- 記号・値・テンソル


def _parse_symbol(field: _Field) -> Symbol:
    """記号を読む。名前は空でなく、`1 <= min <= max`、`multiple_of >= 1`。

    Args:
        field: `meta.symbols[i]`。

    Returns:
        記号。

    Raises:
        FormatError: 範囲が規則に合わないか、受ける値がない。

    """
    o = field.obj(strict=True)
    name = o.req("name").string()
    low = o.req("min").uint(MAX_SYMBOL_VALUE)
    high = o.req("max").uint(MAX_SYMBOL_VALUE)
    multiple_of = o.req("multiple_of").uint(MAX_SYMBOL_VALUE)
    o.finish()
    if not name or low == 0 or high < low or multiple_of == 0:
        raise FormatError(
            _invalid(field.path, "needs a name, 1 <= min <= max and multiple_of >= 1")
        )
    # min 以上で最小の倍数が max を超えるなら、受ける値がない
    if -(-low // multiple_of) * multiple_of > high:
        raise FormatError(_invalid(field.path, "no value satisfies the constraints"))
    return Symbol(name, low, high, multiple_of)


def _parse_dim(field: _Field, nsymbols: int) -> Dim:
    """次元を読む。0 以上の整数か、`{"sym", "mul", "add", "div"}` (すべて必須)。

    Args:
        field: 次元 (値の形の要素か、slice の端)。
        nsymbols: 記号の数。

    Returns:
        次元。

    Raises:
        FormatError: 知らない記号を指すか、`mul >= 0`、`div >= 1` でない。

    """
    if not isinstance(field.value, dict):
        return Dim(const=field.uint(MAX_VALUE_ELEMENTS))
    o = field.obj(strict=True)
    symbol = o.req("sym").index()
    mul = o.req("mul").i64()
    add = o.req("add").i64()
    div = o.req("div").i64()
    o.finish()
    if symbol >= nsymbols:
        raise FormatError(_invalid(field.path, f"refers to unknown symbol {symbol}"))
    if mul < 0 or div < 1:
        raise FormatError(_invalid(field.path, "needs mul >= 0 and div >= 1"))
    return Dim(sym=symbol, mul=mul, add=add, div=div)


def _parse_value(field: _Field, nsymbols: int) -> Value:
    """値の宣言 (名前と形) を読む。軸の数は、次元を読んだ後に確かめる。

    Args:
        field: `meta.values[i]`。
        nsymbols: 記号の数。

    Returns:
        値の宣言。

    Raises:
        FormatError: 軸の数が `MAX_RANK` を超える。

    """
    o = field.obj(strict=True)
    name = o.req("name").string()
    shape = o.req("shape")
    o.finish()
    dims = [_parse_dim(d, nsymbols) for d in shape.array()]
    if len(dims) > MAX_RANK:
        raise FormatError(_invalid(shape.path, f"rank is above {MAX_RANK}"))
    return Value(name, dims)


def _parse_tensors(field: _Field, payload: bytes) -> list[Tensor]:
    """テンソルを番号の順に読み、payload が最後のテンソルで終わることを確かめる。

    Args:
        field: `meta.tensors`。
        payload: payload。

    Returns:
        テンソル。

    Raises:
        FormatError: テンソルの後ろに payload が残る。

    """
    end = 0
    tensors = []
    for item in field.array():
        tensor, end = _parse_tensor(item, payload, end)
        tensors.append(tensor)
    if end != len(payload):
        raise FormatError(
            f"invalid metadata: the tensors end at byte {end} of the payload "
            f"but it has {len(payload)} bytes"
        )
    return tensors


def _parse_tensor(item: _Field, payload: bytes, end: int) -> tuple[Tensor, int]:
    """テンソルを 1 つ読む。

    型、形 (軸の数、次元)、長さ、位置 (前のテンソルの終わり `end` の後の 64 バイト
    境界)、payload の終わり、埋め草、値の有限性の順に確かめる (Rust の読み手と同じ)。

    Args:
        item: `meta.tensors[i]`。
        payload: payload。
        end: 前のテンソルの終わり (payload の中の位置)。

    Returns:
        テンソル (保存した型の配列) と、その終わり。

    Raises:
        FormatError: 軸の数が上限を超えるか、要素の数があふれるか、長さ・位置・
            埋め草・値が規則に合わないか、NumPy の配列で表せない形。

    """
    o = item.obj(strict=True)
    name = o.req("name").string()
    dtype_field = o.req("dtype")
    shape_field = o.req("shape")
    offset = o.req("offset").u64()
    length = o.req("length").u64()
    o.finish()

    dtype = DTYPES[dtype_field.choice("tensor dtype", tuple(DTYPES))]
    dims = shape_field.array()
    # 軸の数は、次元を読む前に確かめる (NumPy の配列を作るより前に)
    if len(dims) > MAX_RANK:
        raise FormatError(_invalid(shape_field.path, f"rank is above {MAX_RANK}"))
    shape = []
    count = 1
    for d in dims:
        n = d.u64()
        count *= n
        if count > _U64_MAX:
            raise FormatError(_invalid(shape_field.path, "the element count overflows"))
        shape.append(n)
    expected = count * dtype.itemsize
    if expected > _U64_MAX:
        raise FormatError(_invalid(item.path, "the byte length overflows"))
    if length != expected:
        raise FormatError(
            _invalid(
                item.path, f"length is {length} bytes but the shape needs {expected}"
            )
        )
    start = align_up(end)
    if offset != start:
        raise FormatError(
            _invalid(
                item.path,
                f"offset must be {start} (tensors are packed in order at "
                f"{ALIGN}-byte boundaries)",
            )
        )
    stop = offset + length
    if stop > len(payload):
        raise FormatError(
            _invalid(item.path, "the tensor runs past the end of the payload")
        )
    if any(payload[end:offset]):
        raise FormatError(_invalid(item.path, "padding before the tensor is not zero"))
    flat = np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
    if not np.isfinite(flat).all():
        raise FormatError(_invalid(item.path, "contains a non-finite value"))
    try:
        array = flat.reshape(shape).copy()
    except ValueError, OverflowError:
        # 要素のない次元が大きすぎるなど、NumPy の配列で表せない形
        raise FormatError(_invalid(shape_field.path, "too large")) from None
    return Tensor(name, array), stop


# ---- ノード


def _parse_ref(field: _Field) -> tuple[str, int]:
    """ノードの入力 `{"value": 番号}` か `{"tensor": 番号}` を読む。

    Args:
        field: `meta.nodes[i].inputs[j]`。

    Returns:
        `("value", 番号)` か `("tensor", 番号)` (範囲は `Graph.validate` が確かめる)。

    Raises:
        FormatError: value と tensor のちょうど一方でない。

    """
    o = field.obj(strict=True)
    value = o.opt("value")
    tensor = o.opt("tensor")
    o.finish()
    if value is not None and tensor is None:
        return ("value", value.index())
    if tensor is not None and value is None:
        return ("tensor", tensor.index())
    raise FormatError(
        _invalid(field.path, 'expected exactly one of "value" and "tensor"')
    )


def _parse_node(field: _Field, nsymbols: int, features: set[str]) -> Node:
    """ノードを読む。演算の名前と、演算ごとの引数 (キー・型・範囲) を確かめる。

    Args:
        field: `meta.nodes[i]`。
        nsymbols: 記号の数 (slice の端の次元が指せる記号)。
        features: モデルが宣言した必須の機能。

    Returns:
        ノード (引数は検査済みの meta の値)。

    Raises:
        FormatError: 知らない演算 (新しい読み手が要る形式)。

    """
    o = field.obj(strict=True)
    name = o.req("name").string()
    op_field = o.req("op")
    inputs = [_parse_ref(r) for r in o.req("inputs").array()]
    output = o.req("output").index()
    params_field = o.req("params")
    o.finish()
    params = params_field.obj(strict=True)
    op = op_field.string()
    if op in OP_FEATURES and op not in features:
        raise FormatError(
            _invalid(op_field.path, f"{op} must be declared in required_features")
        )
    parse_params = _PARAMS.get(op)
    if parse_params is None:
        raise FormatError(f"{op_field.path}: unknown operator {quote(op)}")
    parse_params(params, nsymbols)
    params.finish()
    return Node(name, op, inputs, output, params_field.value)


def _no_params(p: _Obj, nsymbols: int) -> None:
    """引数のない演算 (`params` のキーは `_Obj.finish` がすべて拒む)。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    """


def _parse_axis(p: _Obj, nsymbols: int) -> None:
    """軸 (`axis`) だけを引数にとる演算 (softmax と concat)。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    """
    p.req("axis").uint(MAX_RANK)


def _parse_conv2d(p: _Obj, nsymbols: int) -> None:
    """畳み込みの引数 (stride・pad・groups・activation) を読む。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    Raises:
        FormatError: groups が 0。

    """
    _ints(p.req("stride"), 2, 1)
    _ints(p.req("pad"), 4, 0)
    groups = p.req("groups").uint(MAX_VALUE_ELEMENTS)
    p.req("activation").choice("activation", _ACTIVATIONS)
    if groups == 0:
        raise FormatError(_invalid(p.path, "groups must be at least 1"))


def _parse_hard_sigmoid(p: _Obj, nsymbols: int) -> None:
    """線形変換の傾きと切片を有限の f32 として読む。"""
    p.req("alpha").f32()
    p.req("beta").f32()


def _parse_pool2d(p: _Obj, nsymbols: int) -> None:
    """プーリングの引数 (kernel・stride・pad) を読む。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    """
    _ints(p.req("kernel"), 2, 1)
    _ints(p.req("stride"), 2, 1)
    _ints(p.req("pad"), 4, 0)


def _parse_layer_norm(p: _Obj, nsymbols: int) -> None:
    """層の正規化の引数 (axis・epsilon) を読む。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    Raises:
        FormatError: epsilon が正でない (`f32` に丸めた値で)。

    """
    p.req("axis").uint(MAX_RANK)
    epsilon = p.req("epsilon")
    if epsilon.f32() <= 0:
        raise FormatError(_invalid(epsilon.path, "must be positive"))


def _parse_transpose(p: _Obj, nsymbols: int) -> None:
    """軸の並べ替え (`perm`) を読む。`0..len(perm)` の並べ替えで、8 個以下。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    Raises:
        FormatError: 並べ替えになっていない。

    """
    field = p.req("perm")
    perm = [v.uint(MAX_RANK) for v in field.array()]
    if len(perm) > MAX_RANK or sorted(perm) != list(range(len(perm))):
        raise FormatError(_invalid(field.path, "is not a permutation"))


def _parse_slice(p: _Obj, nsymbols: int) -> None:
    """切り出しの引数 (axis・start・end・step) を読む。端は次元 (記号の式でもよい)。

    Args:
        p: `params`。
        nsymbols: 記号の数。

    Raises:
        FormatError: step が 0。

    """
    p.req("axis").uint(MAX_RANK)
    _parse_dim(p.req("start"), nsymbols)
    _parse_dim(p.req("end"), nsymbols)
    step = p.req("step")
    if step.uint(MAX_VALUE_ELEMENTS) == 0:
        raise FormatError(_invalid(step.path, "must be at least 1"))


def _parse_resize_nearest2d(p: _Obj, nsymbols: int) -> None:
    _ints(p.req("scale"), 2, 1)


#: 演算の名前と、その引数を読む関数 (演算の一覧は graph.py の規則と同じ)。
_PARAMS: dict[str, Callable[[_Obj, int], None]] = {
    "conv2d": _parse_conv2d,
    "relu": _no_params,
    "resize_nearest2d": _parse_resize_nearest2d,
    "max_pool2d": _parse_pool2d,
    "avg_pool2d": _parse_pool2d,
    "matmul": _no_params,
    "layer_norm": _parse_layer_norm,
    "softmax": _parse_axis,
    "reshape": _no_params,
    "transpose": _parse_transpose,
    "concat": _parse_axis,
    "slice": _parse_slice,
    "add": _no_params,
    "mul": _no_params,
    "sigmoid": _no_params,
    "gelu": _no_params,
    "hard_sigmoid": _parse_hard_sigmoid,
    "global_avg_pool2d": _no_params,
}


# ---- 文字認識・golden・出自


def _check_detection(field: _Field, golden: _Field, graph: Graph) -> None:
    spec = field.obj(strict=True)
    for key, expected in DB_SPEC.items():
        spec.req(key).choice(key, (expected,))
    spec.finish()
    if len(graph.symbols) != 2 or any(s.multiple_of != 32 for s in graph.symbols):
        raise FormatError(
            "detection needs independent height and width in multiples of 32"
        )
    spatial = [Dim.symbol(0), Dim.symbol(1)]
    if graph.values[graph.input].dims != [
        Dim(const=1),
        Dim(const=3),
        *spatial,
    ] or graph.values[graph.output].dims != [Dim(const=1), Dim(const=1), *spatial]:
        raise FormatError("detection needs [1,3,H,W] input and [1,1,H,W] output")
    g = golden.obj(strict=True)
    _check_tolerance(g.req("tolerance"))
    entries = g.req("records").array()
    g.finish()
    if not entries:
        raise FormatError("detection needs at least one golden record")
    for entry in entries:
        r = entry.obj(strict=True)
        r.req("seed").uint(_U32_MAX)
        sizes = [s.uint(MAX_VALUE_ELEMENTS) for s in r.req("symbols").array()]
        if len(sizes) != 2 or not all(
            sym.accepts(v) for sym, v in zip(graph.symbols, sizes)
        ):
            raise FormatError(_invalid(entry.path, "unsupported detection dimensions"))
        shape = [s.uint(MAX_VALUE_ELEMENTS) for s in r.req("output_shape").array()]
        pixels = r.req("probabilities").array()
        r.finish()
        if shape != [1, 1, *sizes] or len(pixels) != sizes[0] * sizes[1]:
            raise FormatError(
                _invalid(entry.path, "detection map shape or length mismatch")
            )
        if any(not 0 <= v.f32() <= 1 for v in pixels):
            raise FormatError(
                _invalid(entry.path, "detection probability outside [0,1]")
            )


def _check_recognition(field: _Field, graph: Graph) -> None:
    """文字認識の仕様を検査し、グラフの入力と出力に照らす。

    Args:
        field: `meta.recognition`。
        graph: 検証済みのグラフ。

    """
    o = field.obj(strict=True)
    input_field = o.req("input")
    output_field = o.req("output")
    classes_field = o.req("classes")
    o.finish()
    _check_input_spec(input_field, graph)
    blank = _check_output_spec(output_field)
    _check_class_table(classes_field, blank, graph)


def _check_input_spec(field: _Field, graph: Graph) -> None:
    """前処理の規則を検査する。グラフの入力は `[1, channels, height, W]` (W は記号)。

    Args:
        field: `meta.recognition.input`。
        graph: 検証済みのグラフ。

    Raises:
        FormatError: グラフの入力の形か、幅の記号の範囲が合わない。

    """
    i = field.obj(strict=True)
    channels = i.req("channels").uint(_MAX_WINDOW)
    height = i.req("height").uint(_MAX_WINDOW)
    i.req("color").choice("color conversion", _COLOR_CONVERSIONS)
    i.req("resize").choice("resize rule", _RESIZE_RULES)
    n = i.req("normalize").obj(strict=True)
    n.req("scale").f32()
    n.req("offset").f32()
    n.finish()
    i.req("pad_value").f32()
    i.finish()

    dims = graph.values[graph.input].dims
    width = None
    if len(dims) == 4 and [d.const for d in dims[:3]] == [1, channels, height]:
        width = _symbol_of(dims[3])
    if width is None:
        raise FormatError(
            _invalid(
                field.path,
                f"the graph input must be [1, {channels}, {height}, W] with W a "
                f"symbol, not {_dims(dims)}",
            )
        )
    s = graph.symbols[width]
    # 前処理で決める入力の幅が、いつも受ける幅になるように
    if s.min % s.multiple_of or s.max % s.multiple_of:
        raise FormatError(
            _invalid(
                field.path,
                f"the width limits {s.min}..={s.max} must be multiples of "
                f"{s.multiple_of}",
            )
        )


def _check_output_spec(field: _Field) -> int:
    """出力の意味 (値の種類と blank のクラス) を検査する。

    Args:
        field: `meta.recognition.output`。

    Returns:
        blank のクラス。

    """
    out = field.obj(strict=True)
    out.req("values").choice("output values", _OUTPUT_VALUES)
    blank = out.req("blank").index()
    out.finish()
    return blank


def _check_class_table(field: _Field, blank: int, graph: Graph) -> None:
    """クラスの表を検査する。null は blank だけで、数はグラフの出力 `[1, T, C]` の C。

    Args:
        field: `meta.recognition.classes`。
        blank: blank のクラス。
        graph: 検証済みのグラフ。

    Raises:
        FormatError: 空の文字列か文字列でない項目があるか、null が blank だけでないか、
            クラスの数がグラフの出力と合わない。

    """
    labels = []
    for item in field.array():
        if item.value is not None and not (isinstance(item.value, str) and item.value):
            raise FormatError(
                _invalid(item.path, "expected a non-empty string or null")
            )
        labels.append(item.value)
    nulls = [i for i, label in enumerate(labels) if label is None]
    if nulls != [blank]:
        raise FormatError(
            _invalid(field.path, f"the blank class {blank} must be the only null entry")
        )
    dims = graph.values[graph.output].dims
    count = len(labels)
    if not (len(dims) == 3 and dims[0].const == 1 and dims[2].const == count):
        raise FormatError(
            _invalid(
                field.path,
                f"{count} classes do not match the graph output {_dims(dims)} "
                f"(expected [1, T, {count}])",
            )
        )


def _check_golden(field: _Field, graph: Graph) -> None:
    """Golden を検査し、記録の幅と出力の形をグラフに照らす。

    Args:
        field: `meta.golden`。
        graph: 検証済みのグラフ。

    Raises:
        FormatError: 記号が入力の幅だけのモデルでないか、記録がない。

    """
    o = field.obj(strict=True)
    tolerance_field = o.req("tolerance")
    records_field = o.req("records")
    o.finish()
    tolerance = _check_tolerance(tolerance_field)
    # golden の入力は記号 1 つ (幅) で決まる
    dims = graph.values[graph.input].dims
    width = _symbol_of(dims[-1]) if dims and len(graph.symbols) == 1 else None
    if width is None:
        raise FormatError(
            _invalid(
                field.path,
                "golden records need a model whose only symbol is the input width",
            )
        )
    records = records_field.array()
    if not records:
        raise FormatError(
            _invalid(records_field.path, "at least one record is required")
        )
    for record in records:
        _check_golden_record(record, graph, width, tolerance)


def _check_tolerance(field: _Field) -> Tolerance:
    """Golden の許容誤差を検査する。`abs >= 0`、`0 <= rel < 1` (`f32` に丸めた値で)。

    Args:
        field: `meta.golden.tolerance`。

    Returns:
        許容誤差。

    Raises:
        FormatError: 範囲の外。

    """
    t = field.obj(strict=True)
    tolerance = Tolerance(t.req("abs").f32(), t.req("rel").f32())
    t.finish()
    if not (tolerance.abs >= 0 and 0 <= tolerance.rel < 1):
        raise FormatError(_invalid(field.path, "needs abs >= 0 and 0 <= rel < 1"))
    return tolerance


def _check_golden_record(
    item: _Field, graph: Graph, width_symbol: int, tolerance: Tolerance
) -> None:
    """Golden の記録を 1 つ検査する。

    幅はモデルが受ける幅 (記号 `width_symbol` の値)、出力の形はその幅でのモデルの
    出力 `[1, T, C]` で、T フレームの上位 2 クラスを持つ。

    Args:
        item: `meta.golden.records[i]`。
        graph: 検証済みのグラフ。
        width_symbol: 幅の記号の番号。
        tolerance: 許容誤差。

    Raises:
        FormatError: 幅、出力の形、フレームの数がモデルと合わない。

    """
    r = item.obj(strict=True)
    r.req("seed").uint(_U32_MAX)
    width_field = r.req("width")
    width = width_field.uint(MAX_SYMBOL_VALUE)
    shape_field = r.req("output_shape")
    output_shape = [d.uint(MAX_VALUE_ELEMENTS) for d in shape_field.array()]
    top2_field = r.req("top2")
    r.finish()

    if not graph.symbols[width_symbol].accepts(width):
        raise FormatError(
            _invalid(width_field.path, "the width is not accepted by the model")
        )
    try:
        declared = graph.shapes([width])[graph.output]
    except GraphError as e:
        raise FormatError(_invalid(item.path, str(e))) from None
    if declared != output_shape:
        raise FormatError(
            _invalid(shape_field.path, f"does not match the model output {declared}")
        )
    if len(output_shape) != 3 or output_shape[0] != 1:
        raise FormatError(
            _invalid(shape_field.path, "golden needs an output [1, T, C]")
        )
    _, frames, classes = output_shape
    frame_fields = top2_field.array()
    if len(frame_fields) != frames:
        raise FormatError(
            _invalid(
                top2_field.path,
                f"{len(frame_fields)} frames recorded for {frames} output frames",
            )
        )
    for frame in frame_fields:
        _check_top2(frame, classes, tolerance)


def _check_top2(frame: _Field, classes: int, tolerance: Tolerance) -> None:
    """1 フレームの上位 2 クラス `[[class, value], [class, value]]` を検査する。

    Args:
        frame: `meta.golden.records[i].top2[j]`。
        classes: クラスの数。
        tolerance: 許容誤差。

    Raises:
        FormatError: 組の形が違うか、クラスが範囲の外か、1 位と 2 位が許容幅の中で
            入れ替わりうる。

    """
    pairs = frame.array()
    if len(pairs) != 2:
        raise FormatError(_invalid(frame.path, "expected two [class, value] pairs"))
    entry = []
    for pair in pairs:
        items = pair.array()
        if len(items) != 2:
            raise FormatError(_invalid(pair.path, "expected [class, value]"))
        cls = items[0].index()
        if cls >= classes:
            raise FormatError(_invalid(items[0].path, "class is out of range"))
        entry.append((cls, items[1].f32()))
    (c1, v1), (c2, v2) = entry
    # 1 位と 2 位の差が許容幅の和より大きいこと (誤差の範囲で順位が入れ替わらない)。
    # golden.record と同じく float32 で計算する
    with np.errstate(over="ignore"):
        margin = np.float32(v1) - np.float32(v2)
        close = margin <= tolerance.band(v1) + tolerance.band(v2)
    if c1 == c2 or close:
        raise FormatError(
            _invalid(
                frame.path, "the top two classes must differ by more than the tolerance"
            )
        )


def _check_source(field: _Field) -> None:
    """元のファイル (上流での `path` と `sha256`) を検査する。

    Args:
        field: `meta.provenance.model` か `meta.provenance.charset`。

    Raises:
        FormatError: `sha256` が小文字の 16 進 64 桁でない。

    """
    o = field.obj(strict=False)
    o.req("path").string()
    sha = o.req("sha256")
    if not _SHA256.fullmatch(sha.string()):
        raise FormatError(_invalid(sha.path, "expected 64 lowercase hex digits"))


def _check_provenance(field: _Field) -> None:
    """出自を検査する。知らないキーは、どの階層でも無視する。

    Args:
        field: `meta.provenance`。

    Raises:
        FormatError: `converter.options` がオブジェクトでない。

    """
    o = field.obj(strict=False)
    for key in ("repository", "revision"):
        value = o.opt(key)
        if value is not None:
            value.string()
    _check_source(o.req("model"))
    charset = o.opt("charset")
    if charset is not None:
        _check_source(charset)
    o.req("license").string()
    converter = o.req("converter").obj(strict=False)
    converter.req("name").string()
    converter.req("version").string()
    options = converter.req("options")
    if not isinstance(options.value, dict):
        raise FormatError(_invalid(options.path, "expected an object"))
