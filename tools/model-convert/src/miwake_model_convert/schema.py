"""`.mwk` の meta を検査し、読み手が受け付けるモデルにする。

規則は Rust の読み手 (crates/miwake-nn/src/schema.rs) と同じ。`inspect` と `verify`、
変換の直後の読み直しは、この検査を通してからファイルを使う。

知らないキーは、最上位と `provenance` (情報だけの節) では無視し、ほかの節では拒む。
意味を変えるキーを古い読み手が黙って読み飛ばさないように。意味のある値には既定値を
置かず、すべて必須にする。誤りは Rust の読み手と同じ順に見つけ、同じ文で場所
(`meta.golden.records[0].width` など) を名指しする。JSON の型も Rust と同じく厳しく
見る (真偽値は数ではなく、`3.0` は整数ではない)。

グラフの節 (symbols・values・tensors・nodes・inputs・outputs) は、キーがあって配列で
あることを確かめてから `mwk.read_graph` で読み、`Graph.validate` で確かめる。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from miwake_model_convert.golden import Tolerance
from miwake_model_convert.graph import (
    MAX_SYMBOL_VALUE,
    MAX_VALUE_ELEMENTS,
    Dim,
    Graph,
    GraphError,
)
from miwake_model_convert.mwk import Container, FormatError, read_graph

#: 文字認識 (CTC) のモデルの種類。
OCR_RECOGNITION_CTC = "ocr.recognition.ctc"
#: この読み手が知っているモデルの種類。
KINDS = (OCR_RECOGNITION_CTC,)

#: グラフの節 (最上位の配列)。
_GRAPH_FIELDS = ("symbols", "values", "tensors", "nodes", "inputs", "outputs")
#: 色の変換。
_COLOR_CONVERSIONS = ("gray_bt601_q8",)
#: 縮尺の規則。
_RESIZE_RULES = ("bilinear_asymmetric",)
#: 出力の値の意味。
_OUTPUT_VALUES = ("probabilities", "logits", "log_probabilities")
#: 窓・ストライド・埋め草と、文字認識の入力のチャネル数と高さの上限。
_MAX_WINDOW = 1 << 16
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1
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

    検査の順は Rust の読み手と同じ。必須の機能、種類、グラフの節、golden の有無、
    provenance、グラフ (参照・順序・形・メモリの量)、recognition、golden の順に見る。
    グラフの誤りは `Graph.validate` の `GraphError` になる。

    Args:
        container: 検証済みの区間 (`mwk.unpack` の結果)。

    Returns:
        検査済みのモデル。

    Raises:
        FormatError: meta が規則に合わないか、対応しない機能や種類を使う。

    """
    root = _Obj("meta", container.meta, strict=False)
    # 必須の機能を最初に見る。新しい機能を使うモデルは、ほかの検査より先に報告する
    features = root.req("required_features").array()
    if features:
        first = features[0].value
        name = first if isinstance(first, str) else "?"
        raise FormatError(
            f"the model requires the feature {_quote(name)}, which this reader "
            "does not support; use a newer miwake"
        )
    kind = root.req("kind").string()
    if kind not in KINDS:
        raise FormatError(f"unknown model kind {_quote(kind)}")
    for key in _GRAPH_FIELDS:
        root.req(key).array()
    graph = read_graph(container)
    recognition = root.opt("recognition")
    golden = root.req("golden")
    _check_provenance(root.req("provenance"))
    graph.validate()
    if kind == OCR_RECOGNITION_CTC:
        if recognition is None:
            raise FormatError(
                "invalid metadata: meta.recognition is required for kind "
                f"{_quote(kind)}"
            )
        _check_recognition(recognition, graph)
    _check_golden(golden, graph)
    return Model(container.major, container.minor, container.meta, graph)


# ---- JSON の取り出し


def _quote(text: str) -> str:
    """名前を二重引用符で囲む (Rust の `{:?}` と同じ表し方)。

    Args:
        text: 名前。

    Returns:
        JSON の文字列の表し方。

    """
    return json.dumps(text, ensure_ascii=False)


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
            raise FormatError(f"{self.path}: unknown {what} {_quote(name)}")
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
            raise FormatError(_invalid(self.path, f"the key {_quote(key)} is required"))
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


# ---- 文字認識・golden・出自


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
