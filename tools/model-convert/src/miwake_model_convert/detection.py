"""DB 行検出モデルの変換と、確率マップの照合。"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from miwake_model_convert import (
    CONVERTER_NAME,
    __version__,
    golden,
    mwk,
    ortexec,
    schema,
)
from miwake_model_convert.convert import Result
from miwake_model_convert.graph import OP_FEATURES, Symbol
from miwake_model_convert.onnx_import import (
    ConversionError,
    import_onnx,
    load,
    probe,
    read_onnx,
)


def check_map(
    values: np.ndarray, expected: np.ndarray, tolerance: golden.Tolerance
) -> tuple[bool, float]:
    if values.shape != expected.shape or not np.all(np.isfinite(values)):
        return False, float("inf")
    delta = np.abs(values - expected)
    return bool(
        np.all(delta <= tolerance.abs + tolerance.rel * np.abs(expected))
    ), float(delta.max())


def convert_detection(
    path: Path,
    *,
    dtype: str,
    license: str,
    repository: str | None = None,
    revision: str | None = None,
    seed: int = 12345,
    tolerance: golden.Tolerance = golden.Tolerance(0.003, 0.001),
    log: Callable[[str], None] = print,
) -> Result:
    model, digest, external_data = read_onnx(path)
    original = ortexec.session(model, path.name)
    source = load(model, detection=True)
    h, w = Symbol("H", 32, 1088, 32), Symbol("W", 32, 1920, 32)
    sizes = [(32, 32), (64, 32), (32, 64), (64, 96), (96, 64), (160, 128)]
    measured = probe(model, source, sizes, seed, path.name)
    graph = import_onnx(source, measured, dtype, w, h).graph
    graph.validate()
    if graph.nodes[-1].op != "sigmoid" or graph.nodes[-1].output != graph.output:
        raise ConversionError("a DB detection graph must end with Sigmoid")
    records = []
    for height, width in [(64, 96), (96, 64)]:
        dims = [height, width]
        tensor = golden.lcg_input(seed, [1, 3, *dims])
        expected = ortexec.run(original, tensor, path.name)
        session = ortexec.session(
            ortexec.to_onnx(graph, dims), "converted detection graph"
        )
        result = ortexec.run(session, tensor, "converted detection graph")
        ok, error = check_map(result, expected, tolerance)
        if not ok:
            raise ConversionError(
                f"detection map {height}x{width} differs from ONNX (max {error:.4g}); try --dtype f32"
            )
        records.append(
            {
                "seed": seed,
                "symbols": dims,
                "output_shape": list(result.shape),
                "probabilities": result.ravel().tolist(),
            }
        )
        log(
            f"  golden: {height}x{width}, {result.size} probabilities, max ONNX difference {error:.4g}"
        )
    graph_meta, payload = mwk.graph_meta(graph)
    meta = {
        "kind": schema.OCR_DETECTION_DB,
        "required_features": sorted(
            {schema.OCR_DETECTION_DB}
            | OP_FEATURES.intersection(n.op for n in graph.nodes)
        ),
        **graph_meta,
        "detection": dict(schema.DB_SPEC),
        "golden": {"tolerance": tolerance.to_json(), "records": records},
        "provenance": {
            **({"repository": repository} if repository else {}),
            **({"revision": revision} if revision else {}),
            "model": {"path": path.name, "sha256": digest},
            **({"external_data": external_data} if external_data else {}),
            "license": license,
            "converter": {
                "name": CONVERTER_NAME,
                "version": __version__,
                "options": {"dtype": dtype, "probe_shapes": sizes},
            },
        },
    }
    data = mwk.pack(meta, payload)
    schema.read_model(mwk.unpack(data))
    return Result(data, meta, graph, [])
