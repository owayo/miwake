"""`.mwk` の golden を ONNX Runtime で確かめる。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from miwake_model_convert import golden, mwk, ortexec, schema
from miwake_model_convert.charset import read_charset
from miwake_model_convert.detection import check_map
from miwake_model_convert.errors import read_file
from miwake_model_convert.golden import Tolerance
from miwake_model_convert.onnx_import import read_onnx


def _matches_external_data(recorded: object, files: list[dict[str, str]]) -> bool:
    if not isinstance(recorded, list) or len(recorded) != len(files):
        return False
    # provenance の中では、外部ファイルの各項目でも未知のキーを無視する。
    return all(
        isinstance(item, dict)
        and item.get("path") == source["path"]
        and item.get("sha256") == source["sha256"]
        for item, source in zip(recorded, files, strict=True)
    )


def verify(
    path: Path,
    onnx_path: Path | None = None,
    charset_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> bool:
    """ファイルを検証する。

    - 物理形式と meta、すべての幅でのグラフの形 (Rust の読み手と同じ規則。
      `schema.read_model`)
    - golden: 記録した種と幅の入力で、ファイルのグラフと重みを ONNX Runtime で実行し、
      記録と照らす (Rust の `Model::verify_golden` と同じ規則)
    - `onnx_path` があれば、元の ONNX と記録のある外部ファイルのハッシュが一致し、
      argmax が変わらないこと
    - `charset_path` があれば、文字表とハッシュが一致し、クラスの表が同じになること

    一致しないことは戻り値で返す。ファイルが規則に合わなければ `FormatError` か
    `GraphError`、ファイルを読めなければ `FileAccessError`、元の ONNX を ONNX として
    読めなければ `ConversionError`、ONNX Runtime がモデルを受け付けないか実行に失敗
    すれば `OnnxRuntimeError`、文字表を UTF-8 として読めなければ `CharsetError` に
    なる (どれも `InputError`)。

    Args:
        path: `.mwk` のファイル。
        onnx_path: 元の ONNX。
        charset_path: 元の文字表。
        log: 経過を書く関数。

    Returns:
        すべて一致すれば True。

    """
    model = schema.read_model(mwk.unpack(read_file(path)))
    meta, graph = model.meta, model.graph
    log(f"{path.name}: format {model.major}.{model.minor}, kind {meta['kind']}")
    tol = Tolerance(**meta["golden"]["tolerance"])
    provenance = meta["provenance"]
    ok = True
    # 誤りの文でファイルのグラフを指す名前
    converted = f"the graph of {path.name}"

    # 元の ONNX のセッションと、誤りの文でそれを指す名前
    original = None
    if onnx_path is not None:
        source, digest, external_data = read_onnx(onnx_path)
        matches = digest == provenance["model"]["sha256"]
        if "external_data" in provenance:
            matches &= _matches_external_data(provenance["external_data"], external_data)
        elif matches and external_data:
            log("  warning: external data was not verified (no hashes in provenance)")
        if not matches:
            log(f"  NG: {onnx_path.name} is not the model this file was converted from")
            ok = False
        original_sess = ortexec.session(source, onnx_path.name)
        inputs = len(original_sess.get_inputs())
        outputs = len(original_sess.get_outputs())
        if inputs != 1 or outputs != 1:
            log(
                f"  NG: {onnx_path.name} must have one input and one output "
                f"(inputs: {inputs}, outputs: {outputs})"
            )
            ok = False
        else:
            original = (original_sess, onnx_path.name)
    if charset_path is not None:
        charset = read_charset(charset_path)
        classes = meta.get("recognition", {}).get("classes")
        if charset.sha256 != provenance.get("charset", {}).get("sha256"):
            log(f"  NG: {charset_path.name} is not the charset of this file")
            ok = False
        elif charset.labels != classes:
            log("  NG: the class table differs from the charset")
            ok = False
        else:
            log(f"  charset: {len(classes)} classes match")

    for rec in meta["golden"]["records"]:
        if meta["kind"] == schema.OCR_DETECTION_DB:
            dims = rec["symbols"]
            x = golden.lcg_input(rec["seed"], [1, 3, *dims])
            sess = ortexec.session(ortexec.to_onnx(graph, dims), converted)
            y = ortexec.run(sess, x, converted)
            expected = np.array(rec["probabilities"], dtype=np.float32).reshape(
                rec["output_shape"]
            )
            matches, error = check_map(y, expected, tol)
            log(
                f"  golden map {dims}: {'ok' if matches else 'NG'}, max difference {error:.4g}"
            )
            ok &= matches
            if original is not None:
                original_y = ortexec.run(original[0], x, original[1])
                matches, error = check_map(y, original_y, tol)
                log(
                    f"  original map {dims}: {'ok' if matches else 'NG'}, max difference {error:.4g}"
                )
                ok &= matches
            continue
        width = rec["width"]
        sess = ortexec.session_for(graph, width, converted)
        x = golden.input_for(graph, rec["seed"], width)
        y = ortexec.run(sess, x, f"{converted} at width {width}")
        res = golden.check(rec, y, tol)
        status = "ok" if res.mismatches == 0 else "NG"
        log(
            f"  golden width {width}: {status} ({res.frames} frames, "
            f"{res.mismatches} mismatches, max error {res.max_abs_error:.3g})"
        )
        ok &= res.mismatches == 0
        if original is not None:
            original_sess, original_name = original
            y0 = ortexec.run(original_sess, x, f"{original_name} at width {width}")
            if y0.shape != y.shape:
                log(
                    f"  original width {width}: NG (output shape {y0.shape}, "
                    f"expected {y.shape})"
                )
                ok = False
                continue
            changed = golden.argmax_changes(y0, y).size
            diff = float(np.max(np.abs(y0 - y)))
            status = "ok" if changed == 0 else "NG"
            log(
                f"  original width {width}: {status} ({changed} argmax changes, "
                f"max |original - file| {diff:.3g})"
            )
            ok &= changed == 0
    return ok
