"""`.mwk` の golden を ONNX Runtime で確かめる。"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx

from miwake_model_convert import golden, mwk, ortexec
from miwake_model_convert.charset import read_charset
from miwake_model_convert.golden import Tolerance


def verify(
    path: Path,
    onnx_path: Path | None = None,
    charset_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> bool:
    """ファイルを検証する。

    - 物理形式と、すべての幅でのグラフの形
    - golden: 記録した種と幅の入力で、ファイルのグラフと重みを ONNX Runtime で実行し、
      記録と照らす (Rust の `Model::verify_golden` と同じ規則)
    - `onnx_path` があれば、元の ONNX とハッシュが一致し、argmax が変わらないこと
    - `charset_path` があれば、文字表とハッシュが一致し、クラスの表が同じになること

    Args:
        path: `.mwk` のファイル。
        onnx_path: 元の ONNX。
        charset_path: 元の文字表。
        log: 経過を書く関数。

    Returns:
        すべて一致すれば True。

    """
    container = mwk.unpack(path.read_bytes())
    meta = container.meta
    graph = mwk.read_graph(container)
    graph.validate()
    log(f"{path.name}: format {container.major}.{container.minor}, kind {meta['kind']}")
    tol = Tolerance(**meta["golden"]["tolerance"])
    provenance = meta["provenance"]
    ok = True

    original = None
    if onnx_path is not None:
        digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
        if digest != provenance["model"]["sha256"]:
            log(f"  NG: {onnx_path.name} is not the model this file was converted from")
            ok = False
        original = ortexec.session(onnx.load(str(onnx_path)))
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
        width = rec["width"]
        sess = ortexec.session(ortexec.to_onnx(graph, [width]))
        x = golden.lcg_input(rec["seed"], graph.shapes([width])[graph.input])
        y = ortexec.run(sess, x)
        res = golden.check(rec, y, tol)
        status = "ok" if res.mismatches == 0 else "NG"
        log(
            f"  golden width {width}: {status} ({res.frames} frames, "
            f"{res.mismatches} mismatches, max error {res.max_abs_error:.3g})"
        )
        ok &= res.mismatches == 0
        if original is not None:
            y0 = ortexec.run(original, x)
            changed = int(np.count_nonzero(np.argmax(y0[0], -1) != np.argmax(y[0], -1)))
            diff = float(np.max(np.abs(y0 - y)))
            status = "ok" if changed == 0 else "NG"
            log(
                f"  original width {width}: {status} ({changed} argmax changes, "
                f"max |original - file| {diff:.3g})"
            )
            ok &= changed == 0
    return ok
