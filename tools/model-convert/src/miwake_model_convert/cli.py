"""コマンドライン (`miwake-model-convert convert | verify | inspect`)。"""

from __future__ import annotations

import argparse
import collections
import errno
import io
import json
import os
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from miwake_model_convert import mwk, schema
from miwake_model_convert.errors import InputError, read_file, write_file
from miwake_model_convert.golden import Tolerance
from miwake_model_convert.options import Options


def _widths(text: str) -> list[int]:
    return [int(w) for w in text.split(",") if w.strip()]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="miwake-model-convert",
        description="Convert ONNX models to the miwake .mwk format and verify them.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 既定値は Options のものを使う (convert を直接呼ぶときと同じ結果にする)
    d = Options()
    c = sub.add_parser("convert", help="convert an OCR recognition model (CTC)")
    c.add_argument("model", type=Path, help="the ONNX model")
    c.add_argument("--charset", type=Path, required=True, help="one class per line")
    c.add_argument("-o", "--output", type=Path, required=True, help="the .mwk to write")
    c.add_argument("--dtype", choices=sorted(mwk.DTYPES), default=d.dtype)
    c.add_argument("--min-width", type=int, default=d.min_width)
    c.add_argument("--max-width", type=int, default=d.max_width)
    c.add_argument("--width-multiple", type=int, default=d.width_multiple)
    c.add_argument("--probe-widths", type=_widths, default=d.probe_widths)
    c.add_argument("--golden-widths", type=_widths, default=d.golden_widths)
    c.add_argument("--seed", type=int, default=d.seed)
    c.add_argument("--seed-tries", type=int, default=d.seed_tries)
    c.add_argument("--abs-tol", type=float, default=d.tolerance.abs)
    c.add_argument("--rel-tol", type=float, default=d.tolerance.rel)
    c.add_argument(
        "--upstream-repo", help="public ID, e.g. huggingface:org/name (no local paths)"
    )
    c.add_argument("--upstream-revision", help="the upstream revision (commit)")
    c.add_argument("--upstream-model-path", help="path of the model in the upstream")
    c.add_argument(
        "--upstream-charset-path", help="path of the charset in the upstream"
    )
    c.add_argument("--license", required=True, help="SPDX license identifier")

    det = sub.add_parser("convert-detection", help="convert a DB line detection model")
    det.add_argument("model", type=Path)
    det.add_argument("-o", "--output", type=Path, required=True)
    det.add_argument("--license", required=True)
    det.add_argument("--dtype", choices=sorted(mwk.DTYPES), default="f32")
    det.add_argument("--upstream-repo")
    det.add_argument("--upstream-revision")

    v = sub.add_parser("verify", help="check the golden records with ONNX Runtime")
    v.add_argument("file", type=Path)
    v.add_argument("--onnx", type=Path, help="also compare with the original ONNX")
    v.add_argument("--charset", type=Path, help="also compare with the charset")

    i = sub.add_parser("inspect", help="print a summary of a .mwk file")
    i.add_argument("file", type=Path)
    i.add_argument("--json", action="store_true", help="print the whole metadata")
    return p


def _inspect(path: Path, as_json: bool) -> None:
    container = mwk.unpack(read_file(path))
    if as_json:
        # 検査の前の生のメタデータ (項目の欠けたファイルも調べられるように)。
        # 端末やパイプの文字コードによらず正しい JSON になるように、ASCII で書く
        print(json.dumps(container.meta, indent=1))
        return
    # 概要は、読み手と同じ検査を通ったモデルから書く
    model = schema.read_model(container)
    meta, graph = model.meta, model.graph
    print(f"format    {model.major}.{model.minor}")
    print(f"kind      {meta['kind']}")
    for s in graph.symbols:
        print(f"symbol    {s.name} in {s.min}..={s.max}, multiple of {s.multiple_of}")
    print(f"input     {[d.to_json() for d in graph.values[graph.input].dims]}")
    print(f"output    {[d.to_json() for d in graph.values[graph.output].dims]}")
    by_dtype = collections.Counter()
    for t in graph.tensors:
        by_dtype[str(t.array.dtype)] += t.array.size
    print(f"tensors   {len(graph.tensors)} ({dict(by_dtype)} elements)")
    ops = collections.Counter(n.op for n in graph.nodes)
    print(f"operators {len(graph.nodes)}: {dict(sorted(ops.items()))}")
    rec = meta.get("recognition")
    if rec:
        classes = rec["classes"]
        print(f"input     {rec['input']}")
        print(f"output    {rec['output']}")
        print(f"classes   {len(classes)}: {classes[:8]} ... {classes[-3:]}")
    gold = meta["golden"]
    if meta["kind"] == schema.OCR_DETECTION_DB:
        sizes = [r["symbols"] for r in gold["records"]]
        print(f"golden    [H,W] {sizes}, tolerance {gold['tolerance']}")
    else:
        widths = [r["width"] for r in gold["records"]]
        print(f"golden    widths {widths}, tolerance {gold['tolerance']}")
    print(f"provenance {json.dumps(meta['provenance'], ensure_ascii=False)}")


@contextmanager
def _ignore_closed_pipe() -> Generator[None]:
    """標準出力の読み手が閉じたら、以後の表示だけを捨てる。

    Raises:
        OSError: 閉じたパイプ以外への書き込みに失敗した。

    """
    try:
        yield
    except OSError as e:
        # Windows の CRT は、閉じたパイプへの書き込みに EINVAL を返す。
        if not isinstance(e, BrokenPipeError) and not (
            os.name == "nt"
            and e.errno == errno.EINVAL
            and stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)
        ):
            raise
        # 終了時に残ったバッファを同じパイプへ書き直すのを防ぐ。
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())


def _log(message: str) -> None:
    with _ignore_closed_pipe():
        print(message)


def main(argv: list[str] | None = None) -> int:
    """コマンドラインの入口。

    利用者が渡したものを扱えないこと (`InputError`) は `error: ...` の 1 行にして
    終了コード 2 を返す。ほかの例外は変換器の中の誤りなので、そのまま外へ出す。

    Args:
        argv: 引数 (省略時は sys.argv)。

    Returns:
        終了コード (成功は 0、検証の不一致は 1、エラーは 2)。

    """
    # 端末の文字コードで表せない文字 (文字表の絵文字など) は、止まらずに \U0001f1ef の
    # 形で書く
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    args = _parser().parse_args(argv)
    try:
        if args.command == "convert":
            from miwake_model_convert.convert import convert

            options = Options(
                dtype=args.dtype,
                min_width=args.min_width,
                max_width=args.max_width,
                width_multiple=args.width_multiple,
                probe_widths=args.probe_widths,
                golden_widths=args.golden_widths,
                seed=args.seed,
                seed_tries=args.seed_tries,
                tolerance=Tolerance(args.abs_tol, args.rel_tol),
                repository=args.upstream_repo,
                revision=args.upstream_revision,
                model_path=args.upstream_model_path,
                charset_path=args.upstream_charset_path,
                license=args.license,
            )
            result = convert(args.model, args.charset, options, log=_log)
            for note in result.notes:
                _log(f"note: {note}")
            write_file(args.output, result.data)
            _log(f"wrote {args.output.name}: {len(result.data) / 1048576:.1f} MiB")
            return 0
        if args.command == "convert-detection":
            from miwake_model_convert.detection import convert_detection

            result = convert_detection(
                args.model,
                dtype=args.dtype,
                license=args.license,
                repository=args.upstream_repo,
                revision=args.upstream_revision,
                log=_log,
            )
            write_file(args.output, result.data)
            _log(f"wrote {args.output.name}: {len(result.data) / 1048576:.1f} MiB")
            return 0
        if args.command == "verify":
            from miwake_model_convert.verify import verify

            ok = verify(args.file, args.onnx, args.charset, log=_log)
            _log("verified" if ok else "verification failed")
            return 0 if ok else 1
        with _ignore_closed_pipe():
            _inspect(args.file, args.json)
        return 0
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def entrypoint() -> int:
    """プロセスとして呼ぶときの入口。

    Returns:
        表示の中断にかかわらず、コマンドの終了コード。

    """
    try:
        return main()
    finally:
        # 短い出力や --help でも、終了コードを変えずに書き込みエラーを処理する。
        with _ignore_closed_pipe():
            sys.stdout.flush()
