"""Convert the pinned recognition weights, then compare the output with ONNX Runtime."""

import hashlib
import json
import re
import subprocess
import sys
from compression import zstd
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from miwake_model_convert import mwk
from miwake_model_convert.cli import main as converter


def restore_classifier(upstream: Path, patch: Path, adapter: dict) -> None:
    """Restore only the pinned, approved model from the upstream prefix dictionary."""
    if patch.stat().st_size > 16 << 20:
        raise ValueError("classifier patch exceeds size limit")
    delta = patch.read_bytes()
    if hashlib.sha256(delta).hexdigest() != adapter["sha256"]:
        raise ValueError("classifier patch checksum mismatch")
    size = adapter["output_size"]
    if not isinstance(size, int) or not 0 < size <= 512 << 20:
        raise ValueError("invalid reconstructed model length")
    dictionary = zstd.ZstdDict(upstream.read_bytes(), is_raw=True)
    decoder = zstd.ZstdDecompressor(
        zstd_dict=dictionary.as_prefix,
        options={zstd.DecompressionParameter.window_log_max: 27},
    )
    data = decoder.decompress(delta, max_length=size + 1)
    if len(data) != size or not decoder.eof or decoder.unused_data:
        raise ValueError("invalid classifier patch frame or output length")
    if hashlib.sha256(data).hexdigest() != adapter["model_sha256"]:
        raise ValueError("reconstructed model checksum mismatch")
    upstream.write_bytes(data)


def build(source: Path, output: Path, work: Path, patch: Path) -> None:
    """Download the pinned weights into temporary storage and verify the converted MWK."""
    recipe = json.loads((source / "source.json").read_text(encoding="utf-8"))
    provider, _, repository = recipe["repository"].partition(":")
    revision = recipe["revision"]
    if provider != "huggingface" or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected a Hugging Face repository pinned to a commit")
    model_path = quote(recipe["model"]["path"])
    url = f"https://huggingface.co/{quote(repository)}/resolve/{revision}/{model_path}"
    weights = work / "rec.onnx"
    subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "300",
            "--output",
            str(weights),
            url,
        ],
        check=True,
    )
    charset = source / "dict.txt"
    for key, path in (("model", weights), ("charset", charset)):
        with path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != recipe[key]["sha256"]
            ):
                raise ValueError(f"{key} does not match its pinned SHA-256")
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = recipe["adapter"]
    restore_classifier(weights, patch, adapter)
    if converter(
        [
            "convert",
            str(weights),
            "--charset",
            str(charset),
            "-o",
            str(output),
            "--license",
            recipe["license"],
        ]
    ):
        raise SystemExit("model conversion failed")
    model = mwk.unpack(output.read_bytes())
    if (
        model.major != 2
        or hashlib.sha256(model.payload).hexdigest() != adapter["payload_sha256"]
    ):
        raise ValueError("release model differs from the evaluated MWK v2 weights")
    model.meta["provenance"]["fine_tuning"] = {
        "method": "PP-OCRv5 CTC classifier fine-tuning",
        "base_repository": recipe["repository"],
        "base_revision": revision,
        "base_model": recipe["model"],
        "base_charset": recipe["charset"],
    }
    output.write_bytes(mwk.pack(model.meta, model.payload))
    if converter(
        ["verify", str(output), "--onnx", str(weights), "--charset", str(charset)]
    ):
        raise SystemExit("model verification failed")


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        build(Path(sys.argv[1]), Path(sys.argv[2]), Path(work), Path(sys.argv[3]))
