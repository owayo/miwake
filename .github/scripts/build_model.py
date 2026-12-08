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

import yaml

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


def check_digest(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path.name} does not match its pinned SHA-256")


def download(base: str, entry: dict, destination: Path) -> None:
    url = base + quote(entry["path"])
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
            str(destination),
            url,
        ],
        check=True,
    )
    check_digest(destination, entry["sha256"])


def build(source: Path, output: Path, work: Path, patch: Path | None = None) -> None:
    """Download the pinned weights into temporary storage and verify the converted MWK."""
    profile = source / "source.json" if source.is_dir() else source
    recipe = json.loads(profile.read_text(encoding="utf-8"))
    provider, _, repository = recipe["repository"].partition(":")
    revision = recipe["revision"]
    if provider != "huggingface" or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected a Hugging Face repository pinned to a commit")
    base = f"https://huggingface.co/{quote(repository)}/resolve/{revision}/"
    weights = work / "rec.onnx"
    download(base, recipe["model"], weights)
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = recipe.get("adapter")
    if adapter is not None:
        if patch is None:
            raise ValueError("the classifier patch is required by this recipe")
        charset = profile.parent / "dict.txt"
        check_digest(charset, recipe["charset"]["sha256"])
        restore_classifier(weights, patch, adapter)
    else:
        settings = work / "inference.yml"
        download(base, recipe["settings"], settings)
        labels = yaml.safe_load(settings.read_text(encoding="utf-8"))["PostProcess"][
            "character_dict"
        ]
        charset = work / "dict.txt"
        charset.write_text(
            "".join(f"{c}\n" for c in labels), encoding="utf-8", newline="\n"
        )
        check_digest(charset, recipe["charset"]["sha256"])
        if source.is_dir():
            check_digest(source / "dict.txt", recipe["charset"]["sha256"])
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
    expected_weights = (
        adapter["payload_sha256"] if adapter else recipe["payload_sha256"]
    )
    if (
        model.major != 2
        or hashlib.sha256(model.payload).hexdigest() != expected_weights
    ):
        raise ValueError("release model differs from the evaluated MWK v2 weights")
    provenance = model.meta["provenance"]
    if adapter:
        provenance["fine_tuning"] = {
            "method": "PP-OCRv5 CTC classifier fine-tuning",
            "base_repository": recipe["repository"],
            "base_revision": revision,
            "base_model": recipe["model"],
            "base_charset": recipe["charset"],
        }
    else:
        provenance.update(
            repository=recipe["repository"],
            revision=revision,
            model=recipe["model"],
            charset=recipe["charset"],
            character_dict_source=recipe["settings"],
        )
        # The release carries the evaluated reference samples even on CPUs where ORT's
        # last bits differ. verify below runs those samples against both graphs.
        model.meta["golden"] = recipe["golden"]
    output.write_bytes(mwk.pack(model.meta, model.payload))
    if not adapter:
        check_digest(output, recipe["mwk_sha256"])
    if converter(
        ["verify", str(output), "--onnx", str(weights), "--charset", str(charset)]
    ):
        raise SystemExit("model verification failed")


if __name__ == "__main__":
    with TemporaryDirectory() as work:
        build(
            Path(sys.argv[1]),
            Path(sys.argv[2]),
            Path(work),
            Path(sys.argv[3]) if len(sys.argv) == 4 else None,
        )
