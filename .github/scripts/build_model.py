"""Convert the pinned recognition weights, then compare the output with ONNX Runtime."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import yaml
from classifier import restore_classifier
from miwake_model_convert import mwk
from miwake_model_convert.cli import main as converter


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


def release_bytes(model: mwk.Container, recipe: dict) -> bytes:
    """Attach the provenance and reference samples used to pin the release."""
    adapter = recipe.get("adapter")
    revision = recipe["revision"]
    provenance = model.meta["provenance"]
    if adapter is not None:
        # Keep the digest of the actual converter input for verify --onnx.
        provenance["fine_tuning"] = {
            "method": "PP-OCRv6 medium fine-tuning (last two stages, neck and kanji classifier columns)",
            "base_repository": recipe["repository"],
            "base_revision": revision,
            "base_model": recipe["model"],
            "base_charset": recipe["charset"],
            "patch_sha256": adapter["sha256"],
        }
    else:
        provenance.update(
            repository=recipe["repository"], revision=revision, model=recipe["model"]
        )
    provenance.update(
        charset=recipe["charset"], character_dict_source=recipe["settings"]
    )
    # The release carries the evaluated reference samples even on CPUs where ORT's
    # last bits differ. verify below runs those samples against both graphs.
    model.meta["golden"] = recipe["golden"]
    return mwk.pack(model.meta, model.payload)


def build(source: Path, output: Path, work: Path, patch: Path | None = None) -> None:
    """Download the pinned weights into temporary storage and verify the converted MWK."""
    recipe = json.loads(source.read_text(encoding="utf-8"))
    provider, _, repository = recipe["repository"].partition(":")
    revision = recipe["revision"]
    if provider != "huggingface" or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected a Hugging Face repository pinned to a commit")
    base = f"https://huggingface.co/{quote(repository)}/resolve/{revision}/"
    weights = work / "rec.onnx"
    download(base, recipe["model"], weights)
    adapter = recipe.get("adapter")
    if adapter is not None:
        if patch is None:
            raise ValueError("missing weight patch for fine-tuned recognizer")
        restore_classifier(weights, patch, adapter)
    elif patch is not None:
        raise ValueError("unexpected weight patch for base recognizer")
    output.parent.mkdir(parents=True, exist_ok=True)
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
        or hashlib.sha256(model.payload).hexdigest() != recipe["payload_sha256"]
    ):
        raise ValueError("release model differs from the evaluated MWK v2 weights")
    output.write_bytes(release_bytes(model, recipe))
    check_digest(output, recipe["mwk_sha256"])
    if converter(
        ["verify", str(output), "--onnx", str(weights), "--charset", str(charset)]
    ):
        raise SystemExit("model verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--classifier", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        build(args.source, args.output, Path(work), args.classifier)
