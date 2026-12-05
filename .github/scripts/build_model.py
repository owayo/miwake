"""Convert the pinned recognition weights, then compare the output with ONNX Runtime."""

import hashlib
import json
import sys
from pathlib import Path

from miwake_model_convert.cli import main as converter


def build(source: Path, output: Path) -> None:
    recipe = json.loads((source / "source.json").read_text(encoding="utf-8"))
    weights = source / "rec.onnx"
    charset = source / "dict.txt"
    for key, path in (("model", weights), ("charset", charset)):
        with path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != recipe[key]["sha256"]
            ):
                raise ValueError(f"{key} does not match its pinned SHA-256")
    output.parent.mkdir(parents=True, exist_ok=True)
    options = [
        "--upstream-repo",
        recipe["repository"],
        "--upstream-revision",
        recipe["revision"],
        "--upstream-model-path",
        recipe["model"]["path"],
        "--upstream-charset-path",
        recipe["charset"]["path"],
        "--license",
        recipe["license"],
    ]
    if converter(
        [
            "convert",
            str(weights),
            "--charset",
            str(charset),
            "-o",
            str(output),
            *options,
        ]
    ):
        raise SystemExit("model conversion failed")
    if converter(
        ["verify", str(output), "--onnx", str(weights), "--charset", str(charset)]
    ):
        raise SystemExit("model verification failed")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
