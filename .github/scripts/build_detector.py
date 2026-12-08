"""Build and verify the separately installed DB text detector."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from build_model import converter, download

REPOSITORY = "PaddlePaddle/PP-OCRv6_small_det_onnx"
REVISION = "28fe5895c24fd108c19eb3e8479f4ab385fbfc62"
WEIGHTS = {
    "path": "inference.onnx",
    "sha256": "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
}


def build(output: Path) -> None:
    with TemporaryDirectory() as directory:
        onnx = Path(directory) / "inference.onnx"
        download(f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/", WEIGHTS, onnx)
        if converter([
            "convert-detection", str(onnx), "-o", str(output), "--license", "Apache-2.0",
            "--upstream-repo", f"huggingface:{REPOSITORY}", "--upstream-revision", REVISION,
        ]) or converter(["verify", str(output), "--onnx", str(onnx)]):
            raise SystemExit("DB detector verification failed")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
