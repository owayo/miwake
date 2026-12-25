"""Reconstruct the pinned ONNX recognition model with the weights that miwake trained."""

import hashlib
from compression import zstd
from pathlib import Path


# The patch holds every trained layer, two bytes per weight.
PATCH_LIMIT = 32 << 20


def restore_classifier(upstream: Path, patch: Path, adapter: dict) -> None:
    """Apply a single bounded zstd frame using the official ONNX as a prefix.

    Raises:
        ValueError: If the input or restored bytes disagree with the recipe.

    """
    if patch.stat().st_size > PATCH_LIMIT:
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
