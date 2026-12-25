"""Test the release patch with a small deterministic prefix."""

import hashlib
import sys
import tempfile
import unittest
from compression import zstd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classifier import PATCH_LIMIT, restore_classifier


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name) / "model"
        self.patch = Path(directory.name) / "patch"
        self.original = bytes(range(256)) * 8
        self.target = self.original[:-32] + b"updated"
        self.base.write_bytes(self.original)
        prefix = zstd.ZstdDict(self.original, is_raw=True)
        self.frame = zstd.compress(self.target, zstd_dict=prefix.as_prefix)
        self.patch.write_bytes(self.frame)
        self.recipe = {
            "output_size": len(self.target),
            "model_sha256": hashlib.sha256(self.target).hexdigest(),
            "sha256": hashlib.sha256(self.frame).hexdigest(),
        }

    def test_restores_exact_bytes(self):
        restore_classifier(self.base, self.patch, self.recipe)
        self.assertEqual(self.base.read_bytes(), self.target)

    def test_invalid_input_does_not_replace_model(self):
        for override in (
            {"output_size": 0},
            {"output_size": len(self.target) - 1},
            {"output_size": len(self.target) + 1},
            {"output_size": 513 << 20},
            {"sha256": "0" * 64},
            {"model_sha256": "0" * 64},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                restore_classifier(self.base, self.patch, self.recipe | override)
            self.assertEqual(self.base.read_bytes(), self.original)

    def test_refuses_an_oversized_patch(self):
        with self.patch.open("r+b") as stream:
            stream.truncate(PATCH_LIMIT + 1)
        self.recipe["sha256"] = hashlib.sha256(self.patch.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "size limit"):
            restore_classifier(self.base, self.patch, self.recipe)
        self.assertEqual(self.base.read_bytes(), self.original)

    def test_refuses_unconsumed_frame(self):
        self.patch.write_bytes(self.frame * 2)
        self.recipe["sha256"] = hashlib.sha256(self.patch.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "frame"):
            restore_classifier(self.base, self.patch, self.recipe)
        self.assertEqual(self.base.read_bytes(), self.original)
