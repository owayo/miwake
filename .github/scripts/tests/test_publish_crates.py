"""Regression tests for resuming partially published Rust releases."""

import hashlib
import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "publish_crates", Path(__file__).resolve().parents[1] / "publish_crates.py"
)
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class PublishCratesTest(unittest.TestCase):
    def test_existing_version_must_match_the_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            (target / "package").mkdir()
            (target / "package" / "miwake-1.0.0.crate").write_bytes(b"archive")
            digest = hashlib.sha256(b"archive").hexdigest()
            with (
                patch.object(
                    publisher, "published_checksum", side_effect=[digest, "0" * 64]
                ),
                patch.object(publisher.subprocess, "run") as cargo,
            ):
                publisher.publish("miwake", "1.0.0", target)
                with self.assertRaisesRegex(RuntimeError, "differ"):
                    publisher.publish("miwake", "1.0.0", target)
                for call in cargo.call_args_list:
                    self.assertEqual(
                        call.args[0], ["cargo", "package", "--locked", "-p", "miwake"]
                    )

    def test_only_rate_limits_are_retried(self):
        with (
            patch.object(publisher, "published_checksum", return_value=None),
            patch.object(publisher.time, "sleep") as sleep,
            patch.object(publisher.subprocess, "run") as cargo,
        ):
            cargo.side_effect = [
                subprocess.CompletedProcess(
                    [], 101, "failed to get a 200 OK response, got 429"
                ),
                subprocess.CompletedProcess([], 0, "published"),
                subprocess.CompletedProcess([], 101, "permission denied"),
            ]
            publisher.publish("miwake", "1.0.0", Path("."))
            with self.assertRaises(SystemExit) as error:
                publisher.publish("miwake", "1.0.0", Path("."))
            self.assertEqual(error.exception.code, 101)
            sleep.assert_called_once()
