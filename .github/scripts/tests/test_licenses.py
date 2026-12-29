"""Test release notices with a local dependency graph and temporary license files."""

import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import licenses


def edge(key, kind=None):
    return {"pkg": key, "dep_kinds": [{"kind": kind}]}


class LicenseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.crate = {
            "id": "one",
            "name": "example",
            "version": "1.0",
            "manifest_path": str(self.root / "Cargo.toml"),
            "license": "MIT",
        }
        self.data = {
            "workspace_members": ["cli", "lib", "python"],
            "packages": [
                {"name": "miwake-cli", "id": "cli"},
                {"name": "miwake", "id": "lib"},
                {"name": "miwake-python", "id": "python"},
                self.crate,
                dict(self.crate, id="two", version="2.0"),
            ],
            "resolve": {
                "nodes": [
                    {
                        "id": "cli",
                        "deps": [edge("lib"), edge("one"), edge("build", "build")],
                    },
                    {"id": "lib", "deps": [edge("one"), edge("test", "dev")]},
                    {"id": "python", "deps": [edge("lib"), edge("two")]},
                    {"id": "one", "deps": []},
                    {"id": "two", "deps": []},
                ]
            },
        }
        self.file = self.root / "LICENSE"
        self.file.write_bytes(b"Copyright Example\r\nPermission granted.\r\n")

    def test_runtime_dependencies_and_notices(self):
        nested = self.root / "vendor"
        nested.mkdir()
        (nested / "NOTICE").write_bytes(b"Additional attribution")
        cli = licenses.notices(self.data, "miwake-cli")
        self.assertEqual(cli.count(b"example 1.0"), 1)
        self.assertNotIn(b"example 2.0", cli)
        self.assertNotIn(str(self.root).encode(), cli)
        self.assertIn(b"Copyright Example\nPermission granted.", cli)
        self.assertIn(b"vendor/NOTICE ---\nAdditional attribution", cli)
        wheel = licenses.notices(self.data, "miwake-python")
        self.assertIn(b"example 1.0", wheel)
        self.assertIn(b"example 2.0", wheel)

    def test_unapproved_or_incomplete_licenses(self):
        for expression in (None, "MIT AND GPL-3.0-only"):
            with self.assertRaisesRegex(ValueError, "unapproved license"):
                licenses.license_text(dict(self.crate, license=expression))
        self.file.rename(self.root / "LICENSE-MIT")
        self.crate["license"] = "(MIT OR Apache-2.0) AND IJG"
        with self.assertRaisesRegex(ValueError, "missing LICENSE-IJG"):
            licenses.license_text(self.crate)
        ijg = self.root / "LICENSE-IJG"
        ijg.write_bytes(b"\n")
        with self.assertRaisesRegex(ValueError, "empty LICENSE-IJG"):
            licenses.license_text(self.crate)
        ijg.write_bytes(b"IJG terms")
        text = licenses.license_text(self.crate)
        self.assertIn("Independent JPEG Group", text)
        self.assertIn("IJG terms", text)

    def test_new_dependency_requires_review(self):
        before = licenses.notices(self.data, "miwake-cli")
        digest = hashlib.sha256(before).hexdigest()
        self.data["resolve"]["nodes"][1]["deps"].append(edge("two"))
        output = self.root / "notices.txt"
        args = ["licenses.py", "miwake-cli", "target", str(output)]
        with (
            patch.object(sys, "argv", args),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
            patch.object(licenses, "metadata", return_value=self.data),
            patch.object(licenses.assets, "notice_digest", return_value=digest),
            self.assertRaises(SystemExit),
        ):
            licenses.main()
        self.assertIn("dependency notices changed", stderr.getvalue())
        self.assertFalse(output.exists())

    def test_stale_or_excluded_license_copy(self):
        directory = self.root / "example"
        directory.mkdir()
        crate = dict(
            self.crate, manifest_path=str(directory / "Cargo.toml"), publish=None
        )
        for name in licenses.assets.LICENSES:
            (self.root / name).write_bytes(b"original")
            (directory / name).write_bytes(b"original")
        with (
            patch.object(licenses.assets, "ROOT", self.root),
            patch.object(licenses, "metadata", return_value={"packages": [crate]}),
            patch.object(licenses.subprocess, "check_output", return_value="LICENSE\n"),
        ):
            with self.assertRaisesRegex(
                ValueError, "missing licenses in cargo package"
            ):
                licenses.check_copies()
            (directory / "LICENSE").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "differs from the workspace copy"):
                licenses.check_copies()
