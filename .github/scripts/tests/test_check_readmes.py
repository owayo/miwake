"""Check link detection without building the crates."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_readmes import check_links


class ReadmeTests(unittest.TestCase):
    """Check links and Cargo's packaged output."""

    def test_packaged_links(self):
        """Recognize Markdown and HTML links."""
        for link in (
            "[Guide](docs/guide.md)",
            "![Logo](./logo.png)",
            "[Guide]: ../docs/guide.md",
            '<img src="logo.png">',
            "<a href='/LICENSE'>License</a>",
        ):
            with (
                self.subTest(link=link),
                self.assertRaisesRegex(ValueError, "relative"),
            ):
                check_links("sample", link)
        check_links(
            "sample",
            "[API](https://docs.rs/miwake/)\n![Logo](https://example.org/logo.png)",
        )

    def test_check_repackages_the_current_readme_without_publishing(self):
        """Reject a new relative link even if the previous archive was valid."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["sample", "private"]\nresolver = "3"\n',
                encoding="utf-8",
            )
            for name in ("sample", "private"):
                crate = root / name
                (crate / "src").mkdir(parents=True)
                (crate / "src/lib.rs").touch()
                (crate / "Cargo.toml").write_text(
                    f'[package]\nname = "{name}"\nversion = "1.0.0"\nedition = "2024"\n'
                    'description = "README test"\nlicense = "MIT"\n'
                    'repository = "https://example.org/"\nreadme = "GUIDE.md"\n'
                    + ("publish = false\n" if name == "private" else ""),
                    encoding="utf-8",
                )
                (crate / "GUIDE.md").write_text("[Broken](local.md)", encoding="utf-8")
            guide = root / "sample/GUIDE.md"
            guide.write_text("[Docs](https://example.org/)", encoding="utf-8")
            target = root / "output"
            env = dict(
                os.environ, CARGO_NET_OFFLINE="true", CARGO_TARGET_DIR=str(target)
            )
            script = root / ".github/scripts/check_readmes.py"
            script.parent.mkdir(parents=True)
            shutil.copyfile(Path(__file__).resolve().parents[1] / script.name, script)
            subprocess.run(
                ["cargo", "generate-lockfile"], cwd=root, env=env, check=True
            )
            subprocess.run([sys.executable, script], cwd=root, env=env, check=True)
            self.assertEqual(
                [p.name for p in (target / "package").glob("*.crate")],
                ["sample-1.0.0.crate"],
            )
            guide.write_text("[Broken](local.md)", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, script, "--allow-dirty"],
                cwd=root,
                env=env,
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                b"sample: relative link in packaged README: local.md", result.stderr
            )
