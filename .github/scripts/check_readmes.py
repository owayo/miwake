"""Check the README links that crates.io will render from Cargo packages."""

import re
import sys
import tarfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit


def check_links(name, text):
    """Reject relative links in Markdown, link definitions and HTML."""
    for pattern in (
        r"\]\(\s*<?([^\s)>]+)",
        r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)",
        r"""\b(?:href|src)\s*=\s*["']?([^\s"'<>]+)""",
    ):
        for url in re.findall(pattern, text, re.MULTILINE | re.IGNORECASE):
            if not urlsplit(url).scheme:
                raise ValueError(f"{name}: relative link in packaged README: {url}")


def check_packages(root, packages):
    """Check what Cargo packaged, including the normalized manifest."""
    manifest = (root / "Cargo.toml").read_text(encoding="utf-8")
    workspace = tomllib.loads(manifest)["workspace"]
    for member in workspace["members"]:
        manifest = root / member / "Cargo.toml"
        crate = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]
        if crate.get("publish") is False:
            continue
        name = crate["name"]
        prefix = f"{name}-{workspace['package']['version']}"
        with tarfile.open(packages / f"{prefix}.crate", "r:gz") as archive:
            data = archive.extractfile(f"{prefix}/Cargo.toml").read()
            readme = tomllib.loads(data.decode())["package"].get("readme")
            if readme:
                text = archive.extractfile(f"{prefix}/{readme}").read().decode()
                check_links(name, text)


if __name__ == "__main__":
    check_packages(Path(__file__).resolve().parents[2], Path(sys.argv[1]))
