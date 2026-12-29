"""Check the README links that crates.io will render from Cargo packages."""

import argparse
import json
import re
import subprocess
import tarfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit


def check_links(name, text):
    """Check links in Markdown, link definitions and HTML.

    Raises:
        ValueError: A link in the packaged README is relative.

    """
    for pattern in (
        r"\]\(\s*<?([^\s)>]+)",
        r"^ {0,3}\[[^\]]+\]:\s*<?([^\s>]+)",
        r"""\b(?:href|src)\s*=\s*["']?([^\s"'<>]+)""",
    ):
        for url in re.findall(pattern, text, re.MULTILINE | re.IGNORECASE):
            if not urlsplit(url).scheme:
                raise ValueError(f"{name}: relative link in packaged README: {url}")


def check_packages(root, *, allow_dirty=False):
    """Create fresh archives and read their normalized manifests."""
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"],
            cwd=root,
        )
    )
    crates = [p for p in metadata["packages"] if p["publish"] != []]
    if not crates:
        return
    # publish --dry-run builds the crates but need not retain the archives.
    command = ["cargo", "package", "--locked", "--no-verify"]
    if allow_dirty:
        command.append("--allow-dirty")
    for crate in crates:
        command.extend(["-p", crate["name"]])
    subprocess.run(command, cwd=root, check=True)

    packages = Path(metadata["target_directory"]) / "package"
    for crate in crates:
        name = crate["name"]
        prefix = f"{name}-{crate['version']}"
        with tarfile.open(packages / f"{prefix}.crate", "r:gz") as archive:
            data = archive.extractfile(f"{prefix}/Cargo.toml").read()
            readme = tomllib.loads(data.decode())["package"].get("readme")
            if readme:
                text = archive.extractfile(f"{prefix}/{readme}").read().decode()
                check_links(name, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    check_packages(Path(__file__).resolve().parents[2], allow_dirty=args.allow_dirty)
