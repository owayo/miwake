"""Check the license copies and assemble the notices for a release binary."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import release_assets as assets

NOTICE_NAME = re.compile(
    r"(?:UNLICENSE|LICEN[SC]E|COPYING|COPYRIGHT|NOTICE)(?:[.-].*)?", re.IGNORECASE
)

# 許可したライセンス式と、本文を収めたファイル名 (拡張子を除く)。
# 複数の条件が同時にかかる場合は、別ファイルにある条文も必須にする。
REQUIRED = {
    "MIT": ("LICENSE",),
    "ISC": ("LICENSE",),
    "Unicode-3.0": ("LICENSE",),
    "BSD-3-Clause": ("LICENSE",),
    "Zlib": ("LICENSE",),
    "CDLA-Permissive-2.0": ("LICENSE",),
    "(MIT OR Apache-2.0) AND IJG": ("LICENSE-MIT", "LICENSE-IJG"),
    "(MIT OR Apache-2.0) AND Unicode-3.0": ("LICENSE-MIT", "LICENSE-UNICODE"),
    "Apache-2.0 AND ISC": ("LICENSE", "LICENSE-BORINGSSL", "LICENSE-OTHER-BITS"),
    "ISC AND (Apache-2.0 OR ISC)": ("LICENSE",),
    "ISC AND (Apache-2.0 OR ISC) AND Apache-2.0 AND MIT AND BSD-3-Clause "
    "AND (Apache-2.0 OR ISC OR MIT) AND (Apache-2.0 OR ISC OR MIT-0)": ("LICENSE",),
}
for expression in (
    "MIT OR Apache-2.0",
    "Apache-2.0 OR MIT",
    "MIT/Apache-2.0",
    "0BSD OR MIT OR Apache-2.0",
    "Apache-2.0 OR ISC OR MIT",
    "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
    "BSD-2-Clause OR Apache-2.0 OR MIT",
    "MIT OR Apache-2.0 OR Zlib",
    "MIT OR Zlib OR Apache-2.0",
    "Unlicense OR MIT",
    "Zlib OR Apache-2.0 OR MIT",
):
    REQUIRED[expression] = ("LICENSE-MIT",)


def metadata(*args):
    """Read Cargo's locked workspace or target-specific graph."""
    return json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--locked", "--format-version", "1", *args],
            cwd=assets.ROOT,
        )
    )


def check_copies():
    """Check both the files on disk and the lists Cargo would publish."""
    for package in metadata("--no-deps")["packages"]:
        name = package["name"]
        if package["publish"] == [] and name != "miwake-python":
            continue
        directory = Path(package["manifest_path"]).parent
        for file in assets.LICENSES:
            if (directory / file).read_bytes() != (assets.ROOT / file).read_bytes():
                raise ValueError(f"{name}/{file} differs from the workspace copy")
        if package["publish"] != []:
            files = subprocess.check_output(
                ["cargo", "package", "--list", "--locked", "--allow-dirty", "-p", name],
                cwd=assets.ROOT,
                encoding="utf-8",
            ).splitlines()
            if not set(assets.LICENSES).issubset(files):
                raise ValueError(f"missing licenses in cargo package for {name}")


def dependencies(data, package):
    """Follow normal edges from one workspace member, keeping distinct versions."""
    packages = {p["id"]: p for p in data["packages"]}
    graph = {node["id"]: node["deps"] for node in data["resolve"]["nodes"]}
    members = set(data["workspace_members"])
    (root,) = (key for key in members if packages[key]["name"] == package)
    pending = [root]
    seen = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        for edge in graph[key]:
            if any(k["kind"] is None for k in edge["dep_kinds"]):
                pending.append(edge["pkg"])
    return sorted(
        (packages[key] for key in seen - members),
        key=lambda p: (p["name"], p["version"]),
    )


def license_text(package):
    """Retain copyright notices and bundled licenses, including vendored code."""
    name = f"{package['name']} {package['version']}"
    expression = package["license"]
    if expression not in REQUIRED:
        raise ValueError(f"unapproved license for {name}: {expression}")
    root = Path(package["manifest_path"]).parent
    parts = [f"=== {name} ({expression}) ==="]
    if "IJG" in expression:
        parts.append(
            "This software is based in part on the work of the Independent JPEG Group."
        )
    found = set()
    paths = (p for p in root.rglob("*") if NOTICE_NAME.fullmatch(p.name))
    for path in sorted(paths, key=Path.as_posix):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"empty {relative} in {name}")
        parts.append(f"--- {relative} ---\n{text}")
        if path.parent == root and text.strip() != expression:
            found.add(re.sub(r"\.(MD|TXT)$", "", path.name.upper()))
    if "LICENSE-MIT" in found and expression == "MIT":
        found.add("LICENSE")
    for file in REQUIRED[expression]:
        if file not in found:
            raise ValueError(f"missing {file} in {name}")
    return "\n\n".join(parts)


def notices(data, package):
    """Produce identical bytes across build hosts and line ending conventions."""
    crates = dependencies(data, package)
    if not crates:
        raise ValueError(f"no dependencies for {package}")
    return ("\n\n".join(license_text(p) for p in crates) + "\n").encode("utf-8")


def update():
    """Regenerate the checksums only when reviewing dependency changes."""
    digests = {"miwake-cli": {}, "miwake-python": {}}
    for target in (*assets.TAR_TARGETS, assets.WINDOWS):
        data = metadata("--filter-platform", target)
        for package in digests:
            if (
                package == "miwake-python"
                and target not in assets.WHEEL_PLATFORMS.values()
            ):
                continue
            digest = hashlib.sha256(notices(data, package)).hexdigest()
            digests[package][target] = digest
    assets.DIGESTS.write_text(
        json.dumps(digests, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def main():
    """Update checksums, verify copies or build one artifact's notices."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-copies", action="store_true")
    mode.add_argument("--update", action="store_true")
    parser.add_argument("package", nargs="?", choices=("miwake-cli", "miwake-python"))
    parser.add_argument("target", nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.check_copies:
        check_copies()
    elif args.update:
        update()
    elif args.output:
        data = metadata("--filter-platform", args.target)
        text = notices(data, args.package)
        expected = assets.notice_digest(args.package, args.target)
        if hashlib.sha256(text).hexdigest() != expected:
            parser.error(
                "dependency notices changed. Review licenses and run licenses.py --update"
            )
        args.output.write_bytes(text)
    else:
        parser.error("expected --check-copies, --update or PACKAGE TARGET OUTPUT")


if __name__ == "__main__":
    main()
