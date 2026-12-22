"""Compute the JST release version and update workspace manifests without resolving dependencies."""

import argparse
import copy
import re
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path


class ManifestError(Exception):
    """Cargo.toml or Cargo.lock is not in a shape this script can update."""


def next_version(old, timestamp):
    """Return the version after `old` for a release created at `timestamp` (in JST)."""
    jst = datetime.fromisoformat(timestamp).astimezone(timezone(timedelta(hours=9)))
    prefix = f"{jst.year % 100}.{jst.month}."
    counter = int(old.split(".")[2]) + 1 if old.startswith(prefix) else 100
    return f"{prefix}{counter}"


def replace_in_table(manifest, table, old_field, new_field):
    """Replace the line `old_field` of `[table]`, which must have it exactly once."""
    pattern = rf"^\[{re.escape(table)}\][ \t]*(?:#.*)?$"
    header = re.search(pattern, manifest, flags=re.MULTILINE)
    if header is None:
        raise ManifestError(f"Cargo.toml has no [{table}] header line")
    following = re.search(r"^\[", manifest[header.end() :], flags=re.MULTILINE)
    end = header.end() + following.start() if following else len(manifest)
    body, count = re.subn(
        rf"^{re.escape(old_field)}(?=[ \t]*(?:#.*)?$)",
        new_field,
        manifest[header.end() : end],
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ManifestError(
            f"[{table}] of Cargo.toml must have the line `{old_field}` exactly once "
            f"(found {count})"
        )
    return manifest[: header.end()] + body + manifest[end:]


def with_version(document, version):
    """Return `document` with the workspace and its path dependencies at `version`."""
    out = copy.deepcopy(document)
    out["workspace"]["package"]["version"] = version
    for dep in out["workspace"]["dependencies"].values():
        if isinstance(dep, dict) and "path" in dep:
            dep["version"] = version
    return out


def updated_manifest(manifest, version):
    """Return the text of Cargo.toml with the workspace at `version`.

    The edit keeps the layout and the comments. The result is parsed again: it must be
    the old manifest with only the workspace version and the versions of its path
    dependencies changed. A manifest that keeps the old workspace version next to new
    dependency versions would build the release under the wrong version, so that is an
    error and not a partial update.
    """
    document = tomllib.loads(manifest)
    workspace = document["workspace"]
    old = workspace["package"]["version"]
    old_field = f'version = "{old}"'
    new_field = f'version = "{version}"'
    text = replace_in_table(manifest, "workspace.package", old_field, new_field)
    for name, dep in workspace["dependencies"].items():
        if isinstance(dep, dict) and "path" in dep:
            pattern = rf"^{re.escape(name)} = \{{[^\n]*\}}$"
            text, count = re.subn(
                pattern,
                lambda m: m[0].replace(old_field, new_field),
                text,
                flags=re.MULTILINE,
            )
            if count != 1 or dep.get("version") != old:
                raise ManifestError(
                    f"unexpected workspace dependency declaration for {name}"
                )
    if tomllib.loads(text) != with_version(document, version):
        raise ManifestError(
            "the edited Cargo.toml is not the old manifest with only the workspace "
            "version and the versions of its path dependencies changed"
        )
    return text


def updated_lock(lock, members, old, version):
    """Return the text of Cargo.lock with the packages `members` at `version`."""
    old_field = f'version = "{old}"'
    new_field = f'version = "{version}"'
    entries = lock.split("[[package]]")
    updated = set()
    for i in range(1, len(entries)):
        package = tomllib.loads(entries[i])
        if package["name"] in members and "source" not in package:
            if package["version"] != old:
                raise ManifestError(f"inconsistent lock version for {package['name']}")
            entries[i] = entries[i].replace(old_field, new_field, 1)
            updated.add(package["name"])
    if updated != members:
        raise ManifestError(
            f"missing workspace lock entries: {sorted(members - updated)}"
        )
    text = "[[package]]".join(entries)
    expected = tomllib.loads(lock)
    for package in expected["package"]:
        if package["name"] in members and "source" not in package:
            package["version"] = version
    if tomllib.loads(text) != expected:
        raise ManifestError(
            "the edited Cargo.lock is not the old lock file with only the versions of "
            "the workspace packages changed"
        )
    return text


def apply(root, version, *, check=False):
    """Set the workspace under `root` to `version`.

    In check mode, compare the working tree to the expected changes from HEAD.
    Nothing is written unless both Cargo.toml and Cargo.lock pass their checks.
    """

    def original(path):
        if check:
            return subprocess.check_output(
                ["git", "show", f"HEAD:{path.name}"], cwd=root, encoding="utf-8"
            )
        return path.read_text(encoding="utf-8")

    path = root / "Cargo.toml"
    manifest = original(path)
    workspace = tomllib.loads(manifest)["workspace"]
    members = {
        tomllib.loads((root / p / "Cargo.toml").read_text(encoding="utf-8"))["package"][
            "name"
        ]
        for p in workspace["members"]
    }
    lock_path = root / "Cargo.lock"
    new_manifest = updated_manifest(manifest, version)
    new_lock = updated_lock(
        original(lock_path),
        members,
        workspace["package"]["version"],
        version,
    )
    if check:
        for file, expected in [(path, new_manifest), (lock_path, new_lock)]:
            if file.read_text(encoding="utf-8") != expected:
                raise ManifestError(f"unexpected changes in {file.name} for {version}")
        return
    path.write_text(new_manifest, encoding="utf-8", newline="\n")
    lock_path.write_text(new_lock, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--next-at", metavar="TIMESTAMP")
    mode.add_argument("--apply", metavar="VERSION")
    mode.add_argument("--check", metavar="VERSION")
    args = parser.parse_args()
    root = Path()
    if args.next_at:
        manifest = (root / "Cargo.toml").read_text(encoding="utf-8")
        old = tomllib.loads(manifest)["workspace"]["package"]["version"]
        print(next_version(old, args.next_at))
        return

    version = args.apply or args.check
    if not re.fullmatch(r"\d{2}\.(?:[1-9]|1[0-2])\.[1-9]\d{2,}", version):
        parser.error("invalid release version")
    try:
        apply(root, version, check=args.check is not None)
    except ManifestError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
