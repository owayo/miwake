"""Compute the JST release version and update workspace manifests without resolving dependencies."""

import argparse
import re
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--next-at", metavar="TIMESTAMP")
    mode.add_argument("--apply", metavar="VERSION")
    args = parser.parse_args()
    path = Path("Cargo.toml")
    manifest = path.read_text(encoding="utf-8")
    workspace = tomllib.loads(manifest)["workspace"]
    old = workspace["package"]["version"]
    if args.next_at:
        jst = datetime.fromisoformat(args.next_at).astimezone(
            timezone(timedelta(hours=9))
        )
        prefix = f"{jst.year % 100}.{jst.month}."
        counter = int(old.split(".")[2]) + 1 if old.startswith(prefix) else 100
        print(f"{prefix}{counter}")
        return

    version = args.apply
    if not re.fullmatch(r"\d{2}\.(?:[1-9]|1[0-2])\.[1-9]\d{2,}", version):
        parser.error("invalid release version")
    old_field = f'version = "{old}"'
    new_field = f'version = "{version}"'
    manifest = manifest.replace(
        f"[workspace.package]\n{old_field}", f"[workspace.package]\n{new_field}", 1
    )
    for name, dep in workspace["dependencies"].items():
        if isinstance(dep, dict) and "path" in dep:
            pattern = rf"^{re.escape(name)} = \{{[^\n]*\}}$"
            manifest, count = re.subn(
                pattern,
                lambda m: m[0].replace(old_field, new_field),
                manifest,
                flags=re.M,
            )
            if count != 1 or dep.get("version") != old:
                raise ValueError(
                    f"unexpected workspace dependency declaration for {name}"
                )
    expected = {
        tomllib.loads((Path(p) / "Cargo.toml").read_text(encoding="utf-8"))["package"][
            "name"
        ]
        for p in workspace["members"]
    }
    lock_path = Path("Cargo.lock")
    entries = lock_path.read_text(encoding="utf-8").split("[[package]]")
    updated = set()
    for i in range(1, len(entries)):
        package = tomllib.loads(entries[i])
        if package["name"] in expected and "source" not in package:
            if package["version"] != old:
                raise ValueError(f"inconsistent lock version for {package['name']}")
            entries[i] = entries[i].replace(old_field, new_field, 1)
            updated.add(package["name"])
    if updated != expected:
        raise ValueError(f"missing workspace lock entries: {expected - updated}")
    path.write_text(manifest, encoding="utf-8", newline="\n")
    lock_path.write_text("[[package]]".join(entries), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
