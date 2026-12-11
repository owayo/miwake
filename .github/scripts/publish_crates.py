"""Publish the tagged workspace in dependency order and resume partial releases."""

import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from graphlib import TopologicalSorter
from pathlib import Path


def published_checksum(name, version):
    """Return the registry archive digest or None for an unpublished version."""
    request = urllib.request.Request(
        f"https://crates.io/api/v1/crates/{name}/{version}",
        headers={"User-Agent": "miwake Release (https://github.com/owayo/miwake)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            entry = json.load(response)["version"]
            if entry["yanked"]:
                raise RuntimeError(f"{name} {version} has been yanked")
            return entry["checksum"]
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
    return None


def publish(name, version, target_dir):
    """Publish one crate, checking previous uploads when a job is retried."""
    for attempt in range(4):
        checksum = published_checksum(name, version)
        if checksum:
            subprocess.run(["cargo", "package", "--locked", "-p", name], check=True)
            archive = target_dir / "package" / f"{name}-{version}.crate"
            if hashlib.sha256(archive.read_bytes()).hexdigest() != checksum:
                raise RuntimeError(f"Published contents differ for {name} {version}")
            print(
                f"{name} {version} is already published and matches this tag",
                flush=True,
            )
            return

        result = subprocess.run(
            ["cargo", "publish", "--locked", "-p", name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        print(result.stdout, flush=True)
        if result.returncode == 0:
            return
        if (
            not re.search(
                r"got 429\b|HTTP[^\n]*\b429\b|429 Too Many Requests", result.stdout
            )
            or attempt == 3
        ):
            sys.exit(result.returncode)
        # The new-crate allowance replenishes at one crate per ten minutes.
        print("crates.io rate limit reached. Retrying in ten minutes.", flush=True)
        time.sleep(610)


def main():
    """Publish the workspace members Cargo allows on crates.io."""
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"]
        )
    )
    packages = {p["name"]: p for p in metadata["packages"] if p["publish"] != []}
    dependencies = {
        name: [
            d["name"]
            for d in p["dependencies"]
            if d["name"] in packages and d["kind"] != "dev"
        ]
        for name, p in packages.items()
    }
    for name in TopologicalSorter(dependencies).static_order():
        publish(name, packages[name]["version"], Path(metadata["target_directory"]))


if __name__ == "__main__":
    main()
