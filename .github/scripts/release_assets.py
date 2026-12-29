"""Verify the complete release in the download directory before creating checksums."""

import gzip
import hashlib
import json
import re
import shutil
import sys
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / ".github/model-inputs"
MODELS = ("miwake-ocr-ja.mwk", "miwake-det-db-small.mwk", "OCR-DEFAULT-SET.txt")
TAR_TARGETS = (
    "x86_64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl",
    "aarch64-apple-darwin",
)
WINDOWS = "x86_64-pc-windows-msvc"
WHEEL_PLATFORMS = {
    "manylinux_2_28_x86_64": "x86_64-unknown-linux-gnu",
    "manylinux_2_28_aarch64": "aarch64-unknown-linux-gnu",
    r"macosx_\d+_\d+_arm64": "aarch64-apple-darwin",
    "win_amd64": WINDOWS,
}
LICENSES = ("LICENSE", "LICENSE-APACHE-2.0")
NOTICES = "THIRD-PARTY-NOTICES.txt"
DIGESTS = Path(__file__).with_name("license-digests.json")


def notice_digest(package, target):
    """Return the expected digest for one released set of dependency notices."""
    return json.loads(DIGESTS.read_bytes())[package][target]


def check_licenses(archive, target, dist_info=None):
    """Check the copies, the wheel metadata and the reviewed notices for this build."""

    def read(name):
        try:
            if isinstance(archive, tarfile.TarFile):
                member = archive.getmember(name)
                if not member.isfile():
                    raise ValueError(f"invalid archived file {name}")
                with archive.extractfile(member) as file:
                    return file.read()
            return archive.read(name)
        except KeyError as e:
            raise ValueError(f"missing {name} for {target}") from e

    if dist_info:
        metadata = BytesHeaderParser().parsebytes(read(f"{dist_info}/METADATA"))
        if not set(LICENSES).issubset(metadata.get_all("License-File", [])):
            raise ValueError(f"missing License-File for {target}")
    for name in LICENSES:
        path = f"{dist_info}/licenses/{name}" if dist_info else name
        if read(path) != (ROOT / name).read_bytes():
            raise ValueError(f"incorrect {path} for {target}")
    package = "miwake-python" if dist_info else "miwake-cli"
    notices = read(f"miwake/{NOTICES}" if dist_info else NOTICES)
    if hashlib.sha256(notices).hexdigest() != notice_digest(package, target):
        raise ValueError(f"incorrect {NOTICES} for {package} on {target}")


def check_assets(directory, version, recognition_digest):
    """Require one native CLI per target, one wheel per Python platform and one model set."""
    expected = set(MODELS)
    for target in TAR_TARGETS:
        archive = directory / f"miwake-{version}-{target}.tar.gz"
        expected.add(archive.name)
        with tarfile.open(archive, "r:gz") as tar:
            binary = tar.getmember("miwake")
            if not binary.isfile() or not binary.size or not binary.mode & 0o111:
                raise ValueError(f"missing executable in {archive.name}")
            check_licenses(tar, target)

    windows = directory / f"miwake-{version}-{WINDOWS}.zip"
    expected.add(windows.name)
    with zipfile.ZipFile(windows) as archive:
        if not archive.getinfo("miwake.exe").file_size or archive.testzip():
            raise ValueError(f"invalid Windows archive {windows.name}")
        check_licenses(archive, WINDOWS)

    wheels = list(directory.glob(f"miwake-{version}-cp311-abi3-*.whl"))
    for platform, target in WHEEL_PLATFORMS.items():
        matches = [
            wheel
            for wheel in wheels
            if re.fullmatch(platform, wheel.stem.split("-")[-1].split(".")[0])
        ]
        if len(matches) != 1:
            raise ValueError(f"expected one wheel for {platform}, got {matches}")
        expected.add(matches[0].name)
        with zipfile.ZipFile(matches[0]) as wheel:
            if not wheel.namelist() or wheel.testzip():
                raise ValueError(f"invalid wheel {matches[0].name}")
            check_licenses(wheel, target, f"miwake-{version}.dist-info")

    for asset in directory.iterdir():
        if asset.is_symlink() or not asset.is_file() or not asset.stat().st_size:
            raise ValueError(f"invalid release asset {asset.name}")
        if asset.name not in expected:
            raise ValueError(f"unexpected release asset {asset.name}")
        expected.remove(asset.name)
    if expected:
        raise ValueError(f"missing release assets {sorted(expected)}")
    with (directory / MODELS[0]).open("rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != recognition_digest:
            raise ValueError("recognition model checksum mismatch")
    if (directory / MODELS[2]).read_bytes() != (INPUTS / MODELS[2]).read_bytes():
        raise ValueError("unexpected OCR defaults")


def package_models(directory, version):
    # Installers stream the original files. Also offer gzip downloads for manual use.
    for name in MODELS:
        source = directory / name
        asset = source.rename(source.with_stem(f"{source.stem}-{version}"))
        with (
            asset.open("rb") as src,
            gzip.GzipFile(f"{asset}.gz", "wb", compresslevel=6, mtime=0) as dest,
        ):
            shutil.copyfileobj(src, dest)
    shutil.copyfile(
        ROOT / "MODEL-NOTICE.txt", directory / f"NOTICE-models-{version}.txt"
    )
    shutil.copyfile(
        ROOT / "LICENSE-APACHE-2.0", directory / f"LICENSE-APACHE-2.0-{version}.txt"
    )


if __name__ == "__main__":
    recipe = json.loads((INPUTS / "pp-ocrv6-medium.json").read_text(encoding="utf-8"))
    check_assets(Path.cwd(), sys.argv[1], recipe["mwk_sha256"])
    package_models(Path.cwd(), sys.argv[1])
