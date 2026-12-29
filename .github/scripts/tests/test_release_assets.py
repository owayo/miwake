"""Check the release layout with small local archives."""

import gzip
import hashlib
import importlib.util
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "release_assets", Path(__file__).resolve().parents[1] / "release_assets.py"
)
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)

VERSION = "27.1.100"
DIGEST = hashlib.sha256(b"model").hexdigest()
DIST_INFO = f"miwake-{VERSION}.dist-info"
NOTICES = "THIRD-PARTY-NOTICES.txt"
LICENSES = ("LICENSE", "LICENSE-APACHE-2.0")


class ReleaseAssetsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dist = Path(temp.name)

        def digest(package, target):
            return hashlib.sha256(package.encode()).hexdigest()

        self.enterContext(patch.object(assets, "notice_digest", side_effect=digest))
        for target in assets.TAR_TARGETS:
            path = self.dist / f"miwake-{VERSION}-{target}.tar.gz"
            with tarfile.open(path, "w:gz") as tar:
                binary = tarfile.TarInfo("miwake")
                binary.mode, binary.size = 0o755, 3
                tar.addfile(binary, io.BytesIO(b"cli"))
                for name in LICENSES:
                    tar.add(assets.ROOT / name, arcname=name)
                notices = tarfile.TarInfo(NOTICES)
                notices.size = len(b"miwake-cli")
                tar.addfile(notices, io.BytesIO(b"miwake-cli"))
        self.windows = self.dist / f"miwake-{VERSION}-x86_64-pc-windows-msvc.zip"
        with zipfile.ZipFile(self.windows, "w") as archive:
            archive.writestr("miwake.exe", b"cli")
            for name in LICENSES:
                archive.write(assets.ROOT / name, name)
            archive.writestr(NOTICES, b"miwake-cli")
        for platform in (
            "manylinux_2_28_x86_64",
            "manylinux_2_28_aarch64",
            "macosx_11_0_arm64",
            "win_amd64",
        ):
            path = self.dist / f"miwake-{VERSION}-cp311-abi3-{platform}.whl"
            self.write_wheel(path)
        for name in assets.MODELS[:2]:
            (self.dist / name).write_bytes(b"model")
        self.settings = self.dist / "OCR-DEFAULT-SET.txt"
        self.settings.write_bytes((assets.INPUTS / self.settings.name).read_bytes())

    def write_wheel(self, path, *, notices=b"miwake-python", metadata=LICENSES):
        with zipfile.ZipFile(path, "w") as wheel:
            wheel.writestr("miwake/__init__.py", b"")
            wheel.writestr(
                f"{DIST_INFO}/METADATA",
                "".join(f"License-File: {name}\n" for name in metadata),
            )
            for name in LICENSES:
                wheel.write(assets.ROOT / name, f"{DIST_INFO}/licenses/{name}")
            if notices is not None:
                wheel.writestr(f"miwake/{NOTICES}", notices)

    def test_missing_or_outdated_notices_and_license_metadata(self):
        wheel = next(self.dist.glob("*win_amd64.whl"))
        for notices in (None, b"", b"miwake-cli"):
            self.write_wheel(wheel, notices=notices)
            with self.assertRaisesRegex(ValueError, NOTICES):
                assets.check_assets(self.dist, VERSION, DIGEST)
        self.write_wheel(wheel, metadata=("LICENSE",))
        with self.assertRaisesRegex(ValueError, "License-File"):
            assets.check_assets(self.dist, VERSION, DIGEST)

    def test_missing_cli_notices(self):
        with zipfile.ZipFile(self.windows, "w") as archive:
            archive.writestr("miwake.exe", b"cli")
            for name in LICENSES:
                archive.write(assets.ROOT / name, name)
        with self.assertRaisesRegex(ValueError, NOTICES):
            assets.check_assets(self.dist, VERSION, DIGEST)

    def test_incorrect_archived_license(self):
        target = assets.TAR_TARGETS[0]
        path = self.dist / f"miwake-{VERSION}-{target}.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            binary = tarfile.TarInfo("miwake")
            binary.mode, binary.size = 0o755, 3
            archive.addfile(binary, io.BytesIO(b"cli"))
            archive.addfile(tarfile.TarInfo("LICENSE"))
        with self.assertRaisesRegex(ValueError, "incorrect LICENSE"):
            assets.check_assets(self.dist, VERSION, DIGEST)

    def test_versioned_assets_and_gzip_copies(self):
        assets.check_assets(self.dist, VERSION, DIGEST)
        assets.package_models(self.dist, VERSION)
        self.assertTrue(all(VERSION in p.name for p in self.dist.iterdir()))
        for name in ("miwake-ocr-ja", "miwake-det-db-small", "OCR-DEFAULT-SET"):
            suffix = "txt" if name == "OCR-DEFAULT-SET" else "mwk"
            path = self.dist / f"{name}-{VERSION}.{suffix}"
            with gzip.open(f"{path}.gz") as compressed:
                self.assertEqual(compressed.read(), path.read_bytes())

    def test_extra_file_and_wrong_wheel_platform(self):
        extra = self.dist / "miwake.exe"
        extra.write_bytes(b"cli")
        with self.assertRaisesRegex(ValueError, "unexpected release asset"):
            assets.check_assets(self.dist, VERSION, DIGEST)
        extra.unlink()
        wheel = next(self.dist.glob("*win_amd64.whl"))
        wheel.rename(
            wheel.with_name(wheel.name.replace("win_amd64", "manylinux_2_39_x86_64"))
        )
        with self.assertRaisesRegex(ValueError, "expected one wheel"):
            assets.check_assets(self.dist, VERSION, DIGEST)

    def test_a_wheel_for_a_newer_glibc_is_refused(self):
        wheel = next(self.dist.glob("*manylinux_2_28_aarch64.whl"))
        wheel.rename(wheel.with_name(wheel.name.replace("_2_28_", "_2_38_")))
        with self.assertRaisesRegex(ValueError, "expected one wheel for manylinux_2_28"):
            assets.check_assets(self.dist, VERSION, DIGEST)

    def test_wrong_model_and_settings(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            assets.check_assets(self.dist, VERSION, "0" * 64)
        self.settings.write_text("bad", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected OCR defaults"):
            assets.check_assets(self.dist, VERSION, DIGEST)
