"""Shared fixtures: the conformance data at the root of the repository."""

from __future__ import annotations

from pathlib import Path

import miwake as mw
import pytest

#: conformance/ at the root of the repository.
CONFORMANCE = Path(__file__).resolve().parents[3] / "conformance"
#: Input images of the conformance cases.
IMAGES = CONFORMANCE / "images"


@pytest.fixture(scope="session")
def screen() -> mw.Image:
    """Screen with icon_a at (10, 8) and (60, 40), and icon_b at (40, 20).

    Returns:
        96x64 RGB noise with the icons.

    """
    return mw.open(IMAGES / "screen.png")


@pytest.fixture(scope="session")
def icon_a() -> mw.Image:
    """Template found in screen twice.

    Returns:
        12x10 RGB image found in screen at (10, 8) and (60, 40).

    """
    return mw.open(IMAGES / "icon_a.png")


@pytest.fixture(scope="session")
def icon_b() -> mw.Image:
    """Template found in screen once.

    Returns:
        9x9 RGB image found in screen at (40, 20).

    """
    return mw.open(IMAGES / "icon_b.png")


@pytest.fixture(scope="session")
def rgb() -> mw.Image:
    """Color image.

    Returns:
        64x48 RGB image of ramps and noise.

    """
    return mw.open(IMAGES / "rgb.png")


@pytest.fixture(scope="session")
def rgba() -> mw.Image:
    """Color image with alpha.

    Returns:
        32x24 RGBA image with an alpha ramp.

    """
    return mw.open(IMAGES / "rgba.png")
