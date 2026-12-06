"""Shared fixtures: the conformance data at the root of the repository, and Ctrl-C."""

from __future__ import annotations

import _thread
import signal
import threading
import time
from collections.abc import Callable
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


@pytest.fixture
def ctrl_c() -> Callable[[Callable[[], object]], None]:
    """Ctrl-C during a long call on the main thread.

    Returns:
        A function that makes a call, simulates Ctrl-C 0.3 seconds later, and checks
        that the call raises KeyboardInterrupt within 30 seconds. Give it a call that
        takes much longer, so the interrupt surely comes during the call.

    """

    def press(call: Callable[[], object]) -> None:
        timer = threading.Timer(0.3, _thread.interrupt_main)
        start = time.monotonic()
        timer.start()
        try:
            with pytest.raises(KeyboardInterrupt):
                call()
        finally:
            timer.cancel()
        assert time.monotonic() - start < 30

    return press


@pytest.fixture
def ctrl_c_in_thread() -> Callable[[Callable[[], object]], object]:
    """Ctrl-C while a call runs in another thread.

    Returns:
        A function that makes a call in a new thread, simulates Ctrl-C once the thread
        has started, and returns what the call returned. Meanwhile a handler that
        records the signal replaces the default one; the function checks that the main
        thread handled the signal.

    """

    def press(call: Callable[[], object]) -> object:
        handled: list[bool] = []
        results: list[object] = []
        started = threading.Event()

        def record(signum: int, frame: object) -> None:
            handled.append(threading.current_thread() is threading.main_thread())

        def work() -> None:
            started.set()
            results.append(call())

        previous = signal.signal(signal.SIGINT, record)
        try:
            worker = threading.Thread(target=work)
            worker.start()
            started.wait()
            _thread.interrupt_main()
            worker.join()
            # the main thread runs the handler at its next check of the signals
            limit = time.monotonic() + 10
            while not handled and time.monotonic() < limit:
                time.sleep(0.001)
        finally:
            signal.signal(signal.SIGINT, previous)
        assert handled == [True]
        assert len(results) == 1
        return results[0]

    return press
