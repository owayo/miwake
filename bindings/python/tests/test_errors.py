"""Exceptions: one class per kind, all under miwake.Error, with built-in bases."""

from __future__ import annotations

import builtins

import miwake as mw
import pytest

KINDS = [
    (mw.InvalidArgumentError, ValueError),
    (mw.UnsupportedFormatError, ValueError),
    (mw.DecodeError, ValueError),
    (mw.EncodeError, ValueError),
    (mw.LimitExceededError, ValueError),
    (mw.IoError, OSError),
    (mw.TimeLimitError, TimeoutError),
    (mw.CancelledError, Exception),
    (mw.InternalError, RuntimeError),
]


@pytest.mark.parametrize(("cls", "base"), KINDS)
def test_every_kind_is_a_miwake_error(cls: type[Exception], base: type) -> None:
    """Each class derives from miwake.Error and the matching built-in exception."""
    assert issubclass(cls, mw.Error)
    assert issubclass(cls, base)
    assert cls.__module__ == "miwake"
    assert cls.__doc__


@pytest.mark.parametrize(
    "name",
    [
        "FileNotFoundError",
        "FileExistsError",
        "PermissionError",
        "IsADirectoryError",
        "NotADirectoryError",
    ],
)
def test_io_subclasses_are_also_built_in(name: str) -> None:
    """IoError.FileNotFoundError and the others are also the built-in classes."""
    cls = getattr(mw.IoError, name)
    assert issubclass(cls, mw.IoError)
    assert issubclass(cls, getattr(builtins, name))
    assert cls.__qualname__ == f"IoError.{name}"


def test_messages_name_the_problem(rgb: mw.Image) -> None:
    """Messages say what was wrong."""
    with pytest.raises(mw.InvalidArgumentError, match="outside"):
        rgb.crop(x=60, y=0, width=10, height=10)
    with pytest.raises(mw.InvalidArgumentError, match="white"):
        rgb.levels(black=0.6, white=0.4)
    with pytest.raises(TypeError, match="must not be None"):
        rgb.gray(weights=None)  # type: ignore[arg-type]


def test_errors_can_be_caught_as_value_errors(rgb: mw.Image) -> None:
    """Code that catches ValueError keeps working."""
    try:
        rgb.channel(7)
    except ValueError as e:
        assert isinstance(e, mw.InvalidArgumentError)
    else:
        pytest.fail("channel(7) of an RGB image did not raise")
