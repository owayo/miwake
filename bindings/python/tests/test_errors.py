"""Exceptions: one class per kind, all under miwake.Error, with built-in bases."""

from __future__ import annotations

import builtins
import operator
import re
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

import miwake as mw
import numpy as np
import pytest
from miwake import compat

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


def exactly(message: str) -> str:
    """Make a pattern that matches the whole message of an exception.

    Args:
        message: The message.

    Returns:
        A pattern for pytest.raises(match=...).

    """
    return f"^{re.escape(message)}$"


class Index:
    """An integer that only has __index__ (no arithmetic)."""

    def __init__(self, value: int | Exception) -> None:
        """Keep the value that __index__ returns, or the exception it raises.

        Args:
            value: The value, or an exception to raise.

        """
        self.value = value

    def __index__(self) -> int:
        """Return the value, or raise the exception given instead of one.

        Returns:
            The value.

        """
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class FailingIterable:
    """A sequence whose __iter__ fails with a ValueError."""

    def __iter__(self) -> FailingIterable:
        """Fail.

        Raises:
            ValueError: Always.

        """
        raise ValueError("no items today")


class FailingPath:
    """An os.PathLike whose __fspath__ fails with a ValueError."""

    def __fspath__(self) -> str:
        """Fail.

        Raises:
            ValueError: Always.

        """
        raise ValueError("no path today")


def released() -> memoryview:
    """Make a memoryview that was released.

    Returns:
        A buffer type that no longer gives its buffer.

    """
    view = memoryview(b"\0" * 12)
    view.release()
    return view


#: Integers of the right type but out of range of every integer argument checked below:
#: the edges of 128 bits, far beyond, NumPy integers and another value with __index__.
OUT_OF_RANGE = [
    pytest.param(-1, id="-1"),
    pytest.param(2**127 - 1, id="2**127-1"),
    pytest.param(2**127, id="2**127"),
    pytest.param(2**128, id="2**128"),
    pytest.param(-(2**127) - 1, id="-2**127-1"),
    pytest.param(10**400, id="10**400"),
    pytest.param(-(10**400), id="-10**400"),
    pytest.param(np.int64(-1), id="np.int64(-1)"),
    pytest.param(np.uint64(2**64 - 1), id="np.uint64(2**64-1)"),
    pytest.param(Index(-(2**200)), id="Index(-2**200)"),
]


@pytest.mark.parametrize("value", OUT_OF_RANGE)
def test_integers_out_of_range_are_invalid_arguments(rgb: mw.Image, value: int) -> None:
    """An integer out of range raises InvalidArgumentError, however large it is."""
    got = operator.index(value)
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly(f"x must be between 0 and 4294967295 (got {got})"),
    ):
        rgb.crop(value, 0, 1, 1)
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly(f"channels must be between 0 and 255 (got {got})"),
    ):
        rgb.invert(channels=value)
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly(f"method must be one of the TM_* constants, 0 to 5 (got {got})"),
    ):
        compat.match_template(image, image[2:5, 2:5].copy(), value)


def test_integers_too_long_to_write_are_invalid_arguments(rgb: mw.Image) -> None:
    """An integer with more digits than Python writes in decimal is out of range too."""
    huge = 10**5000
    with pytest.raises(
        mw.InvalidArgumentError,
        match=exactly(
            "x must be between 0 and 4294967295 (got an int with too many digits to "
            "show)"
        ),
    ):
        rgb.crop(huge, 0, 1, 1)
    with pytest.raises(mw.InvalidArgumentError, match="^method must be one of"):
        compat.match_template(
            np.zeros((4, 4), np.uint8), np.zeros((2, 2), np.uint8), -huge
        )


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(10**400, id="10**400"),
        pytest.param(-(10**400), id="-10**400"),
        pytest.param(2**1024, id="2**1024"),
        pytest.param(Fraction(10**400), id="Fraction(10**400)"),
    ],
)
def test_numbers_too_large_for_a_float_are_out_of_range(
    screen: mw.Image, icon_a: mw.Image, value: object
) -> None:
    """A deadline too large for a float raises the same error as a threshold."""
    with pytest.raises(
        mw.InvalidArgumentError, match=exactly("threshold is out of range")
    ):
        screen.find(icon_a, threshold=value)  # type: ignore[arg-type]
    with pytest.raises(
        mw.InvalidArgumentError, match=exactly("deadline is out of range")
    ):
        screen.find(icon_a, deadline=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        pytest.param(-1, "deadline must be 0 seconds or more (got -1)", id="-1"),
        pytest.param(
            np.int64(-1),
            "deadline must be 0 seconds or more (got -1)",
            id="np.int64(-1)",
        ),
        pytest.param(
            2**127,
            "deadline is too long (170141183460469230000000000000000000000 seconds)",
            id="2**127",
        ),
    ],
)
def test_deadlines_within_a_float_are_checked_as_seconds(
    screen: mw.Image, icon_a: mw.Image, value: object, message: str
) -> None:
    """A deadline that fits in a float is checked as a number of seconds."""
    with pytest.raises(mw.InvalidArgumentError, match=exactly(message)):
        screen.find(icon_a, deadline=value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "make", [np.int64, np.uint8, Index], ids=["np.int64", "np.uint8", "Index"]
)
def test_integers_in_range_are_taken(
    screen: mw.Image, icon_a: mw.Image, make: Callable[[int], object]
) -> None:
    """NumPy integers and other values with __index__ are integers, at any argument."""
    one = make(1)
    assert screen.crop(one, one, 3, 2).shape == (2, 3, 3)
    assert screen.invert(channels=one).same_pixels(screen.invert(channels=1))
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert np.array_equal(
        compat.match_template(image, image[2:5, 2:5].copy(), one),
        compat.match_template(image, image[2:5, 2:5].copy(), 1),
    )
    assert screen.find(icon_a, deadline=make(60)) == screen.find(icon_a)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda img, v: img.crop(v, 0, 1, 1), "x must be an int, not {}", id="crop"
        ),
        pytest.param(
            lambda img, v: img.invert(channels=v),
            "channels must be a str or an int, not {}",
            id="channels",
        ),
        pytest.param(
            lambda img, v: compat.match_template(
                np.zeros((4, 4), np.uint8), np.zeros((2, 2), np.uint8), v
            ),
            "method must be an int or a str, not {}",
            id="method",
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        pytest.param(True, "bool", id="bool"),
        pytest.param(np.True_, "numpy.bool", id="numpy.bool"),
        pytest.param(1.0, "float", id="float"),
        pytest.param(np.float64(1.0), "numpy.float64", id="numpy.float64"),
        pytest.param(Decimal(1), "decimal.Decimal", id="Decimal"),
        pytest.param(b"1", "bytes", id="bytes"),
        pytest.param(np.array([1, 2]), "numpy.ndarray", id="array"),
    ],
)
def test_integer_arguments_of_a_wrong_type_raise_type_error(
    rgb: mw.Image,
    call: Callable[[mw.Image, object], object],
    message: str,
    value: object,
    type_name: str,
) -> None:
    """Values that are not integers raise TypeError, also when they convert to one."""
    with pytest.raises(TypeError, match=exactly(message.format(type_name))):
        call(rgb, value)


@pytest.mark.parametrize("value", [np.float32(0.5), np.int64(1), Decimal("0.5")])
def test_numbers_accept_numpy_scalars_and_decimal(value: float) -> None:
    """NumPy numbers and Decimal keep their value as a match score."""
    assert mw.Match(0, 0, 1, 1, value).score == float(value)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            lambda img, v: img.find(img, threshold=v),
            "threshold must be a number, not {}",
            id="threshold",
        ),
        pytest.param(
            lambda img, v: img.find(img, deadline=v),
            "deadline must be a number of seconds or a datetime.timedelta, not {}",
            id="deadline",
        ),
        pytest.param(
            lambda img, v: mw.Match(0, 0, 1, 1, v),
            "score must be a number, not {}",
            id="score",
        ),
        pytest.param(
            lambda img, v: img.gamma(v), "g must be a number, not {}", id="gamma"
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "type_name"),
    [
        pytest.param(True, "bool", id="bool"),
        pytest.param(np.True_, "numpy.bool", id="np.True_"),
        pytest.param(np.False_, "numpy.bool", id="np.False_"),
        pytest.param("1", "str", id="str"),
        pytest.param(1j, "complex", id="complex"),
    ],
)
def test_number_arguments_of_a_wrong_type_raise_type_error(
    rgb: mw.Image,
    call: Callable[[mw.Image, object], object],
    message: str,
    value: object,
    type_name: str,
) -> None:
    """Numeric arguments reject booleans even when they convert to a float."""
    with pytest.raises(TypeError, match=exactly(message.format(type_name))):
        call(rgb, value)


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        pytest.param(
            lambda img: img.crop(Index(ValueError("no index")), 0, 1, 1),
            ValueError,
            "no index",
            id="__index__",
        ),
        pytest.param(
            lambda img: img.find(img, threshold=Decimal("sNaN")),
            ValueError,
            "signaling NaN",
            id="__float__",
        ),
        pytest.param(
            lambda img: img.color_run_length(0, 0, 1, "\ud800"),
            UnicodeEncodeError,
            "surrogates",
            id="color",
        ),
        pytest.param(
            lambda img: img.color_name_at(0, 0, palette={"\ud800": (0, 0, 0)}),
            UnicodeEncodeError,
            "surrogates",
            id="palette",
        ),
        pytest.param(
            lambda img: img.save(FailingPath()), ValueError, "no path", id="path"
        ),
        pytest.param(
            lambda img: img.pad(fill=FailingIterable()),
            ValueError,
            "no items",
            id="sequence",
        ),
        pytest.param(
            lambda img: mw.Matcher(FailingIterable()),
            ValueError,
            "no items",
            id="templates",
        ),
        pytest.param(
            lambda img: mw.Image.from_buffer(released()),
            ValueError,
            "released",
            id="from_buffer",
        ),
        pytest.param(
            lambda img: mw.decode(released()), ValueError, "released", id="bytes"
        ),
        pytest.param(
            lambda img: mw.Matcher([img]).find(released()),
            ValueError,
            "released",
            id="search",
        ),
    ],
)
def test_values_of_the_right_type_do_not_raise_type_error(
    rgb: mw.Image,
    call: Callable[[mw.Image], object],
    error: type[Exception],
    message: str,
) -> None:
    """A value of the right type that cannot be read raises its error, not TypeError."""
    with pytest.raises(error, match=message) as caught:
        call(rgb)
    assert not isinstance(caught.value, TypeError)


#: The largest count of a histogram.
U64_MAX = 2**64 - 1


@pytest.mark.parametrize(
    ("counts", "error", "message"),
    [
        pytest.param(
            [[1, -1]],
            mw.InvalidArgumentError,
            f"counts[0][1] must be between 0 and {U64_MAX} (got -1)",
            id="-1",
        ),
        pytest.param(
            [[1, 2], [2**64, 0]],
            mw.InvalidArgumentError,
            f"counts[1][0] must be between 0 and {U64_MAX} (got {2**64})",
            id="2**64",
        ),
        pytest.param(
            [[np.int64(-1), 0]],
            mw.InvalidArgumentError,
            f"counts[0][0] must be between 0 and {U64_MAX} (got -1)",
            id="np.int64(-1)",
        ),
        pytest.param(
            [[True, 1]],
            TypeError,
            "counts[0][0] must be an int, not bool",
            id="bool",
        ),
        pytest.param(
            [[1, 2.0]],
            TypeError,
            "counts[0][1] must be an int, not float",
            id="float",
        ),
        pytest.param(
            [[1, 2], "ab"],
            TypeError,
            "counts[1] must be a sequence of ints, not str",
            id="row-str",
        ),
        pytest.param(
            7,
            TypeError,
            "counts must be a sequence of sequences of ints, not int",
            id="int",
        ),
        pytest.param(
            [[1]],
            mw.InvalidArgumentError,
            "every channel of counts must have 2 bins",
            id="short-row",
        ),
    ],
)
def test_histogram_counts_are_checked(
    counts: object, error: type[Exception], message: str
) -> None:
    """Counts are integers from 0 to 2**64 - 1; errors name the count."""
    with pytest.raises(error, match=exactly(message)):
        mw.Histogram(2, counts)  # type: ignore[arg-type]


def test_histogram_takes_integers_of_any_kind() -> None:
    """Counts and bins can be NumPy integers, and rows any sequence."""
    rows = ((U64_MAX, 0), np.array([1, 2], np.uint64), [np.uint8(3), Index(4)])
    histogram = mw.Histogram(np.int64(2), rows)
    assert (histogram.bins, histogram.counts) == (2, [[U64_MAX, 0], [1, 2], [3, 4]])
    with pytest.raises(TypeError, match=exactly("bins must be an int, not bool")):
        mw.Histogram(True, [])
