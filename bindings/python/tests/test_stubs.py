"""The generated type stubs (_miwake.pyi) agree with the extension module.

`cargo xtask codegen` writes the stubs and the forwarding code from the same operation
declarations, and the hand-written classes are copied into the generator. This test
catches a stub that drifted from the compiled module: missing or extra names, different
parameters (names, kinds, defaults), different bases of the exceptions, and different
docstrings.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import re
from pathlib import Path
from typing import Any

import miwake as mw
import pytest
from miwake import _miwake

STUB = Path(mw.__file__).with_name("_miwake.pyi")
TREE = ast.parse(STUB.read_text(encoding="utf-8"))

#: Classes and functions of the stub, by name.
STUB_CLASSES = {n.name: n for n in TREE.body if isinstance(n, ast.ClassDef)}
STUB_FUNCTIONS = {n.name: n for n in TREE.body if isinstance(n, ast.FunctionDef)}


def normalized(doc: str | None) -> str:
    """Make docstrings comparable whatever their line wrapping.

    Args:
        doc: A docstring, or None.

    Returns:
        The paragraphs with their whitespace collapsed, joined by blank lines.

    """
    if not doc:
        return ""
    paragraphs = re.split(r"\n\s*\n", inspect.cleandoc(doc))
    return "\n\n".join(" ".join(p.split()) for p in paragraphs)


def literal(node: ast.expr | None) -> Any:
    """Evaluate a default value of the stub.

    Args:
        node: The default, or None when there is none.

    Returns:
        The value (Ellipsis for `...`), or inspect.Parameter.empty.

    """
    if node is None:
        return inspect.Parameter.empty
    return ast.literal_eval(node)


def stub_parameters(node: ast.FunctionDef) -> list[tuple[str, Any, Any]]:
    """List the parameters of a function of the stub.

    Args:
        node: The function.

    Returns:
        (name, kind, default) of every parameter, in order.

    """
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    out = []
    for i, (arg, default) in enumerate(zip(positional, defaults, strict=True)):
        kind = (
            inspect.Parameter.POSITIONAL_ONLY
            if i < len(args.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        out.append((arg.arg, kind, literal(default)))
    if args.vararg:
        out.append((args.vararg.arg, inspect.Parameter.VAR_POSITIONAL, None))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        out.append((arg.arg, inspect.Parameter.KEYWORD_ONLY, literal(default)))
    if args.kwarg:
        out.append((args.kwarg.arg, inspect.Parameter.VAR_KEYWORD, None))
    return out


def runtime_parameters(obj: Any) -> list[tuple[str, Any, Any]]:
    """List the parameters of a function of the module.

    Args:
        obj: A function, method descriptor or class.

    Returns:
        (name, kind, default) of every parameter, in order.

    """
    out = []
    for p in inspect.signature(obj).parameters.values():
        default = None if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) else p.default
        out.append((p.name, p.kind, default))
    return out


def comparable(params: list[tuple[str, Any, Any]]) -> list[tuple[str, Any, str]]:
    """Make defaults comparable by type and value (0 differs from 0.0).

    Args:
        params: (name, kind, default) of every parameter.

    Returns:
        The same with the defaults written with repr.

    """
    return [(name, kind, repr(default)) for name, kind, default in params]


def decorators(node: ast.FunctionDef) -> set[str]:
    """Name the decorators of a function of the stub.

    Args:
        node: The function.

    Returns:
        The names, such as "property" and "staticmethod".

    """
    return {d.id for d in node.decorator_list if isinstance(d, ast.Name)}


def is_dunder(name: str) -> bool:
    """Whether a name is a special name such as __init__.

    Args:
        name: The name.

    Returns:
        True for names that start and end with two underscores.

    """
    return name.startswith("__") and name.endswith("__")


def base_name(node: ast.expr) -> tuple[str, str]:
    """Resolve a base class of the stub.

    Args:
        node: The base, such as Error or builtins.FileNotFoundError.

    Returns:
        (module, qualified name) as the class at run time has them.

    """
    if isinstance(node, ast.Attribute):
        assert isinstance(node.value, ast.Name)
        assert node.value.id == "builtins"
        return ("builtins", node.attr)
    assert isinstance(node, ast.Name)
    if node.id in STUB_CLASSES:
        return ("miwake", node.id)
    assert hasattr(builtins, node.id), node.id
    return ("builtins", node.id)


def test_the_module_has_exactly_the_names_of_the_stub() -> None:
    """Every public name of the module is in the stub, and the other way around."""
    in_stub = set(STUB_CLASSES) | set(STUB_FUNCTIONS) | {"__version__"}
    at_runtime = {n for n in vars(_miwake) if not is_dunder(n)} | {"__version__"}
    assert in_stub == at_runtime


def test_the_package_exports_the_public_names() -> None:
    """The package re-exports every public name of the extension module."""
    public = {n for n in vars(_miwake) if not n.startswith("_")} | {"__version__"}
    assert set(mw.__all__) == public | {"compat"}
    for name in mw.__all__:
        assert getattr(mw, name) is not None


@pytest.mark.parametrize("name", sorted(STUB_FUNCTIONS))
def test_functions_match_the_stub(name: str) -> None:
    """Module functions have the parameters and the docstring of the stub."""
    node = STUB_FUNCTIONS[name]
    obj = getattr(_miwake, name)
    assert comparable(runtime_parameters(obj)) == comparable(stub_parameters(node))
    if not name.startswith("_"):
        assert normalized(obj.__doc__) == normalized(ast.get_docstring(node))
        assert ast.get_docstring(node), f"{name} has no docstring"


EXCEPTIONS = sorted(name for name, node in STUB_CLASSES.items() if node.bases)
CLASSES = sorted(set(STUB_CLASSES) - set(EXCEPTIONS))


@pytest.mark.parametrize("name", CLASSES)
def test_classes_match_the_stub(name: str) -> None:
    """Classes have the members, parameters and docstrings of the stub."""
    node = STUB_CLASSES[name]
    cls = getattr(_miwake, name)
    assert normalized(cls.__doc__) == normalized(ast.get_docstring(node))
    assert ast.get_docstring(node), f"{name} has no docstring"
    members: set[str] = set()
    for item in node.body:
        if isinstance(item, ast.Assign):
            assert len(item.targets) == 1 and isinstance(item.targets[0], ast.Name)
            assert isinstance(item.value, ast.Name)
            alias, target = item.targets[0].id, item.value.id
            assert inspect.getattr_static(cls, alias) is inspect.getattr_static(cls, target)
            members.add(alias)
        if isinstance(item, ast.AnnAssign):
            assert isinstance(item.target, ast.Name)
            members.add(item.target.id)
            assert isinstance(getattr(cls, item.target.id), str)
        if not isinstance(item, ast.FunctionDef):
            continue
        members.add(item.name)
        member = f"{name}.{item.name}"
        if item.name == "__init__":
            expected = comparable(stub_parameters(item)[1:])
            assert comparable(runtime_parameters(cls)) == expected, member
            continue
        if (
            name == "Image"
            and item.name in {"__buffer__", "__release_buffer__"}
            and not hasattr(bytes, item.name)
        ):
            # Before PEP 688 the native buffer slots work through memoryview only.
            pixel = mw.Image.from_buffer(b"x", width=1, height=1, layout="gray")
            with memoryview(pixel) as view:
                assert view.tobytes() == b"x"
            continue
        assert getattr(cls, item.name, None) is not None, f"{member} is missing"
        if is_dunder(item.name):
            continue
        attr = inspect.getattr_static(cls, item.name)
        kinds = decorators(item)
        assert isinstance(attr, staticmethod) == ("staticmethod" in kinds), member
        if isinstance(attr, staticmethod):
            # The wrapper has the docstring of staticmethod, not of the function
            attr = attr.__func__
        doc = ast.get_docstring(item)
        assert doc, f"{member} has no docstring"
        assert normalized(attr.__doc__) == normalized(doc), member
        if "property" in kinds:
            assert inspect.isdatadescriptor(attr), f"{member} is not a property"
            continue
        runtime = runtime_parameters(getattr(cls, item.name))
        stub = stub_parameters(item)
        if "staticmethod" not in kinds:
            # self is positional-only in the text signatures of built-in methods
            assert runtime[0][0] == stub[0][0] == "self", member
            runtime, stub = runtime[1:], stub[1:]
        assert comparable(runtime) == comparable(stub), member
    extra = {n for n in vars(cls) if not is_dunder(n)} - members
    assert not extra, f"{name} has members missing from the stub: {sorted(extra)}"


@pytest.mark.parametrize("name", EXCEPTIONS)
def test_exceptions_match_the_stub(name: str) -> None:
    """Exception classes have the bases and docstrings of the stub."""
    node = STUB_CLASSES[name]
    cls = getattr(_miwake, name)
    nested = [(cls, node)] + [
        (getattr(cls, item.name), item)
        for item in node.body
        if isinstance(item, ast.ClassDef)
    ]
    for runtime, stub in nested:
        bases = [(b.__module__, b.__qualname__) for b in runtime.__bases__]
        assert bases == [base_name(b) for b in stub.bases], runtime.__qualname__
        assert runtime.__module__ == "miwake"
        assert normalized(runtime.__doc__) == normalized(ast.get_docstring(stub))
        assert issubclass(runtime, mw.Error)
