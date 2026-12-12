"""Install the OCR models for this Python package."""

import argparse

from miwake import Error, __version__
from miwake._miwake import _install_models


def main() -> None:
    """Run `python -m miwake models install`."""
    parser = argparse.ArgumentParser(prog="python -m miwake")
    parser.add_argument("--version", action="version", version=f"miwake {__version__}")
    commands = parser.add_subparsers(required=True)
    models = commands.add_parser("models", help="Manage OCR models")
    install = models.add_subparsers(required=True).add_parser(
        "install", help="Download and verify the OCR models for this version of miwake"
    )
    install.add_argument(
        "--model-dir",
        metavar="DIR",
        help="Install in DIR (default: MIWAKE_MODEL_DIR or the user data directory)",
    )
    args = parser.parse_args()
    try:
        directory = _install_models(args.model_dir)
    except Error as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"OCR models ready in {directory}")


if __name__ == "__main__":
    main()
