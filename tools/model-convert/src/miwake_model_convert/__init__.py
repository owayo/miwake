"""ONNX のモデルを miwake の `.mwk` 形式に変換し、ONNX Runtime で検証する。

形式の仕様は docs/model-format.md にある。
"""

__version__ = "0.1.0"

#: provenance.converter.name に書く名前。
CONVERTER_NAME = "miwake-model-convert"
