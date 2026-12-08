"""文字認識モデルの変換オプション。CLI とライブラリで既定値を共有する。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from miwake_model_convert.golden import Tolerance


@dataclass
class Options:
    """変換のオプション。"""

    #: 重みを保存する型 (f16 か f32)。
    dtype: str = "f16"
    min_width: int = 8
    max_width: int = 2048
    width_multiple: int = 8
    #: 形の当てはめと定数の畳み込みのために ONNX Runtime を動かす幅。
    probe_widths: list[int] = field(
        default_factory=lambda: [8, 16, 24, 32, 48, 64, 104, 160, 320]
    )
    #: golden を記録する幅。
    golden_widths: list[int] = field(default_factory=lambda: [8, 104, 320, 2048])
    #: golden の入力の種 (順位の差が小さすぎるフレームがあれば次の種を試す)。
    seed: int = 12345
    seed_tries: int = 64
    tolerance: Tolerance = field(default_factory=lambda: Tolerance(1e-4, 1e-3))
    #: 上流の公開 ID (例: `huggingface:org/name`)。
    repository: str | None = None
    revision: str | None = None
    #: 上流のリポジトリの中での重みと文字表の場所 (省略時はファイル名)。
    model_path: str | None = None
    charset_path: str | None = None
    license: str = ""

    def recorded(self) -> dict[str, Any]:
        """provenance.converter.options に記録する値を返す。

        Returns:
            結果に効くオプション (ローカルのパスは含めない)。

        """
        import onnxruntime as ort

        return {
            "dtype": self.dtype,
            "probe_widths": self.probe_widths,
            "golden_widths": self.golden_widths,
            "seed": self.seed,
            "tolerance": self.tolerance.to_json(),
            "golden_reference": f"onnxruntime {ort.__version__} "
            "CPUExecutionProvider, graph optimizations disabled, 1 thread",
        }
