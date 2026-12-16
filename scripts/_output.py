"""脚本共用的结果读写。

结果写到仓库根目录被 Git 忽略的 ``outputs/<名称>/``，文本一律
UTF-8、LF。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def output_dir(name: str) -> Path:
    path = OUTPUTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def to_builtin(value):
    """把 numpy 和 pandas 的值转成可写入 JSON 的内置类型。

    NaN 与无穷写成 null。
    """
    if isinstance(value, (pd.Series, dict)):
        return {str(k): to_builtin(v) for k, v in dict(value).items()}
    if isinstance(value, pd.DataFrame):
        return to_builtin(value.to_dict(orient="records"))
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def write_json(path: Path, value) -> None:
    text = json.dumps(
        to_builtin(value), ensure_ascii=False, indent=2, allow_nan=False
    )
    Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows) -> None:
    pd.DataFrame(rows).to_csv(
        path, index=False, encoding="utf-8", lineterminator="\n"
    )


def read_csv(path: Path) -> pd.DataFrame:
    """读回 ``write_csv`` 写出的表；只有空字段是缺失值。

    pandas 默认把 ``null``、``None`` 等字符串读成缺失值，模拟真值的
    类别 ``null`` 因此需要关掉这一默认。
    """
    return pd.read_csv(
        path, encoding="utf-8", keep_default_na=False, na_values=[""]
    )
