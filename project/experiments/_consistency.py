"""多消息测量一致性的共用工具：阶段单元、平衡分半、参照单元匹配、干扰变量分解。

阶段单元（cell）是同一局、同一发信人、同一收信人、同一年份季节的全部消息，按局内顺序排列。
一致性检查只在单元内部取前 k 条消息，把它们随机分成两半比较；分半是同一批消息的重复划分，
不是新的独立观测。
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20261201
MAX_PARTITIONS = 30


@dataclass
class Cell:
    cell_id: str
    game_id: int
    sender: str
    recipient: str
    year: int
    season: str
    rows: np.ndarray   # 消息表中的行号，按局内顺序


def phase_cells(messages: pd.DataFrame, rows=None) -> list[Cell]:
    """把消息（默认全部，或只取 ``rows``）按 局、发信人、收信人、年份、季节 分成单元。"""
    frame = messages if rows is None else messages.iloc[rows]
    keys = ["game_id", "speakers", "receivers", "years", "seasons"]
    cells = []
    for (g, s, r, y, season), positions in frame.groupby(keys).indices.items():
        cells.append(Cell(f"g{g}:{s}>{r}:{y}-{season}", int(g), s, r, int(y), season,
                          frame.index.to_numpy()[np.sort(positions)]))
    return sorted(cells, key=lambda c: c.cell_id)


def select_games(messages: pd.DataFrame, cell_size: int = 20, min_cells: int = 10) -> list[int]:
    """在至少有 ``min_cells`` 个不少于 ``cell_size`` 条消息的单元的局里，选消息长度中位数最短和最长的两局。

    只用元数据选择，不看风格结果；并列时取局号小的。
    """
    words = messages["messages"].str.split().str.len()
    large = Counter(c.game_id for c in phase_cells(messages) if len(c.rows) >= cell_size)
    supported = [int(g) for g in sorted(messages["game_id"].unique()) if large[g] >= min_cells]
    median = {g: float(words[messages["game_id"] == g].median()) for g in supported}
    short = min(supported, key=lambda g: (median[g], g))
    long = min(supported, key=lambda g: (-median[g], g))
    return sorted({short, long})


def stable_seed(text: str, base: int = SEED) -> int:
    """由文字确定的随机种子，同一单元每次运行得到同样的分半。"""
    return (base + int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)) % 2**32


def balanced_partitions(k: int, seed: int, maximum: int = MAX_PARTITIONS) -> list[tuple[np.ndarray, np.ndarray]]:
    """把 0..k-1 分成大小相差不超过 1 的两半，最多 ``maximum`` 种互不重复的分法。

    组合数不超过上限时全部枚举，否则随机抽取。等大的两半 (a, b) 与 (b, a) 视为同一种分法。
    """
    if k < 2:
        return []
    m = k // 2
    rng = np.random.default_rng(seed)
    if math.comb(k, m) <= maximum:
        candidates = itertools.combinations(range(k), m)
    else:
        candidates = (tuple(sorted(rng.choice(k, m, replace=False).tolist())) for _ in itertools.count())
    chosen = {}
    for part in candidates:
        a = tuple(part)
        b = tuple(i for i in range(k) if i not in a)
        key = min(a, b) if len(a) == len(b) else a
        if key in chosen:
            continue
        if len(a) == len(b) and rng.random() < 0.5:
            a, b = b, a
        chosen[key] = (np.array(a, dtype=int), np.array(b, dtype=int))
        if len(chosen) >= maximum:
            break
    return list(chosen.values())


def reference_cell(cell: Cell, k: int, cells_in_phase: list[Cell], log_mean_words) -> Cell | None:
    """同一局同一季节、发信人不同、至少 k 条消息的单元里，前 k 条平均词数（取 log1p）最接近的一个。"""
    target = log_mean_words(cell.rows[:k])
    candidates = [c for c in cells_in_phase if c.sender != cell.sender and len(c.rows) >= k]
    if not candidates:
        return None
    return min(candidates, key=lambda c: (abs(log_mean_words(c.rows[:k]) - target), c.cell_id))


def finite_mean(values, axis=0) -> np.ndarray:
    """忽略 NaN 的平均；全为 NaN 的位置结果为 NaN。"""
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    total = np.where(valid, arr, 0).sum(axis=axis)
    n = valid.sum(axis=axis)
    return np.divide(total, n, out=np.full(np.shape(total), np.nan), where=n > 0)


def median(values) -> float | None:
    x = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def mean(values) -> float | None:
    x = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def correlation(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    return correlation(pd.Series(a[valid]).rank().to_numpy(), pd.Series(b[valid]).rank().to_numpy())


# ---------- 干扰变量：描述性的样本内方差分解 ----------

CONTENT_PROXIES = {
    "country_name": re.compile(r"\b(?:austria|england|france|germany|italy|russia|turkey)\b", re.I),
    "support_word": re.compile(r"\bsupport(?:s|ed|ing)?\b", re.I),
    "attack_defend_word": re.compile(r"\b(?:attack(?:s|ed|ing)?|defend(?:s|ed|ing)?)\b", re.I),
    "explicit_unit_order": re.compile(r"\b[AF]\s+[A-Z]{3}\s*[-–>]\s*[A-Z]{3}\b"),
}


def nuisance_design(frame: pd.DataFrame) -> tuple[np.ndarray, dict[str, list[int]]]:
    """线性设计矩阵：截距、局内发信人与收信人、局内阶段、对数长度、任务词代理。返回矩阵和各组的列号。"""
    columns, groups = [np.ones(len(frame))], {"identity": [0], "phase": [], "length": [], "content": []}

    def add(group, column):
        groups[group].append(len(columns))
        columns.append(np.asarray(column, dtype=float))

    for column in ("speakers", "receivers"):
        labels = frame["game_id"].astype(str) + ":" + frame[column]
        for label in sorted(set(labels))[1:]:
            add("identity", labels == label)
    phase = frame["game_id"].astype(str) + ":" + frame["years"].astype(str) + ":" + frame["seasons"]
    for label in sorted(set(phase))[1:]:
        add("phase", phase == label)
    add("length", np.log1p(frame["messages"].str.split().str.len()))
    for pattern in CONTENT_PROXIES.values():
        add("content", [bool(pattern.search(t)) for t in frame["messages"]])
    return np.column_stack(columns), groups


def orthogonal_basis(design: np.ndarray) -> np.ndarray:
    """设计矩阵列空间的正交基，去掉数值上线性相关的方向。"""
    u, s, _ = np.linalg.svd(np.asarray(design, dtype=float), full_matrices=False)
    tolerance = max(design.shape) * np.finfo(float).eps * (s[0] if len(s) else 0)
    return u[:, s > tolerance]


def explained_fraction(y: np.ndarray, basis: np.ndarray) -> float | None:
    """样本内 R²（设计都含截距，所以只需中心化 y）。y 可以是多列，此时按总平方和合计。"""
    y = np.asarray(y, dtype=float)
    y = y[:, None] if y.ndim == 1 else y
    centered = y - y.mean(axis=0)
    total = float(np.sum(centered ** 2))
    if total < 1e-15:
        return None
    return float(np.clip(np.sum((basis.T @ centered) ** 2) / total, 0, 1))


def incremental_r2(y: np.ndarray, design: np.ndarray, groups: dict[str, list[int]]) -> dict[str, float | None]:
    """完整设计的 R²，以及去掉长度、阶段、任务词代理各一组后 R² 的减少量。"""
    columns = range(design.shape[1])

    def r2(drop):
        return explained_fraction(y, orthogonal_basis(design[:, [c for c in columns if c not in drop]]))

    full = r2([])
    result = {"full_R2": full}
    for name in ("length", "phase", "content"):
        reduced = r2(groups[name])
        result[f"incremental_{name}_R2"] = max(0.0, full - reduced) if full is not None and reduced is not None else None
    return result
