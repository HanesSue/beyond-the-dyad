"""实验脚本共用的工具：路径与读写、人类消息抽样、三元组距离与评分。

实验脚本不属于核心包，用项目的 uv 环境直接运行，结果写到被 Git 忽略的 ``project/outputs/<实验名>/``。
"""

from __future__ import annotations

import json
import math
import random
import sys
import hashlib
import importlib.metadata
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from beyond_the_dyad import features

ROOT = Path(__file__).resolve().parents[2]
MATERIALS = Path(__file__).resolve().parent / "materials"
OUTPUTS = ROOT / "project" / "outputs"

FEATURE_IDS = features.FEATURE_IDS
# 特征组 → 该组特征在 18 列中的位置
GROUPS: dict[str, list[int]] = {}
for _j, _f in enumerate(features.FEATURES):
    GROUPS.setdefault(_f.group, []).append(_j)

TIE_TOLERANCE = 1e-7


# ---------- 路径与读写 ----------

def output_dir(name: str) -> Path:
    path = OUTPUTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_run_dir(name: str) -> Path:
    """保留每次实验，不因表示、参数或留出局相同而覆盖旧结果。"""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = OUTPUTS / name / f"{stamp}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_run_manifest(out: Path, *, kind: str, provenance: dict, config: dict, **details) -> dict:
    """保存实际输入、配置、代码／依赖与本轮产物的来源链。"""
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL).decode("utf-8").strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    code = [ROOT / "pyproject.toml", ROOT / "uv.lock"]
    for folder in ("project/src/beyond_the_dyad", "project/experiments", "project/experiments/cognitive_model", "project/scripts"):
        code.extend((ROOT / folder).glob("*.py"))
    report = {
        "schema_version": 1, "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": kind, "config": config, "data": provenance,
        "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(code)},
        "output_sha256": {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
                          if p.is_file() and p != out / "manifest.json"},
        **details,
    }
    write_json(out / "manifest.json", report)
    return report


def verify_run_manifest(out: Path, check_current_code: bool = False) -> dict:
    report = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in report["output_sha256"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or sha256(out / path) != expected:
            raise ValueError(f"实验输出哈希不匹配：{relative}")
    if check_current_code:
        for relative, expected in report["code_sha256"].items():
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts or sha256(ROOT / path) != expected:
                raise ValueError(f"代码已改变，需要重新运行：{relative}")
    return report


def read_material(name: str):
    return json.loads((MATERIALS / name).read_text(encoding="utf-8"))


def to_builtin(value):
    """把 numpy 类型转成可写入 JSON 的内置类型；NaN 与无穷写成 null。"""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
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
    text = json.dumps(to_builtin(value), ensure_ascii=False, indent=2, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(to_builtin(row), ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, rows) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def require_embed() -> None:
    """检查风格向量需要的可选依赖，缺少时给出安装命令后退出。"""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        sys.exit("这个实验需要风格向量，请先安装可选依赖：uv sync --extra embed")


# ---------- 消息 ----------

def message_ids(messages: pd.DataFrame) -> list[str]:
    """消息 ID：g{局}-m{局内序号}，与材料文件里的 message_id 格式相同。"""
    return [f"g{g}-m{m}" for g, m in zip(messages["game_id"], messages["absolute_message_index"])]


def word_counts(texts) -> np.ndarray:
    return np.array([len(t.split()) for t in texts])


def sample_human_messages(messages: pd.DataFrame, seed: int = 20261130, per_game: int = 5) -> np.ndarray:
    """每局抽 5 条：≤7 词、8–20 词、>20 词各随机 1 条，再从其余消息中随机补 2 条。

    按长度分层，不按总体比例抽样。返回行号，按局和局内顺序排列。
    """
    rng = random.Random(seed)
    n_words = word_counts(messages["messages"])
    chosen = []
    for _, rows in sorted(messages.groupby("game_id").indices.items()):
        rows = rows.tolist()
        picked = []
        for low, high in ((0, 7), (8, 20), (21, math.inf)):
            candidates = [r for r in rows if low <= n_words[r] <= high]
            if candidates:
                picked.append(rng.choice(candidates))
        picked += rng.sample([r for r in rows if r not in picked], per_game - len(picked))
        chosen += sorted(picked)
    return np.array(chosen)


# ---------- 特征比率与距离 ----------

def rates(counts: np.ndarray, opportunities: np.ndarray) -> np.ndarray:
    """逐条消息的比率；没有机会时为 NaN（缺失，不是 0）。"""
    return np.divide(counts, opportunities, out=np.full(np.shape(counts), np.nan), where=opportunities > 0)


def feature_triplet_distances(a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """18 项特征的三元组距离 D(A,B) 与 D(A,C)。

    只用三条文本都有机会的特征，A/B 与 A/C 用同一组坐标；组内各特征等权，组间等权，
    取平均绝对差。没有共同有效的特征时返回 (None, None, [])。
    """
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    groups = [[j for j in idx if valid[j]] for idx in GROUPS.values()]
    groups = [g for g in groups if g]
    if not groups:
        return None, None, []

    def distance(x, y):
        return float(np.mean([np.mean(np.abs(x[g] - y[g])) for g in groups]))

    return distance(a, b), distance(a, c), [FEATURE_IDS[j] for g in groups for j in g]


def cosine_distance(a, b, center=None) -> float | None:
    """余弦距离 1 − cos，截到 [0, 2]；给出 center 时先减去中心。向量长度为 0 时返回 None。"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if center is not None:
        a, b = a - center, b - center
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(1 - a @ b / norm, 0, 2)) if norm > 1e-12 else None


# ---------- 三元组评分 ----------

def outcome(style: float | None, content: float | None) -> str:
    """风格改动的距离是否大于内容改动：positive／tie／negative；距离无法计算时为 unscorable。"""
    if style is None or content is None:
        return "unscorable"
    margin = style - content
    return "positive" if margin > TIE_TOLERANCE else "negative" if margin < -TIE_TOLERANCE else "tie"


def summarize_outcomes(rows: list[dict]) -> dict:
    counts = Counter(r["outcome"] for r in rows)
    margins = [r["margin"] for r in rows if r["margin"] is not None]
    return {
        "total": len(rows),
        **{k: counts[k] for k in ("positive", "tie", "negative", "unscorable")},
        "median_margin": float(np.median(margins)) if margins else None,
    }
