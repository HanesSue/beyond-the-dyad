"""向量的诊断：主成分对应什么、编码了哪些特征、遮盖改变了什么。

所有函数只读向量和消息层面的变量，不依赖认知模型。跨局的检验一律
按整局留出（12 折），因为同一局的消息共享话题和人。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

ALPHAS = np.logspace(-2, 4, 13)


def rates(counts, opportunities) -> np.ndarray:
    """c / n，没有机会时为 NaN。"""
    c = np.asarray(counts, dtype=float)
    n = np.asarray(opportunities, dtype=float)
    return np.divide(c, n, out=np.full(c.shape, np.nan), where=n > 0)


def spearman(scores: np.ndarray, table: pd.DataFrame) -> pd.DataFrame:
    """每个得分列与表中每列的 Spearman 相关，成对删除缺失。"""
    frame = pd.DataFrame(
        scores, columns=[f"PC{i + 1}" for i in range(scores.shape[1])]
    )
    ranked = pd.concat([frame, table.reset_index(drop=True)], axis=1).rank()
    corr = ranked.corr(min_periods=50)
    return corr.loc[table.columns, frame.columns]


def explained_share(scores: np.ndarray, groups: pd.DataFrame) -> pd.DataFrame:
    """每个得分列的方差中，各分组变量（单独作为类别）解释的比例。

    即单因素方差分析的 η²。
    """
    rows = {}
    for name, column in groups.items():
        codes = pd.factorize(column.astype(str))[0]
        counts = np.bincount(codes)
        total = ((scores - scores.mean(0)) ** 2).sum(0)
        means = np.stack(
            [
                np.bincount(codes, weights=scores[:, j]) / counts
                for j in range(scores.shape[1])
            ],
            axis=1,
        )
        between = (counts[:, None] * (means - scores.mean(0)) ** 2).sum(0)
        rows[name] = between / total
    return pd.DataFrame(
        rows, index=[f"PC{i + 1}" for i in range(scores.shape[1])]
    ).T


def probe(
    inputs: np.ndarray, targets: pd.DataFrame, games: np.ndarray
) -> pd.DataFrame:
    """用向量线性预测每个目标，整局留出的 R²。

    每一折在训练局上用广义交叉验证选岭回归的惩罚，再预测留出局；
    R² 按全部留出预测合并计算。目标缺失的消息不参与该目标。
    """
    inputs = np.asarray(inputs, dtype=float)
    rows = []
    for name, target in targets.items():
        y = target.to_numpy(dtype=float)
        observed = np.isfinite(y)
        predicted = np.full(len(y), np.nan)
        for game in np.unique(games):
            test = (games == game) & observed
            train = (games != game) & observed
            if not test.any():
                continue
            model = RidgeCV(alphas=ALPHAS).fit(inputs[train], y[train])
            predicted[test] = model.predict(inputs[test])
        y, p = y[observed], predicted[observed]
        residual = ((y - p) ** 2).sum()
        rows.append(
            {
                "target": name,
                "n": int(observed.sum()),
                "r2": float(1 - residual / ((y - y.mean()) ** 2).sum()),
                "r": float(np.corrcoef(y, p)[0, 1]),
            }
        )
    return pd.DataFrame(rows)


def cosine_shift(raw: np.ndarray, masked: np.ndarray) -> np.ndarray:
    """同一条消息原文与遮盖后向量的余弦（两者都是单位向量）。"""
    return np.einsum("nd,nd->n", raw, masked)


def canonical_correlations(a: np.ndarray, b: np.ndarray) -> list[float]:
    """两组得分之间的典型相关（降序）。"""
    qa, _ = np.linalg.qr(a - a.mean(0))
    qb, _ = np.linalg.qr(b - b.mean(0))
    return np.linalg.svd(qa.T @ qb, compute_uv=False).tolist()


def subspace_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """两组正交归一的行向量张成子空间的重合度，0 到 1。

    等于主角余弦平方的平均：‖A Bᵀ‖²_F / k。
    """
    return float(((a @ b.T) ** 2).sum() / len(a))
