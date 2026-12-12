"""降维：主成分分析、谱、平行分析。

``Reduction.transform`` 默认把每个坐标除以拟合样本上的标准差，
得到方差为 1 的得分。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class Reduction:
    mean: np.ndarray  # (d,)
    components: np.ndarray  # (k, d)，行正交归一
    explained_variance: np.ndarray  # (k,)
    explained_variance_ratio: np.ndarray  # (k,)

    @property
    def scale(self) -> np.ndarray:
        return np.sqrt(self.explained_variance)

    def transform(self, vectors, standardize: bool = True) -> np.ndarray:
        scores = (np.asarray(vectors, dtype=np.float64) - self.mean) @ (
            self.components.T
        )
        return scores / self.scale if standardize else scores

    def truncate(self, k: int) -> Reduction:
        return Reduction(
            self.mean,
            self.components[:k],
            self.explained_variance[:k],
            self.explained_variance_ratio[:k],
        )


def fit_pca(vectors, n_components: int | None = None) -> Reduction:
    """精确 PCA；``n_components`` 为 None 时保留全部成分。"""
    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(np.asarray(vectors, dtype=np.float64))
    return Reduction(
        pca.mean_,
        pca.components_,
        pca.explained_variance_,
        pca.explained_variance_ratio_,
    )


def spectrum(reduction: Reduction) -> dict:
    """解释方差的累计比例、参与率维数和达到各比例所需的成分数。

    参与率维数 (Σλ)² / Σλ² 衡量方差分散在多少个方向上。
    """
    ratio = reduction.explained_variance_ratio
    cumulative = np.cumsum(ratio)
    lam = reduction.explained_variance
    return {
        "dimension": int(reduction.components.shape[1]),
        "participation_ratio": float(lam.sum() ** 2 / (lam**2).sum()),
        "components_for": {
            f"{p:.0%}": int(np.searchsorted(cumulative, p) + 1)
            for p in (0.5, 0.8, 0.9)
        },
        "first_ratios": ratio[:20].tolist(),
    }


def parallel_analysis(
    vectors,
    n_permutations: int = 5,
    quantile: float = 0.95,
    seed: int = 0,
) -> dict:
    """Horn 平行分析：保留特征值超过逐列置乱数据对应分位数的成分。

    置乱破坏维度之间的相关，保留各维的边际分布；比较在相关矩阵
    （各维标准化）上进行。
    """
    x = np.asarray(vectors, dtype=np.float64)
    x = (x - x.mean(0)) / x.std(0)
    observed = np.linalg.eigvalsh(np.cov(x, rowvar=False))[::-1]
    rng = np.random.default_rng(seed)
    null = np.array(
        [
            np.linalg.eigvalsh(np.cov(rng.permuted(x, axis=0), rowvar=False))[
                ::-1
            ]
            for _ in range(n_permutations)
        ]
    )
    threshold = np.quantile(null, quantile, axis=0)
    above = observed > threshold
    retained = int(np.argmin(above)) if not above.all() else len(above)
    return {
        "retained": retained,
        "observed": observed[:40].tolist(),
        "threshold": threshold[:40].tolist(),
        "n_permutations": n_permutations,
        "quantile": quantile,
    }
