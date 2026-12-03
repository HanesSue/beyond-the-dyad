"""产出方程的系数 phi、kappa、rho。

给定 tau² 和输出噪声时，系数有解析的高斯后验与边际似然。每个
目标在每个坐标上：``Y = X β + ε``，``ε ~ N(0, σ²)``，β 用零中心
（可改）的高斯先验。系数跨人、跨坐标共享；残差按独立同分布
处理，所以区间可能偏窄。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

Z95 = 1.959963984540054


@dataclass
class CoefficientPosterior:
    names: tuple[str, ...]
    mean: np.ndarray
    covariance: np.ndarray
    noise_sd: float
    log_evidence: float
    n_messages: int
    n_coordinates: int

    def table(self) -> list[dict]:
        """每个系数的后验均值、标准差、95% 区间和为正的概率。

        均以选定的 tau² 和噪声为条件。
        """
        sd = np.sqrt(np.maximum(np.diag(self.covariance), 0))
        return [
            {
                "parameter": name,
                "mean": float(m),
                "sd": float(s),
                "lower_95": float(m - Z95 * s),
                "upper_95": float(m + Z95 * s),
                "probability_positive": float(ndtr(m / s)) if s > 0 else None,
            }
            for name, m, s in zip(self.names, self.mean, sd, strict=True)
        ]


def fit_coefficients(trials, noise_sd: float, config) -> CoefficientPosterior:
    n, k, j = trials.X.shape
    if n == 0:
        raise ValueError(
            "训练局里没有可评分的目标；请减少校准条数或检查训练局"
        )
    x = trials.X.reshape(n * k, j)
    y = trials.Y.reshape(n * k)
    m0, sd = map(np.array, config.coefficient_prior(trials.names))
    variance = noise_sd**2
    if j:
        prior_precision = np.diag(1 / sd**2)
        a = prior_precision + x.T @ x / variance
        covariance = np.linalg.inv(a)
        mean = np.linalg.solve(a, prior_precision @ m0 + x.T @ y / variance)
        residual = y - x @ m0
        u = x.T @ residual / variance
        quad = residual @ residual / variance - u @ np.linalg.solve(a, u)
        logdet_a = 2 * np.log(np.diag(np.linalg.cholesky(a))).sum()
        logdet = n * k * np.log(variance) + np.log(sd**2).sum() + logdet_a
    else:
        mean = np.empty(0)
        covariance = np.zeros((0, 0))
        quad = y @ y / variance
        logdet = n * k * np.log(variance)
    evidence = -0.5 * (n * k * np.log(2 * np.pi) + logdet + quad)
    return CoefficientPosterior(
        trials.names, mean, covariance, float(noise_sd), float(evidence), n, k
    )


def predict(trials, posterior: CoefficientPosterior) -> dict[str, np.ndarray]:
    """后验预测：对系数后验积分后的均值、对数密度、均方误差和各坐标的预测标准差。"""
    n, k, j = trials.X.shape
    fitted = np.einsum("nkj,j->nk", trials.X, posterior.mean)
    error = trials.Y - fitted
    covariance = np.einsum(
        "nki,ij,nlj->nkl", trials.X, posterior.covariance, trials.X
    )
    covariance += np.eye(k)[None, :, :] * posterior.noise_sd**2
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, error[..., None])[..., 0]
    logdet = 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1)
    log_score = -0.5 * (k * np.log(2 * np.pi) + logdet + (whitened**2).sum(1))
    return {
        "mean_residual": trials.baselines + fitted,
        "log_score": log_score,
        "squared_error": np.mean(error**2, axis=1),
        "predictive_sd": np.sqrt(np.diagonal(covariance, axis1=1, axis2=2)),
    }
