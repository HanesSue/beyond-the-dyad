"""产出方程的系数 phi、kappa、rho。

每个目标在每个坐标上：``Y = X β + ε``，``ε ~ N(0, σ²)``，β 用
零中心（可改）的高斯先验。给定输出噪声 σ 时，系数有解析的高斯
后验与边际似然；σ 本身取训练边际似然最大的值。系数跨人、跨坐标
共享；残差按独立同分布处理，所以区间可能偏窄。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

Z95 = 1.959963984540054
# 估计输出噪声标准差时的搜索范围
NOISE_SD_BOUNDS = (1e-3, 1e3)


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

        均以选定的超参数和噪声为条件。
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


@dataclass(frozen=True)
class _Statistics:
    """回归的充分统计量：r = y − X m0 是相对先验均值的残差。"""

    names: tuple[str, ...]
    prior_mean: np.ndarray
    prior_sd: np.ndarray
    xtx: np.ndarray
    xtr: np.ndarray
    rtr: float
    n_messages: int
    n_coordinates: int


def _statistics(trials, config) -> _Statistics:
    n, k, j = trials.X.shape
    if n == 0:
        raise ValueError(
            "训练局里没有可评分的目标；请减少校准条数或检查训练局"
        )
    x = trials.X.reshape(n * k, j)
    m0, sd = map(np.array, config.coefficient_prior(trials.names))
    r = trials.Y.reshape(n * k) - x @ m0
    return _Statistics(
        trials.names, m0, sd, x.T @ x, x.T @ r, float(r @ r), n, k
    )


def _posterior(s: _Statistics, noise_sd: float) -> CoefficientPosterior:
    variance = noise_sd**2
    n_obs = s.n_messages * s.n_coordinates
    logdet = n_obs * np.log(variance)
    if s.names:
        a = np.diag(1 / s.prior_sd**2) + s.xtx / variance
        u = s.xtr / variance
        shift = np.linalg.solve(a, u)
        mean = s.prior_mean + shift
        covariance = np.linalg.inv(a)
        quad = s.rtr / variance - u @ shift
        logdet_a = 2 * np.log(np.diag(np.linalg.cholesky(a))).sum()
        logdet += np.log(s.prior_sd**2).sum() + logdet_a
    else:
        mean = np.empty(0)
        covariance = np.zeros((0, 0))
        quad = s.rtr / variance
    evidence = -0.5 * (n_obs * np.log(2 * np.pi) + logdet + quad)
    return CoefficientPosterior(
        s.names,
        mean,
        covariance,
        float(noise_sd),
        float(evidence),
        s.n_messages,
        s.n_coordinates,
    )


def fit_coefficients(
    trials, config, noise_sd: float | None = None
) -> CoefficientPosterior:
    """系数后验与边际似然。

    ``noise_sd`` 为 None 时，在 ``NOISE_SD_BOUNDS`` 内取边际似然
    最大的输出噪声标准差。
    """
    s = _statistics(trials, config)
    if noise_sd is not None:
        return _posterior(s, noise_sd)
    low, high = np.log(NOISE_SD_BOUNDS)
    best = minimize_scalar(
        lambda t: -_posterior(s, np.exp(t)).log_evidence,
        bounds=(low, high),
        method="bounded",
        options={"xatol": 1e-8},
    )
    return _posterior(s, float(np.exp(best.x)))


def predict(trials, posterior: CoefficientPosterior) -> dict[str, np.ndarray]:
    """对系数后验积分后的预测。

    返回均值、对数密度、均方误差和各坐标的预测标准差。
    """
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
