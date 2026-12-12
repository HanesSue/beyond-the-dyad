"""在真实收发结构上用已知参数生成风格值（docs/03 第 4 节）。

每个玩家都是学习者：每条消息按产出方程生成，此后作为收信人的输入，
因此风格会沿收发网络传播。发信人、收信人、顺序和观测噪声 r 都取自
语料。另可加入发信人自身的短程波动：P 的消息围绕基线做
Ornstein–Uhlenbeck 波动，相关长度以 P 自己的消息条数计；波动进入
P 的消息，也就经伙伴的回复和适应回到 P 的输入，但不是学习。

生成按消息顺序逐条进行，所有模拟世界在一个批量维上同时计算。
生成参数取自人类数据在 ``player`` 设置下的拟合（``calibrate``）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.signal
import torch

from .estimation import SETTINGS, Data, baselines, estimate, total_variance
from .learner import posterior
from .replay import COUNTRIES, Replay

LAGS = (1, 2, 3, 5, 10)  # 估计发信人波动所用的滞后（P 自己的消息条数）


@dataclass(frozen=True)
class Truth:
    c: float
    rho: float
    eta: float
    phi: float
    V: np.ndarray  # (K,)
    baselines: np.ndarray  # (玩家数, K)
    persistence: np.ndarray | None = None  # (K,) 发信人波动的平稳方差
    length: float = 1.0  # 波动的相关长度（P 自己的消息条数）


def own_covariance(
    rep: Replay, x: np.ndarray, r: np.ndarray, b: np.ndarray, lags
) -> np.ndarray:
    """P 自己相隔 ℓ 条、写给不同对象的两条消息的协方差。

    x 为 (..., N, K)，b 为 (..., 玩家数, K)；返回 (..., 滞后数, K)。
    偏离取 x − b 再减去各关系阶段的加权均值（与估计吸收的截距一致），
    两条消息的观测噪声独立，按 1/r 的乘积加权。
    """
    w = np.where(np.isfinite(r), 1 / np.where(np.isfinite(r), r, 1), 0.0)
    e = np.nan_to_num(x - np.take(b, rep.player, axis=-2))
    stage = rep.stage
    for level in np.unique(stage):
        m = stage == level
        mean = (w[m] * e[..., m, :]).sum(-2) / w[m].sum(0)
        e[..., m, :] -= mean[..., None, :]
    order = np.lexsort((np.arange(rep.n), rep.player))
    out = []
    for lag in lags:
        i, j = order[:-lag], order[lag:]
        keep = (rep.player[i] == rep.player[j]) & (
            rep.recipient[i] != rep.recipient[j]
        )
        i, j = i[keep], j[keep]
        ww = w[i] * w[j]
        out.append((ww * e[..., i, :] * e[..., j, :]).sum(-2) / ww.sum(0))
    return np.stack(out, axis=-2)


def calibrate_persistence(
    covariance: np.ndarray, lags
) -> tuple[np.ndarray, float]:
    """按指数衰减 v e^(−ℓ/L) 拟合 OU 波动的平稳方差 (K,) 与相关长度。

    相关长度用全部特征平均的协方差在各滞后上做最小二乘；平稳方差
    使各特征滞后 1 的协方差与数据一致，负值取 0。
    """
    lags = np.asarray(lags, dtype=float)
    pooled = covariance.mean(-1)
    grid = np.linspace(0.5, 10, 191)
    errors = []
    for length in grid:
        shape = np.exp(-lags / length)
        v = (shape @ pooled) / (shape @ shape)
        errors.append(((pooled - v * shape) ** 2).sum())
    length = float(grid[int(np.argmin(errors))])
    variance = np.clip(covariance[0], 0, None) * np.exp(lags[0] / length)
    return variance, length


def calibrate(data: Data, lags=LAGS) -> Truth:
    """人类数据在 ``player`` 设置下的拟合，作为生成参数。

    基线、V、c、ρ、η 取拟合值；发信人波动按 P 自己写给不同对象的
    消息之间的协方差校准，其方差从观测噪声 φ r 中扣除，使生成数据
    的残差方差与人类数据一致。
    """
    setting = SETTINGS["player"]
    base = baselines(data, setting)
    fit = estimate(data, setting)
    x, r = data.x.cpu().numpy(), data.r.cpu().numpy()
    b = base.b.cpu().numpy()
    variance, length = calibrate_persistence(
        own_covariance(data.rep, x, r, b, lags), lags
    )
    return Truth(
        c=float(fit.c),
        rho=float(fit.rho),
        eta=float(fit.eta),
        phi=float(fit.phi) - float(np.nanmean(variance / r)),
        V=total_variance(data, base).cpu().numpy(),
        baselines=b,
        persistence=variance,
        length=length,
    )


def _fluctuation(rep: Replay, truth: Truth, n_worlds: int, rng) -> np.ndarray:
    """(世界数, N, K) 发信人自身的 OU 波动。"""
    k = len(truth.V)
    out = np.zeros((n_worlds, rep.n, k))
    if truth.persistence is None:
        return out
    a = np.exp(-1 / truth.length)
    scale = np.sqrt(truth.persistence * (1 - a**2))
    for rows in (
        pd.Series(np.arange(rep.n)).groupby(rep.player).indices.values()
    ):
        shocks = rng.standard_normal((n_worlds, len(rows), k)) * scale
        # 第一条从平稳分布出发
        shocks[:, 0] = shocks[:, 0] / np.sqrt(1 - a**2)
        out[:, rows] = scipy.signal.lfilter([1.0], [1.0, -a], shocks, axis=1)
    return out


def generate(
    rep: Replay,
    r: np.ndarray,
    truth: Truth,
    n_worlds: int,
    seed: int,
    device="cpu",
    dtype=torch.float64,
) -> torch.Tensor:
    """生成全部消息的 x，形状 (世界数, N, K)；r 为 NaN 的位置为 NaN。"""
    rng = np.random.default_rng(seed)
    n, k = r.shape
    as_t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
    observed = np.isfinite(r)
    precision = as_t(np.where(observed, 1 / np.where(observed, r, 1), 0.0))
    noise = rng.standard_normal((n_worlds, n, k)) * np.sqrt(
        truth.phi * np.where(observed, r, 0.0)
    )
    offset = as_t(noise + _fluctuation(rep, truth, n_worlds, rng))
    b = as_t(truth.baselines)
    V = as_t(truth.V)
    W = torch.zeros((rep.n_players, 7, k), dtype=dtype, device=device)
    S = torch.zeros(
        (n_worlds, rep.n_players, 7, k), dtype=dtype, device=device
    )
    x = torch.zeros((n_worlds, n, k), dtype=dtype, device=device)
    # 发信人在收信人的来源维上的位置
    slot_of = {c: i for i, c in enumerate(COUNTRIES)}
    country = rep.players["country"].to_numpy()
    slots = [slot_of[c] for c in country[rep.player]]
    players, recipients = rep.player.tolist(), rep.recipient.tolist()
    sources = rep.source.tolist()
    reply, last = rep.reply.tolist(), rep.last.tolist()
    for t in range(n):
        p, q = players[t], recipients[t]
        _, theta, _, _ = posterior(W[p], S[:, p], b[p], sources[t], truth.c, V)
        mean = b[p] + truth.rho * (theta - b[p])
        if reply[t]:
            mean = mean + truth.eta * (x[:, last[t]] - b[p])
        x[:, t] = mean + offset[:, t]
        W[q, slots[t]] += precision[t]
        S[:, q, slots[t]] += precision[t] * x[:, t]
    observed = torch.as_tensor(observed, device=device)
    return torch.where(observed, x, torch.full_like(x, torch.nan))
