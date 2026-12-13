"""在真实收发结构上用已知参数生成风格值（docs/03 第 3 节）。

每个学习者的每条消息按产出方程生成，此后作为收信人的输入，因此风格
会沿收发网络传播。发信人、收信人、时间和观测噪声 r 都取自语料；
非学习者（Enron 中邮箱不在语料里的人）发来的消息保持真实值，作为
外生的输入。另可加入发信人自身的短程波动：P 的消息围绕基线做
Ornstein–Uhlenbeck 波动，相关长度以 P 自己的消息条数计；波动进入
P 的消息，也就经伙伴的回复和适应回到 P 的输入，但不是学习。

生成按时间逐条进行，所有模拟世界在一个批量维上同时计算。生成参数
取自人类数据在 ``person`` 设置下的拟合（``calibrate``）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import scipy.signal
import torch

from .estimation import (
    SETTINGS,
    Data,
    baselines,
    estimate,
    total_variance,
    unit_weights,
)
from .learner import posterior, transfer_of
from .replay import Replay, decay, precision

LAGS = (1, 2, 3, 5, 10)  # 估计发信人波动所用的滞后（P 自己的消息条数）


@dataclass(frozen=True)
class Truth:
    c: float
    rho: float
    eta: float
    phi: float
    gamma: float
    V: np.ndarray  # (K,)
    baselines: np.ndarray  # (人数, K)
    persistence: np.ndarray | None = None  # (K,) 发信人波动的平稳方差
    length: float = 1.0  # 波动的相关长度（P 自己的消息条数）

    def with_(self, **changes) -> Truth:
        return replace(self, **changes)


def _own_order(rep: Replay) -> np.ndarray:
    obs = np.flatnonzero(rep.observed)
    return obs[np.lexsort((obs, rep.time[obs], rep.sender[obs]))]


def own_covariance(rep: Replay, x, r, b, lags) -> np.ndarray:
    """P 自己相隔 ℓ 条、写给不同对象的两条消息的协方差。

    x 为 (..., N, K)，b 为 (..., 人数, K)；返回 (..., 滞后数, K)。
    偏离取 x − b 再减去各关系阶段的加权均值（与估计吸收的截距一致），
    两条消息的观测噪声独立，按 1/r 的乘积加权。
    """
    w = np.where(np.isfinite(r), 1 / np.where(np.isfinite(r), r, 1), 0.0)
    w = w * rep.observed[:, None]
    e = np.nan_to_num(x - np.take(b, rep.sender, axis=-2))
    stage = rep.stage
    for level in np.unique(stage):
        m = (stage == level) & rep.observed
        mean = (w[m] * e[..., m, :]).sum(-2) / w[m].sum(0)
        e[..., m, :] -= mean[..., None, :]
    order = _own_order(rep)
    out = []
    for lag in lags:
        i, j = order[:-lag], order[lag:]
        keep = (rep.sender[i] == rep.sender[j]) & (
            rep.recipient[i] != rep.recipient[j]
        )
        i, j = i[keep], j[keep]
        ww = w[i] * w[j]
        out.append((ww * e[..., i, :] * e[..., j, :]).sum(-2) / ww.sum(0))
    return np.stack(out, axis=-2)


def calibrate_persistence(covariance, lags) -> tuple[np.ndarray, float]:
    """按指数衰减 v e^(−ℓ/L) 拟合 OU 波动的平稳方差 (K,) 与相关长度。

    相关长度用全部特征平均的协方差在各滞后上做最小二乘；平稳方差
    使各特征滞后 1 的协方差与数据一致，负值取 0。
    """
    lags = np.asarray(lags, dtype=float)
    pooled = covariance.mean(-1)
    grid = np.linspace(0.5, 30, 591)
    errors = []
    for length in grid:
        shape = np.exp(-lags / length)
        v = (shape @ pooled) / (shape @ shape)
        errors.append(((pooled - v * shape) ** 2).sum())
    length = float(grid[int(np.argmin(errors))])
    variance = np.clip(covariance[0], 0, None) * np.exp(lags[0] / length)
    return variance, length


def calibrate(data: Data, lags=LAGS) -> Truth:
    """人类数据在 ``person`` 设置下的拟合，作为生成参数。

    基线、V、c、ρ、η 取拟合值；发信人波动按 P 自己写给不同对象的
    消息之间的协方差校准，其方差从观测噪声 φ r 中扣除，使生成数据
    的残差方差与人类数据一致。
    """
    obs_w, person_w = unit_weights(data)
    base = baselines(data, obs_w, person_w)
    fit = estimate(data, SETTINGS["person"])
    x, r = data.x.cpu().numpy(), data.r.cpu().numpy()
    b = base.b.cpu().numpy()
    variance, length = calibrate_persistence(
        own_covariance(data.rep, x, r, b, lags), lags
    )
    observed = data.rep.observed
    return Truth(
        c=float(fit.c),
        rho=float(fit.rho),
        eta=float(fit.eta),
        phi=float(fit.phi) - float(np.nanmean(variance / r[observed])),
        gamma=data.rep.gammas[0],
        V=total_variance(data, base, person_w).cpu().numpy(),
        baselines=b,
        persistence=variance,
        length=length,
    )


def _fluctuation(rep: Replay, truth: Truth, n_worlds: int, rng) -> np.ndarray:
    """(世界数, N, K) 学习者自身的 OU 波动。"""
    k = len(truth.V)
    out = np.zeros((n_worlds, rep.n, k))
    if truth.persistence is None:
        return out
    a = np.exp(-1 / truth.length)
    scale = np.sqrt(truth.persistence * (1 - a**2))
    order = _own_order(rep)
    for rows in pd.Series(order).groupby(rep.sender[order]).agg(list):
        rows = np.asarray(rows)
        shocks = rng.standard_normal((n_worlds, len(rows), k)) * scale
        # 第一条从平稳分布出发
        shocks[:, 0] = shocks[:, 0] / np.sqrt(1 - a**2)
        out[:, rows] = scipy.signal.lfilter([1.0], [1.0, -a], shocks, axis=1)
    return out


def generate(
    rep: Replay,
    x: np.ndarray,
    r: np.ndarray,
    truth: Truth,
    n_worlds: int,
    seed: int,
    device="cpu",
    dtype=torch.float64,
) -> torch.Tensor:
    """生成全部消息的风格，形状 (世界数, N, K)。

    学习者的消息按产出方程生成；其余消息取真实值 ``x``。r 为 NaN 的
    位置为 NaN。
    """
    rng = np.random.default_rng(seed)
    n, k = r.shape
    as_t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
    observed = np.isfinite(r)
    noise = rng.standard_normal((n_worlds, n, k)) * np.sqrt(
        truth.phi * np.where(observed, r, 0.0)
    )
    offset = as_t(noise + _fluctuation(rep, truth, n_worlds, rng))
    p = precision(as_t(r))
    present = as_t(observed)
    real = as_t(np.nan_to_num(x))
    b = as_t(truth.baselines)
    V = as_t(truth.V)
    gamma = truth.gamma
    W = decay(rep, p[rep.tensor("edge", device)], gamma)
    factor = (gamma ** rep.tensor("row_age", device)).to(dtype)[:, None]
    D = torch.zeros((n_worlds, len(rep.edge), k), dtype=dtype, device=device)
    out = torch.zeros((n_worlds, n, k), dtype=dtype, device=device)
    starts, edges = rep.row_start, rep.row_edge
    edge_of, rank, gap = rep.edge_of, rep.edge_rank, rep.edge_gap
    for t in range(n):
        if rep.observed[t]:
            a, z = starts[t], starts[t + 1]
            p_t = rep.sender[t]
            base = b[p_t][None]
            if z > a:
                rows = torch.as_tensor(edges[a:z], device=device)
                target = torch.as_tensor(
                    [rep.target[t] - a if rep.target[t] >= 0 else -1],
                    device=device,
                )
                _, theta, _, _ = posterior(
                    factor[a:z] * W[rows],
                    factor[a:z] * D[:, rows],
                    base,
                    torch.zeros(z - a, dtype=torch.int64, device=device),
                    target,
                    truth.c,
                    V,
                )
                mean = base + truth.rho * (theta[:, 0] - base)
            else:
                mean = base.expand(n_worlds, k)
            if rep.reply[t]:
                seen = present[rep.last[t]]
                mean = mean + truth.eta * (out[:, rep.last[t]] - base) * seen
            out[:, t] = mean + offset[:, t]
        else:
            out[:, t] = real[t]
        e = edge_of[t]
        if e >= 0:
            carried = gamma ** gap[e] * D[:, e - 1] if rank[e] > 0 else 0.0
            D[:, e] = carried + p[t] * out[:, t]
    return torch.where(present > 0, out, torch.full_like(out, torch.nan))


def allocation_predictions(V, r) -> pd.DataFrame:
    """学习者对输入分配的预测：拟合的 V、中位观测噪声下的迁移系数。

    ``from_b``：A 有 10 条消息，B 有 0–30 条（A 的输入不变，B 的证据
    增加）；``spread``：B 有 2 条，其他人共 24 条消息平均分给 1–24 个
    来源。c 取 0、0.25、0.5、0.75、1，各特征分别计算后平均。
    """
    noise = np.nanmedian(r, axis=0)
    rows = []
    for c in (0.0, 0.25, 0.5, 0.75, 1.0):
        for n_b in range(31):
            T = transfer_of(n_b, [10], noise, c, V)
            rows.append(
                {"kind": "from_b", "c": c, "x": n_b, "T": float(T.mean())}
            )
        for sources in (1, 2, 3, 4, 6, 8, 12, 24):
            T = transfer_of(2, [24 // sources] * sources, noise, c, V)
            rows.append(
                {"kind": "spread", "c": c, "x": sources, "T": float(T.mean())}
            )
    return pd.DataFrame(rows)
