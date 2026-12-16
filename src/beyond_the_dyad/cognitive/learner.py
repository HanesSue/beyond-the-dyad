"""层级学习者的后验（docs/03 第 1 节，论文附录 A）。

对学习者 P、每个特征独立：

    g ~ N(b, v0),  θ_j | g ~ N(g, τ²),  x_i | θ_j ~ N(θ_j, r_i)

以总先验方差 V = v0 + τ² 和先验相关 c = v0 / V 参数化：c = 0 是
伙伴特异，c = 1 是完全汇聚。来源 j 的证据是 W_j = Σ 1/r_i 与
S_j = Σ x_i / r_i。

证据按行给出（``replay.evidence``）：``W`` 为 (R, K)，``S`` 为
(..., R, K)，``row_obs`` 是每行所属的观测，``target`` 是每个观测的
收信人那一行（没有为 −1）。``b`` 为 (..., N, K) 的基线，``c`` 是
标量或形状为前导批量维的张量，``V`` 可广播到 (..., K)。
"""

from __future__ import annotations

import torch

# c = 0 时共享层没有先验方差；取一个极小的 v0，使 ĝ 退化为 b 而
# 公式保持统一，c 可以是逐元素不同的张量
MIN_V0 = 1e-10


def split(c, V) -> tuple[torch.Tensor, torch.Tensor]:
    """(v0, τ²)，形状为 (..., K)。"""
    c = torch.as_tensor(c, dtype=V.dtype, device=V.device)
    c = c[..., None] if c.dim() else c
    return (c * V).clamp_min(MIN_V0), (1 - c) * V


def _sum_rows(values, row_obs, n):
    """(..., R, K) 按观测求和，得到 (..., N, K)。"""
    out = torch.zeros(
        (*values.shape[:-2], n, values.shape[-1]),
        dtype=values.dtype,
        device=values.device,
    )
    return out.index_add_(values.dim() - 2, row_obs, values)


def _own(values, target):
    """(..., R, K) 中每个观测的收信人那一行，没有时为 0。"""
    has = (target >= 0)[:, None].to(values.dtype)
    return values.index_select(values.dim() - 2, target.clamp_min(0)) * has


def posterior(W, S, b, row_obs, target, c, V):
    """共享层均值 ĝ、对收信人 B 的后验均值 θ̂_B，以及 κ_B 和 G。

    返回的张量形状都是 (..., N, K)。
    """
    v0, tau2 = split(c, V)
    v0, tau2 = v0[..., None, :], tau2[..., None, :]
    n = b.shape[-2]
    denominator = 1 + tau2 * W
    G = 1 / (1 / v0 + _sum_rows(W / denominator, row_obs, n))
    g = G * (b / v0 + _sum_rows(S / denominator, row_obs, n))
    kappa = 1 / (1 + tau2 * _own(W, target))
    theta = kappa * (g + tau2 * _own(S, target))
    return g, theta, kappa, G


def transfer(W, row_obs, target, n, c, V, rho: float):
    """其他来源的平均风格都移动一个单位时，P 写给 B 的消息的变化。

    T = ρ κ_B G Σ_{j≠B} λ_j（docs/03 第 1 节），形状 (..., N, K)。
    """
    v0, tau2 = split(c, V)
    v0, tau2 = v0[..., None, :], tau2[..., None, :]
    lam = W / (1 + tau2 * W)
    total = _sum_rows(lam, row_obs, n)
    G = 1 / (1 / v0 + total)
    kappa = 1 / (1 + tau2 * _own(W, target))
    return rho * kappa * G * (total - _own(lam, target))


def transfer_of(n_b: int, others, r, c, V, rho: float = 1.0):
    """B 有 ``n_b`` 条消息、其他来源各有 ``others[j]`` 条时的迁移系数。

    所有消息的观测噪声都是 r（可广播到 (K,)），返回 (K,)。用于在
    给定的 c 和 V 下比较不同的输入分配。
    """
    V = torch.as_tensor(V, dtype=torch.float64)
    counts = [n_b, *others]
    p = 1 / torch.as_tensor(r, dtype=torch.float64).expand(V.shape)
    W = torch.as_tensor(counts, dtype=torch.float64)[:, None] * p
    row_obs = torch.zeros(len(counts), dtype=torch.int64)
    target = torch.tensor([0])
    return transfer(W, row_obs, target, 1, c, V, rho)[0]
