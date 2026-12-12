"""层级学习者的后验（docs/03 第 1 节，论文附录 A）。

对玩家 P、每个特征独立：

    g ~ N(b, v0),  θ_j | g ~ N(g, τ²),  x_i | θ_j ~ N(θ_j, r_i)

以总先验方差 V = v0 + τ² 和先验相关 c = v0 / V 参数化：c = 0 是
伙伴特异，c = 1 是完全汇聚。来源 j 的证据是 W_j = Σ 1/r_i 与
S_j = Σ x_i / r_i。

张量的最后两维是 (来源, 特征)：``W``、``S`` 的形状为 (..., 7, K)，
``b`` 为 (..., K)。``c`` 是标量，或可广播到 ``b`` 去掉特征维之后的
形状；``V`` 可广播到 ``b`` 的形状。前导维可以是观测、模拟世界或
重抽样，按广播规则对齐。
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


def posterior(W, S, b, source, c, V):
    """共享层均值 ĝ、对象 B 的后验均值 θ̂_B，以及 κ_B 和 G。

    ``source`` 是 B 在来源维上的位置：整数，或与观测维（倒数第三
    维）等长的一维整数张量。返回的张量形状都是 (..., K)。
    """
    v0, tau2 = split(c, V)
    denominator = 1 + tau2[..., None, :] * W
    lam = W / denominator
    G = 1 / (1 / v0 + lam.sum(-2))
    g = G * (b / v0 + (S / denominator).sum(-2))
    if isinstance(source, int):
        WB, SB = W[..., source, :], S[..., source, :]
    else:
        rows = torch.arange(len(source), device=source.device)
        WB, SB = W[..., rows, source, :], S[..., rows, source, :]
    kappa = 1 / (1 + tau2 * WB)
    theta = kappa * (g + tau2 * SB)
    return g, theta, kappa, G


def transfer(W, source_a: int, source_b: int, c, V, rho: float):
    """A 的平均风格变动一个单位时，P 写给 B 的消息的变化。

    T = ρ κ_B λ_A G（docs/03 第 1 节），形状 (..., K)。
    """
    v0, tau2 = split(c, V)
    lam = W / (1 + tau2[..., None, :] * W)
    G = 1 / (1 / v0 + lam.sum(-2))
    kappa = 1 / (1 + tau2 * W[..., source_b, :])
    return rho * kappa * lam[..., source_a, :] * G
