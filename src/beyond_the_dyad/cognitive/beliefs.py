"""P 对交流对象的信念：共享层 g 与伙伴层 theta 的高斯后验。

各坐标独立，解析计算。输入只有 P 收到的消息，按来源 j 累计成
两项统计：``weights[j] = Σ 1/r``，``sums[j] = Σ x/r``。``b`` 是
P 的个人基线，用作共享层的先验中心。
"""

from __future__ import annotations

import numpy as np


def moments(weights, sums, b, partner, model, tau2, v0):
    """返回 (共享层均值, 当前伙伴的后验均值, 当前伙伴的后验方差)。"""
    if model == "fully_pooled":
        variance = 1 / (1 / v0 + weights.sum())
        mean = variance * (b / v0 + sums.sum(0))
        return mean, mean, np.full_like(b, variance)
    if model == "partner_only":
        # 先验方差取 v0 + tau²，与同一 tau² 下层级模型的伙伴边际先验相同
        local_variance = v0 + tau2
        variance = 1 / (1 / local_variance + weights[partner])
        mean = variance * (b / local_variance + sums[partner])
        return b.copy(), mean, np.full_like(b, variance)
    if model != "hierarchical":
        raise ValueError(model)
    lambdas = weights / (1 + tau2 * weights)
    vg = 1 / (1 / v0 + lambdas.sum())
    # lambda_j × 均值_j = S_j / (1 + tau² W_j)，W_j = 0 时也成立
    mg = vg * (b / v0 + (sums / (1 + tau2 * weights)[:, None]).sum(0))
    denominator = 1 + tau2 * weights[partner]
    mj = (mg + tau2 * sums[partner]) / denominator
    vj = tau2 / denominator + vg / denominator**2
    return mg, mj, np.full_like(b, vj)


def readout(weights, sums, b, partner, model, tau2, config):
    """产出时读取的预期，以及 (共享层均值, 伙伴均值, 伙伴方差)。

    层级模型按 ``readout_partner_weight`` 混合共享层和伙伴层；
    其余模型读伙伴均值。
    """
    mg, mj, var = moments(
        weights, sums, b, partner, model, tau2, config.shared_prior_variance
    )
    if model == "hierarchical":
        a = config.readout_partner_weight
        return (1 - a) * mg + a * mj, mg, mj, var
    return mj, mg, mj, var
