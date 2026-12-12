"""行为特征（docs/03 第 4 节）：人类数据与生成数据上的同一组统计量。

统计量都在发信人 × 阶段的单元内计算，只比较 P 在同一阶段写给不同
对象的消息，并吸收关系阶段 × 特征的截距（``cell`` 设置）。对每个
观测：z = y − b；d_B 是 B 此前发给 P 的平均风格
减 b（P 还没有收到 B 的消息时为 0）；d_O 是其他伙伴合并后的平均
风格减 b；e 是回声项。回归按 1/r 加权，先在单元内去均值。

- 迁移随 B 的证据衰减：z ~ d_B + e + Σ_k d_O·1[B 的消息条数在第 k
  箱]，得到各箱的经验迁移系数 β_O(k)。伙伴特异的学习者各箱都为 0；
  汇聚的学习者在 B 的证据少时最大；
- 收信对象效应：z ~ d_B + e，取 d_B 的系数，即 P 在同一阶段写给
  不同对象时向各自风格靠拢的程度。
"""

from __future__ import annotations

import numpy as np
import torch

from .estimation import SETTINGS, Baselines, Data, Setting, regression

EVIDENCE_EDGES = (0, 1, 3, 6, 15, 40)
EVIDENCE_LABELS = ("0", "1–2", "3–5", "6–14", "15–39", "40+")


def deviations(data: Data, base: Baselines, stream: str = "received") -> dict:
    """每个观测的 z、d_B、d_O、e，形状都是 (..., N, K)。

    ``stream="unseen"`` 时 d_B、d_O 取替换输入（B 本人的证据不变），
    ``"unprompted"`` 时只用发出时 P 还没有给发信人写过信的消息。
    """
    rep = data.rep
    W, S = data.evidence(stream=stream)
    b = base.b[..., data.index("player"), :]
    source = torch.as_tensor(rep.source, device=W.device)
    rows = torch.arange(rep.n, device=W.device)
    WB, SB = W[rows, source], S[..., rows, source, :]
    WO, SO = W.sum(-2) - WB, S.sum(-2) - SB
    zero = torch.zeros_like(b)
    last = torch.as_tensor(np.maximum(rep.last, 0), device=W.device)
    reply = torch.as_tensor(rep.reply, dtype=W.dtype, device=W.device)
    return {
        "z": data.x - b,
        "d_B": torch.where(WB > 0, SB / WB.clamp_min(1e-12) - b, zero),
        "d_O": torch.where(WO > 0, SO / WO.clamp_min(1e-12) - b, zero),
        "e": torch.nan_to_num(data.x[..., last, :] - b) * reply[:, None],
    }


def statistics(
    data: Data,
    base: Baselines,
    weights=None,
    stream: str = "received",
    setting: Setting = SETTINGS["cell"],
) -> dict:
    """``evidence`` (..., 箱数) 与 ``addressee`` (...)。

    ``weights`` 是每个观测的权重 (..., N)，用于整局重抽样或只取一部分
    观测（如开局阶段）。没有观测、或 d_O 全为 0 的分箱记为 NaN。
    ``setting`` 决定吸收的截距，默认是发信人 × 阶段加关系阶段。
    """
    rep = data.rep
    dev = deviations(data, base, stream)
    from_b = rep.counts[np.arange(rep.n), rep.source]
    bins = np.digitize(from_b, EVIDENCE_EDGES) - 1
    ones = (
        torch.ones(rep.n, dtype=data.x.dtype, device=data.x.device)
        if weights is None
        else weights
    )
    columns = [dev["d_B"], dev["e"]]
    masks = torch.stack(
        [
            torch.as_tensor(bins == k, device=data.x.device)
            for k in range(len(EVIDENCE_EDGES))
        ]
    )
    for mask in masks:
        columns.append(dev["d_O"] * mask[:, None])
    beta, *_ = regression(
        data, dev["z"], torch.stack(columns, dim=-1), ones, setting
    )
    addressee, *_ = regression(
        data, dev["z"], torch.stack(columns[:2], dim=-1), ones, setting
    )
    nonzero = (dev["d_O"] != 0).any(-1)[..., None, :]
    used = ones[..., None, :] * (masks & nonzero)
    empty = used.sum(-1) == 0
    evidence = torch.where(empty, torch.nan, beta[..., 2:])
    return {"evidence": evidence, "addressee": addressee[..., 0]}
