"""行为特征（docs/03 第 4 节）：人类数据与生成数据上的同一组统计量。

对每个观测（P 写给 B），偏离都相对 P 的基线 b_P，按 1/r 加权：

- ``O``：P 最近收到的 ``WINDOW`` 条来自 B 以外的人的消息的平均；
- ``B``：B 此前发给 P 的全部消息的平均（P 尚未收到时为 0）；
- ``own``：P 最近写给 B 以外的人的 ``WINDOW`` 条消息的平均，控制
  P 自身风格的短程波动；
- ``e``：回声项，直接回复时 B 最近一条消息的偏离。

回归 z ~ O + B + own + e 在发信人 × 收信人与世界 × 时段的截距之内
进行，并吸收关系阶段截距（``estimation.SETTINGS["pair"]``），O 的
系数是经验迁移系数：P 在不同时间写给同一对象时，向近来其他人的风格
靠拢的程度。同一回归换掉 O 得到四个对照：

- ``lead``：P 在这条消息之后才收到的 ``WINDOW`` 条消息（与 O 同时
  进入回归）。学习只能来自已收到的消息；
- ``unseen``：O 中每条消息换成同一发信人此前发给 P 以外的人的私信
  （``replay``），只取找得到替换的位置，看到的与看不到的同时进入
  回归；
- ``thread``：O 去掉与这条消息主题相同的消息，排除转述同一件事；
- ``unprompted``：O 只取发出时 P 还没有给发信人写过信的消息。

``evidence`` 按 P 此前从 B 收到的条数分箱估计迁移系数：部分汇聚的
学习者在 B 的证据少时迁移最大；``evidence_lead`` 在每个分箱里同时
放入 lead；``lags`` 按消息的远近分箱，比较同样
远近的 B 与其他人的消息。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .estimation import SETTINGS, Data, Setting, regression

WINDOW = 10
DEPTH = 60  # 从最近的多少条收信或发信里挑选
LAG_BINS = ((1, 1), (2, 3), (4, 10), (11, 30))
EVIDENCE_EDGES = (0, 1, 3, 6, 15, 40)
EVIDENCE_LABELS = ("0", "1–2", "3–5", "6–14", "15–39", "40+")


@dataclass
class Neighbors:
    """每个观测的候选消息（行号，−1 为无），最近的在前。"""

    before: np.ndarray  # (N, DEPTH) 此前收到的
    after: np.ndarray  # (N, DEPTH) 此后收到的
    own: np.ndarray  # (N, DEPTH) P 此前发出的


def neighbors(rep, depth: int = DEPTH) -> Neighbors:
    n, steps = rep.n, np.arange(depth)
    obs = np.flatnonzero(rep.observed)
    p, m = rep.sender[obs], rep.received[obs]
    start, end = rep.inbox_start[p][:, None], rep.inbox_start[p + 1][:, None]
    last = len(rep.inbox) - 1

    before = np.full((n, depth), -1)
    q = start + m[:, None] - 1 - steps
    before[obs] = np.where(q >= start, rep.inbox[np.clip(q, 0, last)], -1)
    after = np.full((n, depth), -1)
    q = start + m[:, None] + steps
    after[obs] = np.where(q < end, rep.inbox[np.clip(q, 0, last)], -1)

    # P 此前发出的消息：同一发信人按时间排列的观测
    order = obs[np.lexsort((obs, rep.time[obs], p))]
    owner = rep.sender[order]
    first = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    begin = np.repeat(first, np.diff(np.r_[first, len(order)]))[:, None]
    q = np.arange(len(order))[:, None] - 1 - steps
    own = np.full((n, depth), -1)
    own[order] = np.where(q >= begin, order[np.maximum(q, 0)], -1)
    return Neighbors(before, after, own)


def _ranked(rows: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """候选中满足条件者按远近的名次（最近为 1），不满足为 0。"""
    keep = keep & (rows >= 0)
    return np.where(keep, np.cumsum(keep, axis=1), 0)


def _lookup(values: np.ndarray, rows: np.ndarray, missing) -> np.ndarray:
    return np.where(rows >= 0, values[np.maximum(rows, 0)], missing)


def _mean(data: Data, rows: np.ndarray, select: np.ndarray, b):
    """所选消息相对 b 的偏离按 1/r 加权的平均，(..., N, K)。"""
    idx = data.tensor(np.maximum(rows, 0), torch.int64)
    chosen = data.tensor(select & (rows >= 0))
    r = data.r[idx]
    p = torch.where(torch.isfinite(r), 1 / r, torch.zeros_like(r))
    p = p * chosen[..., None]
    x = torch.nan_to_num(data.x[..., idx, :])
    total = p.sum(-2)
    mean = (p * x).sum(-2) / total.clamp_min(1e-12)
    return torch.where(total > 0, mean - b, torch.zeros_like(b))


@dataclass
class Design:
    z: torch.Tensor
    columns: dict  # 名称 → (..., N, K)


def regressors(data: Data, b_persons, nb: Neighbors) -> Design:
    """全部统计量用到的回归量。``b_persons`` 为 (..., 人数, K)。"""
    rep = data.rep
    b = b_persons.index_select(b_persons.dim() - 2, data.index("person"))
    recipient = rep.recipient[:, None]
    source = _lookup(rep.sender, nb.before, -1)
    other = _ranked(nb.before, source != recipient)
    from_b = _ranked(nb.before, source == recipient)
    later = _ranked(nb.after, _lookup(rep.sender, nb.after, -1) != recipient)
    mine = _ranked(nb.own, _lookup(rep.recipient, nb.own, -1) != recipient)
    window = (other >= 1) & (other <= WINDOW)

    edges = _lookup(rep.edge_of, nb.before, -1)
    replaced = _lookup(rep.edge_unseen, edges, -1)
    unprompted = _lookup(rep.edge_unprompted, edges, False)
    thread = rep.thread[:, None]
    same = (thread >= 0) & (_lookup(rep.thread, nb.before, -1) == thread)
    elsewhere = _ranked(nb.before, (source != recipient) & ~same)

    W, S = data.evidence()
    target = rep.tensor("target", W.device)
    has = (target >= 0)[:, None]
    WB = W[target.clamp_min(0)] * has
    SB = S[..., target.clamp_min(0), :] * has
    zero = torch.zeros_like(b)
    last = data.tensor(np.maximum(rep.last, 0), torch.int64)
    reply = data.tensor(rep.reply)[:, None]
    columns = {
        "O": _mean(data, nb.before, window, b),
        "B": torch.where(WB > 0, SB / WB.clamp_min(1e-12) - b, zero),
        "own": _mean(data, nb.own, (mine >= 1) & (mine <= WINDOW), b),
        "e": torch.nan_to_num(data.x[..., last, :] - b) * reply,
        "lead": _mean(data, nb.after, (later >= 1) & (later <= WINDOW), b),
        "seen": _mean(data, nb.before, window & (replaced >= 0), b),
        "unseen": _mean(data, replaced, window & (replaced >= 0), b),
        "thread": _mean(
            data, nb.before, (elsewhere >= 1) & (elsewhere <= WINDOW), b
        ),
        "unprompted": _mean(data, nb.before, window & unprompted, b),
    }
    for lo, hi in LAG_BINS:
        columns[f"O{lo}-{hi}"] = _mean(
            data, nb.before, (other >= lo) & (other <= hi), b
        )
        columns[f"B{lo}-{hi}"] = _mean(
            data, nb.before, (from_b >= lo) & (from_b <= hi), b
        )
        columns[f"own{lo}-{hi}"] = _mean(
            data, nb.own, (mine >= lo) & (mine <= hi), b
        )
    bins = np.digitize(rep.heard, EVIDENCE_EDGES) - 1
    for k, label in enumerate(EVIDENCE_LABELS):
        mask = data.tensor(bins == k)[:, None]
        columns[f"O|{label}"] = columns["O"] * mask
        columns[f"lead|{label}"] = columns["lead"] * mask
    return Design(data.x - b, columns)


SPECIFICATIONS = {
    "main": ("O", "B", "own", "e"),
    "lead": ("O", "lead", "B", "own", "e"),
    "unseen": ("seen", "unseen", "B", "own", "e"),
    "thread": ("thread", "B", "own", "e"),
    "unprompted": ("unprompted", "B", "own", "e"),
    "evidence": tuple(f"O|{label}" for label in EVIDENCE_LABELS)
    + ("B", "own", "e"),
    "evidence_lead": tuple(
        f"{kind}|{label}"
        for kind in ("O", "lead")
        for label in EVIDENCE_LABELS
    )
    + ("B", "own", "e"),
    "lags": tuple(
        f"{kind}{lo}-{hi}" for kind in ("O", "B", "own") for lo, hi in LAG_BINS
    )
    + ("e",),
}


def statistics(
    data: Data,
    b_persons,
    nb: Neighbors,
    obs_weights,
    setting: Setting = SETTINGS["pair"],
    specifications=SPECIFICATIONS,
) -> dict:
    """每个设定的系数：名称 → {回归量: (...)}。

    ``obs_weights`` 是每条消息的权重 (..., N)，用于重抽样；非观测的
    消息权重须为 0。
    """
    design = regressors(data, b_persons, nb)
    out = {}
    for name, names in specifications.items():
        u = torch.stack([design.columns[c] for c in names], dim=-1)
        beta, *_ = regression(data, design.z, u, obs_weights, setting)
        out[name] = {c: beta[..., i] for i, c in enumerate(names)}
    return out
