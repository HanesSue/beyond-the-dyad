"""个人历史的截断（实验 A），以及实验 A、B 共用的本人发送时间线、
逐条二元损失和按局配对比较（docs/03 第 4 节）。

本人发送时间线是玩家在局内的全部发送，不只是目标。M1 对任一发送
集合 H 在坐标 j 的预测为

    h_j(H) = (κ₀ μ_j + Σ_{i∈H} x_ij) / (κ₀ + n_j(H))，

求和与计数只用有效坐标，κ₀ = 5，裁剪到 [10⁻⁶, 1 − 10⁻⁶]。实验 A 在
每个主目标块的块首（P 已发 m 条）按下列历史各算一次，块内 10 条共用
这一预测：full 为第 1 到 m 条，recent 为第 m − 19 到 m 条，earlier 为
第 m − 39 到 m − 20 条，fixed 为第 1 条到 R 结束，gap d 为前 m − d 条。
recent 与 earlier 另按窗口内的相对位置配平：每维只保留两边都有效的
位置。自生成对照从 gap d 的起点出发，把 P 此后 d 条间隔发送和块内
发送换成 Bernoulli(p) 的抽样并依次写回历史，有效掩码保持真实，只
评价目标块。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .mechanisms import EPS, KAPPA0
from .windows import BLOCK, Windows

WINDOW = 20
GAPS = (0, 10, 30)
REPLAY_DRAWS = 64
BOOTSTRAP_DRAWS = 5000
SEED = 20261214
TOLERANCE = 1e-12  # 配对差的绝对值不超过此数记为零
SLACK = 2  # 两窗口写给 A 或同年份的条数之差不超过此数视为构成相同
VERSIONS = ("full", "recent", "earlier", "fixed")


@dataclass(frozen=True)
class Timeline:
    sends: tuple[np.ndarray, ...]  # 每名玩家全部发送的消息行号，局内顺序
    reference_end: np.ndarray  # (玩家,) R 结束时已发条数
    block_player: np.ndarray  # (块,)
    block_sent: np.ndarray  # (块,) 块首之前已发条数 m
    block_targets: np.ndarray  # (块, 10) 块内目标在 targets 中的行，按顺序
    target_block: np.ndarray  # (K,) 主目标所在块，尾段为 −1
    target_sent: np.ndarray  # (K,) 该条之前已发条数


def timeline(messages: pd.DataFrame, win: Windows) -> Timeline:
    """块的编号与 ``evaluation.behavior`` 相同：按 (玩家, 块) 排序。"""
    index = messages["absolute_message_index"].to_numpy()
    sender = messages["speakers"].to_numpy()
    by_game = messages.groupby("game_id", sort=True).indices
    sends = tuple(
        by_game[g][sender[by_game[g]] == owner]
        for g, owner in zip(
            win.players["game_id"], win.players["owner"], strict=True
        )
    )
    t = win.targets
    player, rows = t["player"].to_numpy(), t["row"].to_numpy()
    target_sent = np.empty(len(t), int)
    for p, s in enumerate(sends):
        k = np.flatnonzero(player == p)
        target_sent[k] = np.searchsorted(index[s], index[rows[k]])
    reference_end = np.array(
        [
            np.searchsorted(index[s], index[r[-1]]) + 1
            for s, r in zip(sends, win.reference, strict=True)
        ]
    )
    primary = t["primary"].to_numpy()
    first = t[primary].groupby(["player", "block"])["row"].min()
    block_id = pd.Series(np.arange(len(first)), index=first.index)
    keys = pd.MultiIndex.from_arrays([player[primary], t["block"][primary]])
    target_block = np.full(len(t), -1)
    target_block[primary] = block_id.reindex(keys).to_numpy()
    k = np.flatnonzero(primary)
    block_targets = k[np.lexsort((target_sent[k], target_block[k]))]
    block_targets = block_targets.reshape(-1, BLOCK)
    return Timeline(
        sends,
        reference_end,
        player[block_targets[:, 0]],
        target_sent[block_targets[:, 0]],
        block_targets,
        target_block,
        target_sent,
    )


@dataclass(frozen=True)
class Prefix:
    """本人发送的有效值之和与有效数的前缀，各玩家首尾相接。"""

    total: np.ndarray  # (Σ(发送数 + 1), D)
    count: np.ndarray
    offset: np.ndarray  # (玩家,) 该玩家前缀的起点


def prefix(tl: Timeline, values, valid) -> Prefix:
    x = np.where(valid, values, 0.0)
    v = valid.astype(float)
    zero = np.zeros((1, x.shape[1]))
    total = [np.vstack([zero, np.cumsum(x[s], 0)]) for s in tl.sends]
    count = [np.vstack([zero, np.cumsum(v[s], 0)]) for s in tl.sends]
    sizes = np.array([len(s) + 1 for s in tl.sends])
    return Prefix(
        np.concatenate(total),
        np.concatenate(count),
        np.cumsum(sizes) - sizes,
    )


def shrunk(total, count, mean, kappa=KAPPA0):
    return np.clip((kappa * mean + total) / (kappa + count), EPS, 1 - EPS)


def own(pre: Prefix, player, lo, hi, mean) -> np.ndarray:
    """玩家第 lo + 1 到 hi 条发送上的 M1 预测 (n, D)。"""
    a, b = pre.offset[player] + lo, pre.offset[player] + hi
    return shrunk(
        pre.total[b] - pre.total[a], pre.count[b] - pre.count[a], mean
    )


def evidence(pre: Prefix, player, lo, hi) -> np.ndarray:
    """(n, D) 历史中的有效数。"""
    return (
        pre.count[pre.offset[player] + hi] - pre.count[pre.offset[player] + lo]
    )


def span(tl: Timeline, version: str) -> tuple[np.ndarray, np.ndarray]:
    """各块的历史在本人发送中的范围 [lo, hi)。"""
    m = tl.block_sent
    zero = np.zeros_like(m)
    if version == "full":
        return zero, m
    if version == "recent":
        return m - WINDOW, m
    if version == "earlier":
        return m - 2 * WINDOW, m - WINDOW
    if version == "fixed":
        return zero, tl.reference_end[tl.block_player]
    return zero, m - int(version.removeprefix("gap"))


def window_rows(tl: Timeline, lo) -> np.ndarray:
    """(块, 20) 每块第 lo + 1 到 lo + 20 条发送的消息行号。"""
    return np.stack(
        [
            tl.sends[p][a : a + WINDOW]
            for p, a in zip(tl.block_player, lo, strict=True)
        ]
    )


@dataclass(frozen=True)
class Balanced:
    earlier: np.ndarray  # (块, D) 配平后的预测
    recent: np.ndarray
    pairs: np.ndarray  # (块, D) 两边都有效的位置数
    earlier_valid: np.ndarray  # (块, D) 配平前的有效数
    recent_valid: np.ndarray
    complete: np.ndarray  # (块, D) 20 个位置两边都有效


def balanced(tl: Timeline, values, valid, mean) -> Balanced:
    """``mean`` 为 (块, D)，各块所在折的 μ。"""
    m = tl.block_sent
    early = window_rows(tl, m - 2 * WINDOW)
    late = window_rows(tl, m - WINDOW)
    pair = valid[early] & valid[late]
    x = np.where(valid, values, 0.0)
    pairs = pair.sum(1)
    return Balanced(
        shrunk((x[early] * pair).sum(1), pairs, mean),
        shrunk((x[late] * pair).sum(1), pairs, mean),
        pairs,
        valid[early].sum(1),
        valid[late].sum(1),
        pairs == WINDOW,
    )


def windows_profile(tl: Timeline, messages, win: Windows, words):
    """两个等长窗口的收件人构成、与块首同年份的条数和平均词数。"""
    recipient = messages["receivers"].to_numpy()
    year = messages["years"].to_numpy()
    source = win.players["source"].to_numpy()[tl.block_player]
    start = win.targets["row"].to_numpy()[tl.block_targets[:, 0]]
    m = tl.block_sent
    out = {}
    for name, lo in (("earlier", m - 2 * WINDOW), ("recent", m - WINDOW)):
        rows = window_rows(tl, lo)
        out[f"{name}_to_source"] = (recipient[rows] == source[:, None]).sum(1)
        out[f"{name}_same_year"] = (year[rows] == year[start][:, None]).sum(1)
        out[f"{name}_words"] = words[rows].mean(1)
    frame = pd.DataFrame(out)
    frame["after_reference"] = (
        m - 2 * WINDOW >= tl.reference_end[tl.block_player]
    )
    frame["same_audience"] = (
        np.abs(frame["earlier_to_source"] - frame["recent_to_source"]) <= SLACK
    )
    frame["same_year"] = (
        np.abs(frame["earlier_same_year"] - frame["recent_same_year"]) <= SLACK
    )
    return frame


def self_generated(
    tl: Timeline, pre: Prefix, valid, mean, blocks, gap, draws, seed, device
) -> torch.Tensor:
    """(draws, 块, 10, D) 自生成对照在 ``blocks`` 各块内每条发出之前的
    预测。

    ``valid``、``pre`` 与 ``mean``（len(blocks), D）只含二元坐标。间隔
    与块内的发送都由当前预测的 Bernoulli 抽样代替并写回历史。
    """
    player = tl.block_player[blocks]
    lo = tl.block_sent[blocks] - gap
    steps = np.stack(
        [
            tl.sends[p][a : a + gap + BLOCK]
            for p, a in zip(player, lo, strict=True)
        ]
    )
    f64 = torch.float64
    v = torch.as_tensor(valid[steps], dtype=f64, device=device)
    start = pre.offset[player] + lo
    total = torch.as_tensor(pre.total[start], device=device)
    count = torch.as_tensor(pre.count[start], device=device)
    mu = torch.as_tensor(mean, device=device)
    total = total.expand(draws, *total.shape).clone()
    generator = torch.Generator(device).manual_seed(seed)
    out = []
    for i in range(gap + BLOCK):
        p = ((KAPPA0 * mu + total) / (KAPPA0 + count)).clamp(EPS, 1 - EPS)
        if i >= gap:
            out.append(p)
        u = torch.rand(p.shape, generator=generator, device=device, dtype=f64)
        total = total + (u < p).to(f64) * v[:, i]
        count = count + v[:, i]
    return torch.stack(out, 2)


def message_mean(loss, mask) -> np.ndarray:
    """沿最后一维在 ``mask`` 上平均；没有有效坐标为 NaN。"""
    n = mask.sum(-1)
    total = np.where(mask, loss, 0.0).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / n, np.nan)


def binary_losses(p, y, mask, axes, period) -> dict[str, np.ndarray]:
    """二元坐标上每条消息的 Brier7、Brier6（去掉 ``period`` 列）、
    对数损失，以及逐维的 Brier 分、实际发生和预测概率（无效为 NaN）。"""
    y = np.where(mask, y, 0.0)
    brier = (p - y) ** 2
    nll = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    six = np.arange(p.shape[-1]) != period
    out = {
        "brier7": message_mean(brier, mask),
        "brier6": message_mean(brier[..., six], mask[..., six]),
        "logloss7": message_mean(nll, mask),
    }
    for j, axis in enumerate(axes):
        out[f"brier:{axis}"] = np.where(mask[..., j], brier[..., j], np.nan)
        out[f"rate:{axis}"] = np.where(mask[..., j], y[..., j], np.nan)
        out[f"p:{axis}"] = np.where(mask[..., j], p[..., j], np.nan)
    return out


def scaled_error(p, y, mask, scale) -> np.ndarray:
    """有效坐标上 |p − y| 除以训练尺度的平均（sMAE20）。"""
    return message_mean(np.abs(p - np.where(mask, y, 0.0)) / scale, mask)


def summarize(delta, seed, draws=BOOTSTRAP_DRAWS) -> dict:
    """各局配对差的等权均值、按局重抽的 2.5%／97.5% 分位数、正零负
    局数和逐次去掉一局后均值的范围。"""
    d = np.asarray(delta, float)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        omit = (d.sum() - d) / (len(d) - 1)  # 只有一局时为 NaN
    return {
        "games": len(d),
        "delta": d.mean(),
        "low": np.percentile(boot, 2.5),
        "high": np.percentile(boot, 97.5),
        "positive": int((d > TOLERANCE).sum()),
        "zero": int((np.abs(d) <= TOLERANCE).sum()),
        "negative": int((d < -TOLERANCE).sum()),
        "omit_min": omit.min(),
        "omit_max": omit.max(),
    }


def contrast(left, right, game, player, seed) -> tuple[dict, pd.DataFrame]:
    """配对差 left − right：只用两边都有值的消息，局内按消息平均，再
    各局等权。正值表示右侧损失更小。"""
    ok = np.isfinite(left) & np.isfinite(right)
    frame = pd.DataFrame(
        {"game": game[ok], "loss_left": left[ok], "loss_right": right[ok]}
    )
    by_game = frame.groupby("game").agg(
        messages=("loss_left", "size"),
        loss_left=("loss_left", "mean"),
        loss_right=("loss_right", "mean"),
    )
    by_game["delta"] = by_game["loss_left"] - by_game["loss_right"]
    summary = {
        "messages": int(ok.sum()),
        "players": len(np.unique(player[ok])),
        "loss_left": by_game["loss_left"].mean(),
        "loss_right": by_game["loss_right"].mean(),
        **summarize(by_game["delta"].to_numpy(), seed),
    }
    return summary, by_game.reset_index()
