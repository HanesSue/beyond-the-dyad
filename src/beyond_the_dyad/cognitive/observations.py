"""把消息变成学习模型的观测：标准化的风格 x 和观测噪声 r。

两种来源共用同一个接口 ``Observations``，认知模型只读 x 和 r：

- ``from_features``（论文的主测量）：遮盖后的 18 项特征。稀有或
  不稳定的特征先并入预先指定的配对特征；比率 p = c/n 扣除阶段和长度
  的期望 μ(phase, len) 后除以尺度 s；r 由 c/n 的二项抽样和发信人
  内部的变异算出（论文式 2），机会越少噪声越大；
- ``from_embedding``：某个编码器向量的前 K 个主成分，同样扣除阶段
  和长度并标准化；r 是各坐标在发信人内部的方差，对所有消息相同。

没有机会（n = 0）的特征记为缺失：x 和 r 都是 NaN，学习时不提供
证据，评分时不计入。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import descriptives, features, masking
from ..embeddings import fit_pca

# 论文 3.3 节的合并规则：命中率低于 2% 或玩家平均的分半信度低于
# 0.5 的特征，并入按构念指定的配对特征（计数和机会分别相加）；合并
# 后仍不合格的剔除。
MERGE_PAIRS = {
    "F06": "F05",  # 强调并入缓和：认识立场标记
    "F07": "F08",  # 间接请求并入礼貌
    "F10": "F08",  # 句首话语标记并入礼貌与互动标记
    "F11": "F09",  # 笑声并入表情：情感标记
    "F15": "F14",  # 省略号并入感叹号：表情性标点
    "F17": "F16",  # 小写 i 并入小写句首：小写书写
}
MIN_HIT_RATE = 0.02
MIN_RELIABILITY = 0.5
LENGTH_BINS = (0, 4, 8, 15, 31, 61, np.inf)
LAST_YEAR = 1908  # 之后的年份消息很少，与 1908 合并


@dataclass
class Observations:
    names: tuple[str, ...]
    x: np.ndarray  # (n, K)，缺失为 NaN
    r: np.ndarray  # (n, K)，缺失为 NaN
    source: str
    details: dict = field(default_factory=dict)


def context_design(messages: pd.DataFrame, lengths) -> np.ndarray:
    """阶段（年份 × 季节）和长度分箱的加性虚拟变量，含截距。"""
    phase = (
        messages["years"].clip(upper=LAST_YEAR).astype(str)
        + messages["seasons"]
    )
    length = pd.cut(lengths, LENGTH_BINS, right=False).astype(str)
    dummies = pd.get_dummies(
        pd.DataFrame({"phase": phase, "length": length}),
        drop_first=True,
        dtype=float,
    )
    return np.column_stack([np.ones(len(messages)), dummies.to_numpy()])


def _weighted_fit(design, y, weights):
    """按权重的最小二乘，返回全部行的拟合值；y 缺失的行不参与。"""
    ok = np.isfinite(y) & (weights > 0)
    w = np.sqrt(weights[ok])
    beta, *_ = np.linalg.lstsq(design[ok] * w[:, None], y[ok] * w, rcond=None)
    return design @ beta


def split_half_reliability(counts, opportunities, players) -> float:
    """玩家平均比率的奇偶分半信度，经 Spearman–Brown 校正。"""
    frame = pd.DataFrame(
        {"p": np.asarray(players), "c": counts, "n": opportunities}
    )
    frame["half"] = frame.groupby("p").cumcount() % 2
    sums = frame.groupby(["p", "half"])[["c", "n"]].sum().unstack("half")
    usable = (sums[("n", 0)] > 0) & (sums[("n", 1)] > 0)
    a = sums[("c", 0)][usable] / sums[("n", 0)][usable]
    b = sums[("c", 1)][usable] / sums[("n", 1)][usable]
    r = a.corr(b)
    return 2 * r / (1 + r)


def screen(counts, opportunities, ids, players) -> dict:
    """每项特征的命中率和分半信度。"""
    out = {}
    for j, fid in enumerate(ids):
        c, n = counts[:, j], opportunities[:, j]
        out[fid] = {
            "hit_rate": float((c[n > 0] > 0).mean()),
            "reliability": split_half_reliability(c, n, players),
        }
    return out


def _passes(stats: dict) -> bool:
    return (
        stats["hit_rate"] >= MIN_HIT_RATE
        and stats["reliability"] >= MIN_RELIABILITY
    )


def merge(counts, opportunities, ids, players, pairs=MERGE_PAIRS):
    """按论文规则合并或剔除特征。

    返回 (counts, opportunities, 名称, 记录)。合并后的名称是成员 ID
    用 ``+`` 连接，例如 ``F08+F07``。
    """
    ids = list(ids)
    initial = screen(counts, opportunities, ids, players)
    groups = {fid: [fid] for fid in ids}
    for fid in ids:
        if fid in pairs and not _passes(initial[fid]):
            groups[pairs[fid]] += groups.pop(fid)
    columns, names = [], []
    for members in groups.values():
        cols = [ids.index(m) for m in members]
        columns.append(cols)
        names.append("+".join(members))
    c = np.column_stack([counts[:, cols].sum(1) for cols in columns])
    n = np.column_stack([opportunities[:, cols].sum(1) for cols in columns])
    merged = screen(c, n, names, players)
    keep = [j for j, name in enumerate(names) if _passes(merged[name])]
    record = {
        "screen": initial,
        "merged": merged,
        "kept": [names[j] for j in keep],
        "dropped": [names[j] for j in range(len(names)) if j not in keep],
    }
    return c[:, keep], n[:, keep], [names[j] for j in keep], record


def from_counts(
    messages: pd.DataFrame,
    counts: np.ndarray,
    opportunities: np.ndarray,
    names,
    lengths,
    source: str,
) -> Observations:
    """计数与机会 → 论文式 1、式 2 的 x 和 r。"""
    c = np.asarray(counts, dtype=float)
    n = np.asarray(opportunities, dtype=float)
    p = np.divide(c, n, out=np.full(c.shape, np.nan), where=n > 0)
    design = context_design(messages, lengths)
    players = (
        messages["game_id"].astype(str) + messages["speakers"]
    ).to_numpy()
    x = np.full(c.shape, np.nan)
    r = np.full(c.shape, np.nan)
    details = {}
    for k, name in enumerate(names):
        has = n[:, k] > 0
        nk = n[has, k]
        mu = _weighted_fit(design, p[:, k], n[:, k])[has]
        e = p[has, k] - mu
        s = float(np.std(e))
        # 发信人内部：残差围绕发信人均值（按机会加权）波动；每条消息的
        # 二项方差用发信人自己的比率，否则人与人的差别会算进二项部分
        groups = pd.Series(nk).groupby(players[has])
        sender_mean = (
            pd.Series(e * nk).groupby(players[has]).transform("sum")
            / groups.transform("sum")
        ).to_numpy()
        pi = np.clip(mu + sender_mean, 1e-3, 1 - 1e-3)
        bernoulli = pi * (1 - pi)
        within = (e - sender_mean) ** 2 - bernoulli / nk
        sigma_w = max(float(within.sum() / (1 - 1 / nk).sum()), 1e-6)
        # 式 2 中的 π̄(1 − π̄)：发信人内部伯努利方差的平均
        pq = float(bernoulli.mean())
        r[has, k] = (sigma_w * (1 - 1 / nk) + pq / nk) / s**2
        x[has, k] = e / s
        details[name] = {
            "scale": s,
            "sigma_w2": sigma_w,
            "bernoulli": pq,
            "messages_observed": int(has.sum()),
            "median_r": float(np.median(r[has, k])),
        }
    return Observations(tuple(names), x, r, source, {"features": details})


def from_features(
    messages: pd.DataFrame,
    ids=features.FEATURE_IDS,
    masked: bool = True,
    apply_merge: bool = True,
) -> Observations:
    texts = messages["messages"].tolist()
    if masked:
        texts = masking.mask_many(texts)[0]
    counts, opportunities = features.extract_many(texts, ids)
    players = (
        messages["game_id"].astype(str) + messages["speakers"]
    ).to_numpy()
    record = {}
    names = list(ids)
    if apply_merge:
        counts, opportunities, names, record = merge(
            counts, opportunities, ids, players
        )
    lengths = descriptives.token_lengths(texts)
    obs = from_counts(
        messages,
        counts,
        opportunities,
        names,
        lengths,
        "features/" + ("masked" if masked else "raw"),
    )
    obs.details["merge"] = record
    return obs


def from_embedding(
    messages: pd.DataFrame,
    vectors: np.ndarray,
    n_components: int,
    lengths,
    source: str,
) -> Observations:
    """前 K 个主成分，扣除阶段和长度后标准化；r 是发信人内部方差。"""
    scores = fit_pca(vectors, n_components=n_components).transform(vectors)
    design = context_design(messages, lengths)
    players = (
        messages["game_id"].astype(str) + messages["speakers"]
    ).to_numpy()
    ones = np.ones(len(messages))
    x = np.empty_like(scores)
    r = np.empty_like(scores)
    for k in range(n_components):
        e = scores[:, k] - _weighted_fit(design, scores[:, k], ones)
        e /= e.std()
        within = e - pd.Series(e).groupby(players).transform("mean")
        x[:, k] = e
        r[:, k] = float(np.mean(within**2))
    names = tuple(f"PC{k + 1}" for k in range(n_components))
    return Observations(
        names, x, r, source, {"within_sender_variance": r[0].tolist()}
    )
