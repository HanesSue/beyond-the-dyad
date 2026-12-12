"""风格观测的测量性质：覆盖、分半信度、发信人层面的一致和个体识别。

输入是消息层面的计数、机会、可用标记或向量，以及每条消息的发信人
（局内角色），行按局内顺序排列；不依赖认知模型。分半一律按发信人
自己的可用消息奇偶交替，只用至少有 ``MIN_SENDER_MESSAGES`` 条可用
消息的发信人。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cognitive.observations import (
    MIN_SENDER_MESSAGES,
    split_half_reliability,
)


def form_reliability(counts, opportunities, valid, senders) -> float:
    """一项计数在发信人合并比率 Σc/Σn 上的奇偶分半信度。"""
    valid = np.asarray(valid, dtype=bool)
    return split_half_reliability(
        np.asarray(counts)[valid],
        np.asarray(opportunities)[valid],
        np.asarray(senders)[valid],
    )


def block_coverage(opportunities, valid, senders, size, minimum) -> float:
    """完整的发送块中，可用机会合计达到 ``minimum`` 的比例。

    每名发信人的消息按顺序每 ``size`` 条切成一块，不足一块的尾段
    不计；不可用的消息占位置，但不提供机会。
    """
    frame = pd.DataFrame(
        {
            "p": np.asarray(senders),
            "n": np.where(valid, opportunities, 0),
        }
    )
    frame["block"] = frame.groupby("p").cumcount() // size
    blocks = frame.groupby(["p", "block"])["n"].agg(["size", "sum"])
    blocks = blocks[blocks["size"] == size]
    return float((blocks["sum"] >= minimum).mean())


def sender_agreement(a, b, senders) -> float:
    """两项计数在发信人合并比率上的 Pearson 相关。

    ``a``、``b`` 各为 (counts, opportunities)，不可用的消息机会记为
    0；只用至少 ``MIN_SENDER_MESSAGES`` 条消息、两项都有机会的
    发信人。
    """
    frame = pd.DataFrame(
        {
            "p": np.asarray(senders),
            "ca": a[0],
            "na": a[1],
            "cb": b[0],
            "nb": b[1],
        }
    )
    sums = frame.groupby("p").agg(
        size=("ca", "size"),
        ca=("ca", "sum"),
        na=("na", "sum"),
        cb=("cb", "sum"),
        nb=("nb", "sum"),
    )
    sums = sums[(sums["size"] >= MIN_SENDER_MESSAGES) & (sums["na"] > 0)]
    sums = sums[sums["nb"] > 0]
    return float(
        np.corrcoef(sums["ca"] / sums["na"], sums["cb"] / sums["nb"])[0, 1]
    )


def half_means(vectors, senders) -> tuple[np.ndarray, np.ndarray, list]:
    """每名发信人奇数条与偶数条消息的平均向量，发信人按名称排序。"""
    vectors = np.asarray(vectors, dtype=np.float64)
    senders = pd.Series(np.asarray(senders))
    sizes = senders.map(senders.value_counts())
    keep = (sizes >= MIN_SENDER_MESSAGES).to_numpy()
    kept = senders[keep].reset_index(drop=True)
    half = kept.groupby(kept).cumcount().to_numpy() % 2
    names = sorted(kept.unique())
    codes = pd.Categorical(kept, categories=names).codes
    x = vectors[keep]
    means = []
    for h in (0, 1):
        rows = half == h
        sums = np.zeros((len(names), x.shape[1]))
        np.add.at(sums, codes[rows], x[rows])
        means.append(
            sums / np.bincount(codes[rows], minlength=len(names))[:, None]
        )
    return means[0], means[1], names


def component_reliability(scores, senders) -> np.ndarray:
    """每个得分列在发信人平均上的奇偶分半信度（Spearman–Brown）。"""
    a, b, _ = half_means(scores, senders)
    r = np.array(
        [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])]
    )
    return 2 * r / (1 + r)


def identification(vectors, senders, groups) -> dict:
    """用一半消息的平均向量认出同一发信人另一半消息的比例。

    两半的平均向量减去全部发信人的均值后按余弦找最近邻，两个方向
    各算一次再平均。``within`` 只在同一 ``groups``（局）的发信人中
    找，扣除局层面的话题和局势；``chance`` 是随机猜中的概率。
    """
    a, b, names = half_means(vectors, senders)
    group_of = pd.Series(np.asarray(groups), index=np.asarray(senders))
    group_of = group_of[~group_of.index.duplicated()]
    group = group_of.loc[names].to_numpy()
    centre = (a.mean(0) + b.mean(0)) / 2
    a = a - centre
    b = b - centre
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    similarity = a @ b.T
    same = group[:, None] == group[None, :]
    hits = {}
    for name, sim in (
        ("all", similarity),
        ("within", np.where(same, similarity, -np.inf)),
    ):
        own = np.arange(len(names))
        forward = (sim.argmax(1) == own).mean()
        backward = (sim.argmax(0) == own).mean()
        hits[name] = float((forward + backward) / 2)
    return {
        "senders": len(names),
        "all": hits["all"],
        "all_chance": 1 / len(names),
        "within": hits["within"],
        "within_chance": float((1 / same.sum(1)).mean()),
    }
