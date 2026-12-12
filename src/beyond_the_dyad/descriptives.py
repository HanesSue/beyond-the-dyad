"""语料与收发结构的描述统计（``docs/02-data.zh.md`` 第 1 节的数字）。

输入是 ``corpus.Corpus`` 和它的 ``cognitive.replay.Replay``。长度按
空格分隔的单元计；收发结构只对学习者发出的消息（观测）统计。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# 观测时已收到 B 的消息数，和 P 两次写给 B 之间收到其他人的消息数
HEARD_BINS = (0, 1, 3, 6, 15, 40, np.inf)
HEARD_LABELS = ("0", "1–2", "3–5", "6–14", "15–39", "40+")
BETWEEN_BINS = (0, 1, 2, 3, 6, np.inf)
BETWEEN_LABELS = ("0", "1", "2", "3–5", "6+")
_TOKEN = re.compile(r"<([A-Z]+)>")


def token_lengths(texts) -> np.ndarray:
    return np.array([len(str(t).split()) for t in texts])


def _share(mask, denominator=None) -> dict:
    mask = np.asarray(mask, dtype=bool)
    if denominator is None:
        denominator = np.ones(len(mask), dtype=bool)
    denominator = np.asarray(denominator, dtype=bool)
    count, total = int((mask & denominator).sum()), int(denominator.sum())
    return {"count": count, "denominator": total, "share": count / total}


def _quantiles(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


def binned(values, bins, labels) -> dict:
    counts = pd.cut(
        pd.Series(values, dtype=float), bins=bins, right=False, labels=labels
    ).value_counts()
    return {label: int(counts.get(label, 0)) for label in labels}


def corpus(data, rep) -> dict:
    """规模、学习者、消息长度和遮盖标记。"""
    m = data.messages
    persons = data.persons()
    lengths = token_lengths(m["text"])
    observed = rep.observed
    per_learner = pd.Series(rep.sender[observed]).value_counts()
    # 遮盖引入的标记；原文里本来就有的（Enron 邮件中的 HTML 标签）不计
    tokens = pd.Series(
        [
            set(_TOKEN.findall(after)) - set(_TOKEN.findall(before))
            for before, after in zip(m["text"], m["masked"], strict=True)
        ]
    )
    kinds = sorted(set().union(*tokens))
    return {
        "messages": int(len(m)),
        "worlds": int(m["world"].nunique()),
        "persons": int(len(persons)),
        "learners": int(persons["learner"].sum()),
        "clusters": int(persons["cluster"].max()) + 1,
        "directed_pairs": int(
            m.groupby(["world", "sender", "recipient"]).ngroups
        ),
        "observations": int(observed.sum()),
        "inputs": int(len(rep.edge)),
        "periods": int(m.groupby(["world", "period"]).ngroups),
        "first": str(m["period"].min()),
        "last": str(m["period"].max()),
        "messages_per_learner": _quantiles(per_learner.to_numpy())
        | {"min": int(per_learner.min())},
        "length_tokens": _quantiles(lengths[observed]),
        "at_most_7_tokens": _share(lengths <= 7, observed),
        "masked": {
            k: _share(tokens.map(lambda f, k=k: k in f).to_numpy())
            for k in kinds
        },
        "masked_any": _share(tokens.map(bool).to_numpy()),
    }


def others_between(rep) -> np.ndarray:
    """P 上次写给 B 之后收到的其他人的消息数；此前没写过为 NaN。"""
    n = rep.n
    chrono = np.lexsort((np.arange(n), rep.time))
    previous = np.full(n, -1)
    last = {}
    for i in chrono:
        previous[i] = last.get(rep.pair[i], -1)
        last[rep.pair[i]] = i
    out = np.full(n, np.nan)
    has = previous >= 0
    j = previous[has]
    out[has] = (rep.received[has] - rep.received[j]) - (
        rep.heard[has] - rep.heard[j]
    )
    return out


def structure(rep) -> dict:
    """每条观测发出之前的收发结构。"""
    obs = rep.observed
    rows = pd.Series(rep.row_obs).value_counts()
    sources = np.zeros(rep.n, dtype=int)
    sources[rows.index.to_numpy()] = rows.to_numpy()
    from_b = rep.heard > 0
    from_others = rep.received > rep.heard
    # 最近一条输入来自 B：收件箱里最近一条的发信人是收信人
    p = rep.sender
    m = rep.received
    latest = rep.inbox[np.maximum(rep.inbox_start[p] + m - 1, 0)]
    latest_b = (m > 0) & (rep.sender[latest] == rep.recipient)
    target_age = np.where(
        rep.target >= 0, rep.row_age[np.maximum(rep.target, 0)], -1
    )
    other_age = (
        pd.Series(rep.row_age[~rep.row_own])
        .groupby(rep.row_obs[~rep.row_own])
        .min()
    )
    nearest_other = np.full(rep.n, np.nan)
    nearest_other[other_age.index.to_numpy()] = other_age.to_numpy()
    both = obs & from_b & from_others
    between = others_between(rep)
    wrote = obs & np.isfinite(between)
    return {
        "first_message_to_recipient": _share(~rep.written, obs),
        "input_from_recipient": _share(from_b, obs),
        "input_from_others": _share(from_others, obs),
        "input_from_both": _share(both, obs),
        "at_least_two_sources": _share(sources >= 2, obs),
        "sources": _quantiles(sources[obs]),
        "latest_input_from_recipient": _share(latest_b, obs & (m > 0)),
        "direct_reply": _share(rep.reply, obs),
        # 最近一条来自 B 或来自其他人的输入之后又收到的条数 + 1
        "distance_from_recipient": _quantiles(target_age[both] + 1),
        "distance_from_others": _quantiles(nearest_other[both] + 1),
        "heard": binned(rep.heard[obs], HEARD_BINS, HEARD_LABELS),
        "others_between": binned(between[wrote], BETWEEN_BINS, BETWEEN_LABELS)
        | {"quantiles": _quantiles(between[wrote])},
        "stage": np.bincount(rep.stage[obs], minlength=4).tolist(),
        "unprompted_inputs": _share(rep.edge_unprompted),
        "unseen_found": _share(rep.edge_unseen >= 0),
    }


def feature_masking_effect(
    raw: tuple[np.ndarray, np.ndarray],
    masked: tuple[np.ndarray, np.ndarray],
    senders: pd.Series,
    ids,
) -> pd.DataFrame:
    """遮盖前后 18 项特征的变化。

    ``raw`` 和 ``masked`` 各是 (counts, opportunities)。每项报告
    计数或机会有变化的消息比例、全语料合并比率，以及发信人平均比率
    （各自先合并 c 与 n）在遮盖前后的相关。
    """
    (c0, n0), (c1, n1) = raw, masked
    rows = []
    for j, fid in enumerate(ids):
        changed = (c0[:, j] != c1[:, j]) | (n0[:, j] != n1[:, j])
        by_sender = (
            pd.DataFrame(
                {
                    "p": senders.to_numpy(),
                    "c0": c0[:, j],
                    "n0": n0[:, j],
                    "c1": c1[:, j],
                    "n1": n1[:, j],
                }
            )
            .groupby("p")[["c0", "n0", "c1", "n1"]]
            .sum()
        )
        usable = (by_sender["n0"] > 0) & (by_sender["n1"] > 0)
        rate0 = by_sender["c0"][usable] / by_sender["n0"][usable]
        rate1 = by_sender["c1"][usable] / by_sender["n1"][usable]
        rows.append(
            {
                "feature": fid,
                "messages_changed": float(changed.mean()),
                "count_raw": int(c0[:, j].sum()),
                "count_masked": int(c1[:, j].sum()),
                "opportunity_raw": int(n0[:, j].sum()),
                "opportunity_masked": int(n1[:, j].sum()),
                "rate_raw": c0[:, j].sum() / n0[:, j].sum(),
                "rate_masked": c1[:, j].sum() / n1[:, j].sum(),
                "sender_rate_correlation": float(
                    np.corrcoef(rate0, rate1)[0, 1]
                ),
            }
        )
    return pd.DataFrame(rows)
