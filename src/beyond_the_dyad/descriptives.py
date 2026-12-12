"""语料与经历结构的描述统计（``docs/02-data.zh.md`` 第 1 节的数字）。

输入是 ``Processor().load()`` 的消息表、``exposure.structure`` 的
经历结构表和 ``masking.mask_many`` 的替换计数。长度按空格分隔的
单元计。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CALIBRATION_SIZES = (0, 3, 5, 10, 20)
# 观测时已收到 B 的消息数和 P 两次写给 B 之间其他伙伴的消息数的分组
EVIDENCE_BINS = (0, 1, 3, 6, 11, 31, np.inf)
EVIDENCE_LABELS = ("0", "1–2", "3–5", "6–10", "11–30", "31+")
BETWEEN_BINS = (0, 1, 2, 3, 6, np.inf)
BETWEEN_LABELS = ("0", "1", "2", "3–5", "6+")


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


def corpus(messages: pd.DataFrame) -> dict:
    lengths = token_lengths(messages["messages"])
    per_game = messages.groupby("game_id").size()
    per_player = messages.groupby(["game_id", "speakers"]).size()
    roles = pd.concat(
        [
            messages[["game_id", "speakers"]].set_axis(["g", "p"], axis=1),
            messages[["game_id", "receivers"]].set_axis(["g", "p"], axis=1),
        ]
    ).drop_duplicates()
    largest = per_game.sort_values(ascending=False)
    return {
        "messages": int(len(messages)),
        "games": int(per_game.size),
        "roles": int(len(roles)),
        "senders": int(per_player.size),
        "directed_pairs": int(
            messages.groupby(["game_id", "speakers", "receivers"]).ngroups
        ),
        "messages_per_game": per_game.to_dict(),
        "two_largest_games": {
            "games": largest.index[:2].tolist(),
            "share": float(largest.iloc[:2].sum() / len(messages)),
        },
        "messages_per_sender": _quantiles(per_player.to_numpy())
        | {"min": int(per_player.min())},
        "length_tokens": _quantiles(lengths),
        "at_most_7_tokens": _share(lengths <= 7),
        "at_most_20_tokens": _share(lengths <= 20),
        "messages_per_year": messages.groupby("years").size().to_dict(),
        "messages_per_season": messages.groupby("seasons").size().to_dict(),
    }


def masking(messages: pd.DataFrame, counts: pd.DataFrame, masked) -> dict:
    """各类内容在多少消息里出现、被替换了多少次。"""
    raw = token_lengths(messages["messages"])
    after = token_lengths(masked)
    return {
        "messages_with": {
            c: _share(counts[c].to_numpy() > 0) for c in counts.columns
        },
        "any": _share(counts.to_numpy().sum(1) > 0),
        "replacements": counts.sum().astype(int).to_dict(),
        "length_tokens_raw": _quantiles(raw),
        "length_tokens_masked": _quantiles(after),
    }


def exposure(structure: pd.DataFrame, calibration: int = 10) -> dict:
    """跨伙伴经历的机会结构。

    ``calibration`` 是论文中估计个人基线的条数 K；观测是 P 已发出
    K 条以上、且已从 B 和其他伙伴都收到过消息的产出。
    """
    s = structure
    from_b = s["n_from_recipient"].to_numpy() > 0
    from_others = s["n_from_others"].to_numpy() > 0
    both = from_b & from_others
    any_input = (from_b | from_others).astype(bool)
    has_previous = s["recipient_changed"].notna().to_numpy()
    wrote_to_b = s["others_between"].notna().to_numpy()
    between = s["others_between"].to_numpy(dtype=float, na_value=np.nan)
    observations = both & (s["n_sent_before"].to_numpy() >= calibration)
    sources = s["n_other_sources"].to_numpy() + from_b
    return {
        "first_message_to_recipient": _share(
            s["n_sent_to_recipient_before"].to_numpy() == 0
        ),
        "recipient_changed": _share(
            s["recipient_changed"].fillna(False).to_numpy(dtype=bool),
            has_previous,
        ),
        "at_least_two_sources": _share(sources >= 2),
        "input_from_recipient_and_others": _share(both),
        "latest_input_from_recipient": _share(
            s["latest_input_from_recipient"]
            .fillna(False)
            .to_numpy(dtype=bool),
            any_input,
        ),
        "direct_reply": _share(
            s["direct_reply"].fillna(False).to_numpy(dtype=bool)
        ),
        "others_between_successive_messages": _share(
            np.nan_to_num(between) > 0, wrote_to_b
        )
        | {"quantiles": _quantiles(between[wrote_to_b])},
        "distance_from_recipient": _quantiles(
            s.loc[both, "distance_from_recipient"]
        ),
        "distance_from_others": _quantiles(
            s.loc[both, "distance_from_others"]
        ),
        "observations_by_calibration": {
            k: int((both & (s["n_sent_before"].to_numpy() >= k)).sum())
            for k in CALIBRATION_SIZES
        },
        "calibration": calibration,
        "observations": int(observations.sum()),
        "evidence_from_recipient": binned(
            s.loc[observations, "n_from_recipient"],
            EVIDENCE_BINS,
            EVIDENCE_LABELS,
        ),
        "other_sources": s.loc[observations, "n_other_sources"]
        .value_counts()
        .sort_index()
        .to_dict(),
    }


def binned(values, bins, labels) -> dict:
    counts = pd.cut(
        pd.Series(values, dtype=float), bins=bins, right=False, labels=labels
    ).value_counts()
    return {label: int(counts.get(label, 0)) for label in labels}


def feature_masking_effect(
    raw: tuple[np.ndarray, np.ndarray],
    masked: tuple[np.ndarray, np.ndarray],
    players: pd.Series,
    ids,
) -> pd.DataFrame:
    """遮盖前后 18 项特征的变化。

    ``raw`` 和 ``masked`` 各是 (counts, opportunities)。每项报告
    计数或机会有变化的消息比例、全语料合并比率，以及玩家平均比率
    （各自先合并 c 与 n）在遮盖前后的相关。
    """
    (c0, n0), (c1, n1) = raw, masked
    rows = []
    for j, fid in enumerate(ids):
        changed = (c0[:, j] != c1[:, j]) | (n0[:, j] != n1[:, j])
        by_player = (
            pd.DataFrame(
                {
                    "p": players.to_numpy(),
                    "c0": c0[:, j],
                    "n0": n0[:, j],
                    "c1": c1[:, j],
                    "n1": n1[:, j],
                }
            )
            .groupby("p")[["c0", "n0", "c1", "n1"]]
            .sum()
        )
        usable = (by_player["n0"] > 0) & (by_player["n1"] > 0)
        rate0 = by_player["c0"][usable] / by_player["n0"][usable]
        rate1 = by_player["c1"][usable] / by_player["n1"][usable]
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
                "player_rate_correlation": float(
                    np.corrcoef(rate0, rate1)[0, 1]
                ),
            }
        )
    return pd.DataFrame(rows)


def annotations(messages: pd.DataFrame) -> dict:
    """真诚标注的交叉表；认知模型不使用这些标签。"""
    sender = messages["sender_labels"].map({True: "truth", False: "lie"})
    receiver = (
        messages["receiver_labels"]
        .map({True: "truth", False: "lie"})
        .fillna("missing")
    )
    table = pd.crosstab(sender, receiver)
    return {
        r: {c: int(table.loc[r, c]) for c in table.columns}
        for r in table.index
    }
