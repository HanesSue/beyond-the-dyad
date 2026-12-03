"""全语料的测量支持量与同阶段一致性。

1. **支持量**：每个特征在全部消息（以及每一局）里有多少条有机会、多少条命中、合并后的比率；
   一些需要留意的消息（很短、含引号、含国名、含明确的走子指令、同局重复出现的相同原文）。
2. **历史支持**：每条消息发出前，发信人是否已经收到过消息、是否收到过不止一位伙伴的消息。
3. **同阶段一致性**：与 ``style_reliability.py`` 相同的分半方法，在全部 12 局的阶段单元上取前
   5、10、20 条，报告特征比率和向量的分半差异（向量部分需要 ``--extra embed``，否则跳过）。
4. **示例**：第一个“之前收到 ≥20 条、发出 ≥10 条、来自 ≥3 位伙伴”的目标消息，按来源合并的特征。
   只按元数据选择，不看风格结果。

    uv run python project/experiments/corpus_support.py
    uv sync --extra embed && uv run python project/experiments/corpus_support.py   # 包括向量

输出在 ``project/outputs/corpus_support/``。
"""

from __future__ import annotations

import re

import numpy as np

from _consistency import balanced_partitions, finite_mean, mean, median, phase_cells, stable_seed
from _shared import FEATURE_IDS, cosine_distance, message_ids, output_dir, word_counts, write_json, write_jsonl
from beyond_the_dyad import features
from beyond_the_dyad.diplomacy import Processor
from beyond_the_dyad.exposure import Exposure

BLOCK_SIZES = (5, 10, 20)
FLAGS = {
    "short_le_7_words": lambda t: len(t.split()) <= 7,
    "contains_quote_character": lambda t: bool(re.search(r'["“”>]', t)),
    "contains_country_name": lambda t: bool(re.search(r"\b(?:austria|england|france|germany|italy|russia|turkey)\b",
                                                      t, re.I)),
    "contains_explicit_unit_order": lambda t: bool(re.search(r"\b[AF]\s+[A-Z]{3}\s*[-–>]\s*[A-Z]{3}\b", t)),
}


def feature_support(counts: np.ndarray, opportunities: np.ndarray) -> list[dict]:
    c, n, rate = features.pool(counts, opportunities)
    return [{"feature_id": fid, "messages": len(counts), "valid_messages": int((opportunities[:, j] > 0).sum()),
             "hit_messages": int((counts[:, j] > 0).sum()), "total_count": int(c[j]),
             "total_opportunity": int(n[j]), "pooled_rate": rate[j]} for j, fid in enumerate(FEATURE_IDS)]


def load_vectors(messages) -> dict:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        print("没有安装 embed 可选依赖，跳过向量部分（uv sync --extra embed）")
        return {}
    from beyond_the_dyad import embeddings
    return {name: embeddings.encode_messages(messages, name) for name in sorted(embeddings.ENCODERS)}


def main() -> None:
    out = output_dir("corpus_support")
    messages = Processor().load()
    texts = messages["messages"]
    counts, opportunities = features.extract_many(texts)
    vectors = load_vectors(messages)
    exposure = Exposure(messages)
    ids = message_ids(messages)

    # 1. 支持量
    games = sorted(int(g) for g in messages["game_id"].unique())
    game = messages["game_id"].to_numpy()
    repeated = messages.groupby(["game_id", "messages"])["speakers"].transform("size").to_numpy() > 1
    support = {
        "messages": len(messages), "games": len(games),
        "flags": {name: int(sum(map(rule, texts))) for name, rule in FLAGS.items()},
        "messages_with_repeated_text_in_game": int(repeated.sum()),
        "messages_without_words": int((opportunities[:, 0] == 0).sum()),
        "features": feature_support(counts, opportunities),
        "by_game": {g: {"messages": int((game == g).sum()),
                        "median_words": float(np.median(word_counts(texts[game == g]))),
                        "features": feature_support(counts[game == g], opportunities[game == g])} for g in games},
    }

    # 2. 历史支持
    incoming = [exposure.by_partner(t, "incoming") for t in range(len(messages))]
    recipient = messages["receivers"].to_numpy()
    support["history"] = {
        "targets_with_any_prior_incoming": sum(bool(h) for h in incoming),
        "targets_with_incoming_from_other_partners": sum(any(p != recipient[t] for p in h)
                                                         for t, h in enumerate(incoming)),
        "targets_with_incoming_from_recipient_and_others": sum(recipient[t] in h and len(h) > 1
                                                               for t, h in enumerate(incoming)),
        "median_prior_incoming_messages": float(np.median([sum(map(len, h.values())) for h in incoming])),
    }

    # 3. 同阶段一致性
    blocks = []
    for cell in phase_cells(messages):
        for k in BLOCK_SIZES:
            if len(cell.rows) < k:
                continue
            rows = cell.rows[:k]
            parts = balanced_partitions(k, stable_seed(f"{cell.cell_id}:{k}"))
            split = [np.abs(features.pool(counts[rows[a]], opportunities[rows[a]])[2]
                            - features.pool(counts[rows[b]], opportunities[rows[b]])[2]) for a, b in parts]
            c, n, rate = features.pool(counts[rows], opportunities[rows])
            blocks.append({
                "cell_id": cell.cell_id, "game_id": cell.game_id, "k": k, "cell_size": len(cell.rows),
                "counts": c, "opportunities": n, "rates": rate, "split_abs_difference": finite_mean(split),
                "embeddings": {name: mean([cosine_distance(v[rows[a]].mean(0), v[rows[b]].mean(0)) for a, b in parts])
                               for name, v in vectors.items()}})
    consistency = {"blocks_by_k": {k: sum(b["k"] == k for b in blocks) for k in BLOCK_SIZES},
                   "cells_ge_20": len({b["cell_id"] for b in blocks if b["cell_size"] >= 20}), "by_game": {}}
    for g in games:
        consistency["by_game"][g] = {}
        for k in BLOCK_SIZES:
            selected = [b for b in blocks if b["game_id"] == g and b["k"] == k and b["cell_size"] >= 20]
            consistency["by_game"][g][k] = {
                "cells": len(selected),
                "features": [{"feature_id": fid, "valid_blocks": sum(b["opportunities"][j] > 0 for b in selected),
                              "median_split_abs_difference": median([b["split_abs_difference"][j] for b in selected])}
                             for j, fid in enumerate(FEATURE_IDS)],
                "embeddings": {name: median([b["embeddings"][name] for b in selected]) for name in vectors}}

    # 4. 示例
    target = next(t for t in range(len(messages))
                  if len(exposure.history(t, "incoming")) >= 20 and len(exposure.history(t, "outgoing")) >= 10
                  and len(incoming[t]) >= 3)
    example = {"target": ids[target], "sender": messages["speakers"].iloc[target],
               "recipient": messages["receivers"].iloc[target], "views": {}}
    for view in ("incoming", "outgoing"):
        example["views"][view] = {}
        for partner, rows in exposure.by_partner(target, view).items():
            c, n, rate = features.pool(counts[rows], opportunities[rows])
            example["views"][view][partner] = {"messages": len(rows), "last_five": [ids[i] for i in rows[-5:]],
                                               "features": {fid: {"count": c[j], "opportunity": n[j], "rate": rate[j]}
                                                            for j, fid in enumerate(FEATURE_IDS)}}

    write_json(out / "support.json", support)
    write_jsonl(out / "consistency_blocks.jsonl", blocks)
    write_json(out / "consistency_summary.json", consistency)
    write_json(out / "worked_example.json", example)
    h = support["history"]
    print(f"{support['messages']} 条消息；发出前已收到过消息的 {h['targets_with_any_prior_incoming']} 条，"
          f"收到过收信人以外伙伴消息的 {h['targets_with_incoming_from_other_partners']} 条")
    print(f"同阶段一致性：{consistency['blocks_by_k']} 个块，≥20 条消息的单元 {consistency['cells_ge_20']} 个")
    print(f"示例目标：{example['target']}；结果在 {out}")


if __name__ == "__main__":
    main()
