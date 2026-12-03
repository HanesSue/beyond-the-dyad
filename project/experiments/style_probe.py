"""三种风格表示在开发三元组和 60 条真实消息上的初步比较。

- **开发三元组**（``materials/style_probe_triplets.json``，16 组）：A 是锚句，B 只改风格，C 只改内容。
  对每种表示比较 D(A,B) 与 D(A,C)，风格改动应当拉开更远的距离。
- **真实消息**（每局 5 条，按长度分层抽样，共 60 条）：各特征的覆盖情况，以及两种向量下的最近邻。

表示：18 项可解释特征（三条文本共同有效的特征上，按组等权的平均绝对差）、CISR 与 StyleDistance
（余弦距离）。不同表示的距离尺度不同，只在同一表示内部比较。这是开发诊断，不是独立的准确率。

    uv sync --extra embed
    uv run python project/experiments/style_probe.py

输出在 ``project/outputs/style_probe/``。
"""

from __future__ import annotations

import numpy as np

from _shared import (FEATURE_IDS, cosine_distance, feature_triplet_distances, message_ids, outcome,
                     output_dir, rates, read_material, require_embed, sample_human_messages,
                     summarize_outcomes, write_csv, write_json)
from beyond_the_dyad import embeddings, features
from beyond_the_dyad.diplomacy import Processor


def main() -> None:
    require_embed()
    out = output_dir("style_probe")
    messages = Processor().load()
    triplets = read_material("style_probe_triplets.json")["triplets"]
    human_rows = sample_human_messages(messages)
    human = messages.iloc[human_rows]
    ids = message_ids(messages)
    human_ids = [ids[r] for r in human_rows]

    constructed = [t["texts"][key] for t in triplets for key in "ABC"]
    texts = constructed + human["messages"].tolist()
    counts, opportunities = features.extract_many(texts)
    feature_rates = rates(counts, opportunities)
    vectors = {name: embeddings.encode(texts, embeddings.load_encoder(name)) for name in sorted(embeddings.ENCODERS)}

    # 1. 三元组：风格改动与内容改动的距离
    comparison = []
    for i, t in enumerate(triplets):
        a, b, c = 3 * i, 3 * i + 1, 3 * i + 2
        distances = {"features": feature_triplet_distances(feature_rates[a], feature_rates[b], feature_rates[c])[:2]}
        for name, v in vectors.items():
            distances[name] = (cosine_distance(v[a], v[b]), cosine_distance(v[a], v[c]))
        for method, (style, content) in distances.items():
            comparison.append({"probe_id": t["probe_id"], "family": t["family"], "target": t["target"],
                               "method": method, "style_distance": style, "content_distance": content,
                               "margin": None if style is None or content is None else style - content,
                               "outcome": outcome(style, content)})
    methods = ["features", *vectors]
    summary = {"triplets": len(triplets), "human_messages": len(human_rows),
               "comparison": {m: summarize_outcomes([r for r in comparison if r["method"] == m]) for m in methods}}

    # 2. 真实消息：特征覆盖
    hc, hn = counts[len(constructed):], opportunities[len(constructed):]
    coverage = [{"feature_id": fid, "valid_messages": int((hn[:, j] > 0).sum()),
                 "messages_with_hit": int((hc[:, j] > 0).sum()),
                 "total_count": int(hc[:, j].sum()), "total_opportunity": int(hn[:, j].sum())}
                for j, fid in enumerate(FEATURE_IDS)]

    # 3. 真实消息：每条消息在两种向量下最相近的两条
    neighbors = []
    for name, v in vectors.items():
        hv = v[len(constructed):]
        similarity = hv @ hv.T
        np.fill_diagonal(similarity, -np.inf)
        for i, query in enumerate(human_ids):
            for rank, j in enumerate(np.argsort(-similarity[i])[:2], 1):
                neighbors.append({"method": name, "query_id": query, "rank": rank, "neighbor_id": human_ids[j],
                                  "cosine_similarity": float(similarity[i, j]),
                                  "same_game": human["game_id"].iloc[i] == human["game_id"].iloc[j],
                                  "query_text": human["messages"].iloc[i],
                                  "neighbor_text": human["messages"].iloc[j]})

    write_csv(out / "comparison.csv", comparison)
    write_csv(out / "human_feature_coverage.csv", coverage)
    write_csv(out / "human_nearest_neighbors.csv", neighbors)
    write_csv(out / "human_sample.csv", [{"message_id": i, "text": t} for i, t in zip(human_ids, human["messages"])])
    write_json(out / "summary.json", summary)
    for method, s in summary["comparison"].items():
        print(f"{method:>14}: 风格距离更大 {s['positive']}，持平 {s['tie']}，更小 {s['negative']}，"
              f"无法计算 {s['unscorable']}（共 {s['total']} 组）")
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
