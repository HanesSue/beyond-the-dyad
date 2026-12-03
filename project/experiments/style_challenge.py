"""36 组共同对照三元组的评分（``materials/style_challenge_triplets.json``，组员已整批通过）。

每组：A 是锚句，B 改变目标特征，C 改变普通内容并保留目标形式。

- **主比较**（20 组）：每种表示比较 D(A,B) 与 D(A,C)；margin = D(A,B) − D(A,C)，大于 1e-7 记为
  positive，小于 −1e-7 记为 negative，其余为 tie，距离无法计算记为 unscorable。
- **目标坐标诊断**（全部 36 组，只对 18 项特征）：A→B 时目标特征的比率应当下降（F04 否定应当上升），
  A 与 C 之间目标特征应当不变；同时记录 A→B 中非目标特征的变化。目标特征缺失时单独报告，
  不把整体距离上的胜出当成识别了目标。
- **错误分析**：主比较中 A/C 之间非目标特征也变了的组；向量方法判为 negative 的组。

不同表示的距离尺度不同，只在同一表示内部比较；这是开发诊断，不是总体准确率。

    uv sync --extra embed
    uv run python project/experiments/style_challenge.py

输出在 ``project/outputs/style_challenge/``。
"""

from __future__ import annotations

import numpy as np

from _shared import (FEATURE_IDS, cosine_distance, feature_triplet_distances, outcome, output_dir, rates,
                     read_material, require_embed, summarize_outcomes, write_json)
from beyond_the_dyad import embeddings, features

PRIMARY = "candidate_style_content_comparison"
TARGET_TOLERANCE = 1e-12


def target_diagnostic(values: np.ndarray, fid: str) -> dict:
    """values 是 A、B、C 三条文本的 18 维比率。"""
    j = FEATURE_IDS.index(fid)
    a, b, c = values[:, j]
    if np.isnan(a) or np.isnan(b):
        direction = "missing_target"
    else:
        delta = (b - a) * (1 if fid == "F04" else -1)
        direction = ("expected" if delta > TARGET_TOLERANCE else
                     "unchanged" if abs(delta) <= TARGET_TOLERANCE else "opposite")
    stable = None if np.isnan(a) or np.isnan(c) else bool(abs(c - a) <= TARGET_TOLERANCE)
    return {"target_complete": bool(np.isfinite(values[:, j]).all()), "direction": direction,
            "content_target_stable": stable}


def non_target_changes(x: np.ndarray, y: np.ndarray, fid: str) -> dict:
    """两条文本之间，目标以外的特征哪些变了：有效性变化（一边缺失）或比率变化。"""
    changes = {}
    for j, other in enumerate(FEATURE_IDS):
        if other == fid:
            continue
        if np.isnan(x[j]) or np.isnan(y[j]):
            if np.isnan(x[j]) != np.isnan(y[j]):
                changes[other] = {"from": x[j], "to": y[j], "type": "validity_change"}
        elif abs(x[j] - y[j]) > TARGET_TOLERANCE:
            changes[other] = {"from": x[j], "to": y[j], "type": "rate_change"}
    return changes


def main() -> None:
    require_embed()
    out = output_dir("style_challenge")
    triplets = read_material("style_challenge_triplets.json")["triplets"]
    texts = [t["texts"][key] for t in triplets for key in "ABC"]
    counts, opportunities = features.extract_many(texts)
    feature_rates = rates(counts, opportunities).reshape(len(triplets), 3, -1)
    vectors = {name: embeddings.encode(texts, embeddings.load_encoder(name)).reshape(len(triplets), 3, -1)
               for name in sorted(embeddings.ENCODERS)}

    distances, diagnostics = [], []
    for i, t in enumerate(triplets):
        pid, fid, primary = t["probe_id"], t["feature_id"], t["evaluation_role"] == PRIMARY
        r = feature_rates[i]
        style, content, used = feature_triplet_distances(*r)
        rows = {"features": (style, content, used)}
        for name, v in vectors.items():
            rows[name] = (cosine_distance(v[i, 0], v[i, 1]), cosine_distance(v[i, 0], v[i, 2]), None)
        diagnostic = target_diagnostic(r, fid)
        for method, (style, content, used) in rows.items():
            distances.append({"probe_id": pid, "feature_id": fid, "evaluation_role": t["evaluation_role"],
                              "method": method, "style_distance": style, "content_distance": content,
                              "margin": None if style is None or content is None else style - content,
                              "outcome": outcome(style, content) if primary else "diagnostic_only",
                              "target_complete": diagnostic["target_complete"] if method == "features" else None,
                              "common_features": used})
        j = FEATURE_IDS.index(fid)
        diagnostics.append({"probe_id": pid, "feature_id": fid, "evaluation_role": t["evaluation_role"],
                            "texts": t["texts"], **diagnostic,
                            "target": {key: {"count": int(counts[3 * i + k, j]),
                                             "opportunity": int(opportunities[3 * i + k, j])}
                                       for k, key in enumerate("ABC")},
                            "non_target_changes_A_B": non_target_changes(r[0], r[1], fid),
                            "non_target_changes_A_C": non_target_changes(r[0], r[2], fid)})

    methods = ["features", *vectors]
    primary_rows = [r for r in distances if r["evaluation_role"] == PRIMARY]
    summary = {
        "primary_triplets": sum(t["evaluation_role"] == PRIMARY for t in triplets),
        "diagnostic_triplets": sum(t["evaluation_role"] != PRIMARY for t in triplets),
        "primary": {m: summarize_outcomes([r for r in primary_rows if r["method"] == m]) for m in methods},
        "primary_by_feature": {m: {fid: summarize_outcomes([r for r in primary_rows
                                                            if r["method"] == m and r["feature_id"] == fid])
                                   for fid in sorted({r["feature_id"] for r in primary_rows})} for m in methods},
        "feature_target_diagnostics": {
            "total": len(diagnostics),
            "target_missing": [d["probe_id"] for d in diagnostics if not d["target_complete"]],
            **{status: sum(d["direction"] == status for d in diagnostics)
               for status in ("expected", "unchanged", "opposite", "missing_target")},
            "content_target_stable": sum(d["content_target_stable"] is True for d in diagnostics),
            "primary_wins_with_target_missing": [r["probe_id"] for r in primary_rows if r["method"] == "features"
                                                 and r["outcome"] == "positive" and not r["target_complete"]],
        },
    }
    errors = {
        "primary_with_non_target_A_C_changes": [
            {k: d[k] for k in ("probe_id", "feature_id", "texts", "non_target_changes_A_C")}
            for d in diagnostics if d["evaluation_role"] == PRIMARY and d["non_target_changes_A_C"]],
        "encoder_negative_cases": [r for r in primary_rows if r["method"] in vectors and r["outcome"] == "negative"],
    }

    write_json(out / "distances.json", distances)
    write_json(out / "target_diagnostics.json", diagnostics)
    write_json(out / "error_analysis.json", errors)
    write_json(out / "summary.json", summary)
    for method, s in summary["primary"].items():
        print(f"{method:>14}: 主比较 positive {s['positive']}，tie {s['tie']}，negative {s['negative']}，"
              f"unscorable {s['unscorable']}（共 {s['total']} 组）")
    d = summary["feature_target_diagnostics"]
    print(f"特征目标诊断：方向符合 {d['expected']}，不变 {d['unchanged']}，相反 {d['opposite']}，"
          f"目标缺失 {d['missing_target']}（共 {d['total']} 组）")
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
