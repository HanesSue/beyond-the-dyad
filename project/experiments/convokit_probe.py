"""ConvoKit 现成特征的试测（ConvoKit 已退出候选方法）。

用 ConvoKit 官方模块给每条文本打三组二值特征：

- ``politeness_api``（21 维）与 ``politeness_local``（18 维）：礼貌策略是否出现；
- ``coordination_markers``（8 维）：冠词、代词等 8 类功能词是否出现。这只是逐条的标记，不是协调度分数。

然后做三件事：

1. **共同对照**：在 36 组三元组上用各坐标的平均绝对差比较 D(A,B) 与 D(A,C)，评分方式同 ``style_challenge.py``。
2. **同阶段一致性**：在 ``style_reliability.py`` 选出的两局里，对 ≥20 条消息的单元取前 5、10、20 条，
   比较分半之间、与参照单元之间的特征出现率差异。
3. **覆盖与长度**：各坐标的出现率、与消息长度的关联，以及长度、阶段、任务词额外解释的方差。

另用 4 组人造的问答检查 ConvoKit 协调度的计算方式（条件概率减去基线概率）。

    uv sync --extra convokit
    uv run python project/experiments/convokit_probe.py

输出在 ``project/outputs/convokit_probe/``；ConvoKit 的配置文件放在被忽略的 ``.cache/convokit/``，不写入用户目录。
"""

from __future__ import annotations

import os
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from _consistency import (balanced_partitions, correlation, incremental_r2, mean, median, nuisance_design,
                          orthogonal_basis, phase_cells, reference_cell, select_games, spearman, stable_seed)
from _shared import (ROOT, message_ids, outcome, output_dir, read_material, sample_human_messages,
                     summarize_outcomes, word_counts, write_json)
from beyond_the_dyad.diplomacy import Processor

CONFIG_DIR = ROOT / ".cache" / "convokit"
os.environ.setdefault("CONVOKIT_BACKEND", "mem")

METHODS = ("politeness_api", "politeness_local", "coordination_markers")
PRIMARY = "candidate_style_content_comparison"


def new_corpus(utterances):
    """建立内存中的 Corpus；只把 ConvoKit 的配置文件位置改到仓库的 .cache/，不改它的计算。"""
    from convokit.convokitConfig import ConvoKitConfig
    from convokit.model import Corpus

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config = CONFIG_DIR / "config.yml"
    if not config.exists():
        config.write_text("default_backend: mem\ndata_directory: unused\nmodel_directory: unused\n", encoding="utf-8")
    with patch("convokit.model.corpus.ConvoKitConfig", lambda: ConvoKitConfig(str(config))):
        return Corpus(utterances=utterances, backend="mem")


def extract(records: list[dict]) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """records 每项有 id、speaker、conversation、text。返回各方法的 (文本数, 维数) 二值矩阵和坐标名。"""
    import spacy
    from convokit.coordination import Coordination
    from convokit.coordination.coordinationScore import CoordinationWordCategories
    from convokit.model import Speaker, Utterance
    from convokit.politenessStrategies import PolitenessStrategies
    from convokit.text_processing.textParser import TextParser

    speakers = {}
    utterances = [Utterance(id=r["id"], speaker=speakers.setdefault(r["speaker"], Speaker(id=r["speaker"])),
                            conversation_id=r["conversation"], reply_to=None, text=r["text"]) for r in records]
    corpus = new_corpus(utterances)
    print(f"用 spaCy 解析 {len(records)} 条文本…", flush=True)
    TextParser(spacy_nlp=spacy.load("en_core_web_sm", disable=["ner"]), verbosity=2000).transform(corpus)
    for method in ("politeness_api", "politeness_local"):
        PolitenessStrategies(strategy_collection=method, strategy_attribute_name=method,
                             marker_attribute_name=method + "_markers").transform(corpus, markers=True)
    Coordination().fit(corpus)   # 只用它的功能词标注；这些文本之间没有真实的回复关系

    first = corpus.get_utterance(records[0]["id"])
    schema = {m: sorted(first.meta[m]) for m in ("politeness_api", "politeness_local")}
    schema["coordination_markers"] = list(CoordinationWordCategories)
    matrices = {}
    for method, names in schema.items():
        rows = []
        for r in records:
            meta = corpus.get_utterance(r["id"]).meta
            rows.append([int(f in meta["liwc-categories"]) for f in names] if method == "coordination_markers"
                        else [meta[method][f] for f in names])
        matrices[method] = np.array(rows, dtype=np.uint8)
    return matrices, schema


def coordination_check() -> dict:
    """4 组人造问答：回复中冠词出现的条件概率为 1，基线为 1/2，协调度应为 0.5。"""
    from convokit.coordination import Coordination
    from convokit.model import Speaker, Utterance

    a, p = Speaker(id="synthetic-A"), Speaker(id="synthetic-P")
    utterances = []
    for i, text in enumerate(["the bridge", "the bridge", "bridges", "bridges"]):
        utterances += [Utterance(id=f"prompt-{i}", speaker=a, conversation_id=f"prompt-{i}", text=text),
                       Utterance(id=f"reply-{i}", speaker=p, conversation_id=f"prompt-{i}",
                                 reply_to=f"prompt-{i}", text=text)]
    corpus = new_corpus(utterances)
    Coordination(target_thresh=1).fit_transform(corpus)
    score = corpus.get_speaker(p.id).meta["coord"][a.id]["article"]
    return {"expected": 0.5, "convokit_article_coordination": score, "passed": abs(score - 0.5) < 1e-12}


def l1(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def main() -> None:
    out = output_dir("convokit_probe")
    messages = Processor().load()
    ids = message_ids(messages)
    triplets = read_material("style_challenge_triplets.json")["triplets"]
    games = select_games(messages)
    corpus_rows = np.union1d(np.flatnonzero(messages["game_id"].isin(games).to_numpy()), sample_human_messages(messages))

    records = [{"id": f"{t['probe_id']}:{key}", "speaker": "constructed", "conversation": t["probe_id"],
                "text": t["texts"][key]} for t in triplets for key in "ABC"]
    records += [{"id": ids[r], "speaker": f"g{messages['game_id'].iloc[r]}:{messages['speakers'].iloc[r]}",
                 "conversation": ids[r], "text": messages["messages"].iloc[r]} for r in corpus_rows]
    matrices, schema = extract(records)
    np.savez_compressed(out / "features.npz", ids=np.array([r["id"] for r in records]),
                        **{m: x for m, x in matrices.items()})
    position = {r["id"]: i for i, r in enumerate(records)}

    # 1. 共同对照
    challenge = []
    for t in triplets:
        ix = [position[f"{t['probe_id']}:{key}"] for key in "ABC"]
        for method, x in matrices.items():
            a, b, c = x[ix]
            style, content = l1(a, b), l1(a, c)
            challenge.append({"probe_id": t["probe_id"], "feature_id": t["feature_id"], "method": method,
                              "evaluation_role": t["evaluation_role"], "style_distance": style,
                              "content_distance": content, "margin": style - content,
                              "outcome": outcome(style, content) if t["evaluation_role"] == PRIMARY else "diagnostic_only",
                              "changed_A_B": [n for n, u, v in zip(schema[method], a, b) if u != v],
                              "changed_A_C": [n for n, u, v in zip(schema[method], a, c) if u != v]})
    challenge_summary = {m: summarize_outcomes([r for r in challenge if r["method"] == m
                                                and r["evaluation_role"] == PRIMARY]) for m in METHODS}

    # 2. 同阶段一致性（≥20 条消息的单元）
    game_rows = np.flatnonzero(messages["game_id"].isin(games).to_numpy())
    words = word_counts(messages["messages"])
    values = {m: np.zeros((len(messages), x.shape[1])) for m, x in matrices.items()}
    for m, x in matrices.items():
        values[m][corpus_rows] = x[[position[ids[r]] for r in corpus_rows]]
    cells = [c for c in phase_cells(messages, game_rows)]
    by_phase = defaultdict(list)
    for cell in cells:
        by_phase[(cell.game_id, cell.year, cell.season)].append(cell)
    blocks = []
    for cell in cells:
        if len(cell.rows) < 20:
            continue
        for k in (5, 10, 20):
            rows = cell.rows[:k]
            ref = reference_cell(cell, k, by_phase[(cell.game_id, cell.year, cell.season)],
                                 lambda r: float(np.log1p(words[r].mean())))
            ref_rows = ref.rows[:k] if ref else None
            parts = balanced_partitions(k, stable_seed(f"{cell.cell_id}:{k}"))
            block = {"cell_id": cell.cell_id, "game_id": cell.game_id, "k": k, "methods": {}}
            for m, x in values.items():
                prevalence = x[rows].mean(0)
                block["methods"][m] = {
                    "split_L1": mean([l1(x[rows[a]].mean(0), x[rows[b]].mean(0)) for a, b in parts]),
                    "reference_L1": mean([l1(x[rows[a]].mean(0), x[ref_rows[b]].mean(0)) for a, b in parts]) if ref else None,
                    "ordered_L1": l1(x[rows[:k // 2]].mean(0), x[rows[k // 2:]].mean(0)),
                    "active_coordinates": int((prevalence > 0).sum()), "all_zero": bool(not prevalence.any())}
            blocks.append(block)
    reliability = {}
    for m in METHODS:
        reliability[m] = {}
        for k in (5, 10, 20):
            selected = [b for b in blocks if b["k"] == k]

            def macro(key, subset):
                return mean([median([b["methods"][m][key] for b in subset if b["game_id"] == g]) for g in games])

            paired = [b for b in selected if b["methods"][m]["reference_L1"] is not None]
            reliability[m][k] = {"cells": len(selected), "split_L1_equal_game_macro": macro("split_L1", selected),
                                 "ordered_L1_equal_game_macro": macro("ordered_L1", selected),
                                 "paired_split_L1_equal_game_macro": macro("split_L1", paired),
                                 "paired_reference_L1_equal_game_macro": macro("reference_L1", paired),
                                 "all_zero_blocks": sum(b["methods"][m]["all_zero"] for b in selected),
                                 "median_active_coordinates": median([b["methods"][m]["active_coordinates"]
                                                                      for b in selected])}

    # 3. 覆盖与长度
    frame = messages.iloc[game_rows]
    design, groups = nuisance_design(frame)
    without_length = [i for i in range(design.shape[1]) if i not in groups["length"]]
    basis = orthogonal_basis(design[:, without_length])
    log_length = np.log1p(words[game_rows])
    residual_length = log_length - basis @ (basis.T @ log_length)
    coverage = {}
    for m in METHODS:
        x = values[m][game_rows]
        coverage[m] = {"dimension": x.shape[1], "all_zero_messages": int((x.sum(1) == 0).sum()),
                       **incremental_r2(x, design, groups), "coordinates": []}
        for j, name in enumerate(schema[m]):
            y = x[:, j]
            coverage[m]["coordinates"].append({
                "coordinate": name, "hit_messages": int(y.sum()), "prevalence": float(y.mean()),
                "spearman_log_length": spearman(log_length, y),
                "partial_correlation_log_length": correlation(residual_length, y - basis @ (basis.T @ y))})

    write_json(out / "challenge.json", {"summary": challenge_summary, "distances": challenge})
    write_json(out / "reliability.json", {"games": games, "summary": reliability, "blocks": blocks})
    write_json(out / "coverage.json", {"games": games, "methods": coverage})
    write_json(out / "schema.json", schema)
    check = coordination_check()
    write_json(out / "coordination_check.json", check)
    for m in METHODS:
        s = challenge_summary[m]
        print(f"{m:>21}: {len(schema[m])} 维；共同对照 positive {s['positive']}，tie {s['tie']}，"
              f"negative {s['negative']}；分半 L1（k=5/10/20）"
              f"{[round(reliability[m][k]['split_L1_equal_game_macro'] or 0, 3) for k in (5, 10, 20)]}")
    print(f"协调度计算检查：{'通过' if check['passed'] else '未通过'}；结果在 {out}")


if __name__ == "__main__":
    main()
