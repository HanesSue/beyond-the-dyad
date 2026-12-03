"""真实消息的多消息测量一致性。

默认在两局里做（至少有 10 个 ≥20 条消息的阶段单元的局中，消息长度中位数最短和最长的两局，
只按元数据选择；也可用 ``--games`` 指定）：

1. **阶段单元**：同一局、同一发信人、同一收信人、同一年份季节的消息。
2. **测量块**：每个单元取前 k 条（k = 1、5、10、20）。18 项特征合并计数和机会得到比率；
   两种向量取消息向量的等权平均。
3. **分半**：把块随机分成两半（最多 30 种平衡分法），特征比较每个比率的绝对差，向量比较余弦距离。
   向量另算减去样本均值后的版本，作为几何上的敏感性检查。
4. **参照**：同一局同一季节、另一位发信人、前 k 条平均长度最接近的单元。本块的一半与参照块的一半比较；
   参照距离减分半距离（discrimination gain）大于 0，说明同一单元内部比不同发信人之间更接近。
5. **先后两半**：前一半与后一半的差异单独报告，不能直接当作测量误差或学习。
6. **干扰变量**：样本内用发信人、收信人、阶段、长度和任务词代理做线性分解，报告长度、阶段、
   任务词各自额外解释的方差。这是描述性的关联，不是因果效应，也不是要把它们回归掉。

嵌套的块和重复的分半彼此相关，不是独立观测；结果按局分别报告，再对局取等权平均。

    uv sync --extra embed
    uv run python project/experiments/style_reliability.py
    uv run python project/experiments/style_reliability.py --games 1 2 3

输出在 ``project/outputs/style_reliability/``，包括总览图 ``overview.png``。
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from _consistency import (Cell, balanced_partitions, correlation, finite_mean, incremental_r2, mean, median,
                          nuisance_design, orthogonal_basis, phase_cells, reference_cell, select_games, spearman,
                          stable_seed)
from _shared import (FEATURE_IDS, cosine_distance, message_ids, output_dir, rates, require_embed, word_counts,
                     write_json, write_jsonl)
from beyond_the_dyad import embeddings, features
from beyond_the_dyad.diplomacy import Processor

BLOCK_SIZES = (1, 5, 10, 20)
COHORTS = (5, 10, 20)
METHODS = ("cisr", "styledistance")
EMBEDDING_METRICS = ("split_distance_raw", "split_distance_centered", "reference_distance_raw",
                     "reference_distance_centered", "discrimination_gain_raw", "discrimination_gain_centered",
                     "ordered_distance_raw", "ordered_distance_centered", "resultant_norm")


class Measurements:
    """全语料的特征计数和向量，按消息表行号取用。"""

    def __init__(self, messages, rows):
        self.counts, self.opportunities = features.extract_many(messages["messages"])
        self.vectors = {m: embeddings.encode_messages(messages, m) for m in METHODS}
        self.centers = {m: v[rows].mean(axis=0) for m, v in self.vectors.items()}
        self.words = word_counts(messages["messages"])
        self.amindex = messages["absolute_message_index"].to_numpy()
        self.ids = message_ids(messages)

    def rate(self, rows):
        return features.pool(self.counts[rows], self.opportunities[rows])[2]

    def log_mean_words(self, rows):
        return float(np.log1p(self.words[rows].mean()))


def measure_block(cell: Cell, k: int, reference: Cell | None, data: Measurements) -> dict:
    rows = cell.rows[:k]
    ref_rows = reference.rows[:k] if reference else None
    parts = balanced_partitions(k, stable_seed(f"{cell.cell_id}:{k}"))
    c, n, r = features.pool(data.counts[rows], data.opportunities[rows])
    split = [np.abs(data.rate(rows[a]) - data.rate(rows[b])) for a, b in parts]
    cross = [np.abs(data.rate(rows[a]) - data.rate(ref_rows[b])) for a, b in parts] if reference else []
    half = k // 2
    block = {
        "block_id": f"{cell.cell_id}:k{k}", "cell_id": cell.cell_id, "cell_size": len(cell.rows),
        "game_id": cell.game_id, "sender": cell.sender, "recipient": cell.recipient,
        "year": cell.year, "season": cell.season, "k": k, "message_ids": [data.ids[i] for i in rows],
        "available_after_amindex": data.amindex[rows[-1]], "mean_words": float(data.words[rows].mean()),
        "n_partitions": len(parts), "reference_cell_id": reference.cell_id if reference else None,
        "reference_log_words_gap": (abs(data.log_mean_words(ref_rows) - data.log_mean_words(rows))
                                    if reference else None),
        "features": {
            "counts": c, "opportunities": n, "rates": r,
            "split_abs_difference": finite_mean(split) if split else np.full(18, np.nan),
            "joint_split_valid_fraction": np.isfinite(split).mean(axis=0) if split else np.full(18, np.nan),
            "reference_abs_difference": finite_mean(cross) if cross else np.full(18, np.nan),
            "ordered_abs_difference": (np.abs(data.rate(rows[:half]) - data.rate(rows[half:])) if k > 1
                                       else np.full(18, np.nan)),
        },
        "embeddings": {},
    }
    for m in METHODS:
        v, center = data.vectors[m], data.centers[m]
        result = {}
        for suffix, ctr in (("raw", None), ("centered", center)):
            within = mean([cosine_distance(v[rows[a]].mean(0), v[rows[b]].mean(0), ctr) for a, b in parts])
            between = (mean([cosine_distance(v[rows[a]].mean(0), v[ref_rows[b]].mean(0), ctr) for a, b in parts])
                       if reference else None)
            result[f"split_distance_{suffix}"] = within
            result[f"reference_distance_{suffix}"] = between
            result[f"discrimination_gain_{suffix}"] = (between - within if between is not None and within is not None
                                                      else None)
            result[f"ordered_distance_{suffix}"] = (cosine_distance(v[rows[:half]].mean(0), v[rows[half:]].mean(0), ctr)
                                                   if k > 1 else None)
        result["resultant_norm"] = float(np.linalg.norm(v[rows].mean(axis=0)))
        block["embeddings"][m] = result
    return block


def summarize(blocks: list[dict], games: list[int]) -> dict:
    out = {"cells": len(blocks), "by_game": {g: sum(b["game_id"] == g for b in blocks) for g in games},
           "features": [], "embeddings": {}}
    for j, fid in enumerate(FEATURE_IDS):
        valid = [b for b in blocks if b["features"]["opportunities"][j] > 0]
        split = [b["features"]["split_abs_difference"][j] for b in blocks
                 if np.isfinite(b["features"]["split_abs_difference"][j])]
        out["features"].append({
            "feature_id": fid, "valid_blocks": len(valid),
            "blocks_with_hit": sum(b["features"]["counts"][j] > 0 for b in valid),
            "median_opportunity": median([b["features"]["opportunities"][j] for b in blocks]),
            "split_usable_blocks": len(split), "median_split_abs_difference": median(split),
            "median_joint_split_valid_fraction": median([b["features"]["joint_split_valid_fraction"][j]
                                                         for b in blocks]),
            "rate_std_across_valid_blocks": (float(np.std([b["features"]["rates"][j] for b in valid]))
                                             if valid else None)})
    for m in METHODS:
        def by_game(selected):
            return {g: {key: median([b["embeddings"][m][key] for b in selected if b["game_id"] == g])
                        for key in EMBEDDING_METRICS} for g in games}

        def macro(per_game):
            return {key: mean([per_game[g][key] for g in games]) for key in EMBEDDING_METRICS}

        paired = [b for b in blocks if b["reference_cell_id"] is not None]
        all_games, paired_games = by_game(blocks), by_game(paired)
        out["embeddings"][m] = {"by_game_medians": all_games, "equal_game_macro": macro(all_games),
                                "reference_blocks": len(paired),
                                "median_reference_log_words_gap": median([b["reference_log_words_gap"] for b in paired]),
                                "paired_by_game_medians": paired_games, "paired_equal_game_macro": macro(paired_games)}
    return out


def nuisance(frame, rows, data: Measurements) -> dict:
    design, groups = nuisance_design(frame)
    result = {"design_columns": design.shape[1], "embeddings": {}, "features": []}
    for m in METHODS:
        result["embeddings"][m] = incremental_r2(data.vectors[m][rows], design, groups)
    feature_rates = rates(data.counts[rows], data.opportunities[rows])
    log_length = np.log1p(data.words[rows])
    without_length = [i for i in range(design.shape[1]) if i not in groups["length"]]
    for j, fid in enumerate(FEATURE_IDS):
        valid = np.isfinite(feature_rates[:, j])
        y = feature_rates[valid, j]
        if len(y) < 3:
            result["features"].append({"feature_id": fid, "valid_messages": len(y), "estimable": False})
            continue
        basis = orthogonal_basis(design[valid][:, without_length])
        residual_y = y - basis @ (basis.T @ y)
        residual_length = log_length[valid] - basis @ (basis.T @ log_length[valid])
        result["features"].append({
            "feature_id": fid, "valid_messages": int(valid.sum()),
            "messages_with_hit": int((data.counts[rows][valid, j] > 0).sum()), "rate_std": float(np.std(y)),
            "spearman_log_length": spearman(log_length[valid], y),
            "partial_correlation_log_length": correlation(residual_length, residual_y)})
    return result


def length_strata(frame, rows, data: Measurements, games) -> list[dict]:
    strata = []
    for g in games:
        for band, low, high in (("short", 0, 7), ("medium", 8, 20), ("long", 21, np.inf)):
            selected = rows[(frame["game_id"].to_numpy() == g) & (data.words[rows] >= low) & (data.words[rows] <= high)]
            strata.append({"game_id": g, "length_band": band, "messages": len(selected),
                           "valid_messages": (data.opportunities[selected] > 0).sum(axis=0),
                           "hit_messages": (data.counts[selected] > 0).sum(axis=0)})
    return strata


def plot(summary: dict, nuisance_result: dict, n_messages: int, games: list[int], path) -> None:
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    colors = {"cisr": "#257de0", "styledistance": "#f47230"}
    cohort = summary["matched_cohorts"].get("cells_ge_20", {})
    if not cohort:
        print("没有 ≥20 条消息的单元，跳过作图")
        return
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c2c2c2", "xtick.color": ink2, "ytick.color": ink2,
                         "axes.labelcolor": ink2, "text.color": ink})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ks = [k for k in BLOCK_SIZES if str(k) in cohort or k in cohort]
    get = lambda k: cohort[k] if k in cohort else cohort[str(k)]  # noqa: E731

    ax = axes[0, 0]
    for fid, label, marker in (("F07", "F07 request candidates", "o"), ("F12", "F12 contraction choices", "s"),
                               ("F17", "F17 first-person I", "D")):
        y = [100 * next(f for f in get(k)["features"] if f["feature_id"] == fid)["valid_blocks"] / get(k)["cells"]
             for k in ks]
        ax.plot(ks, y, marker=marker, color=ink2, linewidth=1.6, markersize=5, label=label)
    ax.set(title="A  Blocks with an opportunity (cells with ≥20 messages)", xlabel="Messages per block",
           ylabel="% of blocks", xticks=ks, ylim=(0, 105))
    ax.legend(frameon=False, loc="center right")

    ax = axes[0, 1]
    split_ks = [k for k in ks if k > 1]
    for m, color in colors.items():
        y = [get(k)["embeddings"][m]["equal_game_macro"]["split_distance_centered"] for k in split_ks]
        ax.plot(split_ks, y, marker="o", color=color, linewidth=2, label=m)
    ax.set(title="B  Split-half distance shrinks with more messages", xlabel="Messages per block",
           ylabel="Centered cosine distance", xticks=split_ks)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    x = np.arange(len(colors))
    within = [get(ks[-1])["embeddings"][m]["paired_equal_game_macro"]["split_distance_centered"] for m in colors]
    between = [get(ks[-1])["embeddings"][m]["paired_equal_game_macro"]["reference_distance_centered"] for m in colors]
    ax.bar(x - 0.18, within, 0.34, color=list(colors.values()))
    ax.bar(x + 0.18, between, 0.34, color="#9c9c9c")
    for xi, (w, b) in enumerate(zip(within, between)):
        ax.annotate("same-cell\nhalves", (xi - 0.18, w), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=ink2)
        ax.annotate("different-sender\nreference", (xi + 0.18, b), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=ink2)
    ax.set(title=f"C  Same cell vs. matched reference (k={ks[-1]})", ylabel="Centered cosine distance",
           xticks=x, xticklabels=list(colors), ylim=(0, max(between + within) * 1.25))

    ax = axes[1, 1]
    labels = ("length", "phase", "content")
    x = np.arange(len(labels))
    for i, (m, color) in enumerate(colors.items()):
        y = [100 * (nuisance_result["embeddings"][m][f"incremental_{name}_R2"] or 0) for name in labels]
        ax.bar(x + (i - 0.5) * 0.34, y, 0.34, color=color, label=m)
    ax.set(title="D  Extra variance explained by observed covariates", ylabel="Incremental in-sample R² (%)",
           xticks=x, xticklabels=["Length", "Phase", "Task-word proxies"])
    ax.legend(frameon=False)

    for ax in axes.flat:
        ax.grid(axis="y", color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Multi-message measurement consistency: games {', '.join(map(str, games))}, "
                 f"{n_messages:,} messages", fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.01, "Descriptive diagnostics. Distances are comparable only within one representation; "
                         "centering is a sensitivity check. Nested blocks and repeated splits are dependent.",
             fontsize=8, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="真实消息的多消息测量一致性")
    parser.add_argument("--games", type=int, nargs="+", help="指定局号；默认按元数据规则选两局")
    args = parser.parse_args()
    require_embed()
    out = output_dir("style_reliability")
    messages = Processor().load()
    games = sorted(args.games) if args.games else select_games(messages)
    rows = np.flatnonzero(messages["game_id"].isin(games).to_numpy())
    frame = messages.iloc[rows]
    data = Measurements(messages, rows)

    cells = phase_cells(messages, rows)
    by_phase = defaultdict(list)
    for cell in cells:
        by_phase[(cell.game_id, cell.year, cell.season)].append(cell)
    blocks = []
    for cell in cells:
        for k in BLOCK_SIZES:
            if len(cell.rows) >= k:
                reference = reference_cell(cell, k, by_phase[(cell.game_id, cell.year, cell.season)],
                                           data.log_mean_words)
                blocks.append(measure_block(cell, k, reference, data))

    summary = {
        "games": games, "messages": len(rows), "phase_cells": len(cells), "blocks": len(blocks),
        "all_eligible": {k: summarize([b for b in blocks if b["k"] == k], games) for k in BLOCK_SIZES},
        "matched_cohorts": {f"cells_ge_{size}": {k: summarize([b for b in blocks
                                                              if b["k"] == k and b["cell_size"] >= size], games)
                                                 for k in BLOCK_SIZES if k <= size}
                            for size in COHORTS},
    }
    nuisance_result = nuisance(frame, rows, data)
    write_jsonl(out / "blocks.jsonl", blocks)
    write_json(out / "summary.json", summary)
    write_json(out / "nuisance.json", nuisance_result)
    write_json(out / "length_strata.json", length_strata(frame, rows, data, games))
    plot(summary, nuisance_result, len(rows), games, out / "overview.png")

    print(f"局 {games}：{len(rows)} 条消息，{len(cells)} 个阶段单元，{len(blocks)} 个测量块")
    for m in METHODS:
        r = nuisance_result["embeddings"][m]
        print(f"{m:>14}: 长度额外解释 {r['incremental_length_R2']:.1%}，阶段 {r['incremental_phase_R2']:.1%}，"
              f"任务词 {r['incremental_content_R2']:.1%}")
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
