"""检查拟合结果：单条预测的逐项分解、模型比较图和轨迹图。

PC1 等投影坐标是数学方向，不对应某种命名的风格。图用
``matplotlib.figure.Figure`` 建立，不经过 pyplot，可以在并行的
子进程里直接保存。
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .config import MODELS
from .fitting import FoldResult


def target_accounting(
    result: FoldResult, model: str = "hierarchical", trial: int | None = None
) -> dict:
    """把一条留出目标的预测拆成各项贡献，逐坐标核对加总。

    各项是个人基线、环境项和各系数的贡献。

    ``trial`` 是该模型评分目标的序号（不是消息表的行号）。默认取
    第一条这样的留出目标：发言前至少收到 20 条消息，其中有来自
    当前对象以外的来源。
    """
    r = result.models[model]
    if trial is None:
        meta = r.trials.metadata
        eligible = (
            r.test_mask
            & (meta["n_prior_incoming"] >= 20).to_numpy()
            & (meta["n_prior_from_others"] > 0).to_numpy()
        )
        trial = int(np.flatnonzero(eligible)[0])
    i = trial
    row = int(r.trials.rows[i])
    table = pd.DataFrame(
        {
            "coordinate": [f"PC{j + 1}" for j in range(r.trials.Y.shape[1])],
            "personal_baseline": r.trials.baselines[i],
            "environment": result.prepared.environment[row],
        }
    )
    for j, name in enumerate(r.trials.names):
        table[f"{name}_contribution"] = (
            r.trials.X[i, :, j] * r.posterior.mean[j]
        )
    table["predicted"] = (
        r.predictions["mean_residual"][i] + result.prepared.environment[row]
    )
    table["observed"] = result.prepared.transformed[row]
    terms = ["personal_baseline", "environment"] + [
        f"{n}_contribution" for n in r.trials.names
    ]
    if not np.allclose(table[terms].sum(axis=1), table["predicted"]):
        raise AssertionError("各项贡献之和与预测不一致")
    return {
        "trial": i,
        "metadata": r.trials.metadata.iloc[i],
        "message": result.prepared.observations.messages.iloc[row],
        "table": table,
        **{
            name: r.trials.traces[name][i]
            for name in ("shared_mean", "partner_mean", "reference_readout")
        },
    }


def comparison_plot(result: FoldResult):
    """留出局上各适应模型相对基线的对数分数增益（逐局平均）。"""
    table = result.comparison.query(
        "split == 'test' and model != 'baseline'"
    ).set_index("model")
    models = [m for m in MODELS if m in table.index]
    fig = Figure(figsize=(6, 3.2))
    ax = fig.subplots()
    ax.bar(
        models,
        table.loc[models, "mean_game_delta_vs_baseline"],
        color="#347ab7",
        width=0.6,
    )
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Log-score gain over baseline")
    games = ", ".join(map(str, result.prepared.test_games))
    plural = "s" if len(result.prepared.test_games) > 1 else ""
    ax.set_title(f"Held-out game{plural} {games}")
    fig.tight_layout()
    return fig


def trajectory_plot(
    result: FoldResult, model: str = "hierarchical", coordinate: int = 0
):
    """留出目标最多的那个人在一个坐标上的轨迹。

    上图是观测、预测均值和 95% 预测区间，下图是各系数的贡献。
    """
    r = result.models[model]
    meta = r.trials.metadata
    test = np.flatnonzero(r.test_mask)
    keys = list(
        zip(
            meta["game_id"].to_numpy()[test],
            meta["speakers"].to_numpy()[test],
            strict=True,
        )
    )
    owner = max(Counter(keys).items(), key=lambda kv: (kv[1], kv[0]))[0]
    ix = test[[key == owner for key in keys]]
    order = meta["absolute_message_index"].to_numpy()[ix]
    rows = r.trials.rows[ix]
    predicted = (
        r.predictions["mean_residual"][ix, coordinate]
        + result.prepared.environment[rows, coordinate]
    )
    observed = result.prepared.transformed[rows, coordinate]
    sd = r.predictions["predictive_sd"][ix, coordinate]

    fig = Figure(figsize=(10, 6))
    axes = fig.subplots(2, 1, sharex=True)
    axes[0].scatter(
        order, observed, s=12, alpha=0.4, color="#6d7481", label="Observed"
    )
    axes[0].plot(
        order, predicted, lw=1.4, color="#1767a6", label="Predicted mean"
    )
    axes[0].fill_between(
        order,
        predicted - 1.96 * sd,
        predicted + 1.96 * sd,
        color="#1767a6",
        alpha=0.10,
        label="95% predictive interval",
    )
    axes[0].set_title(f"Game {owner[0]}, {owner[1]}: PC{coordinate + 1}")
    axes[0].legend(fontsize=8, ncol=3)
    for j, name in enumerate(r.trials.names):
        axes[1].plot(
            order,
            r.trials.X[ix, coordinate, j] * r.posterior.mean[j],
            label=name,
        )
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("Contribution")
    axes[1].set_xlabel("Message order within game")
    axes[1].legend()
    fig.tight_layout()
    return fig


def direction_check(
    result: FoldResult, model: str = "partner_only"
) -> pd.DataFrame:
    """把留出目标相对某个模型预测的残差，投影到输入的方向上。

    跨源方向是其他来源的平均输入风格减个人基线 b，同源方向是当前
    对象的平均输入风格减 b。投影为正，表示 P 的实际产出比该模型的
    预测更偏向这些输入。返回逐局的平均投影。个人基线带有估计误差，
    回归均值也会让投影偏正，所以要和安慰剂输入的结果对照着读。
    """
    r = result.models[model]
    residual = r.trials.Y - (
        r.predictions["mean_residual"] - r.trials.baselines
    )
    games = r.trials.metadata["game_id"].to_numpy()
    directions = {
        "other_sources": "others_input_mean",
        "same_source": "partner_input_mean",
    }
    rows = []
    for direction, trace in directions.items():
        u = r.trials.traces[trace] - r.trials.baselines
        norm = np.linalg.norm(u, axis=1)
        usable = r.test_mask & np.isfinite(norm) & (norm > 1e-12)
        projection = np.full(len(norm), np.nan)
        projection[usable] = (
            np.einsum("nk,nk->n", residual[usable], u[usable]) / norm[usable]
        )
        for g in np.unique(games[usable]):
            mask = usable & (games == g)
            rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "game_id": int(g),
                    "n_targets": int(mask.sum()),
                    "mean_projection": float(projection[mask].mean()),
                }
            )
    return pd.DataFrame(rows)
