"""检查拟合结果：参数表、单条预测的逐项分解、模型比较图和轨迹图。

PC1 等投影坐标是数学方向，不对应某种命名的风格。
"""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import MODELS
from .fitting import FoldResult


def parameter_table(result: FoldResult) -> pd.DataFrame:
    return pd.DataFrame([row | {"model": name, "tau2": m.tau2, "noise_sd": m.posterior.noise_sd}
                         for name, m in result.models.items() for row in m.posterior.table()])


def target_accounting(result: FoldResult, model: str = "hierarchical", trial: int | None = None) -> dict:
    """把一条留出目标的预测拆成个人基线、环境项和各系数的贡献，逐坐标核对加总。

    ``trial`` 是该模型评分目标的序号（不是消息表的行号），默认取第一条留出目标。
    """
    r = result.models[model]
    i = int(np.flatnonzero(r.test_mask)[0]) if trial is None else trial
    row = int(r.trials.rows[i])
    table = pd.DataFrame({
        "coordinate": [f"PC{j + 1}" for j in range(r.trials.Y.shape[1])],
        "personal_baseline": r.trials.baselines[i],
        "environment": result.prepared.environment[row],
    })
    for j, name in enumerate(r.trials.names):
        table[f"{name}_contribution"] = r.trials.X[i, :, j] * r.posterior.mean[j]
    table["predicted"] = r.predictions["mean_residual"][i] + result.prepared.environment[row]
    table["observed"] = result.prepared.transformed[row]
    terms = ["personal_baseline", "environment"] + [f"{n}_contribution" for n in r.trials.names]
    if not np.allclose(table[terms].sum(axis=1), table["predicted"]):
        raise AssertionError("各项贡献之和与预测不一致")
    return {"trial": i, "metadata": r.trials.metadata.iloc[i],
            "message": result.prepared.observations.messages.iloc[row], "table": table,
            **{name: r.trials.traces[name][i] for name in ("shared_mean", "partner_mean", "reference_readout")}}


def comparison_plot(result: FoldResult):
    """留出局上各适应模型相对基线的对数分数增益（逐局平均）。"""
    table = result.comparison.query("split == 'test' and model != 'baseline'").set_index("model")
    models = [m for m in MODELS if m in table.index]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(models, table.loc[models, "mean_game_delta_vs_baseline"], color="#347ab7", width=0.6)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Log-score gain over baseline")
    games = ", ".join(map(str, result.prepared.test_games))
    ax.set_title(f"Held-out game{'s' if len(result.prepared.test_games) > 1 else ''} {games}")
    fig.tight_layout()
    return fig


def trajectory_plot(result: FoldResult, model: str = "hierarchical", coordinate: int = 0):
    """留出目标最多的那个人：一个坐标上的观测、预测均值和 95% 预测区间，以及各系数的贡献。"""
    r = result.models[model]
    meta = r.trials.metadata
    test = np.flatnonzero(r.test_mask)
    keys = list(zip(meta["game_id"].to_numpy()[test], meta["speakers"].to_numpy()[test], strict=True))
    owner = max(Counter(keys).items(), key=lambda kv: (kv[1], kv[0]))[0]
    ix = test[[key == owner for key in keys]]
    order = meta["absolute_message_index"].to_numpy()[ix]
    rows = r.trials.rows[ix]
    predicted = r.predictions["mean_residual"][ix, coordinate] + result.prepared.environment[rows, coordinate]
    observed = result.prepared.transformed[rows, coordinate]
    sd = r.predictions["predictive_sd"][ix, coordinate]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].scatter(order, observed, s=12, alpha=0.4, color="#6d7481", label="Observed")
    axes[0].plot(order, predicted, lw=1.4, color="#1767a6", label="Predicted mean")
    axes[0].fill_between(order, predicted - 1.96 * sd, predicted + 1.96 * sd, color="#1767a6", alpha=0.10,
                         label="Conditional 95% predictive interval")
    axes[0].set_title(f"Game {owner[0]}, {owner[1]}: PC{coordinate + 1} (not a named style trait)")
    axes[0].legend(fontsize=8, ncol=3)
    for j, name in enumerate(r.trials.names):
        axes[1].plot(order, r.trials.X[ix, coordinate, j] * r.posterior.mean[j], label=name)
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set_ylabel("Contribution")
    axes[1].set_xlabel("Message order within game")
    axes[1].legend()
    fig.tight_layout()
    return fig
