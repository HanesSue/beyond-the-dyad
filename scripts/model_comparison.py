"""四种认知模型的整局留出比较。

四种模型是无长期输入适应的基线、伙伴独立、完全汇聚、层级（部分
汇聚）。默认用第 1–11 局拟合、第 12 局评分；``--all-folds`` 让
12 局轮流留出。每一折的投影、尺度、环境映射和模型参数只用训练局
拟合。

    uv run python scripts/model_comparison.py
    uv run python scripts/model_comparison.py --test-games 3
    uv run python scripts/model_comparison.py --config settings.json
    uv run python scripts/model_comparison.py --all-folds

每一折的输出在 ``outputs/model_comparison/heldout-<局>/``，各文件
的内容见 docs/03-cognitive-model.zh.md。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _output import output_dir, write_csv, write_json
from beyond_the_dyad.cognitive.config import ExperimentConfig
from beyond_the_dyad.cognitive.data import load_observations
from beyond_the_dyad.cognitive.diagnostics import (
    comparison_plot,
    target_accounting,
    trajectory_plot,
)
from beyond_the_dyad.cognitive.fitting import FoldResult, run_fold

NAME = "model_comparison"


def message_id(game_id, index) -> str:
    """消息 ID：g{局}-m{局内序号}。"""
    return f"g{game_id}-m{index}"


def targets_table(result: FoldResult) -> pd.DataFrame:
    first = next(iter(result.models.values()))
    table = first.trials.metadata.copy()
    table.insert(
        0,
        "message_id",
        list(
            map(message_id, table["game_id"], table["absolute_message_index"])
        ),
    )
    table["split"] = np.select(
        [first.test_mask, first.train_mask], ["test", "train"], "not_used"
    )
    for name, res in result.models.items():
        table[f"log_score_{name}"] = res.predictions["log_score"]
    return table


def worked_example(result: FoldResult) -> dict:
    """层级模型的一条留出预测，拆成个人基线、环境项和各系数的贡献。"""
    account = target_accounting(result, "hierarchical")
    meta = account["metadata"]
    return {
        "message_id": message_id(
            meta["game_id"], meta["absolute_message_index"]
        ),
        "text": account["message"]["messages"],
        **meta.to_dict(),
        "contributions": account["table"],
        **{
            name: account[name]
            for name in ("shared_mean", "partner_mean", "reference_readout")
        },
    }


def save_fold(result: FoldResult, out: Path) -> None:
    p = result.prepared
    write_json(out / "config.json", result.config.to_dict())
    write_csv(out / "comparison.csv", result.comparison)
    write_csv(out / "per_game.csv", result.per_game)
    write_csv(out / "targets.csv", targets_table(result))
    write_json(out / "example.json", worked_example(result))
    np.savez_compressed(
        out / "transforms.npz",
        pca_mean=p.projection.mean_,
        pca_components=p.projection.components_,
        explained_variance_ratio=p.projection.explained_variance_ratio_,
        projection_scale=p.projection_scale,
        context_mean=p.context_mean,
        context_scale=p.context_scale,
        context_coefficients=p.context_coefficients,
        context_covariance=p.context_covariance,
    )
    parameters = {}
    for name, res in result.models.items():
        parameters[name] = {
            "tau2": res.tau2,
            "noise_sd": res.posterior.noise_sd,
            "train_log_evidence": res.posterior.log_evidence,
            "coefficients": res.posterior.table(),
            "covariance": res.posterior.covariance,
            "grid": res.grid,
        }
        rows = res.trials.rows
        np.savez_compressed(
            out / f"predictions-{name}.npz",
            rows=rows,
            predicted=res.predictions["mean_residual"] + p.environment[rows],
            observed=p.transformed[rows],
            log_score=res.predictions["log_score"],
            squared_error=res.predictions["squared_error"],
            predictive_sd=res.predictions["predictive_sd"],
            design=res.trials.X,
            coefficient_names=np.array(res.trials.names),
            personal_baseline=res.trials.baselines,
            **res.trials.traces,
        )
    write_json(out / "parameters.json", parameters)
    for figure_name, plot in (
        ("comparison", comparison_plot),
        ("trajectory", trajectory_plot),
    ):
        fig = plot(result)
        fig.savefig(out / f"{figure_name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def fold_dir(test_games) -> Path:
    return output_dir(
        f"{NAME}/heldout-{'-'.join(map(str, sorted(test_games)))}"
    )


def parameter_summary(result: FoldResult) -> str:
    lines = []
    for name, res in result.models.items():
        coefficients = ", ".join(
            f"{row['parameter']}={row['mean']:.4f}"
            for row in res.posterior.table()
        )
        lines.append(
            f"  {name}: tau²={res.tau2:g}, "
            f"输出噪声 SD={res.posterior.noise_sd:g}, {coefficients}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="四种认知模型的整局留出比较")
    parser.add_argument(
        "--config", type=Path, help="JSON 文件，只写要改的设置"
    )
    parser.add_argument("--test-games", type=int, nargs="+", default=[12])
    parser.add_argument(
        "--all-folds", action="store_true", help="12 局轮流留出"
    )
    args = parser.parse_args()

    if args.config:
        config = ExperimentConfig.from_dict(
            json.loads(args.config.read_text(encoding="utf-8"))
        )
    else:
        config = ExperimentConfig()
    observations = load_observations(config.representation)

    folds = (
        [(g,) for g in observations.games]
        if args.all_folds
        else [tuple(args.test_games)]
    )
    held_out = []
    for test_games in folds:
        print(f"留出第 {', '.join(map(str, test_games))} 局 ……", flush=True)
        result = run_fold(observations, config, test_games=test_games)
        out = fold_dir(test_games)
        save_fold(result, out)
        held_out.append(result.per_game.query("split == 'test'"))
        print(
            result.comparison.query("split == 'test'")
            .drop(columns="split")
            .to_string(index=False)
        )
        print(parameter_summary(result))
        print(f"结果在 {out}\n")

    if args.all_folds:
        per_game = pd.concat(held_out, ignore_index=True)
        write_csv(output_dir(NAME) / "leave_one_game_out.csv", per_game)
        summary = per_game.groupby("model", as_index=False).agg(
            games=("game_id", "nunique"),
            mean_game_log_score=("mean_log_score", "mean"),
            mean_game_delta_vs_baseline=(
                "delta_log_score_vs_baseline",
                "mean",
            ),
            mean_game_rmse=("rmse", "mean"),
        )
        print("12 折留出局的逐局平均：")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
