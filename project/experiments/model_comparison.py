"""四种认知模型的整局留出比较：无长期输入适应的基线、伙伴独立、完全汇聚、层级（部分汇聚）。

默认用第 1–11 局拟合、第 12 局评分；``--all-folds`` 让 12 局轮流留出。每一折的投影、尺度、
环境映射和模型参数只用训练局拟合。模型的定义见 docs/22。

    uv run python project/experiments/model_comparison.py
    uv run python project/experiments/model_comparison.py --test-games 3
    uv run python project/experiments/model_comparison.py --config settings.json
    uv run python project/experiments/model_comparison.py --all-folds

每一折的输出在 ``project/outputs/model_comparison/<运行ID>/heldout-<局>/``，不覆盖旧实验。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _shared import message_ids, new_run_dir, write_csv, write_json, write_run_manifest
from cognitive_model.config import ExperimentConfig
from cognitive_model.data import load_observations
from cognitive_model.diagnostics import comparison_plot, trajectory_plot
from cognitive_model.fitting import FoldResult, run_fold

NAME = "model_comparison"


def targets_table(result: FoldResult) -> pd.DataFrame:
    first = next(iter(result.models.values()))
    table = first.trials.metadata.copy()
    table.insert(0, "message_id", message_ids(table))
    table["split"] = np.select([first.test_mask, first.train_mask], ["test", "train"], "not_used")
    for name, res in result.models.items():
        table[f"log_score_{name}"] = res.predictions["log_score"]
    return table


def save_fold(result: FoldResult, out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"结果目录非空，不覆盖已有实验：{out}")
    p = result.prepared
    write_json(out / "config.json", result.config.to_dict())
    write_csv(out / "comparison.csv", result.comparison)
    write_csv(out / "per_game.csv", result.per_game)
    write_csv(out / "targets.csv", targets_table(result))
    np.savez_compressed(out / "transforms.npz", pca_mean=p.projection.mean_,
                        pca_components=p.projection.components_,
                        explained_variance_ratio=p.projection.explained_variance_ratio_,
                        projection_scale=p.projection_scale, context_mean=p.context_mean,
                        context_scale=p.context_scale, context_coefficients=p.context_coefficients,
                        context_covariance=p.context_covariance)
    parameters = {}
    for name, res in result.models.items():
        parameters[name] = {"tau2": res.tau2, "noise_sd": res.posterior.noise_sd,
                            "train_log_evidence": res.posterior.log_evidence,
                            "coefficients": res.posterior.table(), "covariance": res.posterior.covariance,
                            "grid": res.grid}
        rows = res.trials.rows
        np.savez_compressed(out / f"predictions-{name}.npz", rows=rows,
                            predicted=res.predictions["mean_residual"] + p.environment[rows],
                            observed=p.transformed[rows], log_score=res.predictions["log_score"],
                            squared_error=res.predictions["squared_error"],
                            predictive_sd=res.predictions["predictive_sd"], design=res.trials.X,
                            coefficient_names=np.array(res.trials.names),
                            personal_baseline=res.trials.baselines, **res.trials.traces)
    write_json(out / "parameters.json", parameters)
    for figure_name, plot in (("comparison", comparison_plot), ("trajectory", trajectory_plot)):
        fig = plot(result)
        fig.savefig(out / f"{figure_name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    write_run_manifest(out, kind="exploratory_real_human_conditional_prediction",
                       config=result.config.to_dict(), provenance=p.observations.provenance,
                       train_games=p.train_games, test_games=p.test_games,
                       limitations=["公共环境只含年份／季节，不是完整内容或局势控制",
                                    "参数区间条件于网格选择、PCA和环境点估计；独立残差假设可能过强",
                                    "即时回应为顺序代理；此前真实输出用于后续一步预测",
                                    "语料已有开发性查看；预测改善不是因果模仿证据"])


def fold_dir(test_games, run_root: Path | None = None) -> Path:
    root = new_run_dir(NAME) if run_root is None else Path(run_root)
    return root / f"heldout-{'-'.join(map(str, sorted(test_games)))}"


def parameter_summary(result: FoldResult) -> str:
    lines = []
    for name, res in result.models.items():
        coefficients = ", ".join(f"{row['parameter']}={row['mean']:.4f}" for row in res.posterior.table())
        lines.append(f"  {name}: tau²={res.tau2:g}, 输出噪声 SD={res.posterior.noise_sd:g}, {coefficients}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="四种认知模型的整局留出比较")
    parser.add_argument("--config", type=Path, help="JSON 文件，只写要改的设置")
    parser.add_argument("--test-games", type=int, nargs="+", default=[12])
    parser.add_argument("--all-folds", action="store_true", help="12 局轮流留出")
    args = parser.parse_args()

    if args.config:
        config = ExperimentConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
    else:
        config = ExperimentConfig()
    observations = load_observations(config.representation)

    folds = [(g,) for g in observations.games] if args.all_folds else [tuple(args.test_games)]
    held_out = []
    run_root = new_run_dir(NAME)
    for test_games in folds:
        print(f"留出第 {', '.join(map(str, test_games))} 局 ……", flush=True)
        result = run_fold(observations, config, test_games=test_games)
        out = fold_dir(test_games, run_root)
        save_fold(result, out)
        held_out.append(result.per_game.query("split == 'test'"))
        print(result.comparison.query("split == 'test'").drop(columns="split").to_string(index=False))
        print(parameter_summary(result))
        print(f"结果在 {out}\n")

    if args.all_folds:
        per_game = pd.concat(held_out, ignore_index=True)
        write_csv(run_root / "leave_one_game_out.csv", per_game)
        summary = per_game.groupby("model", as_index=False).agg(
            games=("game_id", "nunique"), mean_game_log_score=("mean_log_score", "mean"),
            mean_game_delta_vs_baseline=("delta_log_score_vs_baseline", "mean"),
            mean_game_rmse=("rmse", "mean"))
        print("12 折留出局的逐局平均：")
        print(summary.to_string(index=False))
        write_json(run_root / "summary.json", {"macro": summary.to_dict(orient="records")})
        write_run_manifest(run_root, kind="exploratory_leave_one_game_out_index", config=config.to_dict(),
                           provenance=observations.provenance, test_folds=folds)


if __name__ == "__main__":
    main()
