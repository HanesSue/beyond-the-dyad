"""四种认知模型的整局留出比较。

四种模型是无长期输入适应的基线、伙伴独立、完全汇聚、层级（部分
汇聚）。默认用第 1–11 局拟合、第 12 局评分；``--all-folds`` 让
12 局轮流留出。每一折的投影、尺度、环境映射和模型参数只用训练局
拟合。

    uv run python scripts/model_comparison.py
    uv run python scripts/model_comparison.py --test-games 3
    uv run python scripts/model_comparison.py --all-folds --jobs 12
    uv run python scripts/model_comparison.py --all-folds \\
        --config configs/styledistance.json --jobs 12

``--config`` 读一个 JSON 文件，只写要改的设置；仓库里的分析设置
放在 ``configs/``。结果在 ``outputs/model_comparison/<名称>/``：
名称默认取设置文件名，没有设置文件时为 main。每一折一个
``heldout-<局>/`` 目录，另有逐局结果、各折选中的超参数和按局配对
的模型比较。各文件的内容见 docs/03-cognitive-model.zh.md。
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from _output import output_dir, write_csv, write_json
from beyond_the_dyad.cognitive.config import ExperimentConfig
from beyond_the_dyad.cognitive.data import load_observations
from beyond_the_dyad.cognitive.diagnostics import (
    comparison_plot,
    direction_check,
    target_accounting,
    trajectory_plot,
)
from beyond_the_dyad.cognitive.fitting import (
    HYPERPARAMETERS,
    FoldResult,
    game_level_test,
    paired_by_game,
    run_fold,
)

NAME = "model_comparison"

# 按局配对比较的模型对：(模型, 参照)
CONTRASTS = (
    ("partner_only", "baseline"),
    ("fully_pooled", "baseline"),
    ("hierarchical", "baseline"),
    ("hierarchical", "partner_only"),
    ("fully_pooled", "partner_only"),
    ("hierarchical", "fully_pooled"),
)


def message_id(game_id, index) -> str:
    """消息 ID：g{局}-m{局内序号}。"""
    return f"g{game_id}-m{index}"


def targets_table(result: FoldResult) -> pd.DataFrame:
    first = next(iter(result.models.values()))
    table = first.trials.metadata.copy()
    ids = map(message_id, table["game_id"], table["absolute_message_index"])
    table.insert(0, "message_id", list(ids))
    table["split"] = np.select(
        [first.test_mask, first.train_mask], ["test", "train"], "not_used"
    )
    for name, res in result.models.items():
        table[f"log_score_{name}"] = res.predictions["log_score"]
    return table


def explained_model(result: FoldResult) -> str:
    """逐项分解和轨迹图所用的模型：层级模型，没有时用最后一个模型。"""
    if "hierarchical" in result.models:
        return "hierarchical"
    return list(result.models)[-1]


def worked_example(result: FoldResult) -> dict:
    """一条留出预测，拆成个人基线、环境项和各系数的贡献。"""
    account = target_accounting(result, explained_model(result))
    meta = account["metadata"]
    traces = ("shared_mean", "partner_mean", "reference_readout")
    return {
        "message_id": message_id(
            meta["game_id"], meta["absolute_message_index"]
        ),
        "text": account["message"]["messages"],
        **meta.to_dict(),
        "contributions": account["table"],
        **{name: account[name] for name in traces},
    }


def selections(result: FoldResult) -> list[dict]:
    """各模型选中的超参数与系数后验均值。"""
    rows = []
    for name, res in result.models.items():
        row = {
            "test_games": "-".join(map(str, result.prepared.test_games)),
            "model": name,
            **{h: res.hyperparameters.get(h) for h in HYPERPARAMETERS},
            "noise_sd": res.posterior.noise_sd,
            "train_log_evidence": res.posterior.log_evidence,
            "at_grid_edge": ",".join(res.at_grid_edge),
        }
        for coefficient in res.posterior.table():
            row[coefficient["parameter"]] = coefficient["mean"]
        rows.append(row)
    return rows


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
            "hyperparameters": res.hyperparameters,
            "noise_sd": res.posterior.noise_sd,
            "train_log_evidence": res.posterior.log_evidence,
            "at_grid_edge": res.at_grid_edge,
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
    figures = {
        "comparison": comparison_plot(result),
        "trajectory": trajectory_plot(result, explained_model(result)),
    }
    for figure_name, figure in figures.items():
        figure.savefig(
            out / f"{figure_name}.png", dpi=160, bbox_inches="tight"
        )


def format_value(value) -> str:
    return "—" if value is None else f"{value:g}"


def parameter_summary(result: FoldResult) -> str:
    lines = []
    for name, res in result.models.items():
        coefficients = ", ".join(
            f"{row['parameter']}={row['mean']:.4f}"
            for row in res.posterior.table()
        )
        edge = f"（网格端点：{', '.join(res.at_grid_edge)}）"
        chosen = "".join(
            f"{h}={format_value(v)}, " for h, v in res.hyperparameters.items()
        )
        lines.append(
            f"  {name}: {chosen}"
            f"输出噪声 SD={res.posterior.noise_sd:.4f}, {coefficients}"
            + (edge if res.at_grid_edge else "")
        )
    return "\n".join(lines)


_observations = None


def _load(representation: str) -> None:
    global _observations
    _observations = load_observations(representation)


def run_and_save(config: ExperimentConfig, test_games, name: str) -> dict:
    """拟合并保存一折，返回要汇总的表和要打印的文字。"""
    result = run_fold(_observations, config, test_games=test_games)
    folder = f"heldout-{'-'.join(map(str, sorted(test_games)))}"
    out = output_dir(f"{NAME}/{name}/{folder}")
    save_fold(result, out)
    test = result.comparison.query("split == 'test'").drop(columns="split")
    report = (
        f"留出第 {', '.join(map(str, test_games))} 局\n"
        f"{test.to_string(index=False)}\n{parameter_summary(result)}\n"
        f"结果在 {out}\n"
    )
    return {
        "per_game": result.per_game.query("split == 'test'"),
        "selections": selections(result),
        "directions": direction_check(result, "partner_only"),
        "report": report,
    }


def summarize(results: list[dict], name: str) -> None:
    """汇总各折：逐局结果、选中的超参数和按局配对的模型比较。"""
    out = output_dir(f"{NAME}/{name}")
    per_game = pd.concat([r["per_game"] for r in results], ignore_index=True)
    write_csv(out / "leave_one_game_out.csv", per_game)
    write_csv(
        out / "selections.csv",
        [row for r in results for row in r["selections"]],
    )
    contrasts = []
    for column in ("mean_log_score", "delta_with_other_partner_history"):
        for model, reference in CONTRASTS:
            if not {model, reference} <= set(per_game["model"]):
                continue
            row = paired_by_game(per_game, model, reference, column)
            contrasts.append({"targets": column} | row)
    write_csv(out / "contrasts.csv", contrasts)
    directions = pd.concat(
        [r["directions"] for r in results], ignore_index=True
    )
    write_csv(out / "directions_per_game.csv", directions)
    direction_tests = [
        {"direction": d} | game_level_test(g["mean_projection"])
        for d, g in directions.groupby("direction")
    ]
    write_csv(out / "directions.csv", direction_tests)
    summary = per_game.groupby("model", as_index=False).agg(
        games=("game_id", "nunique"),
        mean_game_log_score=("mean_log_score", "mean"),
        mean_game_delta_vs_baseline=("delta_log_score_vs_baseline", "mean"),
        mean_game_rmse=("rmse", "mean"),
    )
    write_csv(out / "summary.csv", summary)
    print("各折留出局的逐局平均：")
    print(summary.to_string(index=False))
    print("按局配对的比较（全部评分目标）：")
    table = pd.DataFrame(contrasts).query("targets == 'mean_log_score'")
    columns = [
        "model",
        "reference",
        "mean",
        "lower_95",
        "upper_95",
        "games_positive",
        "p_sign_flip",
    ]
    print(table[columns].to_string(index=False))
    print(f"汇总在 {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="四种认知模型的整局留出比较")
    parser.add_argument(
        "--config", type=Path, help="JSON 文件，只写要改的设置"
    )
    parser.add_argument("--test-games", type=int, nargs="+", default=[12])
    parser.add_argument(
        "--all-folds", action="store_true", help="12 局轮流留出"
    )
    parser.add_argument(
        "--name", help="结果目录名；默认取设置文件名，否则为 main"
    )
    parser.add_argument("--jobs", type=int, default=1, help="并行运行的折数")
    args = parser.parse_args()

    if args.config:
        values = json.loads(args.config.read_text(encoding="utf-8"))
        config = ExperimentConfig.from_dict(values)
    else:
        config = ExperimentConfig()
    name = args.name or (args.config.stem if args.config else "main")
    _load(config.representation)

    if args.all_folds:
        folds = [(g,) for g in _observations.games]
    else:
        folds = [tuple(args.test_games)]
    jobs = max(1, min(args.jobs, len(folds), os.cpu_count() or 1))
    if jobs == 1:
        results = [run_and_save(config, f, name) for f in folds]
    else:
        with ProcessPoolExecutor(
            jobs, initializer=_load, initargs=(config.representation,)
        ) as pool:
            futures = [
                pool.submit(run_and_save, config, f, name) for f in folds
            ]
            results = [future.result() for future in futures]
    for r in results:
        print(r["report"])
    summarize(results, name)


if __name__ == "__main__":
    main()
