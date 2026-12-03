"""模型恢复：用已知机制生成的数据，看拟合能否找回系数和机制。

消息的先后、收发对象和每人校准期的风格来自真实语料，校准之后的
风格由真值模型生成，后续历史也用生成值。每次运行把真值模型、
rho、重复和留出局（即接触结构）交叉组合，每个组合用自己的种子
生成一份数据，四个模型按真实分析的流程拟合，再比较留出局上的
预测。合成结果只说明模型能否被识别，不是人类数据的证据。

    uv run python scripts/model_recovery.py --jobs 20
    uv run python scripts/model_recovery.py \\
        --true-models hierarchical --rho 0.25 --replicates 1

结果在 ``outputs/model_recovery/``：``runs.csv`` 每个组合一行（选中
的超参数、各模型相对基线的留出增益、胜出的模型），
``coefficients.csv`` 是在真实超参数和噪声下的系数估计，
``confusion.csv`` 是真值模型与胜出模型的交叉表，``summary.json``
记下设置和真值。
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd

from _output import output_dir, write_csv, write_json
from beyond_the_dyad.cognitive.config import MODELS, ExperimentConfig
from beyond_the_dyad.cognitive.data import load_observations, prepare_fold
from beyond_the_dyad.cognitive.recovery import recovery_check

_observations = None
_folds = {}


def _load(representation: str) -> None:
    global _observations
    _observations = load_observations(representation)


def run_one(config: ExperimentConfig, spec: dict) -> dict:
    """一个组合：生成数据、拟合四个模型、整理成一行。"""
    test_game = spec["test_game"]
    if test_game not in _folds:
        train = [g for g in _observations.games if g != test_game]
        _folds[test_game] = prepare_fold(
            _observations, train, (test_game,), config
        )
    result = recovery_check(
        _folds[test_game],
        config,
        true_model=spec["true_model"],
        true_tau2=spec["tau2"],
        true_v0=spec["v0"],
        true_noise_sd=spec["noise_sd"],
        true_coefficients=spec["coefficients"],
        seed=spec["seed"],
    )
    names = ("true_model", "rho", "replicate", "test_game", "seed")
    key = {k: spec[k] for k in names}
    row = key | {"winner": result["held_out_winner"]}
    test = result["comparison"].query("split == 'test'").set_index("model")
    for model, selected in result["selected"].items():
        row[f"gain_{model}"] = test.loc[model, "mean_game_delta_vs_baseline"]
        row[f"v0_{model}"] = selected.get("v0")
        row[f"tau2_{model}"] = selected.get("tau2")
        row[f"noise_sd_{model}"] = selected["noise_sd"]
        row[f"edge_{model}"] = ",".join(selected["at_grid_edge"])
    coefficients = result["coefficients"].assign(**key)
    return {"row": row, "coefficients": coefficients}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="用已知机制生成的数据检查模型能否被找回"
    )
    parser.add_argument(
        "--true-models", nargs="+", choices=MODELS, default=list(MODELS)
    )
    parser.add_argument(
        "--rho",
        type=float,
        nargs="+",
        default=[0.1, 0.25],
        help="真值 rho；基线模型没有 rho，只运行一次",
    )
    parser.add_argument("--phi", type=float, default=0.3)
    parser.add_argument("--kappa", type=float, default=0.15)
    parser.add_argument(
        "--v0", type=float, default=0.1, help="真值 v0（以 r 为单位）"
    )
    parser.add_argument(
        "--tau2", type=float, default=1.0, help="层级真值的 tau2"
    )
    parser.add_argument("--noise-sd", type=float, default=0.9)
    parser.add_argument(
        "--replicates", type=int, default=3, help="每个设定重复几次"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261203,
        help="第一个组合的种子，之后每个组合加 1，噪声互不相同",
    )
    parser.add_argument(
        "--test-games", type=int, nargs="+", default=[3, 7, 12]
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()

    config = ExperimentConfig()
    specs = []
    for model, test_game, replicate in product(
        args.true_models, args.test_games, range(args.replicates)
    ):
        for rho in [None] if model == "baseline" else args.rho:
            coefficients = {"phi": args.phi, "kappa": args.kappa}
            if rho is not None:
                coefficients["rho"] = rho
            specs.append(
                {
                    "true_model": model,
                    "rho": rho,
                    "replicate": replicate,
                    "seed": args.seed + len(specs),
                    "test_game": test_game,
                    "v0": args.v0,
                    "tau2": args.tau2 if model == "hierarchical" else 0.0,
                    "noise_sd": args.noise_sd,
                    "coefficients": coefficients,
                }
            )

    jobs = max(1, min(args.jobs, len(specs), os.cpu_count() or 1))
    print(f"{len(specs)} 个组合，{jobs} 个进程", flush=True)
    if jobs == 1:
        _load(config.representation)
        results = [run_one(config, spec) for spec in specs]
    else:
        with ProcessPoolExecutor(
            jobs, initializer=_load, initargs=(config.representation,)
        ) as pool:
            futures = [pool.submit(run_one, config, s) for s in specs]
            results = [future.result() for future in futures]

    out = output_dir("model_recovery")
    runs = pd.DataFrame([r["row"] for r in results])
    coefficients = pd.concat(
        [r["coefficients"] for r in results], ignore_index=True
    )
    truth = runs["true_model"] + runs["rho"].map(
        lambda r: "" if pd.isna(r) else f" (rho={r:g})"
    )
    confusion = pd.crosstab(truth.rename("truth"), runs["winner"])
    write_csv(out / "runs.csv", runs)
    write_csv(out / "coefficients.csv", coefficients)
    confusion.to_csv(out / "confusion.csv", lineterminator="\n")
    write_json(
        out / "summary.json",
        {"config": config.to_dict(), "arguments": vars(args)},
    )

    print("真值模型（行）与留出局上胜出的模型（列）：")
    print(confusion.to_string())
    coverage = coefficients.groupby("parameter").agg(
        runs=("true_in_95", "size"),
        coverage_95=("true_in_95", "mean"),
        mean_error=("error", "mean"),
    )
    print("真实超参数下的系数估计：")
    print(coverage.to_string())
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
