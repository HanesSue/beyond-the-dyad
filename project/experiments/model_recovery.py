"""模型恢复：用已知机制生成的数据，拟合能否找回系数和机制。

消息的先后、收发对象和每人校准期的风格来自真实语料，校准之后的风格由真值模型生成，
后续历史也用生成值。默认真值是层级模型、tau² = 1、输出噪声 SD = 1、
phi / kappa / rho = 0.30 / 0.15 / 0.25；投影 4 维，用第 1、2 局拟合、第 3 局评分。
一组真值、一个种子的结果不代表一般情况，也不是人类数据的证据。

    uv run python project/experiments/model_recovery.py
    uv run python project/experiments/model_recovery.py --true-model partner_only --seed 7

输出在 ``project/outputs/model_recovery/<运行ID>/``：``coefficients.csv``（在真实 tau² 和噪声下的系数估计）、
``comparison.csv``、``per_game.csv``（四个模型拟合生成数据的比较）、``summary.json``（真值和各模型选中的超参数）。
"""

from __future__ import annotations

import argparse

from _shared import new_run_dir, write_csv, write_json, write_run_manifest
from cognitive_model.config import MODELS, ExperimentConfig
from cognitive_model.data import load_observations, prepare_fold
from cognitive_model.recovery import recovery_check


def main() -> None:
    parser = argparse.ArgumentParser(description="用已知机制生成的数据检查模型能否被找回")
    parser.add_argument("--true-model", choices=MODELS, default="hierarchical")
    parser.add_argument("--tau2", type=float, default=1.0, help="生成数据用的 tau²")
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    config = ExperimentConfig(n_components=4).validate()
    observations = load_observations(config.representation)
    prepared = prepare_fold(observations, (1, 2), (3,), config)
    result = recovery_check(prepared, config, true_model=args.true_model, true_tau2=args.tau2, seed=args.seed)

    out = new_run_dir("model_recovery")
    write_csv(out / "coefficients.csv", result["coefficients"])
    write_csv(out / "comparison.csv", result["comparison"])
    write_csv(out / "per_game.csv", result["per_game"])
    write_json(out / "summary.json", {"config": config.to_dict(), "train_games": prepared.train_games,
                                      "test_games": prepared.test_games, "truth": result["truth"],
                                      "selected": result["selected"]})
    write_run_manifest(out, kind="synthetic_closed_loop_recovery_not_human_evidence", config=config.to_dict(),
                       provenance=observations.provenance, train_games=prepared.train_games,
                       test_games=prepared.test_games, truth=result["truth"],
                       limitations=["一次真值／种子不能证明一般可识别性", "使用真实顺序和校准锚点，后续风格为合成值"])

    print(result["coefficients"][["parameter", "true_value", "mean", "true_in_95"]].to_string(index=False))
    print(result["comparison"].query("split == 'test'").drop(columns="split").to_string(index=False))
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
