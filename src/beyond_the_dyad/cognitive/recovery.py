"""模型恢复：用已知机制和系数生成后续风格，再拟合，看能否找回。

消息的先后、收发对象和每人校准期的风格来自真实语料，校准之后的
风格全是生成的。结果只说明模型能否被识别，不是人类数据的证据；
一组真值、一个种子的结果也不代表一般情况。
"""

from __future__ import annotations

import pandas as pd

from .config import ExperimentConfig
from .data import PreparedFold
from .fitting import compare, fit_model
from .regression import fit_coefficients
from .replay import replay

DEFAULT_TRUTH = {"phi": 0.3, "kappa": 0.15, "rho": 0.25}


def recovery_check(
    prepared: PreparedFold,
    config: ExperimentConfig,
    true_model: str = "hierarchical",
    true_tau2: float = 1.0,
    true_v0: float = 1.0,
    true_noise_sd: float = 1.0,
    true_coefficients: dict | None = None,
    seed: int = 20261203,
    compare_models: bool = True,
) -> dict:
    """生成一份合成数据，估计系数，并让四个模型在留出局上比较。

    ``held_out_winner`` 是留出局逐局平均对数分数最高的模型。
    """
    truth = true_coefficients or DEFAULT_TRUTH
    generated = replay(
        prepared.observations.messages,
        prepared.residuals,
        config,
        true_model,
        tau2=true_tau2,
        v0=true_v0,
        simulate_coefficients=truth,
        simulation_noise_sd=true_noise_sd,
        seed=seed,
    )
    games = generated.metadata["game_id"]
    train_mask = games.isin(prepared.train_games).to_numpy()
    # 在真实的超参数和噪声下估计系数
    conditional = fit_coefficients(
        generated.subset(train_mask), config, noise_sd=true_noise_sd
    )
    rows = []
    for row in conditional.table():
        true_value = truth[row["parameter"]]
        rows.append(
            row
            | {
                "true_value": true_value,
                "error": row["mean"] - true_value,
                "true_in_95": row["lower_95"] <= true_value <= row["upper_95"],
            }
        )
    fitted, comparison, per_game = {}, pd.DataFrame(), pd.DataFrame()
    winner = None
    if compare_models:
        fitted = {
            m: fit_model(
                prepared, config, m, residuals=generated.generated_residuals
            )
            for m in config.models
        }
        comparison, per_game = compare(fitted)
        test = comparison.query("split == 'test'")
        winner = test.loc[test["mean_game_log_score"].idxmax(), "model"]
    return {
        "truth": {
            "model": true_model,
            "tau2": true_tau2,
            "v0": true_v0,
            "noise_sd": true_noise_sd,
            "coefficients": truth,
            "seed": seed,
        },
        "coefficients": pd.DataFrame(rows),
        "comparison": comparison,
        "per_game": per_game,
        "selected": {
            m: r.hyperparameters
            | {
                "noise_sd": r.posterior.noise_sd,
                "at_grid_edge": r.at_grid_edge,
            }
            for m, r in fitted.items()
        },
        "held_out_winner": winner,
    }
