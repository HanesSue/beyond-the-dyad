"""模型恢复：用已知机制和系数生成后续风格，再拟合，看能否找回。

消息的先后、收发对象和每人校准期的风格来自真实语料，校准之后的风格全是生成的。
结果只说明模型能否被识别，不是人类数据的证据；一组真值、一个种子的结果也不代表一般情况。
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
    true_noise_sd: float = 1.0,
    true_coefficients: dict | None = None,
    seed: int = 20261203,
    compare_models: bool = True,
) -> dict:
    truth = true_coefficients or DEFAULT_TRUTH
    generated = replay(
        prepared.observations.messages,
        prepared.residuals,
        config,
        true_model,
        true_tau2,
        simulate_coefficients=truth,
        simulation_noise_sd=true_noise_sd,
        seed=seed,
    )
    train_mask = (
        generated.metadata["game_id"].isin(prepared.train_games).to_numpy()
    )
    # 在真实的 tau² 和噪声下估计系数
    conditional = fit_coefficients(
        generated.subset(train_mask), true_noise_sd, config
    )
    coefficients = pd.DataFrame(
        [
            row
            | {
                "true_value": truth[row["parameter"]],
                "error": row["mean"] - truth[row["parameter"]],
                "true_in_95": row["lower_95"]
                <= truth[row["parameter"]]
                <= row["upper_95"],
            }
            for row in conditional.table()
        ]
    )
    fitted, comparison, per_game = {}, pd.DataFrame(), pd.DataFrame()
    if compare_models:
        fitted = {
            m: fit_model(
                prepared, config, m, residuals=generated.generated_residuals
            )
            for m in config.models
        }
        comparison, per_game = compare(fitted)
    return {
        "truth": {
            "model": true_model,
            "tau2": true_tau2,
            "noise_sd": true_noise_sd,
            "coefficients": truth,
            "seed": seed,
        },
        "coefficients": coefficients,
        "comparison": comparison,
        "per_game": per_game,
        "selected": {
            m: {"tau2": r.tau2, "noise_sd": r.posterior.noise_sd}
            for m, r in fitted.items()
        },
    }
