"""在一折上拟合四种模型并比较留出预测。

tau² 和输出噪声在声明的有限网格上按训练局的边际似然选取（经验贝叶斯），
留出局不参与选参数、投影或环境映射。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import Observations, PreparedFold, prepare_fold
from .regression import CoefficientPosterior, fit_coefficients, predict
from .replay import Trials, replay


@dataclass
class ModelResult:
    model: str
    tau2: float
    posterior: CoefficientPosterior
    trials: Trials
    train_mask: np.ndarray
    test_mask: np.ndarray
    predictions: dict[str, np.ndarray]
    grid: list[dict]  # 网格上每个候选的训练边际似然和系数


@dataclass
class FoldResult:
    config: ExperimentConfig
    prepared: PreparedFold
    models: dict[str, ModelResult]
    comparison: pd.DataFrame  # 每个模型在训练局、留出局上的逐局平均
    per_game: pd.DataFrame


def fit_model(
    prepared: PreparedFold,
    config: ExperimentConfig,
    model: str,
    residuals: np.ndarray | None = None,
) -> ModelResult:
    residuals = prepared.residuals if residuals is None else residuals
    messages = prepared.observations.messages
    # 基线和完全汇聚模型里 tau² 不起作用
    tau_grid = (
        (0.0,) if model in {"baseline", "fully_pooled"} else config.tau2_grid
    )
    grid, best = [], None
    for tau in tau_grid:
        trials = replay(messages, residuals, config, model, float(tau))
        games = trials.metadata["game_id"]
        train_mask = games.isin(prepared.train_games).to_numpy()
        test_mask = games.isin(prepared.test_games).to_numpy()
        train = trials.subset(train_mask)
        for noise in config.output_noise_sd_grid:
            posterior = fit_coefficients(train, noise, config)
            grid.append(
                {
                    "tau2": float(tau),
                    "noise_sd": noise,
                    "train_log_evidence": posterior.log_evidence,
                    "coefficients": dict(
                        zip(
                            posterior.names,
                            posterior.mean.tolist(),
                            strict=True,
                        )
                    ),
                }
            )
            if best is None or posterior.log_evidence > best[0]:
                best = (
                    posterior.log_evidence,
                    tau,
                    posterior,
                    trials,
                    train_mask,
                    test_mask,
                )
    _, tau, posterior, trials, train_mask, test_mask = best
    if not test_mask.any():
        raise ValueError("留出局里没有校准之后的目标")
    return ModelResult(
        model,
        float(tau),
        posterior,
        trials,
        train_mask,
        test_mask,
        predict(trials, posterior),
        grid,
    )


def compare(
    results: dict[str, ModelResult],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐局汇总对数分数、RMSE 和相对基线的分差，再对局等权平均。

    所有模型必须评分同一组目标。
    ``delta_with_other_partner_history`` 只看发言前收到过其他来源
    消息的目标。
    """
    reference = results.get("baseline")
    rows = []
    for name, res in results.items():
        if reference is not None:
            if not np.array_equal(res.trials.rows, reference.trials.rows):
                raise ValueError(f"{name} 与 baseline 评分的目标不同")
            delta = (
                res.predictions["log_score"]
                - reference.predictions["log_score"]
            )
        else:
            delta = np.full(len(res.trials.Y), np.nan)
        games = res.trials.metadata["game_id"].to_numpy()
        has_others = res.trials.metadata["n_prior_from_others"].to_numpy() > 0
        k = res.trials.Y.shape[1]
        for g in np.unique(games):
            mask = games == g
            if not np.any((res.train_mask | res.test_mask) & mask):
                continue
            scores = res.predictions["log_score"][mask]
            errors = res.predictions["squared_error"][mask]
            third = mask & has_others
            rows.append(
                {
                    "model": name,
                    "split": "test"
                    if np.any(res.test_mask & mask)
                    else "train",
                    "game_id": int(g),
                    "n_targets": int(mask.sum()),
                    "mean_log_score": float(scores.mean()),
                    "mean_log_score_per_coordinate": float(scores.mean() / k),
                    "rmse": float(np.sqrt(errors.mean())),
                    "delta_log_score_vs_baseline": float(np.mean(delta[mask]))
                    if reference
                    else None,
                    "targets_with_other_partner_history": int(third.sum()),
                    "delta_with_other_partner_history": float(
                        delta[third].mean()
                    )
                    if reference and third.any()
                    else None,
                }
            )
    per_game = pd.DataFrame(rows)
    summary = per_game.groupby(["model", "split"], as_index=False).agg(
        games=("game_id", "nunique"),
        n_targets=("n_targets", "sum"),
        mean_game_log_score=("mean_log_score", "mean"),
        mean_game_log_score_per_coordinate=(
            "mean_log_score_per_coordinate",
            "mean",
        ),
        mean_game_rmse=("rmse", "mean"),
        mean_game_delta_vs_baseline=("delta_log_score_vs_baseline", "mean"),
    )
    return summary, per_game


def run_fold(
    observations: Observations,
    config: ExperimentConfig,
    test_games=(12,),
    train_games=None,
) -> FoldResult:
    """一折：默认除留出局以外的局全部用来训练。"""
    config.validate()
    if train_games is None:
        train_games = [g for g in observations.games if g not in test_games]
    prepared = prepare_fold(observations, train_games, test_games, config)
    models = {m: fit_model(prepared, config, m) for m in config.models}
    comparison, per_game = compare(models)
    return FoldResult(config, prepared, models, comparison, per_game)
