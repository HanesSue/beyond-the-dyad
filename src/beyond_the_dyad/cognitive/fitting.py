"""在一折上拟合四种模型，并比较留出预测。

信念的超参数（v0、tau²，以及 belief_input 为 both 时的 v0_unseen）
在声明的有限网格上选取，输出噪声在连续区间上选取，都按训练局的
边际似然（经验贝叶斯）。留出局不参与选参数、投影或环境映射。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from .config import ExperimentConfig
from .data import Observations, PreparedFold, prepare_fold
from .regression import CoefficientPosterior, fit_coefficients, predict
from .replay import Trials, replay

HYPERPARAMETERS = ("v0", "tau2", "v0_unseen")


@dataclass
class ModelResult:
    model: str
    hyperparameters: dict[str, float]  # 只含起作用的超参数
    posterior: CoefficientPosterior
    trials: Trials
    train_mask: np.ndarray
    test_mask: np.ndarray
    predictions: dict[str, np.ndarray]
    grid: list[dict]  # 网格上每个候选的训练边际似然和系数
    at_grid_edge: tuple[str, ...]  # 选在网格端点上的超参数


@dataclass
class FoldResult:
    config: ExperimentConfig
    prepared: PreparedFold
    models: dict[str, ModelResult]
    comparison: pd.DataFrame  # 每个模型在训练局、留出局上的逐局平均
    per_game: pd.DataFrame


def belief_grid(config: ExperimentConfig, model: str) -> list[dict]:
    """一个模型要搜索的超参数组合，每个组合只含起作用的超参数。

    基线不读信念；完全汇聚只有 v0；伙伴独立的先验方差就是 v0
    （相当于层级模型里伙伴的边际先验 v0 + tau²），所以只搜索 v0；
    层级模型同时搜索 v0 和 tau²。belief_input 为 both 时，未见消息
    的信念另有 v0_unseen，与 v0 在同一网格上交叉搜索。
    """
    v0s = [float(v) for v in config.shared_prior_variance_grid]
    if model == "baseline":
        return [{}]
    if model == "hierarchical":
        taus = [float(t) for t in config.tau2_grid]
        return [{"v0": v, "tau2": t} for v, t in product(v0s, taus)]
    if config.belief_input == "both":
        return [{"v0": v, "v0_unseen": u} for v, u in product(v0s, v0s)]
    return [{"v0": v} for v in v0s]


def _grid_edges(config: ExperimentConfig, chosen: dict) -> tuple[str, ...]:
    """选在网格端点上的超参数。tau² = 0 是自然下界，不算端点。"""
    edges = []
    for name, value in chosen.items():
        if name == "tau2":
            grid = config.tau2_grid
            if value == 0:
                continue
        else:
            grid = config.shared_prior_variance_grid
        if len(grid) > 1 and value in (min(grid), max(grid)):
            edges.append(name)
    return tuple(edges)


def fit_model(
    prepared: PreparedFold,
    config: ExperimentConfig,
    model: str,
    residuals: np.ndarray | None = None,
) -> ModelResult:
    residuals = prepared.residuals if residuals is None else residuals
    messages = prepared.observations.messages
    grid, best = [], None
    for candidate in belief_grid(config, model):
        trials = replay(messages, residuals, config, model, **candidate)
        games = trials.metadata["game_id"]
        train_mask = games.isin(prepared.train_games).to_numpy()
        test_mask = games.isin(prepared.test_games).to_numpy()
        posterior = fit_coefficients(trials.subset(train_mask), config)
        grid.append(
            candidate
            | {
                "noise_sd": posterior.noise_sd,
                "train_log_evidence": posterior.log_evidence,
                "coefficients": dict(
                    zip(posterior.names, posterior.mean.tolist(), strict=True)
                ),
            }
        )
        if best is None or posterior.log_evidence > best[0]:
            best = (posterior.log_evidence, candidate, posterior, trials)
            masks = (train_mask, test_mask)
    _, chosen, posterior, trials = best
    train_mask, test_mask = masks
    if not test_mask.any():
        raise ValueError("留出局里没有校准之后的目标")
    return ModelResult(
        model,
        chosen,
        posterior,
        trials,
        train_mask,
        test_mask,
        predict(trials, posterior),
        grid,
        _grid_edges(config, chosen),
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
        meta = res.trials.metadata
        games = meta["game_id"].to_numpy()
        has_others = meta["n_prior_from_others"].to_numpy() > 0
        k = res.trials.Y.shape[1]
        for g in np.unique(games):
            mask = games == g
            if not np.any((res.train_mask | res.test_mask) & mask):
                continue
            scores = res.predictions["log_score"][mask]
            errors = res.predictions["squared_error"][mask]
            third = mask & has_others
            test = bool(np.any(res.test_mask & mask))
            row = {
                "model": name,
                "split": "test" if test else "train",
                "game_id": int(g),
                "n_targets": int(mask.sum()),
                "mean_log_score": float(scores.mean()),
                "mean_log_score_per_coordinate": float(scores.mean() / k),
                "rmse": float(np.sqrt(errors.mean())),
                "delta_log_score_vs_baseline": None,
                "targets_with_other_partner_history": int(third.sum()),
                "delta_with_other_partner_history": None,
            }
            if reference is not None:
                row["delta_log_score_vs_baseline"] = float(delta[mask].mean())
                if third.any():
                    row["delta_with_other_partner_history"] = float(
                        delta[third].mean()
                    )
            rows.append(row)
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


def game_level_test(values) -> dict:
    """以局为单位检验一组逐局数值的均值是否为 0。

    局是独立的单位：同一局里的消息相互依赖，所以不确定性按局
    计算。返回均值、标准误、t 分布 95% 区间、取正值的局数，以及
    精确符号翻转检验（双侧）的 p 值。
    """
    d = np.asarray(values, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n > 20:
        raise ValueError("精确符号翻转检验只用于至多 20 局")
    mean = float(d.mean()) if n else float("nan")
    out = {
        "games": n,
        "mean": mean,
        "se": None,
        "lower_95": None,
        "upper_95": None,
        "games_positive": int((d > 0).sum()),
        "p_sign_flip": 1.0,
    }
    if n >= 2:
        se = float(d.std(ddof=1) / np.sqrt(n))
        half = float(stats.t.ppf(0.975, n - 1)) * se
        signs = np.array(list(product((1.0, -1.0), repeat=n)))
        null = np.abs((signs * d).mean(axis=1))
        out |= {
            "se": se,
            "lower_95": mean - half,
            "upper_95": mean + half,
            "p_sign_flip": float(np.mean(null >= abs(mean) - 1e-12)),
        }
    return out


def paired_by_game(
    per_game: pd.DataFrame,
    model: str,
    reference: str,
    column: str = "mean_log_score",
) -> dict:
    """两个模型在留出局上的逐局分差，见 ``game_level_test``。

    ``mean`` 为正、``games_positive`` 多，表示 ``model`` 更好。
    """
    table = per_game.query("split == 'test'").pivot(
        index="game_id", columns="model", values=column
    )
    d = (table[model] - table[reference]).to_numpy()
    return {"model": model, "reference": reference} | game_level_test(d)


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
