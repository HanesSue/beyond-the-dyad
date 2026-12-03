"""认知模型的测试。

后验公式、超参数的尺度、事件顺序、私信可见性、训练与留出的隔离、
解析密度与噪声估计、模拟与重放一致、按局配对的比较。
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beyond_the_dyad.cognitive.beliefs import moments
from beyond_the_dyad.cognitive.config import ExperimentConfig
from beyond_the_dyad.cognitive.data import Observations, prepare_fold
from beyond_the_dyad.cognitive.diagnostics import direction_check
from beyond_the_dyad.cognitive.fitting import (
    belief_grid,
    paired_by_game,
    run_fold,
)
from beyond_the_dyad.cognitive.regression import fit_coefficients, predict
from beyond_the_dyad.cognitive.replay import Trials, replay


@pytest.fixture
def config():
    return ExperimentConfig(
        n_components=2,
        calibration_messages=2,
        self_history_window=2,
        tau2_grid=(0.0, 1.0),
        shared_prior_variance_grid=(1.0,),
    )


def messages_from(events, game_id=1, years=1901, seasons="Spring"):
    return pd.DataFrame(
        {
            "game_id": game_id,
            "absolute_message_index": range(len(events)),
            "speakers": [a for a, _ in events],
            "receivers": [b for _, b in events],
            "years": years,
            "seasons": seasons,
        }
    )


@pytest.fixture
def example():
    """P 与 A、B 往来；第 5 条是 Z → B，P 看不到。"""
    events = [
        ("A", "P"),
        ("P", "A"),
        ("B", "P"),
        ("P", "B"),
        ("A", "P"),
        ("Z", "B"),
        ("P", "A"),
        ("P", "B"),
        ("B", "P"),
        ("P", "B"),
    ]
    values = np.array(
        [
            [1, 0],
            [0, 0],
            [0, 1],
            [0, 0],
            [2, 0],
            [9, 9],
            [0.1, 0.1],
            [0.2, 0.2],
            [0.2, 0.3],
            [0.3, 0.3],
        ],
        float,
    )
    return messages_from(events), values


def position(trials, row):
    return trials.rows.tolist().index(row)


def test_hierarchical_posterior_matches_hand_calculation():
    # b = 0，v0 = r = tau² = 1：A 发来一条 1，B 没有消息
    b = np.zeros(1)
    weights, sums = np.array([1.0, 0.0]), np.array([[1.0], [0.0]])
    mg, ma, _ = moments(weights, sums, b, 0, "hierarchical", 1.0, 1.0)
    _, mb, _ = moments(weights, sums, b, 1, "hierarchical", 1.0, 1.0)
    np.testing.assert_allclose([mg[0], ma[0], mb[0]], [1 / 3, 2 / 3, 1 / 3])
    # B 先发来 4 条 0，迁移到 B 的部分降到 1/23
    _, mb, _ = moments(
        np.array([1.0, 4.0]), sums, b, 1, "hierarchical", 1.0, 1.0
    )
    assert mb[0] == pytest.approx(1 / 23)


def test_partner_only_prior_variance_is_v0_alone():
    # 先验 N(0, 0.1)，A 发来一条 1：后验均值 0.1 / 1.1，与 tau² 无关
    b = np.zeros(1)
    weights, sums = np.array([1.0, 0.0]), np.array([[1.0], [0.0]])
    for tau2 in (0.0, 1.0, 100.0):
        _, ma, va = moments(weights, sums, b, 0, "partner_only", tau2, 0.1)
        assert ma[0] == pytest.approx(0.1 / 1.1)
        assert va[0] == pytest.approx(0.1 / 1.1)
        _, mb, _ = moments(weights, sums, b, 1, "partner_only", tau2, 0.1)
        assert mb[0] == 0


def test_target_enters_history_only_after_its_prediction(example, config):
    messages, values = example
    a = replay(messages, values, config)
    changed = values.copy()
    changed[6] = [50, -20]
    b = replay(messages, changed, config)
    i, j = position(a, 6), position(a, 7)
    np.testing.assert_array_equal(a.X[i], b.X[i])
    assert not np.allclose(a.Y[i], b.Y[i])
    assert not np.allclose(a.X[j, :, 0], b.X[j, :, 0])


def test_unseen_message_does_not_change_sender_state(example, config):
    messages, values = example
    a = replay(messages, values, config)
    altered = values.copy()
    altered[5] = [-100, 300]
    b = replay(messages, altered, config)
    by_p = (a.metadata["speakers"] == "P").to_numpy()
    np.testing.assert_array_equal(a.X[by_p], b.X[by_p])


def test_placebo_beliefs_learn_only_from_unseen_messages(example, config):
    messages, values = example
    placebo = replace(config, belief_input="unseen")
    a = replay(messages, values, placebo)
    rho = a.names.index("rho")
    # P 没看到的 Z → B（第 5 条）进入安慰剂信念
    altered = values.copy()
    altered[5] = [-100, 300]
    b = replay(messages, altered, placebo)
    i = position(a, 6)
    assert not np.allclose(a.X[i, :, rho], b.X[i, :, rho])
    # P 收到的 B → P（第 8 条）不进入安慰剂信念
    changed = values.copy()
    changed[8] = [5, -5]
    c = replay(messages, changed, placebo)
    j = position(a, 9)
    np.testing.assert_array_equal(a.X[j, :, rho], c.X[j, :, rho])


def test_immediate_response_needs_latest_unanswered_input_from_partner(
    example, config
):
    messages, values = example
    trials = replay(messages, values, config)
    by_p = trials.metadata[trials.metadata["speakers"] == "P"]
    flags = dict(
        zip(
            by_p["absolute_message_index"],
            by_p["immediate_response"],
            strict=True,
        )
    )
    assert flags == {6: True, 7: False, 9: True}
    i = position(trials, 6)
    np.testing.assert_allclose(
        trials.X[i, :, trials.names.index("phi")], [0, 0]
    )
    np.testing.assert_allclose(
        trials.X[i, :, trials.names.index("kappa")], [2, 0]
    )


def test_full_pooling_equals_hierarchy_without_partner_differences(
    example, config
):
    messages, values = example
    pooled = replay(messages, values, config, "fully_pooled", 0.0)
    hierarchical = replay(messages, values, config, "hierarchical", 0.0)
    np.testing.assert_allclose(pooled.X, hierarchical.X, atol=1e-12)


def test_held_out_games_do_not_change_fitted_transforms(config):
    rng = np.random.default_rng(1)
    messages = pd.DataFrame(
        {
            "game_id": [1] * 30 + [2] * 30,
            "absolute_message_index": [i % 30 for i in range(60)],
            "speakers": "A",
            "receivers": "B",
            "years": [1901 + i % 3 for i in range(60)],
            "seasons": ["Spring" if i % 2 else "Fall" for i in range(60)],
        }
    )
    vectors = rng.normal(size=(60, 6))
    valid = np.ones(60, bool)
    a = prepare_fold(
        Observations(messages, vectors, valid), (1,), (2,), config
    )
    changed = messages.copy()
    changed.loc[30:, "years"] = 2500
    shifted = vectors.copy()
    shifted[30:] = shifted[30:] * 100 + 70
    b = prepare_fold(Observations(changed, shifted, valid), (1,), (2,), config)
    np.testing.assert_allclose(
        a.projection.components_, b.projection.components_
    )
    np.testing.assert_allclose(a.context_coefficients, b.context_coefficients)
    np.testing.assert_allclose(a.residuals[:30], b.residuals[:30])
    with pytest.raises(ValueError):
        prepare_fold(
            Observations(messages, vectors, valid), (1, 2), (2,), config
        )


def test_coefficient_posterior_matches_direct_gaussian(config):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(20, 2, 2))
    y = x @ np.array([0.2, -0.1]) + rng.normal(0, 0.5, size=(20, 2))
    trials = Trials(
        np.arange(20),
        x,
        y,
        np.zeros_like(y),
        ("phi", "kappa"),
        pd.DataFrame(),
        {},
    )
    posterior = fit_coefficients(trials, config, noise_sd=0.5)
    xf, yf = x.reshape(40, 2), y.ravel()
    covariance = np.eye(40) * 0.5**2 + xf @ (np.eye(2) * 0.5**2) @ xf.T
    chol = np.linalg.cholesky(covariance)
    direct = -0.5 * (
        40 * np.log(2 * np.pi)
        + 2 * np.log(np.diag(chol)).sum()
        + yf @ np.linalg.solve(covariance, yf)
    )
    assert posterior.log_evidence == pytest.approx(direct, abs=1e-9)
    result = predict(trials, posterior)
    assert np.isfinite(result["log_score"]).all()
    assert (result["predictive_sd"] > 0).all()


def test_estimated_noise_maximizes_evidence(config):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(200, 2, 2))
    y = x @ np.array([0.2, -0.1]) + rng.normal(0, 0.7, size=(200, 2))
    trials = Trials(
        np.arange(200),
        x,
        y,
        np.zeros_like(y),
        ("phi", "kappa"),
        pd.DataFrame(),
        {},
    )
    best = fit_coefficients(trials, config)
    assert best.noise_sd == pytest.approx(0.7, abs=0.05)
    for factor in (0.98, 1.02):
        other = fit_coefficients(
            trials, config, noise_sd=best.noise_sd * factor
        )
        assert other.log_evidence < best.log_evidence


def test_posterior_means_depend_only_on_ratios_to_input_noise():
    # r 乘以 c：W、S 除以 c，v0、tau² 乘以 c，后验均值不变
    weights = np.array([2.0, 5.0, 0.0])
    sums = np.array([[1.0, -0.5], [2.0, 0.3], [0.0, 0.0]])
    b = np.array([0.2, -0.1])
    for model in ("fully_pooled", "partner_only", "hierarchical"):
        a = moments(weights, sums, b, 1, model, 0.3, 0.05)
        c = 7.0
        scaled = moments(weights / c, sums / c, b, 1, model, 0.3 * c, 0.05 * c)
        np.testing.assert_allclose(a[0], scaled[0])
        np.testing.assert_allclose(a[1], scaled[1])


def test_belief_grid_searches_only_the_hyperparameters_that_matter():
    config = ExperimentConfig(
        shared_prior_variance_grid=(0.1, 1.0), tau2_grid=(0.0, 1.0, 10.0)
    )
    assert belief_grid(config, "baseline") == [{}]
    assert belief_grid(config, "partner_only") == [{"v0": 0.1}, {"v0": 1.0}]
    assert belief_grid(config, "fully_pooled") == [{"v0": 0.1}, {"v0": 1.0}]
    assert len(belief_grid(config, "hierarchical")) == 6
    both = replace(config, belief_input="both", models=("fully_pooled",))
    assert len(belief_grid(both, "fully_pooled")) == 4
    with pytest.raises(ValueError):
        replace(config, belief_input="both").validate()


def test_both_inputs_keep_received_and_unseen_beliefs_apart(example, config):
    messages, values = example
    both = replace(config, belief_input="both", models=("fully_pooled",))
    a = replay(messages, values, both, "fully_pooled")
    assert a.names == ("phi", "kappa", "rho", "rho_unseen")
    i = position(a, 9)
    received, unseen = a.names.index("rho"), a.names.index("rho_unseen")
    # 改 P 收到的 B → P（第 8 条）：只有收信的信念变
    changed = values.copy()
    changed[8] = [5, -5]
    b = replay(messages, changed, both, "fully_pooled")
    assert not np.allclose(a.X[i, :, received], b.X[i, :, received])
    np.testing.assert_array_equal(a.X[i, :, unseen], b.X[i, :, unseen])
    # 改 P 没看到的 Z → B（第 5 条）：只有未见消息的信念变
    altered = values.copy()
    altered[5] = [-100, 300]
    c = replay(messages, altered, both, "fully_pooled")
    np.testing.assert_array_equal(a.X[i, :, received], c.X[i, :, received])
    assert not np.allclose(a.X[i, :, unseen], c.X[i, :, unseen])


def test_simulation_and_refit_see_the_same_history(example, config):
    messages, values = example
    truth = {"phi": 0.3, "kappa": 0.1, "rho": 0.2}
    generated = replay(
        messages,
        values,
        config,
        simulate_coefficients=truth,
        simulation_noise_sd=0.2,
        seed=4,
    )
    refitted = replay(messages, generated.generated_residuals, config)
    np.testing.assert_allclose(generated.X, refitted.X)
    np.testing.assert_allclose(generated.Y, refitted.Y)


def test_config_from_json():
    config = ExperimentConfig.from_dict(
        {"tau2_grid": [0, 1], "models": ["baseline", "hierarchical"]}
    )
    assert config.tau2_grid == (0, 1) and config.models == (
        "baseline",
        "hierarchical",
    )
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"verify_data_hashes": True})
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"models": ["imitation"]})


def test_paired_by_game_uses_games_as_units():
    per_game = pd.DataFrame(
        {
            "model": ["a"] * 3 + ["b"] * 3,
            "split": "test",
            "game_id": [1, 2, 3] * 2,
            "mean_log_score": [1.0, 2.0, 3.0, 0.0, 1.0, 2.0],
        }
    )
    result = paired_by_game(per_game, "a", "b")
    assert result["games"] == 3
    assert result["mean"] == pytest.approx(1.0)
    assert result["games_positive"] == 3
    # 8 种符号组合里只有全正和全负的均值绝对值达到 1
    assert result["p_sign_flip"] == pytest.approx(2 / 8)
    assert result["se"] == pytest.approx(0.0)


def test_input_means_follow_the_sources(example, config):
    messages, values = example
    trials = replay(messages, values, config)
    i = position(trials, 9)
    # P → B 之前：B 发来第 2、8 条，A 发来第 0、4 条
    np.testing.assert_allclose(
        trials.traces["partner_input_mean"][i], [0.1, 0.65]
    )
    np.testing.assert_allclose(
        trials.traces["others_input_mean"][i], [1.5, 0.0]
    )


def test_fold_runs_end_to_end_on_synthetic_messages():
    rng = np.random.default_rng(5)
    players = np.array(["A", "B", "C"])
    rows = []
    for game in (1, 2):
        for t in range(150):
            sender, receiver = rng.choice(players, 2, replace=False)
            rows.append((game, t, sender, receiver, 1901 + t // 50))
    messages = pd.DataFrame(
        rows,
        columns=[
            "game_id",
            "absolute_message_index",
            "speakers",
            "receivers",
            "years",
        ],
    )
    messages["seasons"] = np.where(messages.index % 2, "Spring", "Fall")
    vectors = rng.normal(size=(len(messages), 6))
    observations = Observations(
        messages, vectors, np.ones(len(messages), bool)
    )
    config = ExperimentConfig(
        n_components=2,
        calibration_messages=3,
        self_history_window=3,
        shared_prior_variance_grid=(0.1, 1.0),
        tau2_grid=(0.0, 1.0),
    )
    result = run_fold(observations, config, test_games=(2,))
    test = result.comparison.query("split == 'test'")
    assert sorted(test["model"]) == sorted(config.models)
    assert result.models["hierarchical"].hyperparameters["v0"] in (0.1, 1.0)
    directions = direction_check(result)
    assert set(directions["direction"]) == {"other_sources", "same_source"}
    assert (directions["game_id"] == 2).all()
    assert np.isfinite(directions["mean_projection"]).all()
