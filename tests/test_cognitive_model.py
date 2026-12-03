"""认知模型：后验公式、事件顺序、私信可见性、训练与留出的隔离、解析密度、模拟与重放一致。"""

import numpy as np
import pandas as pd
import pytest

from beyond_the_dyad.cognitive.beliefs import moments
from beyond_the_dyad.cognitive.config import ExperimentConfig
from beyond_the_dyad.cognitive.data import Observations, prepare_fold
from beyond_the_dyad.cognitive.regression import fit_coefficients, predict
from beyond_the_dyad.cognitive.replay import Trials, replay


@pytest.fixture
def config():
    return ExperimentConfig(
        n_components=2,
        calibration_messages=2,
        self_history_window=2,
        tau2_grid=(0.0, 1.0),
        output_noise_sd_grid=(1.0,),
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
    posterior = fit_coefficients(trials, 0.5, config)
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
