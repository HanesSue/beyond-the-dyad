import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from beyond_the_dyad import rewrites
from beyond_the_dyad.cognitive import (
    estimation,
    learner,
    observations,
    replay,
    signatures,
    simulation,
)
from beyond_the_dyad.exposure import structure

A, B, C, D = 0, 1, 2, 3


def t(values):
    return torch.as_tensor(values, dtype=torch.float64)


def evidence(counts, r=1.0):
    """来源 → 条数，r 相同时的 W（7 × 1）。"""
    W = torch.zeros((7, 1), dtype=torch.float64)
    for source, n in counts.items():
        W[source] = n / r
    return W


def shift_of_theta_b(W, shifted, c, V=2.0):
    """被移动的来源的平均风格都加 1 时，θ̂_B 的变化。"""
    S = torch.zeros_like(W)
    for source in shifted:
        S[source] = W[source]
    _, theta, _, _ = learner.posterior(W, S, t([0.0]), B, c, t([V]))
    return float(theta[0])


# ---- 学习者：论文中的数值例子 ----


@pytest.mark.parametrize(("c", "expected"), [(0, 0), (0.5, 0.075), (1, 0.46)])
def test_paper_example(c, expected):
    W = evidence({A: 3, B: 3})
    assert shift_of_theta_b(W, [A], c) == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize(
    ("c", "expected"),
    [
        (0, (0, 0, 0, 0, 0)),
        (0.5, (0.429, 0.167, 0.075, 0.026, 0.009)),
        (1, (0.857, 0.667, 0.462, 0.222, 0.090)),
    ],
)
def test_transfer_decays_with_evidence_from_b(c, expected):
    for n_b, value in zip((0, 1, 3, 10, 30), expected, strict=True):
        W = evidence({A: 3, B: n_b})
        T = learner.transfer(W, A, B, c, t([2.0]), rho=1.0)
        assert float(T[0]) == pytest.approx(value, abs=0.0006)
        # 迁移系数就是 A 的平均风格移动一个单位时 θ̂_B 的变化
        assert shift_of_theta_b(W, [A], c) == pytest.approx(float(T[0]))


def test_only_b_has_data():
    W = evidence({B: 4}, r=0.7)
    S = W * 0.9
    values = [
        float(learner.posterior(W, S, t([0.0]), B, c, t([1.5]))[1][0])
        for c in (0, 0.2, 0.5, 0.8, 1)
    ]
    assert np.allclose(values, values[0])
    WB = float(W[B, 0])
    assert values[0] == pytest.approx(1.5 * WB / (1 + 1.5 * WB) * 0.9)


def test_limits():
    W = evidence({A: 2, B: 3, C: 5})
    S = W * t(np.random.default_rng(0).normal(size=(7, 1)))
    b, V = t([0.3]), t([0.8])
    _, theta0, _, _ = learner.posterior(W, S, b, B, 0, V)
    assert float(theta0) == pytest.approx(
        float((b / V + S[B]) / (1 / V + W[B]))
    )
    g1, theta1, kappa1, _ = learner.posterior(W, S, b, B, 1, V)
    pooled = float((b / V + S.sum(0)) / (1 / V + W.sum(0)))
    assert float(theta1) == pytest.approx(pooled)
    assert float(g1) == pytest.approx(pooled)
    assert float(kappa1) == pytest.approx(1)


def test_posterior_broadcasts_over_observations_and_c():
    rng = np.random.default_rng(1)
    W = t(rng.uniform(0, 4, size=(5, 7, 3)))
    S = t(rng.normal(size=(5, 7, 3)))
    b = t(rng.normal(size=(5, 3)))
    source = torch.arange(5)
    V = t([0.5, 1.0, 2.0])
    g, theta, _, _ = learner.posterior(W, S, b, source, 0.4, V)
    for i in range(5):
        gi, ti, _, _ = learner.posterior(W[i], S[i], b[i], i, 0.4, V)
        assert torch.allclose(g[i], gi)
        assert torch.allclose(theta[i], ti)
    # c 带一个批量维（剖面网格或模拟世界）
    cs = t([0.0, 0.4, 1.0])[:, None]
    _, batched, _, _ = learner.posterior(W, S, b, source, cs, V[None, None])
    assert torch.allclose(batched[1], theta)


# ---- 回放 ----


def toy_messages(rows, seasons=None):
    return pd.DataFrame(
        {
            "game_id": 1,
            "speakers": [s for s, _ in rows],
            "receivers": [r for _, r in rows],
            "years": 1901,
            "seasons": seasons or "Spring",
        }
    )


def test_replay_accumulates_evidence_with_decay():
    rows = [
        ("austria", "england"),  # 0：A 的第 1 条
        ("england", "austria"),  # 1：B → A
        ("france", "austria"),  # 2：C → A
        ("austria", "england"),  # 3：写给 B，但最近收信来自 C
        ("england", "austria"),  # 4：B → A
        ("austria", "england"),  # 5：直接回复 B
        ("austria", "france"),  # 6：写给 C，但最近收信来自 B
    ]
    seasons = ["Spring"] * 3 + ["Fall"] * 4
    rep = replay.replay(toy_messages(rows, seasons), gammas=(1.0, 0.5))
    x = t(np.arange(len(rows), dtype=float)[:, None])
    r = torch.full_like(x, 0.5)
    eng = replay.COUNTRIES.index("england")
    fra = replay.COUNTRIES.index("france")
    W, S = replay.evidence(rep, x, r)
    # 第 5 条之前：从 B 收到第 1、4 条，从 C 收到第 2 条
    assert float(W[5, eng, 0]) == pytest.approx(4)
    assert float(S[5, eng, 0]) == pytest.approx((1 + 4) / 0.5)
    assert float(W[5, fra, 0]) == pytest.approx(2)
    assert rep.counts[5].tolist() == [0, 2, 1, 0, 0, 0, 0]
    # γ = 0.5：每收到一条，已有证据减半
    W, _ = replay.evidence(rep, x, r, gamma_index=1)
    assert float(W[5, eng, 0]) == pytest.approx(2 * 0.5**2 + 2)
    assert float(W[5, fra, 0]) == pytest.approx(2 * 0.5)
    assert rep.reply.tolist() == [False, True, False, False, True, True, False]
    assert rep.last[5] == 4
    assert rep.rank.tolist() == [0, 0, 0, 1, 1, 2, 3]
    # 第 1 条回应了 A 的第 0 条；第 2 条发出时 A 还没给 C 写过信
    assert rep.unprompted.tolist() == [True, False, True] + [False] * 4
    assert rep.written.tolist() == [False] * 3 + [True] * 3 + [False]
    # 2 × 收到过收信人的消息 + 给收信人写过信
    assert rep.stage.tolist() == [0, 2, 0, 3, 3, 3, 2]
    assert rep.opening.tolist() == [True] * 3 + [False] * 4
    # 未受提示的输入流只保留第 2 条
    W, _ = replay.evidence(rep, x, r, stream="unprompted")
    assert float(W[5, eng, 0]) == 0
    assert float(W[5, fra, 0]) == pytest.approx(2)


def test_unseen_inputs_never_involve_p_j_or_b():
    rows = [
        ("germany", "italy"),  # 0：与 A、B、C 都无关
        ("austria", "england"),  # 1
        ("france", "austria"),  # 2：C → A，未见版本用第 0 条代替
        ("england", "austria"),  # 3
        ("austria", "england"),  # 4：观测
    ]
    rep = replay.replay(toy_messages(rows), gammas=(1.0, 0.5), unseen=True)
    x = t([[10.0], [0.0], [1.0], [2.0], [0.0]])
    r = torch.ones_like(x)
    fra = replay.COUNTRIES.index("france")
    eng = replay.COUNTRIES.index("england")
    _, S = replay.evidence(rep, x, r)
    _, U = replay.evidence(rep, x, r, stream="unseen")
    assert float(S[4, fra, 0]) == 1
    assert float(U[4, fra, 0]) == 10
    # 来自 B 的证据保持真实
    assert float(U[4, eng, 0]) == float(S[4, eng, 0]) == 2
    # 未见输入与真实输入按同样的 γ 衰减：第 3 条到达时减半
    _, S = replay.evidence(rep, x, r, gamma_index=1)
    _, U = replay.evidence(rep, x, r, gamma_index=1, stream="unseen")
    assert float(S[4, fra, 0]) == pytest.approx(0.5)
    assert float(U[4, fra, 0]) == pytest.approx(5)


def test_replay_matches_exposure_structure(messages):
    rep = replay.replay(messages)
    table = structure(messages)
    rows = np.arange(rep.n)
    from_b = rep.counts[rows, rep.source]
    assert rep.n == len(messages)
    assert from_b.tolist() == table["n_from_recipient"].tolist()
    assert (rep.counts.sum(1) - from_b).tolist() == table[
        "n_from_others"
    ].tolist()
    assert rep.rank.tolist() == table["n_sent_before"].tolist()
    data = estimation.Data(
        rep, t(np.zeros((rep.n, 1))), t(np.ones((rep.n, 1)))
    )
    early = estimation.observed(data, estimation.SETTINGS["early"])
    assert int(early.sum()) == 16354
    assert int(rep.opening.sum()) == 1995
    assert int(rep.unprompted.sum()) == 306
    # 每个有向对的第一条消息：484 个有向对
    assert int((~rep.written).sum()) == 484


# ---- 估计 ----


def toy_corpus(n_games=6, per_game=1200, seed=0):
    rng = np.random.default_rng(seed)
    countries = np.array(replay.COUNTRIES)
    frames = []
    for game in range(n_games):
        senders = rng.integers(0, 7, per_game)
        recipients = (senders + rng.integers(1, 7, per_game)) % 7
        phase = np.arange(per_game) * 10 // per_game
        frames.append(
            pd.DataFrame(
                {
                    "game_id": game,
                    "speakers": countries[senders],
                    "receivers": countries[recipients],
                    "years": 1901 + phase // 2,
                    "seasons": np.where(phase % 2, "Fall", "Spring"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def toy_truth(rep, c, rho, k=2, seed=0):
    rng = np.random.default_rng(seed)
    return simulation.Truth(
        c=c,
        rho=rho,
        eta=0.0,
        phi=1.0,
        V=np.full(k, 1.0),
        baselines=rng.normal(size=(rep.n_players, k)),
    )


@pytest.fixture(scope="module")
def toy_replay():
    return replay.replay(toy_corpus(), unseen=True)


@pytest.mark.parametrize("c_true", [0.0, 1.0])
def test_estimation_recovers_parameters_on_toy_corpus(toy_replay, c_true):
    rep = toy_replay
    r = np.ones((rep.n, 2))
    truth = toy_truth(rep, c_true, 0.6)
    x = simulation.generate(rep, r, truth, n_worlds=4, seed=1)
    data = estimation.Data(rep, x, t(r))
    fit = estimation.estimate(data, estimation.SETTINGS["player"])
    assert fit.c.mean().item() == pytest.approx(c_true, abs=0.2)
    assert fit.rho.mean().item() == pytest.approx(0.6, abs=0.15)
    assert fit.profile.shape == (4, len(estimation.C_GRID))


def test_batched_weights_match_separate_fits(toy_replay):
    rep = toy_replay
    r = np.ones((rep.n, 2))
    x = simulation.generate(rep, r, toy_truth(rep, 0.5, 0.4), 1, seed=2)[0]
    data = estimation.Data(rep, x, t(r))
    weights = t(estimation.game_draws(data.n_games, 3, seed=3))
    setting = estimation.SETTINGS["cell"]
    batched = estimation.estimate(data, setting, weights)
    for i in range(3):
        single = estimation.estimate(data, setting, weights[i])
        assert float(batched.c[i]) == pytest.approx(float(single.c))
        assert float(batched.rho[i]) == pytest.approx(float(single.rho))


def test_fixed_effects_are_absorbed(toy_replay):
    rep = toy_replay
    data = estimation.Data(
        rep, t(np.zeros((rep.n, 2))), t(np.ones((rep.n, 2)))
    )
    rng = np.random.default_rng(4)
    cell_effect = t(rng.normal(size=(rep.cell.max() + 1, 2)))[rep.cell]
    # 关系阶段的截距每个特征不同
    stage_effect = t(3 * rng.normal(size=(4, 2)))[rep.stage]
    effect = cell_effect + stage_effect
    # 预测量与两组截距都相关，不吸收截距就有偏
    u = (t(rng.normal(size=(rep.n, 2))) + effect)[..., None]
    z = 0.7 * u[..., 0] + effect
    ones = torch.ones(rep.n, dtype=torch.float64)
    settings = {
        "cell": estimation.SETTINGS["cell"],
        "player": estimation.SETTINGS["player"],
        "no stage": estimation.Setting("full", ("cell",), False),
    }
    for name, setting in settings.items():
        beta, *_ = estimation.regression(data, z, u, ones, setting)
        # 两组截距只有 cell 设置能完全吸收
        assert (float(beta[0]) == pytest.approx(0.7)) == (name == "cell")


def test_environment_correlation_on_constructed_pairs():
    # 每个 P 的伙伴偏离 = 共享部分 + 独立部分，c_env = 共享方差 / 总方差
    rng = np.random.default_rng(6)
    n_players = 4000
    shared = rng.normal(scale=np.sqrt(0.3), size=(n_players, 1, 1))
    own = rng.normal(scale=np.sqrt(0.7), size=(n_players, 7, 1))
    W = np.full((n_players, 7, 1), 1e6)
    W[:, 0] = 0  # 每人只有 6 个伙伴
    data = estimation.Data(None, t(np.zeros((1, 1))), t(np.ones((1, 1))))
    data._cache[(0, "pair")] = (t(W), t(W * (shared + own)))
    base = estimation.Baselines(
        t(np.zeros((n_players, 1))), t(np.zeros((n_players, 1)))
    )
    V = estimation.total_variance(data, base)
    assert float(V[0]) == pytest.approx(1.0, abs=0.05)
    env = estimation.environment_correlation(data, base, V)
    assert float(env) == pytest.approx(0.3, abs=0.03)


# ---- 模拟与行为特征 ----


def test_persistence_is_recovered_from_own_messages(toy_replay):
    rep = toy_replay
    r = np.full((rep.n, 2), 0.5)
    truth = dataclasses.replace(
        toy_truth(rep, 0.0, 0.0),
        persistence=np.array([0.4, 0.4]),
        length=2.0,
    )
    x = simulation.generate(rep, r, truth, n_worlds=8, seed=5)
    lags = simulation.LAGS
    cov = simulation.own_covariance(
        rep, x.numpy(), r, truth.baselines, lags
    ).mean(0)
    expected = 0.4 * np.exp(-np.asarray(lags) / 2.0)
    assert cov.mean(-1) == pytest.approx(expected, abs=0.03)
    variance, length = simulation.calibrate_persistence(cov, lags)
    assert length == pytest.approx(2.0, abs=0.4)
    assert variance == pytest.approx([0.4, 0.4], abs=0.08)


def test_first_contact_signature_separates_learners(toy_replay):
    rep = toy_replay
    r = np.ones((rep.n, 2))
    values = {}
    for c in (0.0, 1.0):
        x = simulation.generate(rep, r, toy_truth(rep, c, 0.8), 4, seed=6)
        data = estimation.Data(rep, x, t(r))
        base = estimation.baselines(data, estimation.SETTINGS["player"])
        values[c] = signatures.statistics(data, base)["evidence"][:, 0]
    # 伙伴特异的学习者在单元内反而偏负：同一单元里写给已有证据的
    # 对象的消息向各自对象靠拢，首次接触的消息相对它们偏离 d_O
    assert values[0.0].max().item() < 0.05
    assert values[1.0].min().item() > 0.2


def test_empty_evidence_bins_are_missing(toy_replay):
    rep = toy_replay
    r = np.ones((rep.n, 2))
    x = simulation.generate(rep, r, toy_truth(rep, 1.0, 0.5), 1, seed=7)[0]
    data = estimation.Data(rep, x, t(r))
    base = estimation.baselines(data, estimation.SETTINGS["player"])
    stats = signatures.statistics(data, base, t(rep.opening))
    from_b = rep.counts[np.arange(rep.n), rep.source][rep.opening]
    present = [
        (np.digitize(from_b, signatures.EVIDENCE_EDGES) - 1 == k).any()
        for k in range(len(signatures.EVIDENCE_EDGES))
    ]
    assert torch.isfinite(stats["evidence"]).tolist() == present


# ---- 观测 ----


def test_noise_grows_as_opportunities_shrink():
    rng = np.random.default_rng(7)
    n = 4000
    messages = pd.DataFrame(
        {
            "game_id": 1,
            "speakers": rng.choice(["a", "b", "c", "d"], size=n),
            "years": 1901,
            "seasons": "Spring",
        }
    )
    opportunities = rng.integers(1, 30, size=(n, 1))
    counts = rng.binomial(opportunities, 0.2)
    obs = observations.from_counts(
        messages, counts, opportunities, ["F"], np.full(n, 10), "toy"
    )
    by_n = pd.Series(obs.r[:, 0]).groupby(opportunities[:, 0]).mean()
    assert by_n.is_monotonic_decreasing
    # 纯二项数据：r ≈ π(1 − π) / (n s²)
    s2 = obs.details["features"]["F"]["scale"] ** 2
    assert by_n[1] == pytest.approx(0.16 / s2, rel=0.1)


def test_merge_follows_predefined_partners():
    rng = np.random.default_rng(8)
    n = 3000
    players = rng.choice(list("abcdefghij"), size=n)
    rate = pd.Series(rng.uniform(0.1, 0.5, 10), index=list("abcdefghij"))
    opportunities = np.full((n, 2), 10)
    counts = np.column_stack(
        [
            rng.binomial(10, rate[players].to_numpy()),
            np.zeros(n, dtype=int),  # 从不出现：命中率为 0
        ]
    )
    c, _, names, record = observations.merge(
        counts, opportunities, ["F08", "F07"], players
    )
    assert names == ["F08+F07"]
    assert c[:, 0].tolist() == counts.sum(1).tolist()
    assert record["screen"]["F07"]["hit_rate"] == 0


# ---- 配对改写 ----


def test_rewrite_validation_separates_style_from_content():
    original = rewrites.rates(
        [
            "I think we should move together. Thanks!",
            "Maybe you could support me? I'd appreciate it.",
            "We are not attacking you, I promise.",
        ]
    )
    rewritten = {
        "content": original.copy(),
        "formal": rewrites.rates(
            [
                "I believe that we should move together. Thank you.",
                "Perhaps you could support me? I would appreciate it.",
                "We are not attacking you. I promise.",
            ]
        ),
        "casual": rewrites.rates(
            [
                "i think we should move together lol thanks!!",
                "maybe u could support me? i'd appreciate it :)",
                "we're not attacking you i promise haha",
            ]
        ),
    }
    table = rewrites.validation(original, rewritten).set_index("feature")
    assert (table["content_change"].dropna() == 0).all()
    # 随意版本小写句首和缩约更多
    assert table.loc["F16", "casual_minus_formal"] > 0
    assert table.loc["F12", "casual_minus_formal"] > 0
