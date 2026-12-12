import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from beyond_the_dyad.cognitive import (
    estimation,
    learner,
    observations,
    replay,
    signatures,
    simulation,
)
from beyond_the_dyad.corpus import Corpus

A, B, C = "a", "b", "c"


def t(values):
    return torch.as_tensor(values, dtype=torch.float64)


def one_observation(counts, r=1.0):
    """单个观测的证据行：来源 → 条数，r 相同。收信人是 B。"""
    sources = list(counts)
    W = t([[counts[s] / r] for s in sources])
    row_obs = torch.zeros(len(sources), dtype=torch.int64)
    target = torch.tensor([sources.index(B) if B in sources else -1])
    return sources, W, row_obs, target


def theta_b(W, S, row_obs, target, c, V, b=0.0):
    _, theta, _, _ = learner.posterior(
        W, S, t([[b]]), row_obs, target, c, t([V])
    )
    return float(theta[0, 0])


def shift_of_theta_b(counts, shifted, c, V=2.0):
    """被移动的来源的平均风格都加 1 时，θ̂_B 的变化。"""
    sources, W, row_obs, target = one_observation(counts)
    S = W * t([[float(s in shifted)] for s in sources])
    return theta_b(W, S, row_obs, target, c, V)


# ---- 学习者：论文中的数值例子 ----


@pytest.mark.parametrize(("c", "expected"), [(0, 0), (0.5, 0.075), (1, 0.46)])
def test_paper_example(c, expected):
    value = shift_of_theta_b({A: 3, B: 3}, [A], c)
    assert value == pytest.approx(expected, abs=0.005)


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
        counts = {A: 3, B: n_b}
        _, W, row_obs, target = one_observation(counts)
        T = learner.transfer(W, row_obs, target, 1, c, t([2.0]), rho=1.0)
        assert float(T[0, 0]) == pytest.approx(value, abs=0.0006)
        # 迁移系数就是 A 的平均风格移动一个单位时 θ̂_B 的变化
        shift = shift_of_theta_b(counts, [A], c)
        assert shift == pytest.approx(float(T[0, 0]))


def test_only_b_has_data():
    _, W, row_obs, target = one_observation({B: 4}, r=0.7)
    S = W * 0.9
    values = [
        theta_b(W, S, row_obs, target, c, 1.5) for c in (0, 0.2, 0.5, 0.8, 1)
    ]
    assert np.allclose(values, values[0])
    WB = float(W[0, 0])
    assert values[0] == pytest.approx(1.5 * WB / (1 + 1.5 * WB) * 0.9)


def test_limits():
    sources, W, row_obs, target = one_observation({A: 2, B: 3, C: 5})
    S = W * t(np.random.default_rng(0).normal(size=(3, 1)))
    b, V = 0.3, 0.8
    own = sources.index(B)
    specific = theta_b(W, S, row_obs, target, 0, V, b)
    assert specific == pytest.approx(
        float((b / V + S[own]) / (1 / V + W[own]))
    )
    g, theta, kappa, _ = learner.posterior(
        W, S, t([[b]]), row_obs, target, 1, t([V])
    )
    pooled = float((b / V + S.sum(0)) / (1 / V + W.sum(0)))
    assert float(theta) == pytest.approx(pooled)
    assert float(g) == pytest.approx(pooled)
    assert float(kappa) == pytest.approx(1)


def test_posterior_sums_rows_within_each_observation():
    rng = np.random.default_rng(1)
    sizes = [3, 1, 4, 2]
    start = np.r_[0, np.cumsum(sizes)]
    row_obs = torch.as_tensor(np.repeat(np.arange(4), sizes))
    W = t(rng.uniform(0, 4, size=(10, 3)))
    S = t(rng.normal(size=(10, 3)))
    b = t(rng.normal(size=(4, 3)))
    target = torch.tensor([1, -1, 6, 8])
    V = t([0.5, 1.0, 2.0])
    g, theta, _, _ = learner.posterior(W, S, b, row_obs, target, 0.4, V)
    for i in range(4):
        rows = slice(start[i], start[i + 1])
        own = int(target[i]) - start[i] if target[i] >= 0 else -1
        gi, ti, _, _ = learner.posterior(
            W[rows],
            S[rows],
            b[i : i + 1],
            torch.zeros(sizes[i], dtype=torch.int64),
            torch.tensor([own]),
            0.4,
            V,
        )
        assert torch.allclose(g[i], gi[0])
        assert torch.allclose(theta[i], ti[0])
    # c 带一个批量维（剖面网格或模拟世界）
    cs = t([0.0, 0.4, 1.0])
    _, batched, _, _ = learner.posterior(W, S, b, row_obs, target, cs, V)
    assert torch.allclose(batched[1], theta)


# ---- 回放 ----


def toy_corpus(rows, times=None, learners=None, window=10**9):
    n = len(rows)
    messages = pd.DataFrame(
        {
            "world": "w",
            "sender": [s for s, _ in rows],
            "recipient": [r for _, r in rows],
            "time": np.arange(n) if times is None else times,
            "period": "1",
            "context": "1",
            "thread": "",
            "text": "x",
            "masked": "x",
        }
    )
    people = {p for row in rows for p in row} if learners is None else learners
    return Corpus(
        "toy", messages, frozenset(("w", p) for p in people), "world", window
    )


def row_of(rep, obs, source):
    """观测 obs 中来源 source 的证据行。"""
    rows = np.arange(rep.row_start[obs], rep.row_start[obs + 1])
    index = rep.persons.index[rep.persons["person"] == source][0]
    sources = rep.sender[rep.edge[rep.row_edge[rows]]]
    return int(rows[sources == index][0])


def test_replay_accumulates_evidence_with_decay():
    rows = [
        (A, B),  # 0：A 的第 1 条
        (B, A),  # 1：B → A
        (C, A),  # 2：C → A
        (A, B),  # 3：写给 B，但最近收信来自 C
        (B, A),  # 4：B → A
        (A, B),  # 5：直接回复 B
        (A, C),  # 6：写给 C，但最近收信来自 B
    ]
    rep = replay.replay(toy_corpus(rows), gammas=(1.0, 0.5))
    x = t(np.arange(len(rows), dtype=float)[:, None])
    r = torch.full_like(x, 0.5)
    W, S = replay.evidence(rep, x, r)
    # 第 5 条之前：从 B 收到第 1、4 条，从 C 收到第 2 条
    from_b, from_c = row_of(rep, 5, B), row_of(rep, 5, C)
    assert rep.target[5] == from_b
    assert float(W[from_b, 0]) == pytest.approx(4)
    assert float(S[from_b, 0]) == pytest.approx((1 + 4) / 0.5)
    assert float(W[from_c, 0]) == pytest.approx(2)
    assert rep.received.tolist() == [0, 1, 0, 2, 2, 3, 3]
    assert rep.heard.tolist() == [0, 1, 0, 1, 2, 2, 1]
    # γ = 0.5：每收到一条，已有证据减半
    W, _ = replay.evidence(rep, x, r, gamma_index=1)
    assert float(W[from_b, 0]) == pytest.approx(2 * 0.5**2 + 2)
    assert float(W[from_c, 0]) == pytest.approx(2 * 0.5)
    assert rep.reply.tolist() == [False, True, False, False, True, True, False]
    assert rep.last[5] == 4
    # 第 1 条回应了 A 的第 0 条；第 2 条发出时 A 还没给 C 写过信
    unprompted = rep.edge_unprompted[rep.edge_of]
    assert unprompted.tolist() == [True, False, True] + [False] * 4
    assert rep.written.tolist() == [False] * 3 + [True] * 3 + [False]
    # 2 × 收到过收信人的消息 + 给收信人写过信
    assert rep.stage.tolist() == [0, 2, 0, 3, 3, 3, 2]
    # 未受提示的输入流只保留第 2 条
    W, _ = replay.evidence(rep, x, r, stream="unprompted")
    assert float(W[from_b, 0]) == 0
    assert float(W[from_c, 0]) == pytest.approx(2)


def test_unseen_inputs_are_the_sources_messages_to_others():
    rows = [
        (C, "d"),  # 0：C 写给别人
        (A, B),  # 1
        (C, A),  # 2：未见版本是第 0 条
        (C, A),  # 3：上一条写给 A，往前找到第 0 条，但超出窗口
        (B, A),  # 4：B 此前没有写给别人的消息
        (A, B),  # 5：观测
    ]
    times = np.array([0, 10, 20, 30, 40, 50])
    rep = replay.replay(toy_corpus(rows, times, window=25), gammas=(1.0, 0.5))
    assert rep.edge_unseen[rep.edge_of[[2, 3, 4]]].tolist() == [0, -1, -1]
    x = t([[10.0], [0.0], [1.0], [3.0], [2.0], [0.0]])
    r = torch.ones_like(x)
    from_b, from_c = row_of(rep, 5, B), row_of(rep, 5, C)
    W, S = replay.evidence(rep, x, r)
    WU, U = replay.evidence(rep, x, r, stream="unseen")
    assert float(S[from_c, 0]) == 4
    assert (float(WU[from_c, 0]), float(U[from_c, 0])) == (1, 10)
    # 来自 B 的证据保持真实
    assert float(U[from_b, 0]) == float(S[from_b, 0]) == 2
    # 未见输入与真实输入按同样的 γ 衰减
    _, S = replay.evidence(rep, x, r, gamma_index=1)
    _, U = replay.evidence(rep, x, r, gamma_index=1, stream="unseen")
    assert float(S[from_c, 0]) == pytest.approx(0.5 * (0.5 * 1 + 3))
    assert float(U[from_c, 0]) == pytest.approx(0.5 * (0.5 * 10))


def test_only_learners_are_observed_and_replayed():
    rows = [(A, B), (B, A), (C, B), (B, C), (A, B)]
    rep = replay.replay(toy_corpus(rows, learners={A}))
    assert rep.observed.tolist() == [True, False, False, False, True]
    # 只有发给学习者的消息是边
    assert rep.edge.tolist() == [1]
    assert rep.heard[4] == 1
    assert (rep.cluster >= 0).tolist() == rep.observed.tolist()


def test_replay_structure_on_diplomacy(diplomacy):
    rep = replay.replay(diplomacy)
    assert rep.observed.all()
    assert (len(rep.row_obs), len(rep.edge), len(rep.stream_person)) == (
        96503,
        17289,
        484,
    )
    # 每个有向对的第一条消息：484 个有向对
    assert int((~rep.written).sum()) == 484
    assert int(rep.reply.sum()) == 6876
    assert int(rep.edge_unprompted.sum()) == 306
    assert np.bincount(rep.stage).tolist() == [246, 60, 238, 16745]
    # 从 B 收到的条数等于此前 B → P 的消息数
    m = diplomacy.messages
    key = m["world"] + "|" + m["sender"] + ">" + m["recipient"]
    back = m["world"] + "|" + m["recipient"] + ">" + m["sender"]
    sent, expected = {}, []
    for k, k_back in zip(key, back, strict=True):
        expected.append(sent.get(k_back, 0))
        sent[k] = sent.get(k, 0) + 1
    assert rep.heard.tolist() == expected


@pytest.mark.enron
def test_replay_structure_on_enron(enron_corpus):
    rep = replay.replay(enron_corpus)
    assert int(rep.observed.sum()) == 40980
    assert (len(rep.row_obs), len(rep.edge), len(rep.stream_person)) == (
        2200208,
        27036,
        6046,
    )
    assert int((~rep.written).sum()) == 12100
    assert int(rep.edge_unprompted.sum()) == 4868
    assert int((rep.edge_unseen >= 0).sum()) == 10286


# ---- 估计 ----


def random_corpus(n_worlds=6, per_world=1200, persons=7, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for world in range(n_worlds):
        senders = rng.integers(0, persons, per_world)
        recipients = (senders + rng.integers(1, persons, per_world)) % persons
        phase = (np.arange(per_world) * 10 // per_world).astype(str)
        frames.append(
            pd.DataFrame(
                {
                    "world": str(world),
                    "sender": [f"p{s}" for s in senders],
                    "recipient": [f"p{r}" for r in recipients],
                    "time": np.arange(per_world),
                    "period": phase,
                    "context": phase,
                    "thread": "",
                    "text": "x",
                    "masked": "x",
                }
            )
        )
    messages = pd.concat(frames, ignore_index=True)
    learners = frozenset(
        zip(messages["world"], messages["sender"], strict=True)
    )
    return Corpus("random", messages, learners, "world", 10**9)


def toy_truth(rep, c, rho, k=2, seed=0, gamma=1.0):
    rng = np.random.default_rng(seed)
    return simulation.Truth(
        c=c,
        rho=rho,
        eta=0.0,
        phi=1.0,
        gamma=gamma,
        V=np.full(k, 1.0),
        baselines=rng.normal(size=(rep.n_persons, k)),
    )


@pytest.fixture(scope="module")
def toy_replay():
    return replay.replay(random_corpus(), gammas=(1.0, 0.8))


def simulate(rep, truth, n_worlds, seed, r=1.0):
    r = np.full((rep.n, len(truth.V)), r)
    x = simulation.generate(rep, np.zeros_like(r), r, truth, n_worlds, seed)
    return estimation.Data(rep, x, t(r))


@pytest.mark.parametrize("c_true", [0.0, 1.0])
def test_estimation_recovers_parameters(toy_replay, c_true):
    data = simulate(toy_replay, toy_truth(toy_replay, c_true, 0.6), 4, 1)
    fit = estimation.estimate(data, estimation.SETTINGS["person"])
    assert fit.c.mean().item() == pytest.approx(c_true, abs=0.2)
    assert fit.rho.mean().item() == pytest.approx(0.6, abs=0.15)
    assert fit.profile.shape == (4, len(estimation.C_GRID))


def test_memory_decay_is_recovered(toy_replay):
    truth = toy_truth(toy_replay, 1.0, 0.6, gamma=0.8)
    data = simulate(toy_replay, truth, 4, 2)
    best, _ = estimation.estimate_gamma(data, estimation.SETTINGS["person"])
    assert best.tolist() == [1, 1, 1, 1]


def test_batched_weights_match_separate_fits(toy_replay):
    data = simulate(toy_replay, toy_truth(toy_replay, 0.5, 0.4), 1, 3)
    data = estimation.Data(toy_replay, data.x[0], data.r)
    weights = t(estimation.cluster_draws(data.n_clusters, 3, seed=3))
    setting = estimation.SETTINGS["pair"]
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
    pair_effect = t(rng.normal(size=(rep.pair.max() + 1, 2)))[rep.pair]
    period_effect = t(rng.normal(size=(rep.period.max() + 1, 2)))[rep.period]
    # 关系阶段的截距每个特征不同
    stage_effect = t(3 * rng.normal(size=(4, 2)))[rep.stage]
    effect = pair_effect + period_effect + stage_effect
    # 预测量与三组截距都相关，不吸收截距就有偏
    u = (t(rng.normal(size=(rep.n, 2))) + effect)[..., None]
    z = 0.7 * u[..., 0] + effect
    ones = torch.ones(rep.n, dtype=torch.float64)
    settings = {
        "pair": estimation.SETTINGS["pair"],
        "period": estimation.SETTINGS["period"],
        "no stage": estimation.Setting(("pair", "period"), False),
    }
    for name, setting in settings.items():
        beta, *_ = estimation.regression(data, z, u, ones, setting)
        assert (float(beta[0]) == pytest.approx(0.7)) == (name == "pair")


def test_drift_absorbs_each_senders_context_intercepts(toy_replay):
    rep = toy_replay
    data = estimation.Data(
        rep, t(np.zeros((rep.n, 2))), t(np.ones((rep.n, 2)))
    )
    rng = np.random.default_rng(5)
    n_pc = rep.person_context.max() + 1
    assert n_pc > rep.n_persons
    pair_effect = t(rng.normal(size=(rep.pair.max() + 1, 2)))[rep.pair]
    drift = t(rng.normal(size=(n_pc, 2)))[rep.person_context]
    stage_effect = t(3 * rng.normal(size=(4, 2)))[rep.stage]
    effect = pair_effect + drift + stage_effect
    u = (t(rng.normal(size=(rep.n, 2))) + effect)[..., None]
    z = 0.7 * u[..., 0] + effect
    ones = torch.ones(rep.n, dtype=torch.float64)
    for name in ("pair", "drift"):
        setting = estimation.SETTINGS[name]
        beta, *_ = estimation.regression(data, z, u, ones, setting)
        assert (float(beta[0]) == pytest.approx(0.7)) == (name == "drift")


def test_total_variance_on_constructed_streams():
    # 每个流的平均偏离 = P 的共享部分 + 流自己的部分，证据极多
    rng = np.random.default_rng(6)
    n_persons, per = 4000, 6
    shared = rng.normal(scale=np.sqrt(0.3), size=(n_persons, 1, 1))
    own = rng.normal(scale=np.sqrt(0.7), size=(n_persons, per, 1))
    W = np.full((n_persons * per, 1), 1e6)
    S = W * (shared + own).reshape(-1, 1)
    rep = dataclasses.make_dataclass("Streams", ["stream_person"])(
        np.repeat(np.arange(n_persons), per)
    )
    data = estimation.Data(rep, t(np.zeros((1, 1))), t(np.ones((1, 1))))
    data._cache["pair"] = (t(W), t(S))
    base = estimation.Baselines(
        t(np.zeros((n_persons, 1))), t(np.zeros((n_persons, 1)))
    )
    V = estimation.total_variance(data, base, t(np.ones(n_persons)))
    assert float(V[0]) == pytest.approx(1.0, abs=0.05)


def test_predictive_score_prefers_the_generating_learner(toy_replay):
    data = simulate(toy_replay, toy_truth(toy_replay, 1.0, 0.6), 1, 5)
    data = estimation.Data(toy_replay, data.x[0], data.r)
    setting = estimation.SETTINGS["person"]
    scores = {
        model: estimation.predictive_score(data, setting, model)
        for model in ("none", "specific", "pooled")
    }
    assert scores["none"].shape == (6,)
    assert float(scores["pooled"].sum()) > float(scores["specific"].sum())
    assert float(scores["specific"].sum()) > float(scores["none"].sum())


# ---- 模拟与行为特征 ----


def test_persistence_is_recovered_from_own_messages(toy_replay):
    rep = toy_replay
    truth = toy_truth(rep, 0.0, 0.0).with_(
        persistence=np.array([0.4, 0.4]), length=2.0
    )
    data = simulate(rep, truth, 8, 7, r=0.5)
    lags = simulation.LAGS
    cov = simulation.own_covariance(
        rep, data.x.numpy(), data.r.numpy(), truth.baselines, lags
    ).mean(0)
    expected = 0.4 * np.exp(-np.asarray(lags) / 2.0)
    assert cov.mean(-1) == pytest.approx(expected, abs=0.03)
    variance, length = simulation.calibrate_persistence(cov, lags)
    assert length == pytest.approx(2.0, abs=0.4)
    assert variance == pytest.approx([0.4, 0.4], abs=0.08)


def test_non_learner_messages_keep_their_values():
    rows = [(B, A), (A, B), (C, A), (A, C), (B, A), (A, B)] * 20
    rep = replay.replay(toy_corpus(rows, learners={A}))
    x = np.arange(rep.n, dtype=float)[:, None]
    r = np.ones_like(x)
    out = simulation.generate(rep, x, r, toy_truth(rep, 1.0, 1.0, k=1), 2, 8)
    real = t(x[~rep.observed])
    assert torch.equal(out[0, ~rep.observed], real)
    assert torch.equal(out[1, ~rep.observed], real)
    assert not torch.allclose(out[0, rep.observed], out[1, rep.observed])


def statistics(data):
    obs_w, person_w = estimation.unit_weights(data)
    base = estimation.baselines(data, obs_w, person_w)
    nb = signatures.neighbors(data.rep)
    return signatures.statistics(data, base.b, nb, obs_w)


def test_signatures_separate_learners(toy_replay):
    values = {}
    for c in (0.0, 1.0):
        data = simulate(toy_replay, toy_truth(toy_replay, c, 0.8), 4, 9)
        values[c] = statistics(data)
    # 对象内的去均值使 O 和 lead 都略偏负（每局只有 7 人，窗口覆盖
    # 了大部分来信）。完全汇聚的学习者向此前收到的消息靠拢，伙伴
    # 特异的学习者对此前和此后收到的消息没有区别
    gap = {c: v["lead"]["O"] - v["lead"]["lead"] for c, v in values.items()}
    assert gap[0.0].abs().max().item() < 0.1
    assert gap[1.0].min().item() > 0.15
    # 首次接触时完全汇聚的学习者只能依靠其他人的消息
    first = {c: v["evidence"]["O|0"] for c, v in values.items()}
    assert first[0.0].max().item() < 0
    assert first[1.0].min().item() > 0.25


# ---- 观测 ----


def test_noise_grows_as_opportunities_shrink():
    rng = np.random.default_rng(7)
    n = 4000
    messages = pd.DataFrame(
        {
            "world": "w",
            "sender": rng.choice(["a", "b", "c", "d"], size=n),
            "context": "1",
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
    senders = rng.choice(list("abcdefghij"), size=n)
    rate = pd.Series(rng.uniform(0.1, 0.5, 10), index=list("abcdefghij"))
    opportunities = np.full((n, 2), 10)
    counts = np.column_stack(
        [
            rng.binomial(10, rate[senders].to_numpy()),
            np.zeros(n, dtype=int),  # 从不出现：命中率为 0
        ]
    )
    c, _, names, record = observations.merge(
        counts, opportunities, ["F08", "F07"], senders
    )
    assert names == ["F08+F07"]
    assert c[:, 0].tolist() == counts.sum(1).tolist()
    assert record["screen"]["F07"]["hit_rate"] == 0


def test_reliability_uses_only_senders_with_many_messages():
    rng = np.random.default_rng(9)
    # 20 个发信人各 40 条，比率差别大；500 个发信人各 2 条，比率相同
    many = np.repeat(np.arange(20), 40)
    few = 100 + np.repeat(np.arange(500), 2)
    rate = rng.uniform(0.1, 0.6, 20)
    counts = np.r_[rng.binomial(20, rate[many]), rng.binomial(20, 0.3, 1000)]
    value = observations.split_half_reliability(
        counts, np.full(len(counts), 20), np.r_[many, few]
    )
    assert value > 0.9


def test_transfer_of_input_allocations():
    # 论文的例子：A 有 3 条，B 有 3 条，V = 2
    for c, expected in ((0.5, 0.075), (1.0, 0.462)):
        T = learner.transfer_of(3, [3], 1.0, c, [2.0])
        assert float(T[0]) == pytest.approx(expected, abs=0.001)
    # 同样多的输入分给更多来源：部分汇聚时迁移更大，完全汇聚时不变
    one = learner.transfer_of(3, [12], 1.0, 0.5, [2.0])
    four = learner.transfer_of(3, [3, 3, 3, 3], 1.0, 0.5, [2.0])
    assert float(four[0]) > float(one[0])
    one = learner.transfer_of(3, [12], 1.0, 1.0, [2.0])
    four = learner.transfer_of(3, [3, 3, 3, 3], 1.0, 1.0, [2.0])
    assert float(four[0]) == pytest.approx(float(one[0]))


def test_allocation_predictions():
    table = (
        simulation.allocation_predictions(
            np.array([0.5, 1.0]), np.ones((10, 2))
        )
        .set_index(["kind", "c", "x"])["T"]
        .sort_index()
    )
    # 伙伴特异的学习者从不迁移；迁移随 B 的证据增加而下降
    assert table.loc["from_b", 0.0].abs().max() < 1e-9
    assert table.loc["from_b", 0.5].is_monotonic_decreasing
    # 分给更多来源时部分汇聚的迁移增加，完全汇聚的不变
    assert table.loc["spread", 0.5].is_monotonic_increasing
    assert np.ptp(table.loc["spread", 1.0]) < 1e-12
