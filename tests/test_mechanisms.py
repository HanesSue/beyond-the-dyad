import numpy as np
import pandas as pd
import pytest
import torch

from beyond_the_dyad import forms
from beyond_the_dyad.cognitive import evaluation as ev
from beyond_the_dyad.cognitive import fitting, streams, windows
from beyond_the_dyad.cognitive import mechanisms as mech


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float64)


def stream(sender, recipient, values, valid, learners, shared=False):
    """一局的合成消息；``learners`` 发出的每条消息都是目标。"""
    messages = pd.DataFrame(
        {
            "game_id": 1,
            "speakers": sender,
            "receivers": recipient,
            "absolute_message_index": np.arange(len(sender)) * 2,
        }
    )
    players = pd.DataFrame({"game_id": 1, "owner": learners})
    rows = np.flatnonzero(np.isin(sender, learners))
    player = np.searchsorted(learners, np.asarray(sender)[rows])
    return streams.build(
        messages,
        np.zeros(len(sender), int),
        np.asarray(values, float),
        np.asarray(valid, bool),
        players,
        rows,
        player,
        shared,
        "cpu",
    )


@pytest.fixture(scope="module")
def reference(test_data):
    return dict(np.load(test_data / "mechanisms_reference.npz"))


@pytest.mark.parametrize("kind", ["bounded", "embedding"])
def test_means_match_frozen_reference_learner(reference, kind):
    """原始逐事件实现在合成流上的预测（前 20 条发送之内的基线、缺失
    坐标、间隔的序号和公开阶段都在其中）。"""
    ref = reference
    messages = pd.DataFrame(
        {
            "game_id": 1,
            "speakers": ref["sender"],
            "receivers": ref["recipient"],
            "absolute_message_index": ref["index"],
        }
    )
    players = pd.DataFrame({"game_id": 1, "owner": ["P", "Q"]})
    rows = ref["targets"]
    s = streams.build(
        messages,
        ref["phase"],
        ref[f"{kind}_values"],
        ref[f"{kind}_valid"],
        players,
        rows,
        (ref["sender"][rows] == "Q").astype(int),
        kind == "embedding",
        "cpu",
    )
    order = np.searchsorted(rows, s.target_row.numpy())
    if kind == "bounded":
        ctx = mech.context(ref["bounded_mu"], np.ones(3), [0, 1, 0], False)
        obs = {"phi": tensor(12.0), "boundary_weight": tensor(0.3)}
    else:
        ctx = mech.context(
            ref["embedding_mu"],
            ref["embedding_scale"],
            np.zeros(4),
            True,
            ref["embedding_basis"],
        )
        obs = {"noise_scale": tensor(1.0)}
    checked = 0
    for model in mech.NAMES:
        if f"{kind}_{model}" not in ref:
            continue
        prefix = f"param_{kind}_{model}_"
        theta = {
            k.removeprefix(prefix): tensor(v)
            for k, v in ref.items()
            if k.startswith(prefix)
        }
        mean = mech.means(model, s, ctx, theta | obs).numpy()
        expected = ref[f"{kind}_{model}"][order]
        np.testing.assert_allclose(mean, expected, atol=1e-12, rtol=0)
        checked += 1
    assert checked == (13 if kind == "bounded" else 12)


def last_five(model, params):
    """μ = .2，20 条 .075 的发送使 b = .10；A 发来 .40 之后预测给 A、
    给 B。"""
    sender = ["P"] * 20 + ["A", "P", "P"]
    recipient = ["A"] * 20 + ["P", "A", "B"]
    values = [[0.075]] * 20 + [[0.4], [0.5], [0.5]]
    s = stream(sender, recipient, values, np.ones((23, 1)), ["P"])
    ctx = mech.context([0.2], [1.0], [False], False)
    mean = mech.means(model, s, ctx, {k: tensor(v) for k, v in params.items()})
    return mean[-2:, 0].numpy()


@pytest.mark.parametrize(
    "model,params,expected",
    [
        ("M9", {"s": 0.5}, (0.15, 0.15)),
        ("M10", {"s": 0.5, "reversion": 0.1}, (0.155, 0.155)),
        ("M11", {"s": 0.5, "alpha": 0.1}, (0.175, 0.175)),
        ("M12", {"s": 0.5, "alpha": 0.1}, (0.175, 0.15)),
        ("M13", {"s": 0.5, "alpha": 0.1}, (0.175, 0.1625)),
    ],
)
def test_worked_example_of_the_last_five(model, params, expected):
    np.testing.assert_allclose(last_five(model, params), expected, atol=1e-12)


@pytest.mark.parametrize(
    "model,params,b_real,a_real",
    [
        ("M1", {}, 0.05, 2.25 / 26),
        ("M9", {"s": 0.5}, 0.05, 0.05),
        ("M10", {"s": 0.5, "reversion": 0.01}, 0.05, 0.05),
        ("M11", {"s": 0.5, "alpha": 0.2}, 0.24, 0.24),
        ("M12", {"s": 0.5, "alpha": 0.2}, 0.05, 0.24),
        ("M13", {"s": 0.5, "alpha": 0.2}, 0.145, 0.24),
    ],
)
def test_source_replacement_example(model, params, b_real, a_real):
    """P 的 20 条发送有一条笑声，μ = b = c = .05；A 发来笑声后预测给 B，
    揭示之后再预测给 A。只把 A 的输入换成 μ 时，读取 A 的模型回到
    .05。"""
    sender = ["P"] * 20 + ["A", "P", "P"]
    recipient = ["B"] * 20 + ["P", "B", "A"]
    values = [[1.0]] + [[0.0]] * 19 + [[1.0], [1.0], [0.0]]
    s = stream(sender, recipient, values, np.ones((23, 1)), ["P"])
    ctx = mech.context([0.05], [1.0], [True], False)
    theta = {k: tensor(v) for k, v in params.items()}
    real = mech.means(model, s, ctx, theta)[-2:, 0].numpy()
    a = torch.as_tensor(np.array(s.partners)[s.receipt_partner.numpy()] == "A")
    swapped = s.with_receipts(ev.neutral(s, ctx, a))
    neutral = mech.means(model, swapped, ctx, theta)[-2:, 0].numpy()
    np.testing.assert_allclose(real, [b_real, a_real], atol=1e-12)
    m1 = 2.25 / 26 if model == "M1" else 0.05
    np.testing.assert_allclose(neutral, [0.05, m1], atol=1e-12)


def test_missing_coordinates_and_zero_rate_leave_the_state_unchanged():
    sender = ["P"] * 20 + ["A", "A", "P"]
    recipient = ["B"] * 20 + ["P", "P", "B"]
    values = [[0.3, 0.0]] * 20 + [[0.9, 1.0], [0.9, 1.0], [0.3, 0.0]]
    valid = np.ones((23, 2), bool)
    valid[20:22, 0] = False
    s = stream(sender, recipient, values, valid, ["P"])
    ctx = mech.context([0.2, 0.1], [1.0, 1.0], [False, True], False)
    static = mech.means("M9", s, ctx, {"s": tensor(0.4)})
    for model in mech.TRANSFER:
        theta = {"s": tensor(0.4), "alpha": tensor(0.3)}
        mean = mech.means(model, s, ctx, theta)
        np.testing.assert_allclose(mean[-1, 0], static[-1, 0], atol=1e-12)
        theta["alpha"] = tensor(0.0)
        mean = mech.means(model, s, ctx, theta)
        np.testing.assert_allclose(mean, static, atol=1e-12)


def test_parameter_vector_round_trip_and_fit_within_bounds(reference):
    ref = reference
    sender, recipient = ref["sender"], ref["recipient"]
    s = stream(
        sender,
        recipient,
        ref["bounded_values"],
        ref["bounded_valid"],
        ["P", "Q"],
    )
    ctx = mech.context(ref["bounded_mu"], np.ones(3), [0, 1, 0], False)
    params = {"s": 0.3, "alpha": 0.2, "phi": 15.0, "boundary_weight": 0.4}
    z = fitting.vector("M13", ctx, params)
    back = fitting.theta("M13", ctx, torch.as_tensor(z))
    assert {k: float(v) for k, v in back.items()} == pytest.approx(params)
    data = fitting.data(
        ref["bounded_values"], ref["bounded_valid"], [0, 1, 0], False, "cpu"
    )
    start = fitting.starts("M13", ctx, np.random.default_rng(0))[0]
    before = fitting.loss(
        "M13",
        s,
        ctx,
        data.values_t,
        data.valid_t,
        fitting.theta("M13", ctx, torch.as_tensor(start)),
    ).item()
    fit = fitting.fit("M13", s, ctx, data.values_t, data.valid_t, start)
    assert fit.converged and fit.loss <= before
    for p in mech.parameters("M13", ctx):
        assert p.lower <= fit.parameters[p.name] <= p.upper


def test_game_mean_weights_games_equally():
    row = torch.tensor([1.0, 1.0, 1.0, 4.0], dtype=torch.float64)
    game = torch.tensor([0, 0, 0, 3])
    assert fitting.game_mean(row, game).item() == pytest.approx(2.5)


def test_fair_crps_matches_the_pairwise_definition():
    rng = np.random.default_rng(1)
    draws = torch.as_tensor(rng.uniform(size=(8, 5)))
    y = torch.as_tensor(rng.uniform(size=5))
    x = draws.numpy()
    pairwise = np.abs(x[:, None] - x[None]).sum((0, 1)) / (2 * 8 * 7)
    direct = np.abs(x - y.numpy()).mean(0) - pairwise
    np.testing.assert_allclose(ev._fair_crps(draws, y), direct, atol=1e-12)


def test_slope_bootstrap_and_holm():
    rng = np.random.default_rng(2)
    game = np.repeat(np.arange(12), 30)
    x = rng.normal(size=360) + rng.normal(size=12)[game]
    y = 0.5 * x + rng.normal(size=360)
    beta = ev._slope(x[:, None], y[:, None])[0]
    assert beta == pytest.approx(np.polyfit(x, y, 1)[0])
    assert ev.bootstrap_p(x, y, game, 0, n=999)[1] < 0.01
    assert ev.bootstrap_p(x, rng.normal(size=360), game, 0, n=999)[1] > 0.01
    np.testing.assert_allclose(
        ev.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], atol=1e-12
    )


def test_gains_are_game_means_with_omit_one_range():
    real = pd.DataFrame(
        {
            "game": [1, 1, 2, 3],
            "to_source": False,
            "brier7": [0.1, 0.3, 0.2, 0.3],
        }
    )
    replaced = real.assign(brier7=[0.1, 0.3, 0.25, 0.28])
    by_game = ev.gains(real, replaced, ["brier7"])
    np.testing.assert_allclose(by_game["gain"], [0, 0.05, -0.02])
    row = ev.gain_summary(by_game[["scope", "metric", *ev.GAME_COLUMNS]]).iloc[
        0
    ]
    assert (row["messages"], row["better"], row["worse"]) == (4, 1, 1)
    assert row["gain"] == pytest.approx(0.01)
    assert (row["omit_min"], row["omit_max"]) == pytest.approx((-0.01, 0.025))


def test_losses_drop_the_period_from_brier6():
    q = np.array([[0.2, 0.5, 0.9]])
    y = np.array([[1.0, 0.0, 1.0]])
    out = ev.losses(
        q,
        y,
        np.ones((1, 3), bool),
        np.array([False, True, True]),
        ["rate", "period", "laugh"],
        1,
    )
    assert out["brier6"][0] == pytest.approx(0.01)
    assert out["mae:rate"][0] == pytest.approx(0.8)
    assert out["brier:period"][0] == pytest.approx(0.25)


def test_windows_counts(messages):
    win = windows.windows(messages)
    t = win.targets
    assert len(win.players) == 67
    assert win.players["blocks"].sum() == 1352
    assert (t["primary"] & t["to_source"]).sum() == 3616
    assert (t["primary"] & ~t["to_source"]).sum() == 9904
    assert (~t["primary"]).sum() == 279
    (future,) = windows.folds(messages, win, "leave_future_out")
    test = future.test & t["primary"].to_numpy()
    assert (test & t["to_source"]).sum() == 617
    assert (test & ~t["to_source"]).sum() == 2595
    games = windows.folds(messages, win, "leave_game_out")
    assert len(games) == 12
    assert np.sum([f.test for f in games], axis=0).tolist() == [1] * len(t)


def test_human_cross_partner_laughter_slope(messages):
    m = forms.matrix(forms.extract(text) for text in messages["messages"])
    win = windows.windows(messages)
    weight = np.where(m.value_valid, m.opportunities, 0).astype(float)
    minimum = np.array([f.minimum_opportunities for f in forms.FORMS])
    values = np.where(m.value_valid, m.values, np.nan)
    b = ev.behavior(messages, win, values, weight, minimum)
    real = values[win.targets["row"]]
    j = forms.FORM_IDS.index("laughter_message")
    assert ev.counts(b, real)[0, j] == 1276
    assert ev.slopes(b, real)[0, 0, j] == pytest.approx(0.3121808055, abs=1e-9)
