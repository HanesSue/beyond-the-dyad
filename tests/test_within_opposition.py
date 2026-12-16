import numpy as np
import pandas as pd
import pytest

from beyond_the_dyad.cognitive import history
from beyond_the_dyad.cognitive import within_opposition as wo


def frame(seed=0, games=4, players=3):
    """合成的块表：每局若干玩家，块数不等，X 有玩家间与玩家内变异。"""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        for p in range(players):
            n = int(rng.integers(2, 7))
            level = rng.normal(0, 1)
            x = level + 0.3 * rng.normal(0, 1, n)
            y = 0.5 * level - 0.2 * (x - level) + 0.1 * rng.normal(0, 1, n)
            rows += [
                {"game_id": g, "player": g * players + p, "x": a, "y": b}
                for a, b in zip(x, y, strict=True)
            ]
    return pd.DataFrame(rows)


def test_decomposition_identities():
    f = frame()
    d = wo.decompose(wo.sums(f), np.ones(f["game_id"].nunique()))
    assert d["beta_pool"] == pytest.approx(np.polyfit(f["x"], f["y"], 1)[0])
    mix = d["w_within"] * d["beta_within"]
    mix += (1 - d["w_within"]) * d["beta_between"]
    assert mix == pytest.approx(d["beta_pool"], abs=1e-12)
    assert d["within_part"] + d["between_part"] == pytest.approx(
        d["beta_pool"], abs=1e-12
    )
    means = f.groupby("player")["x"].agg(["size", "mean"])
    direct = (means["size"] * (means["mean"] - f["x"].mean()) ** 2).sum()
    assert d["ss_between"] == pytest.approx(direct, abs=1e-12)
    # 生成时玩家内斜率为 −0.2，玩家间约为 0.5
    assert d["beta_within"] < 0 < d["beta_between"]


def test_static_forecast_has_no_within_slope():
    f = frame(1)
    fixed = f.assign(y=f["player"].map(lambda p: 0.1 * p - 0.3))
    d = wo.decompose(wo.sums(fixed), np.ones(f["game_id"].nunique()))
    assert abs(d["beta_within"]) < 1e-12
    assert abs(d["beta_pool"]) > 1e-3


def test_frequency_weights_equal_copied_games():
    f = frame(2)
    copy = f[f["game_id"] == 0].assign(
        game_id=99, player=lambda x: x["player"] + 1000
    )
    weight = np.ones(f["game_id"].nunique())
    weight[0] = 2
    weighted = wo.decompose(wo.sums(f), weight)
    copied = pd.concat([f, copy])
    direct = wo.decompose(
        wo.sums(copied), np.ones(copied["game_id"].nunique())
    )
    for key in wo.STATISTICS:
        assert weighted[key] == pytest.approx(direct[key], abs=1e-12)


def test_draws_match_summarize():
    d = np.random.default_rng(3).normal(size=12)
    ours = wo.summary(d, wo.draws(len(d), 7, 500))
    theirs = history.summarize(d, 7, 500)
    for key in ("delta", "low", "high", "omit_min", "omit_max"):
        assert ours[key] == pytest.approx(theirs[key], abs=1e-12)


def forecasts(p0, pa, pmu, y, valid=None, evidence=None, game=None):
    p0, pa, pmu, y = (
        np.atleast_2d(np.asarray(v, float)) for v in (p0, pa, pmu, y)
    )
    m = len(p0)
    valid = np.ones_like(p0, bool) if valid is None else np.asarray(valid)
    evidence = np.ones_like(p0) if evidence is None else np.asarray(evidence)
    game = np.zeros(m, int) if game is None else np.asarray(game)
    return wo.Forecasts(
        np.arange(m),
        np.array([f"m{i}" for i in range(m)]),
        np.full(m, "game-01", object),
        game,
        np.zeros(m, int),
        p0,
        pa,
        pmu,
        y,
        valid,
        evidence,
    )


def test_equal_step_example():
    """P 为 10%，A 为 20%，总体为 5%；λ_A = 0.05，λ_μ = 0.10。"""
    f = forecasts(
        [[0.10], [0.10]],
        [[0.105], [0.105]],
        [[0.095], [0.095]],
        [[1.0], [0.0]],
        game=[0, 1],
    )
    by = wo.game_losses(f, wo.moves(f)["conflict"])
    assert (by["qmu"] - by["qA"]).tolist() == pytest.approx([0.018, -0.002])
    assert by["closed"].tolist() == pytest.approx([0.018, -0.002])
    # 两侧步幅相同，原比较与等距比较一致
    assert (by["Bmu"] - by["B1"]).tolist() == pytest.approx([0.018, -0.002])


def test_conflict_classes_ignore_outcomes():
    p0 = [[0.2, 0.2, 0.2, 0.2, 0.2]]
    pa = [[0.25, 0.25, 0.2, 0.2, 0.15]]
    pmu = [[0.15, 0.3, 0.1, 0.2, 0.25]]
    valid = [[True, True, True, False, True]]
    evidence = [[3, 3, 3, 3, 0]]
    a = forecasts(p0, pa, pmu, [[0, 0, 0, 0, 0]], valid, evidence)
    b = forecasts(p0, pa, pmu, [[1, 1, 1, 1, 1]], valid, evidence)
    ma, mb = wo.moves(a), wo.moves(b)
    for key in ma:
        assert np.array_equal(ma[key], mb[key])
    assert ma["conflict"].tolist() == [[True, False, False, False, False]]
    assert ma["same"].tolist() == [[False, True, False, False, False]]
    assert ma["still"].tolist() == [[False, False, True, False, False]]
    assert ma["missing"].tolist() == [[False, False, False, True, False]]
    assert ma["no_evidence"].tolist() == [[False, False, False, False, True]]


def test_losses_average_conflict_coordinates_only():
    """第一条消息两个冲突坐标，第二条没有冲突，第三条在另一局。"""
    f = forecasts(
        [[0.2, 0.2, 0.2], [0.2, 0.2, 0.2], [0.2, 0.2, 0.2]],
        [[0.3, 0.1, 0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.3]],
        [[0.1, 0.3, 0.3], [0.3, 0.3, 0.3], [0.1, 0.3, 0.3]],
        [[1, 0, 1], [0, 0, 0], [0, 1, 1]],
        game=[0, 0, 1],
    )
    by = wo.game_losses(f, wo.moves(f)["conflict"])
    assert by.index.tolist() == [0, 1]
    assert by["messages"].tolist() == [1, 1]
    assert by["coordinates"].tolist() == [2, 1]
    assert by.loc[0, "B1"] == pytest.approx((0.7**2 + 0.1**2) / 2)
    assert by.loc[1, "B1"] == pytest.approx(0.3**2)


def test_main_comparison_is_difference_of_baselines():
    rng = np.random.default_rng(4)
    p0 = rng.uniform(0.05, 0.4, (60, 7))
    pa = p0 + rng.normal(0, 0.02, p0.shape)
    pmu = p0 + rng.normal(0, 0.02, p0.shape)
    y = (rng.random(p0.shape) < p0).astype(float)
    f = forecasts(p0, pa, pmu, y, game=np.arange(60) % 6)
    rows, _ = wo.opposition(f, 5, 200)
    for _, part in rows.groupby("subset"):
        d = part.set_index("role")["delta"]
        assert d["main"] == pytest.approx(
            d["personal_vs_source"] - d["personal_vs_mean"], abs=1e-15
        )
