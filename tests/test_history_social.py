from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from beyond_the_dyad.cognitive import history, social, streams, windows
from beyond_the_dyad.cognitive import mechanisms as mech

D = 3


def game(seed=0, n=90):
    """一局合成消息：P 主要和 A 往来，C、D、E 也给 P 写信，另有不经过
    P 的第三方消息。"""
    rng = np.random.default_rng(seed)
    events = []
    for i in range(n):
        events += [("A", "P"), ("P", "A" if i % 3 else "D")]
        if i % 2 == 0:
            events.append(("C", "P"))
        if i % 3 == 0:
            events += [("D", "P"), ("A", "C")]
        if i % 4 == 0:
            events += [("E", "P"), ("P", "C")]
    sender, recipient = zip(*events, strict=True)
    messages = pd.DataFrame(
        {
            "game_id": 1,
            "speakers": sender,
            "receivers": recipient,
            "absolute_message_index": np.arange(len(events)),
            "years": 1901 + np.arange(len(events)) * 10 // len(events),
        }
    )
    values = rng.integers(0, 2, (len(events), D)).astype(float)
    valid = rng.random((len(events), D)) > 0.15
    return messages, np.where(valid, values, np.nan), valid


@pytest.fixture(scope="module")
def setting():
    messages, values, valid = game()
    win = windows.windows(messages)
    tl = history.timeline(messages, win)
    return messages, values, valid, win, tl


def test_toy_example():
    """μ = 0.1、κ₀ = 5。

    P 先前 20 条有 2 条笑声，A 先前 10 条有 4 条。
    """
    h = history.shrunk(np.array([[2.0]]), np.array([[20.0]]), 0.1)
    inp = social.Inputs(
        np.array([[2.0], [2.0]]),
        np.array([[20.0], [20.0]]),
        np.array([[4.0], [4.0]]),
        np.array([[10.0], [10.0]]),
    )
    r = social.rates(
        inp,
        np.arange(2),
        np.array([0.1]),
        np.array([True, False]),
        np.zeros((2, 1)),
        np.ones((2, 1), bool),
        np.zeros(2, int),
        "cpu",
    )
    assert h[0, 0] == pytest.approx(0.10)
    assert r.a[0, 0].item() == pytest.approx(0.30)
    shared = social.mix(r, [(0.1, 0.1)])[0, :, 0]
    source_only = social.mix(r, [(0.1, 0.0)])[0, :, 0]
    assert shared.tolist() == pytest.approx([0.12, 0.12])
    assert source_only.tolist() == pytest.approx([0.12, 0.10])
    # P 这次没用笑声：下一次 h 只写入这一条真人发送
    after = history.shrunk(np.array([[2.0]]), np.array([[21.0]]), 0.1)
    assert after[0, 0] == pytest.approx(2.5 / 26)


def test_mixture_moves_with_the_source_rate_only():
    inp = social.Inputs(
        np.zeros((2, 1)), np.zeros((2, 1)), np.zeros((2, 1)), np.zeros((2, 1))
    )
    r = social.rates(
        inp,
        np.arange(2),
        np.array([0.2]),
        np.array([False, False]),
        np.zeros((2, 1)),
        np.ones((2, 1), bool),
        np.zeros(2, int),
        "cpu",
    )
    gate = torch.tensor([[True], [False]])
    low = replace(r, a=torch.full((2, 1), 0.05), gate=gate)
    high = replace(r, a=torch.full((2, 1), 0.25), gate=gate)
    diff = social.mix(high, [(0.1, 0.1)]) - social.mix(low, [(0.1, 0.1)])
    # 0.1 × (0.25 − 0.05)；没有来源观测的目标不更新
    assert diff[0, :, 0].tolist() == pytest.approx([0.02, 0.0])
    assert torch.equal(social.mix(high, [(0.1, 0.1)])[0, 1], r.h[1])
    assert torch.equal(social.mix(high, [(0.0, 0.0)])[0], r.h)


def test_choose_prefers_the_smaller_lambda_on_ties():
    assert social.choose([0.3, 0.2, 0.2 + 1e-13, 0.25]) == 1
    assert social.choose([0.1, 0.1, 0.2]) == 0


def test_windows_are_disjoint_and_balanced(setting):
    messages, values, valid, win, tl = setting
    mean = np.full((len(tl.block_sent), D), 0.3)
    lo_e, hi_e = history.span(tl, "earlier")
    lo_r, hi_r = history.span(tl, "recent")
    assert np.all(hi_e == lo_r) and np.all(hi_r == tl.block_sent)
    assert np.all(hi_e - lo_e == history.WINDOW)
    bal = history.balanced(tl, values, valid, mean)
    early = history.window_rows(tl, lo_e)
    late = history.window_rows(tl, lo_r)
    kept = valid[early] & valid[late]
    assert np.array_equal(kept.sum(1), bal.pairs)
    x = np.nan_to_num(values)
    expected = history.shrunk((x[early] * kept).sum(1), bal.pairs, mean)
    assert np.allclose(bal.earlier, expected)


def test_fixed_history_equals_full_on_the_first_block(setting):
    messages, values, valid, win, tl = setting
    pre = history.prefix(tl, values, valid)
    mean = np.full(D, 0.3)

    def predict(version):
        lo, hi = history.span(tl, version)
        return history.own(pre, tl.block_player, lo, hi, mean)

    assert np.array_equal(predict("fixed")[0], predict("full")[0])
    assert not np.array_equal(predict("fixed")[-1], predict("full")[-1])
    assert np.array_equal(predict("gap0"), predict("full"))


def test_tampering_respects_the_prediction_time(setting):
    messages, values, valid, win, tl = setting
    target = tl.block_targets[1, 4]
    row = win.targets["row"].to_numpy()[target]
    j = int(np.flatnonzero(valid[row])[0])
    changed = values.copy()
    changed[row, j] = 1 - changed[row, j]
    mean = np.full(D, 0.3)

    def state(v):
        pre = history.prefix(tl, v, valid)
        lo, hi = history.span(tl, "full")
        blocks = history.own(pre, tl.block_player, lo, hi, mean)
        inp = social.inputs(messages, win, tl, pre, v, valid)
        return blocks, inp

    base_blocks, base = state(values)
    blocks, inp = state(changed)
    # 冻结预测：本块和此前各块不变，下一块改变
    assert np.array_equal(blocks[:2], base_blocks[:2])
    assert not np.array_equal(blocks[2], base_blocks[2])
    # 逐条预测：本条及更早不变，下一条改变
    sent = tl.target_sent
    assert np.array_equal(
        inp.own_total[sent <= sent[target]],
        base.own_total[sent <= sent[target]],
    )
    nxt = np.flatnonzero(sent == sent[target] + 1)
    assert not np.array_equal(inp.own_total[nxt], base.own_total[nxt])
    # 不经过 P 的消息不改变 P 的状态
    third = np.flatnonzero(
        (messages["speakers"] == "A") & (messages["receivers"] == "C")
    )[0]
    changed = values.copy()
    changed[third] = 1 - np.nan_to_num(changed[third])
    blocks, inp = state(changed)
    assert np.array_equal(blocks, base_blocks)
    assert np.array_equal(inp.own_total, base.own_total)
    assert np.array_equal(inp.source_total, base.source_total)


def test_source_rates_read_only_earlier_messages_from_a(setting):
    messages, values, valid, win, tl = setting
    pre = history.prefix(tl, values, valid)
    inp = social.inputs(messages, win, tl, pre, values, valid)
    rows = win.targets["row"].to_numpy()
    index = messages["absolute_message_index"].to_numpy()
    for k in (0, 7, len(rows) - 1):
        a = (
            (messages["speakers"] == "A")
            & (messages["receivers"] == "P")
            & (index < index[rows[k]])
        ).to_numpy()
        assert np.array_equal(inp.source_count[k], valid[a].sum(0))
        assert np.allclose(inp.source_total[k], np.nansum(values[a], 0))


def test_baseline_equals_the_m1_mechanism(setting):
    messages, values, valid, win, tl = setting
    t = win.targets
    pre = history.prefix(tl, values, valid)
    inp = social.inputs(messages, win, tl, pre, values, valid)
    s = streams.build(
        messages,
        np.zeros(len(messages), int),
        np.nan_to_num(values),
        valid,
        win.players,
        t["row"],
        t["player"],
        False,
        "cpu",
    )
    mean = np.array([0.2, 0.4, 0.6])
    ctx = mech.context(mean, np.ones(D), np.ones(D, bool), False)
    m1 = mech.means("M1", s, ctx, {}).numpy()
    h = history.shrunk(inp.own_total, inp.own_count, mean)
    assert np.allclose(m1, h, atol=1e-15)


def test_self_generated_mean_matches_the_frozen_prediction(setting):
    messages, values, valid, win, tl = setting
    pre = history.prefix(tl, values, valid)
    blocks = np.arange(len(tl.block_sent))
    blocks = blocks[tl.block_sent - tl.reference_end[tl.block_player] >= 10]
    mean = np.full((len(blocks), D), 0.3)
    probs = history.self_generated(
        tl, pre, valid, mean, blocks, 10, 20000, 1, "cpu"
    )
    lo, hi = history.span(tl, "gap10")
    frozen = history.own(pre, tl.block_player, lo, hi, 0.3)[blocks]
    mean_p = probs.mean(0).numpy()
    assert np.abs(mean_p - frozen[:, None]).max() < 0.01
    assert not torch.equal(probs[0, :, -1], probs[1, :, -1])
    # 没有间隔时块内第一条之前还没有写回，等于冻结值
    first = history.self_generated(
        tl, pre, valid, mean, blocks, 0, 3, 1, "cpu"
    )[:, :, 0]
    lo, hi = history.span(tl, "full")
    full = history.own(pre, tl.block_player, lo, hi, 0.3)[blocks]
    assert np.allclose(first.numpy(), full[None])


def test_last_valid_sums_the_most_recent_observations():
    values = np.array([[1.0], [np.nan], [0.0], [1.0], [1.0]])
    valid = ~np.isnan(values)
    s = social.stream(np.arange(5) * 2, values, valid)
    n = s.before(np.array([9, 9, 5]))  # 前 5、5、3 条
    k = np.array([[2], [4], [1]])
    assert s.last(n, k)[:, 0].tolist() == [2.0, 3.0, 0.0]


def test_matching_excludes_p_a_and_b_and_uses_earlier_messages(setting):
    messages, values, valid, win, tl = setting
    words = np.ones(len(messages))
    groups = pd.DataFrame({"block": [0, 0, 2], "recipient": ["D", "C", "C"]})
    m = social.match(messages, win, tl, words, groups, 3)
    c = m.candidates
    assert set(c["candidate"]) <= {"C", "D", "E"}
    assert not (c["candidate"] == c["recipient"]).any()
    assert not c["candidate"].isin(["P", "A"]).any()
    start = messages["absolute_message_index"].to_numpy()[
        win.targets["row"].to_numpy()[tl.block_targets[:, 0]]
    ]
    for _, row in c.iterrows():
        before = (
            (messages["speakers"] == row["candidate"])
            & (messages["receivers"] == "P")
            & (messages["absolute_message_index"] < start[row["block"]])
        ).sum()
        assert row["candidate_n"] == before >= social.MIN_SOURCE
    weights = c.groupby(["block", "recipient"])["weight"].sum()
    assert np.allclose(weights, 1.0)


def test_contrast_is_a_game_mean_of_paired_differences():
    left = np.array([0.3, 0.1, 0.4, np.nan, 0.2])
    right = np.array([0.1, 0.1, 0.1, 0.5, 0.2])
    game = np.array([1, 1, 2, 2, 3])
    summary, by_game = history.contrast(left, right, game, game, 0)
    assert by_game["delta"].tolist() == pytest.approx([0.1, 0.3, 0.0])
    assert summary["delta"] == pytest.approx(0.4 / 3)
    assert (summary["positive"], summary["zero"]) == (2, 1)
    assert summary["omit_min"] == pytest.approx(0.05)
    assert summary["messages"] == 4
