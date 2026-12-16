import numpy as np
import pytest

from beyond_the_dyad import measurement

MESSAGES = measurement.MIN_SENDER_MESSAGES


def senders_with_effects(rng, count=30, effect=1.0, noise=0.3, dim=16):
    senders = np.repeat([f"p{i}" for i in range(count)], MESSAGES)
    centres = rng.normal(0, effect, (count, dim))
    vectors = np.repeat(centres, MESSAGES, axis=0)
    return senders, vectors + rng.normal(0, noise, vectors.shape)


def test_block_coverage_counts_complete_blocks_only():
    senders = np.array(["a"] * 12 + ["b"] * 5)
    n = np.array([1] * 5 + [0] * 5 + [1, 1] + [2] * 5)
    valid = np.ones(17, dtype=bool)
    # a 有两个完整的块（机会 5 和 0），尾段 2 条不计；b 一个块（10）
    assert measurement.block_coverage(n, valid, senders, 5, 3) == (
        pytest.approx(2 / 3)
    )
    valid[:5] = False  # 不可用的消息占位置但不提供机会
    assert measurement.block_coverage(n, valid, senders, 5, 3) == (
        pytest.approx(1 / 3)
    )


def test_form_reliability_separates_stable_rates_from_noise():
    rng = np.random.default_rng(0)
    senders = np.repeat([f"p{i}" for i in range(40)], 2 * MESSAGES)
    rates = np.repeat(rng.uniform(0.05, 0.6, 40), 2 * MESSAGES)
    n = np.full(len(senders), 20)
    c = rng.binomial(n, rates)
    valid = np.ones(len(senders), dtype=bool)
    assert measurement.form_reliability(c, n, valid, senders) > 0.9
    flat = rng.binomial(n, 0.3)
    assert measurement.form_reliability(flat, n, valid, senders) < 0.5


def test_sender_agreement_of_identical_counts_is_one():
    rng = np.random.default_rng(1)
    senders = np.repeat([f"p{i}" for i in range(10)], MESSAGES)
    n = rng.integers(1, 10, len(senders))
    c = rng.binomial(n, 0.4)
    assert measurement.sender_agreement((c, n), (c, n), senders) == (
        pytest.approx(1.0)
    )


def test_component_reliability_and_identification():
    rng = np.random.default_rng(2)
    senders, vectors = senders_with_effects(rng)
    reliability = measurement.component_reliability(vectors, senders)
    assert (reliability > 0.9).all()
    groups = np.where(np.char.str_len(senders) == 2, "g1", "g2")
    found = measurement.identification(vectors, senders, groups)
    assert found["all"] == 1.0 and found["within"] == 1.0
    assert found["all_chance"] == pytest.approx(1 / 30)
    # g1 是 p0–p9（10 人），g2 是 p10–p29（20 人）
    assert found["within_chance"] == pytest.approx((10 / 10 + 20 / 20) / 30)


def test_noise_is_neither_reliable_nor_identifiable():
    rng = np.random.default_rng(3)
    senders, vectors = senders_with_effects(rng, effect=0.0, noise=1.0)
    assert (
        np.abs(measurement.component_reliability(vectors, senders)).max() < 0.7
    )
    groups = np.full(len(senders), "g")
    assert measurement.identification(vectors, senders, groups)["all"] < 0.2
