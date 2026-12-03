"""实验脚本共用工具（project/experiments/_shared.py、_consistency.py）的测试。"""

import numpy as np
import pytest

from _consistency import (balanced_partitions, explained_fraction, orthogonal_basis, phase_cells, select_games)
from _shared import (GROUPS, cosine_distance, feature_triplet_distances, outcome, read_material,
                     sample_human_messages, summarize_outcomes)


@pytest.mark.parametrize("k, expected", [(5, 10), (10, 30), (20, 30)])
def test_balanced_partitions_are_unique_complete_and_deterministic(k, expected):
    parts = balanced_partitions(k, seed=7)
    keys = set()
    for a, b in parts:
        assert set(a) | set(b) == set(range(k)) and not set(a) & set(b)
        assert abs(len(a) - len(b)) <= 1
        keys.add(min(tuple(a), tuple(b)) if len(a) == len(b) else tuple(a))
    assert len(parts) == len(keys) == expected
    again = balanced_partitions(k, seed=7)
    assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(parts, again))
    assert balanced_partitions(1, seed=7) == []


def test_triplet_distance_uses_one_shared_mask_with_equal_group_weights():
    a, b, c = (np.full(18, np.nan) for _ in range(3))
    person, writing = GROUPS["人称"], GROUPS["书写"]
    a[person], b[person], c[person] = 0.0, 1.0, 0.0
    a[writing[0]], b[writing[0]], c[writing[0]] = 0.0, 0.0, 0.5
    b[writing[1]] = 1.0   # 只有 B 有效的特征不参与比较
    style, content, used = feature_triplet_distances(a, b, c)
    assert style == pytest.approx((1.0 + 0.0) / 2)   # 人称组均差 1，书写组 0，组间等权
    assert content == pytest.approx((0.0 + 0.5) / 2)
    assert len(used) == len(person) + 1
    assert feature_triplet_distances(*(np.full(18, np.nan) for _ in range(3))) == (None, None, [])


def test_outcomes():
    assert outcome(0.3, 0.1) == "positive" and outcome(0.1, 0.3) == "negative"
    assert outcome(0.1, 0.1 + 1e-9) == "tie" and outcome(None, 0.1) == "unscorable"
    rows = [{"outcome": "positive", "margin": 0.2}, {"outcome": "unscorable", "margin": None}]
    assert summarize_outcomes(rows) == {"total": 2, "positive": 1, "tie": 0, "negative": 0,
                                        "unscorable": 1, "median_margin": 0.2}


def test_centering_is_only_a_sensitivity_check():
    assert cosine_distance([10, 1], [10, -1]) < 0.03
    assert cosine_distance([10, 1], [10, -1], center=[10, 0]) == pytest.approx(2.0)
    assert cosine_distance([1, 0], [2, 0], center=[1, 0]) is None


def test_rank_deficient_design_gains_no_spurious_directions():
    x = np.arange(10, dtype=float)
    basis = orthogonal_basis(np.column_stack([np.ones(10), x, x]))
    assert basis.shape[1] == 2
    assert explained_fraction(3 * x + 1, basis) == pytest.approx(1.0)


def test_sample_and_cells(messages):
    rows = sample_human_messages(messages)
    assert len(rows) == 60 and len(set(rows)) == 60
    assert (messages["game_id"].iloc[rows].value_counts() == 5).all()
    cells = phase_cells(messages)
    assert sum(len(c.rows) for c in cells) == len(messages)
    assert select_games(messages) == [1, 2]


def test_materials():
    challenge = read_material("style_challenge_triplets.json")["triplets"]
    assert len(challenge) == 36
    assert sum(t["evaluation_role"] == "candidate_style_content_comparison" for t in challenge) == 20
    assert len(read_material("style_probe_triplets.json")["triplets"]) == 16
    assert len(read_material("request_review_001.json")["items"]) == 10
