import hashlib
import json

import numpy as np
import pytest

from beyond_the_dyad.exposure import Exposure


@pytest.fixture(scope="module")
def exposure(messages):
    return Exposure(messages)


def test_history_only_contains_earlier_visible_messages(messages, exposure):
    rng = np.random.default_rng(0)
    for t in rng.choice(len(messages), size=300, replace=False):
        target = messages.iloc[t]
        for view, column in (
            ("incoming", "receivers"),
            ("outgoing", "speakers"),
        ):
            rows = messages.iloc[exposure.history(t, view)]
            assert (rows["game_id"] == target["game_id"]).all()
            assert (rows[column] == target["speakers"]).all()
            assert (
                rows["absolute_message_index"]
                < target["absolute_message_index"]
            ).all()


def test_partner_and_last(messages, exposure):
    # 取最后一个从某位伙伴收到过至少 3 条消息的目标
    t, partner, rows = next(
        (t, p, r)
        for t in range(len(messages) - 1, -1, -1)
        for p, r in exposure.by_partner(t).items()
        if len(r) >= 3
    )
    assert (messages["speakers"].iloc[rows] == partner).all()
    np.testing.assert_array_equal(exposure.history(t, partner=partner), rows)
    np.testing.assert_array_equal(
        exposure.history(t, partner=partner, last=2), rows[-2:]
    )


# 每个目标按伙伴分组的收发数与最近一条收到的消息，整体的
# SHA256，与 commit e351b87 中
# project/data/style-observations/v1/history_index.jsonl 一致。
EXPOSURE_SHA256 = (
    "20c6f93e261b1139a62868964f11da4a1b1d934b1b96a8d62cabe6a3c26999f0"
)


def test_corpus_histories_unchanged(messages, exposure):
    rows = []
    for t in range(len(messages)):
        last = exposure.history(t, "incoming", last=1)
        rows.append(
            [
                {
                    p: len(r)
                    for p, r in exposure.by_partner(t, "incoming").items()
                },
                {
                    p: len(r)
                    for p, r in exposure.by_partner(t, "outgoing").items()
                },
                int(last[0]) if len(last) else None,
            ]
        )
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True).encode()
    ).hexdigest()
    assert digest == EXPOSURE_SHA256
