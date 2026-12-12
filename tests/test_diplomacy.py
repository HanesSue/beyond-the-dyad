import numpy as np


def test_corpus_structure(messages):
    assert len(messages) == 17289
    assert messages["game_id"].nunique() == 12
    # 每局的 absolute_message_index 恰好是 0..N−1，可以作为全局顺序
    for _, index in messages.groupby("game_id")["absolute_message_index"]:
        np.testing.assert_array_equal(index, np.arange(len(index)))
    assert (messages["speakers"] != messages["receivers"]).all()
    # 行内序号在每对玩家的对话内从 0 连续编号
    pairs = messages.assign(
        pair=[
            "-".join(sorted(p))
            for p in zip(
                messages["speakers"], messages["receivers"], strict=True
            )
        ]
    )
    for _, index in pairs.groupby(["game_id", "pair"])[
        "relative_message_index"
    ]:
        np.testing.assert_array_equal(np.sort(index), np.arange(len(index)))


def test_labels(messages):
    assert messages["sender_labels"].dtype == bool
    assert messages["receiver_labels"].isna().sum() == 1506
    assert (~messages["sender_labels"]).sum() == 887
