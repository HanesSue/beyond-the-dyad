import hashlib

import numpy as np
import pytest

from beyond_the_dyad import features


def counts(text):
    f = features.extract(text)
    return {
        fid: (f.counts[fid], f.opportunities[fid])
        for fid in features.FEATURE_IDS
    }


def test_contractions_are_expanded_before_counting_words():
    f = features.extract("I'm sure we can't, it's late")
    assert f.words == [
        "i",
        "am",
        "sure",
        "we",
        "can",
        "not",
        "it",
        "AMBIGUOUS_AUX",
        "late",
    ]
    assert counts("I'm sure we can't")["F04"] == (1, 6)


def test_modal_and_imperative_request_candidates():
    assert counts("Could you support Munich?")["F07"] == (1, 1)
    assert counts("Support Munich please.")["F07"] == (0, 1)
    # 句首 do + 主语是疑问句，不算祈使请求
    assert counts("Do you support me?")["F07"] == (0, 0)


def test_clause_final_affirmative_is_not_a_contraction_opportunity():
    assert counts("Yes I am.")["F12"] == (0, 0)
    assert counts("I am going north")["F12"] == (0, 1)
    assert counts("I'm going north")["F12"] == (1, 1)
    assert counts("I do not.")["F12"] == (0, 1)


def test_missing_is_distinguished_from_zero():
    f = counts("France is moving.")
    assert f["F16"] == (0, 0)  # 国名开头的句子不判断大小写
    assert f["F17"] == (0, 0)  # 没有第一人称 I，记为缺失
    assert counts("i think so")["F17"] == (1, 1)


def test_pool_sums_before_dividing():
    c, n, rate = features.pool(
        np.array([[1, 0], [1, 0]]), np.array([[1, 0], [3, 0]])
    )
    assert c.tolist() == [2, 0] and n.tolist() == [4, 0]
    assert rate[0] == 0.5 and np.isnan(rate[1])


# 全部 17,289 条消息的 counts 与 opportunities 的 SHA256，
# 与 commit e351b87 中
# project/data/style-observations/v1/baseline.npz 的 v1 结果一致。
# 有意修改规则时，确认改动后更新这个值，并在提交说明里写明
# 哪些特征变了。
FEATURES_SHA256 = (
    "ec5ddfb6cf73d62f308f51fb3abacbe16242d285862a5dfd09580fc30420910f"
)


def test_corpus_features_unchanged(messages):
    c, n = features.extract_many(messages["messages"])
    assert c.shape == n.shape == (len(messages), 18)
    assert (c >= 0).all() and (c <= n).all()
    digest = hashlib.sha256(
        c.astype("<i8").tobytes() + n.astype("<i8").tobytes()
    ).hexdigest()
    assert digest == FEATURES_SHA256, (
        "全语料特征结果变了；如果是有意修改规则，请更新 FEATURES_SHA256"
    )


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "...", "😀"])
def test_degenerate_texts(text):
    f = features.extract(text)
    assert all(
        0 <= f.counts[k] <= f.opportunities[k] for k in features.FEATURE_IDS
    )
