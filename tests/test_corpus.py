import pandas as pd
import pytest

from beyond_the_dyad.corpus import COLUMNS, Corpus


def test_persons_and_clusters():
    messages = pd.DataFrame(
        {
            "world": ["1", "1", "2"],
            "sender": ["a", "b", "a"],
            "recipient": ["b", "c", "c"],
        }
    )
    learners = frozenset({("1", "a"), ("1", "b"), ("2", "a")})
    by_world = Corpus("toy", messages, learners, "world", 1).persons()
    assert by_world[["world", "person"]].values.tolist() == [
        ["1", "a"],
        ["1", "b"],
        ["1", "c"],
        ["2", "a"],
        ["2", "c"],
    ]
    # 非学习者不属于任何重抽样单位
    assert by_world["cluster"].tolist() == [0, 0, -1, 1, -1]
    by_person = Corpus("toy", messages, learners, "person", 1).persons()
    # 按人重抽样时，同一个人在不同世界里是同一个单位
    assert by_person["cluster"].tolist() == [0, 1, -1, 0, -1]


def test_diplomacy_corpus(diplomacy):
    m = diplomacy.messages
    assert list(m.columns) == list(COLUMNS)
    assert len(m) == 17289
    assert len(diplomacy.learners) == 84
    persons = diplomacy.persons()
    assert persons["learner"].all()
    assert persons["cluster"].nunique() == 12
    assert m.groupby("world")["time"].is_monotonic_increasing.all()
    # 1908 年之后的阶段在标准化时与 1908 年合并
    assert m["context"].str.slice(0, 4).astype(int).max() == 1908
    assert (m["thread"] == "").all()


@pytest.mark.enron
def test_enron_corpus(enron_corpus):
    m = enron_corpus.messages
    assert list(m.columns) == list(COLUMNS)
    assert (m["world"] == "enron").all()
    assert m["time"].is_monotonic_increasing
    persons = enron_corpus.persons()
    assert persons["learner"].sum() == persons["cluster"].nunique() - 1
    assert m["period"].str.match(r"^\d{4}-W\d{2}$").all()
    assert not m["masked"].str.contains(r"\d").any()
