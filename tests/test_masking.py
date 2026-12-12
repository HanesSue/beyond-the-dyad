import hashlib

import pytest

from beyond_the_dyad import features
from beyond_the_dyad.masking import mask, mask_many


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A PAR - BUR, then F LON -> NTH", "<ORDER>, then <ORDER>"),
        ("A MUN S A BER - SIL", "<ORDER>"),
        ("F NTH C A LON - NWY", "<ORDER>"),
        ("Bud - Ser works", "<ORDER> works"),
        ("in Fall 1901", "in <SEASON> <NUM>"),
        ("Spring 1902 or S02?", "<SEASON> <NUM> or <SEASON>?"),
        ("England and Germany vs France", "<POW> and <POW> vs <POW>"),
        ("St. Petersburg and StP/NC", "<LOC> and <LOC>"),
        (
            "2 armies, 1 fleet, 3 SCs",
            "<NUM> <GAME>, <NUM> <GAME>, <NUM> <GAME>",
        ),
    ],
)
def test_game_content_is_masked(text, expected):
    assert mask(text).text == expected


@pytest.mark.parametrize(
    "text",
    [
        "I hate war.",
        "War is coming.",  # 句首的首字母大写不算证据
        "A war with you would be bad",
        "Fall back, I think.",
        "lol :) 8) <3 bla bla",
        "the fall of the empire",
    ],
)
def test_ordinary_words_are_kept(text):
    assert mask(text).text == text


def test_ambiguous_codes_need_formatting_or_order_syntax():
    assert mask("let's take War and con").text == "let's take <LOC> and con"
    assert mask("move to CON").text == "move to <LOC>"
    assert mask("next fall we strike").text == "next <SEASON> we strike"


def test_counts_by_category():
    counts = mask("A PAR - BUR and Russia in Spring 1901").counts
    assert counts["ORDER"] == 1
    assert counts["POW"] == 1
    assert counts["SEASON"] == 1
    assert counts["NUM"] == 1


def test_mask_tokens_count_as_words_but_never_as_features():
    f = features.extract("<LOC> is open. <POW> agrees")
    assert len(f.words) == 5
    # 以标记开头的句子不判断句首大小写
    assert f.opportunities["F16"] == 0
    assert sum(f.counts.values()) == 0


# 全部 17,289 条消息遮盖后文本与各类计数的 SHA256。有意修改规则
# 时，确认改动后更新这个值，并在提交说明里写明变化。
MASKING_SHA256 = (
    "6de2fdb854c12122d8950798c5440a813143013ff57e27369a5c4ffc113836bc"
)


def test_corpus_masking_unchanged(messages):
    texts, counts = mask_many(messages["messages"])
    payload = "\x1e".join(texts).encode("utf-8")
    payload += counts.to_numpy().astype("<i8").tobytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == MASKING_SHA256, (
        "全语料遮盖结果变了；如果是有意修改规则，请更新 MASKING_SHA256"
    )
