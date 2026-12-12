import hashlib

import numpy as np
import pytest

from beyond_the_dyad import forms

INDEX = {fid: j for j, fid in enumerate(forms.FORM_IDS)}


def form(text, fid):
    r = forms.extract(text)
    return r.counts[INDEX[fid]], r.opportunities[INDEX[fid]]


def test_twenty_forms_with_definitions():
    assert len(forms.FORMS) == 20
    records = forms.definitions()
    assert [r["id"] for r in records] == list(forms.FORM_IDS)
    assert sum("lexicon" in r for r in records) == 10


def test_emoticon_letters_are_not_analysis_words():
    r = forms.extract("I can help :D")
    assert r.counts[0] == 1 and r.opportunities[0] == 3
    assert form("I can help :D", "emoticon_message") == (1, 1)


def test_contractions_are_expanded_and_choices_counted():
    assert form("I'm sure we do not", "contraction_choice") == (1, 2)
    assert form("I'm sure we do not", "negation_forms") == (1, 6)
    # he's 可能是 he is 也可能是 he has，不计入缩约选择
    r = forms.extract("he's here")
    assert r.excluded_contractions == ("he's",)
    assert form("he's here", "contraction_choice") == (0, 0)
    assert form("he's here", "auxiliary_word_forms") == (1, 3)


def test_missing_is_distinguished_from_zero():
    r = forms.extract("Hello.")
    j = INDEX["contraction_choice"]
    assert r.opportunities[j] == 0
    assert np.isnan(forms.matrix([r]).values[0, j])
    assert form("Hello.", "terminal_period_message") == (1, 1)
    assert form("Wait...", "terminal_period_message") == (0, 1)


def test_sentence_starts_skip_place_and_country_names():
    assert form("France is moving. we agree.", "lowercase_starts") == (1, 1)
    assert form("i think so", "lowercase_i") == (1, 1)


def test_unresolved_quotation_voids_the_message():
    r = forms.extract('The label is "a clear plan".')
    assert r.author.unresolved_quotations == ('"a clear plan"',)
    assert not r.author.usable and not r.valid.any()
    m = forms.matrix([r])
    assert not m.value_valid.any() and np.isnan(m.values).all()


def test_reported_quotation_and_reply_lines_are_removed():
    r = forms.extract('He said "we attack now" and I agree')
    assert r.author.other_quotations == ('"we attack now"',)
    assert "attack" not in r.author.text and r.author.usable
    assert form('He said "we attack now"', "first_person_plural") == (0, 2)
    r = forms.extract("> earlier text\nsounds good")
    assert r.author.text == "sounds good" and r.author.block_quote_removed


def test_list_introduction_makes_sentence_starts_ambiguous():
    r = forms.extract("We could either\n1. move north\n2. hold")
    assert r.ambiguous_segments
    assert not r.valid[INDEX["lowercase_starts"]]
    assert r.valid.sum() == 19


@pytest.mark.parametrize(
    "a, b",
    [
        ("We can wait.", "We can advance."),
        ("I will open the window.", "I will close the drawer."),
        ("We could review the folder.", "We could inspect the package."),
        (
            "The driver might open the window.",
            "The courier might close the drawer.",
        ),
        (
            "Our army can inspect the tunnel.",
            "Our fleet can repair the engine.",
        ),
        ("They have many detailed plans.", "They have many broken tools."),
        ("You should inspect the room.", "You should repair the roof."),
        ("We will not open the door.", "We will not close the shop."),
    ],
)
def test_content_words_do_not_change_forms(a, b):
    x, y = forms.extract(a), forms.extract(b)
    np.testing.assert_array_equal(x.counts, y.counts)
    np.testing.assert_array_equal(x.opportunities, y.opportunities)


def test_encoder_text_masks_content_and_keeps_case():
    assert (
        forms.encoder_text("ENGLAND moves an Army to vienna and North Sea")
        == "COUNTRY moves an Unit to place and Place"
    )


@pytest.mark.parametrize("text", ["", "   ", "\n\n", "...", "😀"])
def test_degenerate_texts(text):
    r = forms.extract(text)
    assert ((r.counts >= 0) & (r.counts <= r.opportunities)).all()


# 全部 17,289 条消息的 counts、opportunities、count_valid 与作者文本的
# SHA256，和小组 forms20 生成器（commit 8d0830c 的
# beyond-the-dyad-style-generator）的输出一致。有意修改规则时，确认
# 改动后更新这两个值，并在提交说明里写明哪些形式变了。
FORMS_SHA256 = (
    "0322be49ce6f2312d2b11ab6d361829e83a0b850d437a30a54f8c4722a2b8c09"
)
AUTHOR_TEXT_SHA256 = (
    "16d5b6d230eadde063850cd38392a01b9be7e47672a04e4207989c11ede54b4a"
)


def test_corpus_forms_unchanged(messages):
    records = [forms.extract(t) for t in messages["messages"]]
    m = forms.matrix(records)
    assert m.counts.shape == (len(messages), 20)
    assert ((m.counts >= 0) & (m.counts <= m.opportunities)).all()
    assert sum(not r.author.usable for r in records) == 227
    digest = hashlib.sha256(
        m.counts.astype("<i8").tobytes()
        + m.opportunities.astype("<i8").tobytes()
        + m.count_valid.tobytes()
    ).hexdigest()
    assert digest == FORMS_SHA256, (
        "全语料 forms20 结果变了；如果是有意修改规则，请更新 FORMS_SHA256"
    )
    own = "\x1e".join(r.author.text for r in records)
    assert hashlib.sha256(own.encode("utf-8")).hexdigest() == (
        AUTHOR_TEXT_SHA256
    )
