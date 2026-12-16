import pandas as pd
import pytest

from beyond_the_dyad import enron

OUTLOOK = """Thanks, I'll look at it tonight.

 -----Original Message-----
From: \tAllan, David
Sent:\tMonday, November 26, 2001 3:46 PM
To:\tCausholli, Monika
Subject:\tRE: New letter

I didn't save the electronic version.
"""

LOTUS = """Dennis, see attached




Dennis Howell
10/04/2000 02:17 PM


To: Larry Campbell/ET&S/Enron@ENRON
cc:

Subject: Docket 2.55(B)

Larry, could you take a look?
"""

FORWARD = """fyi
---------------------- Forwarded by Kay Mann/Corp/Enron on 10/02/2000 01:25
PM ---------------------------
Kay: per my voicemail ...
"""

WRAPPED = (
    "My meetings in Florida are scheduled for Feb 28, March 1 and March 2.  "
    "I do \nnot know when I will be leaving.\n\nKay"
)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (OUTLOOK, "Thanks, I'll look at it tonight."),
        (LOTUS, "Dennis, see attached"),
        (FORWARD, "fyi"),
        ("> quoted line\nmy answer", "my answer"),
        ("see file\n<< File: deal.xls >>\nthanks", "see file\nthanks"),
    ],
)
def test_clean_keeps_only_the_new_text(body, expected):
    assert enron.clean(body) == expected


def test_clean_joins_hard_wrapped_lines():
    text = enron.clean(WRAPPED)
    assert "I do not know when" in text
    # 空行仍然分段，短行不与下一行相连
    assert text.endswith("leaving.\n\nKay")


def test_mask_keeps_sentence_punctuation():
    assert enron.mask("Call 713-853-1234. See www.enron.com, or a@b.com!") == (
        "Call <NUM>. See <URL>, or <EMAIL>!"
    )
    assert enron.mask("($94.00) at 2:30pm") == "(<NUM>) at <NUM>"


@pytest.mark.parametrize(
    ("subject", "key"),
    [
        ("RE: FW:  Gallup  Facilities", "gallup facilities"),
        ("Re[2]: deal", "deal"),
        ("", ""),
    ],
)
def test_thread_key(subject, key):
    assert enron.thread_key(subject) == key


def test_addresses_are_lowercase_and_unique():
    field = "'Jeff.Dasovich@ENRON.com', jeff.dasovich@enron.com, x <a.b@c.org>"
    assert enron.addresses(field) == ["jeff.dasovich@enron.com", "a.b@c.org"]
    assert enron.addresses(None) == []


def test_custodian_aliases():
    raw = pd.DataFrame(
        {
            "user": ["allen-p"] * 14 + ["lay-k"] * 3,
            "folder": ["sent"] * 14 + ["sent_items"] * 3,
            "sender": ["phillip.allen@enron.com"] * 10
            + ["k..allen@enron.com"] * 3
            + ["ina.rangel@enron.com"]
            + ["rosalee.fleming@enron.com"] * 2
            + ["kenneth.lay@enron.com"],
        }
    )
    alias = enron.custodian_addresses(raw)
    assert alias == {
        "phillip.allen@enron.com": "phillip.allen@enron.com",
        "k..allen@enron.com": "phillip.allen@enron.com",
    }


@pytest.mark.enron
def test_corpus_structure():
    messages = enron.Processor().load()
    assert len(messages) == 65100
    assert messages.attrs["steps"] == {
        "files": 517401,
        "years": 516182,
        "unique": 253930,
        "private": 140236,
        "not_automatic": 139913,
        "with_text": 126264,
        "mutual": 65100,
    }
    assert messages["time"].is_monotonic_increasing
    assert (messages["sender"] != messages["recipient"]).all()
    pairs = set(zip(messages["sender"], messages["recipient"], strict=True))
    assert all((r, s) in pairs for s, r in pairs)
    assert (
        messages.loc[messages["custodian_sender"], "sender"].nunique() == 138
    )
    assert messages["text"].str.contains(r"[A-Za-z]").all()
