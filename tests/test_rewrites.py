import numpy as np
import pytest

from beyond_the_dyad import rewrites


@pytest.mark.parametrize("name", ["diplomacy", "enron"])
def test_rewrite_validation_separates_style_from_content(name):
    original = rewrites.rates(
        name,
        [
            "I think we should move together. Thanks!",
            "Maybe you could support me? I'd appreciate it.",
            "We are not attacking you, I promise.",
        ],
    )
    rewritten = {
        "content": original.copy(),
        "formal": rewrites.rates(
            name,
            [
                "I believe that we should move together. Thank you.",
                "Perhaps you could support me? I would appreciate it.",
                "We are not attacking you. I promise.",
            ],
        ),
        "casual": rewrites.rates(
            name,
            [
                "i think we should move together lol thanks!!",
                "maybe u could support me? i'd appreciate it :)",
                "we're not attacking you i promise haha",
            ],
        ),
    }
    table = rewrites.validation(original, rewritten).set_index("feature")
    assert (table["content_change"].dropna() == 0).all()
    # 随意版本小写句首和缩约更多
    assert table.loc["F16", "casual_minus_formal"] > 0
    assert table.loc["F12", "casual_minus_formal"] > 0


def test_instructions_name_the_genre():
    text = rewrites.instruction("enron", "content")
    assert "work email" in text and "names, dates, numbers" in text
    assert "Diplomacy" in rewrites.instruction("diplomacy", "formal")


def test_sample_draws_learner_messages_of_moderate_length(diplomacy):
    sample = rewrites.sample(diplomacy, 50, seed=1)
    assert len(sample) == 50
    words = sample["masked"].map(
        lambda t: len(rewrites.features.analysis_words(t))
    )
    assert words.between(rewrites.MIN_WORDS, rewrites.MAX_WORDS).all()


def test_similarities_mask_with_the_corpus_rules(monkeypatch):
    seen = {}

    class Encoder:
        def __init__(self, name):
            self.name = name

        def encode(self, texts, batch_size):
            seen.setdefault(self.name, []).extend(texts)
            return np.ones((len(texts), 1), dtype=np.float32)

    monkeypatch.setattr(rewrites, "load_encoder", lambda n, d: Encoder(n))
    text = "Call Jeff Skilling at 713-853-6789 about the Dynegy deal."
    versions = {k: [text] for k in ("original", *rewrites.KINDS)}
    out = rewrites.similarities("enron", versions, "cpu")
    assert set(out) == {
        f"{e}_{a}_{b}" for e in ("mpnet", "cisr") for a, b in rewrites.PAIRS
    }
    assert seen["mpnet"][0] == text
    assert seen["cisr"][0] == rewrites.corpus.mask("enron", [text])[0]
    assert seen["cisr"][0] != text
