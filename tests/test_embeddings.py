import numpy as np
import pandas as pd
import pytest

from beyond_the_dyad import embeddings, forms
from beyond_the_dyad.embeddings import analysis


@pytest.mark.embed
@pytest.mark.parametrize("name", ["cisr", "styledistance"])
def test_reproduces_reference_vectors(name, messages, test_data):
    """与 12 条消息的参考向量对照。

    参考向量取自 commit e351b87 发布的向量，含最长的 4 条消息。
    """
    with np.load(test_data / "embedding_reference.npz") as reference:
        rows, expected = reference["rows"], reference[name]
        np.testing.assert_array_equal(
            messages["absolute_message_index"].to_numpy()[rows],
            reference["absolute_message_index"],
        )
    encoder = embeddings.load_encoder(name)
    vectors = encoder.encode(messages["messages"].iloc[rows].tolist())
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    cosine = (vectors * expected).sum(axis=1)
    assert cosine.min() > 0.9999, f"最小余弦 {cosine.min():.6f}"


@pytest.mark.embed
@pytest.mark.parametrize("name", ["luar", "mpnet"])
def test_other_encoders_give_unit_vectors(name):
    encoder = embeddings.load_encoder(name)
    texts = ["lol ok", "Could you support me into <LOC>?", "ok"]
    vectors = encoder.encode(texts)
    assert vectors.shape == (3, embeddings.ENCODERS[name].dimension)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    # 批次和顺序不影响结果
    single = encoder.encode(texts[1:2])
    np.testing.assert_allclose(single[0], vectors[1], atol=1e-5)
    np.testing.assert_allclose(
        vectors[0] @ vectors[2], vectors[2] @ vectors[0]
    )


@pytest.mark.embed
@pytest.mark.parametrize("name", ["cisr", "styledistance", "mpnet"])
def test_max_tokens_and_tokenizer_match_the_model(name):
    encoder = embeddings.load_encoder(name)
    spec = embeddings.ENCODERS[name]
    assert encoder.model.max_seq_length == spec.max_tokens
    texts = ["lol ok", " Could you support me into place?\n"]
    assert embeddings.token_lengths(
        name, texts
    ).tolist() == encoder.token_lengths(texts)


def test_text_variants_keep_rows(messages):
    head = messages.head(50)
    variants = {v: embeddings.texts(head, v) for v in embeddings.TEXT_VARIANTS}
    assert all(len(texts) == 50 for texts in variants.values())
    assert variants["author"][0] == forms.encoder_text(
        forms.author_text(head["messages"].iloc[0]).text
    )


def test_pca_scores_are_standardized_and_reproducible():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(500, 3)) * [5, 3, 2]
    x = latent @ rng.normal(size=(3, 20)) + rng.normal(0, 0.1, (500, 20))
    reduction = embeddings.fit_pca(x, n_components=3)
    scores = reduction.transform(x)
    np.testing.assert_allclose(scores.std(0, ddof=1), 1, atol=1e-8)
    np.testing.assert_allclose(scores.mean(0), 0, atol=1e-8)
    assert reduction.truncate(2).transform(x).shape == (500, 2)
    spectrum = embeddings.spectrum(embeddings.fit_pca(x))
    assert spectrum["components_for"]["90%"] <= 3


def test_parallel_analysis_finds_planted_dimensions():
    rng = np.random.default_rng(1)
    latent = rng.normal(size=(2000, 4))
    x = latent @ rng.normal(size=(4, 30)) + rng.normal(size=(2000, 30))
    result = embeddings.parallel_analysis(x, n_permutations=3, seed=0)
    assert result["retained"] == 4


def test_subspace_overlap_and_explained_share():
    q = np.linalg.qr(np.random.default_rng(2).normal(size=(10, 3)))[0].T
    assert analysis.subspace_overlap(q, q) == pytest.approx(1)
    assert analysis.subspace_overlap(q[:1], q[1:2]) == pytest.approx(0)
    scores = np.array([[1.0], [1.0], [-1.0], [-1.0]])
    groups = pd.DataFrame({"g": ["a", "a", "b", "b"], "h": ["a", "b"] * 2})
    share = analysis.explained_share(scores, groups)
    assert share.loc["g", "PC1"] == pytest.approx(1)
    assert share.loc["h", "PC1"] == pytest.approx(0)


def test_probe_recovers_a_linear_target():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 5))
    target = pd.DataFrame({"y": x @ [1, -1, 0, 0, 0.5]})
    target.loc[:10, "y"] = np.nan
    games = np.repeat(np.arange(6), 100)
    result = analysis.probe(x, target, games)
    assert result.loc[0, "n"] == 589
    assert result.loc[0, "r2"] > 0.99
