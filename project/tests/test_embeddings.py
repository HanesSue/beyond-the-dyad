import numpy as np
import pytest

from beyond_the_dyad import embeddings


@pytest.mark.embed
@pytest.mark.parametrize("name", sorted(embeddings.ENCODERS))
def test_reproduces_reference_vectors(name, messages, test_data):
    """与 12 条消息的参考向量对照（取自 commit e351b87 发布的向量，含最长的 4 条消息）。

    需要 ``uv sync --extra embed``；第一次运行会下载两个编码器，各约 500 MB。
    """
    pytest.importorskip("sentence_transformers")
    with np.load(test_data / "embedding_reference.npz") as reference:
        rows, expected = reference["rows"], reference[name]
        np.testing.assert_array_equal(messages["absolute_message_index"].to_numpy()[rows],
                                      reference["absolute_message_index"])
    vectors = embeddings.encode(messages["messages"].iloc[rows].tolist(), embeddings.load_encoder(name))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    cosine = (vectors * expected).sum(axis=1)
    assert cosine.min() > 0.9999, f"最小余弦 {cosine.min():.6f}"


def test_centroid():
    unit, norm = embeddings.centroid(np.array([[1.0, 0.0], [0.0, 1.0]]))
    np.testing.assert_allclose(unit, [2 ** -0.5, 2 ** -0.5])
    assert norm == pytest.approx(2 ** -0.5)
    assert embeddings.centroid(np.empty((0, 2))) == (None, None)
