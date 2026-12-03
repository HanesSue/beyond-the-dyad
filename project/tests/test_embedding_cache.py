"""缓存导入后可无模型运行，身份与截断状态不能在重构中丢失。"""

import numpy as np
import pandas as pd
import pytest

from beyond_the_dyad import embeddings


@pytest.fixture
def messages():
    return pd.DataFrame({"game_id": [1, 1], "absolute_message_index": [0, 1], "messages": ["same", "same"]})


def write_cache(folder, messages, **changes):
    vectors = np.zeros((2, 768), np.float32)
    vectors[:, 0] = 1
    data = {"vectors": vectors, "schema_version": embeddings.CACHE_VERSION,
            "encoder_revision": embeddings.ENCODERS["cisr"].revision,
            "text_sha256": embeddings.message_digest(messages),
            "game_id": messages["game_id"].to_numpy(),
            "absolute_message_index": messages["absolute_message_index"].to_numpy(),
            "token_lengths": np.array([5, 600]), "max_sequence_length": 512,
            "truncated": np.array([False, True])}
    data.update(changes)
    np.savez_compressed(embeddings.cache_path("cisr", folder), **data)
    return vectors


def test_matching_cache_needs_no_encoder(messages, tmp_path, monkeypatch):
    expected = write_cache(tmp_path, messages)
    def fail(*args, **kwargs):
        raise AssertionError("不应加载编码器")
    monkeypatch.setattr(embeddings, "load_encoder", fail)
    actual = embeddings.encode_messages(messages, "cisr", cache_dir=tmp_path)
    np.testing.assert_array_equal(actual, expected)
    status = embeddings.cached_metadata(messages, "cisr", cache_dir=tmp_path)
    assert status["valid"].tolist() == [True, False]
    assert status["provenance"]["truncated_messages"] == 1


@pytest.mark.parametrize("changes", [{"game_id": np.array([1, 2])},
                                    {"absolute_message_index": np.array([1, 0])},
                                    {"encoder_revision": "wrong"},
                                    {"vectors": np.ones((2, 4))},
                                    {"truncated": np.array([False, False])},
                                    {"schema_version": 0}])
def test_incompatible_cache_is_rejected(messages, tmp_path, changes):
    write_cache(tmp_path, messages, **changes)
    with pytest.raises(ValueError, match="缓存"):
        embeddings.cached_metadata(messages, "cisr", cache_dir=tmp_path)


def test_missing_token_status_is_not_silently_assumed_valid(messages, tmp_path):
    np.savez_compressed(embeddings.cache_path("cisr", tmp_path), vectors=np.ones((2, 768)),
                        text_sha256=embeddings.message_digest(messages))
    with pytest.raises(ValueError):
        embeddings.cached_metadata(messages, "cisr", cache_dir=tmp_path)


def test_new_encoding_persists_truncation_status(messages, tmp_path, monkeypatch):
    class FakeEncoder:
        max_seq_length = 512
        def tokenizer(self, texts):
            return {"input_ids": [[0] * 5, [0] * 600]}
        def encode(self, texts, **kwargs):
            vectors = np.zeros((2, 768), np.float32)
            vectors[:, 0] = 1
            return vectors
    monkeypatch.setattr(embeddings, "load_encoder", lambda *args: FakeEncoder())
    with pytest.warns(UserWarning, match="截断"):
        embeddings.encode_messages(messages, "cisr", cache_dir=tmp_path)
    assert embeddings.cached_metadata(messages, "cisr", tmp_path)["valid"].tolist() == [True, False]
