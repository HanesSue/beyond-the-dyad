"""结果不覆盖、哈希可检验；非有限／截断状态传入认知观测层。"""

import json

import numpy as np
import pandas as pd
import pytest

from _shared import verify_run_manifest
from cognitive_model.config import ExperimentConfig
from cognitive_model.data import Observations, load_observations
from cognitive_model.fitting import run_fold
from model_comparison import save_fold


def test_saved_run_is_auditable_and_cannot_be_overwritten(tmp_path):
    n = 60
    messages = pd.DataFrame({"game_id": [1] * 30 + [2] * 30,
                             "absolute_message_index": list(range(30)) * 2,
                             "speakers": ["A", "B"] * 30, "receivers": ["B", "A"] * 30,
                             "years": 1901, "seasons": "Spring"})
    config = ExperimentConfig(n_components=2, calibration_messages=2,
                              tau2_grid=(0.0, 1.0), output_noise_sd_grid=(1.0,))
    data = Observations(messages, np.random.default_rng(1).normal(size=(n, 6)), np.ones(n, bool), {"fixture": True})
    result = run_fold(data, config, test_games=(2,))
    out = tmp_path / "run"
    save_fold(result, out)
    manifest = verify_run_manifest(out)
    assert manifest["data"] == {"fixture": True}
    assert manifest["test_games"] == [2]
    assert "predictions-hierarchical.npz" in manifest["output_sha256"]
    before = (out / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        save_fold(result, out)
    assert before == (out / "manifest.json").read_bytes()
    (out / "comparison.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="哈希"):
        verify_run_manifest(out)


def test_observations_preserve_cached_validity_and_raw_hashes(monkeypatch, tmp_path):
    import cognitive_model.data as module
    for split in ("train", "validation", "test"):
        (tmp_path / f"{split}.jsonl").write_text("{}", encoding="utf-8")
    class FakeProcessor:
        data_dir = tmp_path
        def load(self):
            return pd.DataFrame({"messages": ["a", "b"]})
    monkeypatch.setattr(module, "Processor", FakeProcessor)
    monkeypatch.setattr(module.embeddings, "encode_messages", lambda *args: np.zeros((2, 768)))
    monkeypatch.setattr(module.embeddings, "cached_metadata", lambda *args: {
        "valid": np.array([True, False]), "provenance": {"truncated_messages": 1}})
    data = load_observations("cisr")
    assert data.valid.tolist() == [True, False]
    assert len(data.provenance["raw_sha256"]) == 3
