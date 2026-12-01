"""Prepare all four representations without scoring unreviewed challenge items."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from run_probe import encode
import numpy as np
import torch

import baseline_features as v0
import baseline_features_v1 as v1

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project/data/style-probes/challenge-001"
OUT = ROOT / "project/results/style_challenge_001"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-encoders", action="store_true",
                        help="Reuse verified vectors for identical texts, pinned models and encoding code; refresh baseline outputs only.")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    triplets = json.loads((DATA / "triplets.json").read_text())
    records = [{"record_id": f"{p['probe_id']}:{key}", "text": p["texts"][key],
                "feature_id": p["feature_id"], "role": p["evaluation_role"]}
               for p in triplets for key in "ABC"]
    assert len(records) == 108 and len({r["record_id"] for r in records}) == 108
    (OUT / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    for name, module in (("v0", v0), ("v1", v1)):
        (OUT / f"baseline_{name}.jsonl").write_text("".join(
            json.dumps({"record_id": r["record_id"], **module.extract(r["text"])}, ensure_ascii=False)+"\n"
            for r in records))
    model_path = ROOT / "project/results/style_probe_v0/model_manifest.json"
    entries = json.loads(model_path.read_text())
    tokenization = []
    if args.reuse_encoders:
        previous = json.loads((OUT / "manifest.json").read_text())
        for p in (DATA / "triplets.json", model_path, Path(__file__).with_name("run_probe.py")):
            assert previous["source_sha256"][str(p.relative_to(ROOT))] == sha(p), "Encoding inputs changed; cannot reuse."
        tokenization = json.loads((OUT / "tokenization_audit.json").read_text())
    for name, entry in entries.items():
        if args.reuse_encoders:
            saved = np.load(OUT / f"{name}_embeddings.npz")
            assert saved["ids"].tolist() == [r["record_id"] for r in records]
            assert saved["normalized"].shape == (len(records), 768)
            assert np.isfinite(saved["raw"]).all() and np.isfinite(saved["normalized"]).all()
            assert np.allclose(np.linalg.norm(saved["normalized"], axis=1), 1, atol=1e-5)
            print(f"Reused verified {name} vectors", flush=True)
            continue
        print(f"Encoding {name}: {len(records)} challenge rows", flush=True)
        raw, normalized, info = encode(records, entry)
        np.savez_compressed(OUT / f"{name}_embeddings.npz", ids=np.array([r["record_id"] for r in records]),
                            raw=raw, normalized=normalized)
        tokenization.extend(dict(row, model=name) for row in info)
        print(f"Ready {name}: {normalized.shape}", flush=True)
    (OUT / "tokenization_audit.json").write_text(json.dumps(tokenization, indent=2)+"\n")
    summary = {"prepared_on": "2026-12-01", "triplets": 36, "records": len(records),
               "baseline_coordinates": 18, "encoder_dimensions": 768,
               "truncated_encoder_rows": sum(r["truncated"] for r in tokenization),
               "scores_computed": False, "review_status": "pending_independent_review",
               "encoder_reuse_on_this_run": args.reuse_encoders,
               "policy": "Representations only; no accuracy or ranking before reviewing item roles and validity.",
               "model_revisions": {name: entry["revision"] for name,entry in entries.items()},
               "environment": {name:importlib.metadata.version(name) for name in ("torch","transformers","numpy")},
               "source_sha256": {str(p.relative_to(ROOT)):sha(p) for p in
                                 (DATA / "triplets.json", DATA / "manifest.json", model_path, Path(__file__),
                                  Path(__file__).with_name("run_probe.py"),
                                  Path(__file__).with_name("baseline_features.py"),
                                  Path(__file__).with_name("baseline_features_v1.py"))},
               "encoder_artifact_sha256": {name:sha(OUT / f"{name}_embeddings.npz") for name in entries},
               "inference": "Pinned local snapshots, CPU float32, batch 8, frozen eval, no training or text upload."}
    (OUT / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in {"source_sha256","environment"}}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
