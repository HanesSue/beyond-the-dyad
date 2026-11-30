"""Run the 18-feature prototype and two pinned local encoders on one small batch."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_HOME"] = str(ROOT / ".cache/style-probe/torch")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from baseline_features import FEATURES, LEXICA, extract, distance

DATA = ROOT / "project/data/style-probes"
OUT = ROOT / "project/results/style_probe_v0"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def encode(records, entry):
    snapshot = ROOT / entry["snapshot"]
    transformer = next(m for m in entry["modules"] if m["type"].endswith("Transformer"))
    allowed = {"Transformer", "Pooling", "Normalize"}
    if any(m["type"].split(".")[-1] not in allowed for m in entry["modules"]):
        raise RuntimeError("Unsupported sentence-transformer module; refuse approximate loading.")
    pool = entry["pooling"]
    if not pool.get("pooling_mode_mean_tokens") or any(pool.get(k, False) for k in (
        "pooling_mode_cls_token", "pooling_mode_max_tokens", "pooling_mode_mean_sqrt_len_tokens",
        "pooling_mode_weightedmean_tokens", "pooling_mode_lasttoken",
    )):
        raise RuntimeError("This runner requires exactly the released mean-pooling setup.")
    model_path = snapshot / transformer["path"]
    config_path = model_path / "sentence_bert_config.json"
    max_length = json.loads(config_path.read_text()).get("max_seq_length", 512) if config_path.exists() else 512
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    model.eval().to(device="cpu", dtype=torch.float32)
    raw, info = [], []
    for start in range(0, len(records), 8):
        chunk = records[start:start + 8]
        texts = [r["text"] for r in chunk]
        token_lengths = [len(tokenizer(t, truncation=False)["input_ids"]) for t in texts]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        raw.append(pooled.float().cpu().numpy())
        info.extend({
            "record_id": r["record_id"], "tokens_before_truncation": n,
            "max_sequence_length": max_length, "truncated": n > max_length,
        } for r, n in zip(chunk, token_lengths))
    raw = np.concatenate(raw).astype(np.float32)
    normalized = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    assert np.isfinite(normalized).all()
    assert np.allclose(np.linalg.norm(normalized, axis=1), 1, atol=1e-5)
    del model
    return raw, normalized, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    probes = json.loads((DATA / "development-triplets.json").read_text())
    humans = [json.loads(line) for line in (DATA / "human-message-sample.jsonl").read_text().splitlines()]
    records = []
    for p in probes:
        for role, text in p["texts"].items():
            records.append({"record_id": f"{p['probe_id']}:{role}", "origin": "constructed", "text": text})
    records.extend(dict(r, record_id=r["message_id"]) for r in humans)
    ids = [r["record_id"] for r in records]
    positions = {rid: i for i, rid in enumerate(ids)}
    assert len(positions) == len(records)
    (OUT / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))

    baseline = {r["record_id"]: extract(r["text"]) for r in records}
    (OUT / "baseline_details.jsonl").write_text("".join(
        json.dumps({"record_id": rid, **baseline[rid]}, ensure_ascii=False) + "\n" for rid in ids
    ))
    feature_rows = []
    for r in records:
        for fid, label, group in FEATURES:
            f = baseline[r["record_id"]]["features"][fid]
            feature_rows.append({
                "record_id": r["record_id"], "origin": r["origin"], "feature_id": fid,
                "feature": label, "group": group, "count": f["count"],
                "opportunity": f["opportunity"], "valid": f["valid"],
                "value": f["value"], "requires_manual_review": f["requires_manual_review"],
            })
    write_csv(OUT / "baseline_features.csv", feature_rows)
    (OUT / "baseline_definition.json").write_text(json.dumps({
        "version": "development_v0", "features": FEATURES, "lexica": LEXICA,
        "distance": "Group-balanced L1 of common-valid unstandardized rates. Not a calibrated style scale.",
        "complex_features": ["F07", "F12", "F18"],
    }, ensure_ascii=False, indent=2) + "\n")

    model_entries = json.loads((OUT / "model_manifest.json").read_text())
    matrices = {}
    truncation = []
    for name, entry in model_entries.items():
        print(f"Encoding {name}: {len(records)} rows", flush=True)
        raw, normalized, info = encode(records, entry)
        np.savez_compressed(OUT / f"{name}_embeddings.npz", ids=np.array(ids), raw=raw, normalized=normalized)
        matrices[name] = normalized
        truncation.extend(dict(row, model=name) for row in info)
        print(f"Finished {name}: shape={normalized.shape}", flush=True)
    write_csv(OUT / "tokenization_audit.csv", truncation)

    comparison = []
    for p in probes:
        a, b, c = [f"{p['probe_id']}:{role}" for role in ("A", "B", "C")]
        estimates = {"baseline": (distance(baseline[a], baseline[b]), distance(baseline[a], baseline[c]))}
        for method, matrix in matrices.items():
            va, vb, vc = [matrix[positions[rid]] for rid in (a, b, c)]
            estimates[method] = (
                {"distance": float(np.clip(1 - va @ vb, 0, 2))},
                {"distance": float(np.clip(1 - va @ vc, 0, 2))},
            )
        for method, (sd, cd) in estimates.items():
            margin = sd["distance"] - cd["distance"]
            score = 0.5 if abs(margin) <= 1e-7 else float(margin > 0)
            comparison.append({
                "probe_id": p["probe_id"], "family": p["family"], "target": p["target"],
                "review_status": p["review_status"], "method": method,
                "style_distance": sd["distance"], "content_distance": cd["distance"],
                "margin": margin, "diagnostic_score": score,
                "common_style_dimensions": sd.get("common_valid_dimensions", ""),
                "common_content_dimensions": cd.get("common_valid_dimensions", ""),
            })
    write_csv(OUT / "probe_comparison.csv", comparison)
    counts = {}
    for method in ("baseline", *matrices):
        selected = [r for r in comparison if r["method"] == method]
        counts[method] = {
            "positive": sum(r["diagnostic_score"] == 1 for r in selected),
            "ties": sum(r["diagnostic_score"] == .5 for r in selected),
            "negative": sum(r["diagnostic_score"] == 0 for r in selected),
            "mean_diagnostic_score": float(np.mean([r["diagnostic_score"] for r in selected])),
            "note": "Development diagnostic only; not independent accuracy or a significance test.",
        }
    summary = {
        "records": len(records), "constructed": 3 * len(probes), "human": len(humans),
        "triplets": len(probes), "human_games": len({r["game_id"] for r in humans}),
        "truncated_rows": sum(x["truncated"] for x in truncation),
        "comparison": counts,
        "human_length_distribution": dict(Counter("short" if m["n_whitespace_tokens"] <= 7 else
            "medium" if m["n_whitespace_tokens"] <= 20 else "long" for m in humans)),
    }
    coverage = []
    for fid, label, group in FEATURES:
        entries = [baseline[r["message_id"]]["features"][fid] for r in humans]
        coverage.append({
            "feature_id": fid, "feature": label, "group": group,
            "n_messages": len(entries), "valid_messages": sum(e["valid"] for e in entries),
            "messages_with_hit": sum(e["count"] > 0 for e in entries),
            "total_count": sum(e["count"] for e in entries),
            "total_opportunity": sum(e["opportunity"] for e in entries),
            "manual_review_messages": sum(e["requires_manual_review"] for e in entries),
        })
    write_csv(OUT / "human_feature_coverage.csv", coverage)
    neighbors = []
    human_ids = [r["message_id"] for r in humans]
    for method, vectors in matrices.items():
        indices = [positions[rid] for rid in human_ids]
        hv = vectors[indices]
        sim = hv @ hv.T
        for i, row in enumerate(humans):
            order = np.argsort(-sim[i])
            for rank, j in enumerate([int(x) for x in order if x != i][:2], 1):
                other = humans[j]
                neighbors.append({
                    "method": method, "query_id": row["message_id"], "rank": rank,
                    "neighbor_id": other["message_id"], "cosine_similarity": float(sim[i, j]),
                    "same_text": row["text"] == other["text"], "same_game": row["game_id"] == other["game_id"],
                    "query_text": row["text"], "neighbor_text": other["text"],
                })
    write_csv(OUT / "human_nearest_neighbors.csv", neighbors)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "huggingface-hub", "numpy", "tokenizers")}
    (OUT / "run_manifest.json").write_text(json.dumps({
        "executed_at_utc": datetime.now(timezone.utc).isoformat(), "study_date": "2026-11-30",
        "python": sys.version, "platform": platform.platform(), "versions": versions,
        "device": "cpu", "dtype": "float32", "threads": 4, "batch_size": 8, "dropout": "disabled via eval()",
        "pooling": "Official attention-mask-aware mean pooling, then L2 normalization for cosine comparisons.",
        "inference": "Local files only; no text uploaded. No sentence-transformers dependency; identical released mean-pooling operation implemented with transformers.",
        "raw_text_only": True, "training_or_fine_tuning": False,
        "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")},
        "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (DATA / "development-triplets.json", DATA / "human-message-sample.jsonl")},
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
