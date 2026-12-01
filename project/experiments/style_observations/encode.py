"""Reuse exact pilot rows and encode only the rest, with resumable shards."""

from __future__ import annotations

import json
import sqlite3
import sys
import importlib.metadata

import numpy as np

from common import ROOT, DATA, CACHE, CODE, METHODS, sha, readlines, dump, lines, text_sha

sys.path.insert(0, str(ROOT / "project/experiments/style_probe"))
from run_probe import encode
import torch


def main():
    records = readlines(DATA / "messages.jsonl")
    ids = [r["record_id"] for r in records]
    position = {rid:i for i,rid in enumerate(ids)}
    prep = json.loads((DATA / "preparation_manifest.json").read_text())
    for name, expected in prep["artifact_sha256"].items(): assert sha(DATA/name) == expected
    pilot_dir = ROOT / "project/results/style_reliability_001"
    prior = json.loads((pilot_dir/"inference_manifest.json").read_text())
    for path, expected in prior["source_sha256"].items(): assert sha(ROOT/path)==expected, path
    pilot = readlines(ROOT / "project/data/style-reliability/pilot-001/records.jsonl")
    for r in pilot: assert records[position[r["record_id"]]]["text"] == r["text"]
    tokenization = json.loads((pilot_dir/"tokenization_audit.json").read_text())
    old_audit = {(r["model"], r["record_id"]): r for r in tokenization}
    model_manifest = ROOT / "project/results/style_probe_v0/model_manifest.json"
    models = json.loads(model_manifest.read_text())
    torch.manual_seed(0)
    torch.set_num_threads(4)
    embedding_assets, audits = {}, []
    for method in METHODS:
        entry = models[method]
        for filename, details in entry["files"].items():
            assert sha(ROOT / entry["snapshot"] / filename) == details["sha256"], filename
        oldpath = ROOT / prior["embeddings"][method]["path"]
        assert sha(oldpath) == prior["embeddings"][method]["sha256"]
        old = np.load(oldpath)
        assert old["ids"].tolist() == [r["record_id"] for r in pilot]
        # Materialize once: NpzFile access decompresses the array on each access.
        old_vectors = old["vectors"]
        vectors = np.zeros((len(ids),768), np.float32)
        filled = np.zeros(len(ids), bool)
        info_by_id = {}
        for i,r in enumerate(pilot):
            rid = r["record_id"]; ix = position[rid]
            vectors[ix] = old_vectors[i]; filled[ix] = True
            info_by_id[rid] = {**old_audit[(method,rid)], "reused_pilot": True, "valid": bool(np.isfinite(vectors[ix]).all())}
        remaining = [r for i,r in enumerate(records) if not filled[i]]
        shard_dir = CACHE / "shards" / method
        shard_dir.mkdir(parents=True, exist_ok=True)
        for start in range(0,len(remaining),1024):
            chunk = remaining[start:start+1024]
            shard = shard_dir / f"{start:05}.npz"
            audit = shard.with_suffix(".json")
            if shard.exists() and audit.exists():
                stored = json.loads(audit.read_text())
                assert stored["revision"] == entry["revision"]
                assert stored["text_sha256"] == [text_sha(r["text"]) for r in chunk]
                assert stored["artifact_sha256"] == sha(shard)
                z = np.load(shard)
                assert z["ids"].tolist() == [r["record_id"] for r in chunk]
                unit, info = z["vectors"], stored["tokenization"]
            else:
                print(f"{method}: encode new rows {start+1}–{start+len(chunk)} / {len(remaining)}",flush=True)
                raw, unit, info = encode(chunk,entry)
                np.savez_compressed(shard, ids=np.array([r["record_id"] for r in chunk]), vectors=unit,
                                    raw_norm=np.linalg.norm(raw,axis=1))
                dump(audit,{"revision":entry["revision"],"text_sha256":[text_sha(r["text"]) for r in chunk],
                    "artifact_sha256":sha(shard),"tokenization":info})
            for r,v,a in zip(chunk,unit,info,strict=True):
                ix = position[r["record_id"]]
                vectors[ix]=v; filled[ix]=True
                info_by_id[r["record_id"]]={**a,"model":method,"reused_pilot":False,"valid":bool(np.isfinite(v).all())}
            print(f"{method}: {len(pilot)+min(start+1024,len(remaining))}/{len(records)} observations available",flush=True)
        assert filled.all() and np.isfinite(vectors).all()
        assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
        path = CACHE / f"{method}_unit_vectors.npz"
        np.savez_compressed(path,ids=np.array(ids),vectors=vectors)
        embedding_assets[method]={"path":str(path.relative_to(ROOT)),"sha256":sha(path),"shape":list(vectors.shape),
            "revision":entry["revision"],"reused_rows":len(pilot),"newly_encoded_rows":len(remaining)}
        audits.extend({**info_by_id[rid],"record_id":rid,"row_index":i,"model":method} for i,rid in enumerate(ids))
    lines(DATA / "embedding_index.jsonl",audits)
    db = sqlite3.connect(CACHE/"observations.sqlite")
    with db:
        db.execute("DELETE FROM embedding_status")
        db.executemany("INSERT INTO embedding_status VALUES(?,?,?,?,?,?,?,?)",(
            (r["record_id"],r["model"],r["row_index"],r["tokens_before_truncation"],r["max_sequence_length"],
             int(r["truncated"]),int(r["valid"]),int(r["reused_pilot"])) for r in audits))
    db.close()
    dump(DATA/"encoding_manifest.json",{"assets":embedding_assets,"audit_sha256":sha(DATA/"embedding_index.jsonl"),
        "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in [model_manifest, DATA/"preparation_manifest.json",
            pilot_dir/"inference_manifest.json",pilot_dir/"tokenization_audit.json",CODE/"encode.py",
            ROOT/"project/experiments/style_probe/run_probe.py"]},
        "runtime":{n:importlib.metadata.version(n) for n in ("numpy","torch","transformers")},
        "device":"cpu","dtype":"float32","threads":4,"batch_size":8,
        "all_methods_truncated_rows":sum(a["truncated"] for a in audits),
        "text_upload":False,"fitting":False,"corpus_fitted_transform":False})
    print(json.dumps({"assets":embedding_assets,"truncated":sum(a["truncated"] for a in audits)},indent=2),flush=True)


if __name__ == "__main__": main()
