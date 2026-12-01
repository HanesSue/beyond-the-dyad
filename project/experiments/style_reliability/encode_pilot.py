"""Encode complete selected games locally with pinned models and v1 counts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"project/experiments/style_probe"))
from run_probe import encode
import numpy as np
import torch
from baseline_features_v1 import extract,FEATURES

DATA=ROOT/"project/data/style-reliability/pilot-001"
OUT=ROOT/"project/results/style_reliability_001"
CACHE=ROOT/".cache/style-probe/reliability-001"


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in (DATA/"records.jsonl").read_text().splitlines()]
    ids=[r["record_id"] for r in rows]
    counts=[];opportunities=[]
    with (CACHE/"baseline_details.jsonl").open("w") as handle:
        for r in rows:
            result=extract(r["text"])
            handle.write(json.dumps({"record_id":r["record_id"],**result},ensure_ascii=False)+"\n")
            counts.append([result["features"][fid]["count"] for fid,_,_ in FEATURES])
            opportunities.append([result["features"][fid]["opportunity"] for fid,_,_ in FEATURES])
    np.savez_compressed(OUT/"baseline_counts.npz",ids=np.array(ids),feature_ids=np.array([f[0] for f in FEATURES]),
                        counts=np.asarray(counts,dtype=np.int32),opportunities=np.asarray(opportunities,dtype=np.int32))
    torch.manual_seed(0);torch.set_num_threads(4)
    model_path=ROOT/"project/results/style_probe_v0/model_manifest.json"
    models=json.loads(model_path.read_text());tokenization=[]
    artifacts={}
    for name,entry in models.items():
        print(f"Encoding {name}: {len(rows)} continuous human messages",flush=True)
        _,unit,info=encode(rows,entry)
        path=CACHE/f"{name}_unit_vectors.npz"
        np.savez_compressed(path,ids=np.array(ids),vectors=unit)
        artifacts[name]={"path":str(path.relative_to(ROOT)),"sha256":sha(path),"shape":list(unit.shape)}
        tokenization.extend(dict(r,model=name) for r in info)
        print(f"Finished {name}: {unit.shape}; truncated={sum(r['truncated'] for r in info)}",flush=True)
    (OUT/"tokenization_audit.json").write_text(json.dumps(tokenization,indent=2)+"\n")
    sources=[DATA/"records.jsonl",DATA/"protocol.json",DATA/"selection_manifest.json",model_path,Path(__file__),
             ROOT/"project/experiments/style_probe/run_probe.py",ROOT/"project/experiments/style_probe/baseline_features.py",
             ROOT/"project/experiments/style_probe/baseline_features_v1.py"]
    manifest={"encoded_on":"2026-12-01","records":len(rows),"selected_games":sorted({r['game_id'] for r in rows}),
              "baseline_version":"development_v1_candidate","baseline_shape":[len(rows),18],
              "model_revisions":{name:v["revision"] for name,v in models.items()},
              "embeddings":artifacts,"baseline_counts_sha256":sha(OUT/"baseline_counts.npz"),
              "full_extraction_cache":{"path":str((CACHE/"baseline_details.jsonl").relative_to(ROOT)),"sha256":sha(CACHE/"baseline_details.jsonl")},
              "truncated_rows":sum(r["truncated"] for r in tokenization),
              "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sources},
              "versions":{n:importlib.metadata.version(n) for n in ('numpy','torch','transformers')},
              "inference":"Local offline pinned snapshots, CPU float32, batch 8, eval, frozen; no text upload or training."}
    (OUT/"inference_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in manifest.items() if k not in {"source_sha256","full_extraction_cache"}},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
