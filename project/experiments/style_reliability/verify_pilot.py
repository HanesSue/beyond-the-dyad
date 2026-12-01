"""Check sample provenance, measurements, reference matching and history safety."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from metrics import past_ids,pool

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"project/data/style-reliability/pilot-001"
OUT=ROOT/"project/results/style_reliability_001"


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return [json.loads(x) for x in p.read_text().splitlines()]


def main():
    inference=json.loads((OUT/"inference_manifest.json").read_text());analysis=json.loads((OUT/"analysis_manifest.json").read_text())
    selection=json.loads((DATA/"selection_manifest.json").read_text())
    checks={}
    for name,manifest,key in (("selection_sources",selection,"source_sha256"),("encoding_sources",inference,"source_sha256"),("analysis_sources",analysis,"source_sha256")):
        checks[name]=all(sha(ROOT/p)==d for p,d in manifest[key].items())
    checks["selection_artifacts"]=all(sha(DATA/p)==d for p,d in selection["artifact_sha256"].items())
    checks["analysis_artifacts"]=all(sha(OUT/p)==d for p,d in analysis["output_sha256"].items())
    records=read(DATA/"records.jsonl");cells=read(DATA/"phase_cells.jsonl");streams=read(DATA/"streams.jsonl");blocks=read(OUT/"blocks.jsonl")
    byid={r["record_id"]:r for r in records};bycell={c["cell_id"]:c for c in cells}
    checks["5920_unique_records_two_games"]=len(records)==len(byid)==5920 and {r["game_id"] for r in records}=={1,2}
    checks["cells_partition_records_once"]=Counter(x for c in cells for x in c["record_ids"])==Counter(byid.keys())
    checks["streams_partition_records_once"]=Counter(x for s in streams for x in s["record_ids"])==Counter(byid.keys())
    for s in streams:
        assert s["amindices"]==sorted(set(s["amindices"]))
        assert s["outgoing_view"]=={"owner":s["sender"],"partner":s["recipient"]}
        assert s["incoming_view"]=={"owner":s["recipient"],"source":s["sender"]}
    checks["incoming_outgoing_are_consistent_views"]=True
    counts=np.load(OUT/"baseline_counts.npz");positions={rid:i for i,rid in enumerate(counts["ids"].tolist())}
    checks["baseline_counts_valid_and_hashed"]=(counts["counts"].shape==counts["opportunities"].shape==(5920,18)
        and bool((counts["counts"]>=0).all() and (counts["counts"]<=counts["opportunities"]).all())
        and sha(OUT/"baseline_counts.npz")==inference["baseline_counts_sha256"])
    for b in blocks:
        c=bycell[b["cell_id"]];k=b["k"]
        assert b["record_ids"]==c["record_ids"][:k]
        members=[byid[x] for x in b["record_ids"]]
        assert all((r["game_id"],r["sender"],r["recipient"],r["year"],r["season"])==
                   (b["game_id"],b["sender"],b["recipient"],b["year"],b["season"]) for r in members)
        assert b["available_after_amindex"]==max(r["amindex"] for r in members)
        ix=[positions[x] for x in b["record_ids"]]
        cc,nn,rr=pool(counts["counts"][ix],counts["opportunities"][ix])
        assert cc.tolist()==b["baseline"]["counts"] and nn.tolist()==b["baseline"]["opportunities"]
        assert all((v is None and np.isnan(r)) or (v is not None and abs(v-r)<1e-12) for v,r in zip(b["baseline"]["rates"],rr))
        ref=b["reference_cell_id"]
        if ref:
            other=bycell[ref]
            assert other["sender"]!=b["sender"] and other["n_messages"]>=k
            assert (other["game_id"],other["year"],other["season"])==(b["game_id"],b["year"],b["season"])
    checks["all_blocks_keep_pair_phase_and_availability"]=True
    checks["blocks_pool_counts_and_keep_missing"]=True
    checks["references_match_phase_and_differ_in_sender"]=True
    checks["expected_k_support"]=dict(Counter(b["k"] for b in blocks))=={1:838,5:311,10:161,20:74}
    for name,entry in inference["embeddings"].items():
        path=ROOT/entry["path"];v=np.load(path)
        checks[f"{name}_finite_unit_vectors"]=bool(v["vectors"].shape==(5920,768)
            and np.isfinite(v["vectors"]).all() and np.allclose(np.linalg.norm(v["vectors"],axis=1),1,atol=1e-5)
            and v["ids"].tolist()==[r["record_id"] for r in records] and sha(path)==entry["sha256"])
        checks[f"{name}_large_cache_ignored_by_git"]=subprocess.run(["git","check-ignore","--quiet",str(path)],cwd=ROOT).returncode==0
    checks["no_encoder_truncation"]=inference["truncated_rows"]==0
    streammap={(s["game_id"],s["sender"],s["recipient"]):s for s in streams}
    for target in records:
        incoming=[s for (g,sender,receiver),s in streammap.items() if g==target["game_id"] and receiver==target["sender"]]
        own=streammap[(target["game_id"],target["sender"],target["recipient"])]
        for s in [own,*incoming]:
            history=past_ids(s,target["amindex"])
            assert not history or byid[history[-1]]["amindex"]<target["amindex"]
    checks["all_target_history_cutoffs_strictly_prior"]=True
    summary=json.loads((OUT/"reliability_summary.json").read_text())
    checks["matched_20_cohort_stays_same_size"]=all(row["cells"]==74 and row["by_game_counts"]=={"1":27,"2":47}
        for row in summary["matched_cohorts"]["cells_ge_20"].values())
    report={"verified_on":"2026-12-01","checks":checks,"checker_sha256":sha(Path(__file__)),
            "scope":"Data/measurement consistency only. Full-pilot centering is a descriptive geometry check, not a past-only predictive input or causal adjustment."}
    (OUT/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    assert all(checks.values())


if __name__=="__main__":main()
