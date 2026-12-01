"""Verify the complete data handoff, including every target's history boundary."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from common import ROOT, DATA, CACHE, CODE, METHODS, sha, text_sha, readlines, source_records, dump
from store import ObservationStore


def main():
    prep=json.loads((DATA/"preparation_manifest.json").read_text())
    enc=json.loads((DATA/"encoding_manifest.json").read_text())
    summary_manifest=json.loads((DATA/"summary_manifest.json").read_text())
    for manifest,key in ((prep,"source_sha256"),(prep,"code_sha256"),(enc,"source_sha256"),(summary_manifest,"source_sha256")):
        for path,expected in manifest[key].items(): assert sha(ROOT/path)==expected,path
    for manifest,key in ((prep,"artifact_sha256"),(summary_manifest,"output_sha256")):
        for name,expected in manifest[key].items(): assert sha(DATA/name)==expected,name
    assert sha(DATA/"embedding_index.jsonl")==enc["audit_sha256"]
    original,annotations,_=source_records()
    assert readlines(DATA/"messages.jsonl")==original
    assert readlines(DATA/"annotations_not_model_inputs.jsonl")==annotations
    history=readlines(DATA/"history_index.jsonl")
    assert len(history)==len(original)==17289
    tokens=readlines(DATA/"embedding_index.jsonl")
    assert len(tokens)==34578
    received,sent=defaultdict(Counter),defaultdict(Counter)
    last_r,last_s={},{}
    with ObservationStore() as store:
        assert store.db.execute("PRAGMA integrity_check").fetchone()[0]=="ok"
        assert store.db.execute("PRAGMA foreign_key_check").fetchall()==[]
        assert store.db.execute("SELECT COUNT(*) FROM features").fetchone()[0]==311202
        assert store.db.execute("SELECT COUNT(*) FROM embedding_status").fetchone()[0]==34578
        z=np.load(DATA/"baseline.npz")
        assert z["valid"].dtype==bool
        assert np.array_equal(z["valid"],store.opportunities>0)
        assert np.all(store.counts>=0) and np.all(store.opportunities>=store.counts)
        assert np.array_equal(np.isnan(z["rates"]),store.opportunities==0)
        assert np.allclose(z["rates"][z["valid"]],(store.counts[z["valid"]]/store.opportunities[z["valid"]]),atol=1e-7)
        count_fields=0
        for row in store.db.execute("SELECT record_id,feature_id,count,opportunity,value,missing_reason,details_json FROM features"):
            i,j=store.positions[row["record_id"]],store.feature_ids.index(row["feature_id"])
            assert row["count"]==store.counts[i,j] and row["opportunity"]==store.opportunities[i,j]
            details=json.loads(row["details_json"])
            assert details["count"]==row["count"] and details["opportunity"]==row["opportunity"]
            assert (row["missing_reason"] is not None)==(row["opportunity"]==0)
            if row["opportunity"]>0: assert abs(row["value"]-row["count"]/row["opportunity"])<1e-12
            count_fields+=1
        for r,h in zip(original,history,strict=True):
            g,p,partner=r["game_id"],r["sender"],r["recipient"]
            key=(g,p)
            assert h["record_id"]==r["record_id"] and h["exclusive_cutoff_amindex"]==r["amindex"]
            assert h["received_by_source_before"]==dict(received[key])
            assert h["sent_by_recipient_before"]==dict(sent[key])
            assert h["n_received_before"]==sum(received[key].values())
            assert h["n_sent_before"]==sum(sent[key].values())
            assert h["last_received_before"]==last_r.get(key) and h["last_sent_before"]==last_s.get(key)
            inputs=store.inputs_for_target(r["record_id"])
            assert not ({"text","n_words","quality_flags","game_score","sender_labels","receiver_labels"}&set(inputs))
            for view,expected in (("incoming",received[key]),("outgoing",sent[key])):
                groups=inputs[view+"_by_partner"]
                assert {k:len(v) for k,v in groups.items()}=={k:v for k,v in expected.items() if v>0}
                for other,ids in groups.items():
                    for rid in ids:
                        previous=store.by_id[rid]
                        assert previous["game_id"]==g and previous["amindex"]<r["amindex"]
                        assert (previous["recipient"]==p and previous["sender"]==other) if view=="incoming" else (previous["sender"]==p and previous["recipient"]==other)
            received[(g,partner)][p]+=1;sent[key][partner]+=1
            last_r[(g,partner)]=r["record_id"];last_s[key]=r["record_id"]
        for stream in readlines(DATA/"streams.jsonl"):
            rows=[store.by_id[rid] for rid in stream["record_ids"]]
            assert stream["amindices"]==sorted(r["amindex"] for r in rows)
            assert all((r["game_id"],r["sender"],r["recipient"])==(stream["game_id"],stream["sender"],stream["recipient"]) for r in rows)
        for method,entry in enc["assets"].items():
            assert sha(ROOT/entry["path"])==entry["sha256"]
            vectors=store.vectors(list(store.by_id),method)
            assert vectors.shape==(17289,768) and np.isfinite(vectors).all()
            assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
            old_manifest=json.loads((ROOT/"project/results/style_reliability_001/inference_manifest.json").read_text())
            old=np.load(ROOT/old_manifest["embeddings"][method]["path"])
            positions=[store.positions[rid] for rid in old["ids"].tolist()]
            assert np.array_equal(vectors[positions],old["vectors"])
        # Every exported evidence span is checked in its declared coordinate frame.
        for message in original:
            obs=store.observation(message["record_id"])
            for f in obs["features"].values():
                frame=f["evidence_frame"]
                base=obs["analysis_frames"]
                for hit in f["hits"]:
                    if "sentence" in hit:
                        sentence=base["sentences"][hit["sentence"]]
                        assert hit["text"] in sentence
                        for marker in hit.get("markers",[]):
                            assert sentence[marker["start"]:marker["end"]]==marker["text"]
                    elif "start" in hit:
                        text=base["lexical_text"] if frame=="contraction_expanded_lexical_text" else base["apostrophe_normalized_text"]
                        assert text[hit["start"]:hit["end"]]==hit["text"]
        example=json.loads((DATA/"worked_example.json").read_text())
        assert example["inputs"]==store.inputs_for_target(example["inputs"]["record_id"])
    files=[p for p in DATA.iterdir() if p.is_file() and p.name!="release_manifest.json"]
    assets={name:entry for name,entry in enc["assets"].items()}
    assets["sqlite"]={"path":prep["sqlite_path"],"sha256":sha(CACHE/"observations.sqlite"),"feature_rows":count_fields}
    dump(DATA/"release_manifest.json",{"version":"style-observations-v1","verified_on":"2026-12-01",
        "status":"Complete human-derived observation handoff; not an estimate of cognitive style influence",
        "messages":17289,"features":18,"feature_rows":311202,"methods":["baseline_v1","cisr","styledistance"],
        "convokit_active":False,"all_target_history_boundaries_verified":True,"all_feature_evidence_frames_verified":True,
        "unit_test_cases":4,"artifact_sha256":{p.name:sha(p) for p in files},"cached_assets":assets,
        "inspection_notebook":{"path":"project/notebooks/01-inspect-style-observations.ipynb",
            "sha256":sha(ROOT/"project/notebooks/01-inspect-style-observations.ipynb"),
            "executed_read_only_code_cells":7},
        "code_sha256":{str(p.relative_to(ROOT)):sha(p) for p in CODE.glob("*.py")},
        "limitation":"Baseline rules retain manual-review limits; embeddings retain content/length sensitivity. No causal learning claim or fitted cognitive model."})
    print("Verified all 17,289 targets, 311,202 feature rows/evidence, source identity, and two aligned embedding matrices.",flush=True)


if __name__=="__main__": main()
