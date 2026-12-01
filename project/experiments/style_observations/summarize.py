"""Full-corpus evidence support and descriptive same-phase consistency."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

from common import ROOT, DATA, CODE, METHODS, readlines, dump, lines, sha
from store import ObservationStore, pool_observations

sys.path.insert(0,str(ROOT/"project/experiments/style_reliability"))
from metrics import balanced_partitions, stable_seed, finite_mean, cosine_distance, clean


def support(store, index):
    c,n=store.counts[index],store.opportunities[index]
    return [{"feature_id":fid,"messages":len(index),"valid_messages":int((n[:,j]>0).sum()),
        "missing_messages":int((n[:,j]==0).sum()),"hit_messages":int((c[:,j]>0).sum()),
        "total_count":int(c[:,j].sum()),"total_opportunity":int(n[:,j].sum()),
        "pooled_rate":float(c[:,j].sum()/n[:,j].sum()) if n[:,j].sum()>0 else None}
        for j,fid in enumerate(store.feature_ids)]


def main():
    with ObservationStore() as store:
        records=store.records
        cells=readlines(DATA/"phase_cells.jsonl")
        history=readlines(DATA/"history_index.jsonl")
        participants=json.loads((DATA/"participants.json").read_text())
        vectors={m:store.vectors(list(store.by_id),m) for m in METHODS}
        summary={"messages":len(records),"games":len({r["game_id"] for r in records}),
            "participants":len(participants),"participants_with_outgoing_messages":sum(v["sent_messages"]>0 for v in participants.values()),
            "directed_streams":len(readlines(DATA/"streams.jsonl")),"phase_cells":len(cells),
            "flags":{flag:sum(r["quality_flags"][flag] for r in records) for flag in records[0]["quality_flags"]},
            "zero_analysis_word_messages":int((store.opportunities[:,0]==0).sum()),
            "messages_with_repeated_exact_text_in_game_audit_only":sum(r["same_text_messages_in_game_audit_only"]>1 for r in records),
            "incoming_only_participants":[k for k,v in participants.items() if v["sent_messages"]==0],
            "feature_support":support(store,np.arange(len(records))),"by_game":{},"embedding_status":{},
            "target_history_support":{
                "targets_with_any_prior_incoming":sum(r["n_received_before"]>0 for r in history),
                "targets_with_incoming_from_other_partners":sum(r["n_received_from_other_partners_before"]>0 for r in history),
                "targets_with_incoming_from_target_partner_and_others":sum(r["n_received_from_target_partner_before"]>0 and r["n_received_from_other_partners_before"]>0 for r in history),
                "median_prior_incoming_messages":float(np.median([r["n_received_before"] for r in history]))},
            "limitations":["Automatic observations are not latent psychological states", "No causal influence or cognitive model fitted",
                "No whole-corpus learned transform applied", "Copied text and quote flags are audits, not valid exclusions by themselves"]}
        for g in sorted({r["game_id"] for r in records}):
            ix=np.array([i for i,r in enumerate(records) if r["game_id"]==g])
            summary["by_game"][str(g)]={"messages":len(ix),"median_words":float(np.median([records[i]["n_words"] for i in ix])),
                "cells_ge_k":{str(k):sum(c["game_id"]==g and c["n_messages"]>=k for c in cells) for k in (5,10,20)},
                "feature_support":support(store,ix)}
        for method in METHODS:
            rows=[r for (m,_),r in store.embedding_status.items() if m==method]
            summary["embedding_status"][method]={"shape":list(vectors[method].shape),"valid":sum(r["valid"] for r in rows),
                "truncated":sum(r["truncated"] for r in rows),"max_tokens_before_truncation":max(r["tokens_before_truncation"] for r in rows),
                "reused":sum(r["reused_pilot"] for r in rows),"new":sum(not r["reused_pilot"] for r in rows)}
        block_results=[]
        for cell in cells:
            for k in (5,10,20):
                if cell["n_messages"]<k: continue
                ids=cell["record_ids"][:k]
                ix=np.array([store.positions[r] for r in ids])
                parts=balanced_partitions(k,stable_seed(cell["cell_id"]+f":{k}",20261201),30)
                diff=[]
                for a,b in parts:
                    _,_,ar=pool_observations(store.counts[ix[a]],store.opportunities[ix[a]])
                    _,_,br=pool_observations(store.counts[ix[b]],store.opportunities[ix[b]])
                    diff.append(np.abs(ar-br))
                d=np.asarray(diff)
                c,n,rate=pool_observations(store.counts[ix],store.opportunities[ix])
                emb={}
                for method in METHODS:
                    # A split with a truncated/invalid message is not treated as a
                    # complete-text consistency observation. Report its exclusion.
                    usable=all(store.embedding_status[(method,r)]["valid"] and not store.embedding_status[(method,r)]["truncated"] for r in ids)
                    distances=[cosine_distance(vectors[method][ix[a]].mean(0),vectors[method][ix[b]].mean(0)) for a,b in parts] if usable else []
                    emb[method]={"complete_text_usable":usable,
                        "mean_split_cosine_distance_raw":float(np.mean(distances)) if distances else None,
                        "warning":"Raw cosine can be small due to shared embedding direction; not a reliability threshold or pure style score"}
                block_results.append(clean({"cell_id":cell["cell_id"],"game_id":cell["game_id"],"k":k,
                    "n_messages_in_cell":cell["n_messages"],"record_ids":ids,"available_after_amindex":cell["amindices"][k-1],
                    "counts":c,"opportunities":n,"rates":rate,"split_abs_difference":finite_mean(d),
                    "joint_split_valid_fraction":np.isfinite(d).mean(0),"embeddings":emb}))
        lines(DATA/"consistency_blocks.jsonl",block_results)
        consistency={"scope":"Descriptive same-phase block consistency. Random splits are repeated measurements, not new independent observations.",
            "distance_caution":"No cross-method distance ranking and no universal minimum message count",
            "all_eligible_counts":{str(k):sum(b["k"]==k for b in block_results) for k in (5,10,20)},
            "matched_cells_ge_20":sum(c["n_messages"]>=20 for c in cells),"by_game_matched_ge_20":{}}
        for g in range(1,13):
            ks={}
            for k in (5,10,20):
                selected=[b for b in block_results if b["game_id"]==g and b["k"]==k and b["n_messages_in_cell"]>=20]
                features=[]
                for j,fid in enumerate(store.feature_ids):
                    vals=[b["split_abs_difference"][j] for b in selected if b["split_abs_difference"][j] is not None]
                    features.append({"feature_id":fid,"valid_blocks":sum(b["opportunities"][j]>0 for b in selected),
                        "blocks_with_hit":sum(b["counts"][j]>0 for b in selected),
                        "split_usable_blocks":len(vals),"median_split_abs_difference":float(np.median(vals)) if vals else None})
                ks[str(k)]={"n_cells":len(selected),"features":features,"embeddings":{}}
                for method in METHODS:
                    vals=[b["embeddings"][method]["mean_split_cosine_distance_raw"] for b in selected
                          if b["embeddings"][method]["complete_text_usable"]]
                    ks[str(k)]["embeddings"][method]={"usable_cells":len(vals),"median_split_cosine_distance_raw":float(np.median(vals)) if vals else None}
            consistency["by_game_matched_ge_20"][str(g)]=ks
        dump(DATA/"support_summary.json",summary)
        dump(DATA/"consistency_summary.json",consistency)
        # Structurally selected worked example: no style-based ranking.
        example=next(h for h in history if h["n_received_before"]>=20 and h["n_sent_before"]>=10 and len(h["received_by_source_before"])>=3)
        inputs=store.inputs_for_target(example["record_id"])
        aggregates={view:{p:store.aggregate_baseline(ids) for p,ids in inputs[view+"_by_partner"].items()} for view in ("incoming","outgoing")}
        # Keep per-source counts and a few actual IDs in a small readable example.
        for groups in aggregates.values():
            for a in groups.values(): a["record_ids"]=a["record_ids"][-5:];a["shown_ids_note"]="Last five IDs only; statistics use the full strictly prior group"
        dump(DATA/"worked_example.json",{"selection":"First target with >=20 prior incoming, >=10 own outgoing, >=3 input sources; metadata only",
            "inputs":inputs,"target_observation":store.observation(example["record_id"]),"historical_baseline":aggregates})
        dump(DATA/"summary_manifest.json",{"source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in [
            CODE/"summarize.py",CODE/"store.py",DATA/"encoding_manifest.json",DATA/"preparation_manifest.json",
            ROOT/"project/experiments/style_reliability/metrics.py"]},
            "output_sha256":{name:sha(DATA/name) for name in ("support_summary.json","consistency_blocks.jsonl","consistency_summary.json","worked_example.json")}})
        print(json.dumps({"messages":summary["messages"],"embedding_status":summary["embedding_status"],
            "history_support":summary["target_history_support"],"matched_ge_20":consistency["matched_cells_ge_20"],
            "worked_example":example["record_id"]},indent=2),flush=True)


if __name__=="__main__": main()
