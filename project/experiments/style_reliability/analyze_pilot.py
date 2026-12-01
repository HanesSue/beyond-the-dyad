"""Same-phase multi-message consistency and descriptive nuisance diagnostics."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics import (balanced_partitions,clean,cosine_distance,corr,explained_fraction,
                     finite_mean,orthogonal_basis,past_ids,pool,ranks,stable_seed)

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"project/data/style-reliability/pilot-001"
OUT=ROOT/"project/results/style_reliability_001"


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readlines(p):return [json.loads(line) for line in p.read_text().splitlines()]
def write(name,value):(OUT/name).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def med(values):
    x=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def mean(values):
    x=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else None


def make_design(records):
    n=len(records);columns=[np.ones(n)];groups={"identity":[0],"phase":[],"length":[],"content":[]}
    for key in ("sender","recipient"):
        labels=[f"{r['game_id']}:{r[key]}" for r in records]
        for label in sorted(set(labels))[1:]:
            groups["identity"].append(len(columns));columns.append(np.array([x==label for x in labels],float))
    labels=[f"{r['game_id']}:{r['year']}:{r['season']}" for r in records]
    for label in sorted(set(labels))[1:]:
        groups["phase"].append(len(columns));columns.append(np.array([x==label for x in labels],float))
    groups["length"].append(len(columns));columns.append(np.log1p([r["n_words"] for r in records]))
    patterns={"country_name":r"\b(?:austria|england|france|germany|italy|russia|turkey)\b",
              "support_word":r"\bsupport(?:s|ed|ing)?\b",
              "attack_defend_word":r"\b(?:attack(?:s|ed|ing)?|defend(?:s|ed|ing)?)\b",
              "explicit_unit_order":r"\b[AF]\s+[A-Z]{3}\s*[-–>]\s*[A-Z]{3}\b"}
    proxy_counts={}
    for label,pattern in patterns.items():
        regex=re.compile(pattern,0 if label=="explicit_unit_order" else re.I)
        flags=np.array([bool(regex.search(r["text"])) for r in records],float)
        groups["content"].append(len(columns));columns.append(flags);proxy_counts[label]=int(flags.sum())
    return np.column_stack(columns),groups,proxy_counts


def nuisance_diagnostics(records,counts,opps,vectors):
    design,groups,proxy_counts=make_design(records)
    columns=list(range(design.shape[1]));basis={}
    for name,drop in (("full",[]),("no_length",groups["length"]),("no_phase",groups["phase"]),("no_content",groups["content"])):
        keep=[i for i in columns if i not in drop];basis[name]=orthogonal_basis(design[:,keep])
    result={"scope":"Descriptive in-sample linear decomposition; no test accuracy, causal effect, or automatic nuisance removal.",
            "design_columns":design.shape[1],"full_design_rank":basis["full"].shape[1],
            "content_proxy_message_counts":proxy_counts,"embeddings":{},"baseline":[]}
    for name,v in vectors.items():
        values={label:explained_fraction(v,b) for label,b in basis.items()}
        result["embeddings"][name]={"full_observed_nuisance_R2":values["full"],
            "incremental_length_R2":max(0,values["full"]-values["no_length"]),
            "incremental_phase_R2":max(0,values["full"]-values["no_phase"]),
            "incremental_content_proxy_R2":max(0,values["full"]-values["no_content"]),
            "pilot_mean_unit_vector_norm":float(np.linalg.norm(v.mean(axis=0)))}
    rates=np.divide(counts,opps,out=np.full(counts.shape,np.nan),where=opps>0)
    loglength=np.log1p([r["n_words"] for r in records])
    without_length=[i for i in columns if i not in groups["length"]]
    for d in range(18):
        valid=np.isfinite(rates[:,d]);y=rates[valid,d]
        if len(y)<3:
            result["baseline"].append({"feature_id":f"F{d+1:02}","valid_messages":len(y),"estimable":False});continue
        b=orthogonal_basis(design[valid][:,without_length])
        ry=y-b@(b.T@y);ll=loglength[valid];rl=ll-b@(b.T@ll)
        result["baseline"].append({"feature_id":f"F{d+1:02}","valid_messages":int(valid.sum()),
            "messages_with_hit":int((counts[valid,d]>0).sum()),"rate_std":float(np.std(y)),
            "raw_spearman_length":corr(ranks(ll),ranks(y)),
            "partial_pearson_length":corr(rl,ry),"nuisance_design_rank":b.shape[1],
            "caution":"Length and target rate may be mechanically related through denominators; association is not an external influence estimate."})
    return result


def summarize_blocks(blocks,cells_by_id,game_ids):
    result={"all_eligible":{},"matched_cohorts":{}}
    def summarize(selected):
        out={"cells":len(selected),"by_game_counts":{str(g):sum(b["game_id"]==g for b in selected) for g in game_ids},
             "baseline":[],"embeddings":{}}
        for d in range(18):
            valid=[b for b in selected if b["baseline"]["opportunities"][d]>0]
            split=[b for b in selected if b["baseline"]["split_mean_abs_difference"][d] is not None]
            out["baseline"].append({"feature_id":f"F{d+1:02}","valid_blocks":len(valid),
                "blocks_with_hit":sum(b["baseline"]["counts"][d]>0 for b in valid),
                "median_opportunity":med([b["baseline"]["opportunities"][d] for b in selected]),
                "split_usable_blocks":len(split),
                "median_joint_split_valid_fraction":med([b["baseline"]["joint_split_valid_fraction"][d] for b in selected]),
                "median_split_abs_difference":med([b["baseline"]["split_mean_abs_difference"][d] for b in split]),
                "rate_std_across_valid_blocks":float(np.std([b["baseline"]["rates"][d] for b in valid])) if valid else None})
        for method in ("cisr","styledistance"):
            by_game={}
            metrics=("split_distance_raw","split_distance_centered","reference_distance_raw","reference_distance_centered",
                     "discrimination_gain_raw","discrimination_gain_centered","ordered_distance_raw","ordered_distance_centered",
                     "resultant_norm")
            for g in game_ids:
                subset=[b for b in selected if b["game_id"]==g]
                by_game[str(g)]={key:med([b["embeddings"][method][key] for b in subset]) for key in metrics}
            paired_by_game={}
            matched=[b for b in selected if b["reference_cell_id"] is not None]
            for g in game_ids:
                subset=[b for b in matched if b["game_id"]==g]
                paired_by_game[str(g)]={key:med([b["embeddings"][method][key] for b in subset]) for key in metrics}
            out["embeddings"][method]={"by_game_medians":by_game,
                "equal_game_mean_of_medians":{key:mean([x[key] for x in by_game.values()]) for key in metrics},
                "reference_matched_blocks":len(matched),
                "reference_counts_by_game":{str(g):sum(b["game_id"]==g for b in matched) for g in game_ids},
                "median_reference_log_words_gap":med([b["reference_log_mean_words_gap"] for b in matched]),
                "paired_reference_game_medians":paired_by_game,
                "paired_reference_equal_game_macro":{key:mean([x[key] for x in paired_by_game.values()]) for key in metrics}}
        return out
    for k in (1,5,10,20):result["all_eligible"][str(k)]=summarize([b for b in blocks if b["k"]==k])
    for minimum in (5,10,20):
        result["matched_cohorts"][f"cells_ge_{minimum}"]={str(k):summarize([b for b in blocks if b["k"]==k and cells_by_id[b["cell_id"]]["n_messages"]>=minimum])
            for k in (1,5,10,20) if k<=minimum}
    return result


def main():
    records=readlines(DATA/"records.jsonl");cells=readlines(DATA/"phase_cells.jsonl");streams=readlines(DATA/"streams.jsonl")
    protocol=json.loads((DATA/"protocol.json").read_text());manifest=json.loads((OUT/"inference_manifest.json").read_text())
    for path,expected in manifest["source_sha256"].items():assert sha(ROOT/path)==expected,path
    raw=np.load(OUT/"baseline_counts.npz");ids=raw["ids"].tolist()
    assert ids==[r["record_id"] for r in records]
    counts=raw["counts"].astype(float);opps=raw["opportunities"].astype(float)
    positions={rid:i for i,rid in enumerate(ids)};byid={r["record_id"]:r for r in records};bycell={c["cell_id"]:c for c in cells}
    vectors={}
    for name,entry in manifest["embeddings"].items():
        path=ROOT/entry["path"];assert sha(path)==entry["sha256"]
        archive=np.load(path);assert archive["ids"].tolist()==ids
        vectors[name]=archive["vectors"].astype(float)
    centers={name:v.mean(axis=0) for name,v in vectors.items()}
    phase=defaultdict(list)
    for c in cells:phase[(c["game_id"],c["year"],c["season"])].append(c)
    blocks=[]
    for cell in cells:
        for k in protocol["block_sizes"]:
            if cell["n_messages"]<k:continue
            rid=cell["record_ids"][:k];index=np.array([positions[x] for x in rid]);weights=[byid[x]["n_words"] for x in rid]
            prefix_log=float(np.log1p(np.mean(weights)))
            candidates=[c for c in phase[(cell["game_id"],cell["year"],cell["season"])] if c["sender"]!=cell["sender"] and c["n_messages"]>=k]
            reference=min(candidates,key=lambda c:(abs(float(np.log1p(np.mean([byid[x]["n_words"] for x in c["record_ids"][:k]])))-prefix_log),c["cell_id"])) if candidates else None
            refindex=np.array([positions[x] for x in reference["record_ids"][:k]]) if reference else None
            cc,nn,rr=pool(counts[index],opps[index]);partitions=balanced_partitions(k,stable_seed(cell["cell_id"]+f":{k}",protocol["seed"]),protocol["max_balanced_partitions"])
            diff=[];crossdiff=[];emb={name:{"within_raw":[],"within_centered":[],"cross_raw":[],"cross_centered":[]} for name in vectors}
            for a,b in partitions:
                _,_,ar=pool(counts[index[a]],opps[index[a]]);_,_,br=pool(counts[index[b]],opps[index[b]])
                diff.append(np.abs(ar-br))
                if refindex is not None:
                    _,_,cr=pool(counts[refindex[b]],opps[refindex[b]]);crossdiff.append(np.abs(ar-cr))
                for name,v in vectors.items():
                    av=v[index[a]].mean(axis=0);bv=v[index[b]].mean(axis=0)
                    emb[name]["within_raw"].append(cosine_distance(av,bv))
                    emb[name]["within_centered"].append(cosine_distance(av,bv,centers[name]))
                    if refindex is not None:
                        cv=v[refindex[b]].mean(axis=0)
                        emb[name]["cross_raw"].append(cosine_distance(av,cv))
                        emb[name]["cross_centered"].append(cosine_distance(av,cv,centers[name]))
            splitmean=finite_mean(diff) if diff else np.full(18,np.nan)
            joint_fraction=np.isfinite(np.asarray(diff)).mean(axis=0) if diff else np.full(18,np.nan)
            crossmean=finite_mean(crossdiff) if crossdiff else np.full(18,np.nan)
            m=k//2
            if k>1:
                _,_,first=pool(counts[index[:m]],opps[index[:m]]);_,_,last=pool(counts[index[m:]],opps[index[m:]])
                ordered=np.abs(first-last)
            else:ordered=np.full(18,np.nan)
            b={"block_id":cell["cell_id"]+f":k{k}","cell_id":cell["cell_id"],"game_id":cell["game_id"],
               "sender":cell["sender"],"recipient":cell["recipient"],"year":cell["year"],"season":cell["season"],
               "k":k,"record_ids":rid,"available_after_amindex":cell["amindices"][k-1],
               "first_amindex":cell["amindices"][0],"mean_words":float(np.mean(weights)),"total_words":sum(weights),
               "n_unique_partitions":len(partitions),"reference_cell_id":reference["cell_id"] if reference else None,
               "reference_log_mean_words_gap":abs(float(np.log1p(np.mean([byid[x]["n_words"] for x in reference["record_ids"][:k]])))-prefix_log) if reference else None,
               "baseline":{"counts":cc,"opportunities":nn,"rates":rr,"split_mean_abs_difference":splitmean,
                           "joint_split_valid_fraction":joint_fraction,"reference_mean_abs_difference":crossmean,
                           "ordered_half_abs_difference":ordered},"embeddings":{}}
            for name,v in vectors.items():
                within=mean(emb[name]["within_raw"]);wc=mean(emb[name]["within_centered"])
                cross=mean(emb[name]["cross_raw"]);cx=mean(emb[name]["cross_centered"])
                b["embeddings"][name]={"split_distance_raw":within,"split_distance_centered":wc,
                    "reference_distance_raw":cross,"reference_distance_centered":cx,
                    "discrimination_gain_raw":cross-within if cross is not None and within is not None else None,
                    "discrimination_gain_centered":cx-wc if cx is not None and wc is not None else None,
                    "ordered_distance_raw":cosine_distance(v[index[:m]].mean(axis=0),v[index[m:]].mean(axis=0)) if k>1 else None,
                    "ordered_distance_centered":cosine_distance(v[index[:m]].mean(axis=0),v[index[m:]].mean(axis=0),centers[name]) if k>1 else None,
                    "resultant_norm":float(np.linalg.norm(v[index].mean(axis=0)))}
            blocks.append(clean(b))
    (OUT/"blocks.jsonl").write_text("".join(json.dumps(b,ensure_ascii=False,allow_nan=False)+"\n" for b in blocks))
    summary=summarize_blocks(blocks,bycell,protocol["selected_games"])
    summary.update({"pilot_id":"style-reliability-001","analyzed_on":"2026-12-01","games":protocol["selected_games"],
                    "messages":len(records),"directed_streams":len(streams),"phase_cells":len(cells),"blocks":len(blocks),
                    "interpretation":"Split consistency and nuisance association, not established social influence or stable personality."})
    write("reliability_summary.json",summary)
    nuisance=nuisance_diagnostics(records,counts,opps,vectors);write("nuisance_summary.json",nuisance)
    strata=[]
    for g in protocol["selected_games"]:
        for name,lo,hi in (("short",0,7),("medium",8,20),("long",21,10**9)):
            ix=[i for i,r in enumerate(records) if r["game_id"]==g and lo<=r["n_words"]<=hi]
            strata.append({"game_id":g,"length_band":name,"messages":len(ix),
                           "baseline_valid_messages":(opps[ix]>0).sum(axis=0),
                           "baseline_hit_messages":(counts[ix]>0).sum(axis=0)})
    write("length_strata.json",strata)
    # Verify the history interface on every target: an observer sees only prior received/sent records.
    streammap={(s["game_id"],s["sender"],s["recipient"]):s for s in streams};examples=[]
    for r in records:
        key=(r["game_id"],r["sender"],r["recipient"])
        past=past_ids(streammap[key],r["amindex"])
        assert all(byid[x]["amindex"]<r["amindex"] for x in past)
        if len(examples)<8 and len(past)>=5:
            incoming=[]
            for (g,s,receiver),stream in streammap.items():
                if g==r["game_id"] and receiver==r["sender"]:
                    history=past_ids(stream,r["amindex"])
                    if history:incoming.append({"source":s,"prior_record_ids":history,"last_amindex":byid[history[-1]]["amindex"]})
            examples.append({"target_record_id":r["record_id"],"owner":r["sender"],"recipient":r["recipient"],
                             "cutoff":r["amindex"],"incoming_by_source":incoming,"own_prior_to_recipient":past})
    write("history_examples.json",examples)
    sources=[DATA/"protocol.json",DATA/"records.jsonl",DATA/"phase_cells.jsonl",DATA/"streams.jsonl",OUT/"inference_manifest.json",OUT/"baseline_counts.npz",Path(__file__),Path(__file__).with_name("metrics.py")]
    analysis_manifest={"analyzed_on":"2026-12-01","source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sources},
                       "output_sha256":{name:sha(OUT/name) for name in ("blocks.jsonl","reliability_summary.json","nuisance_summary.json","length_strata.json","history_examples.json")},
                       "history_checks":"Strict-before cutoff checked for each target; incoming/outgoing are views of the same source records, not independent duplicated samples."}
    write("analysis_manifest.json",analysis_manifest)
    print(json.dumps({"messages":len(records),"cells":len(cells),"blocks":len(blocks),
                      "eligible_by_k":{k:v["cells"] for k,v in summary["all_eligible"].items()},
                      "nuisance_embedding_summary":nuisance["embeddings"]},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":main()
