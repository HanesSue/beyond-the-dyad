"""Score the accepted frozen challenge with explicit roles and missingness."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from baseline_features import FEATURES

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project/data/style-probes/challenge-001"
ENCODED = ROOT / "project/results/style_challenge_001"
OUT = ROOT / "project/results/style_challenge_001_scores"
TOL = 1e-7
TARGET_TOL = 1e-12
METHODS = ("baseline_v0", "baseline_v1", "cisr", "styledistance")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shared_mask_distances(rows):
    """Compare both pairs on the same common-valid coordinates and group weights."""
    a,b,c=rows
    by_group={}
    for fid,_,group in FEATURES:
        values=[row["features"][fid]["value"] for row in rows]
        if all(value is not None for value in values):
            by_group.setdefault(group,[]).append(fid)
    if not by_group:
        return None,None,[],[]
    def d(x,y):
        return sum(sum(abs(x["features"][fid]["value"]-y["features"][fid]["value"])
                       for fid in ids)/len(ids) for ids in by_group.values())/len(by_group)
    return d(a,b),d(a,c),[fid for ids in by_group.values() for fid in ids],list(by_group)


def outcome(style,content):
    if style is None or content is None:
        return "unscorable"
    margin=style-content
    return "positive" if margin>TOL else "negative" if margin < -TOL else "tie"


def target_status(values,fid):
    """Keep A/B direction and A/C stability independent of third-row missingness."""
    a,b,c=values
    complete=all(value is not None for value in values)
    if a is None or b is None:
        direction_status="missing_target"
    else:
        delta=b-a
        expected=1 if fid=="F04" else -1
        direction_status="expected" if expected*delta>TARGET_TOL else "unchanged" if abs(delta)<=TARGET_TOL else "opposite"
    stable=abs(c-a)<=TARGET_TOL if a is not None and c is not None else None
    return complete,direction_status,stable


def summarize(rows):
    counts=Counter(row["outcome"] for row in rows)
    valid=[row for row in rows if row["margin"] is not None]
    return {"total":len(rows),
            **{key:counts[key] for key in ("positive","tie","negative","unscorable")},
            "scorable":len(valid),
            "median_within_method_margin":float(np.median([row["margin"] for row in valid])) if valid else None,
            "mean_tie_half_diagnostic":(counts["positive"]+.5*counts["tie"])/len(rows) if rows else None,
            "note":"Descriptive development diagnostic, not independent population accuracy."}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    material_path=DATA/"triplets.json"
    acceptance=json.loads((DATA/"review-acceptance.json").read_text())
    protocol=json.loads((DATA/"scoring-protocol.json").read_text())
    assert acceptance["decision"]=="all_36_materials_accepted_as_batch"
    assert acceptance["material_sha256"]==sha(material_path)
    assert protocol["ranking_tolerance"]==TOL
    triples=json.loads(material_path.read_text())
    assert len(triples)==acceptance["n_accepted"]==36
    encoded_manifest=json.loads((ENCODED/"manifest.json").read_text())
    for path,expected in encoded_manifest["source_sha256"].items():
        assert sha(ROOT/path)==expected,path
    baseline={}
    for version in ("v0","v1"):
        path=ENCODED/f"baseline_{version}.jsonl"
        baseline[f"baseline_{version}"]={row["record_id"]:row for row in
                                          (json.loads(line) for line in path.read_text().splitlines())}
    vectors={}
    for method in ("cisr","styledistance"):
        path=ENCODED/f"{method}_embeddings.npz"
        assert sha(path)==encoded_manifest["encoder_artifact_sha256"][method]
        archive=np.load(path)
        assert archive["normalized"].shape==(108,768)
        assert np.isfinite(archive["normalized"]).all()
        vectors[method]=dict(zip(archive["ids"].tolist(),archive["normalized"],strict=True))
    encoded_records={row["record_id"]:row for row in
                     (json.loads(line) for line in (ENCODED/"records.jsonl").read_text().splitlines())}
    distances=[]
    diagnostics=[]
    for triple in triples:
        pid,fid=triple["probe_id"],triple["feature_id"]
        ids=[f"{pid}:{key}" for key in "ABC"]
        assert all(encoded_records[rid]["text"]==triple["texts"][key] for rid,key in zip(ids,"ABC"))
        eligible=triple["evaluation_role"]=="candidate_style_content_comparison"
        for method in METHODS:
            mask,groups=None,None
            complete=None
            if method in baseline:
                rows=[baseline[method][rid] for rid in ids]
                sd,cd,mask,groups=shared_mask_distances(rows)
                fs=[row["features"][fid] for row in rows]
                vals=[f["value"] for f in fs]
                complete,direction_status,stable=target_status(vals,fid)
                changes={}
                for other,_,_ in FEATURES:
                    if other==fid:continue
                    av,bv=[row["features"][other]["value"] for row in rows[:2]]
                    if av is None or bv is None:
                        if av!=bv:changes[other]={"A":av,"B":bv,"type":"validity_change"}
                    elif abs(av-bv)>TARGET_TOL:
                        changes[other]={"A":av,"B":bv,"type":"rate_change"}
                diagnostics.append({"probe_id":pid,"feature_id":fid,"evaluation_role":triple["evaluation_role"],
                                    "method":method,"A":fs[0],"B":fs[1],"C":fs[2],
                                    "target_complete":complete,"direction_status":direction_status,
                                    "content_target_stable":stable,"non_target_A_B_changes":changes})
            else:
                a,b,c=[vectors[method][rid] for rid in ids]
                sd=float(np.clip(1-a@b,0,2));cd=float(np.clip(1-a@c,0,2))
            label=outcome(sd,cd) if eligible else "not_primary_semantic_diagnostic"
            distances.append({"probe_id":pid,"feature_id":fid,"evaluation_role":triple["evaluation_role"],
                              "method":method,"style_distance":sd,"content_distance":cd,
                              "margin":sd-cd if sd is not None and cd is not None else None,
                              "primary_eligible":eligible,"outcome":label,
                              "target_complete":complete,"common_coordinates":mask,"common_groups":groups})
    summary={"batch_id":"challenge-001","scored_on":"2026-12-01","review":"Explicit project-user batch acceptance, not a new behavioral experiment.",
             "primary_triplets":20,"semantic_diagnostic_triplets":16,
             "primary":{},"by_feature":{},"baseline_target_diagnostics":{}}
    for method in METHODS:
        primary=[row for row in distances if row["method"]==method and row["primary_eligible"]]
        assert len(primary)==20
        summary["primary"][method]=summarize(primary)
        summary["by_feature"][method]={fid:summarize([row for row in primary if row["feature_id"]==fid])
                                       for fid in sorted({row["feature_id"] for row in primary})}
        if method in baseline:
            selected=[row for row in diagnostics if row["method"]==method]
            complete=[row for row in selected if row["target_complete"]]
            summary["baseline_target_diagnostics"][method]={
                "total":36,"complete":len(complete),
                "missing":[row["probe_id"] for row in selected if not row["target_complete"]],
                "expected_direction":sum(row["direction_status"]=="expected" for row in selected),
                "unchanged":sum(row["direction_status"]=="unchanged" for row in selected),
                "opposite":sum(row["direction_status"]=="opposite" for row in selected),
                "content_target_stable":sum(row["content_target_stable"] is True for row in selected),
                "primary_rank_wins_with_target_missing":[row["probe_id"] for row in primary
                                                         if row["outcome"]=="positive" and row["target_complete"] is False],
            }
    failures=[dict(row,texts=next(t["texts"] for t in triples if t["probe_id"]==row["probe_id"]))
              for row in distances if row["primary_eligible"] and
              (row["outcome"]!="positive" or row["target_complete"] is False)]
    outputs={"summary.json":summary,"all_distances.json":distances,
             "target_coordinate_diagnostics.json":diagnostics,"failure_and_missing_cases.json":failures}
    for name,value in outputs.items():
        (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
    sources=[material_path,DATA/"review-acceptance.json",DATA/"scoring-protocol.json",
             ENCODED/"manifest.json",ENCODED/"records.jsonl",
             ENCODED/"baseline_v0.jsonl",ENCODED/"baseline_v1.jsonl",Path(__file__),
             Path(__file__).with_name("baseline_features.py")]
    manifest={"scored_on":"2026-12-01","scores_computed":True,
              "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sources},
              "encoder_artifact_sha256":encoded_manifest["encoder_artifact_sha256"],
              "output_sha256":{name:sha(OUT/name) for name in outputs},
              "protocol":"Frozen representations, same three-way baseline mask, fixed role split; no parameter tuning.",
              "numpy_version":np.__version__}
    (OUT/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("primary","baseline_target_diagnostics")},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
