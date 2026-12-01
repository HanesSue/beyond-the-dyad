"""Post-score descriptive analysis; never change the accepted set or its scores."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from baseline_features import FEATURES

ROOT=Path(__file__).resolve().parents[3]
SCORES=ROOT/"project/results/style_challenge_001_scores"
ENCODED=ROOT/"project/results/style_challenge_001"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    triples=json.loads((ROOT/"project/data/style-probes/challenge-001/triplets.json").read_text())
    distances=json.loads((SCORES/"all_distances.json").read_text())
    baseline={r["record_id"]:r for r in
              (json.loads(line) for line in (ENCODED/"baseline_v1.jsonl").read_text().splitlines())}
    non_target_content=[]
    for t in triples:
        if t["evaluation_role"]!="candidate_style_content_comparison":continue
        a,c=[baseline[f"{t['probe_id']}:{key}"] for key in "AC"]
        changes={}
        for fid,_,_ in FEATURES:
            if fid==t["feature_id"]:continue
            av,cv=[r["features"][fid]["value"] for r in (a,c)]
            if av is None or cv is None:
                if av!=cv:changes[fid]={"A":av,"C":cv,"type":"validity_change"}
            elif abs(av-cv)>1e-12:
                changes[fid]={"A":av,"C":cv,"type":"rate_change"}
        if changes:
            non_target_content.append({"probe_id":t["probe_id"],"target":t["feature_id"],
                                       "texts":t["texts"],"non_target_A_C_changes":changes})
    ranked=next(r for r in distances if r["method"]=="baseline_v1" and r["probe_id"]=="challenge-F07-01")
    a,b,c=[baseline[f"challenge-F07-01:{key}"] for key in "ABC"]
    groups={}
    for fid,_,group in FEATURES:
        if fid in ranked["common_coordinates"]:groups.setdefault(group,[]).append(fid)
    contributions={}
    for group,ids in groups.items():
        for fid in ids:
            av,bv,cv=[r["features"][fid]["value"] for r in (a,b,c)]
            sd=abs(av-bv)/len(ids)/len(groups)
            cd=abs(av-cv)/len(ids)/len(groups)
            if sd or cd:contributions[fid]={"group":group,"weighted_style_contribution":sd,"weighted_content_contribution":cd}
    assert abs(sum(x["weighted_style_contribution"] for x in contributions.values())-ranked["style_distance"])<1e-12
    assert abs(sum(x["weighted_content_contribution"] for x in contributions.values())-ranked["content_distance"])<1e-12
    failures=[r for r in distances if r["method"]=="styledistance" and r["primary_eligible"] and r["outcome"]=="negative"]
    sources=[Path(__file__),SCORES/"run_manifest.json",SCORES/"all_distances.json",ENCODED/"baseline_v1.jsonl",
             ROOT/"project/data/style-probes/challenge-001/triplets.json"]
    result={"analyzed_on":"2026-12-01","analysis_type":"Post-scoring descriptive diagnostics; no changes to accepted materials, metric, subset or scores.",
            "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sources},
            "primary_cases_with_measured_non_target_A_C_changes":non_target_content,
            "baseline_missing_target_rank_success":{"probe_id":"challenge-F07-01","excluded_target":"F07",
                                                    "contributions":contributions},
            "styledistance_negative_cases":failures,
            "caution":"Preserving the target marker does not imply every other style attribute is held constant. A ranking failure need not mean complete insensitivity to the target."}
    (SCORES/"error_analysis.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"non_target_content_case_ids":[x["probe_id"] for x in non_target_content],
                      "F07_rank_contributions":contributions,
                      "styledistance_negative_ids":[x["probe_id"] for x in failures]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
