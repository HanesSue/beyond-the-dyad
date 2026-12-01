"""Audit scored artifact provenance and the predeclared role/missingness split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"project/results/style_challenge_001_scores"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest=json.loads((OUT/"run_manifest.json").read_text())
    summary=json.loads((OUT/"summary.json").read_text())
    distances=json.loads((OUT/"all_distances.json").read_text())
    diagnostics=json.loads((OUT/"target_coordinate_diagnostics.json").read_text())
    checks={"sources_match":all(sha(ROOT/p)==expected for p,expected in manifest["source_sha256"].items()),
            "outputs_match":all(sha(OUT/p)==expected for p,expected in manifest["output_sha256"].items())}
    checks["role_split_144_distances_80_primary"]=(len(distances)==144 and sum(row["primary_eligible"] for row in distances)==80)
    checks["semantic_rows_not_counted_as_primary_outcomes"]=all(
        row["outcome"]=="not_primary_semantic_diagnostic" for row in distances if not row["primary_eligible"])
    checks["72_named_coordinate_diagnostics"]=len(diagnostics)==72
    checks["20_cases_per_method_consistent_counts"]=all(
        s["total"]==20 and sum(s[key] for key in ("positive","tie","negative","unscorable"))==20
        for s in summary["primary"].values())
    for name,expected in manifest["encoder_artifact_sha256"].items():
        checks[f"{name}_cached_vectors_unchanged"]=sha(ROOT/f"project/results/style_challenge_001/{name}_embeddings.npz")==expected
    for method in ("baseline_v0","baseline_v1"):
        missing=[r for r in diagnostics if r["method"]==method and not r["target_complete"]]
        checks[f"{method}_missing_target_explicit"]=(len(missing)==1 and missing[0]["probe_id"]=="challenge-F07-01")
        ranked=next(r for r in distances if r["method"]==method and r["probe_id"]=="challenge-F07-01")
        checks[f"{method}_missing_target_not_in_mask"]="F07" not in ranked["common_coordinates"]
        checks[f"{method}_AC_stability_independent_of_B"]=missing[0]["content_target_stable"] is True
    report={"verified_on":"2026-12-01","checks":checks,"checker_sha256":sha(Path(__file__)),
            "note":"Integrity and protocol audit, not independent validity or causal evidence."}
    (OUT/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    assert all(checks.values())


if __name__=="__main__":
    main()
