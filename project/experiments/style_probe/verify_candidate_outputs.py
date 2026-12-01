"""Check v1/challenge artifacts and preservation of frozen v0 files."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    old = ROOT / "project/results/style_probe_v0"
    new = ROOT / "project/results/style_probe_v1"
    challenge = ROOT / "project/results/style_challenge_001"
    data = ROOT / "project/data/style-probes/challenge-001"
    checks = {}
    original = json.loads((old / "run_manifest.json").read_text())
    checks["frozen_v0_code_and_inputs_preserved"] = all(
        sha(ROOT / p) == expected for kind in ("code_sha256", "input_sha256")
        for p, expected in original[kind].items())
    comparison = json.loads((new / "comparison_summary.json").read_text())
    new_manifest = json.loads((new / "run_manifest.json").read_text())
    challenge_manifest = json.loads((challenge / "manifest.json").read_text())
    material_manifest = json.loads((data / "manifest.json").read_text())
    for label, manifest, key in (("v1_sources",new_manifest,"source_sha256"),
                                 ("challenge_sources",challenge_manifest,"source_sha256"),
                                 ("challenge_material",material_manifest,"sha256")):
        checks[label] = all(sha(ROOT / p) == expected for p,expected in manifest[key].items())
    checks["v0_encoder_vectors_preserved"] = all(
        sha(old / name) == expected for name,expected in new_manifest["preserved_encoder_sha256"].items())
    checks["only_expected_three_human_changes"] = comparison["changed_human_messages"] == 3 and comparison["changed_human_rows_by_feature"] == {"F07":2,"F12":1}
    checks["other_16_coordinates_unchanged"] = comparison["checks"]["other_16_coordinates_identical"]
    items = json.loads((data / "triplets.json").read_text())
    checks["two_triples_per_existing_coordinate"] = dict(Counter(x["feature_id"] for x in items)) == {f"F{i:02}":2 for i in range(1,19)}
    reviews = json.loads((data / "review-template.json").read_text())["items"]
    checks["review_fields_empty"] = all(all(v is None for k,v in x.items() if k!="probe_id") for x in reviews)
    for name in ("cisr","styledistance"):
        vectors=np.load(challenge / f"{name}_embeddings.npz")
        checks[f"{name}_shape_finite_unit_norm"] = bool(
            vectors["raw"].shape == vectors["normalized"].shape == (108,768)
            and np.isfinite(vectors["raw"]).all() and np.isfinite(vectors["normalized"]).all()
            and len(set(vectors["ids"].tolist())) == 108
            and np.allclose(np.linalg.norm(vectors["normalized"],axis=1),1,atol=1e-5))
        checks[f"{name}_artifact_hash"] = sha(challenge / f"{name}_embeddings.npz") == challenge_manifest["encoder_artifact_sha256"][name]
    checks["no_truncation_no_unreviewed_scores"] = (challenge_manifest["truncated_encoder_rows"] == 0
        and challenge_manifest["scores_computed"] is False and material_manifest["scores_computed"] is False)
    report={"verified_on":"2026-12-01", "checks":checks,
            "checker_sha256":sha(Path(__file__)),
            "scope":"Artifact consistency, not independent style validity, label adjudication or behavioral influence."}
    (new / "artifact_verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    assert all(checks.values()), "Artifact verification failed."


if __name__ == "__main__":
    main()
