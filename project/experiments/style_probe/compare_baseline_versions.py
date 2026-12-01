"""Run candidate v1 on the frozen 108 rows; compare the same 60 human messages."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import baseline_features as v0
import baseline_features_v1 as v1

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "project/results/style_probe_v0"
OUT = ROOT / "project/results/style_probe_v1"
KEYS = ("count", "opportunity", "valid", "value")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (OLD / "records.jsonl").read_text().splitlines()]
    frozen = {r["record_id"]: r for r in
              (json.loads(line) for line in (OLD / "baseline_details.jsonl").read_text().splitlines())}
    computed = {}
    deltas = []
    for record in records:
        rid = record["record_id"]
        current_old = v0.extract(record["text"])
        new = v1.extract(record["text"])
        computed[rid] = new
        for fid in current_old["features"]:
            old_f, new_f = frozen[rid]["features"][fid], new["features"][fid]
            assert all(current_old["features"][fid][k] == old_f[k] for k in KEYS), (rid, fid)
            if fid not in {"F07", "F12"}:
                assert new_f == old_f, ("Unexpected coordinate change", rid, fid)
            if any(new_f[k] != old_f[k] for k in KEYS):
                deltas.append({"record_id": rid, "origin": record["origin"],
                               "text": record["text"], "feature_id": fid,
                               "v0": old_f, "v1": new_f})
    (OUT / "baseline_details.jsonl").write_text("".join(
        json.dumps({"record_id": r["record_id"], **computed[r["record_id"]]}, ensure_ascii=False) + "\n"
        for r in records))
    (OUT / "changed_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in deltas))
    humans = [r for r in records if r["origin"] == "published_human_diplomacy_message"]
    assert len(humans) == 60
    coverage = {}
    for fid in ("F07", "F12", "F18"):
        coverage[fid] = {}
        for version, mapping in (("v0", frozen), ("v1", computed)):
            fs = [mapping[r["record_id"]]["features"][fid] for r in humans]
            coverage[fid][version] = {
                "valid_messages": sum(f["valid"] for f in fs),
                "messages_with_hit": sum(f["count"] > 0 for f in fs),
                "total_count": sum(f["count"] for f in fs),
                "total_opportunity": sum(f["opportunity"] for f in fs)}
    human_changes = [r for r in deltas if r["origin"] == "published_human_diplomacy_message"]
    summary = {"executed_on": "2026-12-01", "records": len(records), "human_messages": len(humans),
               "changed_human_messages": len({r["record_id"] for r in human_changes}),
               "changed_human_feature_rows": len(human_changes),
               "changed_human_rows_by_feature": dict(Counter(r["feature_id"] for r in human_changes)),
               "human_coverage": coverage,
               "checks": {"v0_recomputed_matches_frozen": True,
                          "other_16_coordinates_identical": True,
                          "feature_count_still_18": len(v1.FEATURES) == 18},
               "metrics": None,
               "note": "Paired development outputs, not adjudicated accuracy, semantic request validation or influence evidence."}
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    manifest = {"executed_on": "2026-12-01", "python": sys.version,
                "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                                  (OLD / "records.jsonl", OLD / "baseline_details.jsonl", Path(__file__),
                                   Path(__file__).with_name("baseline_features.py"),
                                   Path(__file__).with_name("baseline_features_v1.py"))},
                "preserved_encoder_sha256": {name: sha(OLD / name) for name in
                                              ("cisr_embeddings.npz", "styledistance_embeddings.npz")},
                "scope": "Candidate v1 count corrections; F07 pragmatic interpretation unresolved; no encoder run or new dimensions."}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
