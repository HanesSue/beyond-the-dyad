"""Verify source/artifact hashes, IDs, scoring roles and exposure block metadata."""

import json
from pathlib import Path

import numpy as np

from run_probe import ROOT, OUT, loadlines, sha, write


def main():
    extraction = json.loads((OUT / "extraction_manifest.json").read_text())
    analysis = json.loads((OUT / "analysis_manifest.json").read_text())
    for manifest in (extraction, analysis):
        for path, expected in manifest["source_sha256"].items():
            assert sha(ROOT / path) == expected, path
        for name, expected in manifest["output_sha256"].items():
            assert sha(OUT / name) == expected, name
    assert sha(Path(__file__).with_name("protocol.json")) == extraction["protocol_sha256"]
    import convokit
    import spacy
    package = Path(convokit.__file__).parent
    model = Path(spacy.load("en_core_web_sm", disable=["ner"]).path)
    for name, expected in extraction["official_package_source_sha256"].items():
        assert sha(package / name) == expected, name
    for name, expected in extraction["parser_files_sha256"].items():
        assert sha(model / name) == expected, name
    records = loadlines(OUT / "records.jsonl")
    ids = [r["record_id"] for r in records]
    assert len(ids) == len(set(ids)) == 6078
    assert extraction["n_pilot"] == 5920
    assert extraction["n_challenge"] == 108
    assert extraction["n_original_human_audit"] == 60
    byid = {r["record_id"]: r for r in records}
    for path in ("project/data/style-reliability/pilot-001/records.jsonl",
                 "project/results/style_challenge_001/records.jsonl"):
        for original in loadlines(ROOT / path):
            assert byid[original["record_id"]]["text"] == original["text"]
    for original in loadlines(ROOT / "project/results/style_probe_v0/records.jsonl"):
        if original["origin"] == "published_human_diplomacy_message":
            assert byid[original["record_id"]]["text"] == original["text"]
    schema = json.loads((OUT / "feature_schema.json").read_text())["methods"]
    for method, names in schema.items():
        z = np.load(OUT / f"{method}.npz")
        assert z["ids"].tolist() == ids
        assert z["features"].tolist() == names
        assert z["values"].shape == (6078, len(names))
        assert set(np.unique(z["values"])) <= {0, 1}
    rows = json.loads((OUT / "challenge_distances.json").read_text())
    for method in schema:
        selected = [r for r in rows if r["method"] == method]
        assert len(selected) == 36
        assert sum(r["primary_eligible"] for r in selected) == 20
        for r in selected:
            if r["primary_eligible"]:
                diff = r["style_distance"] - r["content_distance"]
                expected = "positive" if diff > 1e-7 else "negative" if diff < -1e-7 else "tie"
                assert r["outcome"] == expected
    blocks = loadlines(OUT / "reliability_blocks.jsonl")
    assert len(blocks) == 222
    for k in (5, 10, 20):
        assert sum(b["k"] == k for b in blocks) == 74
    for b in blocks:
        source = [byid[x] for x in b["record_ids"]]
        assert len(source) == b["k"]
        assert len({(r["game_id"], r["sender"], r["recipient"], r["year"], r["season"]) for r in source}) == 1
        assert [r["amindex"] for r in source] == sorted(r["amindex"] for r in source)
        assert b["available_after_amindex"] == source[-1]["amindex"]
        for m, result in b["methods"].items():
            n = result["n_messages"]
            assert n == b["k"]
            assert np.allclose(np.array(result["hit_messages"]) / n, result["rates"])
    write(OUT / "verification.json", {"verified": True,
        "checks": ["source and output hashes", "6078 unique IDs and exact original text sets",
                   "binary native schemas", "20/16 scoring roles and tie handling",
                   "same 74-cell multi-message cohort", "chronological availability and denominators"],
        "verification_code_sha256": sha(__file__),
        "unit_checks": "Separate test_probe.py: identity/reply edges, unsigned distance, binary denominator, coordination baseline/missingness, strategy extraction"})
    print("ConvoKit source, scores, binary schemas and 222 chronological blocks verified.")


if __name__ == "__main__":
    main()
