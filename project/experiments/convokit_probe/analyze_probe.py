"""Compare fixed native inventories without tuning them to observed effects."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from run_probe import OUT, loadlines, sha, write

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project/experiments/style_reliability"))
sys.path.insert(0, str(ROOT / "project/experiments/style_probe"))
from metrics import balanced_partitions, stable_seed, clean, corr, ranks, orthogonal_basis, explained_fraction
from analyze_pilot import make_design
from score_challenge import outcome, summarize

METHODS = ("politeness_api", "politeness_local", "coordination_markers")


def native_distance(a, b):
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def challenge(records, matrices, schemas):
    triples = json.loads((ROOT / "project/data/style-probes/challenge-001/triplets.json").read_text())
    accepted = json.loads((ROOT / "project/data/style-probes/challenge-001/review-acceptance.json").read_text())
    assert sha(ROOT / "project/data/style-probes/challenge-001/triplets.json") == accepted["material_sha256"]
    pos = {r["record_id"]: i for i, r in enumerate(records)}
    rows = []
    for triple in triples:
        ids = [triple["probe_id"] + ":" + x for x in "ABC"]
        ix = [pos[x] for x in ids]
        for key, i in zip("ABC", ix):
            assert records[i]["text"] == triple["texts"][key]
        primary = triple["evaluation_role"] == "candidate_style_content_comparison"
        for method in METHODS:
            a, b, c = matrices[method][ix]
            sd, cd = native_distance(a, b), native_distance(a, c)
            def changes(x, y):
                return {name: [int(v1), int(v2)] for name, v1, v2 in zip(schemas[method], x, y) if v1 != v2}
            rows.append({"probe_id": triple["probe_id"], "feature_id": triple["feature_id"], "method": method,
                "primary_eligible": primary, "style_distance": sd, "content_distance": cd,
                "margin": sd - cd, "outcome": outcome(sd, cd) if primary else "semantic_diagnostic_only",
                "A_B_coordinate_changes": changes(a, b), "A_C_coordinate_changes": changes(a, c)})
    previous = json.loads((ROOT / "project/results/style_challenge_001_scores/summary.json").read_text())
    summary = {"n_primary": 20, "n_semantic_diagnostic": 16,
        "comparison_caution": "Unequal feature scopes and geometries; development diagnostics, not a general style accuracy leaderboard",
        "existing_methods": {k: previous["primary"][k] for k in ("baseline_v1", "cisr", "styledistance")},
        "convokit": {m: summarize([r for r in rows if r["method"] == m and r["primary_eligible"]]) for m in METHODS},
        "by_feature": {m: {fid: Counter(r["outcome"] for r in rows if r["method"] == m and
            r["primary_eligible"] and r["feature_id"] == fid) for fid in sorted({r["feature_id"] for r in rows if r["primary_eligible"]})} for m in METHODS}}
    write(OUT / "challenge_distances.json", rows)
    write(OUT / "challenge_summary.json", summary)
    return summary


def reliability(records, matrices, schemas):
    pilot = loadlines(ROOT / "project/data/style-reliability/pilot-001/records.jsonl")
    pos = {r["record_id"]: i for i, r in enumerate(records)}
    ix = [pos[r["record_id"]] for r in pilot]
    values = {m: x[ix].astype(float) for m, x in matrices.items()}
    ppos = {r["record_id"]: i for i, r in enumerate(pilot)}
    cells = {r["cell_id"]: r for r in loadlines(ROOT / "project/data/style-reliability/pilot-001/phase_cells.jsonl")}
    prior_blocks = loadlines(ROOT / "project/results/style_reliability_001/blocks.jsonl")
    protocol = json.loads((ROOT / "project/data/style-reliability/pilot-001/protocol.json").read_text())
    selected = [b for b in prior_blocks if b["k"] in (5, 10, 20) and cells[b["cell_id"]]["n_messages"] >= 20]
    assert len(selected) == 222
    blocks = []
    for block in selected:
        k = block["k"]
        index = np.array([ppos[rid] for rid in block["record_ids"]])
        parts = balanced_partitions(k, stable_seed(block["cell_id"] + f":{k}", protocol["seed"]), protocol["max_balanced_partitions"])
        assert len(parts) == block["n_unique_partitions"]
        ref = cells[block["reference_cell_id"]] if block["reference_cell_id"] else None
        rix = np.array([ppos[rid] for rid in ref["record_ids"][:k]]) if ref else None
        methods = {}
        for method, x in values.items():
            within = [np.abs(x[index[a]].mean(0) - x[index[b]].mean(0)) for a, b in parts]
            cross = [np.abs(x[index[a]].mean(0) - x[rix[b]].mean(0)) for a, b in parts] if ref else []
            rates = x[index].mean(0)
            methods[method] = {"hit_messages": x[index].sum(0), "n_messages": k, "rates": rates,
                "split_abs_difference_by_coordinate": np.mean(within, axis=0),
                "split_mean_L1": float(np.mean(within)),
                "reference_mean_L1": float(np.mean(cross)) if cross else None,
                "ordered_half_mean_L1": native_distance(x[index[:k//2]].mean(0), x[index[k//2:]].mean(0)),
                "active_coordinates": int(np.sum(rates > 0)), "all_zero": bool(not rates.any())}
        blocks.append({k: block[k] for k in ("block_id", "cell_id", "k", "game_id", "record_ids", "available_after_amindex", "reference_cell_id")} | {"methods": methods})
    with (OUT / "reliability_blocks.jsonl").open("w") as f:
        for b in blocks:
            f.write(json.dumps(clean(b), ensure_ascii=False, allow_nan=False) + "\n")
    summary = {"messages": len(pilot), "matched_cells": 74, "blocks": len(blocks),
        "warning": "Low L1 can reflect sparse/all-zero features; only compare block sizes within the same method. Different methods' distances have different scales.", "methods": {}}
    for method in METHODS:
        info = {}
        for k in (5, 10, 20):
            bs = [b for b in blocks if b["k"] == k]
            paired = [b for b in bs if b["reference_cell_id"] is not None]
            def macro(rows, key):
                return float(np.mean([np.median([b["methods"][method][key] for b in rows if b["game_id"] == g]) for g in (1, 2)]))
            rates = np.array([b["methods"][method]["rates"] for b in bs])
            info[str(k)] = {"n_cells": len(bs), "by_game": {str(g): sum(b["game_id"] == g for b in bs) for g in (1, 2)},
                "split_L1_equal_game_macro": macro(bs, "split_mean_L1"),
                "ordered_L1_equal_game_macro": macro(bs, "ordered_half_mean_L1"),
                "all_zero_blocks": sum(b["methods"][method]["all_zero"] for b in bs),
                "median_active_coordinates": float(np.median([b["methods"][method]["active_coordinates"] for b in bs])),
                "coordinates_with_between_block_variation": int(np.sum(np.std(rates, axis=0) > 1e-12)),
                "paired_reference_cells": len(paired),
                "paired_within_L1_equal_game_macro": macro(paired, "split_mean_L1"),
                "paired_reference_L1_equal_game_macro": macro(paired, "reference_mean_L1")}
        summary["methods"][method] = info
    write(OUT / "reliability_summary.json", clean(summary))
    design, groups, _ = make_design(pilot)
    allcols = list(range(design.shape[1]))
    bases = {label: orthogonal_basis(design[:, [c for c in allcols if c not in drop]]) for label, drop in
             (("full", []), ("no_length", groups["length"]), ("no_phase", groups["phase"]), ("no_content", groups["content"]))}
    ll = np.log1p([r["n_words"] for r in pilot])
    residual_ll = ll - bases["no_length"] @ (bases["no_length"].T @ ll)
    cov = {"n_messages": len(pilot), "feature_measurement": "Message-level binary presence; NOT word-normalized rates or request opportunities",
           "association_warning": "In-sample description, no influence effect; presence tends to rise with message length", "methods": {}}
    for method, x in values.items():
        r2 = {name: explained_fraction(x, basis) for name, basis in bases.items()}
        features = []
        for i, fid in enumerate(schemas[method]):
            y = x[:, i]
            residual = y - bases["no_length"] @ (bases["no_length"].T @ y)
            features.append({"feature": fid, "hit_messages": int(y.sum()), "message_prevalence": float(y.mean()),
                "raw_spearman_log_length": corr(ranks(ll), ranks(y)),
                "partial_pearson_log_length": corr(residual_ll, residual)})
        cov["methods"][method] = {"dimension": x.shape[1], "all_zero_messages": int(np.sum(x.sum(1) == 0)),
            "zero_hit_coordinates": [f["feature"] for f in features if f["hit_messages"] == 0],
            "features": features, "full_observed_R2": r2["full"],
            "incremental_length_R2": r2["full"] - r2["no_length"],
            "incremental_phase_R2": r2["full"] - r2["no_phase"],
            "incremental_content_proxy_R2": r2["full"] - r2["no_content"]}
    write(OUT / "coverage_and_length.json", clean(cov))
    return summary, cov


def main():
    manifest = json.loads((OUT / "extraction_manifest.json").read_text())
    for name, expected in manifest["output_sha256"].items():
        assert sha(OUT / name) == expected, name
    records = loadlines(OUT / "records.jsonl")
    ids = [r["record_id"] for r in records]
    matrices, schemas = {}, {}
    for method in METHODS:
        z = np.load(OUT / f"{method}.npz")
        assert z["ids"].tolist() == ids
        matrices[method], schemas[method] = z["values"], z["features"].tolist()
    cs = challenge(records, matrices, schemas)
    rs, coverage = reliability(records, matrices, schemas)
    sources = [OUT / "extraction_manifest.json", Path(__file__), Path(__file__).with_name("protocol.json"),
               ROOT / "project/results/style_challenge_001_scores/summary.json",
               ROOT / "project/results/style_reliability_001/blocks.jsonl",
               ROOT / "project/experiments/style_reliability/metrics.py",
               ROOT / "project/experiments/style_reliability/analyze_pilot.py",
               ROOT / "project/experiments/style_probe/score_challenge.py"]
    outputs = ["challenge_distances.json", "challenge_summary.json", "reliability_blocks.jsonl", "reliability_summary.json", "coverage_and_length.json"]
    write(OUT / "analysis_manifest.json", {"run_on": "2026-12-01",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sources},
        "output_sha256": {name: sha(OUT / name) for name in outputs},
        "fitted_or_tuned_parameters": False})
    print(json.dumps({"challenge": cs["convokit"], "dimension": {m: len(schemas[m]) for m in METHODS},
        "split_L1_k5_k10_k20": {m: [rs["methods"][m][str(k)]["split_L1_equal_game_macro"] for k in (5,10,20)] for m in METHODS},
        "incremental_length_R2": {m: coverage["methods"][m]["incremental_length_R2"] for m in METHODS}}, indent=2))


if __name__ == "__main__":
    main()
