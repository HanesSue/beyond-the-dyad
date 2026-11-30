"""Check recorded artifacts, known counting pitfalls and one official CISR demo."""

from __future__ import annotations

import json

import numpy as np

from baseline_features import extract
from run_probe import OUT, encode


def main():
    manifest = json.loads((OUT / "model_manifest.json").read_text())
    # Two sentences from the official README, within its published short example.
    inputs = ["r u a fan of them or something?", "Are you one of their fans?"]
    _, vectors, _ = encode([
        {"record_id": f"official-demo-{i}", "text": text} for i, text in enumerate(inputs)
    ], manifest["cisr"])
    similarity = float(vectors[0] @ vectors[1])
    checks = {
        "official_cisr_demo_cosine": similarity,
        "official_readme_rounded_reference": 0.078,
        "official_demo_matches_within_0_002": abs(similarity - .078) < .002,
        "official_demo_source": "https://github.com/nlpsoc/Style-Embeddings",
        "f12_possessive_not_contraction": extract("France's proposal is clear.")["features"]["F12"]["count"] == 0,
        "f17_without_i_is_missing": extract("Okay.")["features"]["F17"]["value"] is None,
        "f17_capital_i_is_observed_zero": extract("I agree.")["features"]["F17"]["value"] == 0,
        "contraction_pair_lexical_denominator_equal": extract("I don't agree.")["n_analysis_words"] == extract("I do not agree.")["n_analysis_words"],
    }
    for name in ("cisr", "styledistance"):
        data = np.load(OUT / f"{name}_embeddings.npz")
        passed = (data["normalized"].shape == (108, 768)
                  and np.isfinite(data["normalized"]).all()
                  and np.allclose(np.linalg.norm(data["normalized"], axis=1), 1, atol=1e-5))
        checks[f"{name}_vector_checks_passed"] = bool(passed)
    for key, value in checks.items():
        if isinstance(value, bool):
            assert value, key
    (OUT / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
