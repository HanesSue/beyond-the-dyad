"""Verify scientific contracts, executed notebook, saved hashes, and a recovery probe."""

import argparse
import json
import unittest
from datetime import datetime, timezone

import nbformat

from .config import ExperimentConfig
from .data import ROOT, ObservationDataset, prepare_fold, sha, write_json
from .recovery import recovery_check
from .test_model import CognitiveContracts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-recovery", action="store_true")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CognitiveContracts)
    tests = unittest.TextTestRunner(verbosity=1).run(suite)
    if not tests.wasSuccessful():
        raise SystemExit("Cognitive contracts failed")

    base = ROOT / "project/results/cognitive_model"
    notebook_path = ROOT / "project/notebooks/02-cognitive-modeling-main.ipynb"
    execution = json.loads((base / "notebook_execution.json").read_text())
    assert execution["sha256"] == sha(notebook_path), "Notebook changed after execution"
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in cells)
    assert not any(o.output_type == "error" for c in cells for o in c.outputs)

    manifests = sorted(base.glob("*/manifest.json"))
    if not manifests:
        raise SystemExit("Run the notebook first")
    latest_path = max(manifests, key=lambda p: json.loads(p.read_text())["executed_at_utc"])
    manifest = json.loads(latest_path.read_text())
    current_code = {str(p.relative_to(ROOT)): sha(p) for p in ROOT.joinpath("project/experiments/cognitive_model").glob("*.py")}
    assert manifest["code_sha256"] == current_code, "Code changed after the latest saved run"
    for name, digest in manifest["output_sha256"].items():
        assert sha(latest_path.parent / name) == digest, f"Changed output: {name}"

    recovery_path = None
    if not args.skip_recovery:
        config = ExperimentConfig(n_components=4)
        dataset = ObservationDataset.load(config)
        prepared = prepare_fold(dataset, (1, 2), (3,), config)
        recovery = recovery_check(prepared, config)
        recovery_path = base / "synthetic-recovery.json"
        report = {
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            "kind": recovery["kind"], "config": config.to_dict(),
            "train_games": [1, 2], "test_games": [3], "truth": recovery["truth"],
            "coefficient_recovery": json.loads(recovery["coefficient_recovery"].to_json(orient="records")),
            "model_comparison": json.loads(recovery["model_comparison"].to_json(orient="records")),
            "fitted_hyperparameters": recovery["fitted_hyperparameters"],
            "warning": recovery["warning"], "data": dataset.provenance,
            "code_sha256": current_code,
        }
        write_json(recovery_path, report)
        print(recovery["coefficient_recovery"][["parameter", "true_value", "mean", "true_in_conditional_95"]].to_string(index=False))
        print(recovery["model_comparison"].query("split == 'test'").to_string(index=False))

    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "contracts_passed": tests.testsRun, "contracts_failed": 0,
        "notebook": execution, "latest_verified_run": str(latest_path.parent.relative_to(ROOT)),
        "verified_output_hashes": len(manifest["output_sha256"]),
        "recovery_run_this_validation": not args.skip_recovery,
        "recovery_report": str(recovery_path.relative_to(ROOT)) if recovery_path else None,
        "code_sha256": current_code,
        "scope": "Technical verification and one synthetic recovery probe; not evidence for human imitation or general identifiability",
    }
    write_json(base / "technical_validation.json", report)
    print("Verified:", base / "technical_validation.json")


if __name__ == "__main__":
    main()
