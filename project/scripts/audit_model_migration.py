"""核对整理前后的人类观测、默认参数与四模型数值；不下载或重新编码。

先运行 restore_legacy_artifacts.py。旧模块从指定 Git 提交读取到独立内存命名空间，
只用于比较，不写回活跃包。两套代码在同一当前环境、同一向量上运行。
    uv run python project/scripts/audit_model_migration.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from _shared import ROOT, message_ids, new_run_dir, write_json, write_run_manifest
from beyond_the_dyad import features
from cognitive_model.config import ExperimentConfig
from cognitive_model.data import load_observations
from cognitive_model.fitting import run_fold


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def old_modules(commit):
    namespace = "legacy_cognitive_reference"
    package = types.ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    result = {}
    for name in ("config", "data", "beliefs", "replay", "regression", "runner"):
        relative = f"project/experiments/cognitive_model/{name}.py"
        source = git("show", f"{commit}:{relative}").decode("utf-8")
        spec = importlib.util.spec_from_loader(f"{namespace}.{name}", loader=None)
        module = importlib.util.module_from_spec(spec)
        module.__file__ = str(ROOT / relative)
        sys.modules[module.__name__] = module
        exec(compile(source, module.__file__, "exec"), module.__dict__)
        result[name] = module
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="21b21e7")
    args = parser.parse_args()
    commit = git("rev-parse", "--verify", f"{args.reference}^{{commit}}").decode().strip()
    archive = ROOT / "project/outputs/legacy-artifacts" / commit[:12]
    source = archive / "project/data/style-observations/v1"
    if not source.exists():
        raise SystemExit("请先运行 uv run python project/scripts/restore_legacy_artifacts.py")
    config = ExperimentConfig().validate()
    obs = load_observations(config.representation)
    records = [json.loads(line) for line in (source / "messages.jsonl").read_text(encoding="utf-8").splitlines()]
    assert message_ids(obs.messages) == [r["record_id"] for r in records]
    assert obs.messages["messages"].tolist() == [r["text"] for r in records]
    with np.load(source / "baseline.npz", allow_pickle=False) as baseline:
        counts, opportunities = features.extract_many(obs.messages["messages"])
        np.testing.assert_array_equal(counts, baseline["counts"])
        np.testing.assert_array_equal(opportunities, baseline["opportunities"])
    old = old_modules(commit)
    settings = config.to_dict()
    old_config = old["config"].ExperimentConfig(**settings)
    assert {k: v for k, v in old_config.to_dict().items() if k != "verify_data_hashes"} == settings
    current = run_fold(obs, config)
    legacy_data = old["data"].ObservationDataset(records, obs.vectors.copy(), obs.valid.copy(), obs.provenance)
    previous = old["runner"].run_fold(legacy_data, old_config, verbose=False)

    checks = {}
    def compare(name, a, b):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)
        checks[name] = {"shape": list(np.shape(a)), "max_abs_difference": float(np.max(np.abs(a-b))) if np.size(a) else 0.0}
    for name in ("transformed", "residuals", "environment", "context_coefficients"):
        compare(name, getattr(current.prepared, name), getattr(previous.prepared, name))
    for name in config.models:
        a, b = current.models[name], previous.models[name]
        assert (a.tau2, a.posterior.noise_sd) == (b.tau2, b.posterior.noise_sd)
        np.testing.assert_array_equal(a.trials.rows, b.trials.row_indices)
        for field in ("X", "Y", "baselines"):
            compare(f"{name}.{field}", getattr(a.trials, field), getattr(b.trials, field))
        for field in a.trials.traces:
            compare(f"{name}.{field}", a.trials.traces[field], b.trials.traces[field])
        for field in ("mean", "covariance"):
            compare(f"{name}.posterior_{field}", getattr(a.posterior, field), getattr(b.posterior, field))
        for field in a.predictions:
            compare(f"{name}.prediction_{field}", a.predictions[field], b.predictions[field])

    diff = git("diff", "--name-status", "--find-renames", commit, "HEAD").decode("utf-8").splitlines()
    inventory = [line.split("\t") for line in diff]
    out = new_run_dir("reorganization-audit")
    report = {"reference": commit, "current_head": git("rev-parse", "HEAD").decode().strip(),
              "messages_identical": len(records), "feature_cells_identical": int(counts.size),
              "defaults_preserved_except_replaced_hash_switch": True, "numeric_comparisons": checks,
              "current_test_scores": current.comparison.query("split == 'test'").to_dict(orient="records"),
              "git_inventory": inventory,
              "scope": "Same-environment old/new numerical equivalence on the default real-human fold; not a new causal test"}
    write_json(out / "equivalence.json", report)
    write_run_manifest(out, kind="reorganization_numeric_equivalence_audit", config=config.to_dict(),
                       provenance=obs.provenance, reference_commit=commit)
    print(f"相同：{len(records)}条消息、{counts.size}个特征单元，{len(checks)}组数值比较（rtol/atol=1e-9）")
    print(current.comparison.query("split == 'test'").to_string(index=False))
    print("核查记录：", out)


if __name__ == "__main__":
    main()
