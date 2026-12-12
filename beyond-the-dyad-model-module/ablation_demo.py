"""Offline source-only ablation. Synthetic inputs by default, never starts a fit or real run."""
import argparse
from pathlib import Path

import numpy as np
import model
import source_ablation as ab


def paired_stream(key, context, params, source, events):
    """One player, game and fold. Events are (amindex, kind, partner, values, valid, phase).

    Yields predictions before observing each outgoing message. Consume the entire
    visible history in order, even if only some predictions will be scored.
    """
    if key not in ab.MODELS or not source:
        raise ValueError("Expected one of the six source-ablation models and a known source")
    c = model.context(context)
    if c["embedding"]:
        raise ValueError("The intervention here is for bounded features only")
    # The frozen runner normally sets these globals inside execute(), after locking.
    ab.np, ab.model = np, model
    pair = ab.Pair(key, c, params, source)
    for idx, kind, partner, x, valid, phase in events:
        if kind == "out":
            real, neutral, seen, receipts = pair.predict(partner, phase, idx)
            yield dict(amindex=idx, recipient=partner, last_seen=seen, prior_A=receipts,
                       real=real.copy(), neutral_A=neutral.copy())
        pair.reveal(kind, partner, x, valid, idx)


def demo():
    ab.np, ab.model = np, model
    ab.mechanism_checks()
    context = dict(axes=["laughter_message"], axis_types=["binary_message"], prior_mean=[.05])
    # One of twenty early sends contains laughter. Both b and c equal .05.
    events = [(i, "out", "B", [float(i == 0)], [True], 0) for i in range(20)]
    events += [(20, "in", "A", [1.], [True], 0),
               (21, "out", "B", [1.], [True], 0),
               (22, "out", "A", [0.], [True], 0)]
    print("SYNTHETIC ONLY | A sent laughter | real vs neutral A | P -> B at 21, P -> A at 22")
    print("model    B_real  B_neutral  A_real  A_neutral   Brier_gain_B(y=1)   Brier_gain_B(y=0)")
    for key in ab.MODELS:
        params = {"s": .5, "alpha": .2} if key in model.TRANSFER else {}
        b, a = list(paired_stream(key, context, params, "A", events))[-2:]
        r, n = b["real"][0], b["neutral_A"][0]
        ar, an = a["real"][0], a["neutral_A"][0]
        # M1 uses its own revealed output at 21 for prediction 22.
        expected_b = {"model11": .24, "model13": .145}.get(key, .05)
        expected_a = .24 if key in model.TRANSFER else (2.25/26 if key == "model1" else .05)
        np.testing.assert_allclose([r, n, ar, an], [expected_b, .05, expected_a,
                                   2.25/26 if key == "model1" else .05], rtol=0, atol=1e-12)
        ab.require(b["last_seen"] == 20 and a["last_seen"] == 21 and b["prior_A"] == 1,
                   "Incorrect causal clock or source")
        # Alternative hypothetical labels, both scored against the same pre-reveal forecast.
        print(f"{key:7}  {r:.4f}  {n:.4f}     {ar:.4f}  {an:.4f}      "
              f"{(1-n)**2-(1-r)**2:+.6f}           {n*n-r*r:+.6f}")
    print("PASS | zero rate, mask, recipient routing, controls and paired predictions")


def check_repo(root):
    """Read-only preflight for a full, already prepared project. No model replay."""
    root = root.resolve()
    pack = root / "project/outputs/source-ablation-v1/inputs"
    if not (pack / "manifest.json").is_file():
        raise SystemExit("Missing prepared inputs. Supply the full research repository, not this ZIP.")
    plan = ab.load(pack / "manifest.json")
    for name in ("model.py", "source_ablation.py"):
        ab.require(ab.digest(root / "project" / name) == ab.digest(Path(__file__).with_name(name)),
                   f"Package and repository differ: {name}")
    ab.require(plan["models"] == list(ab.MODELS) and plan["schemes"] == list(ab.SCHEMES)
               and plan["binary"] == list(ab.BINARY), "Protocol mismatch")
    for group in ("checksums", "indexes", "archive_hashes_to_check_at_run"):
        base = pack if group == "indexes" else root
        for name, sha in plan[group].items():
            path = (base / name).resolve()
            ab.require(path.is_relative_to(base) and path.is_file() and ab.digest(path) == sha,
                       f"Missing or changed: {name}")
        print(f"{group}: {len(plan[group])} verified")
    print("Input hashes verified. No fit, replay, process or score checks performed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-repo", type=Path, help="Read-only hash check of a prepared full repo")
    args = parser.parse_args()
    if args.check_repo is None:
        demo()
    else:
        check_repo(args.check_repo)
