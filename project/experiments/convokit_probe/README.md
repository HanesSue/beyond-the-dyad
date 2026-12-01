# ConvoKit measurement pilot 001

This is an additive comparison with the frozen baseline v1, CISR and StyleDistance experiments. It does **not** fit a cognitive influence model or replace the existing 18 features.

## What ran

- Official ConvoKit 5.0.0 `PolitenessStrategies`: `politeness_api` (21 binary coordinates) and `politeness_local` (18 binary coordinates).
- Official `Coordination.fit`: eight utterance-level function-word presence categories. **These vectors are not coordination scores.**
- Official reply-conditioned `Coordination` on four synthetic exchanges only, to verify the subtraction of baseline usage. No human reply edges were fabricated.
- All 108 texts from the 36 accepted challenge triplets; 5,920 messages from the same preselected games 1/2 as the reliability pilot; original 60-message audit. There are 6,078 unique IDs after overlap.
- Same 20/16 primary/semantic split, native equal-coordinate L1, no scoring-dependent tuning. Same 74 phase cells with at least 20 messages, earliest 5/10/20 messages, same split seeds and reference cells.

`protocol.json` was written before extraction/scoring. Native binary feature inventories are compared separately; adding their raw coordinates together would change their weighting and has not been validated. A zero denotes no detected marker, not a universal opportunity to use it or an absence of style.

## Reproduce

Python 3.12.16 was used in `.venv-convokit-probe`. The other experiment environments and root dependency lock were unchanged. For a new Python 3.12 environment, install the provided lock **with `--no-deps`**; it explicitly includes dependencies needed for the tested modules and omits unrelated LLM components declared by the full toolkit.

```bash
python3.12 -m venv .venv-convokit-probe
.venv-convokit-probe/bin/python -m pip install --no-deps -r project/experiments/convokit_probe/requirements.lock.txt
.venv-convokit-probe/bin/python project/experiments/convokit_probe/test_probe.py
.venv-convokit-probe/bin/python project/experiments/convokit_probe/run_probe.py
.venv-convokit-probe/bin/python project/experiments/convokit_probe/analyze_probe.py
.venv-convokit-probe/bin/python project/experiments/convokit_probe/verify_probe.py
```

The package's config resolver is redirected locally during `Corpus` construction, without altering extraction or scoring code. `TextParser` uses official `en_core_web_sm==3.8.0` with NER disabled. No blanket text cleaning, case normalization of raw messages, LLM calls, model fitting or encoder reruns were introduced. The official politeness module lowercases its stored token strings; original message text is retained.

Outputs: `project/results/convokit_probe_001/`. Full parses/markers remain in ignored `.cache/style-probe/convokit-001/parsed_and_markers.jsonl`; selected evidence spans are in `marker_audit.jsonl`. Source package hashes, parser hashes, versions and output hashes are recorded. Re-running analysis uses saved feature matrices, not the neural encoders.

The local archive URL in the lock points to the official PyPI release and records its SHA256. Installation is deliberately a module-specific environment; `pip check` for every optional toolkit feature is not a claim made by this pilot.

Interpretation, examples, limitations and literature: [Chinese report](../../docs/17-convokit-evaluation.zh.md).
