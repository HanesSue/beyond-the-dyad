# Real-message measurement reliability pilot

This stage adopts the confirmed v1 interpretable baseline, priority CISR, and
StyleDistance comparison. It does not estimate learning, social influence or a
causal effect. Sampling and analysis decisions are saved before style analysis
in `project/data/style-reliability/pilot-001/protocol.json`.

Run from the repository root, using the existing isolated environment:

```sh
python3 project/experiments/style_reliability/prepare_pilot.py
.venv-style-probe/bin/python project/experiments/style_reliability/test_metrics.py
.venv-style-probe/bin/python project/experiments/style_reliability/encode_pilot.py
.venv-style-probe/bin/python project/experiments/style_reliability/analyze_pilot.py
.venv-style-probe/bin/python project/experiments/style_reliability/verify_pilot.py
```

The prepared sample contains complete games 1 and 2: 5,920 messages, 82 directed
streams, 838 sender-recipient-year-season cells. Structural selection contrasts
median message length while requiring sufficient 20-message cells. No style
values or adaptation results were used for selection.

The same cells contribute their earliest 1, 5, 10 and 20 messages when available.
Named features pool counts and opportunities; absent opportunities remain missing.
Embeddings average message-unit vectors. Repeated balanced splits describe
subsampling variation, not new independent observations. Matched cohorts keep
support constant; reference comparisons require the same phase, a different
sender and similar mean length. Report per game and equal-game macros.

Mean-centered cosine is a sensitivity check using the full pilot mean. It must
not become a past-only prediction input without training-only preprocessing and
new validation. Nuisance R2 is in-sample descriptive association, not contamination
or a causal decomposition; identities may carry the desired style differences.

- `project/data/style-reliability/pilot-001/`: sample, structural inventory,
  directed streams, phase cells, frozen protocol and source hashes.
- `project/results/style_reliability_001/`: compact baseline counts, individual
  block diagnostics, matched summaries, nuisance/length diagnostics, example
  histories, manifests and verification.
- `.cache/style-probe/reliability-001/`: full extraction details and two unit
  vector matrices. These large regenerable artifacts are ignored by Git and
  referenced by path and SHA in `inference_manifest.json`.

Plotting uses the existing workspace environment with matplotlib; no new package
was installed. In this workspace the command is:

```sh
../.venv/bin/python project/experiments/style_reliability/plot_pilot.py
```

See `project/docs/15-progress-and-research-use.zh.md` for progress and research
dependencies, and `project/docs/16-real-message-reliability.zh.md` for the report.
