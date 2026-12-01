# Small batch style measurement experiment

This is a development pilot of an auditable 18-feature prototype, CISR, and
StyleDistance. It does not fit adaptation or cognitive models.

## Reproduce

Run commands from the repository root. The recorded run used an isolated Python
3.14.6 environment, independently of the main project's Python 3.12 specification.
The main `pyproject.toml` and `uv.lock` were not changed.

```sh
python3 -m venv .venv-style-probe
.venv-style-probe/bin/python -m pip install -r project/experiments/style_probe/requirements.lock.txt
.venv-style-probe/bin/python project/experiments/style_probe/prepare_batch.py
.venv-style-probe/bin/python project/experiments/style_probe/download_models.py
.venv-style-probe/bin/python project/experiments/style_probe/run_probe.py
.venv-style-probe/bin/python project/experiments/style_probe/verify_probe.py
```

The download step needs network access, but model inference runs locally and
offline. No corpus text is uploaded. Large model caches and the environment are
ignored by Git. Reusing existing snapshots avoids a new download.

`download_models.py` resolves the official repository revision at download time.
For an exact rerun use the revisions in the saved `model_manifest.json`, rather
than assuming that future official `main` revisions remain unchanged.

## Inputs and outputs

- `project/data/style-probes/development-triplets.json`: 16 constructed triplets,
  48 text rows. Additional cases are development examples, not independently
  validated ground truth.
- `project/data/style-probes/human-message-sample.jsonl`: 60 actual messages,
  five per game, sampled with seed 20261130 and length strata.
- `project/results/style_probe_v0/`: raw features, hit spans, candidate opportunities,
  embeddings, all pair distances, sample coverage, versions and verification.

The baseline is a rule prototype. F07, F12 and F18 require manual review, and
lexical markers do not directly estimate mental states. The baseline uses
group-balanced L1 on common valid rate dimensions; encoders use cosine distance.
Absolute distances between different methods must not be compared as if they had
one calibrated scale.

Both encoders use their released mean-pooling architecture, CPU float32, and no
fine-tuning. The standard StyleDistance checkpoint combines synthetic and real
authorship training data. Model code is loaded with `trust_remote_code=False`.
The explicit mean pooling is implemented with `transformers` and checked against
an official CISR example. `sentence-transformers` is not required for this runner.

Human-message data are from Peskov et al. (2020), as distributed in this repository.
See `datasets/diplomacy/README.md` and its CC BY 4.0 license. Constructed examples
are separate from human data. Sample nearest neighbors are for inspection, not
labeled style accuracy or evidence of interpersonal influence.

See `project/docs/06-interpretable-feature-spec.zh.md` for dimensions and
`project/docs/07-style-probe-results.zh.md` for the Chinese results report.

## Candidate v1 and the harder common materials (2026-12-01)

The original `baseline_features.py`, v0 inputs, results and vectors remain frozen.
`baseline_features_v1.py` changes only F07/F12 candidate extraction and counting;
it retains 18 coordinates. It does not resolve semantic request directness or
replace the user's original labels. All other 16 coordinates are checked for
exact equality on the original 108 rows, including the same 60 human messages.

```sh
python3 project/experiments/style_probe/test_baseline_v1.py
python3 project/experiments/style_probe/compare_baseline_versions.py
python3 project/experiments/style_probe/prepare_challenge.py
.venv-style-probe/bin/python project/experiments/style_probe/encode_challenge.py
.venv-style-probe/bin/python project/experiments/style_probe/verify_candidate_outputs.py
```

After the first encoding, `encode_challenge.py --reuse-encoders` can refresh
baseline outputs while verifying the same texts, pinned model metadata and
encoding implementation. Raw and normalized vectors are reused and checked;
changing those encoding inputs requires new inference.

- `project/results/style_probe_v1/`: paired original-batch outputs, changed rows,
  summary, input/code hashes and artifact verification.
- `project/data/style-probes/challenge-001/`: 36 new proposed triplets, two per
  coordinate, a blank review template and material hashes.
- `project/results/style_challenge_001/`: v0/v1 features and two frozen encoder
  representations for the same 108 new text rows; tokenization and provenance.

The challenge is pending independent review. Sixteen triples change agents,
propositions, commitment, speech acts or logical relationships; they are target
coordinate diagnostics rather than evidence of content-independent style.
Twenty are candidate expression/content comparisons. No aggregate accuracy or
model ranking is computed before resolving validity and evaluation roles.
See `project/docs/12-baseline-v1-and-challenge.zh.md` and
`project/docs/13-style-challenge-review.zh.md` for the Chinese report and materials.

## Accepted challenge scoring (2026-12-01)

The project user accepted all 36 materials as a batch. The explicit reply and
material hash are saved in `challenge-001/review-acceptance.json`, separately from
the frozen blank template and preparation manifests. Their pending/false flags
remain preparation snapshots, not the current review status.

```sh
.venv-style-probe/bin/python project/experiments/style_probe/test_challenge_scoring.py
.venv-style-probe/bin/python project/experiments/style_probe/score_challenge.py
.venv-style-probe/bin/python project/experiments/style_probe/verify_challenge_scores.py
.venv-style-probe/bin/python project/experiments/style_probe/analyze_challenge_errors.py
```

`scoring-protocol.json` was recorded before scoring. Baseline A/B and A/C distances
use one three-way common-valid mask with identical group weights. The 20 primary
comparison triples and 16 semantic-sensitive diagnostics stay separate. Named
target completeness is reported independently of full-vector ranking.

Outputs are in `project/results/style_challenge_001_scores/`; the Chinese report
is `project/docs/14-challenge-scoring-results.zh.md`. The error analysis is marked
as post-score descriptive work and does not change materials, metrics or scores.
No inference, model fitting or parameter tuning is needed for this stage.
