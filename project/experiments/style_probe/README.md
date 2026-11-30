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
