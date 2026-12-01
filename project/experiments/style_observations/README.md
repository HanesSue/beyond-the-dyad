# Human dialogue → inspectable style observations v1

Active methods: unchanged 18-coordinate baseline v1 candidate, pinned CISR, pinned StyleDistance. ConvoKit was dropped by the user and remains only as an archived experiment.

The dataset covers all 17,289 published human messages in 12 games. It is a measurement handoff, not a fitted adaptation model. A country-role is an identity within one game; 84 roles exist, 83 sent messages. Never identify the same human across games from a country name.

## Run and inspect

For a fresh clone, restore the published observation assets first. This step uses only Python's standard library and verifies hashes; it does not run the encoders:

```bash
python3 project/experiments/style_observations/transfer.py --restore
```

Then open `project/notebooks/01-inspect-style-observations.ipynb` with a Python environment containing NumPy. The three necessary assets are published under `project/data/style-observations/v1/assets/`: two NPZ matrices and a gzip-compressed SQLite database. Individual files are below 100 MiB. `transfer.py --pack` is the maintainer command that packages the already verified cache for distribution.

To rebuild the measurements from original source instead of reading the published release:

From the repository root, use the existing `.venv-style-probe` environment and local pinned model snapshots:

```bash
.venv-style-probe/bin/python project/experiments/style_observations/test_contracts.py
.venv-style-probe/bin/python project/experiments/style_observations/prepare.py
.venv-style-probe/bin/python project/experiments/style_observations/encode.py
.venv-style-probe/bin/python project/experiments/style_observations/summarize.py
.venv-style-probe/bin/python project/experiments/style_observations/make_notebook.py
.venv-style-probe/bin/python project/experiments/style_observations/verify.py
```

`prepare.py` builds metadata, provenance, source-specific streams, strict prefix counts and baseline evidence. `encode.py` validates the prior 5,920 vectors by ID/text/source/model hashes, encodes the remaining 11,369 locally, checkpoints shards and assembles aligned matrices. The encoding operation is reused from the existing pinned runner, not replaced with a new embedding method. `summarize.py` reports complete-corpus support and same-phase multi-message consistency. `verify.py` checks every target's visibility/time boundary, every feature row/evidence coordinate, source preservation and vector alignment.

Do not run `prepare.py` alone and then reuse a stale encoding/release manifest. Run the full sequence when rebuilding metadata/evidence. Shards are resumable only for exact text hashes, IDs and model revisions. If model files are absent, use the existing `project/experiments/style_probe/download_models.py` procedure first; the normal observation build uses offline inference only.

Open the executed inspection notebook: `project/notebooks/01-inspect-style-observations.ipynb`. It reads observations using Python + NumPy and does not load neural models or require ConvoKit. The read-only interface is in `store.py`:

```python
import sys
sys.path.insert(0, "project/experiments/style_observations")
from store import ObservationStore

with ObservationStore() as data:
    observation = data.observation("g5-m177")
    inputs = data.inputs_for_target("g1-m200")
    for source, ids in inputs["incoming_by_partner"].items():
        counts = data.aggregate_baseline(ids)
        vector = data.aggregate_embedding(ids, "cisr")
```

## Data layout

`project/data/style-observations/v1/` contains the message table, isolated annotations, stream/phase/history indices, baseline arrays, embedding row/status index, leave-one-game-out folds, support/consistency results, worked example and hash manifests.

Large regenerable assets are in ignored `.cache/style-probe/observations-v1/`:

- `observations.sqlite`: original metadata and text, analysis frames, 311,202 feature/evidence rows, embedding status, inbox/outbox indexes.
- `cisr_unit_vectors.npz`, `styledistance_unit_vectors.npz`: aligned 17,289 × 768 float32 matrices, IDs included.
- `shards/`: resumable local inference checkpoints and tokenization provenance.

The release manifest records relative paths and SHA256 for cached assets. The published `assets/manifest.json` additionally records the three distributable files and their restored hashes. A fresh clone can restore the reading assets with the command above; local encoder weights, environments and inference shards are not required for inspection. Archived pilot experiments can still require their own older caches if rerun.

## Contracts that later models must preserve

- A target's inputs contain only same-game, owner-visible messages with `amindex < target_amindex`, grouped by source/recipient. No fixed memory window is imposed. Ordinal message order is not reading time or a verified reply link.
- Current target text, length, labels and full-corpus duplicate counts are absent from `inputs_for_target`. `observation` returns the target separately for evaluation.
- Pool baseline counts and opportunities before division. No opportunity stays `None`; observed zero requires a nonzero denominator. Keep `valid_messages` and `hit_messages` as support, not calibrated confidence.
- Evidence offsets refer to contraction-expanded lexical text, apostrophe-normalized text, or sentence-local units, explicitly labelled. They are not all raw character offsets.
- Embedding aggregates average individual unit vectors equally. No whole-corpus centering/PCA/standardization is applied. Resultant norm is geometry, not psychological uncertainty. Truncated/invalid vectors are excluded by default with explicit IDs.
- Annotation labels (including `False` and `NOANNOTATION`) are preserved separately and are not learner knowledge. Future models may use them only in an explicitly justified analysis.
- Any learned nuisance model, dimension selection or normalization must fit inside training-game folds. Source train/validation/test labels are retained as provenance and do not replace the explicit game-level cognitive evaluation folds.
- Baseline F07/F12/F18 remain candidates requiring review. Other rule and neural measurements retain construct/content/length limitations. This release does not prove a style change is caused by other people.

The protocol and explanatory Chinese handoff are in `protocol.json` and `project/docs/18-style-observation-handoff.zh.md`.
