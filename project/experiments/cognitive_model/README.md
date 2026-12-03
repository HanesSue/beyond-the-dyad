# Cognitive modeling workspace

Main interface: [02-cognitive-modeling-main.ipynb](../../notebooks/02-cognitive-modeling-main.ipynb).

- [Implemented model design (Chinese)](../../docs/22-cognitive-model-experiment-design.zh.md)
- [Code, architecture, pipeline, parameters and modification guide (Chinese)](../../docs/23-cognitive-model-code-guide.zh.md)

This package predicts real human Diplomacy style observations using four competing mechanisms, with matched context, self-history and immediate-response controls. It does not train a language model. Default: CISR, 8 training-fitted coordinates, games 1–11 for parameter fitting and game 12 for sequential evaluation after personal calibration.

From the repository root, select `.venv-cognitive/bin/python` or launch:

```bash
.venv-cognitive/bin/jupyter lab project/notebooks/02-cognitive-modeling-main.ipynb
```

Recreate the environment with Python 3.12:

```bash
python3.12 -m venv .venv-cognitive
.venv-cognitive/bin/python -m pip install -r project/experiments/cognitive_model/requirements.lock.txt
.venv-cognitive/bin/python -m ipykernel install --prefix .venv-cognitive --name beyond-dyad-cognitive --display-name "Beyond the Dyad - Cognitive (Python 3.12)"
```

Run without Jupyter:

```bash
.venv-cognitive/bin/python -m project.experiments.cognitive_model.run
.venv-cognitive/bin/python -m project.experiments.cognitive_model.run --all-folds
```

Check scientific contracts, execute the actual notebook, then audit saved results and run a small closed-loop synthetic recovery:

```bash
.venv-cognitive/bin/python -m project.experiments.cognitive_model.test_model
.venv-cognitive/bin/python -m project.experiments.cognitive_model.execute_notebook
.venv-cognitive/bin/python -m project.experiments.cognitive_model.validate_workspace
```

Outputs go to unique folders under `project/results/cognitive_model/`. Configuration, transformations, searches, conditional posteriors, predictions, internal state traces, and data/code hashes are saved. See the guide before regenerating the notebook template: `build_notebook.py` overwrites the notebook, including edits and outputs.

The default notebook runs one held-out game only. Full LOO and recovery cells are explicit optional switches. Coefficient intervals are conditional on selected hyperparameters and simplified independence assumptions. Context is limited to public year/season. All games have had prior exploratory exposure. These checks establish an operational experiment environment, not a causal finding of human imitation.
