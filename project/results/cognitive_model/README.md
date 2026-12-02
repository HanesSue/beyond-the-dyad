# Cognitive-model workspace validation · 2026-12-02

This directory contains technical and exploratory outputs, not a confirmed finding of cross-partner imitation.

## Executed real-human run

[20261202T233241Z-cisr-ee5064](20261202T233241Z-cisr-ee5064/) is the finalized default notebook run: frozen CISR observations, 8 train-fitted coordinates, games 1–11 for population parameters, game 12 held out for sequential prediction. Each person's first 10 valid outputs calibrate their baseline. There are 15,334 training and 1,125 test targets.

| Model | Test mean log score | Gain over baseline |
| --- | ---: | ---: |
| baseline | −10.962631 | 0 |
| partner_only | −10.938469 | 0.024162 |
| fully_pooled | −10.952982 | 0.009649 |
| hierarchical | −10.950886 | 0.011745 |

The independent-partner model scores highest in this single fold. This is not evidence that the main hypothesis has been established; neither is it a definitive rejection. Full LOO, sensitivity, recovery grids, source/content controls and residual checks remain necessary. The hierarchical training search selects the upper tau² grid endpoint (10), making a wider-grid check particularly relevant.

The notebook includes contribution accounting for real target `g12-m36` and saved comparison/trajectory plots. PC axes have no automatic psychological labels.

## Execution and synthetic checks

- [notebook_execution.json](notebook_execution.json): 13 actual Jupyter code cells executed, zero error outputs; notebook hash recorded.
- [technical_validation.json](technical_validation.json): 8 scientific contracts, latest-run code/output hashes and notebook verification.
- [synthetic-recovery.json](synthetic-recovery.json): one closed-loop synthetic recovery, using train games 1/2, test game 3, 4 coordinates and observed calibration anchors. Subsequent style values are generated, not human measurements. Known coefficients (0.30, 0.15, 0.25) are estimated as approximately (0.3043, 0.1446, 0.2613). This single setting does not establish general identifiability.

The full 12-fold workflow has not been executed as part of this workspace delivery. For architecture, parameter interpretation and modification instructions, see [design](../../docs/22-cognitive-model-experiment-design.zh.md) and [code guide](../../docs/23-cognitive-model-code-guide.zh.md).
