# Paper draft

Updated 2026-11-27 · ACM `sigconf` format (same class as the [proposal](../proposal/proposal.tex)) · methods complete, results TBD

Single file: `main.tex`, with `references.bib`. Six pages including references.

| Section | Content |
| --- | --- |
| 1 Introduction | Three cognitive questions (generalization, evidence weighting, production); why Diplomacy; using the model to explain rather than forecast |
| 2 Data | Corpus, reconstructing each player's exposure, observations and recorded variables, content masking |
| 3 Measuring Style | 18 interpretable features with their own denominators, standardization and observation noise, three validation checks |
| 4 A Hierarchical Learner | Hierarchical Bayesian learner, one parameter *c* for partner-specific / partial / full pooling, production with ρ and the echo term η, estimation |
| 5 Explaining Cognition with the Model | Questions → parameters, three behavioral signatures, comparison with an ideal learner, checks before interpretation, outcome table |
| 6–7 Results, Discussion | TBD placeholders (orange), limitations |
| Appendix A | Derivations |

## Build

```sh
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

TeX Live 2026 is at `C:\texlive\2026\bin\windows`. The current version compiles without errors or overfull boxes. BibTeX warns that `Wegmann_2021` has no page numbers; the new reference entries should be checked against their publisher pages before submission.

## Two changes relative to the [earlier model design](https://github.com/HanesSue/beyond-the-dyad/blob/6869146555366cf85a82d99383518a163aa1eefb/project/docs/02-method.zh.md)

1. **Pooling is a single parameter *c*** (Section 4.3). Each partner's total prior variance *V* is fixed, and *c* is the prior correlation between expectations about two partners (*c* = 0 partner-specific, *c* = 1 full pooling). This changes the partner-specific and full-pooling rows of the toy example in its Section 5.
2. **Echo term η** (Section 4.4), which separates direct-reply responses from learned expectations.
