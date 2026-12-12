# Reproducibility notes

## Experimental design

- Models: mBERT, IndoBERT base phase 1, XLM-R base
- Seeds: 13, 21, 42, 87, 100
- Learning rate: 2e-5
- Maximum epochs: 30
- Early-stopping patience: 10
- Batch size: 8
- Gradient accumulation: 2
- Effective batch size: 16
- Maximum sequence length: 256
- Primary selection metric: validation strict entity-level micro-F1
- Deterministic mode: enabled
- Locked test used: false

The original runs used Python 3.13.16, PyTorch 2.14.1+cu130, and an NVIDIA Tesla T4. Package versions required by the Colab workflow are pinned in `requirements-colab.txt`.

## Evaluation

Strict entity-level evaluation requires the entity type and complete boundary to match. The repository reports:

1. entity-level precision, recall, and micro-F1;
2. macro-F1 over PER, LOC, ORG, and MISC;
3. per-class F1;
4. token accuracy as a secondary measure;
5. collapsed-BIO token confusion matrices and token-level one-vs-rest ROC-AUC as diagnostics only.

## Statistical comparison

Models are paired by seed. The aggregate script reports paired t-tests, exact Wilcoxon tests, and Cohen's dz. With only five paired seeds, non-parametric p-values have limited resolution. Report effect sizes, confidence intervals, and seed-level values alongside p-values.

## Locked test policy

Do not use the test split for threshold tuning, model selection, early stopping, pseudo-label selection, or error-driven method revision. Open it only after the method, ablations, and reporting plan have been frozen.

## Phase 10B factorial ablation

The Phase 10B configuration is frozen in `experiments/phase10b/EXPERIMENT_LOCK_10B.json`. It uses XLM-R base, five paired seeds, a maximum of 600 steps, evaluation every 100 steps, and early-stopping patience of 3. All Phase 10B comparisons use the validation split; the locked test is not used.

## Phase 10C pseudo-label audit

The Round-2 audit uses a sample fixed before review. Strict precision is `ACCEPT / reviewed`; span validity is `(ACCEPT + RELABEL) / reviewed`. Overall estimates are weighted by the final class population, and class-specific intervals use Wilson 95% intervals. Row-level annotations remain private.

