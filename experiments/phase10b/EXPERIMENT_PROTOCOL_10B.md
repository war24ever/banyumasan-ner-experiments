# Experiment Protocol 10B

## Research question

What are the separate and interacting contributions of pseudo-`O` masking and gold-data balancing to GB-PLST performance on Banyumasan NER validation data?

## Prespecified hypotheses

- H1: masking pseudo-labelled `O` tokens improves validation strict entity-level micro-F1.
- H2: balancing gold data improves validation strict entity-level micro-F1.
- H3: masking and balancing interact, so their joint effect is not necessarily additive.

## Fixed configuration

- Encoder: `FacebookAI/xlm-roberta-base`
- Seeds: `13, 21, 42, 87, 100`
- Learning rate: `2e-5`
- Effective batch size: `16`
- Maximum sequence length: `256`
- Maximum optimisation steps: `600`
- Evaluation interval: `100` steps
- Early-stopping patience: `3`
- Primary metric: strict entity-level micro-F1 on validation
- Secondary metrics: macro-F1, per-class F1, precision, recall, token accuracy, confusion matrix, token-level ROC-AUC diagnostic

## New computation

Only `primary_balanced_hard` is newly trained: pseudo-`O` remains supervised, while gold sentences are repeated using the same balancing rule frozen in Phase 8G. Five paired-seed runs complete the 2×2 design.

## Statistical analysis

For each seed, compute:

- masking main effect;
- balancing main effect;
- mask × balance interaction;
- GB-PLST minus unmodified hard pseudo-labelling;
- GB-PLST minus gold-only.

Report mean paired difference, t-based and bootstrap 95% intervals, paired t-test, exact Wilcoxon test, Cohen's dz, and win/tie/loss counts. With only five seeds, inference is descriptive and uncertainty must remain explicit.

## Test policy

This is a post-final exploratory validation experiment. It must not alter the frozen Phase 8H result. The old locked test may not be reopened, and no Phase 10B configuration may be described as final test performance without a new untouched test set or another prespecified evaluation design.
