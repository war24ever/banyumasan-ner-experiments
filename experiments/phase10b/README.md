# Phase 10B — GB-PLST Factorial Ablation

Phase 10B isolates two components of GB-PLST using a paired-seed 2×2 design:

1. masking pseudo-labelled `O` tokens;
2. oversampling the gold training data.

## Design

| Condition | Mask pseudo-O | Oversample gold |
|---|---:|---:|
| `primary_hard` | no | no |
| `primary_masked_o` | yes | no |
| `primary_balanced_hard` | no | yes |
| `gb_plst` | yes | yes |

The non-factorial `gold_only` condition is retained as a reference. All conditions use XLM-R base and seeds `13`, `21`, `42`, `87`, and `100`.

## Evaluation boundary

- Training uses the fixed gold training split and fixed pseudo-label selection.
- Model selection and analysis use the validation split only.
- The Phase 8H locked test is not loaded or used.
- The fixed settings are recorded in `EXPERIMENT_LOCK_10B.json`.

## Result summary

Mean validation micro-F1 is `0.7126` for hard pseudo-labeling, `0.7150` for masked-O, `0.7823` for balanced-hard, and `0.8258` for GB-PLST. Gold oversampling is the larger main effect, while masking contributes most strongly when gold oversampling is active.

Aggregate results are stored in [`../../results/phase10b/`](../../results/phase10b/).

## Running the experiment

Use the Colab notebook in `notebooks/` or run the scripts in `code/` with authorized local copies of the gold and pseudo-label data. No private data are included in this repository.
