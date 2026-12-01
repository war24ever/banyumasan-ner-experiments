# Phase 9 — Post-hoc Error Analysis

## Status and analytical boundary

Phase 8H is the final locked-test evaluation. Phase 9 is strictly post-hoc and must not be used for model selection, hyperparameter tuning, run exclusion, or another test-guided experiment.

The analysis covers two XLM-R conditions (`gold_only` and `gb_plst`) evaluated on the same five seeds (13, 21, 42, 87, and 100). The locked test contains 30 sentences, 1,082 tokens, and 117 gold entity mentions. Its SHA-256 is `f48cd94be42cf465934e197906ecc1a7bd0cc2b54f09f0e6b6638944c1aba344`.

## Final performance

| Condition | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| Gold-only | 0.6139 | 0.6923 | 0.6504 | 0.5557 |
| GB-PLST | 0.6245 | 0.7060 | 0.6626 | 0.5768 |
| Difference | +0.0105 | +0.0137 | **+0.0122** | **+0.0211** |

GB-PLST improves mean test micro-F1 by 1.22 percentage points and macro-F1 by 2.11 points. It wins on three of five paired seeds. The micro-F1 difference is not statistically conclusive with only five seed pairs: paired t-test `p=0.3713`, Wilcoxon `p=0.4375`, exact sign-flip `p=0.4375`, bootstrap 95% CI `[-0.0088, 0.0333]`, and Cohen's paired `d_z=0.4499`.

## Per-class effect

| Entity | Gold-only F1 | GB-PLST F1 | Difference (pp) | Diagnostic note |
|---|---:|---:|---:|---|
| PER | 0.5462 | 0.4951 | -5.11 | Main regression; requires boundary/false-positive analysis |
| LOC | 0.8115 | 0.8339 | +2.24 | Strongest class remains stable and improves modestly |
| ORG | 0.5633 | 0.5933 | +3.00 | Useful improvement in a difficult class |
| MISC | 0.3019 | 0.3848 | +8.29 | Largest relative gain, but support is only 9 mentions |

The macro-F1 difference is driven by LOC, ORG, and especially MISC. PER is the only class with a lower mean F1 under GB-PLST.

## Entity-level error findings

Across 117 gold mentions × 5 paired seeds, there are 585 paired mention decisions:

- GB-PLST fixes 26 cases where gold-only was wrong.
- GB-PLST regresses on 18 cases where gold-only was correct.
- Both systems are correct in 387 cases.
- Both systems are wrong in 154 cases.

At mention level, 14 gold mentions are improvement priorities, 10 are regression priorities, 26 are stable difficult cases, and 67 are stable correct. Only 31 of 117 test mentions have a surface-form/type combination seen in the gold training set; 86 are unseen by this strict criterion. Exact mention recall across seeds is 0.9226 (gold-only) versus 0.9484 (GB-PLST) for seen mentions and 0.6093 versus 0.6186 for unseen mentions. This is a recall-oriented diagnostic, not a complete precision/F1 estimate.

### Error events by class across five seeds

| Condition | Class | Correct | Missed | Boundary | Type | Type + boundary |
|---|---|---:|---:|---:|---:|---:|
| Gold-only | PER | 82 | 25 | 35 | 5 | 3 |
| GB-PLST | PER | 79 | 25 | 41 | 5 | 0 |
| Gold-only | LOC | 242 | 4 | 20 | 4 | 5 |
| GB-PLST | LOC | 245 | 1 | 17 | 9 | 3 |
| Gold-only | ORG | 62 | 6 | 17 | 12 | 18 |
| GB-PLST | ORG | 67 | 8 | 13 | 13 | 14 |
| Gold-only | MISC | 19 | 11 | 4 | 0 | 11 |
| GB-PLST | MISC | 22 | 12 | 1 | 0 | 10 |

For PER, GB-PLST produces fewer exact mentions and more boundary errors. It also produces 47 non-overlapping spurious PER predictions across seeds, compared with 33 for gold-only. This explains why token-level evidence can look acceptable while strict entity-level PER F1 declines: exact entity boundaries and false positives matter.

For LOC, the candidate reduces missed and boundary-error events but increases exact-span type errors. ORG improves chiefly through more exact predictions and fewer boundary-related errors. MISC improves exact matches and reduces boundary-related errors, but its tiny support means the estimate is unstable.

## Repository data boundary

- `Phase9_Error_Analysis_Private.xlsx` contains locked-test text and is private.
- `mention_review.csv`, `entity_error_events.csv`, and `spurious_events.csv` are also private.
- The repository contains only aggregate tables, figures, code, hashes, protocols, and technical documentation.
- Raw corpus splits, pseudo-labeled text, sentence-level predictions, and token diagnostics must not be included in the public repository unless a separate dataset release and licensing review explicitly authorizes them.

