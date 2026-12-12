# BanyuNER - Banyumasan Named Entity Recognition Experiments

Reproducible baseline experiments for named entity recognition (NER) in **Bahasa Banyumasan**, using four entity classes: `PER`, `LOC`, `ORG`, and `MISC` with the BIO tagging scheme.

This repository contains experiment code, Google Colab notebooks, fixed configuration, aggregated validation results, and reproducibility metadata. The corpus text is not included because distribution rights for every source are still being reviewed.

## Current status

- Dataset stage: Batch 01 GOLD v1.0
- Split strategy: document-grouped 80/10/10
- Training: 240 sentences, 8,041 tokens
- Validation: 30 sentences, 974 tokens
- Test: 30 sentences, 1,082 tokens; opened once in Phase 8H for final evaluation
- Models: mBERT, IndoBERT, and XLM-R base
- Seeds: 13, 21, 42, 87, and 100
- Primary metric: strict entity-level micro-F1
- Final method: Gold-Balanced Partial-Label Self-Training (GB-PLST)
- Phase 10B: validation-only factorial ablation completed
- Phase 10C: 400-span stratified pseudo-label audit completed

## Validation results

Mean ± standard deviation over five seeds:

| Model | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| mBERT | 0.7356 | 0.8176 | 0.7743 ± 0.0186 | 0.7248 |
| IndoBERT | 0.7931 | 0.7187 | 0.7535 ± 0.0122 | 0.7317 |
| **XLM-R** | **0.8184** | **0.8220** | **0.8199 ± 0.0258** | **0.7782** |

These are **validation results**, not final test results. ROC-AUC and collapsed-BIO confusion matrices are secondary token-level diagnostics and do not replace strict entity-level F1.

![Mean micro-F1 with confidence intervals](results/baseline_multiseed/figures/micro_f1_mean_ci95.png)

## Final locked-test result

Phase 8G selected GB-PLST on validation data. Phase 8H then compared the frozen GB-PLST method with gold-only training on the locked test using five paired seeds.

| Condition | Precision | Recall | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|
| Gold-only | 0.6139 | 0.6923 | 0.6504 | 0.5557 |
| GB-PLST | 0.6245 | 0.7060 | **0.6626** | **0.5768** |

The mean micro-F1 difference is +0.0122 with three wins and two losses. With only five paired seeds, the difference is not statistically conclusive (paired t-test `p=0.3713`; bootstrap 95% CI `[-0.0088, 0.0333]`). GB-PLST improves LOC, ORG, and MISC but reduces PER F1. See [`analysis/phase9/`](analysis/phase9/) for the post-hoc error analysis and [`results/phase8h/`](results/phase8h/) for aggregate final results.

## Factorial ablation

Phase 10B evaluated pseudo-`O` masking and gold-data oversampling as a paired-seed 2×2 design on the validation split. The locked test was not used.

| Condition | Mask pseudo-O | Gold oversampling | Mean micro-F1 |
|---|---:|---:|---:|
| Gold-only | n.a. | n.a. | 0.8234 |
| Hard pseudo-label | no | no | 0.7126 |
| Masked-O | yes | no | 0.7150 |
| Balanced-hard | no | yes | 0.7823 |
| **GB-PLST** | **yes** | **yes** | **0.8258** |

Gold oversampling contributes a mean `+0.0902` micro-F1, pseudo-`O` masking contributes `+0.0229`, and their interaction contributes `+0.0411`. GB-PLST recovers the degradation caused by unmodified hard pseudo-labeling (`+0.1131`), while its difference from gold-only is small and inconclusive (`+0.0024`, paired t-test `p=0.8733`). See [`experiments/phase10b/`](experiments/phase10b/) and [`results/phase10b/`](results/phase10b/).

![Phase 10B factorial interaction](results/phase10b/figures/Phase10B_Factorial_Interaction_300dpi.png)

## Pseudo-label quality audit

Phase 10C evaluated a frozen, class-stratified sample of 400 spans from the 2,892-span final pseudo-label population.

| Measure | Estimate | 95% interval |
|---|---:|---:|
| Unweighted strict precision | 98.25% | 96.43%–99.15% |
| Unweighted span validity | 99.00% | 97.46%–99.61% |
| Population-weighted strict precision | 98.50% | 97.22%–99.78% |
| Population-weighted span validity | 98.67% | 97.40%–99.94% |

The audit found 393 accepted spans, four rejected spans, and three spans requiring type or boundary correction. These estimates describe the sampled pseudo-label policy; they do not turn every unreviewed pseudo-label into a gold annotation. See [`analysis/phase10c/`](analysis/phase10c/).

![Phase 10C pseudo-label quality by class](analysis/phase10c/figures/Phase10C_PseudoLabel_Quality_by_Class_300dpi.png)

## Repository structure

```text
.
├── aggregate_multiseed.py
├── run_transformer_multiseed.py
├── ner_io.py
├── configs/
├── data/splits/                 # metadata only; corpus files are private
├── experiments/phase8g/         # validation-stage semi-supervised experiment
├── experiments/phase8h/         # frozen final locked-test evaluation
├── experiments/phase10b/        # validation-only factorial ablation
├── analysis/phase9/             # public aggregate error analysis
├── analysis/phase10c/           # public aggregate pseudo-label audit
├── metadata/
├── notebooks/
├── results/                      # aggregate CSV, JSON, and figures
├── sample_data/                 # synthetic example and 100-token gold sample
└── tests/
```

## Run in Google Colab

The recommended notebook is:

`notebooks/NER_Banyumasan_07_OneRun_Persistent_Drive_Colab.ipynb`

It executes exactly one pending model–seed run per training-cell execution and saves completed results to Google Drive. This supports interruption and continuation across Colab sessions.

Before running:

1. Put the authorized private files at `data/splits/train.conll`, `validation.conll`, and `test.conll` in a private working copy or ZIP.
2. Verify the locked test SHA-256 against `data/splits/LOCKED_TEST_SHA256.txt`.
3. Do not commit the CoNLL files to a public repository.
4. Use a GPU runtime and run notebook cells sequentially.

## Run one experiment from the command line

```bash
python -m pip install -r requirements-colab.txt

python run_transformer_multiseed.py \
  --model-key xlmr_base \
  --model-name FacebookAI/xlm-roberta-base \
  --train data/splits/train.conll \
  --validation data/splits/validation.conll \
  --output-dir results/private_runs/xlmr_base_seed13 \
  --seed 13 \
  --learning-rate 2e-5 \
  --epochs 30 \
  --patience 10 \
  --batch-size 8 \
  --gradient-accumulation 2 \
  --max-length 256
```

Aggregate 15 completed runs:

```bash
python aggregate_multiseed.py \
  --results-dir results/private_runs \
  --expected-runs 15
```

## Reproducibility

The fixed experiment configuration is stored in `configs/multiseed_validation.yaml`. Dataset statistics and cryptographic hashes are stored in `data/splits/split_summary.json` and `metadata/experiment_manifest.json` without releasing corpus text.

The Phase 8H method lock is stored in `experiments/phase8h/FINAL_METHOD_LOCK.json`. The test hash is `f48cd94be42cf465934e197906ecc1a7bd0cc2b54f09f0e6b6638944c1aba344`. No model selection or tuning is permitted after Phase 8H.

Phase 10B and Phase 10C are validation and data-quality analyses. They do not reopen the locked test or alter the Phase 8H final comparison.

## Data access and copyright

For transparency, [`sample_data/banyumasan_ner_sample_100.conll`](sample_data/banyumasan_ner_sample_100.conll) provides an authorized 100-token excerpt from the gold training split. It preserves complete sentences and includes `PER`, `LOC`, `ORG`, and `MISC` examples. No validation or locked-test sentence is included.

The code is distributed under the MIT License. The code license **does not cover the corpus**, including the sample excerpt. Full corpus files remain excluded until source-level copyright and redistribution permissions are resolved. See [DATASET.md](DATASET.md).

