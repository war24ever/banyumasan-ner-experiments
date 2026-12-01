# Dataset statement

## Dataset

The experiments use **NER Banyumasan Batch 01 GOLD v1.0**, annotated with `PER`, `LOC`, `ORG`, and `MISC` labels in BIO format.

The fixed document-grouped split contains:

| Split | Sentences | Tokens | Documents |
|---|---:|---:|---:|
| Train | 240 | 8,041 | 91 |
| Validation | 30 | 974 | 11 |
| Test | 30 | 1,082 | 12 |

There is no document-group overlap among splits. The test file was protected by the SHA-256 value recorded in `data/splits/LOCKED_TEST_SHA256.txt`. It was opened once for the frozen Phase 8H final evaluation; no later model selection or tuning is allowed from its results.

## Public annotation sample

The repository includes [`sample_data/banyumasan_ner_sample_100.conll`](sample_data/banyumasan_ner_sample_100.conll), an authorized excerpt of exactly 100 token rows from the gold training split. Sentence boundaries are preserved, and the excerpt contains examples of all four entity classes: `PER`, `LOC`, `ORG`, and `MISC`.

The sample documents the CoNLL/BIO structure and supports inspection of the annotation format. It is not an independent benchmark split or a replacement for the full dataset. It contains no validation or locked-test sentences.

## Why the full corpus files are not included

The corpus combines texts from several sources. Distribution rights and source-level permissions are still under review. Except for the authorized 100-token training excerpt above, this public repository provides code, configuration, aggregate results, split statistics, and hashes, but not raw sentences, token-level predictions, or full CoNLL splits.

The MIT License in this repository applies only to the source code and repository documentation. It does not grant rights to any corpus text.

## Expected private layout

Authorized researchers should place the files locally as follows:

```text
data/splits/train.conll
data/splits/validation.conll
data/splits/test.conll
```

These paths are ignored by Git to reduce the risk of accidental public exposure.

The semi-supervised experiments also require an authorized private pseudo-label file. It is intentionally excluded from this repository. Sentence-level test predictions and the Phase 9 linguistic-review workbook are private because they reproduce corpus text.

