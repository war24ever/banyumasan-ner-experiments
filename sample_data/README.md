# Sample data

This directory contains two small examples:

- `banyumasan_ner_sample_100.conll`: an authorized 100-token excerpt from the gold training split. It preserves complete sentence boundaries and includes all four entity classes.
- `sample.conll`: a minimal synthetic example for parser and pipeline checks.

## CoNLL format

Each non-empty row contains a token and its BIO label, separated by a tab. A blank row marks a sentence boundary.

```text
Margono    B-PER
Soekarjo   I-PER
```

The label inventory is:

- `B-PER`, `I-PER`: person
- `B-LOC`, `I-LOC`: location
- `B-ORG`, `I-ORG`: organization
- `B-MISC`, `I-MISC`: other named entity
- `O`: outside a named entity

The 100-token excerpt is provided only to make the annotation structure and data format inspectable. It is not a replacement for the full dataset and should not be treated as an independent train, validation, or test split. No validation or locked-test sentence is included.

The repository's MIT License covers the software, not the corpus text. See [`../DATASET.md`](../DATASET.md) for the data statement.
