# Private split files

This directory intentionally excludes corpus text. Add authorized local copies of:

- `train.conll`
- `validation.conll`
- `test.conll`

The expected statistics and hashes are recorded in `split_summary.json`. Verify the test SHA-256 against `LOCKED_TEST_SHA256.txt` before running an experiment. Do not commit the CoNLL files to a public repository.

