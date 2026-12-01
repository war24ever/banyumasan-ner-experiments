# Results

`baseline_multiseed/` contains aggregate validation outputs from 15 completed runs. It excludes checkpoints, corpus text, per-sentence predictions, and token diagnostics.

`phase8g/` contains aggregate validation outputs for four semi-supervised conditions across five seeds. `phase8h/` contains the aggregate final locked-test comparison between gold-only and the frozen GB-PLST condition across five paired seeds.

The pooled confusion matrices reuse the same validation examples across five seeds. They describe recurring error patterns and must not be treated as independent observations for statistical inference.

The same caution applies to pooled Phase 8H test confusion matrices: they are diagnostic counts over repeated predictions of one fixed test set, not additional independent test samples.

