# Pseudo-Label Audit Round 2 Protocol

## Objective

Estimate class-specific precision directly on the final `primary_class_adaptive_audited` pseudo-label dataset.

## Frozen sample

- Selection seed: 20261204
- Total new spans: 400
- PER: 200
- LOC: 100
- ORG: 75
- MISC: 25 (complete census of the 25 primary MISC spans)
- Overlap with the previous 200-span audit: zero.

PER, LOC, and ORG use proportional confidence-quartile sampling within class. MISC uses all available primary-policy spans. The sample was drawn before any Round-2 manual decisions.

## Decision definitions

- `ACCEPT`: predicted span and entity type are both correct.
- `REJECT`: the span should not be a named entity in context.
- `RELABEL`: an entity exists, but its type or boundary must be corrected.

For `RELABEL`, enter the corrected type. Enter corrected span text when the boundary changes. Do not edit the frozen source columns.

## Reporting

Report strict label precision as `ACCEPT / reviewed`. Report span validity as `(ACCEPT + RELABEL) / reviewed`. Report class-specific Wilson 95% confidence intervals and a population-weighted overall estimate. Keep Round 1 and Round 2 results distinguishable because their sampling frames differ.
