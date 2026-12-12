# Phase 10C — Pseudo-Label Audit Round 2

Phase 10C measures the quality of the final class-adaptive pseudo-label policy using a frozen, class-stratified manual sample.

## Sample

- Population: 2,892 selected pseudo-label spans
- Frozen sample: 400 spans
- PER: 200 of 2,205
- LOC: 100 of 541
- ORG: 75 of 121
- MISC: all 25 spans
- Sampling seed: `20261204`

## Decisions

- `ACCEPT`: entity boundary and type are correct.
- `REJECT`: the span is not a named entity in context.
- `RELABEL`: an entity exists, but the boundary or type needs correction.

## Aggregate results

| Class | Sample | Strict precision | Span validity |
|---|---:|---:|---:|
| PER | 200 | 98.50% | 98.50% |
| LOC | 100 | 99.00% | 99.00% |
| ORG | 75 | 96.00% | 100.00% |
| MISC | 25 | 100.00% | 100.00% |
| Population-weighted | 400 | 98.50% | 98.67% |

All observed rejections and relabels occur in the lower two confidence strata. ORG has the lowest strict precision because three valid entities require type or boundary correction; its observed span validity remains 100%.

## Public data boundary

This directory contains only the sampling protocol, aggregate metrics, a machine-readable summary, and a figure. The adjudication workbook, reviewed span text, reviewer information, and row-level correction log are excluded.
