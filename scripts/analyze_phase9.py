#!/usr/bin/env python3
"""Post-hoc entity-level error analysis for Banyumasan NER Phase 9.

This script is intentionally evaluation-only. It never trains a model and must
not be used to revise Phase 8H hyperparameters after the locked test was opened.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


LABELS = ("PER", "LOC", "ORG", "MISC")
CONDITIONS = ("gold_only", "gb_plst")
SEEDS = (13, 21, 42, 87, 100)


@dataclass(frozen=True)
class Entity:
    start: int
    end: int  # exclusive
    label: str


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_conll(path: Path) -> list[tuple[list[str], list[str]]]:
    sentences: list[tuple[list[str], list[str]]] = []
    tokens: list[str] = []
    tags: list[str] = []
    with path.open(encoding="utf-8-sig") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                if tokens:
                    sentences.append((tokens, tags))
                    tokens, tags = [], []
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            tokens.append(parts[0])
            tags.append(parts[-1])
    if tokens:
        sentences.append((tokens, tags))
    return sentences


def entities_from_bio(tags: list[str]) -> list[Entity]:
    entities: list[Entity] = []
    active_start: int | None = None
    active_label: str | None = None

    def close(at: int) -> None:
        nonlocal active_start, active_label
        if active_start is not None and active_label is not None:
            entities.append(Entity(active_start, at, active_label))
        active_start, active_label = None, None

    for index, tag in enumerate(tags + ["O"]):
        if tag == "O" or "-" not in tag:
            close(index)
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B" or active_start is None or active_label != label:
            close(index)
            active_start, active_label = index, label
        elif prefix != "I":
            close(index)
    return entities


def normalized_surface(tokens: list[str], entity: Entity) -> str:
    surface = " ".join(tokens[entity.start : entity.end]).casefold()
    return re.sub(r"\s+", " ", surface).strip()


def surface(tokens: list[str], entity: Entity) -> str:
    return " ".join(tokens[entity.start : entity.end])


def overlap(a: Entity, b: Entity) -> int:
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def classify_gold(gold: Entity, predicted: list[Entity]) -> tuple[str, Entity | None]:
    for pred in predicted:
        if pred == gold:
            return "correct", pred
    candidates = [pred for pred in predicted if overlap(gold, pred) > 0]
    if not candidates:
        return "missed", None
    candidates.sort(
        key=lambda pred: (
            overlap(gold, pred),
            pred.label == gold.label,
            pred.start == gold.start and pred.end == gold.end,
        ),
        reverse=True,
    )
    best = candidates[0]
    same_span = best.start == gold.start and best.end == gold.end
    same_label = best.label == gold.label
    if same_span and not same_label:
        return "type_error", best
    if same_label and not same_span:
        return "boundary_error", best
    return "type_and_boundary_error", best


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--gold-train", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_surface_any: set[str] = set()
    train_surface_type: set[tuple[str, str]] = set()
    for tokens, tags in read_conll(args.gold_train):
        for entity in entities_from_bio(tags):
            norm = normalized_surface(tokens, entity)
            train_surface_any.add(norm)
            train_surface_type.add((norm, entity.label))

    predictions: dict[tuple[str, int], dict[int, dict]] = {}
    reference: dict[int, dict] | None = None
    for condition in CONDITIONS:
        for seed in SEEDS:
            path = args.results_dir / f"{condition}_seed{seed}" / "predictions_test.jsonl"
            rows = read_jsonl(path)
            mapping = {int(row["sentence_index"]): row for row in rows}
            predictions[(condition, seed)] = mapping
            if reference is None:
                reference = mapping
            else:
                assert set(reference) == set(mapping), f"Sentence IDs differ: {path}"
                for sid, row in mapping.items():
                    assert row["tokens"] == reference[sid]["tokens"]
                    assert row["gold"] == reference[sid]["gold"]
    assert reference is not None

    gold_mentions: dict[str, dict] = {}
    for sid in sorted(reference):
        row = reference[sid]
        tokens = row["tokens"]
        gold_entities = entities_from_bio(row["gold"])
        for ordinal, entity in enumerate(gold_entities, 1):
            mention_id = f"S{sid:03d}-E{ordinal:02d}"
            norm = normalized_surface(tokens, entity)
            gold_mentions[mention_id] = {
                "mention_id": mention_id,
                "sentence_index": sid,
                "entity_ordinal": ordinal,
                "token_start": entity.start,
                "token_end_exclusive": entity.end,
                "gold_label": entity.label,
                "gold_surface": surface(tokens, entity),
                "normalized_surface": norm,
                "seen_surface_any_label": "yes" if norm in train_surface_any else "no",
                "seen_surface_same_label": "yes" if (norm, entity.label) in train_surface_type else "no",
                "sentence_text": " ".join(tokens),
            }

    events: list[dict] = []
    spurious_events: list[dict] = []
    mention_outcomes: dict[str, dict[tuple[str, int], dict]] = defaultdict(dict)

    for condition in CONDITIONS:
        for seed in SEEDS:
            mapping = predictions[(condition, seed)]
            for sid in sorted(mapping):
                row = mapping[sid]
                tokens = row["tokens"]
                gold_entities = entities_from_bio(row["gold"])
                pred_entities = entities_from_bio(row["prediction"])
                exact_gold = set(gold_entities)
                for ordinal, gold in enumerate(gold_entities, 1):
                    mention_id = f"S{sid:03d}-E{ordinal:02d}"
                    error_type, pred = classify_gold(gold, pred_entities)
                    pred_surface = surface(tokens, pred) if pred else ""
                    pred_label = pred.label if pred else ""
                    pred_span = f"{pred.start}:{pred.end}" if pred else ""
                    event = {
                        **gold_mentions[mention_id],
                        "condition": condition,
                        "seed": seed,
                        "error_type": error_type,
                        "predicted_surface": pred_surface,
                        "predicted_label": pred_label,
                        "predicted_span": pred_span,
                    }
                    events.append(event)
                    mention_outcomes[mention_id][(condition, seed)] = event

                for pred_ord, pred in enumerate(pred_entities, 1):
                    if pred in exact_gold:
                        continue
                    if any(overlap(pred, gold) > 0 for gold in gold_entities):
                        continue
                    spurious_events.append(
                        {
                            "spurious_id": f"S{sid:03d}-P{pred_ord:02d}",
                            "sentence_index": sid,
                            "condition": condition,
                            "seed": seed,
                            "predicted_surface": surface(tokens, pred),
                            "predicted_label": pred.label,
                            "predicted_span": f"{pred.start}:{pred.end}",
                            "sentence_text": " ".join(tokens),
                        }
                    )

    review_rows: list[dict] = []
    for mention_id, base in gold_mentions.items():
        outcomes = mention_outcomes[mention_id]
        gold_counts = Counter(outcomes[("gold_only", seed)]["error_type"] for seed in SEEDS)
        gb_counts = Counter(outcomes[("gb_plst", seed)]["error_type"] for seed in SEEDS)
        fixes = regressions = both_correct = both_wrong = 0
        seed_pairs = []
        for seed in SEEDS:
            g = outcomes[("gold_only", seed)]["error_type"]
            b = outcomes[("gb_plst", seed)]["error_type"]
            if g != "correct" and b == "correct":
                fixes += 1
                pair = "GB fix"
            elif g == "correct" and b != "correct":
                regressions += 1
                pair = "GB regression"
            elif g == "correct" and b == "correct":
                both_correct += 1
                pair = "both correct"
            else:
                both_wrong += 1
                pair = "both wrong"
            seed_pairs.append(f"{seed}:{pair}")
        gold_correct = gold_counts["correct"]
        gb_correct = gb_counts["correct"]
        priority = abs(gb_correct - gold_correct) * 10 + fixes + regressions
        if regressions > fixes:
            review_status = "regression priority"
        elif fixes > regressions:
            review_status = "improvement priority"
        elif gold_correct == 5 and gb_correct == 5:
            review_status = "stable correct"
        else:
            review_status = "stable difficult"
        gold_examples = sorted(
            {
                f"{outcomes[('gold_only', s)]['predicted_surface']} [{outcomes[('gold_only', s)]['predicted_label']}]"
                for s in SEEDS
                if outcomes[("gold_only", s)]["error_type"] != "correct"
                and outcomes[("gold_only", s)]["predicted_surface"]
            }
        )
        gb_examples = sorted(
            {
                f"{outcomes[('gb_plst', s)]['predicted_surface']} [{outcomes[('gb_plst', s)]['predicted_label']}]"
                for s in SEEDS
                if outcomes[("gb_plst", s)]["error_type"] != "correct"
                and outcomes[("gb_plst", s)]["predicted_surface"]
            }
        )
        review_rows.append(
            {
                **base,
                "gold_only_correct_seeds": gold_correct,
                "gb_plst_correct_seeds": gb_correct,
                "correct_seed_delta": gb_correct - gold_correct,
                "gb_fixes": fixes,
                "gb_regressions": regressions,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "gold_only_dominant_error": gold_counts.most_common(1)[0][0],
                "gb_plst_dominant_error": gb_counts.most_common(1)[0][0],
                "gold_only_error_examples": "; ".join(gold_examples),
                "gb_plst_error_examples": "; ".join(gb_examples),
                "seed_pair_outcomes": "; ".join(seed_pairs),
                "review_status": review_status,
                "review_priority_score": priority,
            }
        )

    status_order = {
        "regression priority": 0,
        "improvement priority": 1,
        "stable difficult": 2,
        "stable correct": 3,
    }
    review_rows.sort(
        key=lambda row: (
            status_order[row["review_status"]],
            -int(row["review_priority_score"]),
            LABELS.index(row["gold_label"]),
            int(row["sentence_index"]),
        )
    )

    summary_counter: Counter[tuple[str, str, str, str]] = Counter()
    for event in events:
        seen = "seen" if event["seen_surface_same_label"] == "yes" else "unseen"
        summary_counter[(event["condition"], event["gold_label"], seen, event["error_type"])] += 1
    for event in spurious_events:
        summary_counter[(event["condition"], event["predicted_label"], "not_applicable", "spurious")] += 1
    error_summary = [
        {
            "condition": key[0],
            "entity_label": key[1],
            "seen_status": key[2],
            "error_type": key[3],
            "event_count": count,
        }
        for key, count in sorted(summary_counter.items())
    ]

    pair_summary: Counter[tuple[str, str]] = Counter()
    for row in review_rows:
        pair_summary[(row["gold_label"], row["review_status"])] += 1
    mention_summary = [
        {"entity_label": label, "review_status": status, "mention_count": count}
        for (label, status), count in sorted(pair_summary.items())
    ]

    write_csv(args.output_dir / "mention_review.csv", review_rows)
    write_csv(args.output_dir / "entity_error_events.csv", events)
    write_csv(args.output_dir / "spurious_events.csv", spurious_events)
    write_csv(args.output_dir / "error_summary.csv", error_summary)
    write_csv(args.output_dir / "mention_summary.csv", mention_summary)

    metadata = {
        "phase": "9",
        "analysis_role": "post-hoc locked-test error analysis; no model selection or tuning",
        "conditions": list(CONDITIONS),
        "seeds": list(SEEDS),
        "gold_mentions": len(gold_mentions),
        "entity_error_events": len(events),
        "spurious_events": len(spurious_events),
        "training_entity_surfaces_any_label": len(train_surface_any),
        "training_entity_surfaces_type_specific": len(train_surface_type),
        "privacy": "mention_review.csv and event files contain locked-test text and are private",
    }
    (args.output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    workbook_payload = {
        "metadata": metadata,
        "mention_review": review_rows,
        "entity_error_events": events,
        "spurious_events": spurious_events,
        "error_summary": error_summary,
        "mention_summary": mention_summary,
    }
    (args.output_dir / "workbook_payload.json").write_text(
        json.dumps(workbook_payload, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
