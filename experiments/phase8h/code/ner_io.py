from __future__ import annotations

import json
from pathlib import Path

from seqeval.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score


LABEL_LIST = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]


def read_conll(path):
    sentences, tokens, tags = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if tokens:
                sentences.append({"tokens": tokens, "tags": tags})
                tokens, tags = [], []
            continue
        token, tag = line.split()
        tokens.append(token); tags.append(tag)
    if tokens:
        sentences.append({"tokens": tokens, "tags": tags})
    return sentences


def strict_metrics(y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    per_class = {k: v for k, v in report.items() if k in {"PER", "LOC", "ORG", "MISC"}}
    macro_f1 = sum(float(per_class.get(k, {}).get("f1-score", 0.0)) for k in ("PER", "LOC", "ORG", "MISC")) / 4
    result = {
        "entity_micro": {
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
        },
        "entity_macro_f1": macro_f1,
        "token_accuracy": accuracy_score(y_true, y_pred),
        "per_class": per_class,
    }
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, list):
            return [plain(v) for v in value]
        if hasattr(value, "item"):
            return value.item()
        return value
    return plain(result)


def save_predictions(path, dataset, predictions):
    with Path(path).open("w", encoding="utf-8") as fh:
        for i, (row, pred) in enumerate(zip(dataset, predictions)):
            fh.write(json.dumps({"sentence_index": i + 1, "tokens": row["tokens"], "gold": row["tags"], "prediction": pred}, ensure_ascii=False) + "\n")
