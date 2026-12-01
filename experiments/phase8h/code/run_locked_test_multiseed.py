#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import auc, confusion_matrix, roc_curve
from torch.utils.data import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from ner_io import LABEL_LIST, read_conll, save_predictions, strict_metrics


LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
TOKEN_CLASSES = ["O", "PER", "LOC", "ORG", "MISC"]
TOKEN_CLASS2ID = {label: i for i, label in enumerate(TOKEN_CLASSES)}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_duration(seconds):
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class ResearchProgressCallback(TrainerCallback):
    """Print and persist progress, ETA, and validation performance."""

    def __init__(
        self,
        output_dir,
        model_key,
        seed,
        run_position,
        total_runs,
        experiment_start_time,
    ):
        self.output_dir = Path(output_dir)
        self.model_key = model_key
        self.seed = seed
        self.run_position = run_position
        self.total_runs = total_runs
        self.experiment_start_time = experiment_start_time
        self.train_session_start = None
        self.initial_step = 0
        self.next_progress_step = 0
        self.progress_path = self.output_dir / "progress_log.jsonl"

    def _record(self, event):
        event = {"timestamp_unix": time.time(), **event}
        with self.progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _progress_values(self, state):
        max_steps = max(1, int(state.max_steps))
        run_fraction = min(1.0, state.global_step / max_steps)
        elapsed = time.time() - self.train_session_start
        completed_this_session = max(0, state.global_step - self.initial_step)
        remaining_steps = max(0, max_steps - state.global_step)
        eta_run = (
            elapsed * remaining_steps / completed_this_session
            if completed_this_session > 0
            else None
        )
        session_fraction = min(
            1.0,
            ((self.run_position - 1) + run_fraction) / max(1, self.total_runs),
        )
        experiment_elapsed = time.time() - self.experiment_start_time
        eta_session = (
            experiment_elapsed * (1 - session_fraction) / session_fraction
            if session_fraction > 0
            else None
        )
        return run_fraction, session_fraction, elapsed, eta_run, eta_session

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_session_start = time.time()
        self.initial_step = int(state.global_step)
        interval = max(1, int(state.max_steps) // 20)
        self.next_progress_step = max(self.initial_step + 1, interval)
        print(
            f"[START] model={self.model_key} seed={self.seed} | "
            f"run {self.run_position}/{self.total_runs} | "
            f"step awal {state.global_step}/{state.max_steps}",
            flush=True,
        )
        self._record(
            {
                "event": "train_begin",
                "model": self.model_key,
                "seed": self.seed,
                "global_step": int(state.global_step),
                "max_steps": int(state.max_steps),
            }
        )

    def on_step_end(self, args, state, control, **kwargs):
        interval = max(1, int(state.max_steps) // 20)
        if state.global_step < self.next_progress_step and state.global_step < state.max_steps:
            return
        run_fraction, session_fraction, elapsed, eta_run, eta_session = self._progress_values(state)
        print(
            f"[PROGRESS] {self.model_key} seed={self.seed} | "
            f"run={run_fraction * 100:5.1f}% | "
            f"session={session_fraction * 100:5.1f}% | "
            f"step={state.global_step}/{state.max_steps} | "
            f"elapsed={format_duration(elapsed)} | "
            f"ETA-run={format_duration(eta_run)} | "
            f"ETA-session={format_duration(eta_session)}",
            flush=True,
        )
        self._record(
            {
                "event": "step_progress",
                "model": self.model_key,
                "seed": self.seed,
                "global_step": int(state.global_step),
                "max_steps": int(state.max_steps),
                "run_percent": run_fraction * 100,
                "session_percent": session_fraction * 100,
                "elapsed_seconds": elapsed,
                "eta_run_seconds": eta_run,
                "eta_session_seconds": eta_session,
            }
        )
        self.next_progress_step = state.global_step + interval

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = metrics or {}
        run_fraction, session_fraction, elapsed, eta_run, eta_session = self._progress_values(state)
        epoch = float(state.epoch or 0.0)
        print(
            f"[EPOCH] {self.model_key} seed={self.seed} | "
            f"epoch={epoch:05.1f}/{args.num_train_epochs:.0f} | "
            f"run={run_fraction * 100:5.1f}% | "
            f"loss={metrics.get('eval_loss', float('nan')):.4f} | "
            f"P={metrics.get('eval_precision', float('nan')):.4f} | "
            f"R={metrics.get('eval_recall', float('nan')):.4f} | "
            f"F1={metrics.get('eval_f1', float('nan')):.4f} | "
            f"token-acc={metrics.get('eval_token_accuracy', float('nan')):.4f} | "
            f"entities={metrics.get('eval_predicted_entity_mentions', float('nan')):.0f} | "
            f"ETA-run={format_duration(eta_run)} | "
            f"ETA-session={format_duration(eta_session)}",
            flush=True,
        )
        self._record(
            {
                "event": "epoch_evaluation",
                "model": self.model_key,
                "seed": self.seed,
                "epoch": epoch,
                "global_step": int(state.global_step),
                "run_percent": run_fraction * 100,
                "session_percent": session_fraction * 100,
                "elapsed_seconds": elapsed,
                "eta_run_seconds": eta_run,
                "eta_session_seconds": eta_session,
                **{key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
            }
        )


class NERDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.items = []
        self.truncated_words = 0
        self.masked_words = 0
        self.supervised_words = 0
        for row in rows:
            encoded = tokenizer(
                row["tokens"],
                truncation=True,
                max_length=max_length,
                is_split_into_words=True,
            )
            word_ids = encoded.word_ids()
            covered_words = {word_id for word_id in word_ids if word_id is not None}
            self.truncated_words += len(row["tokens"]) - len(covered_words)
            ignore_words = row.get("ignore_words", [False] * len(row["tokens"]))
            word_weights = row.get("loss_weights", [1.0] * len(row["tokens"]))
            if not (len(row["tokens"]) == len(row["tags"]) == len(ignore_words) == len(word_weights)):
                raise RuntimeError("Token, tag, mask, dan bobot loss tidak sejajar.")
            gold_ids = [LABEL2ID[tag] for tag in row["tags"]]
            aligned, aligned_weights, previous = [], [], None
            for word_id in word_ids:
                if word_id is None or word_id == previous:
                    aligned.append(-100)
                    aligned_weights.append(0.0)
                elif ignore_words[word_id]:
                    aligned.append(-100)
                    aligned_weights.append(0.0)
                    self.masked_words += 1
                else:
                    aligned.append(gold_ids[word_id])
                    aligned_weights.append(float(word_weights[word_id]))
                    self.supervised_words += 1
                previous = word_id
            encoded["labels"] = aligned
            encoded["loss_weights"] = aligned_weights
            self.items.append(dict(encoded))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class WeightedTokenCollator:
    """Pad the custom token weights together with standard token-classification fields."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.base = DataCollatorForTokenClassification(tokenizer=tokenizer)

    def __call__(self, features):
        features = [dict(item) for item in features]
        weights = [item.pop("loss_weights") for item in features]
        batch = self.base(features)
        target_length = int(batch["input_ids"].shape[1])
        padded = []
        for row in weights:
            padding = [0.0] * (target_length - len(row))
            padded.append(row + padding if self.tokenizer.padding_side == "right" else padding + row)
        batch["loss_weights"] = torch.tensor(padded, dtype=torch.float32)
        return batch


class WeightedTokenTrainer(Trainer):
    """Cross entropy normalized by the sum of explicit per-token weights."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss_weights = inputs.pop("loss_weights")
        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).reshape_as(labels)
        valid = labels.ne(-100)
        weights = loss_weights.to(per_token.device) * valid.to(per_token.dtype)
        denominator = weights.sum().clamp_min(1e-8)
        loss = (per_token * weights).sum() / denominator
        return (loss, outputs) if return_outputs else loss


def read_pseudo_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            tokens, tags = row["tokens"], row["tags"]
            if len(tokens) != len(tags):
                raise RuntimeError(f"Pseudo JSONL baris {line_number}: token/tag tidak sejajar.")
            confidences = [1.0] * len(tokens)
            entity_types = [None] * len(tokens)
            for span in row.get("selected_spans", []):
                start, end = int(span["start"]), int(span["end"])
                if not (0 <= start < end <= len(tokens)):
                    raise RuntimeError(f"Pseudo JSONL baris {line_number}: rentang span invalid.")
                for index in range(start, end):
                    confidences[index] = float(span["confidence"])
                    entity_types[index] = span["type"]
            rows.append(
                {
                    "tokens": tokens,
                    "tags": tags,
                    "source": "pseudo",
                    "token_confidences": confidences,
                    "token_entity_types": entity_types,
                    "sentence_index": row.get("sentence_index"),
                }
            )
    return rows


def prepare_training_rows(gold_path, pseudo_path, args):
    gold_rows = []
    for row in read_conll(gold_path):
        gold_rows.append(
            {
                **row,
                "source": "gold",
                "ignore_words": [False] * len(row["tokens"]),
                "loss_weights": [1.0] * len(row["tokens"]),
            }
        )
    if args.training_mode == "gold_only":
        pseudo_rows = []
    else:
        if not pseudo_path:
            raise ValueError(f"Mode {args.training_mode} memerlukan --pseudo-jsonl.")
        pseudo_rows = read_pseudo_jsonl(pseudo_path)
    span_counts = Counter()
    for row in pseudo_rows:
        for entity_type in row["token_entity_types"]:
            if entity_type is not None:
                span_counts[entity_type] += 1

    maximum = max(span_counts.values()) if span_counts else 1
    class_weights = {
        entity_type: min(args.class_weight_cap, math.sqrt(maximum / max(1, span_counts[entity_type])))
        for entity_type in ("PER", "LOC", "ORG", "MISC")
    }
    prepared_pseudo = []
    pseudo_masked_o = 0
    pseudo_supervised_entities = 0
    for row in pseudo_rows:
        ignore_words, weights = [], []
        for tag, confidence, entity_type in zip(
            row["tags"], row["token_confidences"], row["token_entity_types"]
        ):
            ignored = bool(args.mask_pseudo_o and tag == "O")
            ignore_words.append(ignored)
            if ignored:
                pseudo_masked_o += 1
                weights.append(0.0)
            elif tag == "O":
                weights.append(1.0)
            else:
                if entity_type is None:
                    raise RuntimeError("Tag entitas pseudo tidak memiliki selected_span/confidence.")
                pseudo_supervised_entities += 1
                weight = float(confidence) if args.confidence_weighting else 1.0
                if args.class_weighting:
                    weight *= class_weights[entity_type]
                weights.append(weight)
        prepared_pseudo.append({**row, "ignore_words": ignore_words, "loss_weights": weights})

    gold_repeat_factor = (
        max(1, math.ceil(len(prepared_pseudo) / len(gold_rows)))
        if args.balance_gold and prepared_pseudo
        else 1
    )
    training_rows = gold_rows * gold_repeat_factor + prepared_pseudo
    diagnostics = {
        "gold_sentences_unique": len(gold_rows),
        "gold_repeat_factor": gold_repeat_factor,
        "gold_sentences_effective": len(gold_rows) * gold_repeat_factor,
        "pseudo_sentences": len(prepared_pseudo),
        "training_sentences_effective": len(training_rows),
        "pseudo_masked_o_words": pseudo_masked_o,
        "pseudo_supervised_entity_words": pseudo_supervised_entities,
        "pseudo_entity_word_counts": dict(sorted(span_counts.items())),
        "derived_class_weights": class_weights if args.class_weighting else {k: 1.0 for k in class_weights},
        "confidence_weighting": bool(args.confidence_weighting),
        "class_weighting": bool(args.class_weighting),
        "mask_pseudo_o": bool(args.mask_pseudo_o),
        "balance_gold": bool(args.balance_gold),
        "training_mode": args.training_mode,
    }
    return training_rows, diagnostics


def collapse_bio(tag):
    return "O" if tag == "O" else tag.split("-", 1)[1]


def softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=-1, keepdims=True)


def collapse_probabilities(bio_probabilities):
    collapsed = np.zeros((bio_probabilities.shape[0], len(TOKEN_CLASSES)), dtype=float)
    collapsed[:, TOKEN_CLASS2ID["O"]] = bio_probabilities[:, LABEL2ID["O"]]
    for entity_type in ("PER", "LOC", "ORG", "MISC"):
        collapsed[:, TOKEN_CLASS2ID[entity_type]] = (
            bio_probabilities[:, LABEL2ID[f"B-{entity_type}"]]
            + bio_probabilities[:, LABEL2ID[f"I-{entity_type}"]]
        )
    return collapsed


def count_entity_spans(sequences):
    total = 0
    for tags in sequences:
        current = None
        for tag in tags + ["O"]:
            if tag == "O":
                current = None
                continue
            prefix, entity_type = tag.split("-", 1)
            if prefix == "B" or current != entity_type:
                total += 1
            current = entity_type
    return total


def write_history_csv(path, history):
    keys = sorted({key for row in history for key in row})
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


def save_matrix_csv(path, matrix, labels):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gold\\prediction", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row])


def plot_confusion_matrix(path, matrix, labels, title, normalized):
    figure, axis = plt.subplots(figsize=(8, 6.5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted token class",
        ylabel="Gold token class",
        title=title,
    )
    threshold = float(matrix.max()) / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            text = f"{value:.2f}" if normalized else str(int(value))
            axis.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=9,
            )
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_token_diagnostics(
    output_dir,
    model_key,
    split_name,
    rows,
    gold_tags,
    predicted_tags,
    probabilities,
):
    flat_gold = [collapse_bio(tag) for sentence in gold_tags for tag in sentence]
    flat_prediction = [collapse_bio(tag) for sentence in predicted_tags for tag in sentence]
    flat_probabilities = np.concatenate(probabilities, axis=0)
    if not (len(flat_gold) == len(flat_prediction) == len(flat_probabilities)):
        raise RuntimeError("Panjang label dan probabilitas token tidak konsisten.")

    label_ids = list(range(len(TOKEN_CLASSES)))
    gold_ids = [TOKEN_CLASS2ID[label] for label in flat_gold]
    predicted_ids = [TOKEN_CLASS2ID[label] for label in flat_prediction]
    matrix_counts = confusion_matrix(gold_ids, predicted_ids, labels=label_ids)
    row_sums = matrix_counts.sum(axis=1, keepdims=True)
    matrix_normalized = np.divide(
        matrix_counts,
        row_sums,
        out=np.zeros_like(matrix_counts, dtype=float),
        where=row_sums != 0,
    )
    save_matrix_csv(output_dir / "confusion_matrix_counts.csv", matrix_counts, TOKEN_CLASSES)
    save_matrix_csv(
        output_dir / "confusion_matrix_normalized.csv", matrix_normalized, TOKEN_CLASSES
    )
    plot_confusion_matrix(
        output_dir / "confusion_matrix_counts.png",
        matrix_counts,
        TOKEN_CLASSES,
        f"{model_key}: {split_name} token-level confusion matrix (counts)",
        normalized=False,
    )
    plot_confusion_matrix(
        output_dir / "confusion_matrix_normalized.png",
        matrix_normalized,
        TOKEN_CLASSES,
        f"{model_key}: {split_name} token-level confusion matrix (row-normalized)",
        normalized=True,
    )

    one_hot_gold = np.eye(len(TOKEN_CLASSES), dtype=int)[gold_ids]
    roc_rows = []
    auc_per_class = {}
    curves = {}
    for class_index, class_name in enumerate(TOKEN_CLASSES):
        false_positive_rate, true_positive_rate, thresholds = roc_curve(
            one_hot_gold[:, class_index], flat_probabilities[:, class_index]
        )
        class_auc = float(auc(false_positive_rate, true_positive_rate))
        auc_per_class[class_name] = class_auc
        curves[class_name] = (false_positive_rate, true_positive_rate)
        for fpr, tpr, threshold in zip(false_positive_rate, true_positive_rate, thresholds):
            roc_rows.append(
                {
                    "class": class_name,
                    "fpr": float(fpr),
                    "tpr": float(tpr),
                    "threshold": float(threshold),
                }
            )

    micro_fpr, micro_tpr, micro_thresholds = roc_curve(
        one_hot_gold.ravel(), flat_probabilities.ravel()
    )
    micro_auc = float(auc(micro_fpr, micro_tpr))
    for fpr, tpr, threshold in zip(micro_fpr, micro_tpr, micro_thresholds):
        roc_rows.append(
            {
                "class": "micro-average",
                "fpr": float(fpr),
                "tpr": float(tpr),
                "threshold": float(threshold),
            }
        )
    macro_auc_all = float(np.mean(list(auc_per_class.values())))
    macro_auc_entities = float(
        np.mean([auc_per_class[label] for label in ("PER", "LOC", "ORG", "MISC")])
    )
    roc_summary = {
        "scope": "token-level, collapsed BIO classes, one-vs-rest",
        "classes": TOKEN_CLASSES,
        "auc_per_class": auc_per_class,
        "micro_auc_all_classes": micro_auc,
        "macro_auc_all_classes": macro_auc_all,
        "macro_auc_entities_only": macro_auc_entities,
        "warning": (
            "ROC-AUC is a secondary token-level diagnostic. It does not measure "
            "exact entity boundaries and must not replace strict entity-level F1."
        ),
    }
    (output_dir / "roc_auc_token_level.json").write_text(
        json.dumps(roc_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "roc_curve_points.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["class", "fpr", "tpr", "threshold"])
        writer.writeheader()
        writer.writerows(roc_rows)

    figure, axis = plt.subplots(figsize=(8, 6.5))
    colors = {
        "O": "#444444",
        "PER": "#1f77b4",
        "LOC": "#2ca02c",
        "ORG": "#d62728",
        "MISC": "#9467bd",
    }
    for label in TOKEN_CLASSES:
        fpr, tpr = curves[label]
        axis.plot(fpr, tpr, lw=2, color=colors[label], label=f"{label} (AUC={auc_per_class[label]:.3f})")
    axis.plot(
        micro_fpr,
        micro_tpr,
        color="#ff7f0e",
        linestyle="--",
        lw=2,
        label=f"micro-average (AUC={micro_auc:.3f})",
    )
    axis.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1)
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"{model_key}: {split_name} token-level One-vs-Rest ROC curves",
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "roc_auc_curves.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    with (output_dir / f"token_diagnostics_{split_name}.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fieldnames = [
            "sentence_index",
            "token_index",
            "token",
            "gold_bio",
            "prediction_bio",
            "gold_class",
            "prediction_class",
            *[f"prob_{label}" for label in TOKEN_CLASSES],
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sentence_index, (row, gold_sentence, prediction_sentence, probability_sentence) in enumerate(
            zip(rows, gold_tags, predicted_tags, probabilities), start=1
        ):
            for token_index, (token, gold, prediction, probability) in enumerate(
                zip(row["tokens"], gold_sentence, prediction_sentence, probability_sentence), start=1
            ):
                record = {
                    "sentence_index": sentence_index,
                    "token_index": token_index,
                    "token": token,
                    "gold_bio": gold,
                    "prediction_bio": prediction,
                    "gold_class": collapse_bio(gold),
                    "prediction_class": collapse_bio(prediction),
                }
                record.update(
                    {f"prob_{label}": float(probability[TOKEN_CLASS2ID[label]]) for label in TOKEN_CLASSES}
                )
                writer.writerow(record)

    return {
        "confusion_matrix_labels": TOKEN_CLASSES,
        "confusion_matrix_counts": matrix_counts.tolist(),
        "confusion_matrix_normalized": matrix_normalized.tolist(),
        "roc_auc": roc_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--gold-train", required=True)
    parser.add_argument("--pseudo-jsonl")
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--training-mode",
        required=True,
        choices=["gold_only", "gb_plst"],
    )
    parser.add_argument("--class-weight-cap", type=float, default=3.0)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=600,
        help="Anggaran langkah optimisasi yang sama untuk semua kondisi; <=0 memakai epoch.",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=100,
        help="Interval evaluasi/checkpoint ketika --max-steps > 0.",
    )
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-position", type=int, default=1)
    parser.add_argument("--total-runs", type=int, default=1)
    parser.add_argument("--experiment-start-time", type=float, default=0.0)
    args = parser.parse_args()

    args.mask_pseudo_o = args.training_mode in {"primary_masked_o", "gb_plst"}
    args.balance_gold = args.training_mode == "gb_plst"
    args.confidence_weighting = False
    args.class_weighting = False

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    train_rows, data_diagnostics = prepare_training_rows(
        args.gold_train, args.pseudo_jsonl, args
    )
    (output_dir / "data_construction.json").write_text(
        json.dumps(data_diagnostics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    validation_rows = read_conll(args.validation)
    validation_rows = [
        {
            **row,
            "source": "validation",
            "ignore_words": [False] * len(row["tokens"]),
            "loss_weights": [1.0] * len(row["tokens"]),
        }
        for row in validation_rows
    ]
    test_rows = read_conll(args.test)
    test_rows = [
        {
            **row,
            "source": "test",
            "ignore_words": [False] * len(row["tokens"]),
            "loss_weights": [1.0] * len(row["tokens"]),
        }
        for row in test_rows
    ]
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_dataset = NERDataset(train_rows, tokenizer, args.max_length)
    validation_dataset = NERDataset(validation_rows, tokenizer, args.max_length)
    test_dataset = NERDataset(test_rows, tokenizer, args.max_length)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_LIST),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
    )
    collator = WeightedTokenCollator(tokenizer=tokenizer)

    def unpack(eval_prediction, include_probabilities=False):
        logits, labels = eval_prediction
        prediction_ids = np.argmax(logits, axis=-1)
        bio_probabilities = softmax(logits)
        predicted_tags, gold_tags, word_probabilities = [], [], []
        for predicted_row, gold_row, probability_row in zip(
            prediction_ids, labels, bio_probabilities
        ):
            predicted_sentence, gold_sentence, probability_sentence = [], [], []
            for predicted_id, gold_id, probability in zip(
                predicted_row, gold_row, probability_row
            ):
                if gold_id != -100:
                    predicted_sentence.append(ID2LABEL[int(predicted_id)])
                    gold_sentence.append(ID2LABEL[int(gold_id)])
                    if include_probabilities:
                        probability_sentence.append(collapse_probabilities(probability[None, :])[0])
            predicted_tags.append(predicted_sentence)
            gold_tags.append(gold_sentence)
            if include_probabilities:
                word_probabilities.append(np.asarray(probability_sentence))
        return gold_tags, predicted_tags, word_probabilities

    def compute_metrics(eval_prediction):
        gold_tags, predicted_tags, _ = unpack(eval_prediction)
        metrics = strict_metrics(gold_tags, predicted_tags)
        return {
            "precision": metrics["entity_micro"]["precision"],
            "recall": metrics["entity_micro"]["recall"],
            "f1": metrics["entity_micro"]["f1"],
            "token_accuracy": metrics["token_accuracy"],
            "predicted_entity_mentions": count_entity_spans(predicted_tags),
        }

    step_controlled = args.max_steps > 0
    if step_controlled and args.eval_steps <= 0:
        raise ValueError("--eval-steps harus lebih besar dari nol.")

    training_arguments = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if step_controlled else -1,
        weight_decay=0.01,
        warmup_ratio=0.10,
        eval_strategy="steps" if step_controlled else "epoch",
        save_strategy="steps" if step_controlled else "epoch",
        logging_strategy="steps" if step_controlled else "epoch",
        eval_steps=args.eval_steps if step_controlled else None,
        save_steps=args.eval_steps if step_controlled else 500,
        logging_steps=max(10, args.eval_steps // 5) if step_controlled else 500,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        fp16=torch.cuda.is_available(),
        full_determinism=True,
        remove_unused_columns=False,
        disable_tqdm=True,
        report_to="none",
    )
    trainer = WeightedTokenTrainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=args.patience),
            ResearchProgressCallback(
                output_dir=output_dir,
                model_key=args.model_key,
                seed=args.seed,
                run_position=args.run_position,
                total_runs=args.total_runs,
                experiment_start_time=(
                    args.experiment_start_time
                    if args.experiment_start_time > 0
                    else time.time()
                ),
            ),
        ],
    )

    started = time.time()
    last_checkpoint = get_last_checkpoint(str(output_dir / "checkpoints")) if args.resume else None
    if last_checkpoint:
        print(f"[RESUME] Melanjutkan dari {last_checkpoint}", flush=True)
    trainer.train(resume_from_checkpoint=last_checkpoint)
    elapsed_seconds = time.time() - started
    # Checkpoint selection is finished before the locked test is evaluated.
    # The test predictions below must never be used for tuning or model selection.
    validation_output = trainer.predict(validation_dataset)
    validation_gold, validation_prediction, validation_probabilities = unpack(
        (validation_output.predictions, validation_output.label_ids),
        include_probabilities=True,
    )
    for row, prediction, probabilities in zip(
        validation_rows, validation_prediction, validation_probabilities
    ):
        if not (len(row["tokens"]) == len(prediction) == len(probabilities)):
            raise RuntimeError("Panjang token, prediksi, dan probabilitas tidak sama.")

    test_output = trainer.predict(test_dataset)
    test_gold, test_prediction, test_probabilities = unpack(
        (test_output.predictions, test_output.label_ids),
        include_probabilities=True,
    )
    for row, prediction, probabilities in zip(
        test_rows, test_prediction, test_probabilities
    ):
        if not (len(row["tokens"]) == len(prediction) == len(probabilities)):
            raise RuntimeError("Panjang token, prediksi test, dan probabilitas tidak sama.")

    history = trainer.state.log_history
    (output_dir / "trainer_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_history_csv(output_dir / "trainer_history.csv", history)
    token_diagnostics = save_token_diagnostics(
        output_dir,
        args.model_key,
        "test",
        test_rows,
        test_gold,
        test_prediction,
        test_probabilities,
    )

    prediction_counts = Counter(
        tag for sentence in test_prediction for tag in sentence
    )
    evaluation_history = [row for row in history if "eval_f1" in row]
    best_history_row = max(evaluation_history, key=lambda row: row["eval_f1"])
    diagnostics = {
        "predicted_entity_mentions": count_entity_spans(test_prediction),
        "gold_entity_mentions": count_entity_spans(test_gold),
        "prediction_label_counts": {
            label: int(prediction_counts.get(label, 0)) for label in LABEL_LIST
        },
        "epochs_completed": float(trainer.state.epoch or 0.0),
        "global_step": int(trainer.state.global_step),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "best_epoch": float(best_history_row["epoch"]),
        "best_step": int(best_history_row["step"]),
        "train_truncated_words": train_dataset.truncated_words,
        "validation_truncated_words": validation_dataset.truncated_words,
        "test_truncated_words": test_dataset.truncated_words,
        "train_masked_words": train_dataset.masked_words,
        "train_supervised_words": train_dataset.supervised_words,
    }
    result = {
        "experiment": "banyumasan_phase8h_final_locked_test",
        "model_key": args.model_key,
        "model": args.model_name,
        "seed": args.seed,
        "split": "test",
        "metrics": strict_metrics(test_gold, test_prediction),
        "validation_selection_metrics": strict_metrics(
            validation_gold, validation_prediction
        ),
        "diagnostics": diagnostics,
        "token_level_secondary_diagnostics": token_diagnostics,
        "seconds": elapsed_seconds,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "config": vars(args),
        "locked_test_used": True,
        "test_role": "final_evaluation_only",
        "selection_split": "validation",
        "full_determinism": True,
        "compute_controlled": step_controlled,
        "data_diagnostics": data_diagnostics,
        "input_sha256": {
            "gold_train.conll": sha256_file(args.gold_train),
            "validation.conll": sha256_file(args.validation),
            "test.conll": sha256_file(args.test),
            "primary_pseudo.jsonl": (
                sha256_file(args.pseudo_jsonl) if args.pseudo_jsonl else None
            ),
        },
    }
    save_predictions(
        output_dir / "predictions_validation.jsonl",
        validation_rows,
        validation_prediction,
    )
    save_predictions(
        output_dir / "predictions_test.jsonl",
        test_rows,
        test_prediction,
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.save_model:
        trainer.save_model(output_dir / "best_model")
        tokenizer.save_pretrained(output_dir / "best_model")
    (output_dir / "RUN_COMPLETE.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "model_key": args.model_key,
                "seed": args.seed,
                "completed_at_unix": time.time(),
                "best_metric": trainer.state.best_metric,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[COMPLETE] {args.model_key} seed={args.seed} | "
        f"best_epoch={diagnostics['best_epoch']:.0f} | "
        f"best_F1={diagnostics['best_metric']:.4f} | "
        f"duration={format_duration(elapsed_seconds)}",
        flush=True,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
