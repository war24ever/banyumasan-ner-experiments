#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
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
            gold_ids = [LABEL2ID[tag] for tag in row["tags"]]
            aligned, previous = [], None
            for word_id in word_ids:
                if word_id is None or word_id == previous:
                    aligned.append(-100)
                else:
                    aligned.append(gold_ids[word_id])
                previous = word_id
            encoded["labels"] = aligned
            self.items.append(dict(encoded))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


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


def save_token_diagnostics(output_dir, model_key, rows, gold_tags, predicted_tags, probabilities):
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
        f"{model_key}: token-level confusion matrix (counts)",
        normalized=False,
    )
    plot_confusion_matrix(
        output_dir / "confusion_matrix_normalized.png",
        matrix_normalized,
        TOKEN_CLASSES,
        f"{model_key}: token-level confusion matrix (row-normalized)",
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
        title=f"{model_key}: token-level One-vs-Rest ROC curves",
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "roc_auc_curves.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    with (output_dir / "token_diagnostics_validation.csv").open(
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
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-position", type=int, default=1)
    parser.add_argument("--total-runs", type=int, default=1)
    parser.add_argument("--experiment-start-time", type=float, default=0.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    train_rows = read_conll(args.train)
    validation_rows = read_conll(args.validation)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_dataset = NERDataset(train_rows, tokenizer, args.max_length)
    validation_dataset = NERDataset(validation_rows, tokenizer, args.max_length)

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_LIST),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
    )
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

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

    training_arguments = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_ratio=0.10,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        fp16=torch.cuda.is_available(),
        full_determinism=True,
        disable_tqdm=True,
        report_to="none",
    )
    trainer = Trainer(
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

    history = trainer.state.log_history
    (output_dir / "trainer_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_history_csv(output_dir / "trainer_history.csv", history)
    token_diagnostics = save_token_diagnostics(
        output_dir,
        args.model_key,
        validation_rows,
        validation_gold,
        validation_prediction,
        validation_probabilities,
    )

    prediction_counts = Counter(
        tag for sentence in validation_prediction for tag in sentence
    )
    evaluation_history = [row for row in history if "eval_f1" in row]
    best_history_row = max(evaluation_history, key=lambda row: row["eval_f1"])
    diagnostics = {
        "predicted_entity_mentions": count_entity_spans(validation_prediction),
        "gold_entity_mentions": count_entity_spans(validation_gold),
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
    }
    result = {
        "experiment": "banyumasan_transformer_multiseed_validation",
        "model_key": args.model_key,
        "model": args.model_name,
        "seed": args.seed,
        "split": "validation",
        "metrics": strict_metrics(validation_gold, validation_prediction),
        "diagnostics": diagnostics,
        "token_level_secondary_diagnostics": token_diagnostics,
        "seconds": elapsed_seconds,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "config": vars(args),
        "locked_test_used": False,
        "full_determinism": True,
    }
    save_predictions(
        output_dir / "predictions_validation.jsonl",
        validation_rows,
        validation_prediction,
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
