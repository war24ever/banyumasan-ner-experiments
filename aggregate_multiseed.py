#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel, wilcoxon


MODEL_ORDER = ["mbert", "indobert", "xlmr_base"]
MODEL_LABELS = {"mbert": "mBERT", "indobert": "IndoBERT", "xlmr_base": "XLM-R"}
TOKEN_CLASSES = ["O", "PER", "LOC", "ORG", "MISC"]


def plot_matrix(path, matrix, title):
    figure, axis = plt.subplots(figsize=(8, 6.5))
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(TOKEN_CLASSES)),
        yticks=np.arange(len(TOKEN_CLASSES)),
        xticklabels=TOKEN_CLASSES,
        yticklabels=TOKEN_CLASSES,
        xlabel="Predicted token class",
        ylabel="Gold token class",
        title=title,
    )
    for row in range(len(TOKEN_CLASSES)):
        for column in range(len(TOKEN_CLASSES)):
            value = matrix[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--expected-runs", type=int, default=15)
    args = parser.parse_args()
    output_dir = args.results_dir / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, epoch_rows = [], []
    for metrics_path in sorted(args.results_dir.glob("*_seed*/metrics.json")):
        run_dir = metrics_path.parent
        if not (run_dir / "RUN_COMPLETE.json").exists():
            continue
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics = result["metrics"]
        diagnostics = result["diagnostics"]
        roc = result["token_level_secondary_diagnostics"]["roc_auc"]
        row = {
            "model": result["model_key"],
            "seed": int(result["seed"]),
            "precision": metrics["entity_micro"]["precision"],
            "recall": metrics["entity_micro"]["recall"],
            "micro_f1": metrics["entity_micro"]["f1"],
            "macro_f1": metrics["entity_macro_f1"],
            "token_accuracy": metrics["token_accuracy"],
            "PER_f1": metrics["per_class"]["PER"]["f1-score"],
            "LOC_f1": metrics["per_class"]["LOC"]["f1-score"],
            "ORG_f1": metrics["per_class"]["ORG"]["f1-score"],
            "MISC_f1": metrics["per_class"]["MISC"]["f1-score"],
            "roc_auc_micro": roc["micro_auc_all_classes"],
            "roc_auc_macro_all": roc["macro_auc_all_classes"],
            "roc_auc_macro_entities": roc["macro_auc_entities_only"],
            "best_epoch": diagnostics["best_epoch"],
            "epochs_completed": diagnostics["epochs_completed"],
            "seconds": result["seconds"],
            "train_truncated_words": diagnostics["train_truncated_words"],
            "validation_truncated_words": diagnostics["validation_truncated_words"],
        }
        rows.append(row)
        progress_path = run_dir / "progress_log.jsonl"
        if progress_path.exists():
            for line in progress_path.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event.get("event") == "epoch_evaluation":
                    epoch_rows.append(event)

    frame = pd.DataFrame(rows)
    if len(frame) != args.expected_runs:
        raise RuntimeError(
            f"Run lengkap ditemukan {len(frame)}, seharusnya {args.expected_runs}. "
            "Lanjutkan training/resume sebelum agregasi final."
        )
    frame["model"] = pd.Categorical(frame["model"], MODEL_ORDER, ordered=True)
    frame = frame.sort_values(["model", "seed"])
    frame.to_csv(output_dir / "multiseed_runs.csv", index=False)
    if epoch_rows:
        pd.DataFrame(epoch_rows).to_csv(output_dir / "epoch_progress_all.csv", index=False)

    metric_columns = [
        "precision",
        "recall",
        "micro_f1",
        "macro_f1",
        "token_accuracy",
        "PER_f1",
        "LOC_f1",
        "ORG_f1",
        "MISC_f1",
        "roc_auc_micro",
        "roc_auc_macro_all",
        "roc_auc_macro_entities",
        "best_epoch",
        "seconds",
    ]
    summary_rows = []
    for model in MODEL_ORDER:
        group = frame[frame["model"] == model]
        record = {"model": model, "n_seeds": len(group)}
        critical = float(t.ppf(0.975, df=len(group) - 1))
        for metric in metric_columns:
            values = group[metric].astype(float).to_numpy()
            mean = float(values.mean())
            std = float(values.std(ddof=1))
            half_width = critical * std / math.sqrt(len(values))
            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = std
            record[f"{metric}_ci95_low"] = mean - half_width
            record[f"{metric}_ci95_high"] = mean + half_width
        summary_rows.append(record)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "multiseed_summary.csv", index=False)

    pivot = frame.pivot(index="seed", columns="model", values="micro_f1")
    comparison_rows = []
    for model_a, model_b in itertools.combinations(MODEL_ORDER, 2):
        values_a = pivot[model_a].astype(float).to_numpy()
        values_b = pivot[model_b].astype(float).to_numpy()
        differences = values_a - values_b
        t_result = ttest_rel(values_a, values_b)
        try:
            w_result = wilcoxon(values_a, values_b, alternative="two-sided", method="auto")
            wilcoxon_stat, wilcoxon_p = float(w_result.statistic), float(w_result.pvalue)
        except ValueError:
            wilcoxon_stat, wilcoxon_p = float("nan"), float("nan")
        difference_std = float(differences.std(ddof=1))
        comparison_rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "mean_difference_micro_f1": float(differences.mean()),
                "paired_t_statistic": float(t_result.statistic),
                "paired_t_pvalue": float(t_result.pvalue),
                "wilcoxon_statistic": wilcoxon_stat,
                "wilcoxon_pvalue": wilcoxon_p,
                "cohen_dz": (
                    float(differences.mean() / difference_std)
                    if difference_std > 0
                    else float("nan")
                ),
            }
        )
    pd.DataFrame(comparison_rows).to_csv(output_dir / "paired_model_tests.csv", index=False)

    for model in MODEL_ORDER:
        counts = np.zeros((len(TOKEN_CLASSES), len(TOKEN_CLASSES)), dtype=int)
        for seed in sorted(frame[frame["model"] == model]["seed"].astype(int)):
            matrix_path = args.results_dir / f"{model}_seed{seed}" / "confusion_matrix_counts.csv"
            counts += pd.read_csv(matrix_path, index_col=0).to_numpy(dtype=int)
        row_sums = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(
            counts,
            row_sums,
            out=np.zeros_like(counts, dtype=float),
            where=row_sums != 0,
        )
        pd.DataFrame(counts, index=TOKEN_CLASSES, columns=TOKEN_CLASSES).to_csv(
            output_dir / f"{model}_pooled_confusion_counts.csv"
        )
        pd.DataFrame(normalized, index=TOKEN_CLASSES, columns=TOKEN_CLASSES).to_csv(
            output_dir / f"{model}_pooled_confusion_normalized.csv"
        )
        plot_matrix(
            output_dir / f"{model}_pooled_confusion_normalized.png",
            normalized,
            f"{MODEL_LABELS[model]}: pooled token confusion over five seeds",
        )

    figure, axis = plt.subplots(figsize=(8, 5.5))
    for model in MODEL_ORDER:
        group = frame[frame["model"] == model].sort_values("seed")
        axis.plot(group["seed"].astype(int), group["micro_f1"], marker="o", label=MODEL_LABELS[model])
    axis.set(xlabel="Seed", ylabel="Validation strict entity micro-F1", title="Micro-F1 across five seeds")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "micro_f1_by_seed.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(MODEL_ORDER))
    means = [summary.loc[summary.model == model, "micro_f1_mean"].iloc[0] for model in MODEL_ORDER]
    lows = [summary.loc[summary.model == model, "micro_f1_ci95_low"].iloc[0] for model in MODEL_ORDER]
    highs = [summary.loc[summary.model == model, "micro_f1_ci95_high"].iloc[0] for model in MODEL_ORDER]
    errors = np.array([np.array(means) - np.array(lows), np.array(highs) - np.array(means)])
    axis.bar(x, means, color=["#1f77b4", "#2ca02c", "#9467bd"], alpha=0.85)
    axis.errorbar(x, means, yerr=errors, fmt="none", ecolor="black", capsize=5)
    axis.set(
        xticks=x,
        xticklabels=[MODEL_LABELS[model] for model in MODEL_ORDER],
        ylabel="Validation strict entity micro-F1",
        title="Mean micro-F1 with 95% t confidence interval",
        ylim=(0, 1),
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "micro_f1_mean_ci95.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    print(frame.to_string(index=False))
    print("\nMULTI-SEED SUMMARY\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
