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


CONDITIONS = ["gold_only", "primary_hard", "primary_masked_o", "gb_plst"]
SEEDS = [13, 21, 42, 87, 100]
LABELS = {
    "gold_only": "GOLD only",
    "primary_hard": "Hard pseudo",
    "primary_masked_o": "Pseudo-O masking",
    "gb_plst": "GB-PLST",
}
TOKEN_CLASSES = ["O", "PER", "LOC", "ORG", "MISC"]


def holm_adjust(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    count = len(pvalues)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * float(pvalues[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted


def bootstrap_mean_ci(values, iterations=10000, seed=20261125):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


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
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.5 else "black")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.results_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, progress_rows = [], []
    missing = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            run_dir = args.results_root / f"{condition}_seed{seed}"
            metrics_path = run_dir / "metrics.json"
            marker_path = run_dir / "RUN_COMPLETE.json"
            if not (metrics_path.exists() and marker_path.exists()):
                missing.append(f"{condition}_seed{seed}")
                continue
            result = json.loads(metrics_path.read_text(encoding="utf-8"))
            if result.get("locked_test_used") is not False:
                raise RuntimeError(f"Locked-test audit gagal pada {condition} seed={seed}.")
            metrics = result["metrics"]
            diagnostics = result["diagnostics"]
            roc = result["token_level_secondary_diagnostics"]["roc_auc"]
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "precision": metrics["entity_micro"]["precision"],
                    "recall": metrics["entity_micro"]["recall"],
                    "micro_f1": metrics["entity_micro"]["f1"],
                    "macro_f1": metrics["entity_macro_f1"],
                    "PER_f1": metrics["per_class"]["PER"]["f1-score"],
                    "LOC_f1": metrics["per_class"]["LOC"]["f1-score"],
                    "ORG_f1": metrics["per_class"]["ORG"]["f1-score"],
                    "MISC_f1": metrics["per_class"]["MISC"]["f1-score"],
                    "token_accuracy": metrics["token_accuracy"],
                    "predicted_entities": diagnostics["predicted_entity_mentions"],
                    "gold_entities": diagnostics["gold_entity_mentions"],
                    "best_step": diagnostics["best_step"],
                    "epochs_completed": diagnostics["epochs_completed"],
                    "seconds": result["seconds"],
                    "roc_auc_macro_entities": roc["macro_auc_entities_only"],
                }
            )
            progress_path = run_dir / "progress_log.jsonl"
            if progress_path.exists():
                for line in progress_path.read_text(encoding="utf-8").splitlines():
                    event = json.loads(line)
                    if event.get("event") == "epoch_evaluation":
                        progress_rows.append({"condition": condition, "seed": seed, **event})
    if missing:
        raise RuntimeError(f"Run belum lengkap ({len(missing)}): {missing}")

    frame = pd.DataFrame(rows)
    order = {name: index for index, name in enumerate(CONDITIONS)}
    frame["order"] = frame.condition.map(order)
    frame = frame.sort_values(["order", "seed"]).drop(columns="order")
    frame.to_csv(output_dir / "phase8g_all_runs.csv", index=False)
    if progress_rows:
        pd.DataFrame(progress_rows).to_csv(output_dir / "phase8g_evaluation_history.csv", index=False)

    metric_columns = [
        "precision", "recall", "micro_f1", "macro_f1", "PER_f1", "LOC_f1",
        "ORG_f1", "MISC_f1", "token_accuracy", "predicted_entities",
        "best_step", "seconds", "roc_auc_macro_entities",
    ]
    summary_rows = []
    critical = float(t.ppf(0.975, df=len(SEEDS) - 1))
    for condition in CONDITIONS:
        group = frame[frame.condition == condition]
        record = {"condition": condition, "label": LABELS[condition], "n_seeds": len(group)}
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
    summary.to_csv(output_dir / "phase8g_summary_mean_ci95.csv", index=False)

    pivot = frame.pivot(index="seed", columns="condition", values="micro_f1").loc[SEEDS]
    comparison_rows = []
    for baseline, candidate in itertools.combinations(CONDITIONS, 2):
        base = pivot[baseline].astype(float).to_numpy()
        cand = pivot[candidate].astype(float).to_numpy()
        delta = cand - base
        t_result = ttest_rel(cand, base)
        try:
            w_result = wilcoxon(cand, base, alternative="two-sided", method="exact")
            w_stat, w_p = float(w_result.statistic), float(w_result.pvalue)
        except ValueError:
            w_stat, w_p = float("nan"), 1.0
        delta_std = float(delta.std(ddof=1))
        boot_low, boot_high = bootstrap_mean_ci(delta)
        comparison_rows.append(
            {
                "baseline": baseline,
                "candidate": candidate,
                "mean_delta_micro_f1": float(delta.mean()),
                "bootstrap_ci95_low": boot_low,
                "bootstrap_ci95_high": boot_high,
                "paired_t_statistic": float(t_result.statistic),
                "paired_t_pvalue": float(t_result.pvalue),
                "wilcoxon_statistic": w_stat,
                "wilcoxon_pvalue": w_p,
                "cohen_dz": float(delta.mean() / delta_std) if delta_std > 0 else float("nan"),
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "losses": int((delta < 0).sum()),
            }
        )
    comparisons = pd.DataFrame(comparison_rows)
    comparisons["paired_t_pvalue_holm"] = holm_adjust(comparisons.paired_t_pvalue.to_numpy())
    comparisons["wilcoxon_pvalue_holm"] = holm_adjust(comparisons.wilcoxon_pvalue.to_numpy())
    comparisons.to_csv(output_dir / "phase8g_paired_tests.csv", index=False)

    for condition in CONDITIONS:
        counts = np.zeros((len(TOKEN_CLASSES), len(TOKEN_CLASSES)), dtype=int)
        for seed in SEEDS:
            path = args.results_root / f"{condition}_seed{seed}" / "confusion_matrix_counts.csv"
            counts += pd.read_csv(path, index_col=0).to_numpy(dtype=int)
        row_sums = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(counts, row_sums, out=np.zeros_like(counts, dtype=float), where=row_sums != 0)
        pd.DataFrame(counts, index=TOKEN_CLASSES, columns=TOKEN_CLASSES).to_csv(output_dir / f"{condition}_pooled_confusion_counts.csv")
        pd.DataFrame(normalized, index=TOKEN_CLASSES, columns=TOKEN_CLASSES).to_csv(output_dir / f"{condition}_pooled_confusion_normalized.csv")
        plot_matrix(output_dir / f"{condition}_pooled_confusion_normalized.png", normalized, f"{LABELS[condition]}: pooled confusion over five seeds")

    colors = {"gold_only": "#6c757d", "primary_hard": "#9c755f", "primary_masked_o": "#4e79a7", "gb_plst": "#e15759"}
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for condition in CONDITIONS:
        group = frame[frame.condition == condition].sort_values("seed")
        ax.plot(group.seed, group.micro_f1, marker="o", linewidth=2, color=colors[condition], label=LABELS[condition])
    ax.set(xlabel="Seed", ylabel="Validation strict entity micro-F1", title="Phase 8G micro-F1 across paired seeds", ylim=(0, 1))
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(output_dir / "phase8g_micro_f1_by_seed.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    x = np.arange(len(CONDITIONS))
    means = np.array([summary.loc[summary.condition == c, "micro_f1_mean"].iloc[0] for c in CONDITIONS])
    lows = np.array([summary.loc[summary.condition == c, "micro_f1_ci95_low"].iloc[0] for c in CONDITIONS])
    highs = np.array([summary.loc[summary.condition == c, "micro_f1_ci95_high"].iloc[0] for c in CONDITIONS])
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.bar(x, means, color=[colors[c] for c in CONDITIONS])
    ax.errorbar(x, means, yerr=np.vstack([means - lows, highs - means]), fmt="none", ecolor="black", capsize=5)
    ax.set(xticks=x, xticklabels=[LABELS[c] for c in CONDITIONS], ylabel="Strict entity micro-F1", title="Mean micro-F1 with 95% t confidence intervals", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=15); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
    fig.savefig(output_dir / "phase8g_micro_f1_mean_ci95.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    class_metrics = ["PER_f1", "LOC_f1", "ORG_f1", "MISC_f1"]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    width = 0.19
    for index, metric in enumerate(class_metrics):
        values = [summary.loc[summary.condition == c, f"{metric}_mean"].iloc[0] for c in CONDITIONS]
        ax.bar(x + (index - 1.5) * width, values, width, label=metric.replace("_f1", ""))
    ax.set(xticks=x, xticklabels=[LABELS[c] for c in CONDITIONS], ylabel="Mean strict entity F1", title="Phase 8G mean per-class F1", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=15); ax.grid(axis="y", alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(output_dir / "phase8g_per_class_f1_mean.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    best = summary.loc[summary.micro_f1_mean.idxmax()]
    gb_vs_gold = comparisons[(comparisons.baseline == "gold_only") & (comparisons.candidate == "gb_plst")].iloc[0]
    final_summary = {
        "phase": "8G",
        "status": "complete",
        "runs": len(frame),
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "best_condition_by_mean_micro_f1": best.condition,
        "best_mean_micro_f1": float(best.micro_f1_mean),
        "gb_plst_vs_gold_mean_delta": float(gb_vs_gold.mean_delta_micro_f1),
        "gb_plst_vs_gold_wins_ties_losses": [int(gb_vs_gold.wins), int(gb_vs_gold.ties), int(gb_vs_gold.losses)],
        "gb_plst_vs_gold_paired_t_p_holm": float(gb_vs_gold.paired_t_pvalue_holm),
        "gb_plst_vs_gold_wilcoxon_p_holm": float(gb_vs_gold.wilcoxon_pvalue_holm),
        "locked_test_used": False,
        "warning": "Validation multi-seed results select the final method; locked test remains unopened.",
    }
    (output_dir / "PHASE8G_SUMMARY.json").write_text(json.dumps(final_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(comparisons.to_string(index=False))
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
