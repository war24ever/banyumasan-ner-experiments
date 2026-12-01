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


CONDITIONS = ["gold_only", "gb_plst"]
SEEDS = [13, 21, 42, 87, 100]
LABELS = {"gold_only": "GOLD only", "gb_plst": "GB-PLST"}
TOKEN_CLASSES = ["O", "PER", "LOC", "ORG", "MISC"]
TEST_SHA256 = "f48cd94be42cf465934e197906ecc1a7bd0cc2b54f09f0e6b6638944c1aba344"


def bootstrap_mean_ci(values, iterations=10000, seed=20261126):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def exact_sign_flip_pvalue(differences):
    differences = np.asarray(differences, dtype=float)
    observed = abs(float(differences.mean()))
    values = []
    for signs in itertools.product([-1.0, 1.0], repeat=len(differences)):
        values.append(abs(float(np.mean(differences * np.asarray(signs)))))
    return float(np.mean(np.asarray(values) >= observed - 1e-15))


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
    parser.add_argument("--results-root", type=Path, required=True)
    args = parser.parse_args()
    results_root = args.results_root.resolve()
    output_dir = results_root / "aggregate"
    output_dir.mkdir(parents=True, exist_ok=True)

    opening_record = results_root / "TEST_OPENING_RECORD.json"
    if not opening_record.exists():
        raise RuntimeError("TEST_OPENING_RECORD.json tidak ditemukan.")
    opening = json.loads(opening_record.read_text(encoding="utf-8"))
    if opening.get("test_sha256") != TEST_SHA256:
        raise RuntimeError("Catatan pembukaan locked test tidak konsisten.")

    rows, progress_rows, missing = [], [], []
    for condition in CONDITIONS:
        for seed in SEEDS:
            run_dir = results_root / f"{condition}_seed{seed}"
            metrics_path = run_dir / "metrics.json"
            marker_path = run_dir / "RUN_COMPLETE.json"
            if not (metrics_path.exists() and marker_path.exists()):
                missing.append(f"{condition}_seed{seed}")
                continue
            result = json.loads(metrics_path.read_text(encoding="utf-8"))
            if (
                result.get("experiment") != "banyumasan_phase8h_final_locked_test"
                or result.get("locked_test_used") is not True
                or result.get("split") != "test"
                or result.get("input_sha256", {}).get("test.conll") != TEST_SHA256
            ):
                raise RuntimeError(f"Audit locked-test gagal: {condition} seed={seed}.")
            test = result["metrics"]
            validation = result["validation_selection_metrics"]
            diagnostics = result["diagnostics"]
            roc = result["token_level_secondary_diagnostics"]["roc_auc"]
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "test_precision": test["entity_micro"]["precision"],
                    "test_recall": test["entity_micro"]["recall"],
                    "test_micro_f1": test["entity_micro"]["f1"],
                    "test_macro_f1": test["entity_macro_f1"],
                    "test_PER_f1": test["per_class"]["PER"]["f1-score"],
                    "test_LOC_f1": test["per_class"]["LOC"]["f1-score"],
                    "test_ORG_f1": test["per_class"]["ORG"]["f1-score"],
                    "test_MISC_f1": test["per_class"]["MISC"]["f1-score"],
                    "test_token_accuracy": test["token_accuracy"],
                    "validation_micro_f1": validation["entity_micro"]["f1"],
                    "validation_macro_f1": validation["entity_macro_f1"],
                    "predicted_entities": diagnostics["predicted_entity_mentions"],
                    "gold_entities": diagnostics["gold_entity_mentions"],
                    "best_step": diagnostics["best_step"],
                    "epochs_completed": diagnostics["epochs_completed"],
                    "seconds": result["seconds"],
                    "test_roc_auc_macro_entities": roc["macro_auc_entities_only"],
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
    frame.to_csv(output_dir / "phase8h_all_runs.csv", index=False)
    if progress_rows:
        pd.DataFrame(progress_rows).to_csv(
            output_dir / "phase8h_validation_history.csv", index=False
        )

    metric_columns = [
        "test_precision",
        "test_recall",
        "test_micro_f1",
        "test_macro_f1",
        "test_PER_f1",
        "test_LOC_f1",
        "test_ORG_f1",
        "test_MISC_f1",
        "test_token_accuracy",
        "validation_micro_f1",
        "validation_macro_f1",
        "predicted_entities",
        "best_step",
        "seconds",
        "test_roc_auc_macro_entities",
    ]
    critical = float(t.ppf(0.975, df=len(SEEDS) - 1))
    summary_rows = []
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
    summary.to_csv(output_dir / "phase8h_summary_mean_ci95.csv", index=False)

    pivot = frame.pivot(index="seed", columns="condition", values="test_micro_f1").loc[SEEDS]
    gold = pivot["gold_only"].astype(float).to_numpy()
    gb = pivot["gb_plst"].astype(float).to_numpy()
    delta = gb - gold
    t_result = ttest_rel(gb, gold)
    try:
        w_result = wilcoxon(gb, gold, alternative="two-sided", method="exact")
        w_stat, w_p = float(w_result.statistic), float(w_result.pvalue)
    except ValueError:
        w_stat, w_p = float("nan"), 1.0
    low, high = bootstrap_mean_ci(delta)
    delta_std = float(delta.std(ddof=1))
    comparison = pd.DataFrame(
        [
            {
                "baseline": "gold_only",
                "candidate": "gb_plst",
                "mean_delta_test_micro_f1": float(delta.mean()),
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
                "paired_t_statistic": float(t_result.statistic),
                "paired_t_pvalue": float(t_result.pvalue),
                "wilcoxon_statistic": w_stat,
                "wilcoxon_pvalue": w_p,
                "exact_sign_flip_pvalue": exact_sign_flip_pvalue(delta),
                "cohen_dz": float(delta.mean() / delta_std) if delta_std > 0 else float("nan"),
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "losses": int((delta < 0).sum()),
            }
        ]
    )
    comparison.to_csv(output_dir / "phase8h_paired_test.csv", index=False)

    paired = pivot.copy()
    paired["gb_plst_minus_gold_only"] = delta
    paired.reset_index().to_csv(output_dir / "phase8h_paired_seed_differences.csv", index=False)

    for condition in CONDITIONS:
        counts = np.zeros((len(TOKEN_CLASSES), len(TOKEN_CLASSES)), dtype=int)
        for seed in SEEDS:
            path = results_root / f"{condition}_seed{seed}" / "confusion_matrix_counts.csv"
            counts += pd.read_csv(path, index_col=0).to_numpy(dtype=int)
        row_sums = counts.sum(axis=1, keepdims=True)
        normalized = np.divide(
            counts,
            row_sums,
            out=np.zeros_like(counts, dtype=float),
            where=row_sums != 0,
        )
        pd.DataFrame(counts, index=TOKEN_CLASSES, columns=TOKEN_CLASSES).to_csv(
            output_dir / f"{condition}_test_pooled_confusion_counts.csv"
        )
        pd.DataFrame(normalized, index=TOKEN_CLASSES, columns=TOKEN_CLASSES).to_csv(
            output_dir / f"{condition}_test_pooled_confusion_normalized.csv"
        )
        plot_matrix(
            output_dir / f"{condition}_test_pooled_confusion_normalized.png",
            normalized,
            f"{LABELS[condition]}: final test pooled confusion over five seeds",
        )

    colors = {"gold_only": "#6c757d", "gb_plst": "#e15759"}
    figure, axis = plt.subplots(figsize=(8.5, 5.8))
    for condition in CONDITIONS:
        group = frame[frame.condition == condition].sort_values("seed")
        axis.plot(
            group.seed,
            group.test_micro_f1,
            marker="o",
            linewidth=2,
            color=colors[condition],
            label=LABELS[condition],
        )
    axis.set(
        xlabel="Seed",
        ylabel="Final test strict entity micro-F1",
        title="Phase 8H final locked-test micro-F1 across paired seeds",
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "phase8h_test_micro_f1_by_seed.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    x = np.arange(len(CONDITIONS))
    means = np.array(
        [summary.loc[summary.condition == c, "test_micro_f1_mean"].iloc[0] for c in CONDITIONS]
    )
    lows = np.array(
        [summary.loc[summary.condition == c, "test_micro_f1_ci95_low"].iloc[0] for c in CONDITIONS]
    )
    highs = np.array(
        [summary.loc[summary.condition == c, "test_micro_f1_ci95_high"].iloc[0] for c in CONDITIONS]
    )
    figure, axis = plt.subplots(figsize=(7.5, 5.8))
    axis.bar(x, means, color=[colors[c] for c in CONDITIONS])
    axis.errorbar(
        x,
        means,
        yerr=np.vstack([means - lows, highs - means]),
        fmt="none",
        ecolor="black",
        capsize=5,
    )
    axis.set(
        xticks=x,
        xticklabels=[LABELS[c] for c in CONDITIONS],
        ylabel="Final test strict entity micro-F1",
        title="Final test mean micro-F1 with 95% t confidence intervals",
        ylim=(0, 1),
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "phase8h_test_micro_f1_mean_ci95.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    comp = comparison.iloc[0]
    final_summary = {
        "phase": "8H",
        "status": "complete",
        "analysis_status": "final_locked_test_no_further_tuning",
        "runs": len(frame),
        "conditions": CONDITIONS,
        "seeds": SEEDS,
        "test_sha256": TEST_SHA256,
        "gold_only_test_micro_f1_mean": float(
            summary.loc[summary.condition == "gold_only", "test_micro_f1_mean"].iloc[0]
        ),
        "gb_plst_test_micro_f1_mean": float(
            summary.loc[summary.condition == "gb_plst", "test_micro_f1_mean"].iloc[0]
        ),
        "gb_plst_minus_gold_mean_delta": float(comp.mean_delta_test_micro_f1),
        "gb_plst_vs_gold_wins_ties_losses": [
            int(comp.wins),
            int(comp.ties),
            int(comp.losses),
        ],
        "paired_t_pvalue": float(comp.paired_t_pvalue),
        "wilcoxon_pvalue": float(comp.wilcoxon_pvalue),
        "exact_sign_flip_pvalue": float(comp.exact_sign_flip_pvalue),
        "cohen_dz": float(comp.cohen_dz),
        "bootstrap_delta_ci95": [float(comp.bootstrap_ci95_low), float(comp.bootstrap_ci95_high)],
        "warning": "These are final test results. No method selection, hyperparameter tuning, or run exclusion is permitted after this point.",
    }
    (output_dir / "PHASE8H_FINAL_SUMMARY.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(comparison.to_string(index=False))
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
