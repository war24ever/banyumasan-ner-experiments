#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel, wilcoxon


SEEDS = [13, 21, 42, 87, 100]
REFERENCE_CONDITIONS = ["gold_only", "primary_hard", "primary_masked_o", "gb_plst"]
NEW_CONDITION = "primary_balanced_hard"
FACTORIAL_CONDITIONS = [
    "primary_hard",
    "primary_masked_o",
    "primary_balanced_hard",
    "gb_plst",
]
LABELS = {
    "gold_only": "GOLD only",
    "primary_hard": "Mask-O: no; balance: no",
    "primary_masked_o": "Mask-O: yes; balance: no",
    "primary_balanced_hard": "Mask-O: no; balance: yes",
    "gb_plst": "Mask-O: yes; balance: yes (GB-PLST)",
}


def bootstrap_mean_ci(values, iterations=10000, seed=20261201):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def inferential_summary(name, values):
    values = np.asarray(values, dtype=float)
    t_result = ttest_rel(values, np.zeros_like(values))
    try:
        w_result = wilcoxon(values, alternative="two-sided", method="exact")
        w_stat, w_p = float(w_result.statistic), float(w_result.pvalue)
    except ValueError:
        w_stat, w_p = float("nan"), 1.0
    low, high = bootstrap_mean_ci(values)
    std = float(values.std(ddof=1))
    critical = float(t.ppf(0.975, df=len(values) - 1))
    mean = float(values.mean())
    half_width = critical * std / math.sqrt(len(values))
    return {
        "effect": name,
        "mean_delta_micro_f1": mean,
        "std": std,
        "t_ci95_low": mean - half_width,
        "t_ci95_high": mean + half_width,
        "bootstrap_ci95_low": low,
        "bootstrap_ci95_high": high,
        "paired_t_statistic": float(t_result.statistic),
        "paired_t_pvalue": float(t_result.pvalue),
        "wilcoxon_statistic": w_stat,
        "wilcoxon_pvalue": w_p,
        "cohen_dz": mean / std if std > 0 else float("nan"),
        "positive_seeds": int((values > 0).sum()),
        "zero_seeds": int((values == 0).sum()),
        "negative_seeds": int((values < 0).sum()),
    }


def load_run(path: Path, condition: str, seed: int, expected_experiment: str):
    metrics_path = path / "metrics.json"
    marker_path = path / "RUN_COMPLETE.json"
    if not (metrics_path.exists() and marker_path.exists()):
        raise FileNotFoundError(f"Run belum lengkap: {path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    result = json.loads(metrics_path.read_text(encoding="utf-8"))
    if marker.get("status") != "complete":
        raise RuntimeError(f"Marker tidak lengkap: {path}")
    if result.get("locked_test_used") is not False:
        raise RuntimeError(f"Locked-test audit gagal: {path}")
    if result.get("experiment") != expected_experiment:
        raise RuntimeError(f"Experiment ID tidak sesuai: {path}")
    if result.get("model_key") != condition or int(result.get("seed", -1)) != seed:
        raise RuntimeError(f"Condition/seed tidak sesuai: {path}")
    metrics = result["metrics"]
    return {
        "condition": condition,
        "label": LABELS[condition],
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
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-results", type=Path, required=True)
    parser.add_argument("--new-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for condition in REFERENCE_CONDITIONS:
        for seed in SEEDS:
            rows.append(
                load_run(
                    args.reference_results / f"{condition}_seed{seed}",
                    condition,
                    seed,
                    "banyumasan_phase8g_multiseed_gbplst",
                )
            )
    for seed in SEEDS:
        rows.append(
            load_run(
                args.new_results / f"{NEW_CONDITION}_seed{seed}",
                NEW_CONDITION,
                seed,
                "banyumasan_phase10b_gbplst_factorial_ablation",
            )
        )

    frame = pd.DataFrame(rows)
    condition_order = ["gold_only", *FACTORIAL_CONDITIONS]
    frame["condition_order"] = frame.condition.map({c: i for i, c in enumerate(condition_order)})
    frame = frame.sort_values(["condition_order", "seed"]).drop(columns="condition_order")
    frame.to_csv(args.output_dir / "phase10b_all_runs.csv", index=False)

    summary_rows = []
    critical = float(t.ppf(0.975, df=len(SEEDS) - 1))
    for condition in condition_order:
        group = frame[frame.condition == condition]
        record = {"condition": condition, "label": LABELS[condition], "n_seeds": len(group)}
        for metric in ["precision", "recall", "micro_f1", "macro_f1", "PER_f1", "LOC_f1", "ORG_f1", "MISC_f1", "token_accuracy"]:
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
    summary.to_csv(args.output_dir / "phase10b_summary_mean_ci95.csv", index=False)

    pivot = frame.pivot(index="seed", columns="condition", values="micro_f1").loc[SEEDS]
    y00 = pivot["primary_hard"].to_numpy(dtype=float)
    y10 = pivot["primary_masked_o"].to_numpy(dtype=float)
    y01 = pivot["primary_balanced_hard"].to_numpy(dtype=float)
    y11 = pivot["gb_plst"].to_numpy(dtype=float)
    effects = {
        "mask_pseudo_o_main_effect": ((y10 + y11) - (y00 + y01)) / 2,
        "gold_balancing_main_effect": ((y01 + y11) - (y00 + y10)) / 2,
        "mask_x_balance_interaction": (y11 - y10) - (y01 - y00),
        "gb_plst_minus_primary_hard": y11 - y00,
        "gb_plst_minus_gold_only": y11 - pivot["gold_only"].to_numpy(dtype=float),
    }
    effect_seed_rows = []
    effect_summary_rows = []
    for name, values in effects.items():
        effect_summary_rows.append(inferential_summary(name, values))
        for seed, value in zip(SEEDS, values):
            effect_seed_rows.append({"effect": name, "seed": seed, "delta_micro_f1": float(value)})
    pd.DataFrame(effect_seed_rows).to_csv(args.output_dir / "phase10b_factorial_effects_by_seed.csv", index=False)
    effect_summary = pd.DataFrame(effect_summary_rows)
    effect_summary.to_csv(args.output_dir / "phase10b_factorial_effects_summary.csv", index=False)

    means = [float(summary.loc[summary.condition == c, "micro_f1_mean"].iloc[0]) for c in condition_order]
    lows = [float(summary.loc[summary.condition == c, "micro_f1_ci95_low"].iloc[0]) for c in condition_order]
    highs = [float(summary.loc[summary.condition == c, "micro_f1_ci95_high"].iloc[0]) for c in condition_order]
    x = np.arange(len(condition_order))
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.bar(x, means, color=["#777777", "#9c755f", "#4e79a7", "#59a14f", "#e15759"])
    ax.errorbar(x, means, yerr=np.vstack([np.array(means) - np.array(lows), np.array(highs) - np.array(means)]), fmt="none", ecolor="black", capsize=5)
    ax.set(xticks=x, xticklabels=[LABELS[c] for c in condition_order], ylabel="Validation strict entity micro-F1", title="Phase 10B: complete 2x2 GB-PLST factorial ablation", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "phase10b_micro_f1_mean_ci95.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    effect_map = {row["effect"]: row for row in effect_summary_rows}
    final = {
        "phase": "10B",
        "status": "complete",
        "design": "2x2 paired-seed factorial ablation on validation only",
        "factors": {"mask_pseudo_o": [False, True], "balance_gold": [False, True]},
        "conditions": condition_order,
        "seeds": SEEDS,
        "new_runs": 5,
        "reference_runs": 20,
        "locked_test_used": False,
        "effects": effect_map,
        "warning": "Exploratory validation-stage ablation only. The Phase 8H locked test must not be reopened or used for tuning.",
    }
    (args.output_dir / "PHASE10B_SUMMARY.json").write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary[["condition", "micro_f1_mean", "micro_f1_std"]].to_string(index=False))
    print(effect_summary.to_string(index=False))
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
