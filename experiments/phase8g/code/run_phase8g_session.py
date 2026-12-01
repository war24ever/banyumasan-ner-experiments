#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


CONDITIONS = ["gold_only", "primary_hard", "primary_masked_o", "gb_plst"]
SEEDS = [13, 21, 42, 87, 100]
RUN_PLAN = [(condition, seed) for seed in SEEDS for condition in CONDITIONS]
REQUIRED = [
    "RUN_COMPLETE.json",
    "metrics.json",
    "data_construction.json",
    "trainer_history.csv",
    "predictions_validation.jsonl",
    "confusion_matrix_counts.csv",
    "confusion_matrix_normalized.png",
    "roc_auc_token_level.json",
    "roc_auc_curves.png",
]


def valid_complete(run_dir: Path, condition: str, seed: int) -> bool:
    if any(not (run_dir / name).exists() for name in REQUIRED):
        return False
    try:
        marker = json.loads((run_dir / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return (
        marker.get("status") == "complete"
        and marker.get("model_key") == condition
        and int(marker.get("seed", -1)) == seed
        and metrics.get("model_key") == condition
        and int(metrics.get("seed", -1)) == seed
        and metrics.get("experiment") == "banyumasan_phase8g_multiseed_gbplst"
        and metrics.get("locked_test_used") is False
        and metrics.get("config", {}).get("training_mode") == condition
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--max-runs-this-session", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    code_root = project_root / "code"
    data_root = project_root / "data"
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    if args.max_runs_this_session < 1:
        raise ValueError("--max-runs-this-session minimal 1.")
    if (data_root / "test.conll").exists():
        raise RuntimeError("Paket Fase 8G tidak boleh memuat test.conll.")
    for required in [data_root / "gold_train.conll", data_root / "validation.conll", data_root / "primary_pseudo.jsonl"]:
        if not required.exists():
            raise FileNotFoundError(required)

    completed = [
        (condition, seed)
        for condition, seed in RUN_PLAN
        if valid_complete(results_root / f"{condition}_seed{seed}", condition, seed)
    ]
    pending = [(condition, seed) for condition, seed in RUN_PLAN if (condition, seed) not in completed]
    print(f"[STATUS] Lengkap: {len(completed)}/{len(RUN_PLAN)} run")
    if not pending:
        print("[STATUS] Semua run Fase 8G selesai. Jalankan agregasi.")
        return

    session_plan = pending[: args.max_runs_this_session]
    session_started = time.time()
    for position, (condition, seed) in enumerate(session_plan, start=1):
        global_position = RUN_PLAN.index((condition, seed)) + 1
        run_dir = results_root / f"{condition}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 96)
        print(
            f"[PHASE 8G] Sesi {position}/{len(session_plan)} | global {global_position}/20 | "
            f"{condition} seed={seed}"
        )
        print(f"[PLAN] Permanen sebelum run: {len(completed)}/20 | max_steps={args.max_steps}")
        print("=" * 96, flush=True)

        command = [
            sys.executable,
            str(code_root / "run_unified_multiseed.py"),
            "--model-key",
            condition,
            "--model-name",
            "FacebookAI/xlm-roberta-base",
            "--training-mode",
            condition,
            "--gold-train",
            str(data_root / "gold_train.conll"),
            "--validation",
            str(data_root / "validation.conll"),
            "--output-dir",
            str(run_dir),
            "--seed",
            str(seed),
            "--learning-rate",
            "2e-5",
            "--epochs",
            "30",
            "--patience",
            str(args.patience),
            "--batch-size",
            "8",
            "--gradient-accumulation",
            "2",
            "--max-length",
            "256",
            "--max-steps",
            str(args.max_steps),
            "--eval-steps",
            str(args.eval_steps),
            "--resume",
            "--run-position",
            str(position),
            "--total-runs",
            str(len(session_plan)),
            "--experiment-start-time",
            str(session_started),
        ]
        if condition != "gold_only":
            command.extend(["--pseudo-jsonl", str(data_root / "primary_pseudo.jsonl")])
        result = subprocess.run(command, cwd=str(code_root), check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Run {condition} seed={seed} gagal dengan exit code {result.returncode}. "
                "Checkpoint parsial dipertahankan untuk resume."
            )
        if not valid_complete(run_dir, condition, seed):
            raise RuntimeError(f"Keluaran {condition} seed={seed} belum lengkap atau tidak konsisten.")
        if not args.keep_checkpoints:
            checkpoint_dir = run_dir / "checkpoints"
            if checkpoint_dir.exists():
                shutil.rmtree(checkpoint_dir)
            (run_dir / "CHECKPOINTS_REMOVED_AFTER_COMPLETION.txt").write_text(
                "Checkpoint dihapus setelah hasil lengkap tervalidasi untuk menghemat Drive.\n",
                encoding="utf-8",
            )
        completed.append((condition, seed))
        print(f"[SAVED] {condition} seed={seed} permanen | total={len(completed)}/20")

    remaining = [(c, s) for c, s in RUN_PLAN if (c, s) not in completed]
    print(f"[SESSION COMPLETE] Sisa run: {len(remaining)}")
    if remaining:
        print(f"[NEXT] {remaining[0][0]} seed={remaining[0][1]}")


if __name__ == "__main__":
    main()
