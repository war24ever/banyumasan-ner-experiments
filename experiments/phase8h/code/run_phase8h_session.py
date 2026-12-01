#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


CONDITIONS = ["gold_only", "gb_plst"]
SEEDS = [13, 21, 42, 87, 100]
RUN_PLAN = [(condition, seed) for seed in SEEDS for condition in CONDITIONS]
EXPECTED_HASHES = {
    "gold_train.conll": "2191d46f6a5565e7d6a34ae17d4d27cc5fcbaad7029db19bcc93f47842b4f004",
    "validation.conll": "a3e622b70d3d5ddc4eb6307e58e891db19e622de2fd8cdadb66687b753e97e01",
    "primary_pseudo.jsonl": "b2eda3ae17ae528bad006ce422bf7ba6ee3b552248822d437e5d0c84f87e06d9",
    "test.conll": "f48cd94be42cf465934e197906ecc1a7bd0cc2b54f09f0e6b6638944c1aba344",
}
REQUIRED = [
    "RUN_COMPLETE.json",
    "metrics.json",
    "data_construction.json",
    "trainer_history.csv",
    "predictions_validation.jsonl",
    "predictions_test.jsonl",
    "confusion_matrix_counts.csv",
    "confusion_matrix_normalized.csv",
    "confusion_matrix_normalized.png",
    "roc_auc_token_level.json",
    "roc_auc_curves.png",
    "token_diagnostics_test.csv",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_inputs(project_root: Path) -> None:
    data_root = project_root / "data"
    for name, expected in EXPECTED_HASHES.items():
        path = data_root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(
                f"Hash {name} berubah. Expected={expected}; observed={observed}. "
                "Gunakan kembali paket Fase 8H asli."
            )
    lock_path = project_root / "FINAL_METHOD_LOCK.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("frozen_conditions") != CONDITIONS or lock.get("paired_seeds") != SEEDS:
        raise RuntimeError("FINAL_METHOD_LOCK.json tidak sesuai dengan protokol Fase 8H.")
    if lock.get("input_sha256") != EXPECTED_HASHES:
        raise RuntimeError("Hash pada FINAL_METHOD_LOCK.json tidak konsisten.")


def valid_complete(run_dir: Path, condition: str, seed: int) -> bool:
    if any(not (run_dir / name).is_file() for name in REQUIRED):
        return False
    try:
        marker = json.loads((run_dir / "RUN_COMPLETE.json").read_text(encoding="utf-8"))
        result = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    config = result.get("config", {})
    hashes = result.get("input_sha256", {})
    expected_pseudo = EXPECTED_HASHES["primary_pseudo.jsonl"] if condition == "gb_plst" else None
    return (
        marker.get("status") == "complete"
        and marker.get("model_key") == condition
        and int(marker.get("seed", -1)) == seed
        and result.get("experiment") == "banyumasan_phase8h_final_locked_test"
        and result.get("model_key") == condition
        and int(result.get("seed", -1)) == seed
        and result.get("split") == "test"
        and result.get("locked_test_used") is True
        and result.get("test_role") == "final_evaluation_only"
        and config.get("training_mode") == condition
        and config.get("max_steps") == 600
        and config.get("eval_steps") == 100
        and hashes.get("gold_train.conll") == EXPECTED_HASHES["gold_train.conll"]
        and hashes.get("validation.conll") == EXPECTED_HASHES["validation.conll"]
        and hashes.get("test.conll") == EXPECTED_HASHES["test.conll"]
        and hashes.get("primary_pseudo.jsonl") == expected_pseudo
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--max-runs-this-session", type=int, default=1)
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()

    if args.max_runs_this_session < 1:
        raise ValueError("--max-runs-this-session minimal 1.")
    project_root = args.project_root.resolve()
    code_root = project_root / "code"
    data_root = project_root / "data"
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    verify_frozen_inputs(project_root)

    opening_record = results_root / "TEST_OPENING_RECORD.json"
    if not opening_record.exists():
        opening_record.write_text(
            json.dumps(
                {
                    "phase": "8H",
                    "opened_at_unix": time.time(),
                    "test_sha256": EXPECTED_HASHES["test.conll"],
                    "frozen_conditions": CONDITIONS,
                    "paired_seeds": SEEDS,
                    "policy": "No tuning, method selection, or run exclusion after this record.",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    completed = [
        (condition, seed)
        for condition, seed in RUN_PLAN
        if valid_complete(results_root / f"{condition}_seed{seed}", condition, seed)
    ]
    pending = [item for item in RUN_PLAN if item not in completed]
    print(f"[STATUS] Final locked-test lengkap: {len(completed)}/{len(RUN_PLAN)} run")
    if not pending:
        print("[STATUS] Semua run Fase 8H selesai. Jalankan agregasi final.")
        return

    session_plan = pending[: args.max_runs_this_session]
    session_started = time.time()
    for position, (condition, seed) in enumerate(session_plan, start=1):
        global_position = RUN_PLAN.index((condition, seed)) + 1
        run_dir = results_root / f"{condition}_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        print("=" * 96)
        print(
            f"[PHASE 8H] Sesi {position}/{len(session_plan)} | global {global_position}/10 | "
            f"{condition} seed={seed}"
        )
        print("[LOCKED TEST] Metode dan hyperparameter telah dibekukan; hasil test bukan untuk tuning.")
        print("=" * 96, flush=True)

        command = [
            sys.executable,
            str(code_root / "run_locked_test_multiseed.py"),
            "--model-key", condition,
            "--model-name", "FacebookAI/xlm-roberta-base",
            "--training-mode", condition,
            "--gold-train", str(data_root / "gold_train.conll"),
            "--validation", str(data_root / "validation.conll"),
            "--test", str(data_root / "test.conll"),
            "--output-dir", str(run_dir),
            "--seed", str(seed),
            "--learning-rate", "2e-5",
            "--epochs", "30",
            "--patience", "3",
            "--batch-size", "8",
            "--gradient-accumulation", "2",
            "--max-length", "256",
            "--max-steps", "600",
            "--eval-steps", "100",
            "--resume",
            "--run-position", str(position),
            "--total-runs", str(len(session_plan)),
            "--experiment-start-time", str(session_started),
        ]
        if condition == "gb_plst":
            command.extend(["--pseudo-jsonl", str(data_root / "primary_pseudo.jsonl")])
        result = subprocess.run(command, cwd=str(code_root), check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"Run {condition} seed={seed} gagal dengan exit code {result.returncode}. "
                "Checkpoint parsial dipertahankan untuk resume."
            )
        if not valid_complete(run_dir, condition, seed):
            raise RuntimeError(f"Keluaran {condition} seed={seed} tidak lengkap/konsisten.")
        if not args.keep_checkpoints:
            checkpoint_dir = run_dir / "checkpoints"
            if checkpoint_dir.exists():
                shutil.rmtree(checkpoint_dir)
            (run_dir / "CHECKPOINTS_REMOVED_AFTER_COMPLETION.txt").write_text(
                "Checkpoint dihapus setelah seluruh keluaran final tervalidasi.\n",
                encoding="utf-8",
            )
        completed.append((condition, seed))
        print(f"[SAVED] {condition} seed={seed} permanen | total={len(completed)}/10")

    remaining = [item for item in RUN_PLAN if item not in completed]
    print(f"[SESSION COMPLETE] Sisa run: {len(remaining)}")
    if remaining:
        print(f"[NEXT] {remaining[0][0]} seed={remaining[0][1]}")


if __name__ == "__main__":
    main()
