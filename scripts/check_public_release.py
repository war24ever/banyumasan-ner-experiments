from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATH_PATTERNS = [
    re.compile(r"(^|/)test\.conll$", re.I),
    re.compile(r"(^|/)(train|validation)\.conll$", re.I),
    re.compile(r"predictions.*\.jsonl$", re.I),
    re.compile(r"token_diagnostics.*\.csv$", re.I),
    re.compile(r"(adjudicated|completed|private|audit).*\.xlsx$", re.I),
    re.compile(r"phase10c_adjudication_log\.csv$", re.I),
]

def main() -> None:
    failures: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if relative == "sample_data/banyumasan_ner_sample_100.conll":
            continue
        if any(pattern.search(relative) for pattern in FORBIDDEN_PATH_PATTERNS):
            failures.append(f"forbidden path: {relative}")

    if failures:
        raise SystemExit("Public-release check failed:\n" + "\n".join(failures))
    print("Public-release check passed.")


if __name__ == "__main__":
    main()
