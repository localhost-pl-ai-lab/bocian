"""Eksport werdyktów bfcl-eval 2025.12.17. Jeden katalog PLPL na model.

python3 testy/bfcl/bfcl.py PLPL_bocian PLPL_bielik PLPL_qwen4 > bfcl.csv
Każdy katalog zawiera result i score dla jednego modelu. Plik score
zaczyna się od podsumowania, po którym występują błędne próby.
"""
import csv
import json
from pathlib import Path
import sys


def load(root, folder, category):
    path, = (root / folder).rglob(f"BFCL_v4_{category}_{folder}.json")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verdicts(root, category):
    results = load(root, "result", category)
    summary, *errors = load(root, "score", category)
    failed = {r["id"] for r in errors}
    by_id = {r["id"]: int(r["id"] not in failed) for r in results}
    if not (len(results) == len(by_id) == summary["total_count"]
            and failed <= by_id.keys() and sum(by_id.values()) == summary["correct_count"]):
        raise ValueError(f"Niespójne wyniki {root} {category}")
    return by_id


if __name__ == "__main__":
    bocian, bielik, qwen = map(Path, sys.argv[1:])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "kategoria", "Bocian S 1.0 NVFP4", "Bielik 11B v3.2 FP8", "Qwen4-35B-A3B NVFP4"])
    for category in ("simple_python", "multiple", "irrelevance", "multi_turn_base"):
        models = [verdicts(root, category) for root in (bocian, bielik, qwen)]
        if any(m.keys() != models[0].keys() for m in models[1:]):
            raise ValueError(f"Różne zestawy zadań {category}")
        for task in models[0]:
            writer.writerow([task, category, *(m[task] for m in models)])
