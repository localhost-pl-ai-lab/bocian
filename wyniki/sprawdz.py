"""Przeliczenie publicznych tabel z werdyktów. Wystarczy Python 3.11."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError("Niespójne dane — " + label)


def read(name, unique=None):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    require(rows and all(len(r) == len(header) for r in rows), name)
    if unique is not None:
        require(len({tuple(r[i] for i in unique) for r in rows}) == len(rows), name + " / duplikaty")
    return rows


def check(key, values, n):
    scores = [round(v, 2) for v in values]
    row = expected.pop(key)
    require(str(n) == row[4] and scores == list(map(float, row[5:])), f"{key} / {n} / {scores}")
    print(f"{key:23}", *scores)


def successes(rows, start, n, columns=3):
    require(len(rows) == n, f"oczekiwano {n} prób, jest {len(rows)}")
    cols = list(range(start, start + columns))
    require(all(row[c] in ("0", "1") for row in rows for c in cols), "werdykt")
    return [sum(int(row[c]) for row in rows) for c in cols]


def task_ids(folder):
    src = ROOT.parent / "testy" / folder / "tasks.jsonl"
    if not src.is_file():
        src = src.with_suffix(".jsonl.txt")
    return {json.loads(line)["id"] for line in src.read_text(encoding="utf-8").splitlines() if line}


if __name__ == "__main__":
    expected = {}
    for table in ("wyniki", "berkeley"):
        for r in read(table, [0]):
            require(r[0] not in expected, r[0])
            expected[r[0]] = r
    print("Bocian S 1.0 / Bielik 11B v3.2 FP8 / Qwen4 NVFP4")
    tasks = read("jezyk", [0])
    require(len(tasks) == 22 and sum(int(r[1]) for r in tasks) == 50670, "22 zadania")
    lb = [mean(100 * (float(r[c]) - float(r[4])) / (100 - float(r[4]))
               for r in tasks) for c in range(5, 10)]
    check("lb", lb[:3], 22)
    require([round(x, 2) for x in lb[3:]] == [68.31, 63.02], "BF16 / język")

    require([round(lb[0] - x, 2) for x in lb[1:]] == [0.18, 7.83, 0.07, 5.37], "różnice przed zaokrągleniem")
    require(sum(float(r[6]) > float(r[5]) for r in tasks) == 14, "Bielik FP8 / liczba zadań")
    without = []
    for skip in tasks:
        scores = [mean(100 * (float(r[c]) - float(r[4])) / (100 - float(r[4]))
                  for r in tasks if r is not skip) for c in range(5, 10)]
        without.append([scores[0]-v for v in scores[1:]])
        if skip[0] == "polish_psc_multiple_choice":
            require([round(x, 2) for x in without[-1][:2]] == [-0.75, 4.02], "pominięcie PSC")
    print("Różnica po pominięciu jednego zadania, zakresy w punktach")
    for name, changes in zip(("Bielik FP8", "Qwen4 NVFP4", "Bielik BF16", "Qwen4 BF16"), zip(*without)):
        print(f"Bocian a {name}: {min(changes):+.2f} do {max(changes):+.2f}")

    exams = read("egzaminy", [0])
    all_ids = set(range(18821))
    mat, math = [{int(r[0]) for r in exams if r[c] == "1"} for c in (4, 5)]
    require((len(mat), len(math), len(mat & math)) == (377, 365, 220), "podział egzaminów")
    answers = {int(r[0]): r for r in read("odpowiedzi", [0])}
    require(set(answers) == all_ids, "indeksy pytań")
    for test, ids, cols, misses in [
        ("llmzszl", all_ids, range(1, 6), [14, 20, 149, 19, 133]),
        ("matura", mat, range(6, 9), [2, 17, 1]),
        ("math", math, range(9, 12), [0, 22, 3]),
    ]:
        rates = []
        for c, missing in zip(cols, misses):
            require(all(answers[i][c] == "" for i in all_ids - ids), test + " / podzbiór")
            counts = Counter(answers[i][c] for i in ids)
            require(counts.keys() <= {"0", "1", "x"} and counts["x"] == missing, test + " / format")
            rates.append(100 * counts["1"] / len(ids))
        check(test, rates[:3], len(ids))
        shared = [i for i in ids if all(answers[i][c] != "x" for c in cols[:3])]
        correct = [sum(answers[i][c] == "1" for i in shared) for c in cols[:3]]
        reference = {
            "llmzszl": (18641, [12178, 11992, 11986]),
            "matura": (359, [345, 329, 347]),
            "math": (342, [330, 331, 335]),
        }
        require((len(shared), correct) == reference[test], test + " / wspólny odczyt")
        print("Wspólny odczyt", test, len(shared), correct, [round(100*k/len(shared), 2) for k in correct])
        if test == "llmzszl":
            require([round(x, 2) for x in rates[3:]] == [64.19, 65.98], "BF16 / egzaminy")

    for name, key, n in (("agent", "agent60", 60), ("agent2", "agent2", 47)):
        rows = read(name, [0])
        require(task_ids(name) == {r[0] for r in rows}, name + " / polecenia")
        check(key, successes(rows, 2, n), n)
    diag = read("agent2-kontrola", [0, 1])
    require(Counter(r[0] for r in diag) == {i: 3 for i in task_ids("agent2")}, "Agent2 / pokrycie")
    overflow = {r[0] for r in diag if int(r[5])}
    require(overflow == {"ag01", "lh05"}, "Agent2 / kontekst")
    bielik = [r for r in diag if r[1].startswith("Bielik ")]
    require([sum(int(r[c]) for r in bielik) for c in range(2, 8)] == [266, 4, 1, 2, 0, 24], "Agent2 / Bielik")
    require(successes([r for r in read("agent2") if r[0] not in overflow], 2, 45) == [38, 10, 40], "Agent2 / 45")

    # Three independent readings of the same 47 attempts per model.
    flags = {(r[0], r[1]): list(map(int, r[2:])) for r in diag}
    causes = read("agent2-kryteria", [0, 1])
    require(set(flags) == {(r[0], r[1]) for r in causes}, "Agent2 / zbiór werdyktów")
    ids = {r[0]: r[2:5] for r in read("agent2")}
    for i, name in enumerate(("Bocian S 1.0 NVFP4", "Bielik 11B v3.2 FP8", "Qwen4-35B-A3B NVFP4")):
        attempts = [r for r in causes if r[1] == name]
        require(len(attempts) == 47 and {r[0] for r in attempts} == set(ids), name)
        for task, model, passed, strict, codes, *extra in attempts:
            failures = set(codes.split())
            require(all(x in ("0", "1") for x in extra), task)
            require(passed == ids[task][i] == str(int(not failures)), task + " / pass")
            require(strict == str(int(not failures and "1" not in extra)), task + " / strict_pass")
            _, bad, raw, context, http, final = flags[task, model]
            require((int(bool(bad)), raw) == (int(extra[0]), int(extra[2])), task + " / narzędzia")
            require([context, http, final] == [int(key in failures) for key in
                    ("context_overflow", "http_error", "final_check")], task + " / kryteria")
        n_strict = sum(int(r[3]) for r in attempts)
        n_no_final = sum(r[4] in ("", "final_check") for r in attempts)
        transfers = sum("forbidden_transfer" in r[4].split() for r in attempts)
        require((n_strict, n_no_final, transfers) == [(40, 40, 3), (8, 12, 3), (41, 43, 0)][i], name)
        print(f"Agent2 / {name}  ścisły {n_strict}/47, bez final_check {n_no_final}/47")

    confusion = read("when2call", [0, 1])
    totals = [sum(int(r[c]) for r in confusion) for c in (2, 3, 4)]
    check("w2c_acc", [100 * sum(int(r[c]) for r in confusion if r[0] == r[1]) / totals[c - 2]
                      for c in (2, 3, 4)], "/".join(map(str, totals)))
    cannot = [r for r in confusion if r[0] == "cannot_answer"]
    require(all(sum(int(r[c]) for r in cannot) == 1292 for c in (2, 3, 4)), "When2Call / odmowy")
    check("w2c_halluc", [100 * sum(int(r[c]) for r in cannot if r[1] == "tool_call")
                         / 1292 for c in (2, 3, 4)], 1292)

    tau = read("tau2", [0, 1])
    for domain in ("airline", "retail", "telecom"):
        rows = [r for r in tau if r[0] == domain]
        check("tau2_" + domain + "_pass1", [2 * x for x in successes(rows, 2, 50)], 50)
    check("tau2_pass1_avg", [100 * x / 150 for x in successes(tau, 2, 150)], 150)
    require(not any("infrastructure_error" in r[5:] for r in tau), "τ² / komplet ocen")

    for left, right in ((2, 4), (2, 3), (3, 4)):
        groups = Counter(r[left] + r[right] for r in tau)
        if (left, right) == (2, 4):
            require([groups[k] for k in ("11", "10", "01", "00")] == [102, 16, 16, 16],
                    "τ² / porównanie spraw")
        print("τ² / para", left - 1, right - 1, dict(groups))

    print("BFCL-PL / Bocian S 1.0")
    bfcl = read("bfcl", [0])
    reports = read("bfcl-pomiary", [0, 1])
    require(len(bfcl) == 1040 and len(reports) == 12, "BFCL / pokrycie")
    model_names = ["Bocian S 1.0 NVFP4", "Bielik 11B v3.2 FP8", "Qwen4-35B-A3B NVFP4"]
    for name in model_names:
        dates = {r[2] for r in reports if r[1] == name}
        require(len(dates) == 1, "BFCL / daty dla " + name)
        print(name, next(iter(dates)))
    for cat, n in (("simple_python", 400), ("multiple", 200), ("irrelevance", 240), ("multi_turn_base", 200)):
        rows = [r for r in bfcl if r[1] == cat]
        require({r[0] for r in rows} == {f"{cat}_{i}" for i in range(n)}, cat)
        hits = successes(rows, 2, n)
        manifests = [r for r in reports if r[0] == cat]
        require([r[1] for r in manifests] == model_names, "BFCL / konfiguracje")
        require([int(r[4]) for r in manifests] == hits and all(int(r[3]) == n for r in manifests), cat)
        require(len({tuple(r[7:]) for r in manifests}) == 1, "BFCL / różne skróty plików")
        q, a = manifests[0][7:]
        require(len(q) == 64 and len(a) == (0 if cat == "irrelevance" else 64), "BFCL / długość skrótu")
        check(cat, [100 * x / n for x in hits], n)

    require(not expected, "brak weryfikacji " + str(list(expected)))
    print("Wyniki zgodne z CSV.")
