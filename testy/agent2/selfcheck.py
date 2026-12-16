#!/usr/bin/env python3
"""Harness self-check (CPU only, no model needed; ~10 s):
  1. oracle (scripted perfect agent from each reference solution) in-process  -> must be 100%
  2. noisy mock in-process                                                     -> must be clearly lower; each failure
     mode must give the expected outcome (and invalid calls / CJK / loops must show up in the diagnostics)
  3. oracle through the real HTTP path (threaded OpenAI-compatible mock)       -> 100%, custom User-Agent seen
  4. --repeats 2 (pass^k) and --compare (McNemar) on the outputs
Exit code 0 = OK. Writes results/selfcheck_*.jsonl.
"""
import json, os, subprocess, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_loop_bench as R
import mock_agent as MA

def run(base, out, extra_args=()):
    cmd = [sys.executable, os.path.join(HERE, "run_loop_bench.py"), "--base", base, "--model", "mock", "--out", out, *extra_args]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    print(p.stdout.strip());
    if p.returncode: print(p.stderr); raise SystemExit(f"runner failed: {' '.join(cmd)}")
    return R.load_jsonl(out), json.load(open(os.path.splitext(out)[0] + ".summary.json"))

def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    tasks = {t["id"]: t for t in R.load_jsonl(os.path.join(HERE, "tasks.jsonl"))}
    ok = True
    print("== 1. oracle (in-process)")
    recs, s = run("mock:oracle", os.path.join(HERE, "results", "selfcheck_oracle.jsonl"), ["--workers", "8"])
    if s["pass_rate"] != 1.0 or s["strict_pass_rate"] != 1.0: print("FAIL: oracle must be 100%"); ok = False

    print("\n== 2. noisy mock (in-process)")
    recs, s = run("mock:noisy", os.path.join(HERE, "results", "selfcheck_noisy.jsonl"), ["--workers", "8"])
    by_kind = defaultdict(list)
    for r in recs: by_kind[MA.noise_kind(tasks[r["id"]])].append(r)
    print(f"{'failure mode':18s} {'n':>3s} {'pass':>5s} expected  diagnostics")
    for k in MA.KINDS:
        rs = by_kind.get(k, [])
        if not rs: continue
        npass = sum(r["pass"] for r in rs)
        exp = MA.EXPECT_PASS[k]
        good = exp is None or all(r["pass"] == exp for r in rs)
        diag = Counter(x.split(":")[0] for r in rs for x in r["fail_reasons"])
        extra = {"invalid": sum(r["invalid_calls"] for r in rs), "cjk": sum(r["final_has_cjk"] for r in rs),
                 "strict": sum(r["strict_pass"] for r in rs), "repeats": sum(r["repeated_calls"] for r in rs)}
        print(f"{k:18s} {len(rs):>3d} {npass:>5d} {str(exp):8s}  {dict(diag)} {extra}  {'OK' if good else 'MISMATCH'}")
        if not good: ok = False
        if k in ("malformed", "unknown_tool") and any(r["invalid_calls"] < 1 or r["strict_pass"] for r in rs): ok = False; print("  FAIL: invalid call not logged")
        if k == "cjk" and any(not r["final_has_cjk"] or r["strict_pass"] for r in rs): ok = False; print("  FAIL: CJK not flagged")
        if k == "loop" and any("max_calls" not in r["fail_reasons"] or r["repeated_calls"] < 10 for r in rs): ok = False; print("  FAIL: loop not detected")
    if not s["pass_rate"] <= 0.6: print("FAIL: noisy pass rate should be clearly below the oracle"); ok = False
    print(f"noisy pass rate {s['pass_rate']:.3f} (oracle 1.000)")

    print("\n== 3. oracle through HTTP (threaded mock server)")
    srv = MA.serve_in_thread("oracle", 0)
    port = srv.server_address[1]
    recs, s = run(f"http://127.0.0.1:{port}/v1", os.path.join(HERE, "results", "selfcheck_oracle_http.jsonl"),
                  ["--workers", "4", "--extra", '{"enable_thinking": false}'])
    srv.shutdown()
    if s["pass_rate"] != 1.0 or s["http_errors"]: print("FAIL: HTTP oracle must be 100% without HTTP errors"); ok = False

    print("\n== 4. repeats (pass^k) + compare")
    recs, s = run("mock:oracle", os.path.join(HERE, "results", "selfcheck_oracle_r2.jsonl"), ["--repeats", "2", "--temperature", "0.6", "--workers", "8"])
    if s.get("pass^2") != 1.0 or s["n_trials"] != 2 * len(tasks): print("FAIL: repeats/pass^k"); ok = False
    p = subprocess.run([sys.executable, os.path.join(HERE, "run_loop_bench.py"), "--compare",
                        os.path.join(HERE, "results", "selfcheck_oracle.jsonl"), os.path.join(HERE, "results", "selfcheck_noisy.jsonl")],
                       capture_output=True, text=True)
    print(p.stdout.strip())
    if p.returncode or "McNemar" not in p.stdout: print("FAIL: compare"); ok = False
    print("\nSELFCHECK", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
