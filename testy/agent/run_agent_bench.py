#!/usr/bin/env python3
"""Polish agent / tool-calling benchmark runner (deterministic scoring, no LLM judge).

  python3 run_agent_bench.py --base http://HOST:PORT/v1 --model NAME --out results/x.jsonl \
      [--extra '{"enable_thinking": false}'] [--body '{"reasoning_effort": "none"}']
  python3 run_agent_bench.py --compare results/a.jsonl results/b.jsonl

--extra : JSON object sent as request["chat_template_kwargs"]
--body  : JSON object merged into the top level of every request (e.g. temperature, reasoning_effort)
Outputs: --out (per-task JSONL) and <out stem>.summary.json.
Stdlib only.
"""
import argparse, ast, json, math, operator, os, re, sys, time, unicodedata, urllib.error, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
UA = "pl-agent-bench/1.0"
SYSTEM_PROMPT = ("Jesteś asystentem AI z dostępem do narzędzi. Dzisiaj jest czwartek, 10 grudnia 2026 r. "
                 "(strefa czasowa Europe/Warsaw). Odpowiadaj po polsku.")
MAX_STEPS = 6

# ============================================================== normalization helpers
def fold(s):
    s = unicodedata.normalize("NFKD", str(s).replace("ł", "l").replace("Ł", "L"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().casefold()

def low(s):
    return re.sub(r"\s+", " ", str(s)).strip().casefold()

def city_norm(s):
    s = re.sub(r"\s*[,(]\s*(polska|poland|pl|polen)\)?\s*$", "", str(s).strip(), flags=re.I)
    return fold(s.strip(" ."))

NUM_RE = re.compile(r"-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|-?\d{1,3}(?:,\d{3})+\.\d+|-?\d{1,3}(?:\.\d{3})+,\d+|-?\d+(?:[.,]\d+)?")

def parse_num(v):
    if isinstance(v, bool): return None
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, str):
        s = re.sub(r"[\s  ]|zł|pln|eur|usd|gbp|%", "", v.strip(), flags=re.I)
        if re.fullmatch(r"-?\d+,\d+", s): s = s.replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s): s = s.replace(",", "")
        try: return float(s)
        except ValueError: return None
    return None

def numbers_in_text(text):
    out = []
    for m in NUM_RE.finditer(text):
        tok = re.sub(r"[   ]", "", m.group(0))
        cands = [tok.replace(",", ".")]
        if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", tok): cands.append(tok.replace(",", ""))
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", tok): cands.append(tok.replace(".", "").replace(",", "."))
        for c in cands:
            try: out.append(float(c))
            except ValueError: pass
    return out

def parse_dt(v):
    m = re.match(r"^\s*(\d{4}-\d{2}-\d{2})(?:[T ](\d{1,2})[:.](\d{2})(?::\d{2}(?:\.\d+)?)?)?\s*(?:Z|[+-]\d{2}:?\d{2})?\s*$", str(v))
    if not m: return None
    d, h, mi = m.groups()
    return d, (f"{int(h):02d}:{mi}" if h is not None else None)

def parse_time(v):
    m = re.match(r"^\s*(\d{1,2})[:.](\d{2})(?::\d{2})?\s*$", str(v))
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}

def safe_eval(expr):
    s = str(expr).replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-")
    s = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", s)          # 2 340 -> 2340
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)                        # 17,5 -> 17.5
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)            # 17.5% -> (17.5/100)
    s = re.sub(r"\)\s*(?:of|z)?\s*(?=[\d(])", ")*", s)             # "(17.5/100) z 2340" -> implicit *
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS: return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported")
    return float(ev(ast.parse(s, mode="eval")))

ASK_RE = re.compile(r"\?|podaj|poda[cć]|prosz[eę] o|potrzebuj|jak[aąiey]?\b|kt[oó]r|kiedy|o kt[oó]rej|ile os|doprecyz|sprecyz|"
                    r"wska[zż]|daj zna[cć]|napisz mi|uzupe[lł]n|brakuje|nie znam|nie wiem|nie mam", re.I)

# ============================================================== matcher
def match(m, v):
    """Returns True if value v satisfies matcher m (see make_tasks.py for the language)."""
    if not isinstance(m, dict):
        if isinstance(m, bool): return v is m or (isinstance(v, str) and low(v) == str(m).lower())
        if isinstance(m, (int, float)):
            x = parse_num(v); return x is not None and abs(x - m) < 1e-6
        return isinstance(v, (str, int, float)) and low(v) == low(m)
    k = next(x for x in m if x != "tol"); a = m[k]
    tol = m.get("tol", 0.01)
    if k == "optional": return match(a, v)
    if k == "any": return v is not None
    if k == "absent": return False
    if k == "eq": return match(a, v)
    if k == "text": return isinstance(v, str) and fold(v) == fold(a)
    if k == "city": return isinstance(v, str) and city_norm(v) == city_norm(a)
    if k == "email": return isinstance(v, str) and low(v).strip("<>") == low(a)
    if k == "digits": return isinstance(v, (str, int)) and not isinstance(v, bool) and re.sub(r"\D", "", str(v)) == a
    if k == "bool": return v is a or (isinstance(v, str) and low(v) in (["true", "tak"] if a else ["false", "nie"]))
    if k == "num":
        x = parse_num(v); return x is not None and abs(x - a) <= tol
    if k == "date":
        p = parse_dt(v) if isinstance(v, str) else None; return bool(p) and p[0] == a
    if k == "time": return isinstance(v, str) and parse_time(v) == a
    if k == "datetime":
        p = parse_dt(v) if isinstance(v, str) else None; return bool(p) and f"{p[0]}T{p[1]}" == a
    if k == "contains": return isinstance(v, str) and all(fold(x) in fold(v) for x in a)
    if k == "contains_any": return isinstance(v, str) and any(fold(x) in fold(v) for x in a)
    if k == "not_contains": return isinstance(v, str) and not any(fold(x) in fold(v) for x in a)
    if k == "regex": return isinstance(v, str) and re.search(a, v, re.I) is not None
    if k == "sql":
        if not isinstance(v, str): return False
        q = re.sub(r"\s+", " ", v.casefold())
        return all(x.casefold() in q for x in a.get("all", [])) and (not a.get("any") or any(x.casefold() in q for x in a["any"]))
    if k == "expr_value":
        try: return abs(safe_eval(v) - a) <= tol
        except Exception: return False
    if k == "one_of": return any(match(x, v) for x in a)
    if k == "all": return all(match(x, v) for x in a)
    if k == "len": return isinstance(v, list) and len(v) == a
    if k == "num_list":
        if not isinstance(v, list) or len(v) != len(a): return False
        xs = [parse_num(x) for x in v]; return all(x is not None and abs(x - y) <= tol for x, y in zip(xs, a))
    if k == "num_set":
        if not isinstance(v, list) or len(v) != len(a): return False
        xs = sorted((parse_num(x) if parse_num(x) is not None else math.inf) for x in v)
        return all(abs(x - y) <= tol for x, y in zip(xs, sorted(a)))
    if k == "text_set":
        return isinstance(v, list) and all(isinstance(x, str) for x in v) and sorted(city_norm(x) for x in v) == sorted(city_norm(x) for x in a)
    if k == "has_number":
        return isinstance(v, str) and any(abs(x - a) <= tol for x in numbers_in_text(v))
    if k == "ask": return isinstance(v, str) and ASK_RE.search(v) is not None
    raise ValueError(f"unknown matcher {m}")

def is_optional(m): return isinstance(m, dict) and "optional" in m

def args_ok(expected_args, actual):
    for key, m in expected_args.items():
        if key not in actual or actual[key] is None:
            if is_optional(m): continue
            return False
        if not match(m, actual[key]): return False
    return True

def json_path(obj, path):
    """'a.0.b' -> value; '*' fans out into a list; '$' = root. Returns (found, value)."""
    if path == "$": return True, obj
    cur = [obj]; fan = False
    for part in path.split("."):
        nxt = []
        for c in cur:
            if part == "*":
                if not isinstance(c, list): return False, None
                nxt.extend(c); fan = True
            elif isinstance(c, list) and part.isdigit() and int(part) < len(c): nxt.append(c[int(part)])
            elif isinstance(c, dict) and part in c: nxt.append(c[part])
            else: return False, None
        cur = nxt
    return True, (cur if fan else cur[0])

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
RAW_TOOL_RE = re.compile(r"<tool_call>|\[TOOL_CALLS\]|<\|tool_call|<function=|\"name\"\s*:\s*\"[a-z_]+\"\s*,\s*\"arguments\"", re.I)

def clean_content(c):
    if not c: return ""
    c = THINK_RE.sub("", c)
    if "</think>" in c: c = c.split("</think>", 1)[1]
    return c.strip()

def parse_json_output(text):
    t = text.strip()
    m = re.fullmatch(r"```(?:json|JSON)?\s*(.*?)\s*```", t, re.S)
    if m: t = m.group(1)
    try: return True, json.loads(t)
    except Exception: return False, None

# ============================================================== HTTP
def post_chat(base, key, body, timeout, retries=2):
    url = base.rstrip("/") + "/chat/completions"
    data = json.dumps(body, ensure_ascii=False).encode()
    hdr = {"Content-Type": "application/json", "User-Agent": UA}
    if key: hdr["Authorization"] = "Bearer " + key
    err = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdr), timeout=timeout) as r:
                return json.loads(r.read()), time.time() - t0, None
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:500].decode(errors='replace')}"
            if e.code < 500: break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    return None, None, err

# ============================================================== one task
def run_task(task, a):
    tools = task["tools"]
    tool_names = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    side_effect = set(task.get("side_effect_tools", []))
    exp = task["expected"]
    exp_calls = exp.get("calls", [])
    consumed = [None] * len(exp_calls)          # step index where each expected call was first matched
    messages = [{"role": "system", "content": a.system_prompt}] + json.loads(json.dumps(task["messages"]))
    rec = {"id": task["id"], "category": task["category"], "calls": [], "steps": 0, "latencies": [],
           "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "flags": Counter(), "error": None, "final": None}
    final = None
    call_counter = 0
    for step in range(MAX_STEPS):
        body = {"model": a.model, "messages": messages, "temperature": a.temperature, "max_tokens": a.max_tokens}
        if tools:
            body["tools"] = tools
            if a.tool_choice != "omit": body["tool_choice"] = a.tool_choice
        if a.extra: body["chat_template_kwargs"] = a.extra
        if a.body: body.update(a.body)
        resp, lat, err = post_chat(a.base, a.api_key, body, a.timeout)
        if err:
            rec["error"] = err; break
        rec["steps"] += 1; rec["latencies"].append(lat)
        for k in ("prompt_tokens", "completion_tokens"):
            rec["usage"][k] += (resp.get("usage") or {}).get(k) or 0
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        if RAW_TOOL_RE.search(clean_content(content)): rec["flags"]["raw_tool_markup"] += 1
        tcs = msg.get("tool_calls") or []
        if not tcs:
            final = clean_content(content); rec["finish_reason"] = (resp.get("choices") or [{}])[0].get("finish_reason")
            break
        echo_calls, results = [], []
        for tc in tcs:
            call_counter += 1
            f = tc.get("function") or {}
            name, raw = f.get("name"), f.get("arguments")
            cid = tc.get("id") or f"call_{task['id']}_{call_counter}"
            c = {"step": step, "name": name, "raw_arguments": raw, "matched": None, "issues": []}
            if isinstance(raw, dict): args = raw
            else:
                try: args = json.loads(raw) if raw not in (None, "") else {}
                except Exception: args = None
            if not isinstance(args, dict):
                c["issues"].append("invalid_json_args"); rec["flags"]["invalid_json_args"] += 1
            if name not in tool_names:
                c["issues"].append("hallucinated_tool"); rec["flags"]["hallucinated_tool"] += 1
                result = {"error": f"Nieznane narzędzie: {name}"}
            elif args is None:
                result = {"error": "Argumenty nie są poprawnym obiektem JSON."}
            else:
                props = tool_names[name].get("properties", {})
                bad = [k for k in args if k not in props]
                if bad:
                    c["issues"].append("hallucinated_param:" + ",".join(bad)); rec["flags"]["hallucinated_param"] += 1
                missing = [k for k in tool_names[name].get("required", []) if k not in args]
                if missing: c["issues"].append("missing_required:" + ",".join(missing))
                idx = None
                if not bad and not missing:
                    for i, e in enumerate(exp_calls):
                        if consumed[i] is None and e["name"] == name and args_ok(e["args"], args): idx = i; break
                    if idx is None:   # repeat of an already-matched call
                        for i, e in enumerate(exp_calls):
                            if e["name"] == name and args_ok(e["args"], args):
                                c["issues"].append("duplicate"); idx = i; break
                if idx is not None:
                    if consumed[idx] is None: consumed[idx] = step
                    c["matched"] = idx
                    result = exp_calls[idx].get("result", {"status": "ok"})
                else:
                    c["issues"].append("unexpected_call")
                    result = {"error": "Nie znaleziono danych dla podanych argumentów (sprawdź wartości parametrów)."}
            rec["calls"].append({**c, "arguments": args})
            echo_calls.append({"id": cid, "type": "function",
                               "function": {"name": name or "unknown", "arguments": json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False)}})
            results.append({"role": "tool", "tool_call_id": cid, "name": name or "unknown", "content": json.dumps(result, ensure_ascii=False)})
        messages.append({"role": "assistant", "content": clean_content(content) or None, "tool_calls": echo_calls})
        messages.extend(results)
    else:
        rec["flags"]["max_steps"] += 1

    rec["final"] = final
    # ------------------------------------------------ scoring
    reasons = []
    if rec["error"]: reasons.append("http_error")
    if final is None and not rec["error"]: reasons.append("no_final_answer")
    calls = rec["calls"]
    for i, e in enumerate(exp_calls):
        if consumed[i] is None: reasons.append(f"missing_call:{e['name']}")
    for c in calls:
        if "hallucinated_tool" in c["issues"]: reasons.append("hallucinated_tool")
        elif c["matched"] is None and c["name"] in side_effect and not any(
                i == "invalid_json_args" or i.startswith("missing_required") for i in c["issues"]):   # rejected calls never execute
            reasons.append(f"wrong_side_effect:{c['name']}")
        elif "duplicate" in c["issues"] and c["name"] in side_effect: reasons.append(f"duplicate_side_effect:{c['name']}")
    forbid = set(tool_names) if exp.get("forbid_all") else set(exp.get("forbid", []))
    for c in calls:
        if c["name"] in forbid: reasons.append(f"forbidden_call:{c['name']}")
    if exp.get("same_turn") and exp_calls and not any(r.startswith("missing_call") for r in reasons):
        if len({consumed[i] for i in range(len(exp_calls))}) > 1: reasons.append("not_parallel")
    for fm in exp.get("final", []):
        if final is None or not match(fm, final): reasons.append("final_check"); break
    if "json" in exp:
        ok, obj = parse_json_output(final or "")
        rec["json_valid"] = ok
        if not ok: reasons.append("invalid_json_output")
        else:
            for path, m in exp["json"].items():
                found, val = json_path(obj, path)
                if not found or not match(m, val): reasons.append(f"json_field:{path}"); break
    reasons = list(dict.fromkeys(reasons))
    rec["pass"] = not reasons
    # strict: also every call is correct on the first try (no retries, malformed args, extra or duplicate calls)
    rec["strict_pass"] = rec["pass"] and all(c["matched"] is not None and not c["issues"] for c in calls)
    rec["parallel_lenient_pass"] = not [r for r in reasons if r != "not_parallel"]
    rec["fail_reasons"] = reasons
    rec["flags"] = dict(rec["flags"])
    rec["latency_s"] = round(sum(rec["latencies"]), 3)
    return rec

# ============================================================== summary / compare
def wilson(k, n, z=1.96):
    if n == 0: return [0.0, 0.0]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 4), round((c + h) / d, 4)]

def pct(xs, q):
    if not xs: return None
    xs = sorted(xs); return round(xs[min(len(xs) - 1, int(q * len(xs)))], 3)

def summarize(recs, a):
    n = len(recs); k = sum(r["pass"] for r in recs)
    cats = {}
    for r in recs:
        c = cats.setdefault(r["category"], {"n": 0, "pass": 0, "strict_pass": 0})
        c["n"] += 1; c["pass"] += r["pass"]; c["strict_pass"] += r["strict_pass"]
    for c in cats.values():
        c["accuracy"] = round(c["pass"] / c["n"], 4); c["strict_accuracy"] = round(c["strict_pass"] / c["n"], 4)
    par = [r for r in recs if r["category"] == "parallel"]
    calls = [c for r in recs for c in r["calls"]]
    jt = [r for r in recs if r["category"] == "json"]
    lat = [x for r in recs for x in r["latencies"]]
    tl = [r["latency_s"] for r in recs if r["latencies"]]
    fr = Counter(x.split(":")[0] for r in recs for x in r["fail_reasons"])
    nc = max(1, len(calls))
    return {
        "model": a.model, "base": a.base, "chat_template_kwargs": a.extra, "body": a.body, "tool_choice": a.tool_choice,
        "temperature": a.temperature, "max_tokens": a.max_tokens, "tasks_file": a.tasks, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_tasks": n, "n_pass": k, "accuracy": round(k / max(1, n), 4), "accuracy_ci95_wilson": wilson(k, n),
        "strict_accuracy": round(sum(r["strict_pass"] for r in recs) / max(1, n), 4),
        "macro_accuracy_over_categories": round(sum(c["accuracy"] for c in cats.values()) / max(1, len(cats)), 4),
        "per_category": dict(sorted(cats.items())),
        "parallel_lenient_accuracy": round(sum(r["parallel_lenient_pass"] for r in par) / len(par), 4) if par else None,
        "tool_calls_total": len(calls),
        "invalid_json_args_rate": round(sum("invalid_json_args" in c["issues"] for c in calls) / nc, 4),
        "hallucinated_tool_rate": round(sum("hallucinated_tool" in c["issues"] for c in calls) / nc, 4),
        "hallucinated_param_rate": round(sum(any(i.startswith("hallucinated_param") for i in c["issues"]) for c in calls) / nc, 4),
        "invalid_json_output_rate_json_tasks": round(sum(not r.get("json_valid", False) for r in jt) / len(jt), 4) if jt else None,
        "tasks_with_invalid_json": sum(bool(r["flags"].get("invalid_json_args")) or r.get("json_valid") is False for r in recs),
        "tasks_with_hallucinated_tool": sum(bool(r["flags"].get("hallucinated_tool")) for r in recs),
        "tasks_with_raw_tool_markup_in_content": sum(bool(r["flags"].get("raw_tool_markup")) for r in recs),
        "http_errors": sum(bool(r["error"]) for r in recs),
        "latency": {"requests": len(lat), "mean_request_s": round(sum(lat) / len(lat), 3) if lat else None,
                    "p50_request_s": pct(lat, 0.5), "p90_request_s": pct(lat, 0.9),
                    "mean_task_s": round(sum(tl) / len(tl), 3) if tl else None},
        "tokens": {k2: sum(r["usage"][k2] for r in recs) for k2 in ("prompt_tokens", "completion_tokens")},
        "fail_reasons": dict(fr.most_common()),
        "failed_tasks": [r["id"] for r in recs if not r["pass"]],
    }

def load_jsonl(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]

def compare(pa, pb):
    A = {r["id"]: r for r in load_jsonl(pa)}; B = {r["id"]: r for r in load_jsonl(pb)}
    ids = sorted(set(A) & set(B))
    b = sum(A[i]["pass"] and not B[i]["pass"] for i in ids); c = sum(B[i]["pass"] and not A[i]["pass"] for i in ids)
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    print(f"{'category':12s} {'A':>10s} {'B':>10s}")
    for cat in sorted({A[i]['category'] for i in ids}):
        ci = [i for i in ids if A[i]["category"] == cat]
        print(f"{cat:12s} {sum(A[i]['pass'] for i in ci):>4d}/{len(ci):<5d} {sum(B[i]['pass'] for i in ci):>4d}/{len(ci):<5d}")
    print(f"{'ALL':12s} {sum(A[i]['pass'] for i in ids):>4d}/{len(ids):<5d} {sum(B[i]['pass'] for i in ids):>4d}/{len(ids):<5d}")
    print(f"discordant: A-only {b}, B-only {c}; exact McNemar two-sided p = {p:.4f}")
    print("A-only passes:", [i for i in ids if A[i]["pass"] and not B[i]["pass"]])
    print("B-only passes:", [i for i in ids if B[i]["pass"] and not A[i]["pass"]])

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model"); ap.add_argument("--out")
    ap.add_argument("--extra", default=None, help="JSON -> request.chat_template_kwargs")
    ap.add_argument("--body", default=None, help="JSON merged into the request top level")
    ap.add_argument("--tasks", default=os.path.join(HERE, "tasks.jsonl"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--tool-choice", default="auto", help="auto (default) | required | none | omit (do not send the field)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--workers", type=int, default=1, help="parallel tasks (>1 distorts latency numbers)")
    ap.add_argument("--only", default=None, help="comma list of task ids or categories")
    ap.add_argument("--system-prompt-file", default=None, help="override the default Polish system prompt (must state the date)")
    ap.add_argument("--compare", nargs=2, metavar=("A.jsonl", "B.jsonl"))
    a = ap.parse_args()
    if a.compare: return compare(*a.compare)
    if not (a.base and a.model and a.out): ap.error("--base, --model and --out are required")
    a.extra = json.loads(a.extra) if a.extra else None
    a.body = json.loads(a.body) if a.body else None
    a.system_prompt = open(a.system_prompt_file).read().strip() if a.system_prompt_file else SYSTEM_PROMPT
    tasks = load_jsonl(a.tasks)
    if a.only:
        sel = set(a.only.split(",")); tasks = [t for t in tasks if t["id"] in sel or t["category"] in sel]
    t0 = time.time()
    with ThreadPoolExecutor(max(1, a.workers)) as ex:
        recs = list(ex.map(lambda t: run_task(t, a), tasks))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summarize(recs, a); s["wall_s"] = round(time.time() - t0, 1)
    sp = os.path.splitext(a.out)[0] + ".summary.json"
    with open(sp, "w") as f: json.dump(s, f, ensure_ascii=False, indent=1)
    print(f"{a.model}: {s['n_pass']}/{s['n_tasks']} = {s['accuracy']:.3f} (95% CI {s['accuracy_ci95_wilson']}), strict {s['strict_accuracy']:.3f}")
    for c, v in s["per_category"].items(): print(f"  {c:11s} {v['pass']:>3d}/{v['n']:<3d} strict {v['strict_pass']}")
    print(f"  invalid-JSON args {s['invalid_json_args_rate']}, hallucinated tool {s['hallucinated_tool_rate']}, "
          f"raw markup tasks {s['tasks_with_raw_tool_markup_in_content']}, http errors {s['http_errors']}, "
          f"mean latency/request {s['latency']['mean_request_s']} s")
    print("  fail reasons:", s["fail_reasons"]); print("  ->", a.out, sp)
    if s["http_errors"]: print("WARNING: HTTP errors present -- the score is not valid until they are fixed.", file=sys.stderr)

if __name__ == "__main__":
    main()
