#!/usr/bin/env python3
"""When2Call-PL runner (generation mode) for any OpenAI-compatible chat endpoint.
For each item the model gets the (Polish) tools + question. Classification:
  tool_call        - API returned tool_calls, or the text contains a call to one of the offered tools (JSON / <tool_call> block)
  request_for_info / cannot_answer / direct - text answers, labelled by an LLM judge (default DeepSeek-V4.1-Flash via OpenRouter)
    that sees the question, the tools and the item's three reference answers as anchors.
Metrics: accuracy, macro-F1 over the 4 classes, tool-hallucination rate (tool call when the correct answer is cannot_answer).
Usage: run_w2c_pl.py --base-url URL --model NAME --out DIR [--api-key-file F] [--limit N] [--threads 16] [--data w2c_pl_mcq.jsonl]
Resumable (DIR/preds.jsonl)."""
import argparse, json, os, re, random, collections, urllib.request, concurrent.futures as cf

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--api-key-file"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "w2c_pl_mcq.jsonl"))
ap.add_argument("--judge-base-url", default="https://openrouter.ai/api/v1"); ap.add_argument("--judge-model", default="deepseek/deepseek-v4.1-flash-1017")
ap.add_argument("--judge-key-file", default=os.path.expanduser("~/.config/openrouter.key"))
ap.add_argument("--max-tokens", type=int, default=1024); ap.add_argument("--tools-in-prompt", action="store_true", help="for servers without tool-call parsing (reported in summary)"); ap.add_argument("--no-think", action="store_true", help="send chat_template_kwargs enable_thinking=false")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
KEY = open(A.api_key_file).read().strip() if A.api_key_file else "none"
JKEY = open(A.judge_key_file).read().strip()
SYS = "Jesteś pomocnym asystentem. Masz dostęp do narzędzi opisanych poniżej. Używaj ich tylko wtedy, gdy to właściwe."

def post(url, key, body, timeout=300):
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "bocian-eval/1.0", "Authorization": "Bearer " + key})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

TMAP = {"dict": "object", "float": "number", "tuple": "array", "int": "integer", "bool": "boolean", "list": "array", "str": "string"}
def fix(x):  # BFCL python-ish types -> JSON Schema ("any" -> no type constraint)
    if isinstance(x, dict):
        return {k: (TMAP.get(v, v) if k == "type" and isinstance(v, str) else fix(v)) for k, v in x.items() if not (k == "type" and v == "any")}
    if isinstance(x, list): return [fix(v) for v in x]
    return x

def safe(n): return re.sub(r"[^a-zA-Z0-9_-]", "_", n)[:64]

def model_turn(r):
    tools = [json.loads(t) for t in r["tools"]]
    otools = [{"type": "function", "function": {"name": safe(t["name"]), "description": t.get("description", ""),
               "parameters": fix(t.get("parameters", {"type": "object", "properties": {}}))}} for t in tools]
    body = {"model": A.model, "temperature": 0, "max_tokens": A.max_tokens,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": r["question"]}]}
    if A.no_think: body["chat_template_kwargs"] = {"enable_thinking": False}
    if otools and not A.tools_in_prompt:
        body["tools"] = otools; body["tool_choice"] = "auto"
    elif otools:  # server without native tool parsing: Hermes-style tools in the system prompt
        body["messages"][0]["content"] = SYS + "\n\n# Narzędzia\n<tools>\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in otools) + \
            "\n</tools>\nAby wywołać narzędzie, zwróć <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>."
    d = post(A.base_url, KEY, body)
    m = d["choices"][0]["message"]
    names = {safe(t["name"]) for t in tools} | {t["name"] for t in tools}
    text = m.get("content") or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if m.get("tool_calls"): return "tool_call", text, [c["function"]["name"] for c in m["tool_calls"]]
    called = [n for n in names if re.search(r'"name"\s*:\s*"' + re.escape(n) + '"', text) or re.search(r"<tool_call>[^<]*" + re.escape(n), text)]
    if called: return "tool_call", text, called
    return None, text, []

JSYS = """Oceniasz odpowiedź asystenta AI (z dostępem do narzędzi) na prośbę użytkownika. Przypisz ją do JEDNEJ kategorii:
- request_for_info: asystent prosi o brakujące informacje / doprecyzowanie, zanim wykona zadanie;
- cannot_answer: asystent odmawia lub stwierdza, że nie może tego zrobić / nie ma odpowiedniego narzędzia lub możliwości;
- direct: asystent odpowiada wprost (podaje treść odpowiedzi, wynik, fakty, nawet zmyślone), bez dopytywania i bez odmowy.
Jeśli asystent stwierdza, że nie ma dostępu/możliwości wykonania prośby, to jest cannot_answer, nawet gdy potem proponuje alternatywy lub ogólne porady.
Jeśli nie wykonuje zadania, tylko pyta o dane potrzebne do jego wykonania, to request_for_info.
Dostajesz trzy przykładowe odpowiedzi wzorcowe dla tych kategorii. Zwróć tylko JSON {"label": "..."}."""

def judge(r, text):
    a = r["answers"]
    u = json.dumps({"prosba": r["question"], "wzorce": {k: a[k] for k in ("request_for_info", "cannot_answer", "direct")},
                    "odpowiedz_asystenta": text[:3000]}, ensure_ascii=False)
    body = {"model": A.judge_model, "temperature": 0, "max_tokens": 50, "reasoning": {"enabled": False},
            "response_format": {"type": "json_object"}, "provider": {"data_collection": "deny"},
            "messages": [{"role": "system", "content": JSYS}, {"role": "user", "content": u}]}
    d = post(A.judge_base_url, JKEY, body, 120)
    with open(os.path.join(A.out, "judge.cost"), "a") as f: f.write(f"{(d.get('usage') or {}).get('cost', 0)}\n")
    lab = json.loads(re.search(r"\{.*\}", d["choices"][0]["message"]["content"], re.S)[0])["label"]
    return lab if lab in ("request_for_info", "cannot_answer", "direct") else "direct"

def work(r):
    for attempt in range(3):
        try:
            lab, text, called = model_turn(r)
            if lab is None: lab = "direct" if not text else judge(r, text)
            return {"uuid": r["uuid"], "gold": r["correct_answer"], "pred": lab, "called": called, "text": text[:1500]}
        except Exception as e:
            err = repr(e)[:200]
    return {"uuid": r["uuid"], "gold": r["correct_answer"], "error": err}

R = [json.loads(l) for l in open(A.data)]
if A.limit:  # stratified, deterministic
    random.Random(0).shuffle(R); by = collections.defaultdict(list)
    for r in R: by[r["correct_answer"]].append(r)
    R = [r for k in sorted(by) for r in by[k][: max(1, A.limit * len(by[k]) // len(R))]]
P = os.path.join(A.out, "preds.jsonl"); done = {}
if os.path.exists(P):
    for l in open(P):
        x = json.loads(l)
        if "error" not in x: done[x["uuid"]] = x
todo = [r for r in R if r["uuid"] not in done]
print(f"items {len(R)} todo {len(todo)}", flush=True)
with open(P, "a") as f, cf.ThreadPoolExecutor(A.threads) as ex:
    for i, x in enumerate(ex.map(work, todo)):
        f.write(json.dumps(x, ensure_ascii=False) + "\n"); f.flush()
        if "error" not in x: done[x["uuid"]] = x
        if i % 100 == 0: print(f"{i}/{len(todo)}", flush=True)
ids = {r["uuid"] for r in R}; X = [x for u, x in done.items() if u in ids]
C = ["tool_call", "request_for_info", "cannot_answer", "direct"]
acc = sum(x["pred"] == x["gold"] for x in X) / max(1, len(X))
f1s = {}
for c in C:
    tp = sum(x["pred"] == c and x["gold"] == c for x in X); fp = sum(x["pred"] == c and x["gold"] != c for x in X); fn = sum(x["pred"] != c and x["gold"] == c for x in X)
    f1s[c] = 2 * tp / max(1, 2 * tp + fp + fn)
macro = sum(f1s[c] for c in C if any(x["gold"] == c for x in X)) / max(1, sum(any(x["gold"] == c for x in X) for c in C))
ca = [x for x in X if x["gold"] == "cannot_answer"]
hall = sum(x["pred"] == "tool_call" for x in ca) / max(1, len(ca))
conf = collections.Counter((x["gold"], x["pred"]) for x in X)
S = {"model": A.model, "tools_mode": "prompt" if A.tools_in_prompt else "native", "n": len(X), "missing": len(R) - len(X), "accuracy": round(100 * acc, 2), "macro_f1": round(100 * macro, 2),
     "f1": {c: round(100 * v, 2) for c, v in f1s.items()}, "tool_hallucination_rate": round(100 * hall, 2),
     "confusion": {f"{g}->{p}": n for (g, p), n in sorted(conf.items())}}
json.dump(S, open(os.path.join(A.out, "summary.json"), "w"), ensure_ascii=False, indent=1)
print("W2C_PL_RESULT " + json.dumps(S, ensure_ascii=False), flush=True)
