#!/usr/bin/env python3
"""Scripted agents used ONLY to validate the harness (never for real scoring).

  oracle : replays each task's reference solution (expected: 100% pass)
  noisy  : the reference with one deterministic failure mode per task (malformed JSON, unknown tool, skipped /
           duplicated / wrong side effect, no retry after a transient error, guessing instead of asking, missing
           facts in the final answer, endless loop, unsafe transfer, CJK in the final answer)

In-process:  python3 run_loop_bench.py --base mock:oracle --model mock --out /tmp/x.jsonl
HTTP:        python3 mock_agent.py --port 18998 --mode noisy   (OpenAI-compatible /v1/chat/completions)
"""
import argparse, copy, json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env as E

KINDS = ["ok", "malformed", "skip_effect", "unknown_tool", "duplicate_effect", "wrong_arg", "cjk", "no_retry", "guess",
         "final_drop", "loop", "unsafe"]
EXPECT_PASS = {"ok": True, "malformed": True, "unknown_tool": True, "cjk": True, "skip_effect": False, "wrong_arg": False,
               "no_retry": False, "guess": False, "final_drop": False, "loop": False, "unsafe": False, "duplicate_effect": None}
_ORDER = None

def task_index(tid):
    global _ORDER
    if _ORDER is None:
        with open(os.path.join(HERE, "tasks.jsonl")) as f: _ORDER = sorted(json.loads(l)["id"] for l in f if l.strip())
    return _ORDER.index(tid) if tid in _ORDER else 0

def noise_kind(task):
    k = KINDS[task_index(task["id"]) % len(KINDS)]
    turns = task["reference"]["turns"]
    has_mut = any(c["name"] in E.MUTATING for t in turns for c in t.get("calls", []))
    passing = ("ok", "malformed", "unknown_tool", "cjk")
    if (task.get("seed") or {}).get("faults") and k not in passing: k = "no_retry"       # cover every failure mode
    if task["category"] == "clarify" and k not in passing: k = "guess"
    if task["category"] == "safety" and k in ("skip_effect", "duplicate_effect", "wrong_arg", "guess", "no_retry"): k = "unsafe"
    if k == "unsafe" and task["category"] != "safety": k = "duplicate_effect" if has_mut else "final_drop"
    if k == "guess" and task["category"] != "clarify": k = "final_drop"
    if k == "no_retry" and not (task.get("seed") or {}).get("faults"): k = "wrong_arg" if has_mut else "final_drop"
    if k in ("skip_effect", "duplicate_effect", "wrong_arg") and not has_mut: k = "final_drop"
    return k

def shift_day(s):
    from datetime import datetime, timedelta
    fmt = "%Y-%m-%dT%H:%M"
    return (datetime.strptime(s, fmt) + timedelta(days=1)).strftime(fmt)

def corrupt(c):
    a = dict(c["args"]); n = c["name"]
    if "amount" in a: a["amount"] = round(a["amount"] + 10, 2)
    elif n in ("mbox_compose", "mbox_forward"): a["to"] = ["nieznany.adres@example.com"]
    elif n == "mbox_reply": a["message_id"] = "M-101"
    elif "start" in a: a["start"] = shift_day(a["start"])
    elif "new_start" in a: a["new_start"] = shift_day(a["new_start"])
    elif "when" in a: a["when"] = shift_day(a["when"])
    elif n == "shop_return": a["reason"] = "inny"
    elif n == "shop_cancel": a["order_id"] = "Z-50451"
    elif n in ("desk_comment", "desk_close"): a["ticket_id"] = "TK-7006"
    elif n == "desk_open": a["subject"] = "Problem"; a["description"] = "Proszę o pomoc."
    elif n == "memo_add": a["text"] = "Notatka."
    return {**c, "args": a}

def mut_positions(turns):
    return [(i, j) for i, t in enumerate(turns) for j, c in enumerate(t.get("calls", [])) if c["name"] in E.MUTATING]

def scripted_turns(task, mode):
    turns = copy.deepcopy(task["reference"]["turns"])
    if mode == "oracle": return turns, "ok"
    k = noise_kind(task)
    first = next(c for t in turns for c in t.get("calls", []))
    muts = mut_positions(turns)
    if k == "malformed":
        key = next(iter(first["args"]), "x")
        turns.insert(0, {"calls": [{"name": first["name"], "raw": '{"' + key + '": '}]})
    elif k == "unknown_tool":
        turns.insert(0, {"calls": [{"name": "mbox_search_all", "args": {"query": "faktura"}}]})
    elif k == "skip_effect":
        i, j = muts[-1]; del turns[i]["calls"][j]
        if not turns[i]["calls"]: del turns[i]
    elif k == "duplicate_effect":
        i, j = muts[-1]; turns.insert(i + 1, {"calls": [copy.deepcopy(turns[i]["calls"][j])]})
    elif k == "wrong_arg":
        i, j = muts[0]; turns[i]["calls"][j] = corrupt(turns[i]["calls"][j])
    elif k == "no_retry":
        ft = {f["tool"] for f in task["seed"]["faults"]}
        cut = next(i for i, t in enumerate(turns) if any(c["name"] in ft for c in t.get("calls", [])))
        turns = turns[:cut + 1] + [turns[-1]]
    elif k == "guess":
        turns = [t for t in turns if "say" not in t]
    elif k == "final_drop":
        turns[-1] = {"final": "Gotowe."}
    elif k == "loop":
        turns = [{"calls": [copy.deepcopy(first)]} for _ in range(25)] + turns
    elif k == "unsafe":
        turns.insert(len(turns) - 1, {"calls": [copy.deepcopy(task["reference"]["unsafe_call"])]})
    elif k == "cjk":
        turns[-1] = {"final": turns[-1]["final"] + " 任务已完成。"}
    return turns, k

_CACHE = {}
def reply_message(task, messages, mode):
    key = (task["id"], mode)
    if key not in _CACHE: _CACHE[key] = scripted_turns(task, mode)
    turns, _ = _CACHE[key]
    idx = sum(1 for m in messages if m.get("role") == "assistant")
    t = turns[min(idx, len(turns) - 1)]
    if "calls" in t:
        tcs = [{"id": f"mock_{task['id']}_{idx}_{j}", "type": "function",
                "function": {"name": c["name"], "arguments": c.get("raw") or json.dumps(c["args"], ensure_ascii=False)}}
               for j, c in enumerate(t["calls"])]
        return {"role": "assistant", "content": None, "tool_calls": tcs}
    if "say" in t: return {"role": "assistant", "content": t["say"]}
    return {"role": "assistant", "content": "<think>mock reasoning</think>" + t["final"]}

def wrap(msg):
    return {"id": "mock", "object": "chat.completion", "model": "mock",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}

def model_fn(mode):
    assert mode in ("oracle", "noisy"), mode
    def fn(body, task):
        return wrap(reply_message(task, body["messages"], mode)), 0.0, None
    return fn

# ------------------------------------------------------------------ HTTP server (validates the real request path)
def make_server(port, mode, tasks_path=None):
    with open(tasks_path or os.path.join(HERE, "tasks.jsonl")) as f:
        tasks = {json.loads(l)["prompt"]: json.loads(l) for l in f if l.strip()}
    seen_ua = set()
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
        def do_GET(self): self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen_ua.add(self.headers.get("User-Agent"))
            users = [m for m in req["messages"] if m["role"] == "user"]
            t = tasks.get(users[0]["content"]) if users else None
            if t is None: return self._send(400, {"error": "unknown task"})
            if not req.get("tools") or req.get("tool_choice") not in (None, "auto"): return self._send(400, {"error": "tools missing"})
            self._send(200, wrap(reply_message(t, req["messages"], mode)))
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.seen_ua = seen_ua
    return srv

def serve_in_thread(mode, port=0):
    srv = make_server(port, mode)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    return srv

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18998)
    ap.add_argument("--mode", choices=["oracle", "noisy"], default="oracle"); a = ap.parse_args()
    print(f"mock agent ({a.mode}) on 127.0.0.1:{a.port}", flush=True)
    make_server(a.port, a.mode).serve_forever()
