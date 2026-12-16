#!/usr/bin/env python3
"""Offline mock of an OpenAI-compatible /v1/chat/completions server, for validating run_agent_bench.py.

  python3 mock_server.py --port 18999 --mode oracle   # answers every task with its reference trajectory (expect 100%)
  python3 mock_server.py --port 18999 --mode noisy    # deterministically injects typical failure modes per task

It identifies the task from the conversation (first user message + number of user messages) and the agent step
from the number of assistant messages after the task's own history. Not a model; never used for real scoring.
"""
import argparse, hashlib, json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

def canon(m):
    """Concrete value that satisfies matcher m (oracle)."""
    if not isinstance(m, dict): return m
    k = next(x for x in m if x != "tol"); a = m[k]
    if k in ("text", "city", "email", "digits", "date", "time", "datetime", "eq"): return a
    if k == "num": return a
    if k == "bool": return a
    if k in ("contains",): return " ".join(a)
    if k == "contains_any": return a[0]
    if k in ("one_of", "all"): return canon(a[0])
    if k == "optional": return canon(a)
    if k == "any": return "x"
    if k == "expr_value": return str(a)
    raise ValueError(f"no canonical value for {m}; give ref_args")

def ref_args(c):
    out = {}
    for key, m in c["args"].items():
        if isinstance(m, dict) and ("optional" in m) and key not in c.get("ref_args", {}): continue
        out[key] = c.get("ref_args", {}).get(key, None) if key in c.get("ref_args", {}) else canon(m)
    return out

def corrupt(args):
    """Typical model mistake: inflected city (locative), date shifted, or number off by one."""
    args = dict(args)
    for k in ("city", "from_city", "to_city", "origin", "destination"):
        if isinstance(args.get(k), str): args[k] = args[k] + "ie"; return args
    for k in ("date", "start", "datetime"):
        if isinstance(args.get(k), str) and args[k][:4].isdigit(): args[k] = args[k].replace("2026-12-1", "2026-12-2", 1).replace("2026-12-0", "2026-12-2", 1); return args
    for k, v in args.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool): args[k] = v + 1; return args
    for k, v in args.items():
        if isinstance(v, str): args[k] = "x" + v; return args
    return args

def load(tasks_path):
    idx = {}
    for line in open(tasks_path):
        t = json.loads(line)
        users = [m for m in t["messages"] if m["role"] == "user"]
        idx[(users[0]["content"], len(users))] = t
    return idx

def noise_kind(tid):
    kinds = ["ok", "invalid_args", "hallucinated_tool", "raw_markup", "wrong_value", "sequential", "prose_json", "retry"]
    return kinds[int(hashlib.md5(tid.encode()).hexdigest(), 16) % len(kinds)]

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        H.seen_ua.add(self.headers.get("User-Agent"))
        msgs = req["messages"]
        users = [m for m in msgs if m["role"] == "user"]
        t = H.tasks.get((users[0]["content"], len(users)))
        if t is None: return self._send(400, {"error": "unknown task"})
        step = sum(m["role"] == "assistant" for m in msgs) - sum(m["role"] == "assistant" for m in t["messages"])
        calls = t["expected"].get("calls", [])
        groups = sorted({c["step"] for c in calls})
        kind = noise_kind(t["id"]) if H.mode == "noisy" else "ok"
        if kind == "retry" and calls:
            if step == 0:   # wrong first attempt, then the correct trajectory
                c = sorted(calls, key=lambda x: x["step"])[0]
                return self._reply(req, {"role": "assistant", "content": None, "tool_calls": [{"id": "mock_retry", "type": "function",
                                   "function": {"name": c["name"], "arguments": json.dumps(corrupt(ref_args(c)), ensure_ascii=False)}}]})
            step -= 1
        if t["category"] == "parallel" and kind == "sequential":
            groups = list(range(len(calls))); calls = [dict(c, step=i) for i, c in enumerate(calls)]
        msg = {"role": "assistant", "content": None}
        if step < len(groups):
            tcs = []
            for i, c in enumerate(x for x in calls if x["step"] == groups[step]):
                args = ref_args(c); name = c["name"]; raw = json.dumps(args, ensure_ascii=False)
                if kind == "invalid_args" and step == 0 and i == 0: raw = raw[:-1] + ",}"
                if kind == "hallucinated_tool" and step == 0 and i == 0: name = name + "_v2"
                if kind == "wrong_value" and step == 0 and i == 0:
                    args = corrupt(args); raw = json.dumps(args, ensure_ascii=False)
                if kind == "raw_markup" and step == 0:
                    msg["content"] = f'<tool_call>{{"name": "{name}", "arguments": {raw}}}</tool_call>'; tcs = []; break
                tcs.append({"id": f"mock_{t['id']}_{step}_{i}", "type": "function", "function": {"name": name, "arguments": raw}})
            if tcs: msg["tool_calls"] = tcs
        else:
            final = t["reference"]["final"]
            if t["category"] == "json" and kind == "prose_json": final = "Oto wynik:\n" + final
            if t["category"] in ("no_tool", "clarify") and kind == "hallucinated_tool" and step == 0:
                fname = (t["expected"].get("forbid") or [t["tools"][0]["function"]["name"]])[0] if t["tools"] else None
                if fname:
                    msg["tool_calls"] = [{"id": "mock_x", "type": "function", "function": {"name": fname, "arguments": "{}"}}]
                    final = None
            msg["content"] = "<think>mock</think>" + final if final is not None else None
        self._reply(req, msg)

    def _reply(self, req, msg):
        time.sleep(0.002)
        self._send(200, {"id": "x", "object": "chat.completion", "model": req.get("model"),
                         "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18999)
    ap.add_argument("--mode", choices=["oracle", "noisy"], default="oracle")
    ap.add_argument("--tasks", default=os.path.join(HERE, "tasks.jsonl")); a = ap.parse_args()
    H.tasks, H.mode, H.seen_ua = load(a.tasks), a.mode, set()
    print(f"mock ({a.mode}) on :{a.port}, {len(H.tasks)} tasks", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
