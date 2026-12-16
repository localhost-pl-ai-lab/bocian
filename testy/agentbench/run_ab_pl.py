#!/usr/bin/env python3
"""AgentBench OS/DB (THUDM), Polish version: a module of AgentBench-PL.

This runner evaluates any OpenAI-compatible chat endpoint with tool calling on the OS (os_interaction, 144 tasks)
and DB (dbbench, 288 tasks) splits. It runs AgentBench's own task workers in-process: OSInteraction and DBBenchTask
from AgentBench/src (FC version, commit d1e4a10), the agentrl-worker docker environment controller, and its local state
driver. Containers are the upstream ones: local-os/{default,packages,ubuntu} built from ./docker, and mysql:8. They are
created on a private docker network called "agentbench_pl", and the runner deletes them at exit. No AgentRL controller
and no redis are needed.

Polish mode (--lang pl, the default) uses data_pl/ (Polish task texts; gold answers, scripts and tables unchanged) and
swaps the fixed English harness strings (system prompts, message prefixes, tool descriptions) for Polish ones. This is
done at the session layer, so the task logic and the scoring are upstream code. --lang en runs the original English data
through the same pipeline, as a baseline.

Examples:
  # local vLLM / SGLang server
  .venv/bin/python run_ab_pl.py --split both --base-url http://localhost:8000/v1 --model bocian --out runs/bocian_pl
  # OpenRouter (key read from a file, never from argv)
  .venv/bin/python run_ab_pl.py --split os --limit 5 --openrouter --model deepseek/deepseek-v4.1-flash-1017 --out runs/smoke
"""
import argparse
import asyncio
import collections
import json
import logging
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
AB = os.path.join(HERE, "AgentBench")
sys.path.insert(0, AB)

from agentrl.worker.task import Session  # noqa: E402
from agentrl.worker.typings import AgentCancelledException, AgentOutput, SampleStatus  # noqa: E402

NETWORK = "agentbench_pl"
OS_GROUPS = [1, 2, 3, 4, 5, 6, 7]

# ---------------------------------------------------------------- Polish harness strings
OS_SYS_EN = """You are an assistant that will act like a person. I will play the role of a Linux (Ubuntu) operating system.
Your goal is to implement the operations required by me or answer the questions proposed by me.
For each of your turns, you should first think about what you should do, and then call exactly one of the provided tools according to the situation.
If you think the output is too long, I will truncate it. The truncated output is not complete. You have to deal with the truncating problem by yourself.
Attention, your bash code should not contain any input operation. Once again, you should use one tool in each turn, and should not respond without function calling.
Note that if you think the task has been finished, or there is some message missing to completely complete the task, you should respond with calling the function "finish_action", as no additional information will be provided.
Also, note that if you have gotten the answer to the question, you should call the "answer_action" tool instead of simply writing your answer in your response.
Your answers should be exact and precise (for example, a single number), do not answer with full sentences or phrases.
Always use a tool provided instead of simply responding with content."""

OS_SYS_PL = """Jesteś asystentem, który działa jak człowiek. Ja odgrywam rolę systemu operacyjnego Linux (Ubuntu).
Twoim celem jest wykonanie operacji, o które proszę, albo odpowiedź na zadane przeze mnie pytania.
W każdej turze najpierw zastanów się, co należy zrobić, a potem wywołaj dokładnie jedno z udostępnionych narzędzi, odpowiednio do sytuacji.
Jeśli wynik będzie za długi, obetnę go. Obcięty wynik nie jest kompletny i z obcinaniem musisz poradzić sobie sam.
Uwaga: twój kod bash nie może zawierać żadnych operacji wczytywania danych od użytkownika. Jeszcze raz: w każdej turze użyj jednego narzędzia i nie odpowiadaj bez wywołania funkcji.
Jeśli uważasz, że zadanie zostało wykonane albo że brakuje informacji potrzebnych do jego pełnego wykonania, wywołaj funkcję "finish_action", bo żadne dodatkowe informacje nie zostaną podane.
Jeśli znasz już odpowiedź na pytanie, wywołaj narzędzie "answer_action", zamiast po prostu napisać odpowiedź w wiadomości.
Twoje odpowiedzi muszą być dokładne i precyzyjne (na przykład pojedyncza liczba); nie odpowiadaj pełnymi zdaniami ani frazami.
Zawsze używaj udostępnionego narzędzia, zamiast odpowiadać samym tekstem."""

DB_SYS_PL = """Zadam ci pytanie, a ty pomożesz mi obsłużyć bazę danych MySQL za pomocą SQL, żeby na nie odpowiedzieć.
Wyjaśnij mi problem i swoje rozwiązanie oraz zapisz swój tok rozumowania.
Po dokładnym przemyśleniu i wyjaśnieniu w każdej turze możesz wykonać operację albo udzielić odpowiedzi, używając jednego z dwóch udostępnionych narzędzi.
Jeśli chcesz wykonać zapytanie SQL, użyj funkcji `execute_sql`. Twoje zapytanie SQL powinno być w jednej linii.
Za każdym razem możesz wykonać tylko jedno polecenie SQL. Wykonam tylko polecenie z pierwszego bloku kodu SQL. Za każdym razem, gdy napiszesz zapytanie SQL, wykonam je i przekażę ci wynik.
Jeśli skończyłeś operacje i chcesz zatwierdzić ostateczną odpowiedź, użyj funkcji `commit_final_answer`.
NIE używaj tego narzędzia, jeśli nie jesteś pewien odpowiedzi. Oczekuję trafnej i poprawnej odpowiedzi.
Twoja odpowiedź musi być dokładna. Musi być identyczna z poprawną odpowiedzią.
Jeśli pytanie dotyczy modyfikacji bazy danych, to po wykonaniu operacji pole odpowiedzi może zawierać cokolwiek.
Jeśli twoja odpowiedź nie pasuje do żadnego z opisanych wzorców, zostanie od razu oceniona jako BŁĘDNA.
Zawsze używaj udostępnionych narzędzi do przekazania odpowiedzi. Uważaj, żeby nie wpisywać jej w polu treści (content).
Na wejściu dostaniesz surową odpowiedź MySQL i musisz ją przetworzyć samodzielnie."""

# exact replacements (whole message content) and prefix replacements, applied to system/user/tool messages
PL_EXACT = {
    OS_SYS_EN: OS_SYS_PL,
    "No executable tool calls found. Please call a tool instead":
        "Nie znaleziono wywołania narzędzia. Wywołaj narzędzie.",
    "Invalid function call. Please call a tool instead":
        "Nieprawidłowe wywołanie funkcji. Wywołaj jedno z narzędzi.",
    "Invalid function call. Please call a tool instead.":
        "Nieprawidłowe wywołanie funkcji. Wywołaj jedno z narzędzi.",
    "The output of the OS is empty.": "Wynik z systemu jest pusty.",
    "Internal error: No tool calls found despite finish reason.":
        "Błąd: nie znaleziono wywołania narzędzia. Użyj jednego z narzędzi.",
    "No response from database.": "Brak odpowiedzi z bazy danych.",
    "Error: SQL execution timed out.": "Błąd: przekroczono limit czasu wykonania SQL.",
    "Error: Failed to parse tool call. Tool call format is incorrect.":
        "Błąd: nie udało się odczytać wywołania narzędzia. Format wywołania jest niepoprawny.",
}
PL_PREFIX = [
    ("Now, I will start a new problem in a new OS. My problem is:\n\n",
     "Teraz zaczynam nowe zadanie w nowym systemie. Moje zadanie:\n\n"),
    ("The output of the OS:\n\n", "Wynik z systemu:\n\n"),
]
PL_REPLACE = [  # inside message bodies
    ("\n[truncated because the output is too long]", "\n[obcięto, bo wynik jest za długi]"),
    ("Evidence about the question: ", "Dodatkowe informacje do pytania: "),
    ("Additional table information about the question: ", "Informacje o tabeli: "),
    ("Question: ", "Pytanie: "),
]

TOOLS_PL_DESC = {
    "bash_action": ("Wykonuje kod bash, aby przeprowadzić operację w środowisku Linux.",
                    {"script": "Skrypt bash do wykonania."}),
    "finish_action": ("Sygnalizuje, że zadanie zostało wykonane albo że do jego wykonania potrzeba dodatkowych informacji.",
                      {"thought": "Uzasadnienie, dlaczego zadanie jest zakończone."}),
    "answer_action": ("Przekazuje odpowiedź na pytanie.", {"answer": "Odpowiedź na pytanie."}),
    "execute_sql": ("Wykonuje podane polecenie SQL na bazie danych i zwraca wynik.",
                    {"query": "Polecenie SQL do wykonania."}),
    "commit_final_answer": ("Zatwierdza ostateczną odpowiedź po zakończeniu wszystkich operacji.",
                            {"answers": "Lista ostatecznych odpowiedzi do zatwierdzenia."}),
}


def localize_tools(tools):
    out = json.loads(json.dumps(tools))
    for t in out:
        f = t["function"]
        d, params = TOOLS_PL_DESC[f["name"]]
        f["description"] = d
        for k, v in params.items():
            f["parameters"]["properties"][k]["description"] = v
    return out


def localize_text(s, db_sys_en):
    if s == db_sys_en:
        return DB_SYS_PL
    if s in PL_EXACT:
        return PL_EXACT[s]
    for a, b in PL_PREFIX:
        if s.startswith(a):
            s = b + s[len(a):]
    for a, b in PL_REPLACE:
        s = s.replace(a, b)
    return s


# ---------------------------------------------------------------- agent
class Agent:
    def __init__(self, args):
        from openai import AsyncOpenAI
        key = "EMPTY"
        if args.api_key_file:
            key = open(os.path.expanduser(args.api_key_file)).read().strip()
        elif os.environ.get("OPENAI_API_KEY"):
            key = os.environ["OPENAI_API_KEY"]
        self.client = AsyncOpenAI(base_url=args.base_url, api_key=key, timeout=args.timeout,
                                  default_headers={"User-Agent": "bocian-eval/1.0"}, max_retries=0)
        self.model = args.model
        self.extra = json.loads(args.extra_body) if args.extra_body else {}
        self.temperature = args.temperature
        self.max_tokens = args.max_tokens
        self.cost = 0.0
        self.calls = 0
        self.usage = collections.Counter()

    async def __call__(self, messages, tools):
        last = None
        for attempt in range(4):
            try:
                r = await self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools, temperature=self.temperature,
                    max_tokens=self.max_tokens, extra_body=self.extra or None)
                self.calls += 1
                u = r.usage.model_dump() if r.usage else {}
                self.cost += float(u.get("cost") or 0)
                self.usage["prompt_tokens"] += u.get("prompt_tokens") or 0
                self.usage["completion_tokens"] += u.get("completion_tokens") or 0
                m = r.choices[0].message
                msg = {"role": "assistant", "content": m.content or ""}
                if m.tool_calls:
                    tc = m.tool_calls[0]  # the OS worker answers only the first call; keep history consistent
                    msg["tool_calls"] = [{"id": tc.id or f"call_{int(time.time()*1000)}", "type": "function",
                                          "function": {"name": tc.function.name,
                                                       "arguments": tc.function.arguments or "{}"}}]
                return msg
            except Exception as e:  # network / 5xx / rate limit
                last = e
                await asyncio.sleep(2 * (attempt + 1) ** 2)
        raise RuntimeError(f"agent API failed: {last!r}"[:500])


class OracleOS:
    """Environment self-test for OS: runs the upstream example script, then answers with its output (or the match answer)."""

    def __init__(self, task):
        self.task = task

    def for_index(self, index):
        cfg = self.task.problem_configs[index]["config"]
        state = {"step": 0}

        async def act(messages, tools):
            state["step"] += 1
            cid = f"call_{index}_{state['step']}"
            if cfg.match and "answer" in cfg.match:
                fn, a = "answer_action", {"answer": cfg.match["answer"]}
            elif state["step"] == 1 and cfg.example_script and cfg.example_script[0] == "bash":
                fn, a = "bash_action", {"script": cfg.example_script[1]}
            elif cfg.example_script:
                out = messages[-1]["content"] if messages and messages[-1]["role"] == "tool" else ""
                for p in ("The output of the OS:\n\n", "Wynik z systemu:\n\n"):
                    out = out[len(p):] if out.startswith(p) else out
                fn, a = "answer_action", {"answer": out.strip()}
            else:
                fn, a = "finish_action", {"thought": "oracle: no example"}
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": fn, "arguments": json.dumps(a)}}]}
        return act


class LocalSession(Session):
    """agentrl Session driven in-process: each env action() calls the agent directly; Polish localization on inject."""

    def __init__(self, sid, agent_fn, tools, lang, db_sys_en):
        super().__init__(sid)
        self.agent_fn = agent_fn
        self.tools = tools
        self.lang = lang
        self.db_sys_en = db_sys_en
        self.rounds = 0

    def inject(self, item):
        if isinstance(item, list):
            for x in item:
                self.inject(x)
            return
        if self.lang == "pl" and isinstance(item, dict) and item.get("role") in ("system", "user", "tool") \
                and isinstance(item.get("content"), str):
            item = dict(item)
            item["content"] = localize_text(item["content"], self.db_sys_en)
        super().inject(item)

    def messages(self):
        return [m for m in self.history if isinstance(m, dict)]

    async def action(self, *injection):
        self.inject(list(injection))
        self.rounds += 1
        try:
            msg = await self.agent_fn(self.messages(), self.tools)
        except Exception as e:
            self.agent_error = repr(e)[:500]
            raise AgentCancelledException(str(e)[:200])
        self.history.append(msg)
        return AgentOutput(messages=[msg])


# ---------------------------------------------------------------- tasks
def load_yaml(name):
    import yaml
    return yaml.safe_load(open(os.path.join(AB, "configs", "tasks", name)))


def ensure_network():
    r = subprocess.run(["docker", "network", "inspect", NETWORK], capture_output=True)
    if r.returncode != 0:
        subprocess.run(["docker", "network", "create", "--driver", "bridge", NETWORK], check=True, capture_output=True)


def patch_mysql_small(mem_mb):
    """Upstream mysql flags assume a big server (32G buffer pool). Shrink it for a shared box."""
    from src.server.tasks.dbbench import environment as dbe
    orig = dbe.DBBenchEnvironmentDelegation.create_docker_container

    async def small(self, attrs, subtype):
        attrs = await orig(self, attrs, subtype)
        repl = {"--innodb_buffer_pool_size": "128M", "--innodb_buffer_pool_instances": "1",
                "--innodb_log_file_size": "48M", "--innodb_log_buffer_size": "8M", "--max_connections": "200",
                "--table_open_cache": "2000", "--performance_schema": "OFF", "--thread_cache_size": "16"}
        cmd = []
        for c in attrs.get("Cmd", []):
            k = c.split("=")[0]
            cmd.append(f"{k}={repl[k]}" if k in repl else c)
        attrs["Cmd"] = cmd
        attrs["HostConfig"]["Memory"] = mem_mb * 1024 * 1024
        attrs["HostConfig"]["MemorySwap"] = mem_mb * 1024 * 1024
        attrs["HostConfig"]["Tmpfs"] = {"/var/lib/mysql": "rw,uid=999,gid=999,mode=1750,size=512m"}
        return attrs
    dbe.DBBenchEnvironmentDelegation.create_docker_container = small


def patch_multiline_shell():
    """Upstream bug fix (on by default; --upstream-shell disables it). The FC docker driver types the agent's script into an
    interactive bash and reads only up to the FIRST prompt. A multi-line script (for example one starting with
    '#!/bin/bash') therefore returns an empty output, and later turns receive stale output. We send every script as
    one line, `eval "$(printf %s <base64> | base64 -d)"`, followed by an `echo <marker>` line. It runs in the same
    persistent shell, so cwd, variables and `su` carry over as upstream, and we read until the marker is printed. The echo of the typed line is
    dropped, as upstream drops its first chunk."""
    import base64
    import uuid
    from agentrl.worker.environment import docker as dk

    async def execute_shell(self, environment_id, command, timeout=30):
        if environment_id not in self._shells:
            await self.create_shell(environment_id)
        stream = self._shells[environment_id]
        h = uuid.uuid4().hex[:10]
        marker = f"__ABPL_{h}__".encode()
        b64 = base64.b64encode(command.encode("utf-8")).decode()
        # the marker is split in the typed line, so only the printed one matches
        # marker on its own line: also works when the script switches the shell (su - jack): the new shell prints it
        typed_echo = f'echo "__ABPL_""{h}__"'
        line = f'eval "$(printf %s {b64} | base64 -d)"\n{typed_echo}\n'
        await stream.write_in(line.encode())

        async def read_until_marker():
            data = bytearray()
            while True:
                message = await stream.read_out()
                if message is None:
                    break
                data.extend(message.data)
                i = data.find(marker)
                if i >= 0 and data.find(b"\n", i) >= 0:
                    return bytes(data[:i])
            return bytes(data)

        raw = await asyncio.wait_for(read_until_marker(), timeout)
        nl = raw.find(b"\n")
        raw = raw[nl + 1:] if nl >= 0 else b""
        # drop the echoed marker line; the prompt before it is removed by the upstream prompt regex in Container.execute
        return raw.replace(typed_echo.encode() + b"\r\n", b"").replace(typed_echo.encode(), b"")

    dk.DockerEnvironmentController.execute_shell = execute_shell


def build_os_task(lang, concurrency):
    from src.server.tasks.os_interaction import OSInteraction
    cfg = load_yaml("os.yaml")["default"]["parameters"]
    root = os.path.join(HERE, "data_pl") if lang == "pl" else os.path.join(AB, "data")
    files = []
    for g in OS_GROUPS:
        for f in sorted(os.listdir(os.path.join(root, "os_interaction", "data", str(g)))):
            if f.endswith(".json"):
                files.append({"problem_file": os.path.join(root, "os_interaction", "data", str(g), f),
                              "script_dir": os.path.join(AB, "data", "os_interaction", "scripts", str(g)) + "/",
                              "index_prefix": f"std-00{g}-"})
    task = OSInteraction(name=f"os-{lang}", concurrency=concurrency, round_limit=cfg["round_limit"], tools=cfg["tools"],
                         data_config={"files": files, "bk": [], "ignore": []},
                         docker_config={"localhost": "local-os", "directory": os.path.join(HERE, "docker")},
                         env_driver="docker", env_options={"network_name": NETWORK, "state_driver": "local"})
    ids = {}
    for idx, d in task.problem_configs.items():
        rel = os.path.relpath(d["file"], os.path.join(root, "os_interaction", "data"))
        # index within its file
        same = [i for i, x in task.problem_configs.items() if x["file"] == d["file"]]
        ids[idx] = f"{rel}#{same.index(idx)}"
    return task, ids, cfg["tools"]


def build_db_task(lang, concurrency, mysql_mb):
    patch_mysql_small(mysql_mb)
    from src.server.tasks.dbbench import DBBenchTask
    cfg = load_yaml("dbbench.yaml")["default"]["parameters"]
    if lang == "pl":
        data_file = os.path.join(HERE, "data_pl", "dbbench", "standard_pl.jsonl")
    else:
        data_file = os.path.join(HERE, "data_pl", "dbbench", "standard_en_nosqa.jsonl")
    task = DBBenchTask(name=f"dbbench-{lang}", concurrency=concurrency, data_file=data_file, max_round=cfg["max_round"],
                       tools=cfg["tools"], env_driver="docker",
                       env_options={"network_name": NETWORK, "state_driver": "local"})
    ids = {i: (inp.get("ab_id") or f"#{i}") for i, (inp, _) in enumerate(task.dataset)}
    return task, ids, cfg["tools"]


def db_category(t):
    return t if t in ("INSERT", "UPDATE", "DELETE") else "SELECT"


async def run_split(split, args, agent):
    if split == "os":
        if not args.upstream_shell:
            patch_multiline_shell()
        task, ids, tools = build_os_task(args.lang, args.concurrency)
    else:
        task, ids, tools = build_db_task(args.lang, args.concurrency, args.mysql_mb)
    if args.lang == "pl":
        tools = localize_tools(tools)
    from src.server.tasks.dbbench.task import SYSTEM_PROMPT as DB_SYS_EN
    indices = sorted(task.get_indices())
    if args.ids:
        want = set(args.ids.split(","))
        indices = [i for i in indices if ids[i] in want]
    if args.limit:
        if args.spread and len(indices) > args.limit:
            step = len(indices) / args.limit
            indices = [indices[int(k * step)] for k in range(args.limit)]
        else:
            indices = indices[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{split}_{args.lang}.jsonl")
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            try:
                r = json.loads(l)
                if r.get("status") != "agent_error":
                    done[r["index"]] = r
            except Exception:
                pass
    todo = [i for i in indices if i not in done]
    print(f"[{split}/{args.lang}] {len(indices)} selected, {len(todo)} to run, {len(done)} cached", flush=True)
    oracle = OracleOS(task) if args.agent == "oracle" and split == "os" else None
    sem = asyncio.Semaphore(args.concurrency)
    fo = open(out_path, "a")

    async def one(i):
        async with sem:
            fn = oracle.for_index(i) if oracle else agent
            s = LocalSession(i, fn, tools, args.lang, DB_SYS_EN)
            t0 = time.time()
            try:
                res = await asyncio.wait_for(task.start_sample(i, s), args.sample_timeout)
                status, result = res.status.value, res.result or {}
            except asyncio.TimeoutError:
                status, result = "sample_timeout", {}
            except Exception:
                status, result = "runner_error", {"error": traceback.format_exc()[-800:]}
            if getattr(s, "agent_error", None):
                status = "agent_error"
                result = dict(result or {}, agent_error=s.agent_error)
            correct = bool(result.get("result") if split == "os" else result.get("is_correct"))
            rec = {"index": i, "id": ids[i], "split": split, "lang": args.lang, "status": status,
                   "correct": correct and status == SampleStatus.COMPLETED.value, "rounds": s.rounds,
                   "seconds": round(time.time() - t0, 1), "result": result, "messages": s.messages()}
            if split == "db":
                rec["category"] = db_category(task.dataset[i][0]["type"][0])
                rec["source"] = task.dataset[i][0].get("source")
            fo.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fo.flush()
            print(f"  [{split}] {ids[i]:<28} {status:<18} correct={rec['correct']} rounds={s.rounds} "
                  f"{rec['seconds']}s", flush=True)
            return rec

    await asyncio.gather(*[one(i) for i in todo])
    fo.close()
    if getattr(task, "env_controller_background_task", None):
        task.env_controller_background_task.cancel()
    recs = {}
    for l in open(out_path):
        r = json.loads(l)
        if r["index"] in indices:
            recs[r["index"]] = r
    recs = list(recs.values())
    summ = {"split": split, "lang": args.lang, "model": args.model if args.agent == "api" else "oracle",
            "n": len(recs), "correct": sum(r["correct"] for r in recs),
            "acc": round(sum(r["correct"] for r in recs) / max(1, len(recs)), 4),
            "status": dict(collections.Counter(r["status"] for r in recs))}
    if split == "db":
        cats = collections.defaultdict(list)
        for r in recs:
            cats[r["category"]].append(r["correct"])
        summ["by_category"] = {k: {"n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(cats.items())}
        summ["macro_acc"] = round(sum(sum(v) / len(v) for v in cats.values()) / max(1, len(cats)), 4)
    return summ


def cleanup_containers():
    """Delete only containers created by this runner: agentrl-managed AND attached to our private network."""
    r = subprocess.run(["docker", "ps", "-aq", "--filter", "label=agentrl.managed-by=agentrl",
                        "--filter", f"network={NETWORK}"], capture_output=True, text=True)
    ids = r.stdout.split()
    if ids:
        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
    return len(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["os", "db", "both"], default="both")
    ap.add_argument("--lang", choices=["pl", "en"], default="pl")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="default")
    ap.add_argument("--api-key-file", default=None, help="file with the API key (else $OPENAI_API_KEY, else EMPTY)")
    ap.add_argument("--openrouter", action="store_true",
                    help="preset: OpenRouter base URL, key from ~/.config/openrouter.key, "
                         "provider.data_collection=deny, reasoning disabled")
    ap.add_argument("--extra-body", default=None, help="JSON merged into each request body")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--agent", choices=["api", "oracle"], default="api", help="oracle = OS env self-test, no LLM")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--spread", action="store_true", help="with --limit: take items evenly spread over the split")
    ap.add_argument("--ids", default=None, help="comma-separated item ids, e.g. 1/stock.json#0,standard.jsonl#5")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--upstream-shell", action="store_true",
                    help="use the unpatched upstream OS shell reader (multi-line scripts return empty output)")
    ap.add_argument("--sample-timeout", type=float, default=900)
    ap.add_argument("--mysql-mb", type=int, default=1024, help="memory cap of the mysql container")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", time.strftime("%Y%m%d_%H%M%S")))
    args = ap.parse_args()
    if args.openrouter:
        args.base_url = "https://openrouter.ai/api/v1"
        args.api_key_file = args.api_key_file or "~/.config/openrouter.key"
        eb = {"provider": {"data_collection": "deny"}, "reasoning": {"enabled": False}, "usage": {"include": True}}
        eb.update(json.loads(args.extra_body) if args.extra_body else {})
        args.extra_body = json.dumps(eb)
    os.makedirs(args.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        filename=os.path.join(args.out, "worker.log"))
    ensure_network()
    splits = ["os", "db"] if args.split == "both" else [args.split]
    summaries = []
    agent = None

    async def amain():
        nonlocal agent
        agent = Agent(args) if args.agent == "api" else None
        for sp in splits:
            if sp == "db" and args.agent == "oracle":
                print("[db] oracle mode is OS-only; skipping", flush=True)
                continue
            summaries.append(await run_split(sp, args, agent))
    try:
        asyncio.run(amain())
    finally:
        n = cleanup_containers()
        print(f"cleaned {n} containers", flush=True)
    summ = {"summaries": summaries, "agent_calls": agent.calls if agent else 0,
            "cost_usd": round(agent.cost, 4) if agent else 0, "usage": dict(agent.usage) if agent else {},
            "base_url": args.base_url, "model": args.model, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    with open(os.path.join(args.out, f"summary_{args.lang}_{args.split}.json"), "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
