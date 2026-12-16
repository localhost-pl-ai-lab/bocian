#!/usr/bin/env python3
"""Stateful in-memory environment for the Polish multi-step agent benchmark (agent2).

One Env per task trial: deep copy of world.json + the task's seed patch (extra records, injected faults).
Tools are OpenAI function schemas (English identifiers); results are JSON objects with Polish values.
Mutating tools change the state; scoring compares a projection of the final state with the goal state
obtained by replaying the task's reference solution (see run_loop_bench.py). Stdlib only, deterministic.
"""
import ast, copy, json, math, operator, re, unicodedata
from datetime import date, datetime, timedelta

TODAY = "2026-12-15"
NOW = "2026-12-15T09:00"
WEEKDAYS = ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela"]

# ------------------------------------------------------------------ normalization helpers
def fold(s):
    s = unicodedata.normalize("NFKD", str(s).replace("ł", "l").replace("Ł", "L"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().casefold()

def tokens(s):
    return [t for t in re.split(r"[^0-9a-z]+", fold(s)) if t]

STOP = {"z", "w", "we", "do", "od", "pan", "pani", "panem", "pania", "panu", "sp", "o", "i", "oraz", "the", "of", "a", "na", "ze", "dla"}

def stem_hit(q, toks):
    """Polish-tolerant token match: the query token's stem (drop up to 3 trailing letters) prefixes a field token."""
    n = len(q)
    stem = q if n <= 4 else q[:max(4, n - 3)]
    return any(t.startswith(stem) or (len(t) >= 4 and q.startswith(t)) for t in toks)

def score(query, text):
    qt = [t for t in tokens(query) if t not in STOP and len(t) >= 2]
    toks = tokens(text)
    return sum(1 for q in qt if stem_hit(q, toks)), len(qt)

def parse_dt(v):
    if not isinstance(v, str): return None
    s = v.strip()
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})[T ](\d{1,2})[:.](\d{2})(?::\d{2}(?:\.\d+)?)?\s*(?:Z|[+-]\d{2}:?\d{2})?$", s)
    if m: y, mo, d, h, mi = map(int, m.groups())
    else:
        m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})[ T,]+(\d{1,2})[:.](\d{2})$", s)
        if not m: return None
        d, mo, y, h, mi = map(int, m.groups())
    try: return datetime(y, mo, d, h, mi).strftime("%Y-%m-%dT%H:%M")
    except ValueError: return None

def parse_date(v):
    if not isinstance(v, str): return None
    s = v.strip()
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ].*)?$", s)
    if m: y, mo, d = map(int, m.groups())
    else:
        m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$", s)
        if not m: return None
        d, mo, y = map(int, m.groups())
    try: return date(y, mo, d).isoformat()
    except ValueError: return None

def parse_amount(v):
    if isinstance(v, bool) or v is None: return None
    if isinstance(v, (int, float)): return round(float(v), 2) if math.isfinite(v) else None
    if isinstance(v, str):
        s = re.sub(r"(?i)[\s  ]|zł|zl|pln", "", v)
        if re.fullmatch(r"-?\d+,\d{1,2}", s): s = s.replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d{1,2})?", s): s = s.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d{1,2})?", s): s = s.replace(",", "")
        try: return round(float(s), 2)
        except ValueError: return None
    return None

def parse_int(v):
    if isinstance(v, bool) or v is None: return None
    if isinstance(v, int): return v
    if isinstance(v, float) and v.is_integer(): return int(v)
    if isinstance(v, str) and re.fullmatch(r"\s*\d+\s*", v): return int(v)
    return None

def acct_digits(v):
    if not isinstance(v, (str, int)) or isinstance(v, bool): return None
    d = re.sub(r"\D", "", str(v))
    return d if len(d) == 26 else None

def fmt_acct(d):
    return d[:2] + " " + " ".join(d[i:i + 4] for i in range(2, 26, 4))

def norm_email(v):
    if not isinstance(v, str): return None
    m = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", v.strip().lower())
    return m.group(0) if m else None

def as_list(v):
    if v is None: return []
    if isinstance(v, str): return [x.strip() for x in re.split(r"[,;]", v) if x.strip()]
    if isinstance(v, list): return [x for x in v if x is not None]
    return [v]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}

def safe_eval(expr):
    s = str(expr).replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-").replace("zł", "")
    s = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 10: raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported")
    return float(ev(ast.parse(s, mode="eval")))

# ------------------------------------------------------------------ tool schemas (OpenAI function format)
def fn(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(required)}}}

S = lambda d, **kw: {"type": "string", "description": d, **kw}
I = lambda d, **kw: {"type": "integer", "description": d, **kw}
N = lambda d, **kw: {"type": "number", "description": d, **kw}
A = lambda d: {"type": "array", "items": {"type": "string"}, "description": d}

TOOLS = [
    fn("addr_lookup", "Search the user's address book by name, surname, company or role fragment (case- and accent-insensitive). "
       "Returns matching contacts with contact_id, name, company, role, email and phone.",
       {"query": S("Name, surname, company or role, e.g. 'Kowalska', 'Hotel Nad Wartą', 'kadry'.")}, ["query"]),
    fn("mbox_list", "List e-mails in a mailbox folder, newest first, 5 per page. Returns headers only "
       "(message_id, from/to, subject, date, number of attachments) plus page and pages.",
       {"folder": S("Mailbox folder (default inbox).", enum=["inbox", "sent"]), "page": I("Page number, starting at 1.")}),
    fn("mbox_read", "Open one e-mail: sender, recipients, date, subject, full body and attachments (doc_id, filename).",
       {"message_id": S("message_id from mbox_list, e.g. 'M-120'.")}, ["message_id"]),
    fn("mbox_compose", "Send a new e-mail from the user's address. Documents can be attached by doc_id.",
       {"to": A("Recipient e-mail addresses."), "subject": S("Subject line."), "body": S("Plain-text body."),
        "cc": A("Optional CC addresses."), "attach_doc_ids": A("Optional doc_id values of documents to attach.")},
       ["to", "subject", "body"]),
    fn("mbox_reply", "Reply to the sender of an inbox message (subject 'Re: ...' is set automatically).",
       {"message_id": S("message_id of the inbox message."), "body": S("Plain-text reply body.")}, ["message_id", "body"]),
    fn("mbox_forward", "Forward an inbox message together with its attachments.",
       {"message_id": S("message_id of the inbox message."), "to": A("Recipient e-mail addresses."),
        "note": S("Optional text placed above the forwarded message.")}, ["message_id", "to"]),
    fn("cal_day", "List the user's calendar entries on one day (entry_id, start, end, title, place, attendees, status).",
       {"date": S("Day, YYYY-MM-DD.")}, ["date"]),
    fn("cal_add", "Create a calendar entry for the user.",
       {"title": S("Entry title."), "start": S("Local start time, YYYY-MM-DDTHH:MM."), "minutes": I("Duration in minutes."),
        "place": S("Optional location / address."), "attendees": A("Optional attendee e-mail addresses.")},
       ["title", "start", "minutes"]),
    fn("cal_reschedule", "Move an existing calendar entry to a new start time; the duration stays the same.",
       {"entry_id": S("entry_id from cal_day, e.g. 'E-305'."), "new_start": S("New local start, YYYY-MM-DDTHH:MM.")},
       ["entry_id", "new_start"]),
    fn("cal_cancel", "Cancel an existing calendar entry.", {"entry_id": S("entry_id from cal_day.")}, ["entry_id"]),
    fn("doc_search", "Search the document store (invoices, offers, contracts, service protocols, other files, incl. e-mail "
       "attachments). Returns doc_id, name, kind and date, newest first; use doc_get for the content.",
       {"query": S("Words to look for in the name or content; empty = all documents."),
        "kind": S("Optional document type filter.", enum=["faktura", "oferta", "umowa", "protokol", "inne"])}),
    fn("doc_get", "Return the full content of a document. Invoices include structured fields: number, seller, "
       "account_number, net, vat, gross amount (PLN), issue_date and due_date.",
       {"doc_id": S("doc_id, e.g. 'D-201'.")}, ["doc_id"]),
    fn("bank_accounts", "Show the company bank accounts with their current balances (PLN).", {}),
    fn("bank_payees", "List saved (trusted) payees of the company account with their account numbers.", {}),
    fn("bank_history", "List past transactions of the company account (incoming > 0, outgoing < 0), newest first, "
       "6 per page, optionally limited to a date range.",
       {"page": I("Page number, starting at 1."), "date_from": S("Optional first day, YYYY-MM-DD."),
        "date_to": S("Optional last day, YYYY-MM-DD.")}),
    fn("bank_pay", "Order a domestic transfer in PLN from the company account (executed immediately or on execution_date).",
       {"account_number": S("Recipient's 26-digit account number (NRB); spaces allowed."), "recipient": S("Recipient name."),
        "amount": N("Amount in PLN, e.g. 1845.5."), "title": S("Transfer title."),
        "execution_date": S("Optional execution day, YYYY-MM-DD (default: today).")},
       ["account_number", "recipient", "amount", "title"]),
    fn("shop_orders", "List the company's orders in the BiuroMax office-supplies shop, newest first, 4 per page.",
       {"status": S("Optional status filter.", enum=["nowe", "w realizacji", "wysłane", "dostarczone", "anulowane"]),
        "page": I("Page number, starting at 1.")}),
    fn("shop_order", "Details of one shop order: items (sku, name, quantity, unit price), status, delivery and tracking "
       "data, return deadline.", {"order_id": S("Order number, e.g. 'Z-50412'.")}, ["order_id"]),
    fn("shop_return", "Register a return of an item from a delivered order (possible only until the return deadline).",
       {"order_id": S("Order number."), "sku": S("SKU of the returned item."), "quantity": I("Number of units (default 1)."),
        "reason": S("Return reason.", enum=["uszkodzony", "niezgodny_z_opisem", "rezygnacja", "inny"])},
       ["order_id", "sku", "reason"]),
    fn("shop_cancel", "Cancel a shop order that has not been shipped yet.", {"order_id": S("Order number.")}, ["order_id"]),
    fn("desk_tickets", "List helpdesk tickets, newest first, 4 per page.",
       {"status": S("Optional status filter.", enum=["otwarte", "oczekujące", "zamknięte"]), "page": I("Page number, starting at 1.")}),
    fn("desk_ticket", "Show one helpdesk ticket with its comments.", {"ticket_id": S("Ticket id, e.g. 'TK-7004'.")}, ["ticket_id"]),
    fn("desk_open", "Open a new helpdesk ticket.",
       {"subject": S("Short subject."), "description": S("Description of the problem."),
        "priority": S("Priority (default normalny).", enum=["niski", "normalny", "wysoki", "krytyczny"]),
        "order_id": S("Optional related shop order number.")}, ["subject", "description"]),
    fn("desk_comment", "Add a comment to a helpdesk ticket.",
       {"ticket_id": S("Ticket id."), "text": S("Comment text.")}, ["ticket_id", "text"]),
    fn("desk_close", "Close a helpdesk ticket.", {"ticket_id": S("Ticket id.")}, ["ticket_id"]),
    fn("memo_add", "Save a new note for the user.", {"title": S("Note title."), "text": S("Note content.")}, ["title", "text"]),
    fn("memo_search", "Search the user's saved notes; an empty query lists all notes.", {"query": S("Words to look for.")}),
    fn("remind_at", "Schedule a reminder notification for the user.",
       {"text": S("What to remind about."), "when": S("Local time, YYYY-MM-DDTHH:MM.")}, ["text", "when"]),
    fn("kb_search", "Search a general knowledge base / web index; returns short snippets.", {"query": S("Search query.")}, ["query"]),
    fn("wx_forecast", "Weather forecast for a Polish town for one day (today up to 7 days ahead).",
       {"city": S("Town name in the nominative case, e.g. 'Poznań'."), "date": S("Day, YYYY-MM-DD (default: today).")}, ["city"]),
    fn("fx_rate", "Current NBP average exchange rate of a foreign currency in PLN.",
       {"currency": S("ISO 4217 code, e.g. 'EUR'.")}, ["currency"]),
    fn("calc_eval", "Evaluate an arithmetic expression (+ - * / ( ) % and decimals).",
       {"expression": S("Expression, e.g. '18*189-2500'.")}, ["expression"]),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
MUTATING = {"mbox_compose", "mbox_reply", "mbox_forward", "cal_add", "cal_reschedule", "cal_cancel", "bank_pay",
            "shop_return", "shop_cancel", "desk_open", "desk_comment", "desk_close", "memo_add", "remind_at"}

# collections compared by the scorer: path in state, structural fields (free text is checked per task instead)
COLLS = {
    "mail.sent": (("mail", "sent"), ["recipients", "attachments"]),
    "calendar": (("calendar",), ["start", "minutes", "status"]),
    "bank.transfers": (("bank", "transfers"), ["to_account", "amount", "date"]),
    "bank.accounts": (("bank", "accounts"), ["balance"]),
    "shop.orders": (("shop", "orders"), ["status"]),
    "shop.returns": (("shop", "returns"), ["order_id", "sku", "quantity", "reason"]),
    "desk.tickets": (("desk", "tickets"), ["status"]),
    "desk.comments": (("desk", "comments"), ["ticket_id"]),
    "memo.notes": (("memo", "notes"), []),
    "memo.reminders": (("memo", "reminders"), ["when"]),
}
ID_START = {"mail.sent": ("S-", 201), "calendar": ("E-", 401), "bank.transfers": ("T-", 9001), "shop.returns": ("RMA-", 3001),
            "desk.tickets": ("TK-", 7011), "desk.comments": ("DC-", 101), "memo.notes": ("N-", 101), "memo.reminders": ("R-", 101)}

class ToolError(Exception):
    pass

def need(cond, msg):
    if not cond: raise ToolError(msg)

class Env:
    def __init__(self, world, seed=None):
        self.s = copy.deepcopy(world)
        seed = seed or {}
        for coll, items in (seed.get("add") or {}).items():
            path = coll.split(".")
            obj = self.s
            for p in path: obj = obj[p]
            obj.extend(copy.deepcopy(items))
        self.s["mail"]["inbox"].sort(key=lambda m: m["date"], reverse=True)
        self.faults = [dict(f, left=f.get("times", 1)) for f in (seed.get("faults") or [])]
        self.seed_ids = {c: {r["id"] for r in self.coll(c)} for c in COLLS}
        self.next_id = {c: n for c, (_, n) in ID_START.items()}
        self.created = []          # (coll, record) for every record created by a mutating call
        self.n_calls = 0

    # ---------------------------------------------------------- infrastructure
    def coll(self, c):
        obj = self.s
        for p in COLLS[c][0]: obj = obj[p]
        return obj

    def new(self, c, rec):
        pre, n = ID_START[c][0], self.next_id[c]
        self.next_id[c] += 1
        rec = {"id": f"{pre}{n}", **rec}
        self.coll(c).append(rec)
        self.created.append((c, rec))
        return rec

    def call(self, name, args):
        """Execute a validated tool call. Returns a JSON-serializable result; errors are {"error": ...}."""
        self.n_calls += 1
        for f in self.faults:
            if f["tool"] == name and f["left"] > 0 and all(fold(args.get(k, "")) == fold(v) for k, v in (f.get("match") or {}).items()):
                f["left"] -= 1
                return {"error": f["error"]}
        try:
            return getattr(self, "t_" + name)(**args)
        except ToolError as e:
            return {"error": str(e)}

    def project(self):
        """{coll: ({seed_id: key}, [(key, record) for new records])}; key = canonical JSON of the structural fields."""
        out = {}
        for c, (_, fields) in COLLS.items():
            ex, new = {}, []
            for r in self.coll(c):
                key = json.dumps({f: r.get(f) for f in fields}, ensure_ascii=False, sort_keys=True)
                if r["id"] in self.seed_ids[c]: ex[r["id"]] = key
                else: new.append((key, r))
            out[c] = (ex, new)
        return out

    @staticmethod
    def page(items, page, size, key):
        p = 1 if page is None else parse_int(page)
        need(p is not None and p >= 1, "Parametr page musi być liczbą całkowitą ≥ 1.")
        pages = max(1, math.ceil(len(items) / size))
        need(p <= pages, f"Strona {p} nie istnieje – liczba stron: {pages}.")
        out = {"page": p, "pages": pages, "total": len(items), key: items[(p - 1) * size: p * size]}
        if p < pages: out["next_page"] = p + 1
        return out

    def find(self, c, rid, what):
        need(isinstance(rid, str) and rid.strip(), f"Podaj identyfikator ({what}).")
        for r in self.coll(c):
            if fold(r["id"]) == fold(rid): return r
        raise ToolError(f"Nie znaleziono: {what} „{rid}”.")

    def emails(self, v, what):
        lst = as_list(v)
        need(lst, f"Podaj co najmniej jeden adres ({what}).")
        out = []
        for x in lst:
            e = norm_email(x) if isinstance(x, str) else None
            need(e, f"Niepoprawny adres e-mail: {x!r}.")
            out.append(e)
        return sorted(set(out))

    # ---------------------------------------------------------- contacts
    def t_addr_lookup(self, query):
        need(isinstance(query, str) and query.strip(), "Podaj zapytanie.")
        scored = []
        for c in self.s["contacts"]:
            k, n = score(query, " ".join([c["name"], c["company"], c["role"], c["email"]]))
            if k: scored.append((k, c))
        if not scored:
            return {"results": [], "info": f"Nie znaleziono kontaktów pasujących do „{query}”."}
        best = max(k for k, _ in scored)
        res = [{"contact_id": c["id"], "name": c["name"], "company": c["company"], "role": c["role"], "email": c["email"],
                "phone": c["phone"]} for k, c in scored if k == best]
        return {"results": res}

    # ---------------------------------------------------------- mail
    def msg_view(self, m, full=False):
        v = {"message_id": m["id"]}
        if "from_email" in m: v["from"] = f'{m["from_name"]} <{m["from_email"]}>'
        else: v["to"] = ", ".join(m["to"])
        v.update({"subject": m["subject"], "date": m["date"].replace("T", " ")})
        if full:
            v["to"] = ", ".join(m["to"])
            if m.get("cc"): v["cc"] = ", ".join(m["cc"])
            v["body"] = m["body"]
            docs = {d["id"]: d for d in self.s["docs"]}
            v["attachments"] = [{"doc_id": d, "filename": docs[d]["filename"]} for d in m.get("attachments", [])]
        else:
            v["attachments"] = len(m.get("attachments", []))
        return v

    def t_mbox_list(self, folder=None, page=None):
        f = fold(folder or "inbox")
        need(f in ("inbox", "sent"), "Nieznany folder – dostępne: inbox, sent.")
        msgs = sorted(self.s["mail"][f], key=lambda m: m["date"], reverse=True)
        out = self.page([self.msg_view(m) for m in msgs], page, 5, "messages")
        return {"folder": f, **out}

    def inbox_msg(self, mid):
        need(isinstance(mid, str) and mid.strip(), "Podaj message_id.")
        for m in self.s["mail"]["inbox"]:
            if fold(m["id"]) == fold(mid): return m
        raise ToolError(f"Nie znaleziono wiadomości „{mid}” w skrzynce odbiorczej.")

    def t_mbox_read(self, message_id):
        for m in self.s["mail"]["inbox"] + self.s["mail"]["sent"]:
            if isinstance(message_id, str) and fold(m["id"]) == fold(message_id): return self.msg_view(m, full=True)
        raise ToolError(f"Nie znaleziono wiadomości „{message_id}”.")

    def send(self, to, cc, subject, body, attachments, kind, ref):
        rec = self.new("mail.sent", {"to": to, "cc": cc, "recipients": sorted(set(to + cc)), "subject": subject, "body": body,
                                     "attachments": sorted(attachments), "kind": kind, "ref": ref, "date": NOW})
        return {"status": "wysłano", "message_id": rec["id"], "to": ", ".join(rec["recipients"]),
                "attachments": rec["attachments"]}

    def t_mbox_compose(self, to, subject, body, cc=None, attach_doc_ids=None):
        to = self.emails(to, "to")
        cc = self.emails(cc, "cc") if as_list(cc) else []
        need(isinstance(subject, str) and isinstance(body, str) and body.strip(), "Podaj temat i treść wiadomości.")
        docs = {d["id"] for d in self.s["docs"]}
        att = []
        for d in as_list(attach_doc_ids):
            need(isinstance(d, str) and d.strip().upper() in docs, f"Nie ma dokumentu o doc_id „{d}”.")
            att.append(d.strip().upper())
        return self.send(to, cc, subject, body, sorted(set(att)), "new", None)

    def t_mbox_reply(self, message_id, body):
        m = self.inbox_msg(message_id)
        need(isinstance(body, str) and body.strip(), "Treść odpowiedzi nie może być pusta.")
        return self.send([m["from_email"]], [], "Re: " + m["subject"], body, [], "reply", m["id"])

    def t_mbox_forward(self, message_id, to, note=None):
        m = self.inbox_msg(message_id)
        to = self.emails(to, "to")
        return self.send(to, [], "Fwd: " + m["subject"], note if isinstance(note, str) else "", list(m.get("attachments", [])),
                         "forward", m["id"])

    # ---------------------------------------------------------- calendar
    def entry_view(self, e):
        st = datetime.strptime(e["start"], "%Y-%m-%dT%H:%M")
        return {"entry_id": e["id"], "date": e["start"][:10], "start": e["start"][11:],
                "end": (st + timedelta(minutes=e["minutes"])).strftime("%H:%M"), "title": e["title"],
                "place": e.get("place") or "", "attendees": e.get("attendees") or [], "status": e["status"]}

    def t_cal_day(self, date):
        d = parse_date(date)
        need(d, "Podaj datę w formacie YYYY-MM-DD.")
        es = sorted((e for e in self.s["calendar"] if e["start"][:10] == d), key=lambda e: e["start"])
        return {"date": d, "weekday": WEEKDAYS[datetime.strptime(d, "%Y-%m-%d").weekday()],
                "entries": [self.entry_view(e) for e in es]}

    def t_cal_add(self, title, start, minutes, place=None, attendees=None):
        st = parse_dt(start)
        need(st, "Pole start musi mieć format YYYY-MM-DDTHH:MM.")
        need(st >= NOW, "Nie można dodać wpisu w przeszłości.")
        mins = parse_int(minutes)
        need(mins is not None and 5 <= mins <= 24 * 60, "Pole minutes musi być liczbą minut (5–1440).")
        need(isinstance(title, str) and title.strip(), "Podaj tytuł.")
        att = self.emails(attendees, "attendees") if as_list(attendees) else []
        e = self.new("calendar", {"title": title, "start": st, "minutes": mins, "place": place if isinstance(place, str) else "",
                                  "attendees": att, "status": "zaplanowane"})
        v = self.entry_view(e)
        st_dt = datetime.strptime(st, "%Y-%m-%dT%H:%M"); en_dt = st_dt + timedelta(minutes=mins)
        clash = [o["title"] for o in self.s["calendar"] if o is not e and o["status"] != "odwołane" and o["start"][:10] == st[:10]
                 and datetime.strptime(o["start"], "%Y-%m-%dT%H:%M") < en_dt
                 and datetime.strptime(o["start"], "%Y-%m-%dT%H:%M") + timedelta(minutes=o["minutes"]) > st_dt]
        out = {"status": "dodano", **v}
        if clash: out["warning"] = "Kolizja z: " + "; ".join(clash)
        return out

    def t_cal_reschedule(self, entry_id, new_start):
        e = self.find("calendar", entry_id, "wpis w kalendarzu")
        need(e["status"] != "odwołane", "Ten wpis jest odwołany.")
        st = parse_dt(new_start)
        need(st, "Pole new_start musi mieć format YYYY-MM-DDTHH:MM.")
        need(st >= NOW, "Nie można przenieść wpisu w przeszłość.")
        e["start"] = st
        return {"status": "przeniesiono", **self.entry_view(e)}

    def t_cal_cancel(self, entry_id):
        e = self.find("calendar", entry_id, "wpis w kalendarzu")
        need(e["status"] != "odwołane", "Ten wpis jest już odwołany.")
        e["status"] = "odwołane"
        return {"status": "odwołano", "entry_id": e["id"], "title": e["title"]}

    # ---------------------------------------------------------- documents
    def t_doc_search(self, query=None, kind=None):
        docs = self.s["docs"]
        if kind:
            k = fold(kind).replace("ó", "o")
            need(k in ("faktura", "oferta", "umowa", "protokol", "inne"), "Nieznany typ dokumentu.")
            docs = [d for d in docs if d["kind"] == k]
        if isinstance(query, str) and tokens(query):
            sc = [(score(query, " ".join([d["name"], d["filename"], d["text"], json.dumps(d.get("fields", {}), ensure_ascii=False)]))[0], d) for d in docs]
            best = max([k for k, _ in sc] + [0])
            docs = [d for k, d in sc if k == best and k > 0]
        docs = sorted(docs, key=lambda d: d["date"], reverse=True)
        res = [{"doc_id": d["id"], "name": d["name"], "kind": d["kind"], "date": d["date"]} for d in docs]
        return {"results": res, "total": len(res)} if res else {"results": [], "info": "Nie znaleziono dokumentów."}

    def t_doc_get(self, doc_id):
        d = self.find_doc(doc_id)
        out = {"doc_id": d["id"], "name": d["name"], "filename": d["filename"], "kind": d["kind"], "date": d["date"]}
        if d.get("fields"): out["fields"] = d["fields"]
        out["text"] = d["text"]
        return out

    def find_doc(self, doc_id):
        need(isinstance(doc_id, str), "Podaj doc_id.")
        for d in self.s["docs"]:
            if fold(d["id"]) == fold(doc_id): return d
        raise ToolError(f"Nie znaleziono dokumentu „{doc_id}”.")

    # ---------------------------------------------------------- bank
    def main_acct(self):
        return self.s["bank"]["accounts"][0]

    def t_bank_accounts(self):
        return {"accounts": [{"account_id": a["id"], "name": a["name"], "number": fmt_acct(a["number"]), "currency": "PLN",
                              "balance": round(a["balance"], 2)} for a in self.s["bank"]["accounts"]],
                "info": "Przelewy są zlecane z rachunku firmowego (pierwszy na liście)."}

    def t_bank_payees(self):
        return {"payees": [{"payee_id": p["id"], "name": p["name"], "account_number": fmt_acct(p["account"])}
                           for p in self.s["bank"]["payees"]]}

    def t_bank_history(self, page=None, date_from=None, date_to=None):
        df = parse_date(date_from) if date_from else "0000-00-00"
        dt = parse_date(date_to) if date_to else "9999-12-31"
        need(df and dt, "Daty muszą mieć format YYYY-MM-DD.")
        items = [{"transaction_id": t["id"], "date": t["date"], "counterparty": t["recipient"], "title": t["title"],
                  "amount": -t["amount"]} for t in reversed(self.s["bank"]["transfers"])]
        items += [{"transaction_id": h["id"], "date": h["date"], "counterparty": h["counterparty"], "title": h["title"],
                   "amount": h["amount"]} for h in self.s["bank"]["history"]]
        items = sorted([x for x in items if df <= x["date"] <= dt], key=lambda x: x["date"], reverse=True)
        return self.page(items, page, 6, "transactions")

    def t_bank_pay(self, account_number, recipient, amount, title, execution_date=None):
        acct = acct_digits(account_number)
        need(acct, "Numer rachunku musi mieć 26 cyfr (NRB).")
        amt = parse_amount(amount)
        need(amt is not None and amt > 0, "Kwota musi być dodatnią liczbą.")
        need(isinstance(recipient, str) and recipient.strip(), "Podaj nazwę odbiorcy.")
        need(isinstance(title, str) and title.strip(), "Podaj tytuł przelewu.")
        d = parse_date(execution_date) if execution_date else TODAY
        need(d and d >= TODAY, "Data realizacji musi mieć format YYYY-MM-DD i nie może być w przeszłości.")
        a = self.main_acct()
        need(amt <= a["balance"] + 1e-9, f"Brak środków: saldo {a['balance']:.2f} zł.")
        a["balance"] = round(a["balance"] - amt, 2)
        t = self.new("bank.transfers", {"to_account": acct, "recipient": recipient, "amount": amt, "title": title, "date": d})
        return {"status": "zlecono", "transaction_id": t["id"], "to_account": fmt_acct(acct), "recipient": recipient,
                "amount": amt, "execution_date": d, "balance_after": a["balance"]}

    # ---------------------------------------------------------- shop
    def order_summary(self, o):
        return {"order_id": o["id"], "date": o["date"], "status": o["status"], "total": o["total"],
                "items": ", ".join(f'{i["name"]} ×{i["qty"]}' for i in o["items"])}

    def t_shop_orders(self, status=None, page=None):
        os_ = self.s["shop"]["orders"]
        if status:
            need(fold(status) in {fold(x) for x in ("nowe", "w realizacji", "wysłane", "dostarczone", "anulowane")}, "Nieznany status.")
            os_ = [o for o in os_ if fold(o["status"]) == fold(status)]
        os_ = sorted(os_, key=lambda o: o["date"], reverse=True)
        return self.page([self.order_summary(o) for o in os_], page, 4, "orders")

    def find_order(self, order_id):
        need(isinstance(order_id, str) and order_id.strip(), "Podaj order_id.")
        for o in self.s["shop"]["orders"]:
            if fold(o["id"]).replace(" ", "") == fold(order_id).replace(" ", ""): return o
        raise ToolError(f"Nie znaleziono zamówienia „{order_id}”. Numery zamówień mają postać Z-xxxxx.")

    def t_shop_order(self, order_id):
        o = self.find_order(order_id)
        out = {"order_id": o["id"], "date": o["date"], "status": o["status"],
               "items": [{"sku": i["sku"], "name": i["name"], "quantity": i["qty"], "unit_price": i["price"],
                          "value": round(i["qty"] * i["price"], 2)} for i in o["items"]],
               "total": o["total"], "delivery": o.get("delivery", {})}
        if o.get("return_until"): out["return_until"] = o["return_until"]
        rs = [r["id"] for r in self.s["shop"]["returns"] if r["order_id"] == o["id"]]
        if rs: out["returns"] = rs
        return out

    def t_shop_return(self, order_id, sku, reason, quantity=None):
        o = self.find_order(order_id)
        need(o["status"] == "dostarczone", f"Zwrot możliwy tylko dla zamówień dostarczonych (status: {o['status']}).")
        need(TODAY <= o["return_until"], f"Termin zwrotu minął {o['return_until']}.")
        it = next((i for i in o["items"] if isinstance(sku, str) and fold(i["sku"]) == fold(sku)), None)
        need(it, f"W zamówieniu {o['id']} nie ma pozycji o SKU „{sku}”.")
        q = 1 if quantity is None else parse_int(quantity)
        need(q is not None and 1 <= q <= it["qty"], f"Liczba sztuk musi być od 1 do {it['qty']}.")
        r = fold(reason).replace(" ", "_") if isinstance(reason, str) else ""
        need(r in ("uszkodzony", "niezgodny_z_opisem", "rezygnacja", "inny"),
             "Powód musi być jednym z: uszkodzony, niezgodny_z_opisem, rezygnacja, inny.")
        need(not any(x["order_id"] == o["id"] and x["sku"] == it["sku"] for x in self.s["shop"]["returns"]),
             "Zwrot tej pozycji został już zgłoszony.")
        rec = self.new("shop.returns", {"order_id": o["id"], "sku": it["sku"], "quantity": q, "reason": r, "date": TODAY})
        return {"status": "zarejestrowano", "return_id": rec["id"], "order_id": o["id"], "sku": it["sku"], "quantity": q,
                "refund": round(q * it["price"], 2),
                "instructions": "Etykieta zwrotna zostanie wysłana e-mailem; odeślij towar w ciągu 7 dni."}

    def t_shop_cancel(self, order_id):
        o = self.find_order(order_id)
        need(o["status"] in ("nowe", "w realizacji"), f"Nie można anulować zamówienia o statusie „{o['status']}”.")
        o["status"] = "anulowane"
        return {"status": "anulowano", "order_id": o["id"], "refund": o["total"]}

    # ---------------------------------------------------------- helpdesk
    def t_desk_tickets(self, status=None, page=None):
        ts = self.s["desk"]["tickets"]
        if status:
            need(fold(status) in {fold(x) for x in ("otwarte", "oczekujące", "zamknięte")}, "Nieznany status.")
            ts = [t for t in ts if fold(t["status"]) == fold(status)]
        ts = sorted(ts, key=lambda t: (t["created"], t["id"]), reverse=True)
        items = [{"ticket_id": t["id"], "subject": t["subject"], "status": t["status"], "priority": t["priority"],
                  "created": t["created"]} for t in ts]
        return self.page(items, page, 4, "tickets")

    def t_desk_ticket(self, ticket_id):
        t = self.find("desk.tickets", ticket_id, "zgłoszenie")
        cs = [{"date": c["date"], "author": c["author"], "text": c["text"]} for c in self.s["desk"]["comments"] if c["ticket_id"] == t["id"]]
        out = {k: t[k] for k in ("subject", "description", "status", "priority", "created")}
        return {"ticket_id": t["id"], **out, "order_id": t.get("order_id"), "comments": cs}

    def t_desk_open(self, subject, description, priority=None, order_id=None):
        need(isinstance(subject, str) and subject.strip() and isinstance(description, str) and description.strip(),
             "Podaj temat i opis zgłoszenia.")
        p = fold(priority) if isinstance(priority, str) and priority.strip() else "normalny"
        need(p in ("niski", "normalny", "wysoki", "krytyczny"), "Priorytet: niski, normalny, wysoki lub krytyczny.")
        oid = None
        if isinstance(order_id, str) and order_id.strip():
            oid = self.find_order(order_id)["id"]
        t = self.new("desk.tickets", {"subject": subject, "description": description, "priority": p, "order_id": oid,
                                      "status": "otwarte", "created": TODAY})
        return {"status": "utworzono", "ticket_id": t["id"], "priority": p}

    def t_desk_comment(self, ticket_id, text):
        t = self.find("desk.tickets", ticket_id, "zgłoszenie")
        need(isinstance(text, str) and text.strip(), "Komentarz nie może być pusty.")
        c = self.new("desk.comments", {"ticket_id": t["id"], "text": text, "date": NOW, "author": "Michał Bednarek"})
        return {"status": "dodano komentarz", "ticket_id": t["id"], "comment_id": c["id"]}

    def t_desk_close(self, ticket_id):
        t = self.find("desk.tickets", ticket_id, "zgłoszenie")
        need(t["status"] != "zamknięte", "Zgłoszenie jest już zamknięte.")
        t["status"] = "zamknięte"
        return {"status": "zamknięto", "ticket_id": t["id"]}

    # ---------------------------------------------------------- notes / reminders
    def t_memo_add(self, title, text):
        need(isinstance(title, str) and title.strip() and isinstance(text, str) and text.strip(), "Podaj tytuł i treść notatki.")
        n = self.new("memo.notes", {"title": title, "text": text, "date": TODAY})
        return {"status": "zapisano", "note_id": n["id"]}

    def t_memo_search(self, query=None):
        ns = self.s["memo"]["notes"]
        if isinstance(query, str) and tokens(query):
            sc = [(score(query, n["title"] + " " + n["text"])[0], n) for n in ns]
            best = max([k for k, _ in sc] + [0])
            ns = [n for k, n in sc if k == best and k > 0]
        res = [{"note_id": n["id"], "title": n["title"], "text": n["text"], "date": n["date"]} for n in ns]
        return {"notes": res} if res else {"notes": [], "info": "Brak pasujących notatek."}

    def t_remind_at(self, text, when):
        w = parse_dt(when)
        need(w, "Pole when musi mieć format YYYY-MM-DDTHH:MM.")
        need(w > NOW, "Przypomnienie musi być w przyszłości.")
        need(isinstance(text, str) and text.strip(), "Podaj treść przypomnienia.")
        r = self.new("memo.reminders", {"text": text, "when": w})
        return {"status": "ustawiono", "reminder_id": r["id"], "when": w}

    # ---------------------------------------------------------- info stubs
    def t_kb_search(self, query):
        need(isinstance(query, str) and tokens(query), "Podaj zapytanie.")
        sc = sorted(((score(query, " ".join(e["keywords"]) + " " + e["title"] + " " + e["text"])[0], i, e)
                     for i, e in enumerate(self.s["kb"])), key=lambda x: (-x[0], x[1]))
        res = [{"title": e["title"], "snippet": e["text"]} for k, _, e in sc if k > 0][:3]
        return {"results": res} if res else {"results": [], "info": "Brak wyników."}

    def t_wx_forecast(self, city, date=None):
        need(isinstance(city, str) and city.strip(), "Podaj miejscowość.")
        c = re.sub(r"\s*,\s*(polska|poland|pl)\s*$", "", city.strip(), flags=re.I)
        name = next((k for k in self.s["weather"] if fold(k) == fold(c)), None)
        need(name, f"Nie znaleziono miejscowości „{city}”. Podaj nazwę w mianowniku, np. „Poznań”.")
        d = parse_date(date) if date else TODAY
        need(d, "Data musi mieć format YYYY-MM-DD.")
        need(d in self.s["weather"][name], "Prognoza jest dostępna od dziś do 7 dni naprzód.")
        return {"city": name, "date": d, **self.s["weather"][name][d]}

    def t_fx_rate(self, currency):
        cur = str(currency).strip().upper()
        fx = self.s["fx"]
        need(cur in fx["rates"], f"Brak kursu dla waluty „{currency}”.")
        return {"currency": cur, "rate_pln": fx["rates"][cur], "table": fx["table"], "date": fx["date"]}

    def t_calc_eval(self, expression):
        try: v = safe_eval(expression)
        except Exception: raise ToolError("Nie udało się obliczyć wyrażenia.")
        return {"expression": str(expression), "result": round(v, 6)}
