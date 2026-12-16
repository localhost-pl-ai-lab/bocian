"""LLMzSzŁ (amu-cai/llmzszl-dataset: CKE exams, 4-choice) against an OpenAI-compatible server; same prompt for every
model, temperature 0, each model with its own default chat template ("factory" behaviour, no extra system prompt).
Modes: direct (answer letter only) | cot (think step by step in the answer) | think (model's own thinking mode).
Usage: reason_eval.py --base URL --model NAME --tag TAG --subset math|matura|school|prof2k|all [--mode direct] [--conc 64]
Writes OUT_DIR/TAG.jsonl (one row per question) and prints accuracy per subset/type."""
import argparse, json, random, re, collections, time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True)
ap.add_argument('--subset', default='all'); ap.add_argument('--mode', default='direct', choices=['direct', 'cot', 'think'])
ap.add_argument('--conc', type=int, default=64); ap.add_argument('--data', default='./data/llmzszl-test.jsonl')
ap.add_argument('--out', default='./out'); ap.add_argument('--extra', default='{}', help='JSON merged into the request')
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.data)]
for i, r in enumerate(rows): r['i'] = i
def pick(sub):
    if sub == 'math': return [r for r in rows if r['name'] == 'Matematyka']
    if sub == 'matura': return [r for r in rows if r['type'] == 'Egzaminy Maturalne']
    if sub == 'school': return [r for r in rows if r['type'] in ('Egzaminy Gimnazjalne', 'Egzaminy Ósmoklasisty')]
    if sub == 'prof2k':
        p = [r for r in rows if r['type'] == 'Egzaminy Zawodowe']; random.Random(0).shuffle(p); return p[:2000]
    return rows
qs = pick(a.subset)
L = 'ABCDEF'
TAIL = {'direct': 'Odpowiedz wyłącznie literą poprawnej odpowiedzi.',
        'cot': 'Rozwiąż krok po kroku, a w ostatniej linii napisz: „Odpowiedź: X”, gdzie X to litera poprawnej odpowiedzi.',
        'think': 'W ostatniej linii napisz: „Odpowiedź: X”, gdzie X to litera poprawnej odpowiedzi.'}[a.mode]
def prompt(r):
    opts = '\n'.join(f'{L[k]}. {t}' for k, t in enumerate(r['answers']))
    return f"Pytanie egzaminacyjne ({r['type']}, {r['name']}, {r['year']}).\n\n{r['question']}\n\n{opts}\n\n{TAIL}"
def parse(text, n):
    t = re.sub(r'<think>.*?</think>', '', text or '', flags=re.S).strip()
    m = re.findall(r'Odpowied[źz]\s*[:：]?\s*\**\s*\(?([A-F])\b', t)
    if m: return L.index(m[-1])
    m = re.match(r'\W*\(?([A-F])\b', t)
    if m: return L.index(m.group(1))
    m = re.findall(r'\b([A-F])\b', t[-40:])
    return L.index(m[-1]) if m else -1
extra = json.loads(a.extra)
mt = {'direct': 16, 'cot': 2048, 'think': 8192}[a.mode]
def one(r):
    body = {'model': a.model, 'messages': [{'role': 'user', 'content': prompt(r)}], 'temperature': 0, 'max_tokens': mt}
    body.update(extra)
    for attempt in range(3):
        try:
            req = urllib.request.Request(a.base + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
            res = json.load(urllib.request.urlopen(req, timeout=1800))
            msg = res['choices'][0]['message']; text = (msg.get('content') or '')
            p = parse(text, len(r['answers']))
            return {'i': r['i'], 'type': r['type'], 'name': r['name'], 'gold': r['correct_answer_index'], 'pred': p,
                    'ok': p == r['correct_answer_index'], 'toks': res.get('usage', {}).get('completion_tokens'), 'text': text[-400:]}
        except Exception as e:
            err = str(e); time.sleep(5)
    return {'i': r['i'], 'type': r['type'], 'name': r['name'], 'gold': r['correct_answer_index'], 'pred': -1, 'ok': False, 'err': err}
import os
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
with ThreadPoolExecutor(a.conc) as ex:
    res = list(ex.map(one, qs))
with open(f'{a.out}/{a.tag}.jsonl', 'w') as f:
    for r in res: f.write(json.dumps(r, ensure_ascii=False) + '\n')
by = collections.defaultdict(lambda: [0, 0])
for r in res:
    for k in ('ALL', r['type']): by[k][0] += r['ok']; by[k][1] += 1
summary = {k: {'acc': round(100 * v[0] / v[1], 2), 'n': v[1]} for k, v in by.items()}
summary['unparsed'] = sum(r['pred'] == -1 for r in res); summary['sec'] = round(time.time() - t0)
print(json.dumps({'tag': a.tag, 'subset': a.subset, 'mode': a.mode, **summary}, ensure_ascii=False))
