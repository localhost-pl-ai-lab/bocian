# Open PL LLM Leaderboard formula: mean over tasks of (score-baseline)/(1-baseline)*100. eq_bench_first_turn excluded (not run).
import json, glob, sys
T = [("polemo2_in","exact_match,score-first",.416,"g"),("polemo2_in_multiple_choice","acc,none",.416,"mc"),("polemo2_out","exact_match,score-first",.368,"g"),
("polemo2_out_multiple_choice","acc,none",.368,"mc"),("polish_8tags_multiple_choice","acc,none",.143,"mc"),("polish_8tags_regex","exact_match,score-first",.143,"g"),
("polish_belebele_mc","acc,none",.279,"mc"),("polish_belebele_regex","exact_match,score-first",.279,"g"),("polish_dyk_multiple_choice","f1,none",.289,"mc"),
("polish_dyk_regex","f1,score-first",.289,"g"),("polish_ppc_multiple_choice","acc,none",.419,"mc"),("polish_ppc_regex","exact_match,score-first",.419,"g"),
("polish_psc_multiple_choice","f1,none",.466,"mc"),("polish_psc_regex","f1,score-first",.466,"g"),("polish_cbd_multiple_choice","f1,none",.149,"mc"),
("polish_cbd_regex","f1,score-first",.149,"g"),("polish_klej_ner_multiple_choice","acc,none",.343,"mc"),("polish_klej_ner_regex","exact_match,score-first",.343,"g"),
("polish_polqa_reranking_multiple_choice","acc,none",.5335588952710677,"mc"),("polish_polqa_open_book","levenshtein,none",0,"g"),
("polish_polqa_closed_book","levenshtein,none",0,"g"),("polish_poquad_open_book","levenshtein,none",0,"g")]
for d in sys.argv[1:]:
    r = {}
    for f in glob.glob(f"{d}/**/*.json", recursive=True):
        try: r.update(json.load(open(f)).get("results", {}))
        except Exception: pass
    vals = {}; miss = []
    for t, m, b, ty in T:
        if t in r and m in r[t]: vals[t] = (r[t][m] * 100, b * 100, ty)
        else: miss.append(t)
    n = lambda s, b: (s - b) / (100 - b) * 100
    avg = sum(n(s, b) for s, b, _ in vals.values()) / len(vals) if vals else 0
    g = [n(s, b) for s, b, ty in vals.values() if ty == "g"]; mc = [n(s, b) for s, b, ty in vals.values() if ty == "mc"]
    print(f"LB {d.rstrip('/').split('/')[-1]} avg_noeq={avg:.2f} g={sum(g)/max(len(g),1):.2f} mc={sum(mc)/max(len(mc),1):.2f} n={len(vals)} missing={miss}")
    print("TASKS " + json.dumps({t: round(v[0], 2) for t, v in vals.items()}))
