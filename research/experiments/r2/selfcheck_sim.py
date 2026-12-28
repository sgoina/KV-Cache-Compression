"""Offline: does the self-check (quotation prompts about the document, fields pkl, pbad, pn, pdrop, pq of the rows) choose the right step for every document?
selfcheck_sim.py ROWS.jsonl   settings s<base>, coarse to fine; policy: the coarsest step whose check value is below a threshold, else the finest."""
import json, sys
from collections import defaultdict
D = defaultdict(dict)
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r["name"] != "BF16": D[r["name"].split("/")[-1]][r["id"]] = r
names = [n for n in ("s2", "s0", "s-2", "s-4", "s-7") if n in D]; ids = sorted(set.intersection(*(set(D[n]) for n in names)))
if "ac71" in D: ids = [i for i in ids if i in D["ac71"]] or ids
def show(tag, R):
    base = sum(r["bf16"] for r in R); print(f"{tag:14s} {147456 * sum(r['tokens'] for r in R) / sum(r['bytes'] for r in R):5.0f}x perf {100 * sum(r['score'] for r in R) / base:5.1f} loss-only {100 - 100 * sum(max(0, r['bf16'] - r['score']) for r in R) / base:5.1f} kl {sum(r['kl'] for r in R) / len(R):.3f} pkl {sum(r['pkl'] for r in R) / len(R):.3f} pbad {sum(r['pbad'] for r in R) / sum(r['pn'] for r in R):.4f}")
print(len(ids), "items")
for n in names + [n for n in ("ac71",) if n in D and all(i in D[n] for i in ids)]: show(n, [D[n][i] for i in ids])
rows = [D[n][i] for n in names for i in ids if D[n][i]["bf16"] > .5]; bad = [r for r in rows if r["score"] < r["bf16"] - .1]; good = [r for r in rows if r["score"] >= r["bf16"] - .1]
for f in ("pkl", "pkmax", "pdrop", "frac", "kl"):
    v = lambda r: r["pbad"] / max(1, r["pn"]) if f == "frac" else r[f]
    print(f"AUC {f}: {sum((v(a) > v(b)) + .5 * (v(a) == v(b)) for a in bad for b in good) / max(1, len(bad) * len(good)):.3f}", end="  ")
print(len(bad), "bad rows")
for f, ts in (("pkl", (.3, .2, .15, .1, .07, .05, .03, .02, .01)), ("frac", (.1, .05, .03, .02, .01, 0))):
    for t in ts: show(f"{f}<={t}", [next((D[n][i] for n in names if (D[n][i]["pbad"] / max(1, D[n][i]["pn"]) if f == "frac" else D[n][i][f]) <= t), D[names[-1]][i]) for i in ids])
print("losses by item:")
for i in ids:
    if any(D[n][i]["score"] < D[n][i]["bf16"] - .1 for n in names): print(i[:44].ljust(44), " ".join(f"{D[n][i]['score']:.1f}({D[n][i]['pkl']:.2f},{147456 * D[n][i]['tokens'] / D[n][i]['bytes']:.0f}x)" for n in names + (["ac71"] if "ac71" in D and i in D["ac71"] else [])))
