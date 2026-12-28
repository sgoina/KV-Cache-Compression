"""Chance that a 30-item test ends at or above a mark, by resampling measured items.   risk.py ROWS.jsonl[,..] SETTING ...
Assumes the official items behave like these; it says nothing about how alike the sets are."""
import json, random, sys
from collections import defaultdict
D = defaultdict(dict)
for f in sys.argv[1].split(","):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["name"] != "BF16": D[r["name"].split("/")[-1]][r["id"]] = r
names = sys.argv[2:]; ids = sorted(set.intersection(*(set(D[n]) for n in names))); print(len(ids), "common items")
for sel, w in (("all", lambda r: True), ("4K 8K", lambda r: r["length"] != "16384"), ("16K", lambda r: r["length"] == "16384")):
    I = [i for i in ids if w(D[names[0]][i])]
    if not I: continue
    print(f"-- {sel}: {len(I)} items")
    for n in names:
        R = [D[n][i] for i in I]; rnd = random.Random(0); v = []
        for _ in range(20000): s = [rnd.choice(R) for _ in range(30)]; b = sum(r["bf16"] for r in s); v.append(100 * sum(r["score"] for r in s) / b if b else 100)
        p = 100 * sum(r["score"] for r in R) / sum(r["bf16"] for r in R); print(f"{n:6s} {147456 * sum(r['tokens'] for r in R) / sum(r['bytes'] for r in R):6.0f}x  relative {p:6.2f}  P(>=95) {sum(x >= 95 for x in v) / len(v):.2f}  P(>=90) {sum(x >= 90 for x in v) / len(v):.3f}")
