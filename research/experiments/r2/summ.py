"""Summarize results.jsonl: per config aggregate ratio, exact-answer count, mean/median KL, mean clipped margin."""
import json, sys, math
from collections import OrderedDict, defaultdict
rows = OrderedDict()
for l in open(".cache/r2/results.jsonl", encoding="utf-8"):
    r = json.loads(l); rows[(r["name"], r["case"])] = r
by = defaultdict(dict)
for (n, c), r in rows.items(): by[n][c] = r
names = sys.argv[1:] or list(by)
full = [n for n in names if n in by]
common = set.intersection(*(set(by[n]) for n in full)) if full else set()
print("common cases", len(common))
raw = lambda r: r["ratio"] * r["bytes"]
for n in full:
    for tag, cs in (("common", common), ("all", set(by[n]))):
        if not cs or (tag == "all" and cs == common): continue
        R = [by[n][c] for c in sorted(cs)]
        print(f"{n:22s} {tag:6s} n={len(R):2d} ratio {sum(map(raw, R)) / sum(r['bytes'] for r in R):7.2f} exact {sum(r['exact'] for r in R):2d} meanKL {sum(r['kl'] for r in R) / len(R):.4f} "
              f"gmKL {math.exp(sum(math.log(max(r['kl'], 1e-5)) for r in R) / len(R)):.4f} klmax {sum(min(r['klmax'], 20) for r in R) / len(R):.3f} agree {sum(r['agree'] for r in R) / len(R):.4f} margin {sum(max(min(r['margin'], 5), -10) for r in R) / len(R):+.2f}")
