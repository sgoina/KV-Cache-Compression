"""Compare settings on their common items.   cmp.py ROWS.jsonl[,MORE.jsonl] SETTING ... [--by suite|task]"""
import json, math, sys
from collections import defaultdict
args = sys.argv[1:]; by = "suite"
if "--by" in args: i = args.index("--by"); by = args[i + 1]; del args[i:i + 2]
D = defaultdict(dict)
for f in args[0].split(","):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["name"] != "BF16": D[r["name"].split("/")[-1]][r["id"]] = r
names = args[1:]; keep = set.intersection(*[set(D[n]) for n in names]); print(len(keep), "common items")
for n in names:
    R = [D[n][i] for i in keep]; g = defaultdict(list)
    for r in R: g[r[by]].append(r)
    ratio = 147456 * sum(r["tokens"] for r in R) / sum(r["bytes"] for r in R); p = 100 * sum(r["score"] for r in R) / max(1e-9, sum(r["bf16"] for r in R)); w = sum(r["score"] < r["bf16"] - .01 for r in R); b = sum(r["score"] > r["bf16"] + .01 for r in R)
    lost = 100 * (1 - sum(max(0, r["bf16"] - r["score"]) for r in R) / max(1e-9, sum(r["bf16"] for r in R)))
    print(f"{n:6s} {ratio:5.0f}x perf {p:5.1f} losses only {lost:5.1f} worse {w} better {b} same {sum(r['same'] for r in R)} KL {sum(r['kl'] for r in R) / len(R):.3f} geo {math.exp(sum(math.log(r['kl'] + 1e-3) for r in R) / len(R)):.4f} | " + " ".join(f"{s}:{sum(r['score'] - r['bf16'] for r in v):+.1f}/{len(v)}" for s, v in sorted(g.items()) if abs(sum(r["score"] - r["bf16"] for r in v)) > .005))
