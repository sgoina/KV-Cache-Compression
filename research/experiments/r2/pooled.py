"""Settings on the same items over several row files, per data set and pooled, with paired bootstrap.   pooled.py REF ROWS.jsonl[,..] SETTING ...
Later files win for repeated (setting, item). Intervals: 90%, items resampled inside each data set, so the mix stays fixed. REF: setting the others are compared with."""
import json, random, sys
from collections import defaultdict
ref, files, names = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]; D = defaultdict(dict)
for f in files:
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["name"] != "BF16": D[r["name"].split("/")[-1]][r["id"]] = r
ids = sorted(set.intersection(*(set(D[n]) for n in names))); G = defaultdict(list); other = {n: len(set(D[n]) - set(ids)) for n in names}
for i in ids: G[D[ref][i]["suite"]].append(i)
print(len(ids), "common items; not common", other, "sets", {s: len(v) for s, v in sorted(G.items())}); rnd = random.Random(0)
draws = [[rnd.choice(v) for v in G.values() for _ in v] for _ in range(4000)]; thirty = [[rnd.choice(ids) for _ in range(30)] for _ in range(20000)]
perf = lambda n, S: 100 * sum(D[n][i]["score"] for i in S) / max(1e-9, sum(D[n][i]["bf16"] for i in S)); q = lambda v, p: sorted(v)[int(p * len(v))]
base = [perf(ref, S) for S in draws]
for n in names:
    v = [perf(n, S) for S in draws]; d = [a - b for a, b in zip(v, base)]; t = [perf(n, S) for S in thirty]; R = [D[n][i] for i in ids]; assert all(abs(D[n][i]["bf16"] - D[ref][i]["bf16"]) < 1e-6 for i in ids), "different BF16 rows"
    lost = 100 * (1 - sum(max(0, r["bf16"] - r["score"]) for r in R) / sum(r["bf16"] for r in R)); print(f"{n:5s} {147456 * sum(r['tokens'] for r in R) / sum(r['bytes'] for r in R):5.0f}x {perf(n, ids):6.2f} [{q(v, .05):.1f}, {q(v, .95):.1f}] losses only {lost:.1f} worse {sum(r['score'] < r['bf16'] - .01 for r in R)} better {sum(r['score'] > r['bf16'] + .01 for r in R)} | minus {ref} {perf(n, ids) - perf(ref, ids):+.2f} [{q(d, .05):+.1f}, {q(d, .95):+.1f}] | 30 items >=95 {sum(x >= 95 for x in t) / len(t):.2f} >=90 {sum(x >= 90 for x in t) / len(t):.3f}")
    print("     ", " ".join(f"{s}:{perf(n, I):.1f}/{len(I)}" for s, I in sorted(G.items())))
