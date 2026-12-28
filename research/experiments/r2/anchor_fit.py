"""How well does the anchored set reproduce the official results of old submissions?   anchor_fit.py OUT_DIR [ITEMS.jsonl]
Rows come from anchor_eval.py. For both question timings and several scorers: relative performance per submission, distance to the official value, rank agreement, and a table per data set.
Nothing is fitted to single items. The only choices compared are the timing, the scorer and whole data sets; with about ten anchors more freedom would only fit noise."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
OFF = {"783": 99.87, "79": 99.44, "1328": 97.11, "503": 96.81, "U3p": 87.70, "247": 83.64, "508": 79.80, "V26X": 66.73, "344": 58.10, "579": 21.79}
SURE = {"783", "79", "1328", "503", "U3p", "V26X", "344", "579"}          # code confirmed; 247 and 508 are probable matches
D = defaultdict(dict)
for f in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    t, c = f.stem.split("-", 1)
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["status"] == "OK": D[t, c][r["id"]] = r
def rank(v): s = sorted(v); return [sum(s.index(x) + i for i in range(s.count(x))) / s.count(x) for x in v]
def corr(a, b): m, n = sum(a) / len(a), sum(b) / len(b); x = sum((p - m) * (q - n) for p, q in zip(a, b)); return x / max(1e-12, (sum((p - m) ** 2 for p in a) * sum((q - n) ** 2 for q in b)) ** .5)
SCORE = {"task": lambda r: r["score"], "f1": lambda r: r["token_f1"], "substring": lambda r: float(r["substring"]), "mean": lambda r: (r["score"] + r["token_f1"]) / 2}
def perf(a, b, ids, f): d = sum(f(b[i]) for i in ids); return 100 * sum(f(a[i]) for i in ids) / d if d else float("nan")
for t in ("doc", "full"):
    base = D.get((t, "bf16"))
    if not base: continue
    cs = [c for (u, c) in D if u == t and c != "bf16"]; full = max(len(D[t, c]) for c in cs); done = [c for c in cs if len(D[t, c]) >= .8 * full]; ids = sorted(set(base).intersection(*(D[t, c] for c in done)))
    if not ids: continue
    anchors = [c for c in OFF if c in done]; print(f"\n=== timing {t}: {len(ids)} common items, finished {len(done)}: {done}")
    for name, f in SCORE.items():
        v = {c: perf(D[t, c], base, ids, f) for c in done}
        if len(anchors) > 2: x, y = [v[c] for c in anchors], [OFF[c] for c in anchors]; print(f"{name:9s} RMSE {(sum((p - q) ** 2 for p, q in zip(x, y)) / len(x)) ** .5:5.1f} rank {corr(rank(x), rank(y)):.2f} linear {corr(x, y):.2f} | " + " ".join(f"{c}:{v[c]:.1f}({OFF[c]:.0f})" for c in anchors) + " || " + " ".join(f"{c}:{v[c]:.1f}" for c in done if c not in OFF))
    print("per data set, task scorer; ratio in the last line"); G = defaultdict(list)
    for i in ids: G[base[i]["source"]].append(i)
    print(" " * 12 + " ".join(f"{c:>8s}" for c in done))
    for s, g in sorted(G.items()): print(f"{s:9s}{len(g):3d} " + " ".join(f"{perf(D[t, c], base, g, SCORE['task']):8.1f}" for c in done))
    print("official    " + " ".join(f"{OFF.get(c, float('nan')):8.1f}" for c in done)); print("ratio       " + " ".join(f"{sum(D[t, c][i]['raw_bytes'] for i in ids) / sum(D[t, c][i]['serialized_bytes'] for i in ids):8.1f}" for c in done))
    rnd = random.Random(0); print("90% range   " + " ".join((lambda b: f"{b[5]:.0f}-{b[94]:.0f}".rjust(8))(sorted(perf(D[t, c], base, [rnd.choice(ids) for _ in ids], SCORE["task"]) for _ in range(100))) for c in done))
    # KL (anchor_kl.py): only items for which every finished candidate has a value
    has = [i for i in ids if all(D[t, c][i].get("kl") is not None for c in done)]
    if len(has) >= 5:
        import math
        kl = {c: [D[t, c][i]["kl"] for i in has] for c in done}; m = {"KL mean": {c: sum(v) / len(v) for c, v in kl.items()}, "KL geometric": {c: math.exp(sum(math.log(x + 1e-4) for x in v) / len(v)) for c, v in kl.items()}, "KL first token": {c: sum(D[t, c][i]["kl_first"] for i in has) / len(has) for c in done}, "agreement": {c: sum(D[t, c][i]["agree"] for i in has) / len(has) for c in done}}
        print(f"second measures, {len(has)} items (rank against the official scores; KL low is good)")
        for name, v in m.items():
            r = corr(rank([v[c] * (1 if name == "agreement" else -1) for c in anchors]), rank([OFF[c] for c in anchors])) if len(anchors) > 2 else float("nan"); print(f"{name:15s} rank {r:.2f} | " + " ".join(f"{c}:{v[c]:.3f}" for c in sorted(done, key=lambda c: -OFF.get(c, 1000))))
