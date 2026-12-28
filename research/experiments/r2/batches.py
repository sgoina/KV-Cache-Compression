"""Evaluation in balanced batches with early stopping. After every batch each setting gets its relative performance with a standard error, per data set and in total.
A setting is dropped as soon as even the upper end of its range lies below the floor; when none is left the run ends, so no time goes into a method that needs work.

Data sets have different metrics, therefore: relative performance inside a set = sum of scores / sum of BF16 scores; the total is the plain mean over the sets."""
import math
from collections import defaultdict


def relative(rows):
    """(relative performance in %, its standard error) of rows with score and bf16; error of a ratio of sums, linearised"""
    n, base = len(rows), sum(r["bf16"] for r in rows)
    if not n or base <= 0: return None
    p = sum(r["score"] for r in rows) / base; d = [r["score"] - p * r["bf16"] for r in rows]; return 100 * p, 100 * math.sqrt(sum(v * v for v in d) * n / max(1, n - 1)) / base


def summary(rows):
    """rows of one setting -> {set: (perf, error, items)}, total (mean over the sets), its error, ratio = original bytes / compressed bytes over all items"""
    sets = defaultdict(list)
    for r in rows: sets[r["suite"]].append(r)
    per = {s: (*relative(v), len(v)) for s, v in sorted(sets.items()) if relative(v)}; k = max(1, len(per)); return per, sum(v[0] for v in per.values()) / k, math.sqrt(sum(v[1] ** 2 for v in per.values())) / k, 147456 * sum(r["tokens"] for r in rows) / max(1, sum(r["bytes"] for r in rows))


def run(EV, items, variants, batch, floor=95.0, z=1.64, least=60, budget=3600.0, log=print, **kw):
    """EV: gen_eval.Curve or bulk.Bulk; items already in balanced order. Returns the settings that survived. least: items before a setting may be dropped"""
    import time
    t0, alive, seen = time.time(), dict(variants), []
    for a in range(0, len(items), batch):
        left = budget - (time.time() - t0)
        if left <= 0: log("time budget reached after", len(seen), "items"); break
        part = items[a:a + batch]; full = EV.run(part, alive, budget=left, **kw); seen += part; ids = {s["id"] for s in seen}
        for v in list(alive):
            rows = [r for (n, i), r in EV.rows.items() if n == f"{EV.tag}/{v}" and i in ids]
            if not rows: continue
            per, total, err, ratio = summary(rows); drop = len(rows) >= least and total + z * err < floor
            log(f"after {len(rows):5d} items  {v:10s} {ratio:6.0f}x  total {total:6.2f} +- {z * err:.2f}{'  DROPPED' if drop else ''} | " + " ".join(f"{s} {p:.1f}({n})" for s, (p, _, n) in per.items()), flush=True)
            if drop: del alive[v]
        if not alive: log("STOP: no setting left above", floor, "- improve the method first", flush=True); break
        if not full: log("time budget reached", flush=True); break
    return alive


if __name__ == "__main__":          # self-check with made-up scores
    import random
    class Fake:
        tag = "T"
        def __init__(self): self.rows = {}
        def run(self, part, alive, budget):
            for s in part:
                for v, p in alive.items(): self.rows[f"T/{v}", s["id"]] = dict(suite=s["suite"], score=float(random.Random(s["id"] + v).random() < p), bf16=1.0, tokens=1000, bytes=100000)
            return True
    items = [dict(id=f"i{i}", suite=("a", "b")[i % 2]) for i in range(2000)]; left = run(Fake(), items, {"good": 0.99, "bad": 0.80}, 100, log=lambda *a, **k: None); assert set(left) == {"good"}; f = Fake(); assert run(f, items, {"bad": 0.80}, 100, log=lambda *a, **k: None) == {} and len(f.rows) < 400
    p, e = relative([dict(score=1.0, bf16=1.0)] * 97 + [dict(score=0.0, bf16=1.0)] * 3); assert abs(p - 97) < 1e-9 and abs(e - 1.714) < 0.01; print("PASS: weak setting dropped after", len(f.rows), "items")
