"""Which step should a document get? Offline comparison of rules on finished rate-quality rows (gen_eval / bulk jsonl), nothing is run on the model.
A rule sees only what compress() knows: document length and the size at a reference step. Rules are judged per set, the threshold is one number for all sets.

  policy_sim.py RULE(flat, q3) TAG ROWS.jsonl..."""
import json, math, sys
from collections import defaultdict
RULE = sys.argv.pop(1)


def load(tag, files):
    bf, rows = {}, defaultdict(dict)
    for f in files:
        for l in open(f, encoding="utf-8"):
            if not l.strip(): continue
            r = json.loads(l)
            if r["name"] == "BF16": bf[r["id"]] = r
            elif r["name"].startswith(f"{tag}/{RULE}/"): rows[r["id"]][int(r["name"].split("/")[-1])] = r
    return bf, rows


def main():
    bf, rows = load(sys.argv[1], sys.argv[2:]); bases = sorted({b for v in rows.values() for b in v}); print(len(rows), "documents with rows, bases", bases)
    ratio = lambda r: 147456 * r["tokens"] / r["bytes"]; groups = defaultdict(list)
    for i, v in rows.items(): groups[next(iter(v.values()))["suite"]].append(i)
    def show(name, pick):
        line = []; tot = []
        for g, ids in groups.items():
            use = [(rows[i], pick(rows[i])) for i in ids]; use = [v[b] for v, b in use if b in v]
            if use: base = sum(r["bf16"] for r in use); line.append(f"{g} {147456 * sum(r['tokens'] for r in use) / sum(r['bytes'] for r in use):.0f}x/{100 * sum(r['score'] for r in use) / max(base, 1e-9):.1f}({len(use)})"); tot += use
        print(f"{name:26s} all {147456 * sum(r['tokens'] for r in tot) / sum(r['bytes'] for r in tot):5.0f}x {100 * sum(r['score'] for r in tot) / max(1e-9, sum(r['bf16'] for r in tot)):6.2f} | " + " ".join(line))
    for b in bases: show(f"step {b}", lambda v: b)
    ref = lambda v: next((ratio(v[b]) * 1.31 ** (0 - b) for b in (0, -1, 1, -2, 2) if b in v), 0)          # size at step 0
    q = sorted(ref(v) for v in rows.values()); print("ratio at step 0, deciles", [round(q[int(k * (len(q) - 1) / 10)]) for k in range(11)])
    for top in bases:
        for cap in (1150, 1250, 1350, 1500, 1700, 2000):          # coarsest step whose ratio stays below the cap
            show(f"cap {cap}, step <= {top}", lambda v: max([b for b in v if b <= top and ratio(v[b]) <= cap], default=min(v)))
    def bend(top, norm, k):          # step falls by k per octave of excess compressibility over normal text; nearest measured step that is not coarser
        return lambda v: max([b for b in v if b <= top - k * max(0.0, math.log2(ref(v) / norm)) + 1e-6], default=min(v))
    for top in bases[1:]:
        for k in (4, 7, 10): show(f"top {top}, {k} per octave", bend(top, 1200, k))
    print("losses at each step against ratio:")
    for b in bases:
        lost = sorted(((round(ratio(v[b])), round(v[b]["score"] - v[b]["bf16"], 2), i[-44:]) for i, v in rows.items() if b in v and v[b]["score"] < v[b]["bf16"]), reverse=True); better = sum(v[b]["score"] > v[b]["bf16"] for v in rows.values() if b in v); print(b, len(lost), "lost,", better, "better:", lost[:14])


main()
