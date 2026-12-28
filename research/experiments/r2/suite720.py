"""The anchored set enlarged to 720 fresh items.   suite720.py RULER_DATA ANCHORED.jsonl OUT.jsonl
468 RULER items = 13 tasks x 3 lengths x 12 rows (rows 80 to 91 of the fixed permutation: never used for calibration, development, validation or held-out) and 252 items of the other sets
in equal parts as far as they reach. The first 72 items are those of the anchored set, so finished rows stay valid. Every prefix is balanced. The mix was fixed before any result on the
new items; no item is chosen or dropped because of a score."""
import hashlib, json, sys
from collections import Counter, defaultdict
import numpy as np
import ruler_eval as RE

data = RE.load(sys.argv[1]); A = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]; first = A[:72]; have = {r["id"] for r in first}; key = lambda k: hashlib.sha256(("anchor/" + "/".join(k)).encode()).hexdigest(); ruler = []
for j in range(12):
    for n, task in sorted(data, key=lambda k: key(("ruler", k[1], k[0]))):
        g = data[n, task]; i = int(np.random.RandomState(0).permutation(len(g))[80 + j]); r = g.iloc[i]; a = [r["answer"]] if isinstance(r["answer"], str) else [str(x) for x in r["answer"]]
        ruler.append(dict(id=f"ruler/{n}/{task}/{i}", suite="ruler", task=task, length=n, context=r["context"], question=r["question"], answer=a, cap=128, metric="substring" if task.startswith("qa") else "target_recall"))
old = {r["id"]: r for r in A}; assert all(r == old[r["id"]] for r in ruler if r["id"] in old), "RULER rows differ from the anchored set"; pools = defaultdict(list); pools["ruler"] = [r for r in ruler if r["id"] not in have]
for r in A[72:]:
    if r["suite"] != "ruler": pools[r["suite"]].append(r)
others = sorted(s for s in pools if s != "ruler"); used = Counter(r["suite"] for r in first); room = 252 - sum(used[s] for s in others); quota = dict.fromkeys(others, 0)
while room:          # equal totals per set, limited by what a set has
    s = min((s for s in others if quota[s] < len(pools[s])), key=lambda s: (used[s] + quota[s], s)); quota[s] += 1; room -= 1
quota["ruler"] = 468 - used["ruler"]; assert quota["ruler"] == len(pools["ruler"]); pos = Counter(); out = list(first)
while len(out) < 720: s = min((s for s in quota if pos[s] < quota[s]), key=lambda s: ((pos[s] + .5) / quota[s], s)); out.append(pools[s][pos[s]]); pos[s] += 1
assert len({r["id"] for r in out}) == 720; b = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode(); open(sys.argv[3], "wb").write(b); print("sha256", hashlib.sha256(b).hexdigest())
for n in (72, 240, 480, 720): print(n, dict(Counter(r["suite"] for r in out[:n])), dict(Counter(str(r["length"]) for r in out[:n])))
