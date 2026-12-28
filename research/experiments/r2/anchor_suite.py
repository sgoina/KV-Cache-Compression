"""Anchored test set: fresh items on which old submissions with a known official performance are run again, so that the set can be judged by how well it reproduces the official numbers.
  anchor_suite.py RULER_DATA ITEMS_DIR USED.jsonl[,..] OUT.jsonl
RULER: rows 80 and up of the fixed permutation (never used for calibration, development, validation or held-out). Other sets: rows of suite.py that no development run has touched.
The order is balanced over (suite, task, length), so any prefix of the file is a balanced smaller set. Nothing is selected by a result."""
import glob, hashlib, json, sys
from collections import defaultdict
import numpy as np


def main(ruler, folder, used, out, rounds=3):
    import ruler_eval as RE
    seen = {json.loads(l)["id"] for f in used.split(",") for l in open(f, encoding="utf-8")}; G = defaultdict(list); data = RE.load(ruler) if hasattr(RE, "load") else RE.read(ruler)
    for (n, task), g in sorted(data.items()):
        for i in np.random.RandomState(0).permutation(len(g))[80:80 + rounds]:
            r = g.iloc[int(i)]; a = [r["answer"]] if isinstance(r["answer"], str) else [str(x) for x in r["answer"]]
            G["ruler", task, n].append(dict(id=f"ruler/{n}/{task}/{int(i)}", suite="ruler", task=task, length=n, context=r["context"], question=r["question"], answer=a, cap=128, metric="substring" if task.startswith("qa") else "target_recall"))
    for f in sorted(glob.glob(folder + "/*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] not in seen: G[r["suite"], r["task"], r["length"]].append(dict({k: r[k] for k in ("id", "suite", "task", "length", "context", "question", "answer", "metric")}, cap=max(64, r["cap"])))
    key = lambda k: hashlib.sha256(("anchor/" + "/".join(k)).encode()).hexdigest(); suites = defaultdict(list)
    for r in range(rounds):          # round r: one item of every group, then groups are interleaved over the suites
        for k in sorted(G, key=key):
            if len(G[k]) > r: suites[k[0]].append(G[k][r])
    weight = {s: len(v) for s, v in suites.items()}; order = []; total = sum(weight.values()); pos = {s: 0 for s in suites}
    share = {s: .5 if s == "ruler" else .5 / (len(suites) - 1) for s in suites}          # half RULER, half the nine other sets in equal parts
    while any(pos[s] < weight[s] for s in suites): s = min((s for s in suites if pos[s] < weight[s]), key=lambda s: ((pos[s] + .5) / share[s], s)); order.append(suites[s][pos[s]]); pos[s] += 1
    with open(out, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in order)
    print(len(order), "items", weight, "sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())


if __name__ == "__main__": main(*sys.argv[1:])
