"""Final acceptance set: RULER held-out rows (48 to 79 of the fixed permutation), never read before this run and used once, for the finished candidate only.

  heldout_items.py RULER_DATA PER_CELL BATCHES OUT_PREFIX     PER_CELL rows for each of 13 tasks x 3 lengths, dealt into BATCHES files with the same mix
Prompts, answer limit (128) and scorers are those of suite720.py; the choice is the first PER_CELL rows of the split, fixed before any result."""
import hashlib, json, sys
import numpy as np
import ruler_eval as RE

data = RE.load(sys.argv[1]); per, parts = int(sys.argv[2]), int(sys.argv[3]); lo, hi = RE.SPLIT["held"]; assert lo + per <= hi and per % parts == 0; key = lambda k: hashlib.sha256(("held/" + "/".join(map(str, k))).encode()).hexdigest()
for b in range(parts):
    out = []
    for j in range(b * per // parts, (b + 1) * per // parts):
        for n, task in sorted(data, key=lambda k: key((j, *k))):
            g = data[n, task]; i = int(np.random.RandomState(0).permutation(len(g))[lo + j]); r = g.iloc[i]; a = [r["answer"]] if isinstance(r["answer"], str) else [str(x) for x in r["answer"]]
            out.append(dict(id=f"ruler/{n}/{task}/{i}", suite="ruler", task=task, length=n, context=r["context"], question=r["question"], answer=a, cap=128, metric="substring" if task.startswith("qa") else "target_recall"))
    t = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode(); open(f"{sys.argv[4]}{b + 1}.jsonl", "wb").write(t); print(b + 1, len(out), "items sha256", hashlib.sha256(t).hexdigest()[:16])
