"""Precision by the kind of token (text only, no model pass, no question): details that must be exact get finer steps.
1 = token of a word that holds a digit (numbers, dates, codes); 2 = token of a rare word: written with several tokens, or one token with a high vocabulary number (merges are numbered
by frequency, so the number is a frequency table that costs nothing)."""
import re
import torch


def kinds(tok, ids, rare=30000):
    s = [tok.decode([i]) for i in ids]; out = [0] * len(ids); run = []

    def close():
        w = "".join(s[i] for i in run).strip(); letters = [i for i in run if any(c.isalpha() for c in s[i])]
        if re.search(r"\d", w): k = 1
        elif len(w) <= 40 and (len(letters) > 1 or any(ids[i] > rare for i in letters)): k = 2
        else: return
        for i in run: out[i] = k
    for i, x in enumerate(s):
        if run and x[:1].isspace(): close(); run = []
        run.append(i)
        if x[-1:].isspace(): close(); run = []
    if run: close()
    return torch.tensor(out)


if __name__ == "__main__":
    import json, sys
    from collections import defaultdict
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[1]); D = defaultdict(list)
    for l in open(sys.argv[2], encoding="utf-8"):
        r = json.loads(l); k = (r.get("suite", "ruler"), r["task"])
        if len(D[k]) < 2: D[k].append([[(kinds(tok, tok.encode(r["context"], add_special_tokens=False), t) == c).float().mean().item() for c in (1, 2)] for t in (15000, 30000, 200000)])
    for k, v in sorted(D.items()): print(k, " | ".join(" ".join(f"{100 * a:.0f}/{100 * b:.0f}" for a, b in x) for x in v))
