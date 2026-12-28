"""MRCR (openai/mrcr, MIT licence) at 4K, 8K and 16K tokens as token rows for official_like.py.   mrcr_items.py PARQUET_DIR MODEL OUT.jsonl
A conversation of many turns holds several nearly equal requests; the last turn asks for the n-th answer word for word, after a random code. 2, 4 and 8 equal requests.
Per length and number of requests: 4 items with the last turn entered after decompression (mrcr/doc) and the first 2 of them again with the whole prompt in the cache (mrcr/full).
Choice by SHA-256 of the row number, fixed before any result; only answers of at most 700 tokens, so that no item is dominated by writing time."""
import glob, hashlib, json, sys
import pandas as pd
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[2]); enc = lambda s: tok.encode(s, add_special_tokens=False, verbose=False); SIZE = {4096: (3000, 6000), 8192: (6000, 12000), 16384: (12000, 18000)}; want = {(n, k): 4 for n in SIZE for k in (2, 4, 8)}; got = {c: [] for c in want}; rows = []
for f in sorted(glob.glob(sys.argv[1] + "/**/*.parquet", recursive=True)):
    d = pd.read_parquet(f); name = f.split("/")[-1][:-8]
    for i in range(len(d)):
        if 11000 < d["n_chars"].iloc[i] < 85000: rows.append((hashlib.sha256(f"mrcr/{name}/{i}".encode()).hexdigest(), name, i, d.iloc[i]))
for _, name, i, r in sorted(rows, key=lambda t: t[0]):
    k = int(r["n_needles"]); open_ = [n for n in SIZE if len(got[n, k]) < want[n, k]]
    if not open_: continue
    chat = tok.apply_chat_template(json.loads(r["prompt"]), tokenize=False, enable_thinking=False, add_generation_prompt=True); at = chat.rindex("<|im_start|>user\n"); a, b = enc(chat[:at]), enc(chat[at:]); L = len(a) + len(b); n = next((n for n in open_ if SIZE[n][0] <= L < SIZE[n][1]), None); cap = len(enc(r["answer"])) + 32
    if n is None or cap > 732: continue
    got[n, k].append(dict(id=f"mrcr/doc/{n}/{k}/{name}/{i}", suite="mrcr", task=f"{k}needle", length=n, metric="mrcr", ids=a + b, cut=len(a), answer=[r["answer"]], prepend=r["random_string_to_prepend"], cap=cap))
out = [got[c][j] for j in range(4) for c in sorted(got) if j < len(got[c])]; out += [dict(r, id=r["id"].replace("/doc/", "/full/"), cut=len(r["ids"]) - 1) for c in sorted(got) for r in got[c][:2]]
b = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode(); open(sys.argv[3], "wb").write(b); print(len(out), {c: len(v) for c, v in got.items()}, "longest", max(len(r["ids"]) for r in out), "cap", max(r["cap"] for r in out), "sha256", hashlib.sha256(b).hexdigest())
