"""Fresh exact-detail items without downloads: the generators of suite.py with seeds that no earlier run has used (probe 3.., stress 6.., ledger 9..).   fresh_detail.py OUT.jsonl
Tasks of `probe` that need book text are left out. Hard on purpose: it compares versions on exact details and says nothing about the official score.
The order is balanced over (length, suite, task), so any prefix is usable; nothing is selected by a result."""
import hashlib, json, os, sys
from collections import defaultdict
from transformers import AutoTokenizer
import suite as S

BOOKLESS = {"high_entropy", "repetitive", "code_constant", "math", "table", "dna"}
tok = AutoTokenizer.from_pretrained(os.environ["KV_MODEL"], local_files_only=True); b = S.Builder(tok, "/nonexistent"); filler = tok.encode("filler text. " * 9000, add_special_tokens=False, verbose=False); b._books = [filler] * 5
rows = [r for r in b.probe(7) + b.stress(10) + b.ledger(13) if r]; G = defaultdict(list)
for r in rows:
    s = int(r["id"].split("/")[-1])
    if r["length"] == "16384": continue
    if r["suite"] == "probe" and (r["task"] in BOOKLESS and s >= 3 or r["task"].startswith("language_") and s == 3) or r["suite"] == "stress" and s >= 6 or r["suite"] == "ledger" and s >= 9: G[r["length"], r["suite"], r["task"]].append(r)
key = lambda k: hashlib.sha256(("detail/" + "/".join(k)).encode()).hexdigest(); out = []
for i in range(max(map(len, G.values()))): out += [G[k][i] for k in sorted(G, key=key) if len(G[k]) > i]
out = [dict({k: r[k] for k in ("id", "suite", "task", "length", "context", "question", "answer", "metric")}, cap=max(64, r["cap"])) for r in out]; data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode()
assert len({r["id"] for r in out}) == len(out); open(sys.argv[1], "wb").write(data); print(len(out), "items sha256", hashlib.sha256(data).hexdigest(), {k: len(v) for k, v in sorted(G.items())}); print([r["id"] for r in out[:30]])
