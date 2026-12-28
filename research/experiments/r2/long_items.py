"""Token rows of the long items of the 720-item set for official_like.py (same prompts as anchor_eval.py, no model weights moved off the GPU, separate processes).

  long_items.py MODEL suite720.jsonl FROM TO doc|full OUT.jsonl [LOW]     items FROM..TO of the set with at least LOW (9500) tokens
doc: cut = end of the document, the question follows after decompression; full: everything except the last prompt token is compressed."""
import json, sys
from collections import defaultdict
from pathlib import Path


def main(model, items, a, b, timing, out, low=9500):
    from transformers import AutoTokenizer
    import anchor_eval as A
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True); rows = [json.loads(l) for l in open(items, encoding="utf-8")][int(a):int(b)]; res = []
    for r in rows:
        if len(tok.encode(r["context"] + r["question"], add_special_tokens=False)) < int(low): continue
        (key, [(row, suf)]), = A.prepare([r], tok, timing).items(); res.append(dict({k: v for k, v in r.items() if k not in ("context", "question")}, suite=r["suite"], ids=list(key[1]) + list(suf), cut=len(key[1]), length=str(min((4096, 8192, 16384), key=lambda n: abs(n - len(key[1]))))))
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), encoding="utf-8"); n = [len(r["ids"]) for r in res]; print(out, len(res), "items, tokens", min(n), "to", max(n))


if __name__ == "__main__": main(*sys.argv[1:])
