"""Do calibration documents and evaluation items share text? Token 13-grams (Qwen3 tokenizer) of all evaluation contexts are looked up in the calibration token streams.

  overlap.py CALIBRATION_DIR(*.pt with 'ids') ITEMS.jsonl ..."""
import json, sys
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer
N = 13; MIX = np.random.RandomState(7).randint(1, 2 ** 62, N, dtype=np.int64).astype(np.uint64) | np.uint64(1)


def grams(ids): x = np.asarray(ids, np.uint64); return np.unique(sum((x[i:len(x) - N + 1 + i] + np.uint64(1)) * MIX[i] for i in range(N))) if len(x) >= N else np.zeros(0, np.uint64)


if __name__ == "__main__":
    import os
    tok = AutoTokenizer.from_pretrained(os.environ["KV_MODEL"], local_files_only=True); files = sorted(Path(sys.argv[1]).glob("*.pt")); own = np.unique(np.concatenate([grams(torch.load(f, mmap=True)["ids"].tolist()) for f in files])); print(len(files), "calibration documents,", len(own), "different", f"{N}-grams", flush=True)
    for path in sys.argv[2:]:
        part = []; seen = {}
        for l in Path(path).read_text(encoding="utf-8").split("\n"):
            if not l: continue
            r = json.loads(l); key = hash(r["context"])
            if key not in seen: g = grams(tok.encode(r["context"], add_special_tokens=False, verbose=False)); seen[key] = np.isin(g, own, assume_unique=True).mean() if len(g) else 0.0; part.append((seen[key], r["id"]))
        part.sort(reverse=True); v = np.array([p for p, _ in part]); print(f"{Path(path).name}: {len(part)} contexts, shared grams mean {v.mean():.4%}, above 1%: {(v > .01).sum()}, above 20%: {(v > .2).sum()}, top {[(f'{p:.1%}', i[:46]) for p, i in part[:4]]}", flush=True)
