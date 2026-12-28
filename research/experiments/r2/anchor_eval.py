"""Runs frozen candidates on the anchored set with the functions of the existing Custom runner (benchmark/custom/runner.py: BF16 prefill, observer, compress, torch.save, torch.load, new codec, decompress, masks).
  anchor_eval.py MODEL ITEMS.jsonl COUNT OUT_DIR TIMING CANDIDATE_DIR ...     CANDIDATE_DIR holds compress.py and maybe assets.pt; the word bf16 = no compression
TIMING full: the whole chat prompt is in the cache, as the rules describe it, and the last prompt token is sent again after decompression; doc: only the document is in the cache.
TOKENS=lo-hi keeps items of that length, CHUNK the prefill chunk, GPU_MEM and CPU_MEM place part of the model in RAM. One process per candidate: after an out-of-memory error the memory of the process does not come back (R2-106)."""
import json, os, sys, types
from collections import defaultdict
from pathlib import Path
B = Path(os.environ.get("KV_BENCH", "/content/bench/benchmark")); sys.path[:0] = [str(B)]
import torch
import custom.runner as R
import common.candidate_io as IO, common.candidate_registry as REG


def prepare(rows, tok, timing):
    out = {}
    for r in rows:
        body = r["context"] + r["question"]; chat = tok.apply_chat_template([dict(role="user", content=body)], tokenize=False, enable_thinking=False, add_generation_prompt=True); enc = lambda s: tok.encode(s, add_special_tokens=False)
        if timing == "full": ids = enc(chat); pre, suf = ids[:-1], ids[-1:]
        else: at = chat.index(body) + len(r["context"]); pre, suf = enc(chat[:at]), enc(chat[at:])
        out[r["id"], tuple(pre)] = [(dict(r, full_tokens=len(pre) + len(suf), source=r["suite"], answers=r["answer"]), suf)]
    return defaultdict(list, out)


def main(model, items, count, out, timing, *cands):
    rows = [json.loads(l) for l in open(items, encoding="utf-8")][:int(count)]; lo, hi = (int(v) for v in os.environ.get("TOKENS", "0-1000000").split("-")); from transformers import AutoTokenizer
    if lo or hi < 1000000: tok = AutoTokenizer.from_pretrained(model, local_files_only=True); rows = [r for r in rows if lo <= len(tok.encode(r["context"] + r["question"], add_special_tokens=False)) < hi]
    out = Path(out); out.mkdir(parents=True, exist_ok=True); R.prepare = prepare
    if os.environ.get("KL", "1") == "1": import anchor_kl; anchor_kl.install(R, out / "kl")
    def load(path):
        name = "_anchor_" + Path(path).parent.name.replace("-", "_"); m = types.ModuleType(name); m.__file__ = str(path); sys.modules[name] = m; exec(compile(Path(path).read_bytes(), str(path), "exec"), m.__dict__); return m.KVCompressor
    IO.load_codec = load; REG.resolve = lambda c, e: dict(code=str(Path(c) / "compress.py")); REG.records = lambda **k: []
    args = types.SimpleNamespace(model=model, check=False, device="cuda", gpu_memory=os.environ.get("GPU_MEM"), cpu_memory=os.environ.get("CPU_MEM"), prefill_chunk_size=int(os.environ.get("CHUNK", 1536)))
    for c in cands:
        f = out / f"{timing}-{Path(c).name}.jsonl"
        for t in range(3):          # an out-of-memory error ends the run() of a candidate; the item is noted, the rest continues
            ok = {k for k, v in R.read_rows(f).items() if v["status"] == "OK" or t > 0}; todo = [r for r in rows if r["id"] not in ok]
            if not todo: break
            try: R.run(args, todo, timing, "bf16" if c == "bf16" else c, f)
            except Exception as e: print("run ended:", repr(e)[:300], flush=True)
            import gc; gc.collect(); torch.cuda.empty_cache()
        v = [x for x in R.read_rows(f).values() if x["status"] == "OK"]; print(f"{timing} {Path(c).name}: {len(v)} of {len(rows)} items, ratio {sum(x['raw_bytes'] for x in v) / max(1, sum(x['serialized_bytes'] for x in v)):.2f}", flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
