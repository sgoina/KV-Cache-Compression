"""Imitation of the official grader (competition rules, sections 1-5) for one submission folder.

  official_like.py compress   MODEL FOLDER items.jsonl OUT     process 1: prefill -> compress() -> torch.save
  official_like.py decompress MODEL FOLDER items.jsonl OUT     process 2: torch.load -> decompress() -> question -> greedy answer
  official_like.py bf16       MODEL -      items.jsonl OUT     uncompressed reference
  official_like.py table      OUT [BF16_OUT]

items: rows of ruler_eval / lb_eval (id, task, length, context, question, prefix, answer, cap), or token rows of github_items.py (ids, cut). The question is entered after decompression.
Checks: model weights unchanged, no hooks left, no references to weights in the codec, model unusable during decompress(), shapes and dtypes, finite values.
Every finished item is appended to OUT/*.jsonl, so an interrupted run continues."""
import hashlib, importlib.util, json, sys, time
from pathlib import Path


def rows(path): return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l] if Path(path).exists() else []


def table(out, bf):
    c, d = ({r["id"]: r for r in rows(Path(out) / f"{n}.jsonl")} for n in ("compress", "decompress")); b = {r["id"]: r for r in rows(Path(bf or out) / "bf16.jsonl")}; groups = {}
    for i in d: groups.setdefault(d[i]["length"], []).append(i); groups.setdefault("all", []).append(i)
    for g, ids in groups.items():
        t = [c[i]["prefill_s"] + c[i]["compress_s"] + c[i]["save_s"] + d[i]["load_s"] + d[i]["decompress_s"] + d[i]["decode_s"] for i in ids]; ref = [i for i in ids if i in b]; base = sum(b[i]["score"] for i in ref)
        print(f"{g}: {len(ids)} items, ratio from real files {sum(c[i]['raw'] for i in ids) / sum(c[i]['bytes'] for i in ids):.2f}, raw score {sum(d[i]['score'] for i in ids) / len(ids):.4f}, relative performance {f'{100 * sum(d[i]["score"] for i in ref) / base:.2f} ({len(ref)} items)' if base else 'n/a'}; seconds per item: mean {sum(t) / len(t):.1f}, longest {max(t):.1f} (compress {max(c[i]['compress_s'] for i in ids):.1f}, decompress {max(d[i]['decompress_s'] for i in ids):.1f}); peak GiB {max(c[i]['peak'] for i in ids):.1f} / {max(d[i]['peak'] for i in ids):.1f}; notes {sorted({c[i]['error'] for i in ids if c[i]['error']})}")


def main(stage, path, folder, items, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, __version__
    from transformers.cache_utils import Cache
    out = Path(out); (out / "payload").mkdir(parents=True, exist_ok=True); log = out / f"{stage}.jsonl"; done = {r["id"] for r in rows(log)}; todo = [r for r in rows(items) if r["id"] not in done]; sync = torch.cuda.synchronize; name = lambda i: out / "payload" / (hashlib.sha256(i.encode()).hexdigest()[:20] + ".pt")
    torch.manual_seed(0); tok = AutoTokenizer.from_pretrained(path, local_files_only=True); model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", local_files_only=True, attn_implementation="sdpa").eval(); enc = lambda s: tok.encode(s, add_special_tokens=False, verbose=False); print("torch", torch.__version__, "transformers", __version__, torch.cuda.get_device_name(), len(todo), "items", flush=True)
    digest = lambda: [float(p.double().sum()) for p in model.parameters()]; before = digest(); codec = None; params = list(model.parameters())

    def check():
        import torch.nn.modules.module as M
        assert not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in model.modules()) and not (M._global_forward_hooks or M._global_forward_pre_hooks or M._global_backward_hooks), "hook left"
        ptr = {p.untyped_storage().data_ptr() for p in params}; seen = lambda o: [o] if isinstance(o, torch.Tensor) else [t for v in (o.values() if isinstance(o, dict) else o) for t in seen(v)] if isinstance(o, (dict, list, tuple)) else []; assert not any(t.untyped_storage().data_ptr() in ptr for k, v in vars(codec).items() if v is not model for t in seen(v)), "weight reference in self"
    if stage != "bf16":
        spec = importlib.util.spec_from_file_location("compress", Path(folder) / "compress.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); t = time.time(); codec = mod.KVCompressor(model, tok); print(f"__init__ {time.time() - t:.1f}s", flush=True); check()

    def answer(kv, at, r):
        cache = DynamicCache(); suf = r["ids"][r["cut"]:] if "ids" in r else enc(r["question"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + r["prefix"]); new = []; ids = suf
        for i in range(len(kv)): (k, v), kv[i] = kv[i], None; cache.update(k, v, i); del k, v          # no second copy of the cache
        while len(new) < r["cap"]:
            pos = torch.arange(at, at + len(ids), device="cuda"); at += len(ids); z = model(torch.tensor([ids], device="cuda"), past_key_values=cache, position_ids=pos[None], cache_position=pos, use_cache=True, logits_to_keep=1).logits; t = int(z[0, -1].argmax()); new.append(t); ids = [t]
            if t in (151645, 151643): break
        return tok.decode(new, skip_special_tokens=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent)); from suite import grade as score
    with torch.inference_mode():
        if stage == "decompress": todo = [r for r in todo if name(r["id"]).exists()]
        for r in todo:          # items that do not fit on a card smaller than the grader's are noted and skipped, never counted
          try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); ids = r["ids"][:r["cut"]] if "ids" in r else enc("<|im_start|>user\n" + r["context"]); L = len(ids); row = dict(id=r["id"], task=r["task"], suite=r.get("suite", "ruler"), length=r["length"], tokens=L); sync(); t0 = time.time()
            if stage != "decompress": x = torch.tensor([ids], device="cuda"); c = model.model(x, use_cache=True).past_key_values; kv = [(l.keys, l.values) for l in c.layers]; del c; sync(); t1 = time.time(); row["prefill_s"] = t1 - t0
            if stage == "compress":
                raw = sum(t.nbytes for p in kv for t in p); z = codec.compress(kv, [torch.zeros(1, 32, 1, 128, dtype=torch.bfloat16, device="cuda") for _ in kv], dict(input_ids=x, context_length=L, query_window=1)); sync(); t2 = time.time(); torch.save(z, name(r["id"])); t3 = time.time(); row.update(compress_s=t2 - t1, save_s=t3 - t2, raw=raw, bytes=name(r["id"]).stat().st_size, error=getattr(codec, "log", {}).get("error", ""), levels=getattr(codec, "log", {}).get("levels")); check(); del z, kv
            elif stage == "decompress":
                z = torch.load(name(r["id"]), weights_only=True); t1 = time.time(); held = [p.data for p in params]; stop = lambda *a: (_ for _ in ()).throw(AssertionError("model used in decompress()")); hooks = [m.register_forward_pre_hook(stop) for m in model.modules()]
                for p in params: p.data = p.data.new_empty(0)
                try: kv = codec.decompress(z); sync()
                finally:
                    for p, h in zip(params, held): p.data = h
                    [h.remove() for h in hooks]
                t2 = time.time(); assert len(kv) == 36 and all(t.shape == (1, 8, L, 128) and t.dtype == torch.bfloat16 and torch.isfinite(t).all() for p in kv for t in p), "bad cache"; check(); sync(); t3 = time.time(); text = answer(kv, L, r); row.update(load_s=t1 - t0, decompress_s=t2 - t1, decode_s=time.time() - t3, text=text, score=score(r, text)); del kv, z, held
            else: text = answer(kv, L, r); row.update(decode_s=time.time() - t1, text=text, score=score(r, text)); del kv
            row["peak"] = torch.cuda.max_memory_allocated() / 2**30
            with log.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(r["id"][:44], L, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}, f"{row['raw'] / row['bytes']:.0f}x" if "raw" in row else "", row.get("error", ""), flush=True)
          except torch.OutOfMemoryError as e:
            import traceback; at = traceback.extract_tb(e.__traceback__)[-1]; kv = x = z = c = held = None; e = None; torch.cuda.empty_cache()
            with (out / "too_large.jsonl").open("a") as f: f.write(json.dumps(dict(id=r["id"], stage=stage, tokens=L, where=f"{at.filename[-24:]}:{at.lineno}")) + "\n")
            print("OUT OF MEMORY", r["id"], L, at.filename[-24:], at.lineno, flush=True)
    assert digest() == before, "weights changed"; print("weights unchanged", stage, "finished", flush=True)


if __name__ == "__main__": table(*sys.argv[2:3], sys.argv[3] if len(sys.argv) > 3 else None) if sys.argv[1] == "table" else main(*sys.argv[1:6])
