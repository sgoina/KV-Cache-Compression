"""Whole prompt in the cache (question and format instruction at its end are compressed too): what do exact or finely coded last tokens give?   Development items only.
  tail_study2.py MODEL OUT.jsonl FOLDER COUNT PER_TASK ITEMS.jsonl ...
Second round (written by mk_tail2.py from tail_study.py): where in the tail (32 tokens) does the loss sit?
pG: projection without quantisation, value gain G; +g / -g: exact only in / everywhere but in the group g of six layers; K, V: only keys, only values exact.
Variants: base = codec of FOLDER; xW = last W tokens exact (upper limit); qW/s = residual against the codec for the last W tokens, one uniform step s x rms per layer, kind and head (bits from the entropy of the symbols per layer and kind)."""
import hashlib, json, os, sys, types
from collections import Counter
from pathlib import Path
sys.path[:0] = [os.environ.get("KV_BENCH", "/content/bench/benchmark")]
import torch
from transformers import AutoTokenizer, DynamicCache
from common.model_runtime import load_model
EXACT = (16, 32); QUANT = ((16, 1.), (16, 2.), (24, 1.), (32, 1.), (32, 1.5), (32, 2.), (32, 3.), (32, 4.))


def refine(kv, rec, W, s):
    out, bits = [], 0.
    for a, b in zip(kv, rec):
        pair = []
        for x, y in zip(a, b):
            d = x[:, :, -W:].cuda().float() - y[:, :, -W:].cuda().float(); st = d.square().mean((0, 2, 3), keepdim=True).sqrt().clamp_min(1e-6) * s; q = (d / st).round(); p = torch.unique(q, return_counts=True)[1].float(); p = p / p.sum(); bits += -(p * p.log2()).sum().item() * q.numel(); z = y.clone(); z[:, :, -W:] = (y[:, :, -W:].cuda().float() + q * st).to(z.dtype).cpu(); pair.append(z)
        out.append(tuple(pair))
    return out, bits / 8


def main(path, out, folder, count, per, *files):
    args = types.SimpleNamespace(model=path, device="cuda", gpu_memory=os.environ.get("GPU_MEM"), cpu_memory=os.environ.get("CPU_MEM"), model_dtype="bf16"); model, _, _ = load_model(args); tok = AutoTokenizer.from_pretrained(path, local_files_only=True); out = Path(out)
    m = types.ModuleType("codec_"); m.__file__ = str(Path(folder) / "compress.py"); exec(compile(Path(m.__file__).read_bytes(), m.__file__, "exec"), m.__dict__); codec = m.KVCompressor(model, tok); done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set(); seen, todo = Counter(), []
    for f in files:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); g = (r.get("suite", "ruler"), r["task"], r["length"])
            if int(r["length"]) > 9000 or seen[g] >= int(per): continue
            seen[g] += 1; todo.append(r)
    todo.sort(key=lambda r: hashlib.sha256(("tail" + r["id"]).encode()).hexdigest()); todo = todo[:int(count)]; print(len(todo), "items", flush=True); chunk = int(os.environ.get("CHUNK", 1536))
    for r in todo:
        if r["id"] in done: continue
        ids = tok.encode(tok.apply_chat_template([dict(role="user", content=r["context"] + r["question"])], tokenize=False, enable_thinking=False, add_generation_prompt=True), add_special_tokens=False); pre, L = ids[:-1], len(ids) - 1
        with torch.inference_mode():
            c = DynamicCache()
            for a in range(0, L, chunk): model(input_ids=torch.tensor([pre[a:a + chunk]], device="cuda"), past_key_values=c, use_cache=True, logits_to_keep=1)
            kv = [(l.keys.cpu(), l.values.cpu()) for l in c.layers]; t, ans = ids[-1], []
            for _ in range(32):
                t = model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=c, use_cache=True, logits_to_keep=1).logits[0, -1].argmax().item(); ans.append(t)
                if t in (151645, 151643): break
            full = torch.tensor([ids[-1:] + ans[:-1]], device="cuda"); del c; torch.cuda.empty_cache()

            def read(layers):
                c = DynamicCache()
                for i, (k, v) in enumerate(layers): c.update(k.cuda(), v.cuda(), i)
                return model(input_ids=full, past_key_values=c, use_cache=True).logits[0].float().log_softmax(-1)
            ref = read(kv); blob = codec.compress(kv, None, dict(input_ids=torch.tensor([pre]), context_length=L)); rec = [(k.cpu(), v.cpu()) for k, v in codec.decompress(blob)]; torch.cuda.empty_cache(); res = {}

            def note(name, layers, extra=0.): lp = read(layers); kl = (ref.exp() * (ref - lp)).sum(-1).clamp_min(0); res[name] = [round(kl.mean().item(), 5), round(kl[0].item(), 5), round((ref.argmax(-1) == lp.argmax(-1)).float().mean().item(), 4), round(extra)]
            note("base", rec)
            for W in EXACT: note(f"x{W}", [(torch.cat((b[0][:, :, :-W], a[0][:, :, -W:]), 2), torch.cat((b[1][:, :, :-W], a[1][:, :, -W:]), 2)) for a, b in zip(kv, rec)])
            W = 32; mix = lambda f: [tuple(torch.cat((y[:, :, :-W], (x if f(i, j) else y)[:, :, -W:]), 2) for j, (x, y) in enumerate(zip(a, b))) for i, (a, b) in enumerate(zip(kv, rec))]
            note("K", mix(lambda i, j: j == 0)); note("V", mix(lambda i, j: j == 1))
            for g in range(6): note(f"+{g}", mix(lambda i, j: i // 6 == g)); note(f"-{g}", mix(lambda i, j: i // 6 != g))
            y = codec._analyse(kv, L)
            for G in (1., 1.3):
                old = codec.cfg["vgain"]; codec.cfg["vgain"] = G; z = [(k.cpu(), v.cpu()) for g in range(m.GROUPS) for k, v in codec._group(y, g, L)]; codec.cfg["vgain"] = old; note(f"p{G}", [tuple(torch.cat((q[:, :, :-W], x[:, :, -W:]), 2) for x, q in zip(a, b)) for a, b in zip(z, rec)])
            del y, z
            for W, s in QUANT: z, e = refine(kv, rec, W, s); note(f"q{W}/{s}", z, e)
        q = len(tok.encode(r["question"], add_special_tokens=False))
        with open(out, "a") as f: f.write(json.dumps(dict(id=r["id"], suite=r.get("suite", "ruler"), tokens=L, question=q, bytes=blob.numel(), res=res)) + "\n")
        print(r["id"], q, {k: v[0] for k, v in res.items()}, flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
