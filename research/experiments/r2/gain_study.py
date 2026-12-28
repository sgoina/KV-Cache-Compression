"""Which constant gain on the values fits which step? KL of BF16 against the restored cache, development contexts only.
  gain_study.py MODEL ITEMS.jsonl OUT.jsonl FOLDER BASES GAINS LO-HI COUNT [PER_TASK]     e.g. ... dm2g -2,-1,0 1,1.1,1.2,1.3,1.4 0-9000 40
One prefill and one encoding per step, then one decoding per gain. The document is the cache, the question comes after decompression; BF16's own answer (at most 32 tokens) is read by teacher forcing."""
import json, os, sys, types
from collections import Counter
from pathlib import Path
sys.path[:0] = [os.environ.get("KV_BENCH", "/content/bench/benchmark")]
import torch
from transformers import DynamicCache
from common.model_runtime import load_model


def main(path, items, out, folder, bases, gains, span, count, per=2):
    bases, gains = [float(b) if "." in b else int(b) for b in bases.split(",")], [float(g) for g in gains.split(",")]; lo, hi = map(int, span.split("-")); out = Path(out)
    args = types.SimpleNamespace(model=path, device="cuda", gpu_memory=os.environ.get("GPU_MEM"), cpu_memory=os.environ.get("CPU_MEM"), model_dtype="bf16"); model, _, _ = load_model(args); from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    m = types.ModuleType("codec_"); m.__file__ = str(Path(folder) / "compress.py"); exec(compile(Path(m.__file__).read_bytes(), m.__file__, "exec"), m.__dict__); codec = m.KVCompressor(model, tok); enc = lambda s: tok.encode(s, add_special_tokens=False)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set(); seen, todo = Counter(), []
    for l in open(items, encoding="utf-8"):
        r = json.loads(l); g = (r.get("suite", "ruler"), r["task"], r["length"])
        if not lo <= int(r["length"]) <= hi or seen[g] >= int(per): continue
        seen[g] += 1; todo.append(r)
    todo.sort(key=lambda r: __import__("hashlib").sha256(r["id"].encode()).hexdigest()); todo = todo[:int(count)]; print(len(todo), "items", flush=True); chunk = int(os.environ.get("CHUNK", 1536))
    for r in todo:
        if r["id"] in done: continue
        body = r["context"] + r["question"]; chat = tok.apply_chat_template([dict(role="user", content=body)], tokenize=False, enable_thinking=False, add_generation_prompt=True); at = chat.index(body) + len(r["context"]); pre, suf = enc(chat[:at]), enc(chat[at:]) + enc(r.get("prefix") or ""); L = len(pre)
        with torch.inference_mode():
            c = DynamicCache()
            for a in range(0, L, chunk): model(input_ids=torch.tensor([pre[a:a + chunk]], device="cuda"), past_key_values=c, use_cache=True, logits_to_keep=1)
            kv = [(l.keys.clone(), l.values.clone()) for l in c.layers]; ids = torch.tensor([suf], device="cuda"); ans = []
            for _ in range(32):
                t = model(input_ids=ids, past_key_values=c, use_cache=True, logits_to_keep=1).logits[0, -1].argmax().item(); ans.append(t); ids = torch.tensor([[t]], device="cuda")
                if t in (151645, 151643): break
            full = torch.tensor([suf + ans], device="cuda")

            def read(layers):
                c = DynamicCache()
                for i, (k, v) in enumerate(layers): c.update(k.clone(), v.clone(), i)
                return model(input_ids=full, past_key_values=c, use_cache=True, logits_to_keep=len(ans) + 1).logits[0, :-1].float().log_softmax(-1)
            ref = read(kv); res = {}
            for b in bases:
                codec.cfg.update(base=b, bases=[]); blob = codec.compress(kv, None, dict(input_ids=torch.tensor([pre]), context_length=L)); y, n = codec._restore(blob.cpu().numpy())
                for g in gains:
                    codec.cfg["vgain"] = g; lp = read([p for j in range(m.GROUPS) for p in codec._group(y, j, n)]); kl = (ref.exp() * (ref - lp)).sum(-1).clamp_min(0); res[f"{b}/{g}"] = [round(kl.mean().item(), 5), round(kl[0].item(), 5), round((ref.argmax(-1) == lp.argmax(-1)).float().mean().item(), 4)]
                res[f"{b}/bytes"] = blob.numel()
        with open(out, "a") as f: f.write(json.dumps(dict(id=r["id"], suite=r.get("suite", "ruler"), task=r["task"], length=r["length"], tokens=L, res=res)) + "\n")
        print(r["id"], {k: v[0] for k, v in res.items() if "bytes" not in k}, flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
