"""Use a byte-verified upstream evaluator. Split QA is reported separately."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
import zipfile

from probe import ROOT, NAMES, load_codec

PIN = "dc8bcc708cd93564b68f217e6ba514085f6d4f8a"
UPSTREAM = f"https://raw.githubusercontent.com/sgoina/KV-Cache-Compression/{PIN}/"
HASHES = {
    "benchmark.py":"2243b71cda81b3861d64bb1164364ee5b212a07701ba112828867413a3619814",
    "benchmark_ledger.py":"83e4bd43de11a39c8298e96fe356e782de457e5efabe27e5bb02e45e0bc09002",
    "compress.py":"20d65ee5b60430ef8e46b1d56fdc3215b5b17821f6c1dcc17beec3522e51addb",
    "evaluate_transform.py":"f341df11202d6480d7f3593673ab4c3532f10262df603383915ddf6cd13d29f0",
}
DATA_URL = "https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip"
DATA_SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
QUICK = ("ledger/join/4096/1", "2wikimqa/84", "ledger/revision/4096/0",
         "ledger/revision/8193/3", "ledger/list/4096/2", "ledger/join/8193/4",
         "ledger/join/4096/4", "ledger/list/4096/5")


def check_file(path, digest, url, fetch):
    if not path.is_file() and fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp)/"download"
            with urlopen(url, timeout=120) as src, part.open("xb") as dst:
                while block := src.read(1024**2):
                    dst.write(block)
            check_file(part, digest, url, False)
            if not path.exists():
                part.rename(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run prepare first.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {path}")


def split(tok, case, timing, archive):
    ids = case.ids
    if timing == "aware":
        marker = tok.convert_tokens_to_ids("<|im_start|>")
        n = max(i for i,v in enumerate(ids) if v == marker)
    elif case.kind == "ledger":
        marker = tok.encode("Question", add_special_tokens=False)
        n = max(i for i in range(len(ids)) if ids[i:i+len(marker)] == marker)
    else:
        ds, idx = case.name.split("/")
        with zipfile.ZipFile(archive) as z, z.open(f"data/{ds}.jsonl") as lines:
            row = json.loads(next(s for i,s in enumerate(lines) if i == int(idx)))
        messages = [
            {"role":"system","content":"Answer the question using the provided documents. Give a short answer."},
            {"role":"user","content":"Documents:\n"+row["context"]+"\n\nQuestion: "+row["input"]}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if tok.encode(prompt, add_special_tokens=False) != ids:
            raise ValueError("Prompt drift")
        prefix = tok.encode(prompt.rsplit("\n\nQuestion: "+row["input"],1)[0],add_special_tokens=False)
        n = next((i for i,(x,y) in enumerate(zip(prefix,ids)) if x != y), len(prefix))
    if not 0 < n < len(ids):
        raise ValueError("Invalid boundary")
    return ids[:n], ids[n:]


def generate(model, kv, n, suffix, limit, base):
    import torch
    device = model.get_input_embeddings().weight.device
    cache = base.cache_from_pairs(model.config, kv)
    step = torch.tensor([suffix], device=device)
    eos = model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    result = []
    for _ in range(limit):
        pos = torch.arange(n, n+step.size(1), device=device)
        out = model(input_ids=step, position_ids=pos[None], cache_position=pos,
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        n += step.size(1)
        cache = out.past_key_values
        step = out.logits[:, -1:].argmax(-1).to(device)
        token = step.item()
        if token in stop:
            break
        result.append(token)
    return result


def compare(a, ref, base, case, model, tok, devices, prefix, suffix):
    import torch
    cls = load_codec(a.version)
    enc = cls(model, tok)
    x = torch.tensor([prefix], device=model.get_input_embeddings().weight.device)
    window = enc.query_window
    kv, q = base.prefill(model, x, window, a.chunk, observers=(enc.observe_prefill,))
    base.cast_cache(kv, torch.bfloat16)
    q = [v.bfloat16() for v in q]
    raw = sum(t.nbytes for pair in kv for t in pair)
    def score(pairs):
        ids = generate(model, pairs, len(prefix), suffix, case.limit, base)
        text = tok.decode(ids, skip_special_tokens=True).strip()
        return dict(text=text, tokens=len(ids), **ref.answer_scores(text, case.targets, case.kind))
    bf = score([(k.clone(),v.clone()) for k,v in kv])
    base.synchronize(*devices)
    start = time.perf_counter()
    blob = enc.compress(kv, q, dict(context_length=len(prefix), input_ids=x, query_window=window))
    base.synchronize(*devices)
    encode = time.perf_counter()-start
    del enc, kv, q
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"cache.pt"
        torch.save(blob, path)
        size = path.stat().st_size
        del blob
        data = torch.load(path, weights_only=True)
        dec = cls(model, tok)
        base.synchronize(*devices)
        start = time.perf_counter()
        restored = dec.decompress(data)
        base.synchronize(*devices)
        decode = time.perf_counter()-start
    return dict(reference=bf, candidate=score(restored), raw=raw, bytes=size,
                ratio=raw/size, encode_s=encode, decode_s=decode)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare","check","reference","split"])
    p.add_argument("--version", choices=NAMES, default="U3p")
    p.add_argument("--model", type=Path)
    p.add_argument("--cache", type=Path, default=ROOT/".cache")
    p.add_argument("--suite", choices=["smoke","quick","full"], default="smoke")
    p.add_argument("--timing", choices=["aware","agnostic"], default="aware")
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--gpu-memory", default="")
    p.add_argument("--cpu-memory", default="12GiB")
    a = p.parse_args()
    upstream = a.cache.resolve()/PIN
    a.data = a.cache.resolve()
    for name, digest in HASHES.items():
        check_file(upstream/name, digest, UPSTREAM+name, a.action=="prepare")
    if a.suite != "smoke" or a.action in ("reference","prepare"):
        check_file(a.data/"longbench.zip", DATA_SHA, DATA_URL, a.action=="prepare")
    if a.action == "prepare":
        print("Reference and LongBench hashes verified")
        return
    if not a.model:
        p.error("--model is required")
    a.model = a.model.resolve()
    if a.action == "reference":
        if a.timing != "aware" or a.suite != "full":
            p.error("Upstream reference requires --suite full --timing aware")
        cmd = [sys.executable,"-B",str(upstream/"evaluate_transform.py"),"--model",str(a.model),
               "--data",str(a.data),"--no-scalar","--codec-package",str(ROOT/"submission"/a.version),
               "--ledger","6","--holdout","--qa-seed","20261212","--qa-samples","2","--seed","20261212",
               "--no-continuation","--tail-tokens","256","--prefill-chunk-size",str(a.chunk),
               "--device",a.device,"--gpu-memory",a.gpu_memory,"--cpu-memory",a.cpu_memory]
        return subprocess.call(cmd)
    sys.path.insert(0,str(upstream))
    import torch
    import benchmark as base
    import evaluate_transform as ref
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    a.lengths = [4096] if a.suite=="smoke" else [4096,8193,16384]
    a.seed = a.qa_seed = 20261212
    a.case_start = a.retrieval = 0
    a.ledger = 2 if a.suite=="smoke" else 6
    a.qa_samples = 0 if a.suite=="smoke" else 2
    a.holdout = a.no_continuation = True
    a.quick = False
    a.tail_tokens = 256
    a.model_dtype = "bf16"
    cases = {c.name:c for c in ref.benchmark_cases(a,tok)}
    ids = QUICK if a.suite=="quick" else tuple(cases)
    if len(ids) != {"quick":8,"smoke":2,"full":30}[a.suite]:
        raise ValueError("Incomplete suite")
    items = [(cases[i], *split(tok,cases[i],a.timing,a.data/"longbench.zip")) for i in ids]
    if a.action=="check":
        for case,prefix,suffix in items:
            print(case.name,len(prefix),len(suffix),case.limit)
        return
    model,tok,devices = base.load_model(a)
    scores = []
    with torch.inference_mode():
        for case,prefix,suffix in items:
            row = compare(a,ref,base,case,model,tok,devices,prefix,suffix)
            scores.append(row)
            print(json.dumps(dict(case=case.name,version=a.version,timing=a.timing,**row)),flush=True)
    totals = dict(ratio=sum(r["raw"] for r in scores)/sum(r["bytes"] for r in scores))
    for key in ("task","match","f1"):
        baseline = sum(r["reference"][key] for r in scores)
        totals[key] = 100*sum(r["candidate"][key] for r in scores)/baseline if baseline else None
    print(json.dumps(totals))


if __name__ == "__main__":
    sys.exit(main())
