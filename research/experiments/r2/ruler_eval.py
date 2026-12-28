"""RULER (simonjegou/ruler) with real greedy answers, question added after decompression, same flow and scorer as the course's kvpress code.

Splits per (length, task) come from RandomState(0).permutation(500): 0-15 belong to the course subset, development = 16-23, validation = 24-47,
held-out = 48-79. Development may be used for design decisions, validation for choosing between finished candidates, held-out once at the end."""
import json, time
from pathlib import Path
import numpy as np
import torch

LENGTHS = ("4096", "8192", "16384")
SPLIT = {"course": (0, 16), "dev": (16, 24), "val": (24, 48), "held": (48, 80)}
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load(folder, lengths=LENGTHS):
    """{(length, task): list of rows in dataset order}; downloads the public parquet files once."""
    from huggingface_hub import snapshot_download
    import pandas as pd
    root = Path(snapshot_download("simonjegou/ruler", repo_type="dataset", local_dir=folder)); out = {}
    for n in lengths:
        files = sorted(p for p in root.rglob("*") if p.suffix in (".parquet", ".csv") and n in str(p.relative_to(root)))
        df = pd.concat([pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p) for p in files])
        for task, g in df.groupby("task", sort=True): out[n, task] = g.reset_index(drop=True)
    return out


def score(task, prediction, answer):
    """evaluation/benchmarks/ruler/calculate_metrics.py: case-insensitive substring; qa uses any reference, the rest the found fraction"""
    refs = [answer] if isinstance(answer, str) else list(answer); hit = [str(r).lower() in prediction.lower() for r in refs]
    return float(max(hit)) if task.startswith("qa") else sum(hit) / len(hit)


def samples(data, split, per_task=None, lengths=LENGTHS, tasks=None):
    lo, hi = SPLIT[split]; rows = []
    for (n, task), g in sorted(data.items()):
        if n not in lengths or (tasks and task not in tasks): continue
        for i in np.random.RandomState(0).permutation(len(g))[lo:hi][:per_task]: r = g.iloc[int(i)]; rows.append(dict(id=f"{n}/{task}/{int(i)}", length=n, task=task, context=r["context"], question=r["question"], prefix=r["answer_prefix"], answer=[r["answer"]] if isinstance(r["answer"], str) else [str(a) for a in r["answer"]], cap=int(r["max_new_tokens"])))
    rows.sort(key=lambda r: (r["id"].split("/")[2], r["length"], r["task"])); return rows


class Ruler:
    def __init__(self, E, tok, dec, out, eos=(151645, 151643)):
        self.E, self.tok, self.dec, self.eos, self.out = E, tok, dec, eos, Path(out); self.done = {}
        if self.out.exists():
            for line in self.out.read_text(encoding="utf-8").split("\n"):
                if line: r = json.loads(line); self.done[r["name"], r["id"]] = r

    def save(self, row):
        self.done[row["name"], row["id"]] = row
        with self.out.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @torch.inference_mode()
    def run(self, rows, codecs, budget=280.0, log=print):
        """codecs: {name: fn(kv, ids) -> (kv_hat, bytes)}. Resumable; returns True when every row is done for every codec."""
        t0 = time.time(); enc = lambda s: self.tok.encode(s, add_special_tokens=False, verbose=False)
        for r in rows:
            todo = [c for c in codecs if (c, r["id"]) not in self.done]; base = ("BF16", r["id"]) not in self.done
            if not todo and not base: continue
            if time.time() - t0 > budget: return False
            t = time.time(); ids = enc("<|im_start|>user\n" + r["context"]); suf = enc(r["question"] + SUFFIX + r["prefix"]); kv = self.E.prefill(ids); info = dict(id=r["id"], length=r["length"], task=r["task"], tokens=len(ids))
            if base: out = list(self.dec.run(kv, suf, r["cap"], self.eos)); text = self.tok.decode(out, skip_special_tokens=True); self.save(dict(name="BF16", score=score(r["task"], text, r["answer"]), text=text, bytes=147456 * len(ids), kl=0.0, out=out, **info))
            out = self.done["BF16", r["id"]].get("out") or enc(self.done["BF16", r["id"]]["text"])[:r["cap"]] or [self.eos[0]]; force = lambda cache: self.E.suffix_logits(cache, suf + out[:-1], tail=len(out)).log_softmax(-1); lp = force(kv)
            for c in todo:
                hat, size = codecs[c](kv, ids); kl = (lp.exp() * (lp - force(hat))).nan_to_num(0).sum(-1).mean().item(); text = self.tok.decode(self.dec.run(hat, suf, r["cap"], self.eos), skip_special_tokens=True); del hat
                self.save(dict(name=c, score=score(r["task"], text, r["answer"]), text=text, bytes=int(size), kl=kl, **info))
            log(f"{r['id'][:40]:40s} L {len(ids):5d} BF16:{self.done['BF16', r['id']]['score']:.2f} " + " ".join(f"{c}:{self.done[c, r['id']]['score']:.2f}/{self.done[c, r['id']].get('kl', 0):.3f}" for c in codecs) + f" {time.time() - t:.1f}s", flush=True); del kv, lp
        return True

    def table(self, names, ids=None, log=print):
        keep = set.intersection(*[{i for (n, i) in self.done if n == c} for c in ("BF16", *names)])
        if ids is not None: keep &= set(ids)
        log(f"{len(keep)} common samples"); base = {i: self.done["BF16", i] for i in keep}
        for c in ("BF16", *names):
            R = [self.done[c, i] for i in sorted(keep)]; perf = lambda f: 100 * sum(r["score"] for r in R if f(r)) / max(1e-9, sum(base[r["id"]]["score"] for r in R if f(r)))
            tasks = sorted({r["task"] for r in R}); log(f"{c:16s} ratio {sum(147456 * r['tokens'] for r in R) / sum(r['bytes'] for r in R):7.1f} raw {100 * sum(r['score'] for r in R) / len(R):6.2f} relative {perf(lambda r: True):6.2f} KL mean {sum(r.get('kl', 0) for r in R) / len(R):.3f} geo {np.exp(np.mean([np.log(r.get('kl', 0) + 1e-3) for r in R])):.3f} | " + " ".join(f"{n}:{perf(lambda r: r['length'] == n):.1f}" for n in LENGTHS if any(r["length"] == n for r in R)) + " | " + " ".join(f"{t.replace('niah_', '')}:{perf(lambda r: r['task'] == t):.0f}" for t in tasks))
