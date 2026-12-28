"""LongBench question answering as a second development set (natural documents, no truncation), in the row format of ruler_eval.

Public data, used for evaluation only. Splits per task come from RandomState(1): development 0-7, validation 8-31, held-out 32-63.
Items that belong to the hold-out suite of this repository are excluded."""
import json, zipfile
from pathlib import Path
import numpy as np

PASSAGES = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
FORM = {t: (PASSAGES + "\n\nThe following are given passages.\n{context}", "\n\n" + PASSAGES + "\n\nQuestion: {input}\nAnswer:", 32) for t in ("hotpotqa", "2wikimqa", "musique")}
FORM["triviaqa"] = ("Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}", "\n\nAnswer the question based on the given passage. Only give me the answer and do not output any other words.\n\n{input}", 32)
FORM["multifieldqa_en"] = ("Read the following text and answer briefly.\n\n{context}", "\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:", 64)
FORM["qasper"] = ("You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible.\n\nArticle: {context}", "\n\nAnswer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:", 64)
SPLIT = {"dev": (0, 8), "val": (8, 32), "held": (32, 64)}
EXCLUDE = ("04b588ff2dea15f4a9c4fdba", "89530e21fb2f36eb499cea02", "9fe92e20febe504670266d63", "160075b535e7b0c17c873ce4", "cffc706d1ed5ecaa2b18b058")


def load(folder, tok, lo=3500, hi=16000):
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset", local_dir=folder); out = {}
    with zipfile.ZipFile(f) as z:
        for t in FORM:
            rows = [json.loads(l) for l in z.read(f"data/{t}.jsonl").decode("utf-8").splitlines() if l.strip()]; keep = []
            for r in rows:
                n = len(tok.encode(r["context"], add_special_tokens=False, verbose=False))
                if lo <= n <= hi and not any(r["_id"].startswith(e) for e in EXCLUDE): keep.append(r)
            out[t] = keep
    return out


def samples(data, split, per_task):
    a, b = SPLIT[split]; rows = []
    for t, g in sorted(data.items()):
        pre, suf, cap = FORM[t]
        for i in np.random.RandomState(1).permutation(len(g))[a:b][:per_task]:
            r = g[int(i)]; rows.append(dict(id=f"lb/{t}/{r['_id'][:16]}", length="lb", task=f"qa_{t}", context=pre.replace("{context}", r["context"]), question=suf.replace("{input}", r["input"]), prefix="", answer=list(r["answers"]), cap=cap))
    return rows
