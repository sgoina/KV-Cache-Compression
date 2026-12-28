"""Rebuilds every table of the README from the raw rows.   python results/make_tables.py
Writes results/items.csv (one line per tested item) and results/summary.csv. Standard library only; intervals: 4,000 bootstrap draws, seed 0."""
import csv, json, random
from pathlib import Path
H = Path(__file__).resolve().parent; RAW = H / "raw"


def read(p):
    p = RAW / p
    return {r["id"]: r for r in map(json.loads, p.open(encoding="utf-8")) if r.get("status", "OK") == "OK"} if p.exists() else {}


def official(d, other=None): return read(f"{d}/bf16.jsonl"), read(f"{d}/decompress.jsonl"), read(f"{other}/decompress.jsonl") if other else {}, read(f"{d}/compress.jsonl"), read(f"{other}/compress.jsonl") if other else {}


GA, GB, CU, SD, SF, TD, TF, MR, HE = ("1a GitHub, question after decompression", "1b GitHub, whole prompt", "2 Custom Full28", "3 720 set, question after decompression", "3 720 set, whole prompt",
                                      "3 third batch, question after decompression", "3 third batch, whole prompt", "3 MRCR", "4 RULER held-out")
L4, RTX = ("NVIDIA L4 24 GB", "Google Colab Pro"), ("NVIDIA GeForce RTX 3060 12 GB", "own PC, WSL2")          # GPU and platform of every run
items = []


def add(where, test, bf, dm, ac, cm=None, ca=None):
    for i, r in dm.items():
        if i not in bf: continue
        name = test if isinstance(test, str) else test(i); size = lambda row, c: row.get("serialized_bytes") or (c or {}).get(i, {}).get("bytes")
        ruler = i.startswith("ruler") or "ruler" in i or "agnostic/" in i and any(k in i for k in ("niah", "cwe", "fwe", "/vt", "qa_1", "qa_2")); a = ac.get(i)
        items.append(dict(test=name, gpu=where[0], platform=where[1], id=i, kind="RULER" if ruler else "other", tokens=r.get("prefix_tokens") or r["tokens"], bf16=bf[i]["score"], dm1u=r["score"], autocache=a["score"] if a else None, dm1u_bytes=size(r, cm), autocache_bytes=size(a, ca) if a else None))


add(L4, lambda i: GA if i.startswith("agnostic") else GB, *official("gh_dm1u", "gh_1328"))
add(RTX, CU, read("custom/all-agnostic/agnostic-bf16.jsonl"), read("custom/dm1u-all-agnostic/agnostic-v6_dm1u.jsonl"), read("custom/old1328-all-agnostic/agnostic-1328.jsonl"))
add(L4, SD, *(read(f"anchor/doc-{x}.jsonl") for x in ("bf16", "dm1t", "1328"))); add(L4, SD, *official("l1_dm1u", "l1_1328")); add(L4, SD, *official("l2_dm1u", "l2_1328"))
add(L4, SF, *(read(f"anchor/full-{x}.jsonl") for x in ("bf16", "dm1t", "1328"))); add(L4, SF, *official("f1_dm1u"))
add(RTX, TD, *(read(f"third_batch/doc-{x}.jsonl") for x in ("bf16", "dm1t", "1328"))); add(RTX, TF, read("third_batch/full-bf16.jsonl"), read("third_batch/full-dm1t.jsonl"), {})
add(L4, MR, *official("mrcr_dm1u", "mrcr_1328"))
for k in "1234": add(L4, HE, *official(f"held{k}_dm1u", f"held{k}_1328"))

random.seed(0); rel = lambda S, k: 100 * sum(p[k] for p in S) / sum(p["bf16"] for p in S)


def line(name, S):
    z = sorted(rel(random.choices(S, k=len(S)), "dm1u") for _ in range(4000)); P = [p for p in S if p["autocache"] is not None]
    d = sorted((lambda T: rel(T, "dm1u") - rel(T, "autocache"))(random.choices(P, k=len(P))) for _ in range(4000)) if P else None
    out = dict(set=name, gpu=" + ".join(sorted({p["gpu"] for p in S})), items=len(S), ratio=round(147456 * sum(p["tokens"] for p in S) / sum(p["dm1u_bytes"] for p in S), 1), dm1u=round(rel(S, "dm1u"), 1), low=round(z[200], 1), high=round(z[3799], 1),
               losses_only=round(100 * sum(min(p["dm1u"], p["bf16"]) for p in S) / sum(p["bf16"] for p in S), 1), better=sum(p["dm1u"] > p["bf16"] + 1e-9 for p in S), worse=sum(p["dm1u"] < p["bf16"] - 1e-9 for p in S))
    out |= dict(paired_items=len(P), paired_dm1u=round(rel(P, "dm1u"), 1), paired_autocache=round(rel(P, "autocache"), 1), diff_low=round(d[200], 1), diff_high=round(d[3799], 1)) if P else dict.fromkeys(("paired_items", "paired_dm1u", "paired_autocache", "diff_low", "diff_high"))
    return out


rows = [line(t, [p for p in items if p["test"] == t]) for t in (GA, GB, CU, SD, SF, TD, TF, MR, HE)]
rows += [line("1a RULER", [p for p in items if p["test"] == GA and p["kind"] == "RULER"]), line("1a LongBench", [p for p in items if p["test"] == GA and p["kind"] != "RULER"]),
         line("1b Ledger", [p for p in items if p["test"] == GB and "ledger" in p["id"]]), line("1b LongBench", [p for p in items if p["test"] == GB and "ledger" not in p["id"]]), line("1 both GitHub sets", [p for p in items if p["test"] in (GA, GB)]),
         line("RULER, all", [p for p in items if p["kind"] == "RULER"]), line("other, all", [p for p in items if p["kind"] != "RULER"]), line("16K (12,000 tokens or more)", [p for p in items if p["tokens"] >= 12000]), line("L4 only", [p for p in items if "L4" in p["gpu"]]), line("RTX 3060 only", [p for p in items if "3060" in p["gpu"]]), line("ALL", items)]
for name, data in (("items.csv", items), ("summary.csv", rows)):
    with open(H / name, "w", encoding="utf-8", newline="") as f: w = csv.DictWriter(f, data[0], lineterminator="\n"); w.writeheader(); w.writerows(data)
for r in rows: print(" | ".join("" if v is None else str(v) for v in r.values()))
