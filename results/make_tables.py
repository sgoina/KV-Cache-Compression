"""Rebuilds every table of the README from the raw rows.   python results/make_tables.py
Writes results/items.csv (one line per tested item), results/summary.csv and results/history.csv (earlier submissions). Standard library only; intervals: 4,000 bootstrap draws, seed 0."""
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

# earlier submissions: (name, official ratio, official public score, rows); every column compares all versions on the same items, question after decompression
OLD = [("#79 K3V2", 5.65, 99.44, "79"), ("#344 B Aggressive", 8.44, 58.10, "344"), ("#247 cross-layer PCA (match probable)", 10.37, 83.64, "247"), ("#503 joint PCA", 11.87, 96.81, "503"), ("#783 KVTC + KVzap", 15.14, 99.87, "783"), ("#508 G E8 (match probable)", 18.56, 79.80, "508"),
       ("#579 J Aggressive", 29.01, 21.79, "579"), ("V26X", 29.9, 66.73, "V26X"), ("U3p", 39.0, 87.70, "U3p"), ("#1328 AutoCache", 71.5, 97.11, "1328"), ("#1410 AutoCache + entropy coding", 88.5, 97.11, None), ("dm1u", None, None, "dm1t")]
get = lambda k: (read(f"anchor/doc-{k}.jsonl") or read(f"history/doc-{k}.jsonl")) if k else {}
base = read("anchor/doc-bf16.jsonl"); X = {n: get(k) for n, _, _, k in OLD}; cb = read("custom/all-agnostic/agnostic-bf16.jsonl")
few = sorted(set(base).intersection(*(x for x in X.values() if x))); many = sorted(set(base).intersection(*(x for x in X.values() if len(x) >= 140))); hist = []
for n, ratio, score, k in OLD:
    x = X[n]; cu = read("custom/dm1u-all-agnostic/agnostic-v6_dm1u.jsonl") if n == "dm1u" else read(f"custom/old{k}-all-agnostic/agnostic-{k}.jsonl"); row = dict(version=n, official_ratio=ratio, official_public=score)
    for name, K in (("few", few), ("many", many)):
        ok = x and all(i in x for i in K); r = lambda S: 100 * sum(x[i]["score"] for i in S) / sum(base[i]["score"] for i in S); z = sorted(r(random.choices(K, k=len(K))) for _ in range(4000)) if ok else None
        row |= {f"{name}_items": len(K) if ok else None, f"{name}_score": round(r(K), 1) if ok else None, f"{name}_low": round(z[200], 1) if ok else None, f"{name}_high": round(z[3799], 1) if ok else None}
    K = [i for i in cu if i in cb]; hist.append(row | dict(custom_items=len(K) or None, custom_score=round(100 * sum(cu[i]["score"] for i in K) / sum(cb[i]["score"] for i in K), 1) if K else None))
with open(H / "history.csv", "w", encoding="utf-8", newline="") as f: w = csv.DictWriter(f, hist[0], lineterminator="\n"); w.writeheader(); w.writerows(hist)
for r in hist: print(" | ".join("" if v is None else str(v) for v in r.values()))
for r in rows: print(" | ".join("" if v is None else str(v) for v in r.values()))
