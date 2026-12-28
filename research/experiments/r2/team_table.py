"""Three separately listed results for the team: GitHub reference, own Custom benchmark, RULER and the other sets.

  team_table.py SPEC.json OUT_DIR     writes items.csv (one line per item and candidate), summary.csv, RESULTS.md (tables only) and copies the raw rows to OUT_DIR/raw

SPEC: {"names": {candidate: label}, "sources": [{"kind": "official" | "custom" | "anchor" | "bulk", "benchmark": "GitHub" | "Custom" | "RULER / other sets", "candidate": ..., "path": ..., "bf16": ..., "variant": ...}]}
official: folder of official_like.py (real files, separate processes); custom: folder of benchmark/custom runs (real files); bulk: jsonl of gen_eval / bulk (size from code lengths).
Relative performance = sum of scores / sum of BF16 scores on the same items; items where BF16 has no points stay in the item count and in the raw score."""
import csv, json, math, shutil, sys
from collections import defaultdict
from pathlib import Path


def rows(p): return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").split("\n") if l.strip()]


def match(gold, text, task=""):
    """string match of the rules: share of the reference strings found in the answer, ignoring case; for qa tasks one is enough"""
    hit = [str(g).lower() in text.lower() for g in gold]; return float(max(hit)) if task.startswith("qa") or task in ANY else sum(hit) / len(hit)


ANY = {"multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "triviaqa", "narrativeqa", "qasper"}          # several references are alternatives


def load(s):
    gold = {r["id"]: r["answer"] for f in s.get("items", []) for r in rows(f)}
    out = []; p = Path(s["path"]); add = lambda i, st, t, n, tok, b, sc, bf, real, sec=None, hit=None, bfhit=None: out.append(dict(benchmark=s["benchmark"], candidate=s["candidate"], set=st, task=t, id=i, length=n, tokens=tok, bytes=b, ratio=round(147456 * tok / b, 2), score=sc, bf16=bf, real_file=real, seconds=sec, match=hit, bf16_match=bfhit))
    if s["kind"] == "official":
        c = {r["id"]: r for r in rows(p / "compress.jsonl")}; d = {r["id"]: r for r in rows(p / "decompress.jsonl")}; b = {r["id"]: r for r in rows(Path(s["bf16"]) / "bf16.jsonl")}
        for i, r in d.items():
            if i in b: add(i, r["suite"], r["task"], r["length"], r["tokens"], c[i]["bytes"], r["score"], b[i]["score"], 1, round(c[i]["prefill_s"] + c[i]["compress_s"] + c[i]["save_s"] + r["load_s"] + r["decompress_s"] + r["decode_s"], 1), *((match(gold[i], r["text"], r["task"]), match(gold[i], b[i]["text"], r["task"])) if i in gold else ()))
    elif s["kind"] in ("custom", "anchor"):                                                # anchor: rows of anchor_eval.py, path and bf16 are files
        b = {r["id"]: r for r in rows(s["bf16"] if s["kind"] == "anchor" else next(p.glob("*-bf16.jsonl"))) if r["status"] == "OK"}
        for r in rows(p if s["kind"] == "anchor" else p / s["variant"]):
            if r["id"] in b and r["status"] == "OK": add(r["id"], r["source"], r["metric"], str(min((4096, 8192, 16384), key=lambda n: abs(n - r["prefix_tokens"]))), r["prefix_tokens"], r["serialized_bytes"], r["score"], b[r["id"]]["score"], 1, round(r["end_to_end_s"], 1), r["substring"], b[r["id"]]["substring"])
    else:
        bf = {r["id"]: r["text"] for f in (p, *s.get("refs", [])) for r in rows(f) if r["name"] == "BF16"}
        for r in rows(p):
            if r["name"] == s["variant"]: i = r["id"]; add(i, r.get("suite", "ruler"), r["task"], r["length"], r["tokens"], r["bytes"], r["score"], r["bf16"], 0, None, *((match(gold[i], r["text"], r["task"]), match(gold[i], bf[i], r["task"])) if i in gold and i in bf else ()))
    return list({r["id"]: r for r in out}.values())


def stat(R):
    base = sum(r["bf16"] for r in R); s = sum(r["score"] for r in R); n = len(R); p = s / base if base else float("nan"); err = 1.64 * math.sqrt(sum((r["score"] - p * r["bf16"]) ** 2 for r in R) * n / max(1, n - 1)) / base if base else float("nan")
    m = [r for r in R if r["match"] is not None]; mb = sum(r["bf16_match"] for r in m)
    return dict(items=n, ratio=round(147456 * sum(r["tokens"] for r in R) / sum(r["bytes"] for r in R), 1), performance=round(100 * p, 2), error90=round(100 * err, 2), raw_score=round(100 * s / n, 2), bf16_raw=round(100 * base / n, 2), match_performance=round(100 * sum(r["match"] for r in m) / mb, 2) if len(m) == n and mb else None, worse=sum(r["score"] < r["bf16"] - 1e-9 for r in R), better=sum(r["score"] > r["bf16"] + 1e-9 for r in R), real_file=int(all(r["real_file"] for r in R)))


def main(spec, out):
    spec = json.loads(Path(spec).read_text(encoding="utf-8")); out = Path(out); (out / "raw").mkdir(parents=True, exist_ok=True); A = []; label = lambda c: spec["names"].get(c, c)
    for s in spec["sources"]:
        A += load(s)
        for q in (s["path"], s.get("bf16")):
            if q: q = Path(q); [shutil.copyfile(f, out / "raw" / (f.name if q.is_file() else f"{q.name}__{f.name}")) for f in ([q] if q.is_file() else q.glob("*.jsonl"))]
    for b in spec.get("common", []):                                                             # these benchmarks compare the candidates on the items that all of them have finished
        both = set.intersection(*({r["id"] for r in A if r["benchmark"] == b and r["candidate"] == c} for c in {r["candidate"] for r in A if r["benchmark"] == b})); A = [r for r in A if r["benchmark"] != b or r["id"] in both]
    with (out / "items.csv").open("w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(A[0])); w.writeheader(); w.writerows(A)
    S, md = [], []; order = list(dict.fromkeys(s["benchmark"] for s in spec["sources"]))
    for b in order:
        md += [f"\n### {b}\n", "| 候選 | 資料集 | 題數 | 壓縮倍率 | 相對表現 (BF16 = 100) | 90% 誤差 | 原始分數 / BF16 | 字串比對相對表現 | 變差 / 變好 | 檔案大小 |", "|---|---|--:|--:|--:|--:|--:|--:|--:|---|"]
        for c in dict.fromkeys(r["candidate"] for r in A if r["benchmark"] == b):
            R = [r for r in A if r["benchmark"] == b and r["candidate"] == c]; G = defaultdict(list)
            for r in R: G[r["set"]].append(r)
            for name, g in [("全部", R)] + (sorted(G.items()) if len(G) > 1 else []):
                t = stat(g); S.append(dict(benchmark=b, candidate=c, set=name, **t)); md.append(f"| {label(c)} | {name} | {t['items']} | {t['ratio']:,.0f}× | {t['performance']:.2f} | ±{t['error90']:.2f} | {t['raw_score']:.1f} / {t['bf16_raw']:.1f} | {'–' if t['match_performance'] is None else format(t['match_performance'], '.2f')} | {t['worse']} / {t['better']} | {'真實檔案' if t['real_file'] else '估計'} |")
    with (out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f: w = csv.DictWriter(f, list(S[0])); w.writeheader(); w.writerows(S)
    (out / "TABLES.md").write_text("\n".join(md) + "\n", encoding="utf-8"); print("\n".join(md))


if __name__ == "__main__": main(*sys.argv[1:3])
