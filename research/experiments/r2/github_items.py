"""Exports the pinned cases of the existing GitHub reference benchmark (benchmark/github) as token rows for official_like.py.

  github_items.py MODEL OUT.jsonl            46 agnostic (26 RULER + 6 LongBench, 8 + 6 recheck) and 30 aware cases; prompts are checked against the pinned hashes

Difference to the original runner (two T4, FP16, 18/18 layers): one GPU, BF16, own generation loop. Prompts, answer limits and scorers are the original ones.
row: id, suite "github_agnostic" / "github_aware", batch, ids (whole prompt), cut (number of prompt tokens that are compressed), answer, cap, metric "github", kind.
Agnostic: cut = end of the document, the question follows after decompression. Aware: the whole prompt except its last token is compressed (the original replays the last token)."""
import collections, json, re, string, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]


def normalize(s): return re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in s.lower() if c not in set(string.punctuation))).split()


def main(model, out):
    sys.path.insert(0, str(ROOT)); from benchmark.github import reference as R
    cache = ROOT / ".cache/benchmark-v3"; archive = ROOT / ".cache/longbench/data.zip"; rows = []
    for timing in ("agnostic", "aware"):
        chosen = R.metadata(timing); pinned = R.snapshot(timing, cache); cases = R.checked_cases(timing, model, archive, cache, chosen, pinned)
        for c, m in zip(cases, chosen, strict=True):
            if timing == "aware": rows.append(dict(id=f"aware/{c.name}", suite="github_aware", batch=m["batch"], task=c.name.split("/")[0] + ("_" + c.name.split("/")[1] if c.kind == "ledger" else ""), kind=c.kind, ids=list(c.ids), cut=len(c.ids) - 1, answer=list(c.targets), cap=c.limit))
            else: rows.append(dict(id=f"agnostic/{m['batch']}/{c['name']}", suite="github_agnostic", batch=m["batch"], task=c["task"], kind=c["suite"], ids=list(c["ids"]), cut=c["context_length"], answer=list(c["targets"]), cap=c["limit"]))
    for r in rows: r["length"] = str(min((4096, 8192, 16384), key=lambda n: abs(n - len(r["ids"])))); r["metric"] = "github"
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"); print(len(rows), "cases", collections.Counter((r["suite"], r["batch"], r["kind"], r["length"]) for r in rows))


if __name__ == "__main__": main(*sys.argv[1:3])
