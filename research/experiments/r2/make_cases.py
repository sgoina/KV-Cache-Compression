"""Build .cache/r2/cases.jsonl: agnostic (document, question) token splits for dev and holdout evaluation. CPU only."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R / "benchmark"))
from transformers import AutoTokenizer
from custom.prompts import prompt
tok = AutoTokenizer.from_pretrained("Qwen3-8B", local_files_only=True)
out = []
for name, split in (("sv2_dev_le8k", "dev"),):
    for line in (R / f".cache/r2/old/research_claude/ac/{name}.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        pre, suf = prompt(tok, r["input"], r["question_offset"], "agnostic")
        out.append(dict(id=r["index"], split=split, pre=pre, suf=suf, answers=r["outputs"], cap=r["max_new_tokens"], metric=None))
for line in (R / "benchmark/custom/suites/cases.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    pre, suf = prompt(tok, r["input"], r["question_offset"], "agnostic")
    assert len(pre) == r["agnostic_prefix"], r["id"]
    out.append(dict(id=r["id"], split="c_" + r["split"], pre=pre, suf=suf, answers=r["answers"], cap=r["cap"], metric=r["metric"], doc=r["document"][:12]))
path = R / ".cache/r2/cases.jsonl"
with path.open("w", encoding="utf-8", newline="\n") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
for r in out: print(r["split"], r["id"][:44], len(r["pre"]), len(r["suf"]), r["cap"], r["metric"], str(r["answers"])[:60])
