"""my port of the pinned scorers against the original functions on real answers and altered copies"""
import json, random, sys
from pathlib import Path
from statistics import mean
import suite
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from benchmark.github import reference as R
import re
a = R.source_fragment(R.snapshot("aware", ROOT / ".cache/benchmark-v3") / "evaluate_transform.py", {"normalize", "qa_score", "answer_scores"}, {"re", "string", "collections"}); g = R.source_fragment(R.snapshot("agnostic", ROOT / ".cache/benchmark-v3") / "evaluate_ruler.py", {"scores"}, {"re", "statistics"}); g.qa_score = a.qa_score
rng = random.Random(0); n = 0
for r in map(json.loads, open(ROOT / ".cache/r2/github_items.jsonl", encoding="utf-8")):
    for _ in range(40):
        w = " ".join(r["answer"]).split(); rng.shuffle(w); t = rng.choice((", ".join(r["answer"]), " ".join(w[:rng.randint(0, len(w))]), "The answer is: " + rng.choice(r["answer"]) + ".", "12345, 54321", "\n" + rng.choice(r["answer"]).upper()))
        want = a.answer_scores(t, r["answer"], r["kind"])["task"] if r["suite"] == "github_aware" else g.scores(r["kind"], r["task"], t, r["answer"])["score"]; assert abs(suite.grade(r, t) - want) < 1e-9, (r["id"], t, want, suite.grade(r, t)); n += 1
print("PASS", n, "answers scored like the original")
