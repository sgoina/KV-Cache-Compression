"""All evaluation sets in one row format, for gen_eval.py and official_like.py. The question is always entered after decompression.

  suite.py OUT_DIR [SET ...]        needs the Qwen3 tokenizer, internet access for public data, and the repository's benchmark/ folder

row: id, suite, task, length ("4096" / "8192" / "16384" by true token count of the context for everything but RULER), context, question, prefix, answer [list], cap, metric
metric: a metric of benchmark/custom/scoring.py, or "ruler" (scorer of ruler_eval). Scores of different suites are never averaged raw.

Sets: loogle, longbench, longbench2, babilong, nolima (public); stress, ledger, synth (generators that exist in benchmark/custom); probe (new here).
None of these texts is used for calibration. Items of the Custom Full28 suite are left out of babilong and longbench."""
import hashlib, json, os, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = next(p for p in (Path(os.environ.get("KV_BENCH", "/nonexistent")), Path("/content/bench/benchmark"), *(q / "benchmark" for q in HERE.parents)) if (p / "custom").is_dir())
sys.path[:0] = [str(BENCH), str(BENCH / "custom/datasets")]
SIZES = {"4096": (3000, 6000), "8192": (6000, 12000), "16384": (12000, 20000)}
BABI = {("8k", "qa3", 4), ("8k", "qa5", 7), ("8k", "qa7", 46), ("8k", "qa8", 66)}
ANSWER = " Give only the answer."


def grade(row, text):
    """score in 0..1 of one answer"""
    if row.get("metric", "ruler") == "ruler":
        hit = [str(a).lower() in text.lower() for a in row["answer"]]; return float(max(hit)) if row["task"].startswith("qa") else sum(hit) / len(hit)
    if row["metric"] == "github": return github(row, text)
    if row["metric"] == "mrcr":          # grader of the dataset card: the random code first, then similarity to the wanted answer
        from difflib import SequenceMatcher
        p = row["prepend"]; return float(SequenceMatcher(None, text.removeprefix(p), row["answer"][0].removeprefix(p)).ratio()) if text.startswith(p) else 0.0
    from custom.scoring import score
    return float(score(text, row["answer"], row["metric"])["score"])


def github(row, text):
    """scorers of the pinned GitHub reference (benchmark/github): evaluate_ruler.scores (agnostic) and evaluate_transform.answer_scores, field task (aware)"""
    import string
    from collections import Counter
    words = lambda t: re.sub(r"\b(a|an|the)\b", " ", t.casefold().translate(str.maketrans("", "", string.punctuation))).split(); gold = row["answer"]
    if row["suite"] == "github_aware":
        if row["kind"] == "ledger": got = re.findall(r"(?<!\d)\d{5}(?!\d)", text); return sum(a == b for a, b in zip(got, gold)) / max(1, len(gold), len(got))
        low = text.strip().casefold(); return float(any(g.strip().casefold() in low for g in gold if g.strip()))
    if row["kind"] == "RULER": low = re.sub(r"[\x00-\x1f]", "\n", text).strip().lower(); hit = [g.lower() in low for g in gold]; return float(any(hit)) if row["task"].startswith("qa_") else sum(hit) / len(hit)
    p = words(text); return max((2 * sum((Counter(p) & Counter(words(g))).values()) / max(1, len(p) + len(words(g))) for g in gold), default=0.0)


def bucket(n): return next((k for k, (a, b) in SIZES.items() if a <= n < b), None)


def order(items, key): return sorted(items, key=lambda i: hashlib.sha256(f"r2/{key}/{i}".encode()).hexdigest())


class Builder:
    def __init__(self, tok, cache): self.tok, self.cache = tok, Path(cache); self.n = lambda s: len(tok.encode(s, add_special_tokens=False, verbose=False)); self._books = None

    def row(self, suite, task, ident, context, question, answer, cap, metric, prefix="", **extra):
        L = bucket(self.n(context)); return dict(id=f"{suite}/{task}/{ident}", suite=suite, task=task, length=L, context=context, question=question, prefix=prefix, answer=[str(a) for a in answer], cap=int(cap), metric=metric, **extra) if L else None

    def hub(self, repo, name):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo, name, repo_type="dataset", cache_dir=self.cache))

    # ---------------------------------------------------------- public data
    def longbench(self, count=32):
        import zipfile
        import numpy as np
        import lb_eval as LB
        out = []; f = self.hub("THUDM/LongBench", "data.zip")
        with zipfile.ZipFile(f) as z:
            for t, (pre, suf, cap) in LB.FORM.items():
                rows = [json.loads(l) for l in z.read(f"data/{t}.jsonl").decode("utf-8").splitlines() if l.strip()]; rows = [r for r in rows if not any(r["_id"].startswith(e) for e in LB.EXCLUDE)]; got = 0
                for i in order(range(len(rows)), f"longbench/{t}"):
                    r = rows[i]; x = self.row("longbench", t, r["_id"][:16], pre.replace("{context}", r["context"]), suf.replace("{input}", r["input"]), r["answers"], cap, "f1")
                    if x: out.append(x); got += 1
                    if got == count: break
        return out

    def longbench2(self, count=60):
        out = []; rows = json.loads(self.hub("zai-org/LongBench-v2", "data.json").read_text(encoding="utf-8"))
        for i in order(range(len(rows)), "lb2"):
            r = rows[i]
            if r["_id"] == "66f245cc821e116aacb28698": continue
            q = "\n\nQuestion: " + r["question"].strip() + "".join(f"\n{c}. {r['choice_' + c]}" for c in "ABCD") + "\nReply with only A, B, C, or D."; x = self.row("longbench2", re.sub(r"\W+", "_", r["domain"].lower()), r["_id"], r["context"], q, [r["answer"]], 16, "choice")
            if x: out.append(x)
            if len(out) == count: break
        return out

    def loogle(self, count=40):
        import pandas as pd
        out = []
        from huggingface_hub import list_repo_files
        files = [f for f in list_repo_files("simonjegou/loogle", repo_type="dataset") if f.endswith(".parquet") and "qa" in f]; print("loogle files", files)
        for f in files:
            task = f.split("/")[0]; df = pd.read_parquet(self.hub("simonjegou/loogle", f)); seen, got = {}, 0
            for i in order(range(len(df)), f"loogle/{task}"):
                r = df.iloc[i]; key = hashlib.sha256(r["context"].encode()).hexdigest()
                if seen.get(key, 0) >= 2: continue          # at most two questions per document
                a = r["answer"]; x = self.row("loogle", task, str(i), r["context"], "\n" + r["question"], [a] if isinstance(a, str) else list(a), min(64, int(r.get("max_new_tokens", 64))), "f1", prefix=r.get("answer_prefix", "") or "")
                if x: out.append(x); seen[key] = seen.get(key, 0) + 1; got += 1
                if got == count: break
        return out

    def babilong(self, count=8):
        out = []
        for size in ("4k", "8k", "16k"):
            for t in range(1, 11):
                rows = json.loads(self.hub("RMT-team/babilong", f"data/qa{t}/{size}.json").read_text(encoding="utf-8")); got = 0
                for i in order(range(len(rows)), f"babilong/{size}/{t}"):
                    if (size, f"qa{t}", i) in BABI: continue
                    r = rows[i]; x = self.row("babilong", f"qa{t}", f"{size}/{i}", r["input"], "\n\nQuestion: " + r["question"].strip() + ANSWER, [r["target"]], 32, "exact")
                    if x: out.append(x); got += 1
                    if got == count: break
        return out

    def books(self):
        if self._books is None: self._books = [self.tok.encode(self.hub("amodaresi/NoLiMa", f"haystack/rand_shuffle/rand_book_{i}.txt").read_text(encoding="utf-8"), add_special_tokens=False, verbose=False) for i in range(1, 6)]
        return self._books

    def nolima(self, count=60):
        """needles of NoLiMa in book windows of 4K, 8K and 16K tokens (own adaptation, not the upstream evaluation)"""
        needles = json.loads(self.hub("amodaresi/NoLiMa", "needlesets/needle_set.json").read_text(encoding="utf-8")); plan = [(c, t, hop) for c in needles for t in sorted(c["tests"]) for hop in c["questions"]]; out = []
        for size, n in (("4096", 4000), ("8192", 8000), ("16384", 15500)):
            for j, k in enumerate(order(range(len(plan)), f"nolima/{size}")[:count]):
                cfg, test, hop = plan[k]; rng = random.Random(f"{size}/{k}"); args = dict(zip(map(str, range(1, 9)), cfg["tests"][test]["input_args"])); book = self.books()[j % 5]; at = rng.randrange(0, len(book) - n); back = book[at:at + n]; text = self.tok.decode(back).casefold()
                names = [c for c in cfg["character_set"] if c.casefold() not in text]
                if not names: continue
                args["CHAR"] = rng.choice(names); sub = lambda s: re.sub(r"\{(\d|CHAR)\}", lambda m: args[m[1]], s); cut = int(n * (j % 11) / 10); doc = self.tok.decode(back[:cut]) + "\n" + sub(cfg["needle"]) + "\n" + self.tok.decode(back[cut:]); body = cfg["task_template"].format(haystack=doc, question=sub(cfg["questions"][hop])); end = body.index(doc) + len(doc)
                out.append(self.row("nolima", hop, f"{size}/{cfg['id']}/{test}/{cut}", body[:end], body[end:], [args["CHAR"]], 32, "substring", depth=(j % 11) / 10))
        return out

    # ---------------------------------------------------------- generators of benchmark/custom
    def fit(self, render, target, high=1500):
        low = 0
        while low < high: mid = (low + high + 1) // 2; low, high = (mid, high) if self.n(render(mid)) <= target else (low, mid - 1)
        return render(low)

    def stress(self, count=6):
        from dataset_utils import LENGTHS
        from stress_part import build
        out = []; metric = dict(exact="exact", multi="targets", hop="exact", track="exact", count="integer")
        for size, L, target in zip(SIZES, LENGTHS[:3], (4000, 8000, 15500)):
            for s in range(count):
                make, questions = build(990000 + 100 * int(size) + s, L); doc = self.fit(make, target)
                for k, (q, a) in questions.items(): out.append(self.row("stress", k, f"{size}/{s}", doc, "\n\nQuestion: " + q, a, 48, metric[k]))
        return out

    def ledger(self, count=9):
        from ledger import ledger_prompt
        out = []
        for size, n in (("4096", 4096), ("8192", 8192), ("16384", 15500)):
            for i in range(count):
                name, ids, targets, cap, _ = ledger_prompt(self.tok, n, i, 990001); text = self.tok.decode(ids).split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]; doc, q = text.rsplit("\n\nQuestion: ", 1); out.append(self.row("ledger", name.split("/")[1], f"{size}/{i}", doc, "\n\nQuestion: " + q, targets, cap, "ordered_codes"))
        return out

    def synth(self, count=3):
        from custom.synthetic_cases import ALL_TASKS, _make_sample_for_task
        text = self.tok.decode(self.books()[4][:60000]); pool = [p.strip() for p in re.split(r"\n+", text) if 120 < len(p.strip()) < 700][:200]; out = []
        for size, n in (("4096", 4096), ("8192", 8192), ("16384", 15500)):
            for t in ALL_TASKS:
                for v in range(count): c = _make_sample_for_task(self.tok, t, n, v, 990100 + v + int(size), pool); out.append(self.row("synth", t, f"{size}/{v}", c["body"], "\n\nQuestion: " + c["question"], [c["gold"]], c["max_new"] + 8, "substring"))
        return out

    # ---------------------------------------------------------- new stress tests
    def probe(self, count=3):
        out = []; books = self.books(); digits = lambda r, k: "".join(r.choice("0123456789") for _ in range(k)); hexa = lambda r, k: "".join(r.choice("0123456789abcdef") for _ in range(k)); word = lambda r: r.choice(("amber", "cobalt", "crimson", "ivory", "jade", "olive", "scarlet", "teal", "umber", "violet")) + "-" + r.choice(("falcon", "harbor", "lantern", "meadow", "otter", "pillar", "quarry", "raven", "summit", "willow"))

        def prose(r, n): b = r.choice(books); at = r.randrange(0, len(b) - n); return b[at:at + n]

        insert = self._insert

        def put(task, ident, doc, q, a, cap=32, metric="substring", **e): out.append(self.row("probe", task, ident, doc, "\n\nQuestion: " + q, a, cap, metric, **e))

        for size, n in (("4096", 4000), ("8192", 8000), ("16384", 15500)):
            for d in range(11):          # one fact at 11 depths of real prose
                r = random.Random(f"sweep/{size}/{d}"); w, c = word(r), digits(r, 7); put("position", f"{size}/{d}", insert(prose(r, n), [(int(n * d / 10), f"\nThe storage number of the {w} box is {c}.\n")]), f"What is the storage number of the {w} box? Reply with the number only.", [c], depth=d / 10)
            for s in range(count):
                r = random.Random(f"probe/{size}/{s}"); half = r.uniform(.1, .9)
                k = 8; ws = [f"{word(r)}-{i}" for i in range(k)]; cs = [digits(r, 5) for _ in ws]; put("many_needles", f"{size}/{s}", insert(prose(r, n), sorted((int(n * r.uniform(.02, .98)), f"\nThe locker code of {w} is {c}.\n") for w, c in zip(ws, cs))), f"What are the locker codes of {', '.join(ws)}? Reply with the codes in this order, separated by commas.", cs, 96, "target_recall")
                lines = [f"{hexa(r, 8)} {hexa(r, 32)}" for _ in range(n // 34)]; i = int(half * len(lines)); put("high_entropy", f"{size}/{s}", "Key and value pairs:\n" + "\n".join(lines) + "\n", f"Which value belongs to the key {lines[i].split()[0]}? Reply with the value only.", [lines[i].split()[1]], 64)
                lines = [f"Row {i}: status normal, level 40, door closed, no remarks." for i in range(n // 18)]; i = int(half * len(lines)); v = str(r.randrange(100, 999)); lines[i] = f"Row {i}: status alarm, level {v}, door closed, no remarks."; put("repetitive", f"{size}/{s}", "\n".join(lines) + "\n", "One row has the status alarm. What is its level? Reply with the number only.", [v])
                b = prose(r, n); at = int(half * n); words = self.tok.decode(b[at:at + 60]).split(); start, gold = " ".join(words[1:11]), " ".join(words[11:27]); put("quotation", f"{size}/{s}", self.tok.decode(b), f'Which 16 words follow directly after "{start}" in the text? Copy them exactly, nothing else.', [gold], 48, "f1")
                fs = [f"def f{i}(x):\n    return {'x' if i == 0 else f'f{r.randrange(max(0, i - 40), i)}(x)'} {r.choice('+-*')} {r.randrange(2, 9)}\n" for i in range(n // 17)]; i = int(half * len(fs)); put("code_constant", f"{size}/{s}", "\n".join(fs), f"Copy the return statement of the function f{i} exactly. Reply with the statement only.", [fs[i].split("\n")[1].strip()], 32, "substring")
                items = [(word(r) + f"-{i}", r.randrange(11, 99), r.randrange(2, 9)) for i in range(n // 18)]; a, b2 = r.sample(items, 2); put("math", f"{size}/{s}", "\n".join(f"Order {w}: {x} units at {p} dollars each." for w, x, p in items) + "\n", f"How many units do the orders {a[0]} and {b2[0]} contain together? Reply with the number only.", [str(a[1] + b2[1])], 16, "integer")
                rows = [[f"C{i:04d}", str(r.randrange(18, 90)), r.choice(("Lyon", "Oslo", "Porto", "Turin", "Ghent", "Malmo")), digits(r, 4), f"{r.uniform(1, 99):.2f}"] for i in range(n // 26)]; x = rows[int(half * len(rows))]; put("table", f"{size}/{s}", "id,age,city,pin,balance\n" + "\n".join(map(",".join, rows)) + "\n", f"In the table, what are the city and the pin of {x[0]}? Reply as: city, pin.", [x[2], x[3]], 24, "target_recall")
                seqs = [f">s{i}\n" + "".join(r.choice("ACGT") for _ in range(60)) for i in range(n // 44)]; i = int(half * len(seqs)); put("dna", f"{size}/{s}", "\n".join(seqs) + "\n", f"What are the first 12 letters of the sequence s{i}? Reply with the letters only.", [seqs[i].split("\n")[1][:12]], 24)
                for lang, (line, fact, q) in LANG.items():
                    fill = []; r2 = random.Random(f"{lang}/{size}/{s}")
                    while self.n("\n".join(fill)) < n - 200: fill += [line.format(a=r2.randrange(100, 999), b=r2.randrange(1, 60), c=digits(r2, 4)) for _ in range(40)]
                    v = digits(r2, 6); fill.insert(int(half * len(fill)), fact.format(v=v)); put(f"language_{lang}", f"{size}/{s}", "\n".join(fill) + "\n", q, [v])
        return out

    def _insert(self, ids, notes):
        parts, last = [], 0
        for p, t in notes: parts += [self.tok.decode(ids[last:p]), t]; last = p
        return "".join(parts + [self.tok.decode(ids[last:])])


LANG = {"zh": ("第{a}號倉庫在第{b}天收到{c}件貨物，檢查後沒有發現問題。", "南門保險箱的密碼是{v}。", "南門保險箱的密碼是什麼？只回答數字。"),
        "ja": ("第{a}倉庫は{b}日目に{c}個の荷物を受け取り、検査で問題はありませんでした。", "南門の金庫の暗証番号は{v}です。", "南門の金庫の暗証番号は何ですか。数字だけで答えてください。"),
        "de": ("Das Lager {a} erhielt am Tag {b} insgesamt {c} Pakete, die Prüfung ergab keine Mängel.", "Der Code des Tresors am Südtor lautet {v}.", "Wie lautet der Code des Tresors am Südtor? Antworte nur mit der Zahl."),
        "es": ("El almacén {a} recibió {c} paquetes el día {b} y la revisión no encontró problemas.", "El código de la caja fuerte de la puerta sur es {v}.", "¿Cuál es el código de la caja fuerte de la puerta sur? Responde solo con el número."),
        "ru": ("Склад {a} получил {c} посылок на {b}-й день, проверка не выявила проблем.", "Код сейфа у южных ворот: {v}.", "Какой код у сейфа у южных ворот? Ответь только числом."),
        "ar": ("استلم المستودع {a} عدد {c} طردا في اليوم {b} ولم يجد الفحص أي مشكلة.", "رمز الخزنة عند البوابة الجنوبية هو {v}.", "ما هو رمز الخزنة عند البوابة الجنوبية؟ أجب بالرقم فقط.")}


def main(out, *sets):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("KV_MODEL", "Qwen/Qwen3-8B")); b = Builder(tok, os.environ.get("KV_DATA", "/content/data")); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for s in sets or ("probe", "stress", "ledger", "synth", "babilong", "nolima", "longbench", "longbench2", "loogle"):
        try: made = getattr(b, s)()
        except Exception as e: print(s, "FAILED", repr(e)[:300], flush=True); continue
        rows = [r for r in made if r]; ids = [r["id"] for r in rows]; assert len(set(ids)) == len(ids), s; data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(); (out / f"{s}.jsonl").write_bytes(data); per = {}
        for r in rows: per[r["length"]] = per.get(r["length"], 0) + 1
        print(s, len(rows), "rows,", len(made) - len(rows), "outside 3K-20K,", per, len({r["task"] for r in rows}), "tasks, sha256", hashlib.sha256(data).hexdigest()[:16], flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
