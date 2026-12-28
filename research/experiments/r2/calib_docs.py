"""Assemble the calibration documents: public text windows, CPython source, and generic synthetic records.
Nothing here is taken from (or templated after) the evaluation suites."""
import json, random, re, string, sysconfig, uuid
from pathlib import Path

STD = ("argparse.py", "typing.py", "dataclasses.py", "asyncio/base_events.py", "json/decoder.py", "http/client.py", "statistics.py", "csv.py", "heapq.py", "ast.py")
WORDS = ("amber basil cedar delta ember fjord grove harbor indigo juniper kettle lagoon meadow nectar opal prairie quartz raven saddle timber "
         "umber velvet willow xenon yarrow zephyr anchor beacon canyon drifter engine falcon glacier hollow island jigsaw kernel lantern mirror needle").split()
NAMES = "Aline Bruno Chiara Dmitri Esra Farid Greta Hugo Ines Jonas Katya Liam Mei Noor Oskar Priya Quentin Rosa Stefan Tomoko Ulla Viktor Wanda Xavier Yusuf Zofia".split()
CITY = "Porto Lyon Gdansk Turin Bergen Leiden Graz Split Tartu Malmo Ghent Cork Vigo Brno Lille Aarhus".split()


def synth(kind, seed):
    r = random.Random(seed); rows, facts = [], []
    for i in range(400):
        a = f"{r.choice(string.ascii_uppercase)}{r.choice(string.ascii_uppercase)}-{r.randrange(1000, 99999)}"
        n, m = r.choice(NAMES), r.choice(CITY); q = r.randrange(10, 9999999)
        if kind == "ledger":
            line = f"Invoice {a} was issued to {n} in {m} for {q} euros and settled on {r.randrange(1, 29)}/{r.randrange(1, 13)}/{r.randrange(1990, 2025)}."; f = (f"the amount of invoice {a}", str(q))
        elif kind == "json":
            line = json.dumps({"id": a, "owner": n, "site": m, "count": q, "tags": r.sample(WORDS, 2)}); f = (f"the count of the object with id {a}", str(q))
        elif kind == "csv":
            line = f"{a},{n},{m},{q},{r.random():.4f},{r.choice(WORDS)}"; f = (f"the fourth column of row {a}", str(q))
        elif kind == "log":
            line = f"2024-0{r.randrange(1, 10)}-{r.randrange(10, 29)}T{r.randrange(10, 24)}:{r.randrange(10, 60)}:{r.randrange(10, 60)} {r.choice(['INFO', 'WARN', 'ERROR'])} worker={r.choice(WORDS)} job={a} took {q} us"; f = (f"how long job {a} took in us", str(q))
        elif kind == "uuid":
            u = str(uuid.UUID(int=r.getrandbits(128), version=4)); w = "-".join(r.sample(WORDS, 2)); line = f"The access token registered for {w} is {u}."; f = (f"the access token registered for {w}", u)
        elif kind == "config":
            k = "_".join(r.sample(WORDS, 2)); line = f"{k} = {q}  # set by {n}"; f = (f"the value of {k}", str(q))
        elif kind == "words":
            line = f"{i + 1}. {r.choice(WORDS)}{r.choice(['', 's', 'er', 'ing'])} {r.choice(WORDS)}"; f = (f"item number {i + 1}", line.split('. ')[1])
        else:
            line = f"{n}: {r.choice(['I moved to', 'We met in', 'My office is in', 'The parcel went to'])} {m}, and the {r.choice(WORDS)} code is {a}."; f = (f"the code mentioned in line {i + 1} by {n}", a)
        rows.append(line); facts.append(f)
    return "\n".join(rows), facts


def build(tok, corpora, seed=20261225):
    r = random.Random(seed); docs = []
    files = sorted(p for p in Path(corpora).glob("*.txt"))
    lead = ("", "Document:\n\n", "Here is some text.\n\n", "Please study the material below.\n\n", "Context:\n", "The following pages were collected for reference.\n\n")
    wiki = []
    for p in files:
        text = p.read_text(encoding="utf-8"); ids = tok.encode(text[:900_000], add_special_tokens=False, verbose=False)
        if p.name.startswith("w_"): wiki.append((p.stem[2:].replace("_", " "), ids))
        for k in range(2 if len(ids) > 60_000 else 1):
            size = min(r.randrange(3600, 5400), len(ids) - 80)
            if size < 1500: continue
            at = r.randrange(0, len(ids) - size - 70)
            docs.append(dict(name=f"{p.stem}@{at}", lead=r.choice(lead), ids=ids[at:at + size], after=ids[at + size:at + size + 64], facts=None))
    lib = Path(sysconfig.get_paths()["stdlib"])
    for f in STD:
        ids = tok.encode((lib / f).read_text(encoding="utf-8"), add_special_tokens=False, verbose=False)
        size = min(r.randrange(3600, 5000), len(ids) - 80); at = r.randrange(0, len(ids) - size - 70)
        docs.append(dict(name=f"py:{f}@{at}", lead=r.choice(lead), ids=ids[at:at + size], after=ids[at + size:at + size + 64], facts=None))
    for j, kind in enumerate(("ledger", "json", "csv", "log", "uuid", "config", "words", "chat") * 2):
        text, facts = synth(kind, 9000 + j); ids = tok.encode(text, add_special_tokens=False, verbose=False); size = min(r.randrange(3400, 5000), len(ids) - 80)
        kept = tok.decode(ids[:size]); docs.append(dict(name=f"syn:{kind}{j}", lead=r.choice(lead), ids=ids[:size], after=ids[size:size + 64], facts=[f for f, line in zip(facts, text.split("\n")) if line in kept]))
    for j in range(8):
        parts = []
        for k, (title, ids) in enumerate(r.sample(wiki, 7)):
            at = r.randrange(0, max(1, len(ids) - 800)); parts += tok.encode(f"\n\n[{k + 1}] {title}\n", add_special_tokens=False) + ids[at:at + 620]
        docs.append(dict(name=f"mix{j}", lead=r.choice(lead), ids=parts[:-64], after=parts[-64:], facts=None))
    r.shuffle(docs)
    return docs
