"""Download public-domain / openly licensed calibration text (Project Gutenberg, Wikipedia extracts, arXiv abstracts, PEPs).
None of it comes from the evaluation suites. Output: .cache/r2/corpora/*.txt plus sources.json with SHA-256."""
import concurrent.futures, hashlib, json, re, time, urllib.parse, urllib.request
from pathlib import Path
OUT = Path(__file__).resolve().parents[3] / ".cache/r2/corpora"; OUT.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "calibration-text-fetch/1.0"}
def get(url, tries=3):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=25).read()
        except Exception as e:
            err = e; time.sleep(1 + i)
    raise err
G = {"frankenstein": 84, "holmes": 1661, "cities": 98, "davinci": 5000, "worlds": 36, "dorian": 174, "earnest": 844, "romeo": 1513,
     "leviathan": 3207, "wealth": 3300, "ulysses": 4300, "federalist": 1404, "quixote_es": 2000, "faust_de": 2229, "hongloumeng_zh": 24264,
     "shuihu_zh": 23863, "relativity": 30155, "walden": 205, "republic": 1497, "cookbook": 10136, "geology": 33224, "miserables_fr": 17489}
W = ["Photosynthesis", "World War I", "Marie Curie", "Tokyo", "Association football", "The Godfather", "Toyota", "DNA", "Roman Empire", "Jazz",
     "Mount Everest", "Python (programming language)", "Insulin", "Great Depression", "Leonardo da Vinci", "Amazon rainforest", "Olympic Games",
     "Black hole", "Supreme Court of the United States", "Ludwig van Beethoven", "Bitcoin", "Vaccine", "Brazil", "Plate tectonics", "Chess",
     "Airbus A380", "Nelson Mandela", "Silk Road", "Quantum mechanics", "New York City", "Antibiotic", "Volcano", "Alfred Hitchcock", "Linux",
     "Climate change", "Coffee", "Pacific Ocean", "Aristotle", "Nintendo", "Ottoman Empire", "Human heart", "Solar System", "Michael Jordan",
     "Printing press", "Kenya", "Dinosaur", "Economics", "Buddhism", "Suez Canal", "Radar"]
WZ = ["台灣", "唐朝", "長江", "圍棋", "李白", "半導體", "日本", "孔子"]
ARX = ["cs.CL", "math.PR", "q-bio.NC", "econ.EM", "physics.optics", "cs.SE", "astro-ph.GA"]
PEP = [8, 20, 257, 343, 484, 492, 526, 572, 634, 703]
def one(job):
    kind, name, arg = job
    p = OUT / f"{kind}_{name}.txt"
    if p.exists(): return p.name, "cached"
    if kind == "g":
        url = f"https://www.gutenberg.org/cache/epub/{arg}/pg{arg}.txt"; t = get(url).decode("utf-8", "ignore")
        a = t.find("*** START"); b = t.find("*** END"); t = t[t.find("\n", a) + 1:b if b > 0 else None]
        t = t[:1_200_000]
    elif kind in ("w", "wz"):
        lang = "en" if kind == "w" else "zh"
        url = f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles=" + urllib.parse.quote(arg)
        t = next(iter(json.loads(get(url))["query"]["pages"].values())).get("extract", "")
    elif kind == "x":
        url = f"http://export.arxiv.org/api/query?search_query=cat:{arg}&start=0&max_results=60"; t = get(url).decode()
        items = re.findall(r"<title>(.*?)</title>.*?<summary>(.*?)</summary>", t.split("<entry>", 1)[-1], re.S)
        t = "\n\n".join("Title: " + re.sub(r"\s+", " ", a) + "\nAbstract: " + re.sub(r"\s+", " ", b).strip() for a, b in items)
    else:
        url = f"https://raw.githubusercontent.com/python/peps/main/peps/pep-{arg:04d}.rst"; t = get(url).decode()
    if len(t) < 3000: return p.name, f"short {len(t)}"
    p.write_text(t, encoding="utf-8", newline="\n"); return p.name, url
jobs = [("g", k, v) for k, v in G.items()] + [("w", re.sub(r"\W+", "_", t), t) for t in W] + [("wz", str(i), t) for i, t in enumerate(WZ)]
jobs += [("x", c.replace(".", "_"), c) for c in ARX] + [("p", str(n), n) for n in PEP]
src = {}
with concurrent.futures.ThreadPoolExecutor(8) as ex:
    futures = {ex.submit(one, j): j for j in jobs}
    for f in concurrent.futures.as_completed(futures):
        try: name, url = f.result(); src[name] = url
        except Exception as e: print("fail", futures[f][:2], str(e)[:80])
old = json.loads((OUT / "sources.json").read_text()) if (OUT / "sources.json").exists() else {}
for n, u in src.items():
    p = OUT / n
    if p.exists() and u != "cached": old[n] = dict(url=u, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), chars=len(p.read_text(encoding="utf-8")))
(OUT / "sources.json").write_text(json.dumps(old, indent=1, ensure_ascii=False))
print(len(old), "sources", sum(v["chars"] for v in old.values()), "chars; not saved:", [n for n, u in src.items() if u.startswith("short")])
