"""Second polite fetch pass: sequential Wikipedia extracts (1 request per 1.5 s) and the NLTK public-domain Gutenberg/inaugural selections."""
import hashlib, io, json, re, sys, time, urllib.parse, urllib.request, zipfile
from pathlib import Path
OUT = Path(__file__).resolve().parents[3] / ".cache/r2/corpora"
UA = {"User-Agent": "calibration-text-fetch/1.0"}
src = json.loads((OUT / "sources.json").read_text(encoding="utf-8"))
def save(name, text, url):
    (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    src[name] = dict(url=url, sha256=hashlib.sha256((OUT / name).read_bytes()).hexdigest(), chars=len(text))
    (OUT / "sources.json").write_text(json.dumps(src, indent=1, ensure_ascii=False), encoding="utf-8")
def get(url): return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read()
mode = sys.argv[1]
if mode == "nltk":
    for pack in ("gutenberg", "inaugural", "udhr2"):
        url = f"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/{pack}.zip"
        try:
            z = zipfile.ZipFile(io.BytesIO(get(url)))
            n = 0
            for item in z.namelist():
                if item.endswith(".txt") and "README" not in item:
                    t = z.read(item).decode("utf-8", "ignore")
                    if pack == "udhr2" and not re.search(r"/(eng|fra|spa|deu_1996|cmn_hant|cmn_hans|jpn|kor|rus|arb|por_BR|ita|vie|hin|tur)\.txt$", item): continue
                    if len(t) > 3000: save(f"n_{pack}_{Path(item).stem}.txt", t[:900_000], url + "!" + item); n += 1
            print(pack, n, flush=True)
        except Exception as e: print("fail", pack, str(e)[:100], flush=True)
else:
    W = ["Mount Everest", "Python (programming language)", "Insulin", "Great Depression", "Leonardo da Vinci", "Amazon rainforest", "Olympic Games",
         "Black hole", "Quantum mechanics", "New York City", "Antibiotic", "Volcano", "Alfred Hitchcock", "Linux", "Climate change", "Coffee",
         "Aristotle", "Nintendo", "Ottoman Empire", "Human heart", "Solar System", "Michael Jordan", "Printing press", "Kenya", "Dinosaur",
         "Economics", "Buddhism", "Suez Canal", "Radar", "FIFA World Cup", "Periodic table", "Marvel Comics", "Boeing 747"]
    WZ = ["台灣", "唐朝", "長江", "圍棋", "李白", "半導體", "日本", "孔子"]
    for lang, arg, i in [("en", t, 0) for t in W] + [("zh", t, i) for i, t in enumerate(WZ)]:
        name = ("w_" + re.sub(r"\W+", "_", arg) if lang == "en" else f"wz_{i}") + ".txt"
        if (OUT / name).exists(): continue
        url = f"https://{lang}.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json&titles=" + urllib.parse.quote(arg)
        for wait in (1.5, 8):
            time.sleep(wait)
            try:
                t = next(iter(json.loads(get(url))["query"]["pages"].values())).get("extract", "")
                if len(t) > 3000: save(name, t, url); print(name, len(t), flush=True)
                break
            except Exception as e: print("retry", name, str(e)[:60], flush=True)
