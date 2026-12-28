"""Large-scale calibration: open corpora, generic document builder, joint 36-layer covariance, sensitivity metric, dictionary fit.

Text comes from the Common Pile (openly licensed) plus generic synthetic records. Nothing is taken from, or templated after, an
evaluation suite; NLP papers are skipped because public QA suites are built from them.

Row of one token (74016 values): six 6-layer groups, each [12288 K/V values, 48 key log2-norm deviations] (see joint.Stats).
Covariance: upper-triangular 12336 x 12336 tiles, fp32 in host memory, computed on the GPU from BF16 rows centred per document."""
import concurrent.futures as cf
import gzip, json, math, random, re, string, time, urllib.request, uuid, zlib
from pathlib import Path
import torch
import torch.nn.functional as F
from collect import derot, margin_gradient, PREFIX, ASK, QUOTE, FACT
from engine import rms, rot_half

HF = "https://huggingface.co/datasets/common-pile/{}_filtered/resolve/main/{}"
SRC = {"wikimedia": ("wikimedia-{:04d}.json.gz", 35, 3), "arxiv_papers": ("arxiv-papers-{:04d}.json.gz", 8, 2), "stackexchange": ("stackexchange-dolma-{:04d}.json.gz", 44, 2),
       "project_gutenberg": ("project_gutenberg-dolma-{:04d}.json.gz", 15, 2), "pubmed": ("licensed_pubmed-{:04d}.json.gz", 17, 1), "caselaw_access_project": ("CAP-Dolma-{:04d}.json.gz", 27, 1),
       "uspto": ("USPTO-{:04d}.json.gz", 256, 1), "cccc": ("dolma-cccc-filtered-{:04d}.json.gz", 53, 4), "news": ("news-dolma-{:04d}.json.gz", 1, 1), "youtube": ("youtube-commons-{:04d}.json.gz", 9, 1),
       "github_archive": ("gharchive-dolma-{:04d}.json.gz", 19, 1), "uk_hansard": ("uk_hansard-{:04d}.json.gz", 4, 1), "usgpo": ("usgpo-{:04d}.json.gz", 19, 1), "regulations": ("regulations-{:04d}.json.gz", 2, 1),
       "peS2o": ("peS2o-{:04d}.json.gz", 91, 2), "libretexts": ("libretexts-{:04d}.json.gz", 1, 1), "pressbooks": ("pressbooks-{:04d}.json.gz", 1, 1), "stackv2_edu": ("stack-edu-{:04d}.json.gz", 95, 3),
       "stackv2_html": ("stackv2_html-{:04d}.json.gz", 5, 1), "ubuntu_irc": ("ubuntu-chat-dolma-{:04d}.json.gz", 3, 1), "data_provenance_initiative": ("dpi-common-pile-{:04d}.json.gz", 3, 1)}
NLP = re.compile(r"natural language processing|word embedding|machine translation|question answering|sentiment analysis|language model", re.I)
GN = 12336


def harvest(job):
    name, url, out, n, seconds = job; out = Path(out)
    if out.exists(): return f"{name} cached"
    r = random.Random(zlib.crc32(url.encode())); docs, t, seen = [], time.time(), 0
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, gzip.GzipFile(fileobj=resp) as f:
            for line in f:
                seen += 1
                if r.random() > 0.25: continue
                d = json.loads(line); text = d.get("text") or ""
                if len(text) < 1500 or (name in ("arxiv_papers", "peS2o") and NLP.search(text[:20000])): continue
                docs.append(dict(src=name, id=str(d.get("id"))[:80], text=text[:300_000]))
                if len(docs) >= n or time.time() - t > seconds: break
    except Exception as e:
        if len(docs) < 5: return f"{name} FAILED {type(e).__name__} {e}"
    out.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs), encoding="utf-8")
    return f"{name} {len(docs)} docs of {seen}, {sum(len(d['text']) for d in docs) / 1e6:.1f} M chars, {time.time() - t:.0f}s"


def harvest_all(folder, n=70, seconds=60, workers=12, only=None):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); r = random.Random(5); jobs = []
    for name, (pat, count, use) in SRC.items():
        if only and name not in only: continue
        for s in sorted(r.sample(range(count), use)): jobs.append((name, HF.format(name, pat.format(s)), str(folder / f"{name}-{s:04d}.jsonl"), n, seconds))
    with cf.ProcessPoolExecutor(workers) as p:
        for m in p.map(harvest, jobs): print(m, flush=True)


# ---------------------------------------------------------------- documents
FIRST = "Aline Bruno Chiara Dmitri Esra Farid Greta Hugo Ines Jonas Katya Liam Mei Noor Oskar Priya Quentin Rosa Stefan Tomoko Ulla Viktor Wanda Xavier Yusuf Zofia Amara Bjorn Celeste Dario Elif Fionn Gaspard Hanae Igor Jelena Kofi Leila Mateo Nadia".split()
LAST = "Abbott Becker Castillo Dubois Eriksen Fontaine Garcia Hoffmann Ivanov Jensen Kowalski Lindgren Moreau Nakamura Okafor Petrov Quintero Rossi Schneider Tanaka Ueda Varga Weber Yilmaz Zhang".split()
CITY = "Porto Lyon Gdansk Turin Bergen Leiden Graz Split Tartu Malmo Ghent Cork Vigo Brno Lille Aarhus Osaka Quito Nairobi Hanoi Lima Perth Boise Tulsa".split()
COLS = {"code": lambda r, w: f"{''.join(r.choices(string.ascii_uppercase, k=r.choice((2, 3))))}-{r.randrange(100, 99999)}", "name": lambda r, w: f"{r.choice(FIRST)} {r.choice(LAST)}", "city": lambda r, w: r.choice(CITY),
        "amount": lambda r, w: str(r.randrange(10, 10 ** r.randrange(2, 9))), "ratio": lambda r, w: f"{r.random() * 10 ** r.randrange(0, 3):.{r.randrange(1, 5)}f}", "date": lambda r, w: f"{r.randrange(1950, 2026)}-{r.randrange(1, 13):02d}-{r.randrange(1, 29):02d}",
        "time": lambda r, w: f"{r.randrange(24):02d}:{r.randrange(60):02d}:{r.randrange(60):02d}", "item": lambda r, w: r.choice(w), "label": lambda r, w: f"{r.choice(w)}-{r.choice(w)}", "uuid": lambda r, w: str(uuid.UUID(int=r.getrandbits(128), version=4)),
        "hash": lambda r, w: f"{r.getrandbits(64):016x}", "active": lambda r, w: r.choice(("true", "false")), "email": lambda r, w: f"{r.choice(FIRST).lower()}@{r.choice(w)}.org", "price": lambda r, w: f"${r.randrange(1, 9999)}.{r.randrange(100):02d}",
        "note": lambda r, w: " ".join(r.choice(w) for _ in range(r.randrange(3, 9))), "score": lambda r, w: f"{r.randrange(0, 101)}%", "phone": lambda r, w: f"+{r.randrange(1, 99)} {r.randrange(100, 999)} {r.randrange(1000, 9999)}"}
LEAD = ("", "", "", "Document:\n\n", "Here is some text.\n\n", "Please study the material below.\n\n", "Context:\n", "The following pages were collected for reference.\n\n", "Read this carefully. I will ask about it afterwards.\n\n", "<document>\n",
        "Below is a file from my computer.\n\n", "Text:\n", "You are given some information. Keep it in mind.\n\n", "# Notes\n\n", "I am sending you a long text, and a question will follow.\n\n")
SEP = ("\n\n[{n}] {t}\n", "\n\n## {t}\n\n", "\n\n---\n\n", "\n\nDocument {n}\n", "\n\n{t}\n", "\n\n<source id=\"{n}\">\n", "\n\n{n}. {t}\n", "\n\nPart {n}: {t}\n\n", "\n\n=== {t} ===\n")
QA = ("Write one question that can be answered from the text above, and then answer it.", "Give three key facts from the text above.", "Summarize the text above in two sentences.", "Pick a detail from the middle of the text and explain it briefly.",
      "Ask yourself a question that needs two separate places of the text above, then answer it step by step.", "List the most important names, numbers and dates in the text above.", "What does the last part of the text above say?", "Compare two things that the text above mentions.")


class Builder:
    def __init__(self, tok, folder, seed=20261225):
        self.tok, self.seed = tok, seed; self.by = {}
        for p in sorted(Path(folder).glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").split("\n"):
                if line: d = json.loads(line); self.by.setdefault(d["src"], []).append(d)
        words = {}
        for ds in self.by.values():
            for d in ds[:12]:
                for w in re.findall(r"\b[a-z]{3,11}\b", d["text"][:20000]): words[w] = words.get(w, 0) + 1
        self.words = sorted(w for w, c in words.items() if c >= 3); self.names = sorted(self.by)
        print(f"{sum(map(len, self.by.values()))} source documents from {len(self.names)} collections, vocabulary {len(self.words)}", flush=True)

    def enc(self, s): return self.tok.encode(s, add_special_tokens=False, verbose=False)

    def pick(self, r, long=False):
        for _ in range(40):
            d = r.choice(self.by[r.choice(self.names)])
            if not long or len(d["text"]) > 16000: return d
        return d

    def window(self, r, d, size):
        """about `size` tokens from a random place of one document"""
        t = d["text"]; c = min(len(t), size * 6); at = r.randrange(0, max(1, len(t) - c + 1)); return self.enc(t[at:at + c])[:size]

    def records(self, r, rows):
        w = r.sample(self.words, 60); cols = r.sample(sorted(COLS), r.randrange(3, 7)); key = r.choice([c for c in ("code", "label", "uuid", "hash", "name")])
        cols = [key] + [c for c in cols if c != key]; names = [r.choice((c, c, f"{r.choice(w)}_{c}", c.upper())) for c in cols]
        style = r.choice(("csv", "tsv", "json", "yaml", "table", "sentence", "log", "ini", "xml", "list")); out, facts = [], []
        if style in ("csv", "tsv"): out.append((","if style == "csv" else "\t").join(names))
        if style == "table": out += ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
        verb = r.choice(("has", "shows", "was recorded with", "is registered with", "reports"))
        for i in range(rows):
            v = [COLS[c](r, w) for c in cols]; kv = list(zip(names, v))
            out.append({"csv": ",".join(v), "tsv": "\t".join(v), "json": json.dumps(dict(kv)), "yaml": f"- {names[0]}: {v[0]}\n" + "\n".join(f"  {a}: {b}" for a, b in kv[1:]), "table": "| " + " | ".join(v) + " |",
                        "sentence": f"{v[0]} {verb} " + ", ".join(f"{a} {b}" for a, b in kv[1:]) + ".", "log": f"2023-{1 + i % 12:02d}-{1 + i % 28:02d} {r.choice(('INFO', 'WARN', 'DEBUG', 'ERROR'))} " + " ".join(f"{a}={b}" for a, b in kv),
                        "ini": f"[{v[0]}]\n" + "\n".join(f"{a} = {b}" for a, b in kv[1:]), "xml": "<row " + " ".join(f'{a}="{b}"' for a, b in kv) + "/>", "list": f"{i + 1}. " + "; ".join(f"{a}: {b}" for a, b in kv)}[style])
            j = r.randrange(1, len(v)); facts.append((f"the {names[j]} of {v[0]}", v[j], v[0]))
        return out, facts

    def get(self, d):
        r = random.Random(self.seed * 1000 + d); u = r.random(); size = r.randrange(3300, 6000) if u < 0.5 else r.randrange(6000, 9000) if u < 0.82 else r.randrange(10000, 15500); facts = None; k = r.random()
        if k < 0.55:
            s = self.pick(r, True); ids = self.window(r, s, size + 64); name = f"{s['src']}:{s['id'][:24]}"
            while len(ids) < min(size, 3300): s = self.pick(r); ids += self.enc(r.choice(SEP).format(n=2, t=s["src"])) + self.window(r, s, size + 64 - len(ids))
        elif k < 0.75:
            ids, sep, n, part = [], r.choice(SEP), 0, r.choice((150, 400, 900, 1800)); one = r.choice(self.names) if r.random() < 0.6 else None
            while len(ids) < size + 64:
                n += 1; s = r.choice(self.by[one]) if one else self.pick(r); ids += self.enc(sep.format(n=n, t=" ".join(s["text"][:200].split()[:7]))) + self.window(r, s, r.randrange(part // 2, part * 2))
            name = f"multi:{one or 'mixed'}x{n}"
        elif k < 0.90:
            rows, facts = self.records(r, 700); every = r.choice((0, 0, 6, 15)); name = f"records{'+prose' if every else ''}"; text = []
            if every:
                prose = re.split(r"(?<=[.!?])\s+", self.pick(r, True)["text"][:120000]); rows = rows[:len(prose) // every + 1]; j = 0
                for i, s in enumerate(prose):
                    if i % every == 0 and j < len(rows): text.append(rows[j]); j += 1
                    text.append(s)
                ids = self.enc(" ".join(text))
            else: ids = self.enc("\n".join(rows))
        elif k < 0.95:
            m = r.choice((40, 400, 4000)); w = r.sample(self.words, min(m, len(self.words))); p = [1 / (i + 1) ** r.choice((0, 0.6, 1.2)) for i in range(len(w))]; seq = r.choices(w, p, k=9000); st = r.randrange(4)
            ids = self.enc(" ".join(seq) if st == 0 else "\n".join(seq) if st == 1 else ", ".join(seq) if st == 2 else " ".join(f"{i + 1}. {x}" for i, x in enumerate(seq))); name = f"words{m}"
        else:
            s = " ".join(self.pick(r)["text"].split()[:r.choice((12, 30, 80))]) + ". "; rows, facts = self.records(r, 40); every = r.choice((8, 25)); text = []
            for i in range(1600):
                text.append(s)
                if i % every == 0 and i // every < len(rows): text.append(rows[i // every] + " ")
            ids = self.enc("".join(text)); name = "repeat"
        after = ids[size:size + 64]; ids = ids[:size]
        if facts: kept = self.tok.decode(ids); facts = [f[:2] for f in facts if f"{f[2]}" in kept and f[1] in kept][:200]
        return dict(name=name, lead=r.choice(LEAD), ids=ids, after=after if len(after) == 64 else None, facts=facts if facts and len(facts) > 3 else None)


# ---------------------------------------------------------------- incremental decoding (grouped attention, no K/V repetition)
class Decoder:
    """Greedy or sampled continuation from a document cache; attention scores in fp32."""
    def __init__(self, E): self.E = E

    @torch.inference_mode()
    def run(self, kv, suffix, cap, eos=(), temperature=0.0, seed=0):
        E = self.E; L = kv[0][0].size(2); n = len(suffix) + cap; K = [torch.empty(8, n, 128, device="cuda", dtype=torch.bfloat16) for _ in range(72)]; at, out = 0, []; queue = [list(suffix[i:i + 128]) for i in range(0, len(suffix), 128)]
        gen = torch.Generator(device="cuda").manual_seed(seed); base = [(kv[i][0][0].float().mT, kv[i][1][0].float()) for i in range(E.n)] if L <= 5000 else None
        while True:
            ids = queue.pop(0); t = len(ids); x = E.embed_ids(ids)[0]; cos, sin = E.rope(torch.arange(L + at, L + at + t)); tri = torch.ones(t, t, dtype=torch.bool, device="cuda").triu(1) if t > 1 else None
            for i, w in E.weights(range(E.n)):
                h = rms(x, w["input_layernorm.weight"]); q = rms(F.linear(h, w["self_attn.q_proj.weight"]).view(t, 32, 128), w["self_attn.q_norm.weight"]).transpose(0, 1)
                k = rms(F.linear(h, w["self_attn.k_proj.weight"]).view(t, 8, 128), w["self_attn.k_norm.weight"]).transpose(0, 1); v = F.linear(h, w["self_attn.v_proj.weight"]).view(t, 8, 128).transpose(0, 1)
                K[2 * i][:, at:at + t] = k * cos + rot_half(k) * sin; K[2 * i + 1][:, at:at + t] = v; q = (q * cos + rot_half(q) * sin).float().reshape(8, 4 * t, 128)
                dk, dv = base[i] if base else (kv[i][0][0].float().mT, kv[i][1][0].float()); a1 = q @ dk; a2 = q @ K[2 * i][:, :at + t].float().mT
                if tri is not None: a2[..., at:].masked_fill_(tri.repeat(4, 1), -torch.inf)
                p = (torch.cat((a1, a2), -1) / 128 ** 0.5).softmax(-1); y = p[..., :L] @ dv + p[..., L:] @ K[2 * i + 1][:, :at + t].float()
                x = x + F.linear(y.view(32, t, 128).transpose(0, 1).reshape(t, 4096).to(x.dtype), w["self_attn.o_proj.weight"]); h = rms(x, w["post_attention_layernorm.weight"])
                x = x + F.linear(F.silu(F.linear(h, w["mlp.gate_proj.weight"])) * F.linear(h, w["mlp.up_proj.weight"]), w["mlp.down_proj.weight"])
            at += t
            if queue: continue
            logits = F.linear(rms(x[-1:], E.norm), E.head)[0].float()
            nxt = int(logits.argmax()) if not temperature else int(torch.multinomial((logits / temperature).softmax(-1), 1, generator=gen)); out.append(nxt)
            if nxt in eos or len(out) >= cap: return out
            queue = [[nxt]]


# ---------------------------------------------------------------- statistics
class Cov:
    """Second moments of centred rows over all 74016 coordinates (or a subset of groups), tiles kept in host memory."""
    def __init__(self, st, groups=range(6), buffer=49152):
        self.st, self.groups, self.buffer = st, list(groups), buffer; self.C = {(a, b): torch.zeros(GN, GN) for a in self.groups for b in self.groups if a <= b}
        self.X = {g: torch.empty(buffer, GN, dtype=torch.bfloat16, pin_memory=True) for g in self.groups}; self.fill = 0; self.n = 0; self.means = []; self.held = []

    def rows(self, E, kv, g, s, e):
        pos = torch.arange(s, e, device="cuda"); x = torch.stack([torch.stack((derot(E, kv[l][0][0, :, s:e], pos), kv[l][1][0, :, s:e].float())) for l in range(6 * g, 6 * g + 6)]).permute(3, 0, 1, 2, 4)
        return self.st.rows(x, g)

    @torch.inference_mode()
    def add(self, E, kv, held=False, keep=512, seed=0):
        L = kv[0][0].size(2); m = []
        if held: idx = (torch.randperm(L - 3, generator=torch.Generator().manual_seed(seed))[:keep] + 3).sort().values
        elif self.fill + L - 3 > self.buffer: self.flush()
        out = []
        for g in self.groups:
            parts = [self.rows(E, kv, g, s, min(L, s + 2048)) for s in range(3, L, 2048)]; mean = sum(p.sum(0) for p in parts) / (L - 3); m.append(mean.cpu()); at = self.fill
            if held: out.append((torch.cat(parts)[idx.cuda() - 3] - mean).bfloat16().cpu()); continue
            for p in parts: self.X[g][at:at + len(p)].copy_(p.sub_(mean).bfloat16()); at += len(p)
        if held: self.held.append((torch.stack(m), out))
        else: self.means.append(torch.stack(m)); self.fill += L - 3; self.n += L - 3

    @torch.inference_mode()
    def flush(self):
        n = self.fill; self.fill = 0
        for a in self.groups:
            if not n: break
            Xa = self.X[a][:n].cuda(non_blocking=True)
            for b in self.groups:
                if b < a: continue
                Xb = Xa if a == b else self.X[b][:n].cuda(non_blocking=True); T = torch.zeros(GN, GN, device="cuda")
                for s in range(0, n, 8192): T += Xa[s:s + 8192].mT @ Xb[s:s + 8192]
                self.C[a, b] += T.cpu(); del T, Xb
            del Xa

    def matvec(self, metric, Q):
        """W (C + 20 sum_d dm dm^T) W Q / n for Q [6 * GN, m] on the GPU"""
        P = [metric.left(Q[i * GN:(i + 1) * GN], g) for i, g in enumerate(self.groups)]; Y = [torch.zeros_like(p) for p in P]
        for (a, b), C in self.C.items():
            i, j = self.groups.index(a), self.groups.index(b); c = C.cuda(non_blocking=True); Y[i] += c @ P[j]
            if a != b: Y[j] += c.mT @ P[i]
            del c
        M = torch.stack(self.means).cuda(); M = M - self.mu0()     # [docs, G, GN]
        z = sum(M[:, i] @ P[i] for i in range(len(P))); Y = [y + 20.0 * (M[:, i].mT @ z) for i, y in enumerate(Y)]
        return torch.cat([metric.left(y, g) for y, g in zip(Y, self.groups)]) / self.n

    def mu0(self): return 0.0

    def trace(self, metric):
        t = 0.0
        for i, g in enumerate(self.groups):
            S = metric.left(self.C[g, g].cuda(), g); S = metric.left(S.mT.contiguous(), g); t += S.diagonal().sum().item(); del S
            y = metric.left(torch.stack(self.means)[:, i].cuda().mT, g); t += 20.0 * y.square().sum().item()
        return t / self.n


def orth(Q):
    """CholeskyQR twice (double precision Gram matrix)."""
    for _ in range(2):
        G = Q.mT.double() @ Q.double() if Q.size(1) <= 512 else sum((Q[s:s + 8192].double().mT @ Q[s:s + 8192].double()) for s in range(0, Q.size(0), 8192))
        G += torch.eye(G.size(0), device=G.device, dtype=G.dtype) * G.diagonal().mean() * 1e-10; R = torch.linalg.cholesky(G, upper=True); Q = Q @ torch.linalg.inv(R).float()
    return Q


@torch.inference_mode()
def fit_dictionary(cov, metric, r=4096, extra=96, iters=9, start=None, log=print):
    """Top-r eigenspace of W C W by subspace iteration. Returns U [74016, r] (metric space) and eigenvalues scaled to mean variance 1."""
    t = time.time(); cov.flush(); n = GN * len(cov.groups); g = torch.Generator(device="cuda").manual_seed(1)
    Q = torch.randn(n, r + extra, generator=g, device="cuda") if start is None else torch.cat((start.cuda().float(), torch.randn(n, r + extra - start.size(1), generator=g, device="cuda") * 1e-3), 1)
    Q = orth(Q)
    for _ in range(iters if start is None else max(3, iters // 2)): Q = orth(cov.matvec(metric, Q))
    Y = cov.matvec(metric, Q); T = Q.mT @ Y; e, v = torch.linalg.eigh(((T + T.mT) / 2).double()); U = Q @ v.flip(1)[:, :r].float(); e = e.flip(0)[:r].float(); tot = cov.trace(metric); k = (12288 * len(cov.groups) / tot) ** 0.5
    log(f"fit r={r}: {cov.n} tokens, {len(cov.means)} documents, explained {e.sum().item() / tot:.4f}, above 1: {(e * k * k > 1).sum().item()}, {time.time() - t:.0f}s")
    return dict(U=U, lam=e * k * k, k=k, total=tot)


@torch.inference_mode()
def held_out(cov, metric, dic, ranks=(512, 1024, 1536, 2048, 2560, 3072, 4096), log=print):
    """Share of metric-weighted held-out energy outside the first r directions, plus distortion at fixed step sizes (entropy-coded rate proxy)."""
    U = dic["U"]; tot, cum = 0.0, torch.zeros(U.size(1), device="cuda", dtype=torch.double); per = []
    for m, rows in cov.held:
        z, e = 0, 0.0
        for i, g in enumerate(cov.groups):
            y = metric.left(rows[i].cuda().float().mT, g); e += y.square().sum().item(); z = z + y.mT @ U[i * GN:(i + 1) * GN]
        p = z.double().square().sum(0); cum += p; tot += e; per.append(1 - p.sum().item() / e)
    c = 1 - cum.cumsum(0) / tot; res = {r: round(c[r - 1].item(), 4) for r in ranks if r <= U.size(1)}; log(f"held-out residual energy by rank: {res}; worst documents {sorted(round(x, 3) for x in per)[-5:]}")
    return res


def probe_list(tok, B, dec, kv, doc, rng, seed):
    """Generic sensitivity probes: continuation, exact look-ups, and answers the model writes about the text."""
    ids = doc["ids"]; enc = B.enc
    if doc["after"]: yield "lm", doc["after"], 64, None
    s = enc("\n\n" + rng.choice(QA) + ASK); a = dec.run(kv, s, 72, eos=(151645,), temperature=0.7, seed=seed)
    if len(a) > 4: yield "qa", s + a[:-1], len(a), torch.tensor(a, device="cuda")
    for _ in range(2):
        if doc["facts"] and rng.random() < 0.7: q, a = rng.choice(doc["facts"]); a = enc(a) + [151645]; s = enc("\n\n" + rng.choice(FACT).format(q) + ASK)
        else: at = rng.randrange(20, len(ids) - 60); snip = tok.decode(ids[at:at + 9]).strip(); a = ids[at + 9:at + 9 + 20]; s = enc("\n\n" + rng.choice(QUOTE).format(snip) + ASK)
        yield "ask", s + a[:-1], len(a), torch.tensor(a, device="cuda")


def add_metric(E, kv, probes, state, half, seed):
    L = kv[0][0].size(2); pos = torch.arange(L, device="cuda"); info = []
    for j, (kind, s, tail, target) in enumerate(probes):
        flow = margin_gradient(E, kv, s, tail, target, seed=seed + j); margin = next(flow); M = state.setdefault((half, kind), torch.zeros(36, 2, 8, 128, 128, device="cuda")); R = state.setdefault((half, kind, "radial"), torch.zeros(36, 2, 8, device="cuda"))
        en = torch.zeros(L, device="cuda")
        for i, gk, gv in flow:
            g = torch.stack((derot(E, gk[0], pos), gv[0].float())); g[:, :, :3] = 0; M[i] += g.mT @ g; en += g.square().sum((0, 1, 3))
            R[i] += (g * torch.stack((derot(E, kv[i][0][0], pos), kv[i][1][0].float()))).sum(-1).square().sum(-1)
        state[half, kind, "n"] = state.get((half, kind, "n"), 0) + 1; info.append(f"{kind}:{margin.median().item():.1f}/{en.sum().item():.2g}")
    return info


class FastStats:
    """joint.Stats computed from K/V caches instead of stored rows."""
    def __init__(self, l0=None, mu=None): self.l0, self.mu = l0, mu; self.nb = None if l0 is None else l0.exp2()

    def estimate(self, E, kvs):
        ln, mu, n = 0, 0, 0
        def x(kv, g): L = kv[0][0].size(2); pos = torch.arange(3, L, device="cuda"); return torch.stack([torch.stack((derot(E, kv[l][0][0, :, 3:], pos), kv[l][1][0, :, 3:].float())) for l in range(6 * g, 6 * g + 6)]).permute(3, 0, 1, 2, 4)
        acc = []
        for kv in kvs():
            a, b = [], []
            for g in range(6): y = x(kv, g); r = y[:, :, 0].square().mean(-1).clamp_min(1e-8).sqrt(); y[:, :, 0] /= r[..., None]; a.append(r.log2().sum(0)); b.append(y.sum(0)); n += len(y) if g == 0 else 0; del y
            acc.append((torch.cat(a), torch.cat(b)))
        self.l0 = sum(a for a, _ in acc) / n; self.nb = self.l0.exp2(); self.mu = sum(b for _, b in acc) / n; self.mu[:, 0] *= self.nb[..., None]
        return self

    def rows(self, x, g):
        ls = slice(6 * g, 6 * g + 6); r = x[:, :, 0].square().mean(-1).clamp_min(1e-8).sqrt(); x = x.clone(); x[:, :, 0] = x[:, :, 0] / r[..., None] * self.nb[ls][..., None]
        return torch.cat(((x - self.mu[ls]).flatten(1), (r.log2() - self.l0[ls]).flatten(1)), 1)


def run(E, tok, B, dec, cov, state, total, budget=300.0, grad=240, log=print):
    """Resumable main loop: next document index is kept in state['next']."""
    start = time.time()
    while state.setdefault("next", 0) < total:
        if time.time() - start > budget: return False
        d = state["next"]; t = time.time(); doc = B.get(d); pre = tok.encode(PREFIX + doc["lead"], add_special_tokens=False) + doc["ids"]; kv = E.prefill(pre); info = []
        if d < grad and len(pre) < 9500: rng = random.Random(77 + d); info = add_metric(E, kv, probe_list(tok, B, dec, kv, doc, rng, d), state, d % 2, 1000 * d)
        cov.add(E, kv, held=d % 25 == 24, seed=d); del kv; state["next"] = d + 1
        if d % 10 == 0 or info: log(f"{d:4d} {doc['name'][:40]:40s} L {len(pre):5d} {' '.join(info)} {time.time() - t:.1f}s", flush=True)
    return True
