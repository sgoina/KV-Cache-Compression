"""Question-independent token importance.

1. collect(): for calibration documents, the squared gradient of answer margins per token and band of coefficients under many independent probes
   (quotations, look-ups, questions the model writes itself, continuation), plus features that compress() can compute without a question.
2. Table / rule_cost(): rate and distortion of the codec per step size turn any allocation of levels into (rate, expected cost under probes that the
   allocation has not seen). This compares rules in seconds instead of hours.
3. Net: small network that predicts the expected weight of a token. Loss w / f + log f is the Lagrangian rate-distortion cost of step^2 ~ 1 / f."""
import math, random, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import acodec as C
import bigcalib as BC
import latfisher as LF
import tokw as TW
from collect import ASK, PREFIX, FACT, QUOTE
from engine import rms
from gen_eval import adaptor

EDGES = (0, 16, 64, 192, 512, 1024, 2048, 4096)
MORE = BC.QA + ("What would a careful reader want to look up in the text above later? Give one such question and its answer.", "Which single sentence of the text above stands out from the rest? Quote it.", "Write a quiz question about an exact number, code or name in the text above and give the answer.")


def bands(e): return torch.stack([e[:, a:b].sum(1) for a, b in zip(EDGES, EDGES[1:]) if a < e.size(1)], 1)


@torch.inference_mode()
def prefill_scores(E, ids):
    """cache, surprisal of every token and entropy of the next-token distribution (nats)"""
    x = E.embed_ids(ids); L = x.size(1); cos, sin = E.rope(torch.arange(L)); kv = []
    for i, w in E.weights(range(E.n)): x, k, v = E.layer(w, x, cos, sin); kv.append((k, v))
    nxt = torch.tensor(ids[1:] + [ids[-1]], device="cuda"); s, h = [], []
    for a in range(0, L, 512): lp = F.linear(rms(x[:, a:a + 512], E.norm), E.head)[0].float().log_softmax(-1); s.append(-lp.gather(1, nxt[a:a + 512, None])[:, 0]); h.append(-(lp.exp() * lp).nan_to_num(0).sum(1))
    s = torch.cat(s); return kv, torch.cat((s.new_zeros(1), s[:-1])), torch.cat(h)


def probes(E, tok, B, dec, kv, doc, ids, rng, d, quotes=4, qa=3, ask=5):
    """(kind, suffix, positions of the scored tokens, targets)"""
    enc = B.enc
    for _ in range(quotes): suf, keep, target = TW.quote_suffix(tok, ids, rng, 8); yield "quote", suf[:keep[-1] + 1], keep, target
    for j, q in enumerate(rng.sample(MORE, qa)):
        s = enc("\n\n" + q + ASK); a = list(dec.run(kv, s, 72, eos=(151645,), temperature=0.7, seed=97 * d + j))
        if len(a) > 4: yield "qa", s + a[:-1], list(range(len(s) - 1, len(s) - 1 + len(a))), a
    for j in range(ask):
        if doc["facts"] and rng.random() < 0.7: q, a = rng.choice(doc["facts"]); a = enc(a) + [151645]; s = enc("\n\n" + rng.choice(FACT).format(q) + ASK)
        else: at = rng.randrange(20, len(doc["ids"]) - 60); snip = tok.decode(doc["ids"][at:at + 9]).strip(); a = doc["ids"][at + 9:at + 9 + 20]; s = enc("\n\n" + rng.choice(QUOTE).format(snip) + ASK)
        yield "ask", s + a[:-1], list(range(len(s) - 1, len(s) - 1 + len(a))), a
    if doc["after"]: a = doc["after"]; yield "lm", a[:-1], list(range(len(a) - 1)), a[1:]


def collect(E, tok, B, dec, codec, docs, out, budget=280.0, cap=5200, keep=512, log=print):
    """resumable; one file per document: w [P, T, J] (each probe with mean 1 over tokens), v [P, r] (share per direction), kinds, surprisal, entropy, ids, c [T, keep], energy of c per band"""
    t0 = time.time(); out = Path(out); out.mkdir(exist_ok=True); ad = adaptor(codec)
    for d in docs:
        if (out / f"{d:04d}.pt").exists(): continue
        if time.time() - t0 > budget: return False
        t = time.time(); rng = random.Random(31337 + d); doc = B.get(d); rest = doc["ids"][cap:cap + 64]; doc["ids"] = doc["ids"][:cap]; doc["after"] = rest if len(rest) == 64 else doc["after"]
        if doc["facts"]: kept = tok.decode(doc["ids"]); doc["facts"] = [f for f in doc["facts"] if f[1] in kept] or None
        ids = tok.encode(PREFIX + doc["lead"], add_special_tokens=False) + doc["ids"]; L = len(ids); kv, s, h = prefill_scores(E, ids); pos = torch.arange(L, device="cuda"); W, V, kinds = [], [], []
        for j, (kind, suf, kp, target) in enumerate(probes(E, tok, B, dec, kv, doc, ids, rng, d)): flow = TW.margin_gradient_at(E, kv, suf, kp, torch.tensor(target, device="cuda"), 1000 * d + j); next(flow); g = LF.project(E, ad, kv, flow, pos).square(); V.append((g.sum(0) / g.sum()).cpu()); e = bands(g); W.append((e / e.sum() * len(e)).cpu()); kinds.append(kind); del g
        x = codec._analyse([(k.clone(), v.clone()) for k, v in kv], L); x = x - x.mean(0); S, N = C.layout(L - 3); a = x * codec.mw; a = (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(); m = C.match(a, S, N); sim = torch.stack([(a * a[m[:, i].clamp_min(0)]).float().sum(1) * (m[:, i] >= 0) for i in (0, 1)], 1)
        torch.save(dict(w=torch.stack(W), v=torch.stack(V), kinds=kinds, s=s[3:].cpu(), h=h[3:].cpu(), ids=torch.tensor(ids[3:]), c=x[:, :keep].half().cpu(), e=bands(x.square()).cpu(), m=m.cpu(), sim=sim.cpu(), name=doc["name"]), out / f"{d:04d}.pt")
        log(f"{d:4d} {doc['name'][:30]:30s} L {L:5d} probes {len(kinds)} top-1% share " + " ".join(f"{k}:{w.sum(1).sort(descending=True).values[:len(w) // 100].sum().item() / len(w):.2f}" for k, w in zip(kinds, W)) + f" {time.time() - t:.1f}s", flush=True); del kv, x
    return True


# ---------------------------------------------------------------- rate-distortion tables of the codec and evaluation of allocation rules
def tables(batches, P, fine, tr, q, var, shifts=range(-16, 21, 2)):
    """bits per token and squared error per token and band when every token is coded at one shift: (shifts, R [S], D [S, J])"""
    import abuild as AB
    R, D = [], []
    for s in shifts:
        bits, n, d = 0.0, 0, 0
        for b in batches: b.shift = torch.full_like(b.shift, s); y, k, o, e = b.loop(P, fine, tr, q["cls"]); bits += AB.code_length(k, o, e, q["prob"].cuda()); d = d + bands((b.x - y).square()).sum(0); n += b.n; del y, k, o, e
        R.append(bits / n); D.append(d / n)
    return torch.tensor(list(shifts), dtype=torch.float32, device="cuda"), torch.tensor(R, device="cuda"), torch.stack(D)


def interp(x, xs, ys):
    """piecewise linear; ys [S] or [S, J]"""
    step = xs[1] - xs[0]; u = ((x - xs[0]) / step).clamp(0, len(xs) - 1.001); i = u.long(); f = u - i; f = f if ys.dim() == 1 else f[:, None]; return ys[i] * (1 - f) + ys[i + 1] * f


def rule_cost(table, docs, rule, rates, test=lambda kind: True):
    """docs: files of collect(); rule(doc) -> (relative levels in half octaves [T], probes used by the rule); expected cost under the other probes at given
    mean rates (bits per token over all documents, one common base): list of costs, relative units"""
    xs, R, D = table; prep = []
    for d in docs: lev, used = rule(d); keep = [i for i, k in enumerate(d["kinds"]) if i not in used and test(k)]; prep.append((2 * lev.cuda().float(), d["w"][keep].mean(0).cuda()))
    out = []; n = sum(len(l) for l, _ in prep)
    for rate in rates:
        lo, hi = -30.0, 40.0                                # base in quarter octaves: a larger base means coarser steps
        for _ in range(30):
            b = (lo + hi) / 2
            if sum(interp(l - b, xs, R).sum().item() for l, _ in prep) / n > rate: lo = b
            else: hi = b
        out.append((sum((w * interp(l - b, xs, D)).sum().item() / len(l) for l, w in prep) / len(prep), b))
    return out


def worth(table, docs, rule, rates=(700.0, 1000.0, 1400.0), **kw):
    """ratio factor at equal cost against one common step for all tokens"""
    grid = [rates[0] * 0.7 * 1.06 ** i for i in range(40)]; flat = lambda d: (torch.zeros(d["w"].size(1)), rule(d)[1]); f = [c for c, _ in rule_cost(table, docs, flat, grid, **kw)]; out = []
    for rate, (c, b) in zip(rates, rule_cost(table, docs, rule, rates, **kw)):
        i = next((i for i, v in enumerate(f) if v < c), len(f) - 1); r = grid[i] if i == 0 else math.exp(math.log(grid[i - 1]) + (math.log(f[i - 1]) - math.log(c)) / (math.log(f[i - 1]) - math.log(f[i])) * math.log(grid[i] / grid[i - 1])); out.append((round(r / rate, 3), round(b, 1)))
    return out


def rule_probes(use, gain=0.5, share=0.3, top=8, low=0, mode="log", eps=1e-3):
    """levels from the weights of some probes. use: function(kinds) -> indices; share: part of the tokens above the reference; low < 0 also allows coarser steps"""
    def rule(d):
        ix = use(d["kinds"]); w = d["w"][ix].sum(-1); u = (w + eps).log().mean(0) if mode == "log" else (w.mean(0) + eps).log(); return ((u - u.quantile(1 - share)) * gain / math.log(2)).round().clamp(low, top), set(ix)
    return rule


def first(kind, n): return lambda kinds: [i for i, k in enumerate(kinds) if k == kind][:n]


# ---------------------------------------------------------------- learned importance
def features(d, probe_ix=(), dims=256):
    """[T, F]: what compress() can know without a question"""
    s, h, sim, e, c = d["s"].float(), d["h"].float(), d["sim"].float(), d["e"].float(), d["c"][:, :dims].float(); T = len(s); nx = lambda v, k: F.pad(v, (0, k))[k:] if k > 0 else F.pad(v, (-k, 0))[:T]; ids = d["ids"]; _, inv, cnt = ids.unique(return_inverse=True, return_counts=True); f = cnt[inv].float().log(); first_seen = torch.zeros(T); order = torch.argsort(ids, stable=True); so = ids[order]; new = torch.cat((torch.ones(1, dtype=torch.bool), so[1:] != so[:-1])); first_seen[order[new]] = 1
    base = [nx(s, k) for k in (-2, -1, 0, 1, 2, 3)] + [nx(h, k) for k in (-1, 0, 1)] + [F.avg_pool1d(s[None, None], 9, 1, 4, count_include_pad=False)[0, 0], F.avg_pool1d(s[None, None], 65, 1, 32, count_include_pad=False)[0, 0], f, first_seen, sim[:, 0], sim[:, 1], (torch.arange(T) + 1.0).log(), torch.arange(T) / T, torch.full((T,), math.log(T))]
    x = torch.stack(base, 1); x = torch.cat((x, e.clamp_min(1e-3).log(), c), 1)
    if len(probe_ix): w = d["w"][list(probe_ix)].sum(-1); u = (w + 1e-3).log(); x = torch.cat((x, u.mean(0)[:, None], u.amax(0)[:, None], u.amin(0)[:, None]), 1)
    return x


class Net(nn.Module):
    """features -> log expected weight; two hidden layers with a short convolution over neighbouring tokens"""
    def __init__(self, n, width=256, mean=None, std=None):
        super().__init__(); self.register_buffer("mean", torch.zeros(n) if mean is None else mean); self.register_buffer("std", torch.ones(n) if std is None else std); self.a = nn.Linear(n, width); self.conv = nn.Conv1d(width, width, 5, padding=2, groups=width); self.b = nn.Linear(width, width); self.out = nn.Linear(width, 1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x): x = ((x - self.mean) / self.std).clamp(-6, 6); h = F.silu(self.a(x)); h = h + self.conv(h.T[None])[0].T; h = h + F.silu(self.b(h)); return self.out(h)[:, 0]


def train(docs, probe_ix, target, steps=3000, lr=2e-3, dims=256, width=256, wd=0.02, seed=0, floor=0.02, log=print):
    """target(kinds) -> indices of the probes that define the expected weight. probe_ix(kinds) -> indices given as features"""
    torch.manual_seed(seed); data = [(features(d, probe_ix(d["kinds"]), dims).cuda(), d["w"][target(d["kinds"])].sum(-1).mean(0).cuda()) for d in docs]; X = torch.cat([x for x, _ in data]); net = Net(X.size(1), width, X.mean(0), X.std(0).clamp_min(1e-3)).cuda(); del X; opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps); avg = 0; rng = random.Random(seed)
    for i in range(steps):
        loss = 0
        for x, w in rng.sample(data, min(8, len(data))): f = net(x + torch.randn_like(x) * net.std * 0.05).clamp(-6, 9); loss = loss + ((w + floor) * torch.exp(-f) + f).mean() / 8
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); avg = 0.99 * avg + 0.01 * loss.item() if i else loss.item()
        if i % 500 == 499: log(f"  step {i + 1}: loss {avg:.3f}", flush=True)
    return net.eval()


def rule_net(net, probe_ix, gain=1.0, dims=256, low=-8, top=8):
    """step^2 ~ 1 / f, so the level (half octaves of the step) is log2 f"""
    @torch.no_grad()
    def rule(d): ix = probe_ix(d["kinds"]); f = net(features(d, ix, dims).cuda()); return ((f - f.mean()) * gain / math.log(2)).round().clamp(low, top).cpu(), set(ix)
    return rule
