"""Second round of the predictor study: longer memory (running means), predicted scales, training objective. Same data and split as nlpred2.py.

Bits are reported twice: with one variance class per direction (what static tables can do) and with classes from the scale that the network predicts
for every single coefficient (needs entropy decoding inside the prediction loop)."""
import fcntl, json, math, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(Path(__file__).parent)); import sim
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
step, theta, dev = 5.4, 0.2, "cuda"; files = sorted((R / ".cache/r2/lat").glob("*.pt")); torch.manual_seed(0); t0 = time.time()


def quant(x): z = x / step; q = z.sign() * (z.abs() + 0.5 - theta).floor(); return q, (q - 0.05 * q.sign()) * step


docs = [torch.load(f)["c"] for f in files]; X = [(d.to(dev).float() - d.to(dev).float().mean(0)).half() for d in docs]; del docs; r = X[0].size(1); tr = [i for i in range(len(X)) if i % 8 != 7]; va = [i for i in range(len(X)) if i % 8 == 7]
var = sum(X[i].float().square().sum(0) for i in tr) / sum(len(X[i]) for i in tr); mw = 1 / (var + step ** 2 / 2).sqrt(); TOPE = 512


def refs(i):
    x = X[i].float(); a = x * mw; a = (a / a.norm(dim=1, keepdim=True)).half(); T = len(x); m = torch.zeros(T, 2, dtype=torch.long, device=dev)
    for s in range(0, T, 2048): n = min(T, s + 2048) - s; C = (a[s:s + n] @ a.T).float(); C.masked_fill_(torch.arange(T, device=dev)[None] >= torch.arange(s, s + n, device=dev)[:, None] - 2, -2.0); m[s:s + n] = C.topk(2, 1).indices
    t = torch.arange(T, device=dev); return torch.stack((t - 1, t - 2, m[:, 0], m[:, 1]), 1)


def running(y, decay, k=TOPE):
    """exponential mean of the tokens before t (excluding t), blockwise closed form"""
    T = len(y); out = torch.zeros(T, k, device=dev); state = torch.zeros(k, device=dev); n = 256; e = torch.arange(n, device=dev); K = torch.where(e[:, None] > e[None], decay ** (e[:, None] - e[None] - 1.0), torch.zeros((), device=dev)) * (1 - decay)
    for a in range(0, T, n): b = y[a:a + n, :k].float(); m = len(b); out[a:a + m] = K[:m, :m] @ b + decay ** e[:m, None].float() * state; state = out[a + m - 1] * decay + (1 - decay) * b[-1]
    return out


Y = [quant(x.float())[1].half() for x in X]; M = [refs(i) for i in range(len(X))]; off = torch.tensor([0] + [len(x) for x in X]).cumsum(0).tolist(); EM = torch.cat([torch.cat([running(y, d) for d in (0.75, 0.96)], 1).half() for y in Y]); YA, XA = torch.cat(Y), torch.cat(X); RA = torch.cat([m + o for m, o in zip(M, off)]); del X, Y
pick = lambda S: torch.cat([torch.arange(off[i] + 8, off[i + 1], device=dev) for i in S]); TR, VA = pick(tr), pick(va); ref = lambda t: YA[RA[t]].float().flatten(1)
G, H = torch.zeros(4 * r, 4 * r, device=dev), torch.zeros(4 * r, r, device=dev)
for t in TR.split(4096): x = ref(t); G.addmm_(x.T, x); H.addmm_(x.T, XA[t].float())
G.diagonal().add_(len(TR) * (0.4 * step ** 2 / 12 + 1e-3)); P = torch.cholesky_solve(H, torch.linalg.cholesky(G)).T.contiguous(); del G, H; torch.cuda.empty_cache()
iv = sum((XA[t].float() - ref(t) @ P.T).square().sum(0) for t in TR.split(4096)) / len(TR); wt = 1 / (iv + step ** 2 / 4); print(f"ready {time.time() - t0:.0f}s", flush=True)


def report(name, predict):
    bits = own = err = n = 0
    for i in va:
        qs, ss = [], []
        with torch.no_grad():
            for a in torch.arange(off[i] + 8, off[i + 1], device=dev).split(2048): x = XA[a].float(); q, y, s = predict(a, x); qs.append(q); ss.append(s); err += (x - y).square().sum().item(); n += len(a)
        q = torch.cat(qs); bits += sim.coef_bits(q, 32, "energy")
        if ss[0] is not None: SC.append(torch.cat(ss)); QC.append(q.clamp(-15, 15).to(torch.int8))
    global B0, E0
    if name == "linear": B0, E0 = bits, err
    extra = ""
    if SC: s, q = torch.cat(SC), torch.cat(QC).long(); h = torch.zeros(32, 31, device=dev); [h.view(-1).index_add_(0, (s[a:a + 4096].long() * 31 + q[a:a + 4096] + 15).view(-1), torch.ones(s[a:a + 4096].numel(), device=dev)) for a in range(0, len(s), 4096)]; own = -(h * (h / h.sum(1, keepdim=True).clamp_min(1)).clamp_min(1e-12).log2()).sum().item(); extra = f", with predicted scales {own / n:.0f} ({own / B0 - 1:+.1%})"; SC.clear(); QC.clear()
    print(f"{name:52s} {bits / n:5.0f} bits, error {err / n:5.0f} | {bits / B0 - 1:+.1%} bits, {err / E0 - 1:+.1%} error{extra}   {time.time() - t0:.0f}s", flush=True)


SC, QC = [], []


def lin(t, x): p = ref(t) @ P.T; q, y = quant(x - p); return q, p + y, None


class Net(nn.Module):
    def __init__(self, cut, width=2048, top=768, ema=False, scale=False, drop=0.1, deep=False):
        super().__init__(); self.cut = list(cut) + [r]; self.top, self.ema, self.scale = top, ema, scale; self.inp = nn.Linear(5 * top + (2 * TOPE if ema else 0), width); self.own = nn.ModuleList(nn.Linear(b - a, width, bias=False) for a, b in zip(self.cut, self.cut[1:-1])); self.out = nn.ModuleList(nn.Linear(width, (b - a) * (2 if scale else 1)) for a, b in zip(self.cut, self.cut[1:])); self.drop = nn.Dropout(drop); self.norm = nn.LayerNorm(width); self.mid = nn.ModuleList(nn.Linear(width, width) for _ in self.out) if deep else None
        for o in self.out: nn.init.zeros_(o.weight); nn.init.zeros_(o.bias)

    def forward(self, t, target):
        x = ref(t); k = self.top; p = x @ P.T; h = self.inp(torch.cat([v[:, :k] * mw[:k] for v in x.view(-1, 4, r).unbind(1)] + [p[:, :k] * mw[:k]] + ([EM[t].float() * mw[:TOPE].repeat(2)] if self.ema else []), 1)); ps, qs, ys, ss = [], [], [], []
        for j, (a, b) in enumerate(zip(self.cut, self.cut[1:])):
            z = self.drop(F.gelu(self.norm(h)))
            if self.mid is not None: z = z + self.drop(F.gelu(self.mid[j](z)))
            o = self.out[j](z).float(); pj = p[:, a:b].float() + o[:, :b - a] * wt[a:b].rsqrt(); q, e = quant(target[:, a:b] - pj.detach()); ps.append(pj); qs.append(q); ys.append(pj.detach() + e)
            if self.scale: ss.append(o[:, b - a:])
            if j < len(self.own): h = h + self.own[j]((ys[-1] - p[:, a:b].float()) * wt[a:b].sqrt())
        return torch.cat(ps, 1), torch.cat(qs, 1), torch.cat(ys, 1), torch.cat(ss, 1) if self.scale else None


def bits_loss(z, ls):
    """code length (bits) of z + uniform noise under a logistic density with log scale ls, both in units of the step"""
    z = (z + torch.rand_like(z) - 0.5).abs(); s = torch.exp(-ls); a, b = (0.5 - z) * s, (-0.5 - z) * s; return -(torch.sigmoid(a) - torch.sigmoid(b)).clamp_min(1e-7).log2()


def train(net, epochs=12, lr=6e-4, loss="mse", wd=0.05, batch=1024):
    base = (iv.sqrt() / step * 0.55).clamp_min(0.05).log(); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); steps = epochs * (len(TR) // batch); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.1); i = 0
    while i < steps:
        for t in TR[torch.randperm(len(TR), device=dev)].split(batch):
            if i >= steps: break
            with torch.autocast("cuda", torch.bfloat16): target = XA[t].float(); p, _, _, s = net(t, target)
            e = p - target; l = (e.square() * wt).sum(1).mean() / r if loss == "mse" else bits_loss(e / step, base + (s if net.scale else 0)).sum(1).mean() / 1000; opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); i += 1
    net.base = base; return net.eval()


def run(net): return lambda t, x: (lambda o: (o[1], o[2], None if o[3] is None else ((net.base + o[3]) / math.log(2) * 4 + 18).round().clamp(0, 31).to(torch.int8)))(net(t, x))


report("linear", lin); C4 = [0, 64, 256, 768]; VARIANTS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(cut=C4, loss="bits"), dict(cut=C4, loss="bits", scale=True), dict(cut=C4, ema=True), dict(cut=[0, 32, 96, 224, 480, 992], loss="bits", scale=True, ema=True)]
for v in VARIANTS:
    torch.manual_seed(0); a = dict(v); loss, epochs, lr = a.pop("loss", "mse"), a.pop("epochs", 12), a.pop("lr", 6e-4); net = train(Net(**a).to(dev), loss=loss, epochs=epochs, lr=lr); report(f"{json.dumps(v)} {sum(p.numel() for p in net.parameters()) / 1e6:.0f}M", run(net)); del net; torch.cuda.empty_cache()
