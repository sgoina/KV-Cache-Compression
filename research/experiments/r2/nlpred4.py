"""Third round of the predictor study: where the matched earlier tokens come from, number of stages, depth.

explicit k   the encoder sends the indices of the k most similar earlier tokens (13 bits each are added to the reported bits)
decoder k    no index is sent: after the first `early` coefficients of a token are decoded, the decoder looks for the k earlier tokens whose first
             coefficients are most similar and uses them for the rest of the token
trunk        the hidden state is updated by a residual block in every stage, so later stages see a deeper network"""
import fcntl, json, math, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(Path(__file__).parent)); import sim
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
step, theta, dev = 5.4, 0.2, "cuda"; files = sorted((R / ".cache/r2/lat").glob("*.pt")); torch.manual_seed(0); t0 = time.time(); INDEX_BITS = 13


def quant(x): z = x / step; q = z.sign() * (z.abs() + 0.5 - theta).floor(); return q, (q - 0.05 * q.sign()) * step


docs = [torch.load(f)["c"] for f in files]; X = [(d.to(dev).float() - d.to(dev).float().mean(0)).half() for d in docs]; del docs; r = X[0].size(1); tr = [i for i in range(len(X)) if i % 8 != 7]; va = [i for i in range(len(X)) if i % 8 == 7]
var = sum(X[i].float().square().sum(0) for i in tr) / sum(len(X[i]) for i in tr); mw = 1 / (var + step ** 2 / 2).sqrt()


def similar(a, k):
    """indices of the k most similar earlier tokens (gap > 2)"""
    a = (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(); T = len(a); m = torch.zeros(T, k, dtype=torch.long, device=dev); at = torch.arange(T, device=dev)
    for s in range(0, T, 2048): n = min(T, s + 2048) - s; C = (a[s:s + n] @ a.T).float(); C.masked_fill_(at[None] >= at[s:s + n, None] - 2, -2.0); m[s:s + n] = C.topk(k, 1).indices
    return m


Y = [quant(x.float())[1].half() for x in X]; off = torch.tensor([0] + [len(x) for x in X]).cumsum(0).tolist(); IX = {}
for K in (None, 32, 64, 128): IX[K] = torch.cat([similar((x.float() * mw) if K is None else (y[:, :K].float() * mw[:K]), 4) + o for x, y, o in zip(X, Y, off)])
YA, XA = torch.cat(Y), torch.cat(X); PREV = torch.stack((torch.arange(len(XA), device=dev) - 1, torch.arange(len(XA), device=dev) - 2), 1).clamp_min(0); del X, Y
pick = lambda S: torch.cat([torch.arange(off[i] + 8, off[i + 1], device=dev) for i in S]); TR, VA = pick(tr), pick(va); print(f"ready {time.time() - t0:.0f}s", flush=True)
get = lambda t, src: torch.cat([YA[s[t]].float().flatten(1) for s in src], 1)


def ridge(src, a, b):
    """linear prediction of coefficients a:b from the references in src"""
    n = sum(s.size(1) for s in src); G, H = torch.zeros(n * r, n * r, device=dev), torch.zeros(n * r, b - a, device=dev)
    for t in TR.split(4096): x = get(t, src); G.addmm_(x.T, x); H.addmm_(x.T, XA[t][:, a:b].float())
    G.diagonal().add_(len(TR) * (0.4 * step ** 2 / 12 + 1e-3)); L = torch.linalg.cholesky(G); del G; return torch.cholesky_solve(H, L)


CACHE = {}


def linear(mode, k, early):
    """[(first, last, sources, P^T)]"""
    if (mode, k, early) not in CACHE:
        for v in CACHE.values(): v[:] = [(a, b, s, p.cpu()) for a, b, s, p in v]
        CACHE[mode, k, early] = [(0, r, [PREV, IX[None][:, :k]], ridge([PREV, IX[None][:, :k]], 0, r))] if mode == "explicit" else [(0, early, [PREV], ridge([PREV], 0, early)), (early, r, [PREV, IX[early][:, :k]], ridge([PREV, IX[early][:, :k]], early, r))]; torch.cuda.empty_cache()
    CACHE[mode, k, early][:] = [(a, b, s, p.to(dev)) for a, b, s, p in CACHE[mode, k, early]]; return CACHE[mode, k, early]


class Net(nn.Module):
    def __init__(self, parts, cut, width=2048, top=768, trunk=False, depth=1, drop=0.1):
        super().__init__(); self.parts, self.cut, self.top, self.trunk = parts, list(cut) + [r], top, trunk; self.inp = nn.ModuleList(nn.Linear(sum(s.size(1) for s in src) * top, width) for _, _, src, _ in parts); self.own = nn.ModuleList(nn.Linear(b - a, width, bias=False) for a, b in zip(self.cut, self.cut[1:-1])); J = len(self.cut) - 1
        self.mid = nn.ModuleList(nn.ModuleList(nn.Linear(width, width) for _ in range(depth)) for _ in range(J)); self.out = nn.ModuleList(nn.Linear(width, b - a) for a, b in zip(self.cut, self.cut[1:])); self.drop = nn.Dropout(drop); self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(J)); iv = torch.zeros(r, device=dev)
        with torch.no_grad():
            for t in TR[::7].split(4096):
                for a, b, src, P in parts: iv[a:b] += (XA[t][:, a:b].float() - get(t, src) @ P).square().sum(0) / len(TR[::7])
        self.wt = 1 / (iv + step ** 2 / 4)
        for o in self.out: nn.init.zeros_(o.weight); nn.init.zeros_(o.bias)

    def forward(self, t, target, use=True):
        ps, qs, ys = [], [], []; h = 0; pi = -1; k = self.top
        for j, (a, b) in enumerate(zip(self.cut, self.cut[1:])):
            if pi + 1 < len(self.parts) and self.parts[pi + 1][0] == a: pi += 1; a0, _, src, P = self.parts[pi]; x = get(t, src); lin = x @ P; h = h + self.inp[pi]((x.view(len(t), -1, r)[:, :, :k] * mw[:k]).flatten(1))
            pj = lin[:, a - a0:b - a0].float()
            if use:
                z = F.gelu(self.norm[j](h))
                for i, m in enumerate(self.mid[j]): z = z + self.drop(F.gelu(m(z))) if not self.trunk else z
                if self.trunk:
                    for m in self.mid[j]: h = h + self.drop(m(F.gelu(self.norm[j](h))))
                    z = F.gelu(self.norm[j](h))
                pj = pj + self.out[j](self.drop(z)).float() * self.wt[a:b].rsqrt()
            q, e = quant(target[:, a:b] - pj.detach()); ps.append(pj); qs.append(q); ys.append(pj.detach() + e)
            if j < len(self.own): h = h + self.own[j]((ys[-1] - lin[:, a - a0:b - a0].float()) * self.wt[a:b].sqrt())
        return torch.cat(ps, 1), torch.cat(qs, 1), torch.cat(ys, 1)


def report(name, net, side, use=True):
    bits = err = n = 0; per = 0
    for i in va:
        qs = []
        with torch.no_grad():
            for a in torch.arange(off[i] + 8, off[i + 1], device=dev).split(2048): x = XA[a].float(); _, q, y = net(a, x, use); qs.append(q); err += (x - y).square().sum().item(); n += len(a)
        q = torch.cat(qs); bits += sim.coef_bits(q, 32, "energy") + side * len(q)
    global B0, E0
    if "B0" not in globals(): B0, E0 = bits, err
    print(f"{name:88s} {bits / n:5.0f} bits, error {err / n:5.0f} | {bits / B0 - 1:+.1%} bits, {err / E0 - 1:+.1%} error  {time.time() - t0:.0f}s", flush=True)


def train(net, epochs=12, lr=6e-4, wd=0.05, batch=1024):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); steps = epochs * (len(TR) // batch); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.1); i = 0
    while i < steps:
        for t in TR[torch.randperm(len(TR), device=dev)].split(batch):
            if i >= steps: break
            with torch.autocast("cuda", torch.bfloat16): target = XA[t].float(); p, _, _ = net(t, target)
            l = ((p - target).square() * net.wt).sum(1).mean() / r; opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); i += 1
    return net.eval()


V = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(mode="explicit", k=2, cut=[0, 32, 128, 512]), dict(mode="explicit", k=2, cut=[0, 32, 128, 512], trunk=True), dict(mode="explicit", k=1, cut=[0, 32, 128, 512], trunk=True), dict(mode="decoder", k=2, early=32, cut=[0, 32, 128, 512], trunk=True),
    dict(mode="decoder", k=2, early=128, cut=[0, 32, 128, 512], trunk=True), dict(mode="decoder", k=2, early=32, cut=[0, 32, 64, 128, 256, 512, 1024], trunk=True), dict(mode="decoder", k=4, early=32, cut=[0, 32, 128, 512], trunk=True)]
for v in V:
    torch.manual_seed(0); a = dict(v); mode, k, early, epochs = a.pop("mode"), a.pop("k"), a.pop("early", None), a.pop("epochs", 12); parts = linear(mode, k, early); side = INDEX_BITS * k if mode == "explicit" else 0; net = Net(parts, **a).to(dev)
    if (mode, k, early, "lin") not in CACHE.keys() | set(globals().get("SEEN", set())): SEEN = globals().get("SEEN", set()) | {(mode, k, early, "lin")}; report(f"linear only: {mode} {k} {early or ''}", net.eval(), side, use=False); net.train()
    train(net, epochs); report(f"{json.dumps(v)} {sum(p.numel() for p in net.parameters()) / 1e6:.0f}M", net, side); del net, parts; torch.cuda.empty_cache()
