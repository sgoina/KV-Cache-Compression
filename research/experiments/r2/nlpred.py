"""Does a small network predict coefficients better than the linear predictor? Offline test on stored coefficients of the J1 dictionary (r = 2304).

References are open-loop quantised values of the two previous and two matched earlier tokens. Compared on held-out documents (index % 8 == 7):
  none     no prediction
  linear   ridge regression p = P x (what the codec does)
  mlp      p + hidden layer on the same references
  split K  the first K coefficients of the token are coded first (linear prediction), the rest is predicted from them as well (within-token, nonlinear)
  ids      linear + shrunken mean residual of the token id (upper estimate of what a token codebook could give; information only, not used in the codec)
Bits: entropy of the quantised residual with 32 variance classes x energy contexts; distortion at the same step."""
import fcntl, random, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(Path(__file__).parent)); import sim
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
step, theta, dev = float(sys.argv[1]) if len(sys.argv) > 1 else 5.4, 0.2, "cuda"; files = sorted((R / ".cache/r2/lat").glob("*.pt")); torch.manual_seed(0); t0 = time.time()


def quant(x): z = x / step; q = z.sign() * (z.abs() + 0.5 - theta).floor(); return q, (q - 0.05 * q.sign()) * step


docs = [torch.load(f) for f in files]; X = [(d["c"].to(dev).float() - d["c"].to(dev).float().mean(0)).half() for d in docs]; ids = [d["ids"][3:].to(dev) for d in docs]; r = X[0].size(1); tr = [i for i in range(len(X)) if i % 8 != 7]; va = [i for i in range(len(X)) if i % 8 == 7]
var = sum(X[i].float().square().sum(0) for i in tr) / sum(len(X[i]) for i in tr); mw = 1 / (var + step ** 2 / 2).sqrt()


def refs(i):
    """positions of the four references per token (-1 = none), concatenated later"""
    x = X[i].float(); a = x * mw; a = (a / a.norm(dim=1, keepdim=True)).half(); T = len(x); m = torch.zeros(T, 2, dtype=torch.long, device=dev)
    for s in range(0, T, 2048): n = min(T, s + 2048) - s; C = (a[s:s + n] @ a.T).float(); C.masked_fill_(torch.arange(T, device=dev)[None] >= torch.arange(s, s + n, device=dev)[:, None] - 2, -2.0); m[s:s + n] = C.topk(2, 1).indices
    t = torch.arange(T, device=dev); return torch.stack((t - 1, t - 2, m[:, 0], m[:, 1]), 1)


Y = [quant(x.float())[1].half() for x in X]; M = [refs(i) for i in range(len(X))]; off = torch.tensor([0] + [len(x) for x in X]).cumsum(0).tolist(); YA, XA, ID = torch.cat(Y), torch.cat(X), torch.cat(ids); RA = torch.cat([m + o for m, o in zip(M, off)]); del X, Y
pick = lambda S: torch.cat([torch.arange(off[i] + 8, off[i + 1], device=dev) for i in S]); TR, VA = pick(tr), pick(va); print(f"{len(TR)} training and {len(VA)} held-out tokens, {time.time() - t0:.0f}s", flush=True)
ref = lambda t: YA[RA[t]].float().flatten(1)
G, H = torch.zeros(4 * r, 4 * r, device=dev), torch.zeros(4 * r, r, device=dev)
for t in TR.split(4096): x = ref(t); G.addmm_(x.T, x); H.addmm_(x.T, XA[t].float())
G.diagonal().add_(len(TR) * (0.4 * step ** 2 / 12 + 1e-3)); P = torch.cholesky_solve(H, torch.linalg.cholesky(G)).T.contiguous(); del G, H; torch.cuda.empty_cache()
iv = sum((XA[t].float() - ref(t) @ P.T).square().sum(0) for t in TR.split(4096)) / len(TR); wt = 1 / (iv + step ** 2 / 4); print(f"linear predictor {time.time() - t0:.0f}s, innovation energy {iv.sum() / var.sum():.3f} of the variance (training)", flush=True)


def report(name, predict):
    """predict(token indices) -> prediction, or (prediction, K, function(decoded first K values) -> prediction of the rest)"""
    bits = err = n = 0
    for i in va:
        t = torch.arange(off[i] + 8, off[i + 1], device=dev); qs = []; e = 0
        with torch.no_grad():
            for a in t.split(2048):
                p = predict(a); x = XA[a].float()
                if isinstance(p, tuple): p, K, rest = p; q0, y0 = quant(x[:, :K] - p[:, :K]); p = torch.cat((p[:, :K], rest(p[:, :K] + y0)), 1)
                q, y = quant(x - p); qs.append(q); e += (x - p - y).square().sum().item()
        bits += sim.coef_bits(torch.cat(qs), 32, "energy"); err += e; n += len(t)
    global B0, E0
    if name == "linear": B0, E0 = bits, err
    print(f"{name:14s} {bits / n:7.0f} bits/token, error {err / n:7.0f}" + (f"   against linear: {bits / B0 - 1:+.1%} bits, {err / E0 - 1:+.1%} error" if "B0" in globals() else "") + f"   {time.time() - t0:.0f}s", flush=True)


report("none", lambda t: torch.zeros(len(t), r, device=dev)); report("linear", lambda t: ref(t) @ P.T)


class Net(nn.Module):
    def __init__(self, K, width): super().__init__(); self.K = K; self.a = nn.Linear(5 * r + (K if K else 0), width); self.b = nn.Linear(width, r); self.drop = nn.Dropout(0.1); nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x, p, own=None):
        h = torch.cat([v * mw for v in x.view(-1, 4, r).unbind(1)] + [p * mw] + ([(own - p[:, :self.K]) * wt[:self.K].sqrt()] if self.K else []), 1); return p + self.b(self.drop(F.gelu(self.a(h)))) * wt.rsqrt()


def train(K, width=2048, epochs=12, lr=6e-4):
    net = Net(K, width).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05); steps = epochs * (len(TR) // 1024); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.1); i = 0
    while i < steps:
        for t in TR[torch.randperm(len(TR), device=dev)].split(1024):
            if i >= steps: break
            with torch.autocast("cuda", torch.bfloat16): x = ref(t); p = x @ P.T; target = XA[t].float(); own = None if not K else p[:, :K] + quant(target[:, :K] - p[:, :K].float())[1]; out = net(x, p, own)
            loss = (((out.float() - target).square() * wt)[:, K:]).sum(1).mean() / r; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); i += 1
    return net.eval()


for K in (0, 64, 256):
    net = train(K); print(f"K {K}: trained {time.time() - t0:.0f}s, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters", flush=True)
    if not K: report("mlp", lambda t: net(x := ref(t), x @ P.T))
    else: report(f"split {K}", lambda t: ((p := (x := ref(t)) @ P.T), K, lambda own: net(x, p, own)[:, K:]))
    del net; torch.cuda.empty_cache()
u, inv, cnt = ID[TR].unique(return_inverse=True, return_counts=True); S = torch.zeros(len(u), r, device=dev)
for a in range(0, len(TR), 4096): t = TR[a:a + 4096]; S.index_add_(0, inv[a:a + 4096], XA[t].float() - ref(t) @ P.T)
S /= (cnt[:, None] + 3.0); pos = lambda i: torch.searchsorted(u, i).clamp_max(len(u) - 1); known = (u[pos(ID[VA])] == ID[VA]).float().mean().item(); print(f"{len(u)} token ids, {known:.1%} of the held-out tokens known")
report("ids", lambda t: ref(t) @ P.T + S[(j := pos(ID[t]))] * (u[j] == ID[t])[:, None])
