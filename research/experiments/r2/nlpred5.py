"""Fourth predictor study: nonlinear prediction without gradient training.

Random-feature ridge regression: features gelu(R u + b) with a fixed pseudo-random matrix R (made from a seed, costs no asset bytes), the output matrix is the
closed-form solution of a linear regression, like the linear predictor of version 4. Coefficients are predicted in stages; every stage also sees the
stages of the same token that are already decoded. Same data and quantiser as nlpred3/nlpred4 (J1, r = 2304, step 5.4, one matched token).

  nlpred5.py '[{"F": 8192, "cut": [0, 32, 128, 512]}]'"""
import fcntl, json, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(Path(__file__).parent)); import sim
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); torch.set_grad_enabled(False)
step, theta, dev = 5.4, 0.2, "cuda"; files = sorted((R / ".cache/r2/lat").glob("*.pt")); t0 = time.time(); INDEX_BITS = 13


def quant(x): z = x / step; q = z.sign() * (z.abs() + 0.5 - theta).floor(); return q, (q - 0.05 * q.sign()) * step


X = [(lambda d: (d - d.mean(0)).half())(torch.load(f)["c"].to(dev).float()) for f in files]; r = X[0].size(1); tr = [i for i in range(len(X)) if i % 8 != 7]; va = [i for i in range(len(X)) if i % 8 == 7]
var = sum(X[i].float().square().sum(0) for i in tr) / sum(len(X[i]) for i in tr); mw = 1 / (var + step ** 2 / 2).sqrt(); off = torch.tensor([0] + [len(x) for x in X]).cumsum(0).tolist()


def similar(a):
    a = (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(); T = len(a); m = torch.zeros(T, 1, dtype=torch.long, device=dev); at = torch.arange(T, device=dev)
    for s in range(0, T, 2048): n = min(T, s + 2048) - s; C = (a[s:s + n] @ a.T).float(); C.masked_fill_(at[None] >= at[s:s + n, None] - 2, -2.0); m[s:s + n] = C.topk(1, 1).indices
    return m


IX = torch.cat([similar(x.float() * mw) + o for x, o in zip(X, off)]); XA = torch.cat(X); YA = torch.cat([quant(x.float())[1].half() for x in X]); del X; n = len(XA); at = torch.arange(n, device=dev); REF = torch.stack((at - 1, at - 2, IX[:, 0]), 1).clamp_min(0)
pick = lambda S: torch.cat([torch.arange(off[i] + 8, off[i + 1], device=dev) for i in S]); TR, VA = pick(tr), pick(va); refs = lambda t: YA[REF[t]].float().flatten(1)
G, H = torch.zeros(3 * r, 3 * r, device=dev), torch.zeros(3 * r, r, device=dev)
for t in TR.split(4096): x = refs(t); G.addmm_(x.T, x); H.addmm_(x.T, XA[t].float())
G.diagonal().add_(len(TR) * (0.4 * step ** 2 / 12 + 1e-3)); P = torch.cholesky_solve(H, torch.linalg.cholesky(G)); del G, H; iv = sum((XA[t].float() - refs(t) @ P).square().sum(0) for t in TR.split(4096)) / len(TR); wt = 1 / (iv + step ** 2 / 4); sw = wt.sqrt(); print(f"ready {time.time() - t0:.0f}s", flush=True)


def report(name, pred):
    """pred(t) -> prediction and reconstruction of all coefficients"""
    bits = err = m = 0
    for i in va:
        Q = []
        for t in torch.arange(off[i] + 8, off[i + 1], device=dev).split(2048): q, y = pred(t); Q.append(q); err += (XA[t].float() - y).square().sum().item(); m += len(t)
        Q = torch.cat(Q); bits += sim.coef_bits(Q, 32, "energy") + INDEX_BITS * len(Q)
    global B0, E0
    if "B0" not in globals(): B0, E0 = bits, err
    print(f"{name:70s} {bits / m:5.0f} bits, error {err / m:5.0f} | {bits / B0 - 1:+.1%} bits, {err / E0 - 1:+.1%} error  {time.time() - t0:.0f}s", flush=True)


def linear(t): p = refs(t) @ P; q, e = quant(XA[t].float() - p); return q, p + e


class Staged:
    def __init__(self, F_, cut, top=768, scale=1.0, ridge=0.3, own=2.0, seed=0):
        self.cut = list(cut) + [r]; self.top = top; self.B, self.o = [], []; g = torch.Generator(dev).manual_seed(seed); self.own = own; self.R = []
        for j, (a, b) in enumerate(zip(self.cut, self.cut[1:])):
            d = 4 * top + a; self.R.append((torch.randn(d, F_, generator=g, device=dev) * scale / d ** 0.5, torch.rand(F_, generator=g, device=dev) * 2 - 1))
            m = F_ + d + 1; G, H = torch.zeros(m, m, device=dev), torch.zeros(m, b - a, device=dev)
            for t in TR.split(8192): p, ys = self.run(t, j); f = self.features(t, j, p, ys); G.addmm_(f.T, f); H.addmm_(f.T, (XA[t][:, a:b].float() - p[:, a:b]) * sw[a:b])
            G.diagonal().add_(ridge * len(TR) * G.diagonal().mean() / len(TR)); self.B.append(torch.cholesky_solve(H, torch.linalg.cholesky(G))); del G, H

    def features(self, t, j, p, ys):
        k = self.top; a = self.cut[j]; u = [(YA[REF[t]].float()[:, :, :k] * mw[:k]).flatten(1), p[:, :k] * mw[:k]]
        if a: u.append((torch.cat(ys, 1) - p[:, :a]) * sw[:a] * self.own)
        u = torch.cat(u, 1); W, b = self.R[j]; return torch.cat((F.gelu(u @ W + b), u, u.new_ones(len(u), 1)), 1)

    def run(self, t, stages):
        p = refs(t) @ P; ys = []; self.q = []; x = XA[t].float()
        for j in range(stages): a, b = self.cut[j], self.cut[j + 1]; z = p[:, a:b] + (self.features(t, j, p, ys) @ self.B[j]) / sw[a:b]; q, e = quant(x[:, a:b] - z); ys.append(z + e); self.q.append(q)
        return p, ys

    def __call__(self, t): _, ys = self.run(t, len(self.cut) - 1); return torch.cat(self.q, 1), torch.cat(ys, 1)


report("linear, one matched token", linear)
for v in (json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(F_=1, cut=[0, 32, 128, 512]), dict(F_=8192, cut=[0, 32, 128, 512]), dict(F_=8192, cut=[0, 32, 128, 512], scale=3.0)]): s = Staged(**v); report(json.dumps(v) + f" {sum(b.numel() for b in s.B) / 1e6:.0f}M", s); del s; torch.cuda.empty_cache()
