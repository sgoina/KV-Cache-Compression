"""Fifth predictor study: codebooks (k-means, no gradient training). After the first coefficients of a token are decoded, the nearest of K centroids is looked
up and the mean residual of that cluster corrects the linear prediction of the remaining coefficients. Same data as nlpred5."""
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



def nearest(f, C): return torch.cat([(2 * a @ C.T - C.square().sum(1)).argmax(1) for a in f.split(4096)])


class Book:
    def __init__(self, stages, kappa=8.0, own=0.0, iters=12):
        """stages: [(first, end of the key, K)]: key = decoded coefficients first..end, corrects everything behind end"""
        self.S, self.C, self.M, self.own = stages, [], [], own
        for j, (a, b, K) in enumerate(stages):
            f, e = [], []
            for t in TR.split(8192): p, y, z = self.run(t, j); f.append(self.key(p, y, a, b).half()); e.append(((XA[t].float() - z)[:, b:]).half())
            f, e = torch.cat(f).float(), torch.cat(e); torch.manual_seed(0); C = f[torch.randperm(len(f), device=dev)[:K]].clone()
            for _ in range(iters): i = nearest(f, C); c = torch.bincount(i, minlength=K).float(); N = torch.zeros_like(C).index_add_(0, i, f); C = torch.where(c[:, None] > 0, N / c[:, None].clamp_min(1), f[torch.randint(len(f), (K,), device=dev)])
            i = nearest(f, C); c = torch.bincount(i, minlength=K).float(); M = torch.zeros(K, r - b, device=dev)
            for u in range(0, len(i), 65536): M.index_add_(0, i[u:u + 65536], e[u:u + 65536].float())
            self.C.append(C); self.M.append(M / (c[:, None] + kappa)); del f, e

    def key(self, p, y, a, b): return (y[:, a:b] * mw[a:b]) if not self.own else torch.cat((y[:, a:b] * mw[a:b], (y - p)[:, a:b] * sw[a:b] * self.own), 1)

    def run(self, t, stages):
        """linear prediction, decoded values so far (y), present prediction z"""
        p = refs(t) @ P; z = p.clone(); x = XA[t].float(); y = torch.zeros_like(x); self.q = torch.zeros_like(x); done = 0
        for j in range(stages + 1):
            if j == len(self.S): b = r
            else: b = self.S[j][1]
            q, e = quant(x[:, done:b] - z[:, done:b]); y[:, done:b] = z[:, done:b] + e; self.q[:, done:b] = q; done = b
            if j < stages: a = self.S[j][0]; z[:, b:] += self.M[j][nearest(self.key(p, y, a, b), self.C[j])]
        return p, y, z

    def __call__(self, t): _, y, _ = self.run(t, len(self.S)); return self.q, y


report("linear, one matched token", linear)
for v in (json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(stages=[[0, 48, 4096]]), dict(stages=[[0, 48, 16384]]), dict(stages=[[0, 48, 16384]], own=0.5), dict(stages=[[0, 48, 8192], [48, 256, 8192]])]): s = Book(**v); report(json.dumps(v) + f" {sum(m.numel() for m in s.M) / 1e6:.0f}M", s); del s; torch.cuda.empty_cache()
