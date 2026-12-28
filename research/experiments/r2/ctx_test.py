"""Static context models for the predicted, quantised coefficients (CPU). Trained on calibration documents, tested on held-out ones."""
import sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from predict_test import LAT, TRN, VAL, load, fit, code, matches
import sim
LIM = 15

def symbols(f, delta, A, T=2500):
    name, c = load(f); c = c[:T]; q, d = code(c, delta, A, [0, 1, 2, 3]); x = c - c.mean(0); m, _ = matches(x, 1 / (x.square().mean(0) + delta ** 2 / 2).sqrt()); return name, q, m

def feats(q, m, sig, order):
    """log-magnitude features, all causal: tokens before t, and earlier directions (in importance order) of token t"""
    T, r = q.shape; a = q.abs().clamp_max(LIM); a = a[:, order]; s = sig[order]; z = torch.zeros(2, r); p = torch.cat((z, a))
    prev = (p[1:-1] + p[:-2]) / 2; mt = (a[m[:, 0]] + a[m[:, 1]]) / 2; mt[:4] = prev[:4]
    def ratio(w):
        run = F.pad(a.cumsum(1), (1, 0))[:, :-1]; ex = F.pad(s.cumsum(0), (1, 0))[:-1]
        if w: run = run - F.pad(run, (w, 0))[:, :r]; ex = ex - F.pad(ex, (w, 0))[:r]
        return ((run + 0.7) / (ex + 0.7)).log()
    nb = lambda v: (F.avg_pool1d(F.pad(v[:, None], (4, 4)), 9, 1)[:, 0])           # neighbours in direction index of an already decoded token
    ls = (s + 1e-3).log().expand(T, r)
    return torch.stack((ls, ratio(16), ratio(96), ratio(0), ((prev + 0.15) / (s + 0.15)).log(), ((mt + 0.15) / (s + 0.15)).log(), ((nb(prev) + 0.1) / (F.avg_pool1d(F.pad(s[None, None], (4, 4)), 9, 1)[0, 0] + 0.1)).log(), ((nb(mt) + 0.1) / (F.avg_pool1d(F.pad(s[None, None], (4, 4)), 9, 1)[0, 0] + 0.1)).log()), -1), a

def fit_scale(X, a, iters=250):
    """log E|q| = w . features + b, Laplacian-like likelihood of |q| (geometric with mean mu)"""
    w = torch.zeros(X.size(1)); w[0] = 1.0; b = torch.zeros(1); w.requires_grad_(); b.requires_grad_(); opt = torch.optim.Adam([w, b], 0.03)
    for i in range(iters):
        j = torch.randint(0, len(X), (60000,)); mu = (X[j] @ w + b).clamp(-9, 4).exp(); loss = ((1 + mu).log() - a[j] * (mu.log() - (1 + mu).log())).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), b.detach()

def table_bits(sym, ctx, n, train=None):
    k = 2 * LIM + 1; h = torch.bincount(ctx * k + sym, minlength=n * k).view(n, k).double()
    if train is None: return h
    p = (train + 0.02 * train.sum(1, keepdim=True).clamp_min(1) / k + 1e-3); p = p / p.sum(1, keepdim=True); return -(h * p.log2()).sum().item()

if __name__ == "__main__":
    NB = 64
    import fcntl; lock = open(Path(__file__).resolve().parents[3] / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for delta in (3.194, 1.965):
        t0 = time.time(); A = fit(delta, [0, 1, 2, 3], 0.02); tr = [symbols(f, delta, A) for f in TRN[::3]]; te = [symbols(f, delta, A) for f in VAL[:6]]
        sig = torch.stack([q.abs().clamp_max(LIM).mean(0) for _, q, _ in tr]).mean(0) + 1e-4; order = torch.argsort(-sig, stable=True); print(f"step {delta}: symbols ready {time.time() - t0:.0f}s", flush=True)
        TRF = [(feats(q, m, sig, order), q[:, order]) for _, q, m in tr]; TEF = [(feats(q, m, sig, order), q[:, order]) for _, q, m in te]
        base = [sim.coef_bits(q, 32, "energy") for _, q, _ in te]; stat = 0
        for nm, use in (("sigma only", [0]), ("+energy", [0, 1, 2, 3]), ("+prev", [0, 1, 2, 3, 4, 6]), ("+match", [0, 1, 2, 3, 5, 7]), ("all", list(range(8)))):
            X = torch.cat([x[0][..., use].reshape(-1, len(use))[::7] for x, _ in TRF]); a = torch.cat([x[1].reshape(-1)[::7] for x, _ in TRF]); w, b = fit_scale(X, a)
            idx = lambda x: (((x[0][..., use] @ w + b).clamp(-7.5, 3) + 7.5) / 10.5 * NB).long().clamp(0, NB - 1).flatten(); sy = lambda q: (q.clamp(-LIM, LIM).long() + LIM).flatten()
            H = sum(table_bits(sy(q), idx(x), NB) for x, q in TRF); bits = [table_bits(sy(q), idx(x), NB, H) for x, q in TEF]
            print(f"  {nm:11s} vs adaptive class x energy tables: " + " ".join(f"{v / u - 1:+.1%}" for u, v in zip(base, bits)) + f" | total {sum(bits) / sum(base) - 1:+.1%} | w {[round(v, 2) for v in w.tolist()]}", flush=True)
