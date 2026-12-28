"""Variants of the full-matrix predictor: number of matched tokens, previous tokens, regularisation, low rank / quantised matrices."""
import fcntl, sys, time
from pathlib import Path
import torch
from predict_test import LAT, VAL, load
from predict_full import quant, r
import sim
TRN = [f for f in LAT if int(f.stem) % 8 != 7]
def match(x, y, delta, k, skip):
    """encoder-side choice on the original coefficients; similarity in the space scaled by 1/sqrt(var + step^2/2)"""
    w = 1 / (x.square().mean(0) + delta ** 2 / 2).sqrt(); a = x * w; a = a / a.norm(dim=1, keepdim=True); S = (a @ a.T).masked_fill_(torch.ones(len(x), len(x), dtype=torch.bool).triu(-skip), -2.0); return S.topk(k, 1).indices.clamp_min(0)
def regs(y, m, np): z = torch.zeros(np, r); p = torch.cat((z, y)); return torch.cat([p[np - 1 - i:len(p) - 1 - i] for i in range(np)] + [y[m[:, i]] for i in range(m.size(1))], 1)
def fit(delta, np, nm, ridge):
    b = np + nm; G = torch.zeros(b * r, b * r); H = torch.zeros(b * r, r); n = 0
    for f in TRN: _, c = load(f); x = c - c.mean(0); y = quant(x, delta)[1]; m = match(x, y, delta, nm, np); X = regs(y, m, np)[8:]; G.addmm_(X.T, X); H.addmm_(X.T, x[8:]); n += len(X)
    out = {}
    for lam in ridge: G.diagonal().add_(lam * n * delta ** 2 / 12 + 1e-3 * n); L = torch.linalg.cholesky(G); out[lam] = torch.cholesky_solve(H, L).T.contiguous(); del L; G.diagonal().sub_(lam * n * delta ** 2 / 12 + 1e-3 * n)
    return out
def run(x, delta, P, m, np):
    T = len(x); y = torch.zeros(T + np, r); q = torch.empty_like(x)
    for t in range(T): p = P @ torch.cat([y[t + np - 1 - i] for i in range(np)] + [y[(m[t, i] + np) if t > 8 else 0] for i in range(m.size(1))]); q[t], e = quant(x[t] - p, delta); y[t + np] = p + e
    return q, (x - y[np:]).square().sum() / x.square().sum()
if __name__ == "__main__":
    lock = open(Path(__file__).resolve().parents[3] / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); delta = 3.194; docs = []
    for f in VAL[1:5]: name, c = load(f); c = c[:2000]; x = c - c.mean(0); k, y = quant(x, delta); docs.append((name, x, sim.coef_bits(k, 32, "energy"), (x - y).square().sum() / x.square().sum()))
    def show(tag, P, np, nm):
        o = []
        for name, x, b0, d0 in docs: m = match(x, None, delta, nm, np); q, d = run(x, delta, P, m, np); o.append(((sim.coef_bits(q, 32, "energy") + 12 * nm * len(x)) / b0 - 1, (d / d0).item() - 1))
        print(f"{tag:34s} " + " ".join(f"{a:+.1%}/{b:+.1%}" for a, b in o) + f" | mean {sum(a for a, _ in o) / len(o):+.1%}", flush=True)
    for np, nm in ((2, 2), (2, 4), (1, 4)):
        t0 = time.time(); Ps = fit(delta, np, nm, (0.1, 0.4)); print(f"prev {np} match {nm}: fit {time.time() - t0:.0f}s", flush=True)
        for lam, P in Ps.items(): show(f"  ridge {lam}", P, np, nm)
        if (np, nm) == (2, 2):
            P = Ps[0.4]; s = P.abs().amax(1, keepdim=True) / 7; show("  ridge 0.4, 4 bit", (P / s).round() * s, 2, 2); U, S, V = torch.svd_lowrank(P, 700, niter=3); show("  ridge 0.4, rank 700", (U * S) @ V.T, 2, 2)
        del Ps
