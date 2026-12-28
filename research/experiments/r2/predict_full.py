"""Full-matrix linear prediction of the coefficients from the reconstructed previous two and two matched tokens (GPU)."""
import fcntl, sys, time
from pathlib import Path
import torch
from predict_test import LAT, VAL, load, matches, fit as fit_diag, code as code_diag
import sim
TRN = [f for f in LAT if int(f.stem) % 8 != 7]; r = 2304

def quant(x, delta, theta=0.2, shift=0.05): z = x / delta; k = z.sign() * (z.abs() + 0.5 - theta).floor(); return k, (k - k.sign() * shift) * delta
def prep(f, delta): _, c = load(f); x = c - c.mean(0); m, _ = matches(x, 1 / (x.square().mean(0) + delta ** 2 / 2).sqrt()); return x, quant(x, delta)[1], m
def regs(y, m): z = torch.zeros(2, r); p = torch.cat((z, y)); return torch.cat((p[1:-1], p[:-2], y[m[:, 0]], y[m[:, 1]]), 1)
def fit_full(delta, ridge, blocks=4):
    G = torch.zeros(blocks * r, blocks * r); H = torch.zeros(blocks * r, r); n = 0
    for f in TRN: x, y, m = prep(f, delta); X = regs(y, m)[4:, :blocks * r]; G.addmm_(X.T, X); H.addmm_(X.T, x[4:]); n += len(X)
    out = {}
    for lam in ridge: K = G.clone(); K.diagonal().add_(lam * n * delta ** 2 / 12 + 1e-3 * n); L = torch.linalg.cholesky(K); out[lam] = torch.cholesky_solve(H, L).T.clone(); del K, L
    return out
def code_full(x, delta, P, m, blocks=4):
    T = len(x); y = torch.zeros(T + 2, r); q = torch.empty_like(x)
    for t in range(T):
        u = [y[t + 1], y[t], y[m[t, 0] + 2], y[m[t, 1] + 2]][:blocks] if t > 3 else [y[t + 1], y[t], y[0], y[0]][:blocks]
        p = P @ torch.cat(u); q[t], e = quant(x[t] - p, delta); y[t + 2] = p + e
    return q, (x - y[2:]).square().sum() / x.square().sum()
if __name__ == "__main__":
    lock = open(Path(__file__).resolve().parents[3] / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); delta = 3.194; t0 = time.time()
    Ps = fit_full(delta, (0.3, 3.0, 30.0)); P2 = fit_full(delta, (3.0,), 2)[3.0]; print(f"fit {time.time() - t0:.0f}s, {len(TRN)} documents", flush=True); A = fit_diag(delta, [0, 1, 2, 3], 0.02)
    for f in VAL[:5]:
        name, c = load(f); c = c[:2500]; x = c - c.mean(0); m, _ = matches(x, 1 / (x.square().mean(0) + delta ** 2 / 2).sqrt()); q0, d0 = code_diag(c, delta, None, []); b0 = sim.coef_bits(q0, 32, "energy"); d0 = (x - quant(x, delta)[1]).square().sum() / x.square().sum(); out = []
        qd, dd = code_diag(c, delta, A, [0, 1, 2, 3]); out.append(("diag 4", qd, dd, 24)); q, d = code_full(x, delta, P2, m, 2); out.append(("full prev2", q, d, 0))
        for lam, P in Ps.items(): q, d = code_full(x, delta, P, m); out.append((f"full 4 ridge {lam}", q, d, 24))
        print(f"  {name[:24]:24s} {147456 * 8 * len(c) / b0:5.0f}x | " + " | ".join(f"{n}: {(sim.coef_bits(q, 32, 'energy') + s * len(c)) / b0 - 1:+.1%} D {d / d0 - 1:+.1%}" for n, q, d, s in out), flush=True)
