"""Closed-loop prediction of the transform coefficients from the previous two tokens and matched earlier tokens (CPU, dumped latents)."""
import sys, time
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "research/experiments/r2")]
import sim
torch.set_num_threads(10); DEV = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_default_device(DEV)
LAT = sorted((R / ".cache/r2/lat").glob("*.pt")); TRN = [f for f in LAT if int(f.stem) % 8 != 7][:40]; VAL = [f for f in LAT if int(f.stem) % 8 == 7]

def load(f): d = torch.load(f, map_location="cpu"); return d["name"], d["c"].to(DEV).float()

def matches(c, w, k=2, skip=2):
    """best k earlier tokens by weighted cosine similarity (tokens t-1 and t-2 excluded)"""
    x = c * w; x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6); S = x @ x.T; T = len(c); S.masked_fill_(torch.ones(T, T, dtype=torch.bool).triu(-skip), -2.0); v, i = S.topk(k, 1); return i.clamp_min(0), v

def regressors(c, m):
    z = torch.zeros(1, c.size(1)); return torch.stack((torch.cat((z, c[:-1])), torch.cat((z, z, c[:-2])), c[m[:, 0]], c[m[:, 1]]))     # [4, T, r]

def fit(delta, use, ridge):
    """per-direction least squares on noisy regressors"""
    G = H = 0
    for f in TRN:
        _, c = load(f); c = c - c.mean(0); w = 1 / (c.square().mean(0) + delta ** 2 / 2).sqrt(); ch = c + torch.randn_like(c) * delta * 0.29 * (c.square().mean(0) > delta ** 2).float(); ch = torch.where(c.square().mean(0) > delta ** 2 / 4, ch, ch * 0)
        X = regressors(ch, matches(c, w)[0])[use][:, 8:]; G = G + torch.einsum("atj,btj->jab", X, X); H = H + torch.einsum("atj,tj->ja", X, c[8:])
    return torch.linalg.solve(G + ridge * torch.eye(len(use)) * G.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-3 * torch.eye(len(use)), H)

def code(c, delta, A, use, theta=0.2, shift=0.05):
    cm = c.mean(0); cm = (cm / (delta / 4)).round() * delta / 4; x = c - cm; T, r = x.shape; q = torch.empty_like(x); y = torch.zeros(T + 2, r)
    w = 1 / (x.square().mean(0) + delta ** 2 / 2).sqrt(); m, _ = matches(x, w)
    for t in range(T):
        p = 0
        if A is not None:
            reg = [y[t + 1], y[t], y[m[t, 0] + 2] if t > 3 else y[0] * 0, y[m[t, 1] + 2] if t > 3 else y[0] * 0]
            for a, u in enumerate(use): p = p + A[:, a] * reg[u]
        z = (x[t] - p) / delta; k = z.sign() * (z.abs() + 0.5 - theta).floor(); q[t] = k; y[t + 2] = p + (k - k.sign() * shift) * delta
    return q, (x - y[2:]).square().sum() / x.square().sum()

if __name__ == "__main__":
    for delta in (1.965, 3.194):
        t = time.time(); sets = {"none": [], "prev2": [0, 1], "prev2+match2": [0, 1, 2, 3]}; A = {k: (fit(delta, u, 0.02) if u else None) for k, u in sets.items()}; print(f"step {delta}, fit {time.time() - t:.0f}s", flush=True)
        for f in VAL[:7]:
            name, c = load(f); c = c[:4000]; out = []
            for k, u in sets.items():
                q, d = code(c, delta, A[k], u); side = 12.0 * 2 * len(c) if len(u) == 4 else 0; out.append((sim.coef_bits(q, 32, "energy") + side, d.item()))
            b0, d0 = out[0]; print(f"  {name[:26]:26s} {147456 * 8 * len(c) / b0:6.0f}x D {d0:.4f} | " + " | ".join(f"{k}: bits {b / b0 - 1:+.1%} D {d / d0 - 1:+.1%}" for k, (b, d) in list(zip(sets, out))[1:]), flush=True)
