"""CPU-only information budget: Gaussian reverse water-filling of metric-weighted KV rows for different joint-layer group sizes.

Uses the collected public/synthetic calibration rows; every 8th document is held out. First stage: 6-layer PCA to 1280 dims."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(R / "research/experiments/r2")); sys.dont_write_bytecode = True
import fit
torch.set_num_threads(14); torch.set_grad_enabled(False)
OUT = R / ".cache/r2/rd"; t0 = time.time()
st = torch.load(R / ".cache/r2/feat/metric.pt", weights_only=False)
tr, va = fit.feature_files(R / ".cache/r2/feat"); MU = torch.load(R / ".cache/r2/cov/mu.pt")
VAR = torch.stack([torch.load(f, mmap=True)["rms"].clone() for f in tr]).square().mean(0)
trace = lambda m: m.diagonal(dim1=-2, dim2=-1).sum(-1)
lm, ask = st["(0, 'lm')"] + st["(1, 'lm')"], st["(0, 'ask')"] + st["(1, 'ask')"]
M = lm * (0.5 / (trace(lm) * VAR).sum()) + ask * (0.5 / (trace(ask) * VAR).sum())
W, Wi = fit.sqrt_blocks(M.view(-1, 128, 128), 0.05, 0.5); W, Wi = W.view(36, 2, 8, 128, 128), Wi.view(36, 2, 8, 128, 128)
A, tot = [], []
for g in range(6):
    C = torch.load(R / f".cache/r2/cov/cov{g}.pt", mmap=True); ls = list(range(6 * g, 6 * g + 6))
    a, d, e, total = fit.dictionary(C, W[ls].reshape(96, 128, 128), Wi[ls].reshape(96, 128, 128), 1280); A.append(a); tot.append(total)
    print(f"group {g}: explained {e.sum().item() / total:.4f}, share {total:.3g}, {time.time() - t0:.0f}s", flush=True)
def project(files):
    z, w = [], []
    for f in files:
        d = torch.load(f); x = d["x"].float()
        parts = [((x[:, 6 * g:6 * g + 6] - MU[6 * g:6 * g + 6]).flatten(1) @ A[g].mT) for g in range(6)]
        res = [((torch.bmm((x[:, 6 * g:6 * g + 6] - MU[6 * g:6 * g + 6]).transpose(0, 1).reshape(6, len(x), 16, 128).permute(0, 2, 1, 3).reshape(96, len(x), 128), W[6 * g:6 * g + 6].reshape(96, 128, 128))).square().sum() / len(x)).item() for g in range(6)]
        z.append(torch.stack(parts, 1)); w.append(res)
    return torch.stack([a.mean(0) for a in z]), torch.cat([a - a.mean(0) for a in z]), torch.tensor(w).mean(0)
mt, zt, et = project(tr); mv, zv, ev = project(va); print("projected", zt.shape, zv.shape, f"{time.time() - t0:.0f}s", flush=True)
torch.save(dict(zt=zt.half(), zv=zv.half(), et=et, ev=ev, tot=tot), OUT / "z.pt")
tail = (ev - (zv.square().sum(-1).mean(0) + 0)).clamp_min(0); total = ev.sum().item()
print("held-out energy outside the 6x1280 basis:", (tail.sum() / total).item())
def curve(size):
    lam = []
    for s in range(0, 6, size):
        a = zt[:, s:s + size].flatten(1).float(); S = a.T @ a / len(a); e, U = torch.linalg.eigh(S); lam.append((zv[:, s:s + size].flatten(1).float() @ U).square().mean(0))
    return torch.cat(lam)
curves = {}
for size in (1, 2, 3, 6):
    v = curve(size); curves[size] = v; rows = []
    for ratio in (100, 160, 200, 300, 400, 500, 700, 1000, 1500, 2000):
        bits = 147456 * 8 / ratio * 0.95; lo, hi = 1e-12, v.max().item()
        for _ in range(60):
            th = (lo * hi) ** 0.5; r = 0.5 * (v / th).clamp_min(1).log2().sum().item()
            if r > bits: lo = th
            else: hi = th
        rows.append((ratio, (v.clamp_max(th).sum().item() + tail.sum().item()) / total, int((v > th).sum())))
    print(f"joint {6 * size:2d} layers: " + " ".join(f"{r}x:{d:.3f}({k})" for r, d, k in rows), flush=True)
torch.save(curves, OUT / "curves.pt"); print(f"done {time.time() - t0:.0f}s")
