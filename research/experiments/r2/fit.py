"""Offline dictionary fits from .cache/r2/feat (runs inside the job server, needs ~3 GB of free GPU memory).

cov(g): second moment of centred rows per 6-layer group, [12288, 12288] fp32, cached on disk.
dictionary(C, W, r): top eigenvectors U of W C W; analysis A = U^T W, synthesis D = U^T W^-1."""
import time
from pathlib import Path
import torch

N = 12288


def feature_files(feat, holdout=8):
    files = sorted(Path(feat).glob("[0-9]*.pt"))
    return [f for i, f in enumerate(files) if int(f.stem) % holdout != holdout - 1], [f for f in files if int(f.stem) % holdout == holdout - 1]


def covariances(files, out, groups, mean, weight=None):
    """Accumulate all requested groups in one pass over the documents. Rows are centred with the document mean."""
    C = {g: torch.zeros(N, N, device="cuda") for g in groups}; count = 0; dm = []
    for f in files:
        d = torch.load(f); x = d["x"]; m = d["mean"]
        for g in groups:
            y = (x[:, 6 * g:6 * g + 6].cuda().float() - m[6 * g:6 * g + 6].cuda()).flatten(1)
            if weight is not None: y.mul_(weight(d).cuda().sqrt()[:, None])
            C[g].addmm_(y.mT, y)
        count += len(x); dm.append(m)
    dm = torch.stack(dm)
    for g in groups:
        e = (dm[:, 6 * g:6 * g + 6].cuda() - mean[6 * g:6 * g + 6].cuda()).flatten(1)
        C[g].addmm_(e.mT, e, alpha=20.0)          # document means: a few rows' worth, so the basis also covers them
        C[g].div_(count); torch.save(C[g].cpu(), Path(out) / f"cov{g}.pt")
    return count


def sqrt_blocks(M, lam=0.02, power=0.5):
    """M [B, 128, 128] -> W = (M + lam * tr/128 I)^power and its inverse."""
    e, v = torch.linalg.eigh(M.double()); e = e.clamp_min(0); e = e + lam * e.mean(-1, keepdim=True) + 1e-30
    return ((v * e.pow(power)[..., None, :]) @ v.mT).float(), ((v * e.pow(-power)[..., None, :]) @ v.mT).float()


def apply_blocks(C, W):
    """W C W for block diagonal W [B, 128, 128], C [N, N]."""
    B = W.size(0); n = C.size(0)
    C = torch.bmm(W, C.view(B, 128, n)).view(n, n)
    return torch.bmm(W, C.mT.reshape(B, 128, n)).view(n, n)


def top_eig(S, r, iters=6, extra=64, seed=1):
    g = torch.Generator(device=S.device).manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(S.size(0), r + extra, generator=g, device=S.device)).Q
    for _ in range(iters): Q = torch.linalg.qr(S @ Q).Q
    T = Q.mT @ (S @ Q); e, v = torch.linalg.eigh((T + T.mT) / 2)
    return e.flip(0)[:r], (Q @ v.flip(1)[:, :r])


def dictionary(C, W, Wi, r):
    S = apply_blocks(C, W); total = S.diagonal().sum().item()
    e, U = top_eig(S, r); U = U.mT.contiguous(); B = W.size(0)
    A = torch.bmm(U.view(r, B, 128).transpose(0, 1), W).transpose(0, 1).reshape(r, -1)
    D = torch.bmm(U.view(r, B, 128).transpose(0, 1), Wi).transpose(0, 1).reshape(r, -1)
    return A, D, e, total
