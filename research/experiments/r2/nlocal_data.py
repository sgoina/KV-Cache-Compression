"""Coefficient dumps of the J1 basis and synthetic precision levels, shared by the local predictor rehearsals (same documents and levels as nlocal.py)."""
from pathlib import Path
import torch
HERE = Path(__file__).resolve(); R = HERE.parents[min(3, len(HERE.parents) - 1)]


def docs(): return [(lambda c: c - c.mean(0))(torch.load(f)["c"].float()).half() for f in sorted((R / ".cache/r2/lat").glob("*.pt"))]


def levels(n, seed):
    """30% of the tokens above 0, correlated between neighbours"""
    g = torch.Generator().manual_seed(seed); e = torch.randn(n, generator=g); v = torch.empty(n); s = 0.0
    for i, a in enumerate(e.tolist()): s = 0.6 * s + 0.8 * a; v[i] = s
    p = torch.tensor([.68, .84, .92, .96, .98, .99, .995, .998]); return torch.bucketize(v, v.quantile(p)).clamp(0, 8)
