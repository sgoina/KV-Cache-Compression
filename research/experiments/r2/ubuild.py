"""Fit and assemble the assets of ucodec.py.

Input: a dictionary (rows U in the metric space of W), coefficients of calibration documents c [T, r] and their token levels.
Order: predictor (ridge regression on noisy values) -> classes, tables and centroid offsets in the closed loop -> storage."""
import math, os
import numpy as np
import torch
import ucodec as C
from tbuild import matrix_encode
from jbuild import pack_blocks

NC = C.NC


def unit(x, mw): a = x * mw; return (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half()


def matches(x, mw): S, N = C.layout(len(x)); return C.match(unit(x, mw), S, N), N


def fit_predictor(docs, levels, mw, fine, ridge=0.4, theta=0.2, shift=0.05):
    """ridge regression of x[t] on the coded values of t-1, t-2 and two matched tokens (coding noise imitated by a dead-zone quantiser)"""
    r = docs[0].size(1); G = torch.zeros(4 * r, 4 * r, device="cuda"); H = torch.zeros(4 * r, r, device="cuda"); n = 0; step = 1.5 * fine
    for x, lev in zip(docs, levels):
        x = x.cuda().float(); s = step * torch.exp2(-0.5 * lev.cuda().float())[:, None]; z = x / s; k = z.sign() * (z.abs() + 0.5 - theta).floor(); y = (k - k.sign() * shift) * s; m, N = matches(x, mw); t = torch.arange(len(x), device="cuda"); t = t[t % N >= 4]
        X = torch.cat((y[t - 1], y[t - 2], y[m[t, 0]], y[m[t, 1]]), 1); G.addmm_(X.T, X); H.addmm_(X.T, x[t]); n += len(t)
    G.diagonal().add_(ridge * n * step ** 2 / 12 + 1e-3 * n); P = torch.cholesky_solve(H, torch.linalg.cholesky(G)).T.contiguous(); return P


class Batch:
    """equally long documents coded side by side; x [B, N, r], lev [B, N]"""
    def __init__(self, docs, levels, N, mw, mean=True):
        keep = [i for i, d in enumerate(docs) if len(d) >= N]; self.x = torch.stack([docs[i][:N] for i in keep]).cuda().float(); self.lev = torch.stack([levels[i][:N] for i in keep]).cuda().long(); self.N = N; self.r = self.x.size(2); self.n = len(keep) * N
        self.m = torch.cat([torch.where((m := C.match(unit(d, mw), 1, N)) < 0, m, m + b * N) for b, d in enumerate(self.x)]); self.f = self.x.reshape(self.n, self.r); self.l = self.lev.reshape(-1)

    def loop(self, P, fine, tr, cls):
        y, k, o = C.closed_loop(P, fine, tr, self.m, self.N, cls, self.l, x=self.f); e = (cls + 2 * self.l[:, None]).clamp_max(NC - 1); st = fine * torch.exp2(-0.5 * self.l.float())[:, None]; res = self.f - y + tr.value(k.float(), o, e) * st; return y, k, o, e, res


def laplace_tables():
    """prior: symbol probabilities of a Laplacian source in each effective class, [NC, 32]"""
    e = torch.arange(NC, dtype=torch.float64); sk = torch.exp2((e - 14) / 4 - 1); low = torch.from_numpy(C.LOWS).double(); b = sk / 2 ** 0.5; h = torch.arange(-15, 17, dtype=torch.float64)[None]; w = torch.exp2(low)[:, None]; lo = torch.where(low[:, None] > 0, h * w - 0.5, h - 0.5); hi = lo + w; F = lambda t: torch.where(t < 0, 0.5 * torch.exp(t / b[:, None]), 1 - 0.5 * torch.exp(-t / b[:, None])); p = (F(hi) - F(lo)).clamp_min(1e-7); p[:, 31] = 1e-5; return p / p.sum(1, keepdim=True)


def fit_tables(k, o, e, lev):
    low = torch.from_numpy(C.LOWS).to(k.device)[e]; h = k.int() >> low; s = torch.where(h.abs() <= 15, h + 15, 31); H = torch.zeros(NC * 64, device=k.device, dtype=torch.float64)
    for a, b, c in zip(e.split(4096), o.split(4096), s.split(4096)): H += torch.bincount(((a * 2 + b.long()) * 32 + c).flatten(), minlength=NC * 64)
    H = H.view(NC, 2, 32); M = H.clone(); z = torch.from_numpy(C.LOWS == 0).to(k.device); M[z] = torch.cat((H[z][:, :, :31].flip(2), H[z][:, :, 31:]), 2); M[~z] = torch.cat((H[~z][:, :, :30].flip(2), H[~z][:, :, 30:]), 2); H = H + M; H = H + 24 * laplace_tables().to(k.device)[:, None]
    lv = torch.bincount(lev, minlength=32).double()[:32] + torch.tensor([1.0] * C.LEVELS + [1e-3] * (32 - C.LEVELS), device=k.device).double(); return torch.cat((H.view(NC * 2, 32) / H.sum(2).view(-1, 1), (lv / lv.sum())[None]))


def fit_offsets(res, k, o, e, st):
    a = k.abs(); d = res / st * k.sign() - (2 * a - o.float() * (a > 0)); num, cnt = torch.zeros(2, NC * 6, device=k.device).unbind(0); v = a.clamp(1, 3).long() - 1; sel = (a > 0) & (a < 60); ix = ((e * 2 + o.long()) * 3 + v)[sel]; num.index_add_(0, ix, d[sel]); cnt.index_add_(0, ix, torch.ones(ix.numel(), device=k.device)); return (num / (cnt + 60)).view(NC, 2, 3).clamp(-0.9, 0.9)


def code_length(k, o, e, lev, prob):
    b = -prob.log2().float(); low = torch.from_numpy(C.LOWS).to(k.device)[e]; h = k.int() >> low; s = torch.where(h.abs() <= 15, h + 15, 31); return (b[e * 2 + o.long(), s].double().sum() + low.double().sum() + 32.0 * (s == 31).sum() + b[2 * NC][lev].double().sum()).item()


def classes(res, lev, fine): v = res[lev == 0].square().mean(0).sqrt().clamp_min(1e-6); return (4 * (v / fine).log2() + 14).round().clamp(0, NC - 1).long()


def fit_quantiser(bt, P, fine, lam=0.25, block=64, rounds=5, log=print):
    """alternates the closed loop with classes, tables and centroids -> dict(cls, prob, off) and the trellis"""
    prob = torch.cat((laplace_tables().repeat_interleave(2, 0), torch.full((1, 32), 1 / 32).double())).cuda(); off = torch.zeros(NC, 2, 3, device="cuda"); cls = classes(bt.f * 0.7, bt.l, fine); st = fine * torch.exp2(-0.5 * bt.l.float())[:, None]
    for i in range(rounds):
        tr = C.Trellis(off, C.level_bits(prob), lam, block); y, k, o, e, res = bt.loop(P, fine, tr, cls)
        if i in (0, rounds - 1): log(f"  round {i}: {code_length(k, o, e, bt.l, prob) / bt.n + 2 * math.log2(bt.N):.0f} bits/token, distortion {(bt.f - y).square().sum().item() / bt.n:.0f}, level-0 tokens {((bt.f - y).square().sum(1) * (bt.l == 0)).sum().item() / (bt.l == 0).sum().item():.0f}", flush=True)
        if i < rounds - 1: new = classes(res, bt.l, fine); e = (new + 2 * bt.l[:, None]).clamp_max(NC - 1); same = (new == cls).all(); prob = fit_tables(k, o, e, bt.l); off = fit_offsets(res, k, o, e, st); cls = new
        else: prob = fit_tables(k, o, e, bt.l)
    return dict(cls=cls, prob=prob, off=off, lam=lam, block=block), C.Trellis(off, C.level_bits(prob), lam, block)


def evaluate(bt, P, fine, q, tr): y, k, o, e, _ = bt.loop(P, fine, tr, q["cls"]); return code_length(k, o, e, bt.l, q["prob"]) / bt.n + 2 * math.log2(bt.N), (bt.f - y).square().sum().item() / bt.n


def assemble(out, U, var, W, wn, l0, mu, prefix, P, col, fine, q, mw, groups=4, share=0.3, noise=0.002, eps=0.02, log=print):
    """Write assets.pt. U [r, N]: rows in the metric space of W (global scale inside W and wn), var: coefficient variance per row.
    noise: added energy of the stored basis relative to the weighted energy; eps: predictor noise relative to a step."""
    r, N = U.shape; s = (12 * noise * 73728 / (r * N * var.to(U.device).clamp_min(1e-6))).sqrt().minimum(3 * U.square().mean(1).sqrt()); u, su = matrix_encode(U, s); step = 1.5 * fine
    p, sp = matrix_encode(P * col, torch.full((r,), step * (eps / P.size(1)) ** 0.5, device=P.device)); w, ws = pack_blocks(W)
    a = dict(l0=l0.cpu().float(), mu=mu.cpu().float(), prefix=prefix.cpu(), fine=float(fine), block=int(q["block"]), lam=float(q["lam"]), groups=int(groups), share=float(share), U=u, W=w, W_scale=ws, wn=wn.cpu().float(), P=p, P_col=(1 / col).cpu().float(), cls=q["cls"].to(torch.uint8).cpu(), prob=q["prob"].float().cpu(), off=q["off"].cpu().half(), mw=mw.cpu().float())
    torch.save(a, out); log(f"assets {os.path.getsize(out) / 2**20:.1f} MiB: basis {su / 2**20:.1f}, predictor {sp / 2**20:.1f}, metric {w.numel() * 2 / 2**20:.1f}", flush=True); return a
