"""Fit and assemble the assets of tcodec.py from a dictionary and dumped coefficients.

Order: predictor (ridge regression on noisy values) -> tables, centroid offsets and the trellis price in a batched closed loop -> storage."""
import os
import numpy as np
import torch
import tcodec as T
from jbuild import fit_predictor, pack_blocks, _classes, symbol_prob

NC = 64                 # variance classes; the last 16 are for directions that keep raw low bits


def matrix_encode(X, step, blk=128, ncls=48, lanes=65536):
    """X [n, m] float (GPU), step [n]. Returns the asset dict and its size in bytes."""
    n, m = X.shape; q = (X / step[:, None]).round(); c, low = _classes(q, blk, ncls); ce = c.repeat_interleave(blk, 1)[:, :m]; lw = low[ce]; h = (q.long() >> lw).clamp(-15, 15); raw = (q.long() - (h << lw)); sel = lw > 0
    s = (h + 15).to(torch.uint8).cpu().numpy().reshape(-1); cls = ce.to(torch.uint8).cpu().numpy().reshape(-1); prob = symbol_prob(s, cls, ncls); f, cum, _ = T.tables(prob.float().double().numpy()); st, w = T.rans_encode([(s, cls)], f, cum, lanes)
    d = dict(shape=[n, m, blk], prob=prob.float(), cls=c.to(torch.uint8).cpu(), low=low.to(torch.uint8).cpu(), raw=torch.from_numpy(T.pack_bits(raw[sel].cpu().numpy(), lw[sel].cpu().numpy())), states=torch.from_numpy(st), words=torch.from_numpy(w.astype(np.int32)).to(torch.uint16), step=step.float().cpu())
    return d, w.nbytes + st.nbytes + c.numel() + 4 * n + prob.numel() * 4 + d["raw"].numel()


def batch_match(x, mw):
    """x [B, N, r]: matched tokens inside each document, as indices into the flattened batch"""
    B, N, r = x.shape; out = []
    for b in range(B): a = x[b] * mw; m = T.match((a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), 1, N); out.append(torch.where(m < 0, m, m + b * N))
    return torch.cat(out)


def loop(x, m, P, fine, tr):
    """closed loop over a batch of equally long documents -> reconstruction, levels, quantiser index, normalised residual (all [B * N, r])"""
    B, N, r = x.shape; f = x.reshape(B * N, r); y, k, o = T.closed_loop(P, fine, tr, m, N, x=f); z = (f - y) / fine + tr.value(k.float(), o); return y, k, o, z


def model(k, o):
    """levels and quantiser index -> (class, raw low bits) per direction and symbol tables [2 NC, 32]"""
    a = k.float(); sig = a.square().mean(0).sqrt() + 1e-3; low = (sig.log2() - 1.5).ceil().clamp(0, 12).long(); h = k.long() >> low; e = (h + 0.5 * (low > 0)).square().mean(0).add(1e-4).sqrt().log2(); cls = torch.zeros_like(low)
    for sel, a0, n in ((low == 0, 0, NC - 16), (low > 0, NC - 16, 16)):
        if sel.any(): v = e[sel]; cls[sel] = a0 + ((v - v.min()) / (v.max() - v.min() + 1e-6) * (n - 1)).round().long()
    s = torch.where(h.abs() <= 15, h + 15, torch.full_like(h, 31)); H = torch.zeros(NC * 64, device=k.device, dtype=torch.float64); c = cls[None] * 2 + o.long()
    for a, b in zip(c.split(8192), s.split(8192)): H += torch.bincount((a * 32 + b).flatten(), minlength=NC * 64)
    H = H.view(NC * 2, 32); m0 = H.clone(); m0[:, :31] = H[:, :31].flip(1); m1 = H.clone(); m1[:, :30] = H[:, :30].flip(1); H[:NC * 2 - 32] += m0[:NC * 2 - 32]; H[NC * 2 - 32:] += m1[NC * 2 - 32:]          # symmetric in k: h <-> -h, or h <-> -1 - h with raw bits
    base = H.sum(0, keepdim=True) / H.sum(); return cls, low, (H + 16 * base + 1e-3) / (H.sum(1, keepdim=True) + 16.032)


def offsets(z, k, o, cls):
    """centroid minus nominal value for |k| = 1, 2, 3+ per direction and quantiser, shrunk to the class mean"""
    r = z.size(1); a = k.abs(); d = z * k.sign() - (2 * a - o.float() * (a > 0)); num, cnt = torch.zeros(2, r, 2, 3, device=z.device).unbind(0)
    for q in (0, 1):
        for v in (1, 2, 3): sel = (o == q) & ((a == v) if v < 3 else ((a >= 3) & (a < 60))); num[:, q, v - 1] = (d * sel).sum(0); cnt[:, q, v - 1] = sel.sum(0)
    cn, cc = (torch.zeros(NC, 2, 3, device=z.device).index_add_(0, cls, t) for t in (num, cnt)); return ((num + 60 * (cn / (cc + 30))[cls]) / (cnt + 60)).clamp(-0.9, 0.9)


def code_length(k, o, mod):
    cls, low, prob = mod; b = -(prob / prob.sum(1, keepdim=True)).log2().float(); h = k.long() >> low; s = torch.where(h.abs() <= 15, h + 15, torch.full_like(h, 31)); return (b[cls[None] * 2 + o.long(), s].double().sum() + low.sum() * len(k) + 32.0 * (s == 31).sum()).item()


def fit_quantiser(x, m, P, fine, lam=0.25, block=32, rounds=5, start=None, log=print):
    """x [B, N, r] centred coefficients on the GPU. Alternates the closed loop with tables and centroids."""
    r = x.size(2); dev = x.device
    if start is None:
        sig = x.reshape(-1, r).square().mean(0).sqrt() * 0.7 + 0.2; lv = torch.arange(16, device=dev).float(); pr = torch.exp(-(2 ** 0.5) * 2 * fine / sig[:, None] * lv); pr = pr / pr.sum(1, keepdim=True); bits = (-(pr + 1e-6).log2() + (lv > 0))[:, None].repeat(1, 2, 1) * (sig < 8 * fine)[:, None, None]; tr = T.Trellis(torch.zeros(r, 2, 3, device=dev), bits, lam, block)
    else: tr = start
    for i in range(rounds):
        y, k, o, z = loop(x, m, P, fine, tr); mod = model(k, o); off = offsets(z, k, o, mod[0]); n = len(k)
        if i in (0, rounds - 1): log(f"  round {i}: {code_length(k, o, mod) / n:.0f} bits/token, distortion {(x.reshape(-1, r) - y).square().sum().item() / n:.0f}", flush=True)
        tr = T.Trellis(off, T.level_bits(mod[2], mod[0], mod[1]), lam, block)
    return mod, off, tr


def test_loop(x, m, P, fine, tr, mod):
    y, k, o, _ = loop(x, m, P, fine, tr); n = len(k); return code_length(k, o, mod) / n, (x.reshape(n, -1) - y).square().sum().item() / n


def assemble(out, U, lam_u, W, wn, l0, mu, prefix, P, col, fine, mod, off, mw, lam=0.25, block=32, share=0.002, eps=0.02, log=print):
    """Write assets.pt. U: orthonormal rows in the metric space of W (global scale already inside W and wn). share: basis noise relative to the weighted energy; eps: predictor noise relative to a step."""
    r, N = U.shape; s = (12 * share * 73728 / (r * N * lam_u.to(U.device).clamp_min(1e-6))).sqrt().clamp_max(3 / N ** 0.5); u, su = matrix_encode(U, s); step = 1.5 * fine
    p, sp = matrix_encode(P * col, torch.full((r,), step * (eps / P.size(1)) ** 0.5, device=P.device)); w, ws = pack_blocks(W); cls, low, prob = mod
    a = dict(l0=l0.cpu().float(), mu=mu.cpu().float(), prefix=prefix.cpu(), fine=float(fine), block=int(block), lam=float(lam), U=u, W=w, W_scale=ws, wn=wn.cpu().float(), P=p, P_col=(1 / col).cpu().float(), cls=cls.to(torch.uint8).cpu(), low=low.to(torch.uint8).cpu(), prob=prob.float().cpu(), off=off.cpu().half(), mw=mw.cpu().float())
    torch.save(a, out); log(f"assets {os.path.getsize(out) / 2**20:.1f} MiB: basis {su / 2**20:.1f}, predictor {sp / 2**20:.1f}, metric {w.numel() * 2 / 2**20:.1f}", flush=True); return a
