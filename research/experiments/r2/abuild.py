"""Fit and assemble the assets of acodec.py.

Input: basis rows U in the metric space of W, centred coefficients of calibration documents with the step shift of every token (2 level - base).
Order: predictor (ridge regression, first on imitated noise, then on closed-loop values) -> classes, tables and centroids in the closed loop -> storage."""
import math, os
import numpy as np
import torch
import acodec as C
from jbuild import pack_blocks, _classes, symbol_prob

NC = C.NC


def matrix_encode(X, step, blk=128, ncls=48, lanes=65536, rows=256):
    """X [n, m] float (GPU), step [n]. Returns the asset dict and its size in bytes. Works in groups of rows to save GPU memory."""
    n, m = X.shape; S, CE, C_, V, B = [], [], [], [], []
    for a in range(0, n, rows): q = (X[a:a + rows] / step[a:a + rows, None]).round(); c, low = _classes(q, blk, ncls); ce = c.repeat_interleave(blk, 1)[:, :m]; lw = low[ce].int(); q = q.int(); h = (q >> lw).clamp(-15, 15); sel = lw > 0; S.append((h + 15).to(torch.uint8).cpu()); CE.append(ce.to(torch.uint8).cpu()); C_.append(c.to(torch.uint8).cpu()); V.append((q - (h << lw))[sel].cpu()); B.append(lw[sel].to(torch.uint8).cpu())
    s, cls = (torch.cat(v).numpy().reshape(-1) for v in (S, CE)); prob = symbol_prob(s, cls, ncls); f, cum, _ = C.tables(prob.float().double().numpy()); st, w = C.rans_encode([(s, cls)], f, cum, lanes)
    d = dict(shape=[n, m, blk], prob=prob.float(), cls=torch.cat(C_), low=low.to(torch.uint8).cpu(), raw=torch.from_numpy(C.pack_bits(torch.cat(V).numpy(), torch.cat(B).numpy())), states=torch.from_numpy(st), words=torch.from_numpy(w.astype(np.int32)).to(torch.uint16), step=step.float().cpu())
    return d, w.nbytes + st.nbytes + d["cls"].numel() + 4 * n + prob.numel() * 4 + d["raw"].numel()


def unit(x, mw): a = x * mw; return (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half()


class Batch:
    """the last S * 1024 tokens of every document, coded side by side like the segments of one long document (matches stay inside a document)
    docs: list of (centred coefficients [T, r], levels [T], base, mode)"""
    def __init__(self, docs, mw, N=C.STEPS):
        xs, sh, ms, md, lv, at = [], [], [], [], [], 0
        for x, lev, base, mode in docs:
            S = len(x) // N
            if S < 1: continue
            x = x[-S * N:].cuda().float(); m = C.match(unit(x, mw), S, N); ms.append(torch.where(m < 0, m, m + at)); xs.append(x); lev = lev[-S * N:].cuda().long(); lv.append(lev); sh.append(2 * lev - base); md.append(torch.full((S * N,), mode, device="cuda")); at += S * N
        self.x, self.shift, self.m, self.mode, self.lev, self.n, self.N = torch.cat(xs), torch.cat(sh), torch.cat(ms), torch.cat(md), torch.cat(lv), at, N

    def loop(self, P, fine, tr, cls):
        y, k, o = C.closed_loop(P, fine, tr, self.m, self.N, cls, self.shift, x=self.x); e = (cls + self.shift[:, None]).clamp(0, NC - 1).to(torch.uint8); return y, k, o, e


def normal(x, y, m, N, G, H, rows=None):
    """accumulates the normal equations of x[t] ~ P [y[t-1], y[t-2], y[m0], y[m1]]"""
    t = torch.arange(len(x), device="cuda"); t = t[(t % N >= 4) & (m[:, 0] >= 0)]; t = t if rows is None else t[rows[t]]
    for s in t.split(4096): X = torch.cat((y[s - 1], y[s - 2], y[m[s, 0]], y[m[s, 1]]), 1); G.addmm_(X.T, X); H.addmm_(X.T, x[s])
    return len(t)


def solve(G, H, n, ridge): G = G.clone(); G.diagonal().add_(ridge * n + 1e-3 * n); return torch.cholesky_solve(H, torch.linalg.cholesky(G)).T.contiguous()


def fit_predictor(batches, fine, ridge=0.4, theta=0.2, shrink=0.05, tr=None, cls=None, P=None):
    """without P: coding noise imitated by a dead-zone quantiser; with P: values from the closed loop"""
    r = batches[0].x.size(1); G = torch.zeros(4 * r, 4 * r, device="cuda"); H = torch.zeros(4 * r, r, device="cuda"); n = 0; noise = 0
    for b in batches:
        s = 1.5 * C.token_step(fine, b.shift)[:, None]; noise += s.square().mean().item() / 12 / len(batches)
        if P is None: y = torch.empty_like(b.x); [y[a:a + 8192].copy_(((z := b.x[a:a + 8192] / s[a:a + 8192]).sign() * ((q := (z.abs() + 0.5 - theta).floor()) - (q > 0) * shrink)) * s[a:a + 8192]) for a in range(0, b.n, 8192)]
        else: y = b.loop(P, fine, tr, cls)[0]
        n += normal(b.x, y, b.m, b.N, G, H); del y
    return solve(G, H, n, ridge * min(noise, (1.5 * fine) ** 2 / 3))


def laplace_tables():
    """prior: symbol probabilities of a Laplacian source in each class, [NC, 32]"""
    e = torch.arange(NC, dtype=torch.float64); sk = torch.exp2((e - 14) / 4 - 1); low = torch.from_numpy(C.LOWS).double(); b = sk / 2 ** 0.5; h = torch.arange(-15, 17, dtype=torch.float64)[None]; w = torch.exp2(low)[:, None]; lo = torch.where(low[:, None] > 0, h * w - 0.5, h - 0.5); hi = lo + w; F = lambda t: torch.where(t < 0, 0.5 * torch.exp(t / b[:, None]), 1 - 0.5 * torch.exp(-t / b[:, None])); p = (F(hi) - F(lo)).clamp_min(1e-7); p[:, 31] = 1e-6; return p / p.sum(1, keepdim=True)


def symbols(k, e): low = torch.from_numpy(C.LOWS).to(k.device)[e.long()]; h = k.int() >> low; return torch.where(h.abs() <= 15, h + 15, 31), low


def fit_tables(parts, levels):
    """parts: list of (k, o, e); levels: list of (level symbols, mode) -> [2 NC + 2, 32]"""
    H = torch.zeros(NC * 64, device="cuda", dtype=torch.float64); z = torch.from_numpy(C.LOWS == 0).cuda()
    for k, o, e in parts:
        for a in range(0, len(k), 4096): ea = e[a:a + 4096].long(); s, _ = symbols(k[a:a + 4096], ea); H += torch.bincount(((ea * 2 + o[a:a + 4096].long()) * 32 + s).flatten(), minlength=NC * 64)
    H = H.view(NC, 2, 32); M = H.clone(); M[z] = torch.cat((H[z][:, :, :31].flip(2), H[z][:, :, 31:]), 2); M[~z] = torch.cat((H[~z][:, :, :30].flip(2), H[~z][:, :, 30:]), 2); H = H + M; H = H + 24 * laplace_tables().cuda()[:, None]; L = torch.full((2, 32), 1e-3, device="cuda", dtype=torch.float64); L[:, :C.LMAX - C.LMIN + 1] = 1
    for s, mode in levels:
        for i in (0, 1): L[i] += torch.bincount(s[mode == i].long(), minlength=32)
    return torch.cat((H.view(NC * 2, 32) / H.sum(2).view(-1, 1), L / L.sum(1, keepdim=True)))


def code_length(k, o, e, prob):
    b = -prob.log2().float(); t = 0.0
    for a in range(0, len(k), 4096): ea = e[a:a + 4096].long(); s, low = symbols(k[a:a + 4096], ea); t += (b[ea * 2 + o[a:a + 4096].long(), s].double().sum() + low.double().sum() + 32.0 * (s == 31).sum()).item()
    return t


def token_bits(k, o, e, prob, delta=0):
    """code length per token if its class table is moved by delta (quarter octaves)"""
    b = -prob.log2().float(); out = []
    for a in range(0, len(k), 4096): ea = (e[a:a + 4096].long() + delta).clamp(0, NC - 1); s, low = symbols(k[a:a + 4096], ea); out.append(b[ea * 2 + o[a:a + 4096].long(), s].sum(1) + low.float().sum(1) + 32.0 * (s == 31).sum(1))
    return torch.cat(out)


def classes(res, shift, fine, near=2):
    """class of a direction at shift 0, from tokens whose step is close to the median step"""
    mid = shift.float().median(); sel = (shift - mid).abs() <= near; st = C.token_step(fine, shift[sel])[:, None]; v = (res[sel] / st).square().mean(0).sqrt().clamp_min(1e-6); return ((4 * v.log2() + 14).round() - mid).round().clamp(-24, NC - 1).long()


def fit_quantiser(batches, P, fine, lam=0.25, block=64, rounds=4, start=None, log=print):
    """alternates the closed loop with classes, tables and centroids -> dict(cls, prob, off) and the trellis"""
    if start is None: prob = torch.cat((laplace_tables().repeat_interleave(2, 0), torch.full((2, 32), 1 / 32).double())).cuda(); off = torch.zeros(NC, 2, 3, device="cuda"); cls = classes(batches[0].x * 0.7, batches[0].shift, fine)
    else: prob, off, cls = start["prob"].cuda(), start["off"].cuda(), start["cls"].cuda()
    for i in range(rounds):
        tr = C.Trellis(off, C.level_bits(prob), lam, block); parts, bits, dist, wdist, n, vs = [], 0.0, 0.0, 0.0, 0, []; num, cnt = torch.zeros(NC * 6, device="cuda"), torch.zeros(NC * 6, device="cuda")
        for b in batches:
            y, k, o, e = b.loop(P, fine, tr, cls); bits += code_length(k, o, e, prob); st = C.token_step(fine, b.shift)[:, None]; d = (b.x - y).square().sum(1); dist += d.sum().item(); wdist += (d / st[:, 0].square()).sum().item(); n += b.n; parts.append((k, o, e)); q = torch.empty_like(b.x)
            for a in range(0, b.n, 8192):
                sl = slice(a, a + 8192); kk, oo, ee = k[sl].float(), o[sl], e[sl].long(); q[sl] = (b.x[sl] - y[sl]) + tr.value(kk, oo, ee) * st[sl]; aa = kk.abs(); dd = q[sl] / st[sl] * kk.sign() - (2 * aa - oo.float() * (aa > 0)); sel = (aa > 0) & (aa < 60); ix = ((ee * 2 + oo.long()) * 3 + aa.clamp(1, 3).long() - 1)[sel]; num.index_add_(0, ix, dd[sel]); cnt.index_add_(0, ix, torch.ones(ix.numel(), device="cuda"))
            vs.append(classes(q, b.shift, fine).float()); del y, q
        log(f"  round {i}: {bits / n:.0f} bits/token (coefficients), distortion {dist / n:.0f}, in own steps {wdist / n:.0f}", flush=True); prob = fit_tables(parts, [(b.lev - C.LMIN, b.mode) for b in batches])
        if i < rounds - 1: off = (num / (cnt + 60)).view(NC, 2, 3).clamp(-0.9, 0.9); cls = torch.stack(vs).mean(0).round().long()
        del parts
    return dict(cls=cls, prob=prob, off=off, lam=lam, block=block), C.Trellis(off, C.level_bits(prob), lam, block)


def assemble(out, U, var, W, wn, l0, mu, prefix, P, col, fine, q, mw, cfg, noise=0.002, eps=0.02, log=print):
    """Write assets.pt. U [r, N]: rows in the metric space of W (global scale inside W and wn), var: coefficient variance per row (importance of its accuracy).
    noise: added energy of the stored basis relative to the weighted energy; eps: predictor noise relative to a step."""
    r, N = U.shape; s = (12 * noise * 73728 / (r * N * var.to(U.device).clamp_min(1e-6))).sqrt().minimum(3 * U.square().mean(1).sqrt()); u, su = matrix_encode(U, s); step = 1.5 * fine
    p, sp = matrix_encode(P * col, torch.full((r,), step * (eps / P.size(1)) ** 0.5, device=P.device)); w, ws = pack_blocks(W); cls = q["cls"]
    a = dict(cfg=dict(cfg), l0=l0.cpu().float(), mu=mu.cpu().float(), prefix=prefix.cpu(), fine=float(fine), block=int(q["block"]), lam=float(q["lam"]), U=u, W=w, W_scale=ws, wn=wn.cpu().float(), P=p, P_col=(1 / col).cpu().float(), cls=cls.to(torch.int16).cpu(), prob=q["prob"].float().cpu(), off=q["off"].cpu().half(), mw=mw.cpu().float())
    torch.save(a, out); log(f"assets {os.path.getsize(out) / 2**20:.1f} MiB: basis {su / 2**20:.1f}, predictor {sp / 2**20:.1f}, metric {w.numel() * 2 / 2**20:.1f}", flush=True); return a
