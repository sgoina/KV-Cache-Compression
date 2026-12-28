"""Assemble assets.pt for jcodec.py from a fitted dictionary and dumped coefficients.

matrix_encode stores a matrix as integers with one step per row; blocks of columns are grouped into energy classes so that a static table per class codes them."""
import math
import numpy as np
import torch
import jcodec as J


def symbol_prob(sym, cls, ncls, smooth=0.5):
    h = np.bincount(cls.astype(np.int64) * 32 + sym, minlength=ncls * 32).reshape(ncls, 32).astype(np.float64); tot = h.sum(1, keepdims=True); base = h.sum(0, keepdims=True) / max(1, h.sum()); return torch.from_numpy((h + smooth * base * 32 + 1e-3) / (tot + smooth * 32 + 0.032))


def _classes(q, blk, ncls):
    n, m = q.shape; nb = -(-m // blk); pad = torch.nn.functional.pad(q, (0, nb * blk - m)); cnt = torch.full((nb,), blk, device=q.device); cnt[-1] = m - (nb - 1) * blk
    c = ((((pad.view(n, nb, blk).square().sum(-1) / cnt + 1e-4).log2() + 9) * 1.6).round()).clamp(0, ncls - 1).long(); rms = ((torch.arange(ncls, device=q.device) + 0.5) / 1.6 - 9) / 2; return c, (rms - 1.5).ceil().clamp(0, 14).long()


def matrix_encode(X, step, blk=128, ncls=48, lanes=65536):
    """X [n, m] float (GPU), step [n]. Returns the asset dict and its size in bytes."""
    n, m = X.shape; q = (X / step[:, None]).round(); c, low = _classes(q, blk, ncls); ce = c.repeat_interleave(blk, 1)[:, :m]; lw = low[ce]; h = (q.long() >> lw).clamp(-15, 15); raw = (q.long() - (h << lw)); sel = lw > 0
    s = (h + 15).to(torch.uint8).cpu().numpy().reshape(-1); cls = ce.to(torch.uint8).cpu().numpy().reshape(-1); prob = symbol_prob(s, cls, ncls); f, cum, _ = J.tables(prob.numpy()); st, w = J.rans_encode(s, cls, f, cum, lanes)
    d = dict(shape=[n, m, blk], prob=prob.float(), cls=c.to(torch.uint8).cpu(), low=low.to(torch.uint8).cpu(), raw=torch.from_numpy(J.pack_bits(raw[sel].cpu().numpy(), lw[sel].cpu().numpy())), states=torch.from_numpy(st), words=torch.from_numpy(w.astype(np.int32)).to(torch.uint16), step=step.float().cpu())
    return d, w.nbytes + st.nbytes + c.numel() + 4 * n + prob.numel() * 4 + d["raw"].numel()


def matrix_bits(X, step, blk=128, ncls=48):
    """entropy estimate in bits per entry, and relative squared error per row"""
    n, m = X.shape; q = (X / step[:, None]).round(); c, low = _classes(q, blk, ncls); ce = c.repeat_interleave(blk, 1)[:, :m]; lw = low[ce]; h = (q.long() >> lw).clamp(-15, 15); h_ = torch.bincount((ce * 32 + h + 15).flatten(), minlength=ncls * 32).view(ncls, 32).double(); p = h_ / h_.sum(1, keepdim=True).clamp_min(1)
    bits = -(h_ * p.clamp_min(1e-12).log2()).sum().item() + lw.sum().item(); return bits / (n * m), ((q * step[:, None] - X).square().sum(1) / X.square().sum(1))


def pack_blocks(W):
    """symmetric 128 x 128 blocks -> int16 lower triangles with one scale per block"""
    i = torch.tril_indices(J.DIM, J.DIM, device=W.device); v = W[:, i[0], i[1]]; s = v.abs().amax(1) / 32767; return (v / s[:, None]).round().to(torch.int16).cpu(), s.cpu()


def coef_model(q, ncls=64):
    """q [N, r] closed-loop codes from calibration documents -> class per direction, raw low bits per direction, tables per class"""
    a = q.float(); sig = a.square().mean(0).sqrt() + 1e-3; low = (sig.log2() - 1.5).ceil().clamp(0, 12).long(); h = q >> low; e = h.float().square().mean(0).add(1e-4).sqrt().log2(); lo, hi = e.min(), e.max(); cls = ((e - lo) / (hi - lo + 1e-6) * (ncls - 1)).round().long()
    s = torch.where(h.abs() <= 15, h + 15, torch.full_like(h, 31)); H = torch.bincount((cls[None].expand_as(s) * 32 + s).flatten(), minlength=ncls * 32).view(ncls, 32).double(); H = H + H[:, [30 - i for i in range(31)] + [31]]
    base = H.sum(0, keepdim=True) / H.sum(); prob = (H + 0.5 * base * 32 + 1e-3) / (H.sum(1, keepdim=True) + 16.032); return cls.cpu(), low.cpu(), prob.cpu()


# ------------------------------------------------------------------ predictor and quantiser design (batched closed loop)
def match_batch(x, mw, lens):
    """x [B, T, r] -> two matched earlier tokens per position, same rule as KVCompressor._matches"""
    out = torch.zeros(x.size(0), x.size(1), 2, dtype=torch.long, device=x.device)
    for b in range(x.size(0)):
        T = lens[b]; a = x[b, :T] * mw; a = (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(); S = (a @ a.T).float(); i = torch.arange(T, device=x.device); S.masked_fill_(i[None] >= (i - 2).clamp_min(1)[:, None], -2.0); out[b, :T] = S.topk(2, 1).indices * (i[:, None] >= 4)
    return out


def loop_batch(x, m, P, step, th, rec, plain=None):
    """closed loop over a batch; th/rec [r, 3]. plain=(theta, shift) uses the uniform dead-zone quantiser instead. Returns reconstruction, codes and normalised residuals."""
    B, T, r = x.shape; dev = x.device; y = torch.zeros(B, T + 2, r, device=dev); q = torch.empty(B, T, r, dtype=torch.int16, device=dev); zs = torch.empty(B, T, r, dtype=torch.float16, device=dev); ib = torch.arange(B, device=dev); PT = P.T
    for t in range(T):
        p = torch.cat((y[:, t + 1], y[:, t], y[ib, m[:, t, 0] + 2], y[ib, m[:, t, 1] + 2]), 1) @ PT; z = (x[:, t] - p) / step; a = z.abs()
        if plain: k = (a + 0.5 - plain[0]).floor(); v = k - plain[1] * (k > 0)
        else: k = (a > th[:, 0]).float() + (a > th[:, 1]) + (a > th[:, 2]); k = torch.where(a >= 3.6, (a + 0.4).floor(), k); v = (k + rec[None].expand(B, r, 3).gather(2, (k.clamp(1, 3) - 1).long()[..., None])[..., 0]) * (k > 0)
        s = z.sign(); y[:, t + 2] = p + v * s * step; q[:, t] = (k * s).to(torch.int16); zs[:, t] = z.half()
    return y[:, 2:], q, zs


def design(z, q, cls, low, prob, lam):
    """One entropy-constrained update. z, q [N, r]: normalised residuals and codes. Returns thresholds and centroid offsets per direction [r, 3]."""
    dev = z.device; r = z.size(1); ncls = prob.size(0); c = cls.to(dev); a, k = z.abs().float(), q.abs(); num, cnt = torch.zeros(r, 3, device=dev), torch.zeros(r, 3, device=dev)
    for v in (1, 2, 3): sel = (k == v) if v < 3 else ((k >= 3) & (k < 40)); num[:, v - 1] = ((a - k) * sel).sum(0); cnt[:, v - 1] = sel.sum(0)
    cn = torch.zeros(ncls, 3, device=dev).index_add_(0, c, num); cc = torch.zeros(ncls, 3, device=dev).index_add_(0, c, cnt); off = ((num + 40 * (cn / (cc + 20))[c]) / (cnt + 40)).clamp(-0.4, 0.4)
    bits = -(prob / prob.sum(1, keepdim=True)).log2().float().to(dev)[c]; b = torch.stack([bits[:, 15 + v] for v in range(4)], 1); rec = torch.cat((torch.zeros(r, 1, device=dev), torch.arange(1, 4, device=dev) + off), 1)
    th = torch.stack([(rec[:, v + 1] + rec[:, v]) / 2 + lam * (b[:, v + 1] - b[:, v]) / (2 * (rec[:, v + 1] - rec[:, v])) for v in range(3)], 1); th[:, 0].clamp_(0.5, 2.5); th[:, 1] = torch.maximum(th[:, 1].clamp(1.4, 3.0), th[:, 0]); th[:, 2] = torch.maximum(th[:, 2].clamp(2.4, 3.6), th[:, 1])
    hi = low.to(dev) > 0; th[hi] = torch.tensor([0.55, 1.6, 2.6], device=dev); return th, off


def rate(q, cls, low, prob):
    """ideal code length in bits of codes q [N, r] with the static tables"""
    b = -(prob / prob.sum(1, keepdim=True)).log2().float().to(q.device); lw = low.to(q.device); h = q.long() >> lw; s = torch.where(h.abs() <= 15, h + 15, torch.full_like(h, 31)); return (b[cls.to(q.device)[None].expand_as(s), s].sum() + lw.sum() * len(q) + 64.0 * (s == 31).sum()).item()


def fit_predictor(docs, mw, step, ridge=0.4, theta=0.2, shift=0.05):
    """ridge regression of x[t] on the coded values of t-1, t-2 and two matched tokens. docs: list of centred [T, r] tensors (any device)"""
    r = docs[0].size(1); G = torch.zeros(4 * r, 4 * r, device="cuda"); H = torch.zeros(4 * r, r, device="cuda"); n = 0
    for x in docs:
        x = x.cuda().float(); z = x / step; k = z.sign() * (z.abs() + 0.5 - theta).floor(); y = (k - k.sign() * shift) * step; m = match_batch(x[None], mw, [len(x)])[0]; o = torch.zeros(2, r, device="cuda"); p = torch.cat((o, y)); X = torch.cat((p[1:-1], p[:-2], y[m[:, 0]], y[m[:, 1]]), 1)[4:]
        G.addmm_(X.T, X); H.addmm_(X.T, x[4:]); n += len(X)
    G.diagonal().add_(ridge * n * step ** 2 / 12 + 1e-3 * n); return torch.cholesky_solve(H, torch.linalg.cholesky(G)).T.contiguous()


def fit_quantiser(x, m, P, step, lam=0.12, rounds=5, log=print):
    """x [B, T, r] centred coefficients. Alternates closed loop, tables, thresholds and centroids. Returns model, thresholds, offsets."""
    _, q, z = loop_batch(x, m, P, step, None, None, (0.2, 0.05)); mod = coef_model(q.flatten(0, 1))
    for i in range(rounds): th, off = design(z.flatten(0, 1), q.flatten(0, 1), *mod, lam); y, q, z = loop_batch(x, m, P, step, th, off); mod = coef_model(q.flatten(0, 1))
    n = x.size(0) * x.size(1); log(f"step {step:.3f} lambda {lam}: {rate(q.flatten(0, 1), *mod) / n:.0f} bits/token, distortion {(x - y).square().sum().item() / n:.0f}", flush=True); return mod, th, off


def compress_predictor(P, col, step, eps=0.02):
    """P [r, 4r]; col = rms of each input. Uniform noise per row: total added error variance = eps * step^2 / 12."""
    X = P * col; s = torch.full((P.size(0),), step * (eps / P.size(1)) ** 0.5, device=P.device); d, size = matrix_encode(X, s); return d, (1 / col).cpu(), size


def compress_basis(U, lam, share):
    """U [r, N] orthonormal rows, lam = variance per direction (mean weighted variance per input dimension = 1); share = added noise relative to the total weighted energy, spread evenly over the rows."""
    r, N = U.shape; s = (12 * share * 73728 / (r * N * lam.to(U.device).clamp_min(1e-6))).sqrt().clamp_max(3 / N ** 0.5); return matrix_encode(U, s)


def assemble(out, U, lam, W, wn, l0, mu, prefix, P, col, step, mod, th, off, mw, share=0.002, eps=0.02, log=print):
    """Write assets.pt. U rows are orthonormal in the metric space of W (the global scale k is already inside W and wn)."""
    u, su = compress_basis(U, lam, share); p, pc, sp = compress_predictor(P, col, step, eps); w, ws = pack_blocks(W); cls, low, prob = mod
    a = dict(l0=l0.cpu().float(), mu=mu.cpu().float(), prefix=prefix.cpu(), step=float(step), U=u, W=w, W_scale=ws, wn=wn.cpu().float(), P=p, P_col=pc.float(), cls=cls.to(torch.uint8), low=low.to(torch.uint8), prob=prob.float(), rec=off.cpu().half(), th=th.cpu().half(), mw=mw.cpu().float())
    torch.save(a, out); import os; log(f"assets {os.path.getsize(out) / 2**20:.1f} MiB: basis {su / 2**20:.1f}, predictor {sp / 2**20:.1f}, metric {w.numel() * 2 / 2**20:.1f}", flush=True); return a
