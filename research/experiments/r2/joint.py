"""Joint all-layer transform codec (simulation) with key log-norms inside the transform.

Row of one token: x = [K direction * mean norm, V] for 36 layers (73728) followed by 288 key log2-norm deviations.
Stage 1: per 6-layer group PCA in the metric space (12288 + 48 -> r1). Stage 2: PCA of the 6*r1 joint coefficients -> r.
Analysis A = U^T W, synthesis D = U^T W^-1 with W = metric^p, so uniform quantisation of c = A x is the MSE-optimal choice."""
import math, time
from pathlib import Path
import torch
import torch.nn.functional as F
import fit, sim

GX, GN = 12288, 48


class Stats:
    """Fixed statistics: mean key log2-norm per head, mean row."""
    def __init__(self, files):
        ln, mu, n = 0, 0, 0
        for f in files[::6]:
            x = torch.load(f)["x"].cuda().float(); r = x[:, :, 0].square().mean(-1).sqrt()
            ln = ln + r.log2().sum(0); n += len(x)
        self.l0 = ln / n; self.nb = self.l0.exp2(); n = 0
        for f in files[::6]:
            x = torch.load(f)["x"].cuda().float(); y, _ = self.split(x); mu = mu + y.sum(0); n += len(x)
        self.mu = mu / n

    def split(self, x, layers=slice(None)):
        """x [n, G, 2, 8, 128] raw -> (rows with unit-direction keys scaled to the mean norm, log-norm deviation [n, G, 8])"""
        r = x[:, :, 0].square().mean(-1).clamp_min(1e-8).sqrt()
        y = x.clone(); y[:, :, 0] = x[:, :, 0] / r[..., None] * self.nb[layers][..., None]
        return y, r.log2() - self.l0[layers]

    def rows(self, x, g=None):
        ls = slice(None) if g is None else slice(6 * g, 6 * g + 6)
        y, l = self.split(x, ls)
        return torch.cat(((y - self.mu[ls]).flatten(1), l.flatten(1)), 1)


def covariances(files, st, groups):
    C = {g: torch.zeros(GX + GN, GX + GN, device="cuda") for g in groups}; dm = {g: [] for g in groups}; n = 0
    for f in files:
        x = torch.load(f)["x"]
        for g in groups:
            y = st.rows(x[:, 6 * g:6 * g + 6].cuda().float(), g); m = y.mean(0); dm[g].append(m); y -= m; C[g].addmm_(y.mT, y)
        n += len(x)
    for g in groups:
        e = torch.stack(dm[g]); C[g].addmm_(e.mT, e, alpha=20.0); C[g] /= n
    return C


class Metric:
    def __init__(self, M, radial, power=0.5, lam=0.05, norm_floor=0.0):
        """M [36, 2, 8, 128, 128]; radial [36, 8] = E[(dL/dlog2 norm)^2] in the same units."""
        W, Wi = fit.sqrt_blocks(M.reshape(-1, 128, 128), lam, power)
        self.W, self.Wi = W.view(36, 2, 8, 128, 128), Wi.view(36, 2, 8, 128, 128); self.wn = radial.clamp_min(radial.mean() * 0.02).pow(power)

    def scaled(self, k): self.W, self.Wi, self.wn = self.W * k, self.Wi / k, self.wn * k; return self

    def left(self, X, g, inv=False):
        """blockdiag(W_g, wn_g) @ X for X [12336, m]"""
        B = (self.Wi if inv else self.W)[6 * g:6 * g + 6].reshape(96, 128, 128); w = self.wn[6 * g:6 * g + 6].reshape(-1, 1); w = 1 / w if inv else w
        return torch.cat((torch.bmm(B, X[:GX].reshape(96, 128, -1)).reshape(GX, -1), X[GX:] * w), 0)


def weighted(C, metric, g, step=16):
    """W C W in place (block rows, then block columns)."""
    B = metric.W[6 * g:6 * g + 6].reshape(96, 128, 128); w = metric.wn[6 * g:6 * g + 6].reshape(-1)
    for s in range(0, 96, step): a, b = s * 128, (s + step) * 128; C[a:b] = torch.bmm(B[s:s + step], C[a:b].view(step, 128, -1)).view(step * 128, -1)
    C[GX:] *= w[:, None]
    for s in range(0, 96, step): a, b = s * 128, (s + step) * 128; C[:, a:b] = torch.bmm(B[s:s + step], C[:, a:b].mT.reshape(step, 128, -1)).view(step * 128, -1).mT
    C[:, GX:] *= w; return C


def stage1(C, metric, g, r1):
    S = weighted(C, metric, g); total = S.diagonal().sum().item()
    e, U = fit.top_eig(S, r1); del S
    return metric.left(U, g).mT.contiguous(), metric.left(U, g, inv=True).mT.contiguous(), e.sum().item(), total


def joint_fit(files, st, metric, covs, r1=1536, r=2816, log=print):
    A1, D1, ex, tot = [], [], 0, 0
    for g in range(6):
        a, d, e, t = stage1(covs[g].cuda(), metric, g, r1); A1.append(a.half() if a.abs().max() < 6e4 else a); D1.append(d); ex += e; tot += t
    n = 6 * r1; C = torch.zeros(n, n, device="cuda"); dm, cnt = [], 0
    for f in files:
        x = torch.load(f)["x"]; z = torch.cat([st.rows(x[:, 6 * g:6 * g + 6].cuda().float(), g) @ A1[g].float().mT for g in range(6)], 1)
        m = z.mean(0); dm.append(m); z -= m; C.addmm_(z.mT, z); cnt += len(z)
    e = torch.stack(dm); C.addmm_(e.mT, e, alpha=20.0); C /= cnt
    lam, U = torch.linalg.eigh(C); lam = lam.flip(0)[:r]; U = U.flip(1)[:, :r]
    k = (73728 / tot) ** 0.5   # average weighted variance per dimension = 1
    A = [(U[g * r1:(g + 1) * r1].mT @ A1[g].float() * k) for g in range(6)]; D = [(U[g * r1:(g + 1) * r1].mT @ D1[g].float() / k) for g in range(6)]
    log(f"stage1 explained {ex / tot:.4f}; joint r={r} explained {lam.sum().item() / tot:.4f}; variance above 1: {(lam * k * k > 1).sum().item()}")
    return dict(A=[a.half() for a in A], D=[d.half() for d in D], lam=(lam * k * k).cpu(), k=k)


class JointSim:
    def __init__(self, E, st, dic, delta=1.0, theta=0.2, shift=0.05, ncls=32, rank=None, chunk=1024, vgain=0.0):
        self.__dict__.update(E=E, st=st, dic=dic, delta=delta, theta=theta, shift=shift, ncls=ncls, rank=rank, chunk=chunk, vgain=vgain)

    def raw_rows(self, kv, s, e, g):
        pos = torch.arange(s, e, device="cuda")
        return torch.stack([torch.stack((sim.rot(self.E, kv[l][0][0, :, s:e], pos, True), kv[l][1][0, :, s:e].float())) for l in range(6 * g, 6 * g + 6)]).permute(3, 0, 1, 2, 4)

    @torch.inference_mode()
    def analyse(self, kv):
        L = kv[0][0].size(2); r = self.rank or self.dic["A"][0].size(0); out = []
        for s in range(sim.SINK, L, self.chunk):
            e = min(L, s + self.chunk); c = 0
            for g in range(6): c = c + self.st.rows(self.raw_rows(kv, s, e, g), g) @ self.dic["A"][g][:r].float().mT
            out.append(c)
        return torch.cat(out)

    @torch.inference_mode()
    def quantise(self, c):
        cm = c.mean(0); ms = self.delta * 0.25; code = (cm / ms).round(); cm = code * ms
        z = (c - cm) / self.delta; q = z.sign() * (z.abs() + 0.5 - self.theta).floor()
        self.q = q; self.parts = dict(coef=sim.coef_bits(q, self.ncls, "energy"), mean=(code.abs() + 1).log2().mul(2).add(1).sum().item(), other=2048 * 8.0); self.nz = (q != 0).float().mean().item()
        return (q - q.sign() * self.shift) * self.delta + cm

    @torch.inference_mode()
    def synthesise(self, kv, rec):
        L = kv[0][0].size(2); r = rec.size(1); out = [(k.clone(), v.clone()) for k, v in kv]
        for s in range(sim.SINK, L, self.chunk):
            e = min(L, s + self.chunk); pos = torch.arange(s, e, device="cuda")
            for g in range(6):
                y = rec[s - sim.SINK:e - sim.SINK] @ self.dic["D"][g][:r].float(); ls = slice(6 * g, 6 * g + 6)
                x = y[:, :GX].view(e - s, 6, 2, 8, 128) + self.st.mu[ls]; norm = (y[:, GX:].view(e - s, 6, 8) + self.st.l0[ls]).exp2()
                k = x[:, :, 0]; k = k / k.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt() * norm[..., None]
                for j in range(6):
                    out[6 * g + j][0][0, :, s:e] = sim.rot(self.E, k[:, j].transpose(0, 1), pos).to(kv[0][0].dtype); out[6 * g + j][1][0, :, s:e] = x[:, j, 1].transpose(0, 1).to(kv[0][0].dtype)
        return out

    def __call__(self, kv):
        hat = self.synthesise(kv, self.quantise(self.analyse(kv))); return hat, sum(self.parts.values()) / 8

    def fit_delta(self, kv, ratio):
        c = self.analyse(kv); raw = 147456 * 8 * kv[0][0].size(2); lo, hi = 0.05, 200.0
        for _ in range(12):
            self.delta = (lo * hi) ** 0.5; self.quantise(c)
            if raw / sum(self.parts.values()) < ratio: lo = self.delta
            else: hi = self.delta
        return self.delta


class AdaptiveSim(JointSim):
    """JointSim with a per-token step multiplier `scale` [T] (T = document tokens after the 3 constant ones), signalled with 1/8-octave indices."""
    scale = None

    def set_scale(self, s): self.scale = None if s is None else ((s.log2() * 4).round() / 4).exp2().cuda()

    @torch.inference_mode()
    def quantise(self, c):
        if self.scale is None: return super().quantise(c)
        s = self.scale[:, None]; w = 1 / s.square(); cm = (c * w).sum(0) / w.sum(); ms = self.delta * 0.25; code = (cm / ms).round(); cm = code * ms
        z = (c - cm) / (self.delta * s); q = z.sign() * (z.abs() + 0.5 - self.theta).floor(); self.q = q; lv = (self.scale.log2() * 4).round().long(); h = torch.bincount(lv - lv.min()).double(); h = h[h > 0]
        side = -(h * (h / h.sum()).log2()).sum().item() + 8 * len(h)
        self.parts = dict(coef=adaptive_bits(q, self.scale, self.ncls), mean=(code.abs() + 1).log2().mul(2).add(1).sum().item(), side=side, other=2048 * 8.0); self.nz = (q != 0).float().mean().item()
        return (q - q.sign() * self.shift) * (self.delta * s) + cm


def adaptive_bits(q, scale, ncls=32, nen=8, near=24):
    """Conditional entropy with contexts (direction class) x (running energy of the token relative to the expectation at its step size).

    The expected magnitude of direction j at multiplier s is modelled from the per-direction spread: E|q| depends on sigma_j / s."""
    T, r = q.shape; mag = q.abs().clamp_max(15).float(); sig = (q * scale[:, None]).square().mean(0).sqrt() + 1e-4      # spread in units of delta
    x = (sig[None] / scale[:, None]).log2()                                                                   # local expected log2 magnitude
    order = torch.argsort(-sig, stable=True); m = mag[:, order]; x = x[:, order]; ex = expected_mag(x)
    run = F.pad(m.cumsum(1), (1, 0))[:, :-1]; exp = F.pad(ex.cumsum(1), (1, 0))[:, :-1]
    nr = run - F.pad(run, (near, 0))[:, :r]; nx = exp - F.pad(exp, (near, 0))[:, :r]; ratio = ((nr + 0.35 * run + 1.0) / (nx + 0.35 * exp + 1.0)).log2()
    en = (ratio * 2.2 + nen / 2).floor().clamp(0, nen - 1); cl = ((x + 7) * 3).floor().clamp(0, ncls - 1)
    return sim.hist_bits(q[:, order], cl * nen + en, ncls * nen, lim=24)


def expected_mag(x):
    """Mean |q| of a dead-zone quantised Laplacian with log2(sigma / step) = x."""
    a = 2 ** 0.5 * torch.exp2(-x); t = torch.exp(-0.7 * a); return t / (1 - torch.exp(-a)).clamp_min(1e-6)
