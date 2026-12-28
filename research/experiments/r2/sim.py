"""Fast GPU simulation of the R2 codec: metric-space transform coding with an entropy estimate instead of real rANS bytes.

groups: list of dict(layers=[...], A=[r, n] analysis, D=[r, n] synthesis) on the GPU, rows laid out [layer, K/V, head, 128].
Fixed statistics: mu [36, 2, 8, 128]. The first 3 positions (constant chat-template tokens) are restored from assets and cost nothing."""
import math
import torch
import torch.nn.functional as F

SINK = 3


def rot(E, k, pos, inverse=False):
    p = pos.float()[:, None] * E.freq; e = torch.cat((p, p), -1); c, s = e.cos(), e.sin()
    if inverse: s = -s
    k = k.float()
    return k * c + torch.cat((-k[..., 64:], k[..., :64]), -1) * s


def hist_bits(q, ctx, nctx, table_cost=12.0, lim=20):
    """Empirical conditional entropy (bits) of integer symbols q given context ids, plus a table cost per used cell."""
    s = q.clamp(-lim, lim).long().add_(lim)
    n = 2 * lim + 1
    h = torch.bincount((ctx.long() * n + s).flatten(), minlength=nctx * n).view(nctx, n).double()
    tot = h.sum(1, keepdim=True)
    bits = -(h * (h / tot.clamp_min(1)).clamp_min(1e-12).log2()).sum()
    esc = (q.abs() > lim).sum() * 12
    return (bits + esc + table_cost * (h > 0).sum()).item()


def classes(q, n):
    """Equal-count classes of directions (rows of q [T, r]) by mean magnitude."""
    rate = q.abs().float().mean(0); order = torch.argsort(-rate, stable=True)
    rank = torch.empty_like(order); rank[order] = torch.arange(order.numel(), device=q.device)
    return (rank * n // order.numel())


def coef_bits(q, ncls=32, mode="energy", nen=8):
    """q [T, r] int. mode 'class': one table per direction class; 'energy': also the running energy of the same token."""
    T, r = q.shape; cls = classes(q, ncls)
    if mode == "class": return hist_bits(q, cls[None].expand(T, r), ncls)
    mag = q.abs().clamp_max(4).float(); expect = mag.mean(0) + 1e-3
    order = torch.argsort(-expect, stable=True); m = mag[:, order]; ex = expect[order]
    run = F.pad(m.cumsum(1), (1, 0))[:, :-1]; exp = F.pad(ex.cumsum(0), (1, 0))[:-1]
    # recent window of 24 directions plus the long-run ratio
    w = 24; near = run - F.pad(run, (w, 0))[:, :r]; nearx = exp - F.pad(exp, (w, 0))[:r]
    ratio = ((near + 0.35 * run + 2 * 0.5) / (nearx + 0.35 * exp + 2 * 0.5)).log2()
    en = (ratio * 2.2 + nen / 2).floor().clamp(0, nen - 1)
    return hist_bits(q[:, order], cls[order][None] * nen + en, ncls * nen)


def norm_codes(k, step):
    """Per-token key log-norm codes [T, dims] and decoded norms. k [T, G, 8, 128]"""
    ln = k.square().mean(-1).clamp_min(1e-8).sqrt().log2(); c = ln.mean(0)
    q = ((ln - c) / step).round()
    return q, (q * step + c).exp2()


def norm_bits(q):
    """Cross-dimension linear prediction (as in N2), then one adaptive table per dimension."""
    x = q.flatten(1).double(); order = torch.argsort(x.var(0), descending=True); x = x[:, order]; d = x.size(1)
    G = x.T @ x; G += torch.eye(d, device=x.device, dtype=x.dtype) * G.diagonal().mean() * 1e-6
    res = x.clone()
    for j in range(1, d): res[:, j] -= (x[:, :j] @ torch.linalg.solve(G[:j, :j], G[:j, j])).round()
    cls = classes(res, 12)
    return hist_bits(res, cls[None].expand(res.shape), 12) + d * (d - 1) / 2 * 8


class Sim:
    def __init__(self, E, groups, mu, delta, theta=0.15, shift=0.0, norm_step=1 / 32, mode="energy", ncls=32, gain=0.0, per_dir=None, mean_step=0.25):
        self.__dict__.update(E=E, groups=groups, mu=mu.cuda().float(), delta=delta, theta=theta, shift=shift, norm_step=norm_step, mode=mode, ncls=ncls, gain=gain, per_dir=per_dir, mean_step=mean_step)

    @torch.inference_mode()
    def __call__(self, kv):
        E = self.E; L = kv[0][0].size(2); T = L - SINK; pos = torch.arange(SINK, L, device="cuda"); out = [None] * 36
        self.parts = dict(coef=0.0, norm=0.0, mean=0.0, other=2048 * 8.0); self.nz = []
        for g in self.groups:
            ls = g["layers"]; G = len(ls)
            K = torch.stack([rot(E, kv[l][0][0, :, SINK:], pos, True) for l in ls], 1)     # [8, G, T, 128]
            K = K.permute(2, 1, 0, 3)
            V = torch.stack([kv[l][1][0, :, SINK:].float() for l in ls], 1).permute(2, 1, 0, 3)
            nq, nh = norm_codes(K, self.norm_step); self.parts["norm"] += norm_bits(nq)
            mu = self.mu[ls]; ref = mu.new_tensor(1.0)
            kd = K / K.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt() * nh.mean(0)[..., None]
            x = torch.stack((kd, V), 2)            # [T, G, 2, 8, 128]
            x = (x - mu).flatten(1); del kd, K
            A, D = g["A"].float(), g["D"].float()
            c = x @ A.mT
            cm = c.mean(0); ms = self.delta * self.mean_step; cmq = (cm / ms).round(); cm = cmq * ms
            self.parts["mean"] += (cmq.abs() + 1).log2().mul(2).add(1).sum().item()
            step = self.delta if self.per_dir is None else self.delta * g[self.per_dir]
            z = (c - cm) / step
            q = z.sign() * (z.abs() + 0.5 - self.theta).floor()
            self.parts["coef"] += coef_bits(q, self.ncls, self.mode); self.nz.append((q != 0).float().mean().item())
            rec = (q - q.sign() * self.shift) * step + cm
            y = rec @ D
            if self.gain:
                shape = (T, G, 2, 8, 128); e0 = x.view(shape).square().mean((0, -1)); e1 = y.view(shape).square().mean((0, -1))
                y = (y.view(shape) * (e0 / e1.clamp_min(1e-9)).clamp(.5, 2.5).pow(self.gain)[..., None]).flatten(1); self.parts["other"] += G * 16 * 8
            y = y.view(T, G, 2, 8, 128) + mu
            kh = y[:, :, 0]; kh = kh / kh.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt() * nh[..., None]
            for j, l in enumerate(ls):
                k = rot(E, kh[:, j].transpose(0, 1), pos).to(kv[l][0].dtype)[None]; v = y[:, j, 1].transpose(0, 1).to(kv[l][1].dtype)[None]
                out[l] = (torch.cat((kv[l][0][:, :, :SINK], k), 2), torch.cat((kv[l][1][:, :, :SINK], v), 2))
            del x, y, c, z, q, rec, V, kh
        return out, sum(self.parts.values()) / 8
