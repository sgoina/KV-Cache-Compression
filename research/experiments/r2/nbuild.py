"""Training of the hierarchical predictor of ncodec.py and assembly of its assets.

Data: coefficients of our own calibration documents in the final basis, split into shards that fit on the GPU. Every document has a base step and precision
levels (level sequences of other calibration documents, so the network sees all step sizes).
Training: random tokens, references are reconstructions. The reconstructions are refreshed with the predictions of the network itself while it is trained,
so references carry the noise of the closed loop without running it. Quantiser in training: dead zone, step 1.5 times the trellis step.
Afterwards classes, tables and centroids are fitted in the real closed loop and the weights are stored with 3-4 bits (training ends with weight noise)."""
import json, math, os, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import abuild as AB
import ncodec as C

THETA, SHRINK, WIDE = 0.2, 0.05, 1.5


def quant(d, st):
    """dead-zone quantiser that imitates trellis-coded quantisation with step st / 1.5"""
    z = d / st; q = z.sign() * (z.abs() + 0.5 - THETA).floor(); return (q - SHRINK * q.sign()) * st, q


class Shard:
    """documents on the GPU. X, Y [n + 1, r] half (row n = zeros), refs [n, 2 + k] row indices, shift [n + 1], docs = [(first, last)]"""
    def __init__(self, docs, mw, k=1, early=0, dev="cuda"):
        """docs: list of (centred coefficients [T, r], shift [T])"""
        self.k, self.early, self.dev, self.mw = k, early, dev, mw; n = sum(len(x) for x, _ in docs); r = docs[0][0].size(1); self.X = torch.zeros(n + 1, r, dtype=torch.half, device=dev); self.shift = torch.zeros(n + 1, dtype=torch.long, device=dev); self.docs, at = [], 0; self.n, self.r = n, r
        for x, s in docs: self.X[at:at + len(x)] = x.to(dev); self.shift[at:at + len(x)] = s.to(dev).long(); self.docs.append((at, at + len(x))); at += len(x)
        self.Y = None; self.refs = torch.full((n, 2 + k), n, dtype=torch.long, device=dev)
        for a, b in self.docs:
            t = torch.arange(b - a, device=dev); N = C.layout(b - a)[1]; i = t % N
            for j in (0, 1): self.refs[a:b, j] = torch.where(i > j, a + t - 1 - j, n)
        if not early: self.match()

    def match(self):
        """similar earlier tokens: from the originals (indices are sent) or from the first `early` decoded coefficients"""
        for a, b in self.docs:
            u = self.Y[a:b, :self.early].float() * self.mw[:self.early] if self.early else self.X[a:b].float() * self.mw; m = C.match((u / u.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), *C.layout(b - a), self.k); self.refs[a:b, 2:] = torch.where(m < 0, self.n, m + a)

    def move(self, dev):
        """host memory <-> GPU"""
        for n in ("X", "Y", "shift", "refs"):
            if getattr(self, n) is not None: setattr(self, n, getattr(self, n).to(dev))
        self.dev = dev; return self

    def step(self, t, fine): return WIDE * C.token_step(fine, self.shift[t])[:, None]

    def start(self, fine):
        """open-loop reconstructions as a first guess of the references"""
        self.Y = torch.zeros_like(self.X)
        for t in torch.arange(self.n, device=self.dev).split(8192): self.Y[t] = quant(self.X[t].float(), self.step(t, fine))[0].half()
        if self.early: self.match()

    def inputs(self, t):
        """scaled references [B, 2 + k, r] and step indices / 8 [B, 3 + k]"""
        i = self.refs[t]; return self.Y[i].float() * self.mw, torch.cat((self.shift[t][:, None], self.shift[i]), 1).float() / 8


def linear_start(shards, fine, mw, ridge=0.02, parts=None):
    """ridge regression of x on the references -> (skip matrices in scaled units, iw)"""
    r = shards[0].r; k, early = shards[0].k, shards[0].early; nom = WIDE * fine; parts = parts or ([(2, 0, early), (2 + k, early, r)] if early else [(2 + k, 0, r)]); skips, iw = {}, torch.zeros(r, device=mw.device)
    for i, (m, a, b) in enumerate(parts):
        G = torch.zeros(m * r, m * r, device=mw.device); H = torch.zeros(m * r, b - a, device=mw.device); n = 0; e = 0
        for s in shards:
            for t in torch.arange(s.n, device=s.dev).split(4096): u = s.inputs(t)[0][:, :m].flatten(1); G.addmm_(u.T, u); H.addmm_(u.T, s.X[t][:, a:b].float()); n += len(t)
        G.diagonal().add_(ridge * n); P = torch.cholesky_solve(H, torch.linalg.cholesky(G)); del G, H
        for s in shards:
            for t in torch.arange(0, s.n, 5, device=s.dev).split(4096): e = e + (s.X[t][:, a:b].float() - s.inputs(t)[0][:, :m].flatten(1) @ P).square().sum(0) / (n / 5)
        iw[a:b] = (e + nom ** 2 / 4).sqrt(); skips[f"skip{i}"] = P / iw[a:b]; del P; torch.cuda.empty_cache()
    return skips, iw


def init_net(r, cut, width, top, k, early, skips, seed=0, dev="cuda"):
    g = torch.Generator(dev).manual_seed(seed); w = {n: nn.Parameter(v.clone()) for n, v in skips.items()}; cut = list(cut); J = len(cut) - 1

    def lin(name, i, o, scale=1.0, bias=True):
        w[name] = nn.Parameter((torch.rand(o, i, generator=g, device=dev) * 2 - 1) * scale / i ** 0.5)
        if bias: w[name + "_b"] = nn.Parameter(torch.zeros(o, device=dev))
    lin("in0", (2 if early else 2 + k) * top + 2 * (3 if early else 3 + k), width)
    if early: lin("in1", (2 + k) * top + 2 * (3 + k), width)
    for j in range(J):
        w[f"norm{j}"] = nn.Parameter(torch.ones(width, device=dev)); w[f"norm{j}_b"] = nn.Parameter(torch.zeros(width, device=dev)); lin(f"mid{j}", width, width); lin(f"out{j}", width, cut[j + 1] - cut[j], 0.0)
        if j < J - 1: lin(f"own{j}", cut[j + 1] - cut[j], width, bias=False)
    return w


def forward(net, s, t, fine, drop=lambda z: z):
    """teacher-forced pass for the tokens t of shard s -> (weighted squared error per token, reconstruction, codes, predictions)"""
    x = s.X[t].float(); st = s.step(t, fine); ps, ys, qs = [], [], []

    def coder(j, a, b, p): y, q = quant(x[:, a:b] - p.detach(), st); y = p.detach() + y; ps.append(p); ys.append(y); qs.append(q); return y
    u, f = s.inputs(t)
    if net.early: net.run(u[:, :2], f[:, :3], coder, late=lambda y0: (u, f), drop=drop)
    else: net.run(u, f, coder, drop=drop)
    p = torch.cat(ps, 1); return ((p - x).square() / (net.var + st.square() / 4)).sum(1) / x.size(1), torch.cat(ys, 1), torch.cat(qs, 1), p


def refresh(net, s, fine, batch=4096):
    """one parallel sweep: all reconstructions once more with the present network"""
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for t in torch.arange(s.n, device=s.dev).split(batch): s.Y[t] = forward(net, s, t, fine)[1].half()
    if s.early: s.match()


@torch.no_grad()
def evaluate(net, s, fine, sweeps=2):
    """held-out loss, squared error and approximate bits per token (energy classes per block of 32 coefficients)"""
    import sim
    for _ in range(sweeps): refresh(net, s, fine)
    loss = err = bits = 0
    for a, b in s.docs:
        Q = []
        for t in torch.arange(a, b, device=s.dev).split(4096): l, y, q, _ = forward(net, s, t, fine); loss += l.sum().item(); err += (s.X[t].float() - y).square().sum().item(); Q.append(q)
        bits += sim.coef_bits(torch.cat(Q), 32, "energy")
    return loss / s.n, bits / s.n + (0 if s.early else 13 * s.k), err / s.n


class Trainer:
    def __init__(self, w, cut, top, k, early, mw, iw, fine, lr=6e-4, wd=0.05, steps=10000, skip_lr=0.3, drop=0.1, warm=0.1):
        self.net = C.Predictor(w, cut, top, k, early, mw, iw); self.net.var = (iw.square() - (WIDE * fine) ** 2 / 4).clamp_min(0); self.w, self.fine, self.drop, self.steps, self.i = w, fine, drop, steps, 0; skip = [p for n, p in w.items() if n.startswith("skip")]; plain = [p for n, p in w.items() if p.dim() == 1]; body = [p for n, p in w.items() if p.dim() == 2 and not n.startswith("skip")]
        self.opt = torch.optim.AdamW([dict(params=body, weight_decay=wd, lr=lr), dict(params=plain, weight_decay=0.0, lr=lr), dict(params=skip, weight_decay=0.0, lr=lr * skip_lr)], fused=True); self.sch = torch.optim.lr_scheduler.OneCycleLR(self.opt, [lr, lr, lr * skip_lr], total_steps=steps + 1, pct_start=warm); self.noise = 0.0; self.avg = 0.0

    def visit(self, s, epochs=1, batch=1024, budget=1e9):
        """training on one shard; reconstructions of the visited tokens are replaced on the way"""
        t0 = time.time(); w = self.w; params = list(w.values())
        for _ in range(epochs):
            for t in torch.randperm(s.n, device=s.dev).split(batch):
                if self.i >= self.steps or time.time() - t0 > budget: return
                if len(t) < batch: continue
                if self.noise:          # storage with a few bits per weight: uniform noise of one step per row
                    with torch.no_grad(): keep = {n: p.data for n, p in w.items()}; [setattr(p, "data", p.data + (torch.rand_like(p) - 0.5) * weight_step(p, self.noise)[:, None]) for n, p in w.items() if p.dim() == 2 and not n.startswith("skip")]
                with torch.autocast("cuda", torch.bfloat16): l, y, _, _ = forward(self.net, s, t, self.fine, drop=(lambda z: F.dropout(z, self.drop)) if self.drop else (lambda z: z)); l = l.mean()
                self.opt.zero_grad(set_to_none=True); l.backward()
                if self.noise:
                    for n, p in w.items(): p.data = keep[n]
                nn.utils.clip_grad_norm_(params, 1.0); self.opt.step(); self.sch.step(); self.i += 1; s.Y[t] = y.half(); self.avg = self.avg * 0.99 + 0.01 * l.detach()


def weight_step(p, rel): return rel * p.square().mean(1).sqrt().clamp_min(1e-8)


def store(w, rel=0.45, skip_eps=0.0006):
    """weights -> asset entries; matrices with one step per row (rel * rms of the row), returns (dict, bytes, dequantised weights)"""
    out, size, back = {}, 0, {}
    for n, p in w.items():
        v = p.detach().float()
        if v.dim() == 2:
            st = weight_step(v, rel) if not n.startswith("skip") else torch.full((v.size(0),), (12 * skip_eps / v.size(0)) ** 0.5, device=v.device); d, b = AB.matrix_encode(v, st); out[n] = d; size += b; q, s = C.matrix_decode(d); back[n] = q.to(v.device).float() * s.to(v.device).float()[:, None]
        else: out[n] = v.cpu().clone(); size += 4 * v.numel(); back[n] = v.clone()
    return out, size, back


def offload(E):
    """frees the GPU memory of the language model"""
    import gc
    E.store = [None] * E.n; E.head = None; E.stage = []; gc.collect(); torch.cuda.empty_cache()


def reload(E, path):
    """puts the language model back into the same engine object"""
    from engine import Engine
    new = Engine(path, resident=36); E.store, E.head, E.stage = new.store, new.head, new.stage


class Batch(AB.Batch):
    """closed loop of ncodec on the last S * 1024 tokens of several documents, coded side by side"""
    def __init__(self, docs, mw, k=1, early=0, N=C.STEPS):
        xs, sh, ms, md, lv, at = [], [], [], [], [], 0; self.docs = []
        for x, lev, base, mode in docs:
            S = len(x) // N
            if S < 1: continue
            x = x[-S * N:].cuda().float(); m = C.match(AB.unit(x, mw), S, N, k); ms.append(torch.where(m < 0, m, m + at)); xs.append(x); lev = lev[-S * N:].cuda().long(); lv.append(lev); sh.append(2 * lev - base); md.append(torch.full((S * N,), mode, device="cuda")); self.docs.append((at, at + S * N)); at += S * N
        self.x, self.shift, self.m, self.mode, self.lev, self.n, self.N, self.early = torch.cat(xs), torch.cat(sh), torch.cat(ms), torch.cat(md), torch.cat(lv), at, N, early

    @torch.no_grad()
    def loop(self, net, fine, tr, cls):
        if not self.early: y, k, o = C.closed_loop(net, fine, tr, self.N, cls, self.shift, m=self.m, x=self.x)
        else:          # the decoder searches in its own document only
            parts = [C.closed_loop(net, fine, tr, self.N, cls, self.shift[a:b], x=self.x[a:b]) for a, b in self.docs]; y, k, o = (torch.cat(v) for v in zip(*parts))
        return y, k, o, (cls + self.shift[:, None]).clamp(0, C.NC - 1).to(torch.uint8)


def report(net, batches, fine, tr, q, side, log=print, name=""):
    """real code length and error in the closed loop"""
    bits = dist = n = 0; prob = q["prob"].cuda()
    for b in batches: y, k, o, e = b.loop(net, fine, tr, q["cls"].cuda()); bits += AB.code_length(k, o, e, prob); dist += (b.x - y).square().sum().item(); n += b.n
    log(f"{name}: {bits / n:.0f} bits/token + {side:.0f}, about {147456 * 8 / (bits / n + side + 8):.0f}x, squared error per token {dist / n:.0f}", flush=True); return bits / n + side, dist / n


def assemble(out, metric, U, var, net, stored, q, fine, cfg, noise=0.002, log=print):
    """metric: dict(W, wn, l0, mu, prefix, k) of the calibration run; U [r, 74016] rows in its metric space, var: coefficient variances; stored: result of store()"""
    r, N = U.shape; k = metric["k"]; s = (12 * noise * 73728 / (r * N * var.to(U.device).clamp_min(1e-6))).sqrt().minimum(3 * U.square().mean(1).sqrt()); u, su = AB.matrix_encode(U, s); W = (metric["W"] * k).reshape(-1, 128, 128).cuda(); w, ws = AB.pack_blocks(W); cls = q["cls"]
    a = dict(cfg=dict(cfg), l0=metric["l0"].cpu().float(), mu=metric["mu"].cpu().float(), prefix=metric["prefix"].cpu(), fine=float(fine), block=int(q["block"]), lam=float(q["lam"]), U=u, W=w, W_scale=ws, wn=(metric["wn"] * k).reshape(-1).cpu().float(), net=stored[0], cut=list(net.cut), top=net.top, k=net.k, early=net.early, mw=net.mw.cpu().float(), iw=net.iw.cpu().float(),
        cls=cls.to(torch.int16).cpu(), prob=q["prob"].float().cpu(), off=q["off"].cpu().half())
    torch.save(a, out); log(f"assets {os.path.getsize(out) / 2**20:.1f} MiB: basis {su / 2**20:.1f}, network {stored[1] / 2**20:.1f}, metric {w.numel() * 2 / 2**20:.1f}", flush=True); return a
