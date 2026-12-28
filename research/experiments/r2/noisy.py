"""Sensitivity at the codec's operating point.

For a coded cache x^ = x + e and the KL between BF16 and coded answers:
  k[g] = <d KL / d x^_g, e_g>  is the marginal contribution of head group g (what a relative change of its error would do to the KL),
  M_noisy[g] = E[grad grad^T] of the answer margins at x^ (Gauss-Newton curvature away from the clean point).
The metric is then rescaled per head so that the predicted cost e^T M e equals the measured k."""
import math, random, time
import torch
import torch.nn.functional as F
import joint
from collect import derot, PREFIX
from engine import rms


def to_ad(dic, met, r=None):
    """Analysis/synthesis matrices per 6-layer group from the metric-space eigenvectors."""
    U = dic["U"] if r is None else dic["U"][:, :r]; k = dic["k"]; n = joint.GX + joint.GN; A, D = [], []
    for g in range(6): u = U[g * n:(g + 1) * n].cuda().float(); A.append((met.left(u, g).mT * k).half()); D.append((met.left(u, g, inv=True).mT / k).half())
    return dict(A=A, D=D, lam=dic["lam"], k=k)


def base_metric(state, cov, kinds=("lm", "qa", "ask"), weights=(1, 1, 1), key=lambda half, kind: (half, kind)):
    """Sum of per-kind second moments, each normalised to unit total predicted cost under the data covariance."""
    blk = torch.stack([torch.stack([cov.C[g, g][i * 128:(i + 1) * 128, i * 128:(i + 1) * 128] for i in range(96)]) for g in range(6)]).view(36, 2, 8, 128, 128).cuda() / max(cov.n, 1); M = R = 0
    for kd, w in zip(kinds, weights):
        m = sum(state[h, kd] for h in (0, 1) if (h, kd) in state); r = sum(state[h, kd, "radial"] for h in (0, 1) if (h, kd) in state)[:, 0] * math.log(2) ** 2; s = w / (m * blk).sum(); M = M + m * s; R = R + r * s
    return M, R


def make_metric(M, R, boost=None, power=0.5, lam=0.05):
    m = joint.Metric(M, R, power, lam)
    if boost is not None: b = boost.cuda(); m.W = m.W * b[..., None, None]; m.Wi = m.Wi / b[..., None, None]; m.wn = m.wn * b[:, 0]
    return m


def grad_pass(E, kv, ids, tail, loss_fn):
    """loss_fn(logits [tail, V]) -> scalar; yields (layer, gK, gV) from last to first after yielding the loss."""
    past = kv[0][0].size(2)
    with torch.no_grad():
        x = E.embed_ids(ids); t = x.size(1); cos, sin = E.rope(torch.arange(past, past + t)); mask = E._mask(past, t); inputs = []
        for i, w in E.weights(range(E.n)): inputs.append(x); x, _, _ = E.layer(w, x, cos, sin, past=kv[i][:2], mask=mask)
    with torch.enable_grad():
        leaf = x.detach().requires_grad_(); loss = loss_fn(F.linear(rms(leaf[:, -tail:], E.norm), E.head)[0].float()); back = torch.autograd.grad(loss, leaf)[0]
    yield loss.detach()
    for i, w in E.weights(range(E.n - 1, -1, -1)):
        with torch.enable_grad():
            leaf = inputs.pop().detach().requires_grad_(); key = kv[i][0].detach().clone().requires_grad_(); value = kv[i][1].detach().clone().requires_grad_()
            y, _, _ = E.layer(w, leaf, cos, sin, past=(key, value), mask=mask); back, gk, gv = torch.autograd.grad(y, (leaf, key, value), grad_outputs=back)
        yield i, gk, gv


def margin_loss(targets, seed):
    def f(logits):
        lp = logits.log_softmax(-1).gather(1, targets[:, None])[:, 0]; rest = logits.scatter(1, targets[:, None], -torch.inf).logsumexp(-1) - logits.logsumexp(-1); m = lp - rest
        g = torch.Generator(device="cuda").manual_seed(seed); s = torch.randint(0, 2, m.shape, generator=g, device="cuda").float() * 2 - 1
        return (s * m / m.detach().abs().clamp_min(1.0)).sum() / len(m) ** 0.5
    return f


def measure(E, tok, B, dec, codec, met, docs, st, budget=280.0, cap=6000, log=print):
    """Accumulates st['k'], st['e'] [docs, 36, 2, 8] and st[half, kind], st[half, kind, 'radial'] at the operating point."""
    import bigcalib as BC
    t0 = time.time()
    for d in docs:
        if d in st.setdefault("done", []): continue
        if time.time() - t0 > budget: return False
        t = time.time(); doc = B.get(d); doc["ids"] = doc["ids"][:cap]
        if doc["after"] and len(doc["ids"]) == cap: doc["after"] = None
        if doc["facts"]: kept = tok.decode(doc["ids"]); doc["facts"] = [f for f in doc["facts"] if f[1] in kept] or None
        pre = tok.encode(PREFIX + doc["lead"], add_special_tokens=False) + doc["ids"]; kv = E.prefill(pre); L = len(pre); pos = torch.arange(L, device="cuda"); hat, size = codec(kv); info = []
        err = torch.zeros(36, 2, 8, device="cuda")
        for i in range(36):
            e = torch.stack((derot(E, hat[i][0][0], pos) - derot(E, kv[i][0][0], pos), hat[i][1][0].float() - kv[i][1][0].float())); err[i] = torch.einsum("xhti,xhij->xhtj", e, met.W[i]).square().sum((2, 3))
        rng = random.Random(991 + d); kk = torch.zeros(36, 2, 8, device="cuda"); n = 0
        for j, (kind, s, tail, target) in enumerate(BC.probe_list(tok, B, dec, kv, doc, rng, 31 * d)):
            lp = E.suffix_logits(kv, s, tail=tail).log_softmax(-1); p = lp.exp(); target = p.argmax(-1) if target is None else target
            flow = grad_pass(E, hat, s, tail, lambda z: (p * (lp - z.log_softmax(-1))).nan_to_num(0).sum(-1).clamp_max(4.0).mean()); kl = next(flow).item(); c = torch.zeros_like(kk)
            for i, gk, gv in flow: c[i, 0] = (gk[0].float() * (hat[i][0][0].float() - kv[i][0][0].float())).sum((1, 2)); c[i, 1] = (gv[0].float() * (hat[i][1][0].float() - kv[i][1][0].float())).sum((1, 2))
            kk += c / max(1.0, c.sum().abs().item()); n += 1; info.append(f"{kind}:{kl:.3f}/{c.sum().item():.2f}"); st.setdefault("kl", []).append((kind, kl))
            if j % 2 == d % 2:
                flow = grad_pass(E, hat, s, tail, margin_loss(target, 7000 * d + j)); next(flow); M = st.setdefault((d % 2, kind), torch.zeros(36, 2, 8, 128, 128, device="cuda")); R = st.setdefault((d % 2, kind, "radial"), torch.zeros(36, 2, 8, device="cuda"))
                for i, gk, gv in flow: g = torch.stack((derot(E, gk[0], pos), gv[0].float())); g[:, :, :3] = 0; M[i] += g.mT @ g; R[i] += (g * torch.stack((derot(E, hat[i][0][0], pos), hat[i][1][0].float()))).sum(-1).square().sum(-1)
        st.setdefault("k", []).append((kk / n).cpu()); st.setdefault("e", []).append((err / L).cpu()); st["done"].append(d); log(f"{d:4d} {doc['name'][:32]:32s} L {L:5d} {147456 * L / size:.0f}x {' '.join(info)} {time.time() - t:.1f}s", flush=True); del kv, hat
    return True


def correction(st, tau=0.5, lo=0.25, hi=4.0):
    """Multiplier for W per head: sqrt(measured contribution / predicted cost), shrunk to the layer value, geometric mean 1 (weighted by predicted cost)."""
    k, e = torch.stack(st["k"]).mean(0), torch.stack(st["e"]).mean(0); s = k.sum() / e.sum(); lay = (k.sum(-1).clamp_min(0) + 0.15 * s * e.sum(-1)) / (e.sum(-1) * 1.15) / s
    near = F.avg_pool1d(F.pad(lay.T[None], (1, 1), mode="replicate"), 3, 1)[0].T; lay = (lay * near).sqrt(); a = (k.clamp_min(0) + tau * lay[..., None] * s * e.mean(-1, keepdim=True)) / (e + tau * e.mean(-1, keepdim=True)) / s
    return a.clamp(lo ** 2, hi ** 2).sqrt(), lay
