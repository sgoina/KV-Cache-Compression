"""Sensitivity measured directly in coefficient space at the codec's operating point.

The per-head metric ignores that one coefficient error moves all 36 layers coherently. Here the gradient of the answer margins is projected on the
synthesis matrix, g_y = g_x D^T [T, r], and its second moment G [r, r] is accumulated (two halves for cross-validation). G = const * I would mean that the
per-head metric is already right; otherwise the coefficients should be re-rotated and re-weighted with G."""
import math, random, time
import torch
import joint
from collect import derot, PREFIX
from noisy import grad_pass, margin_loss


def project(E, codec, hat, flow, pos):
    """gradient flow over layers -> gradient per token and coefficient [T, r] (tokens after the constant prefix)"""
    D = codec.dic["D"]; nb = codec.st.nb; out = 0
    for i, gk, gv in flow:
        g, j = i // 6, i % 6; k = derot(E, hat[i][0][0], pos)[:, 3:]; q = derot(E, gk[0], pos)[:, 3:]; n2 = k.square().sum(-1, keepdim=True).clamp_min(1e-6); dot = (q * k).sum(-1, keepdim=True)
        a = (q - k * dot / n2) * (n2 / 128).sqrt() / nb[i][:, None, None]; v = gv[0, :, 3:].float(); T = a.size(1); d = D[g].float(); x = torch.cat((a.transpose(0, 1).reshape(T, 1024), v.transpose(0, 1).reshape(T, 1024)), 1)
        out = out + x @ d[:, j * 2048:(j + 1) * 2048].T + (dot[..., 0].T * math.log(2)) @ d[:, joint.GX + 8 * j:joint.GX + 8 * j + 8].T
    return out


def collect(E, tok, B, dec, codec, docs, st, budget=280.0, cap=5000, log=print):
    import bigcalib as BC
    t0 = time.time(); r = codec.dic["D"][0].size(0)
    for d in docs:
        if d in st.setdefault("done", []): continue
        if time.time() - t0 > budget: return False
        t = time.time(); doc = B.get(d); doc["ids"] = doc["ids"][:cap]
        if doc["after"] and len(doc["ids"]) == cap: doc["after"] = None
        if doc["facts"]: kept = tok.decode(doc["ids"]); doc["facts"] = [f for f in doc["facts"] if f[1] in kept] or None
        pre = tok.encode(PREFIX + doc["lead"], add_special_tokens=False) + doc["ids"]; kv = E.prefill(pre); L = len(pre); pos = torch.arange(L, device="cuda"); c = codec.analyse(kv); rec = codec.quantise(c); hat = codec.synthesise(kv, rec); err = (rec - c).float(); info = []
        st["err"] = st.get("err", 0) + err.square().sum(0).double(); st["var"] = st.get("var", 0) + (c - c.mean(0)).float().square().sum(0).double(); st["n"] = st.get("n", 0) + len(c); rng = random.Random(4000 + d)
        for j, (kind, s, tail, target) in enumerate(BC.probe_list(tok, B, dec, kv, doc, rng, 57 * d)):
            lp = E.suffix_logits(kv, s, tail=tail).log_softmax(-1); p = lp.exp(); target = p.argmax(-1) if target is None else target
            flow = grad_pass(E, hat, s, tail, lambda z: (p * (lp - z.log_softmax(-1))).nan_to_num(0).sum(-1).clamp_max(4.0).mean()); kl = next(flow).item(); g = project(E, codec, hat, flow, pos); con = (g * err).sum(0).double(); st["first"] = st.get("first", 0) + con / max(1.0, con.sum().abs().item())
            flow = grad_pass(E, hat, s, tail, margin_loss(target, 9000 * d + j)); next(flow); g = project(E, codec, hat, flow, pos); G = st.setdefault(("G", d % 2, kind), torch.zeros(r, r, device="cuda")); w = 1 / g.square().sum().clamp_min(1e-12).item(); st["w", d % 2, kind] = st.get(("w", d % 2, kind), []) + [1 / w]; G.addmm_(g.T, g)
            info.append(f"{kind}:{kl:.3f}/{con.sum().item():.2f}")
        st["done"].append(d); log(f"{d:4d} {doc['name'][:32]:32s} L {L:5d} {' '.join(info)} {time.time() - t:.1f}s", flush=True); del kv, hat
    return True


def merged(st, half, kinds=("lm", "qa", "ask")):
    """each probe kind normalised to unit cost under the measured quantisation error"""
    e = (st["err"] / st["n"]).float().cuda(); M = 0
    for kd in kinds:
        G = sum(st["G", h, kd] for h in ((0, 1) if half is None else (half,)) if ("G", h, kd) in st).cuda(); M = M + G / (G.diagonal() * e).sum()
    return (M + M.T) / 2


def analyse(st, log=print, shrink=(0.1, 0.3, 0.5, 0.7, 0.9)):
    """cross-validated gain of re-weighting the coefficients with G, at equal theoretical rate"""
    var = (st["var"] / st["n"]).float().cuda(); r = len(var); A, B = merged(st, 0), merged(st, 1)
    def water(mu, rate):
        lo, hi = 1e-6 * mu.max(), mu.max()
        for _ in range(60):
            t = (lo * hi) ** 0.5
            if 0.5 * (mu / t).clamp_min(1).log2().sum() > rate: lo = t
            else: hi = t
        return t
    log("diagonal of G (both halves), quantiles relative to the mean:", [round(((A + B).diagonal() / (A + B).diagonal().mean()).quantile(q).item(), 2) for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)], "correlation of log-diagonals between halves", round(torch.corrcoef(torch.stack((A.diagonal().log(), B.diagonal().log())))[0, 1].item(), 3))
    ev = torch.linalg.eigvalsh((A + B).double()).flip(0); log("eigenvalue share of the top 1/4/16/64/256/1024:", [round((ev[:k].sum() / ev.sum()).item(), 3) for k in (1, 4, 16, 64, 256, 1024)])
    for rate in (700.0, 1100.0, 1600.0):
        t = water(var, rate); base = [(M.diagonal() * var.clamp_max(t)).sum().item() for M in (A, B)]; out = []
        for a in shrink:
            res, dia = [], []
            for F, V in ((A, B), (B, A)):
                bi = (V.diagonal() * var.clamp_max(t)).sum().item(); G = F * (1 - a); G.diagonal().add_(a * F.diagonal().mean()); e, Q = torch.linalg.eigh(G.double()); H, Hi = ((Q * e.sqrt()) @ Q.T).float(), ((Q / e.sqrt()) @ Q.T).float(); mu, U = torch.linalg.eigh(((H * var) @ H).double()); mu = mu.float().clamp_min(1e-9); U = U.float(); s = water(mu, rate); X = Hi @ U; res.append((((V @ X) * X).sum(0) * mu.clamp_max(s)).sum().item() / bi)
                w = F.diagonal() * (1 - a) + a * F.diagonal().mean(); m2 = var * w; s2 = water(m2, rate); dia.append((V.diagonal() * m2.clamp_max(s2) / w).sum().item() / bi)
            out.append(f"{a}: {sum(res) / 2:.3f} (diagonal only {sum(dia) / 2:.3f})")
        log(f"rate {rate:.0f} bits/token, held-out cost relative to the current codec, by shrinkage:", "  ".join(out), flush=True)
