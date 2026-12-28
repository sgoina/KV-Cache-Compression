"""Sensitivity in coefficient space with token levels switched on, plus coefficients and levels of the same documents for the entropy model.

The coding noise of token t has variance ~ 2^(-level_t), so the cost of a noise covariance N is tr(N G) with G = sum_t 2^(-level_t) g_t g_t^T.
Probes: continuation of the text, generic questions and look-ups on the document part, and the model's own answer for complete prompts."""
import math, random, time
from pathlib import Path
import torch
import bigcalib as BC
import latfisher as LF
import wcalib as WC
from noisy import grad_pass, margin_loss


def probes(E, tok, B, dec, kv, hat, ids, tail, cont, doc, rng, seed):
    """(kind, clean cache, coded cache, suffix, number of scored positions, targets)"""
    L = len(ids); k0, h0 = (WC.crop(x, L - tail) if tail else x for x in (kv, hat))
    for kind, s, n, target in BC.probe_list(tok, B, dec, k0, doc, rng, seed): yield kind, k0, h0, s, n, target
    if tail and len(cont) > 1: yield "ans", WC.crop(kv, L - 1), WC.crop(hat, L - 1), [ids[-1]] + cont[:-1], len(cont), torch.tensor(cont, device="cuda")


def coded(c, lev, delta, theta=0.2, shrink=0.05):
    """open-loop dead-zone quantiser with token steps delta * 2^(-lev/2), in place on a copy, no bit count"""
    m = c.mean(0); out = torch.empty_like(c)
    for a in range(0, len(c), 1024): s = delta * torch.exp2(-0.5 * lev[a:a + 1024].float())[:, None]; z = (c[a:a + 1024] - m) / s; q = (z.abs() + 0.5 - theta).floor(); out[a:a + 1024] = z.sign() * (q - (q > 0) * shrink) * s + m
    return out


def collect(E, tok, B, dec, codec, docs, st, out, budget=280.0, cap=5200, tail_share=0.5, share=0.3, log=print):
    t0 = time.time(); r = codec.dic["D"][0].size(0); out = Path(out); out.mkdir(exist_ok=True)
    for d in docs:
        if d in st.setdefault("done", []): continue
        if time.time() - t0 > budget: return False
        t = time.time(); ids, tail, name, rng, ans = WC.full_prompt(tok, B, dec, E, d, cap=cap, tail=tail_share); kv = E.prefill(ids); cont = WC.continuation(E, dec, kv, ids, n=48)
        if ans and len(cont) > 8: ids = ids + cont[:rng.randrange(1, 9)]; tail += len(ids) - kv[0][0].size(2); kv = E.prefill(ids); cont = WC.continuation(E, dec, kv, ids, n=48)
        doc = B.get(d); rest = doc["ids"][cap:cap + 65]; doc["ids"] = doc["ids"][:cap]
        if len(rest) == 65: doc["after"] = rest
        if doc["facts"]: kept = tok.decode(doc["ids"]); doc["facts"] = [f for f in doc["facts"] if f[1] in kept] or None
        L = len(ids); pos = torch.arange(L, device="cuda"); a, b = WC.weights(E, tok, codec, kv, ids, rng, tail, cont[:24] if len(cont) > 1 else cont + [198]); lev = WC.levels(a, b, share); c = codec.analyse(kv); rec = coded(c, lev, codec.delta); hat = codec.synthesise(kv, rec); w = torch.exp2(-lev.float()); unit = ((rec - c).float().square() / w[:, None]).mean(0)
        torch.save(dict(c=c.half().cpu(), lev=lev.to(torch.uint8).cpu(), quote=a.cpu(), own=b.cpu(), tail=tail, name=name), out / f"{d:04d}.pt"); st["unit"] = st.get("unit", 0) + unit.double(); st["var"] = st.get("var", 0) + (c - c.mean(0)).float().square().mean(0).double(); info = []; del c, rec
        for j, (kind, k0, h0, s, n, target) in enumerate(probes(E, tok, B, dec, kv, hat, ids, tail, cont, doc, rng, 57 * d)):
            lp = E.suffix_logits(k0, s, tail=n).log_softmax(-1); p = lp.exp(); target = p.argmax(-1) if target is None else target; kl = []; margin = margin_loss(target, 9000 * d + j)
            def loss(z): kl.append((p * (lp - z.detach().log_softmax(-1))).nan_to_num(0).sum(-1).mean().item()); return margin(z)
            flow = grad_pass(E, h0, s, n, loss); next(flow); m = h0[0][0].size(2); g = LF.project(E, codec, h0, flow, pos[:m]) * w[:m - 3, None].sqrt(); cost = (g.square() @ unit).sum().item(); key = ("G", d % 2, kind)
            if key not in st: st[key] = torch.zeros(r, r, device="cuda")
            st[key].addmm_(g.T, g, alpha=1 / max(cost, 1e-9) ** 0.5)
            if kind == "ans":          # allocation by this very gradient: step^2 ~ |g_t|^-1 (exponent 0.5), so a token weighs |g_t| instead of |g_t|^2
                key = ("G", d % 2, "aware"); h = g / w[:m - 3, None].sqrt(); h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-12).sqrt(); ca = (h.square() @ unit).sum().item()
                if key not in st: st[key] = torch.zeros(r, r, device="cuda")
                st[key].addmm_(h.T, h, alpha=1 / max(ca, 1e-9) ** 0.5); del h
            st.setdefault("log", []).append((d, kind, kl[0], cost)); info.append(f"{kind}:{kl[0]:.3f}/{cost:.2f}"); del g
        st["done"].append(d); log(f"{d:4d} {name[:26]:26s} L {L:5d} tail {tail:3d} {' '.join(info)} {time.time() - t:.1f}s", flush=True); del kv, hat
    return True


def merged(st, half=None, kinds=("lm", "qa", "ask", "ans"), weights=(1, 1, 1, 1)):
    unit = (st["unit"] / len(st["done"])).float().cuda(); M = 0
    for kd, w in zip(kinds, weights):
        have = [st["G", h, kd] for h in ((0, 1) if half is None else (half,)) if ("G", h, kd) in st]
        if have: G = sum(have).cuda(); M = M + w * G / (G.diagonal() * unit).sum()
    return (M + M.T) / 2


def reweight(G, var, shrink=0.35, r=None):
    """rows of the new basis in terms of the old ones: U' = Q^T H^-1 U, coefficients c' = Q^T H c with H = G_shrunk^(1/2) and Q the axes of H cov(c) H.

    var: covariance matrix [r, r] or variances [r] of the old coefficients. Returns (matrix for coefficients [r', r], matrix for rows [r', r], variances)."""
    G = G.double() * (1 - shrink); G.diagonal().add_(shrink / (1 - shrink) * G.diagonal().mean()); G = G / G.diagonal().mean(); e, V = torch.linalg.eigh(G); H, Hi = (V * e.sqrt()) @ V.T, (V / e.sqrt()) @ V.T; C = torch.diag(var.double()) if var.dim() == 1 else var.double(); mu, Q = torch.linalg.eigh(H @ C @ H); mu, Q = mu.flip(0), Q.flip(1)
    if r is not None: mu, Q = mu[:r], Q[:, :r]
    return (Q.T @ H).float(), (Q.T @ Hi).float(), mu.float()


def tail_residual(E, tok, B, dec, cov, met, codecs, docs, ranks=(1536, 2304, 2560, 3072, 4096), log=print):
    """share of the metric energy outside the first r directions, separately for document and question/template tokens"""
    acc = {}
    for d in docs:
        ids, tail, *_ = WC.full_prompt(tok, B, dec, E, d, cap=3000, tail=1.0, answer=0.0); kv = E.prefill(ids); L = len(ids); e = 0; mean = {}
        for g in cov.groups: y = met.left(cov.rows(E, kv, g, 3, L).mT, g); y = y - y.mean(1, keepdim=True); e = e + y.square().sum(0)
        for name, codec in codecs.items():
            c = codec.analyse(kv); c = (c - c.mean(0)) / codec.dic["k"]; q = c.square().cumsum(1)
            for part, sl in (("body", slice(0, L - 3 - tail)), ("tail", slice(L - 3 - tail, None)), ("last 9", slice(L - 12, None))):
                for r in ranks: a = acc.setdefault((name, part), {}).setdefault(r, [0, 0]); a[0] += (e[sl] - q[sl, r - 1]).sum().item(); a[1] += e[sl].sum().item()
    for (name, part), v in acc.items(): log(f"{name:6s} {part:7s} residual " + " ".join(f"{r}:{a / b:.3f}" for r, (a, b) in v.items()), flush=True)
