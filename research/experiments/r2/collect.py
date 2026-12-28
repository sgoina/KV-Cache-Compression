"""Calibration statistics from public/synthetic documents: K/V feature rows and logit-margin gradient second moments.

Per document file .cache/r2/feat/NNN.pt: x fp16 [n, 36, 2, 8, 128] (K with RoPE removed), pos, mean, head_rms, energy per probe.
Running totals .cache/r2/feat/metric_{half}.pt: M[class] = sum over tokens and probes of g g^T per (layer, kv, head)."""
import json, random, time
from pathlib import Path
import torch
import torch.nn.functional as F

PREFIX = "<|im_start|>user\n"
ASK = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QUOTE = ('Question: Which words come right after "{}" in the text above? Reply with the exact words.', 'Continue this quotation from the text above, word for word: "{}"',
         'Find the passage "{}" in the text and copy what follows it.')
FACT = ("What is {}? Reply with the value only.", "Question: according to the text above, what is {}?\nAnswer briefly.", "Please look up {} and return just that.")


def derot(E, k, positions):
    p = positions.float()[:, None] * E.freq; e = torch.cat((p, p), -1); c, s = e.cos(), e.sin()
    k = k.float()
    return k * c - torch.cat((-k[..., 64:], k[..., :64]), -1) * s


def margin_gradient(E, kv, ids, tail, targets, seed):
    """Backward of sum_j sign_j * margin_j / max(margin_j, 1), margin = log p_t - log(1 - p_t). Yields (layer, gK, gV)."""
    past = kv[0][0].size(2)
    with torch.no_grad():
        x = E.embed_ids(ids); t = x.size(1)
        cos, sin = E.rope(torch.arange(past, past + t)); mask = E._mask(past, t); inputs = []
        for i, w in E.weights(range(E.n)):
            inputs.append(x); x, _, _ = E.layer(w, x, cos, sin, past=kv[i][:2], mask=mask)
    from engine import rms
    with torch.enable_grad():
        leaf = x.detach().requires_grad_()
        logits = F.linear(rms(leaf[:, -tail:], E.norm), E.head)[0].float()
        gen = torch.Generator(device="cuda").manual_seed(seed)
        if targets is None: targets = torch.multinomial(logits.detach().softmax(-1), 1, generator=gen).flatten()
        lp = logits.log_softmax(-1).gather(1, targets[:, None])[:, 0]
        rest = logits.scatter(1, targets[:, None], -torch.inf).logsumexp(-1) - logits.logsumexp(-1)
        margin = lp - rest
        sign = torch.randint(0, 2, margin.shape, generator=gen, device="cuda").float() * 2 - 1
        loss = (sign * margin / margin.detach().abs().clamp_min(1.0)).sum() / len(margin) ** 0.5
        back = torch.autograd.grad(loss, leaf)[0]
    yield margin.detach()
    for i, w in E.weights(range(E.n - 1, -1, -1)):
        with torch.enable_grad():
            leaf = inputs.pop().detach().requires_grad_(); key = kv[i][0].detach().clone().requires_grad_(); value = kv[i][1].detach().clone().requires_grad_()
            y, _, _ = E.layer(w, leaf, cos, sin, past=(key, value), mask=mask)
            back, gk, gv = torch.autograd.grad(y, (leaf, key, value), grad_outputs=back)
        yield i, gk, gv


def probes(tok, doc, rng):
    ids = doc["ids"]; enc = lambda s: tok.encode(s, add_special_tokens=False)
    yield "lm", doc["after"], 64, None
    if doc["facts"]:
        for q, a in rng.sample(doc["facts"], 3):
            ans = enc(a) + [151645]; s = enc("\n\n" + rng.choice(FACT).format(q) + ASK) + ans[:-1]
            yield "ask", s, len(ans), torch.tensor(ans, device="cuda")
    else:
        for _ in range(3):
            at = rng.randrange(20, len(ids) - 60); snip = tok.decode(ids[at:at + 9]).strip(); ans = ids[at + 9:at + 9 + 20]
            s = enc("\n\n" + rng.choice(QUOTE).format(snip) + ASK) + ans[:-1]
            yield "ask", s, len(ans), torch.tensor(ans, device="cuda")


def collect(E, tok, docs, out, state, budget=50.0, rows=640, grad_docs=60):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); start = time.time()
    for d, doc in enumerate(docs):
        path = out / f"{d:03d}.pt"
        if path.exists(): continue
        if time.time() - start > budget: return False
        rng = random.Random(77 + d); t = time.time()
        pre = tok.encode(PREFIX + doc["lead"], add_special_tokens=False) + doc["ids"]; L = len(pre)
        kv = E.prefill(pre); pos = torch.arange(L, device="cuda")
        idx = (torch.randperm(L - 3, generator=torch.Generator().manual_seed(d))[:rows] + 3).sort().values
        x = torch.empty(len(idx), 36, 2, 8, 128, dtype=torch.float16); mean = torch.empty(36, 2, 8, 128); rms_ = torch.empty(36, 2, 8)
        for i in range(36):
            both = torch.stack((derot(E, kv[i][0][0], pos), kv[i][1][0].float()))  # [2, 8, L, 128]
            mean[i] = both[:, :, 3:].mean(2).cpu(); rms_[i] = both[:, :, 3:].var(2).mean(-1).sqrt().cpu()
            x[:, i] = both[:, :, idx.cuda()].permute(2, 0, 1, 3).half().cpu()
        energy, info = [], []
        half = d % 2
        for j, (kind, s, tail, target) in enumerate(probes(tok, doc, rng) if d < grad_docs else ()):
            flow = margin_gradient(E, kv, s, tail, target, seed=1000 * d + j); margin = next(flow)
            en = torch.empty(L, 36, 2, 8, device="cuda"); M = state.setdefault((half, kind), torch.zeros(36, 2, 8, 128, 128, device="cuda"))
            for i, gk, gv in flow:
                g = torch.stack((derot(E, gk[0], pos), gv[0].float()))  # [2, 8, L, 128]
                g[:, :, :3] = 0
                M[i] += g.mT @ g; en[:, i] = g.square().sum(-1).permute(2, 0, 1)
                radial = (g * torch.stack((derot(E, kv[i][0][0], pos), kv[i][1][0].float()))).sum(-1)  # d loss / d log-norm
                state.setdefault((half, kind, "radial"), torch.zeros(36, 2, 8, device="cuda"))[i] += radial.square().sum(-1)
            energy.append(en.half().cpu() if en.max() < 6e4 else en.cpu()); info.append((kind, margin.min().item(), margin.median().item(), en.sum().item()))
        torch.save(dict(name=doc["name"], length=L, pos=idx, x=x, mean=mean, rms=rms_, energy=torch.stack([e.float().sum(-1) for e in energy]) if energy else None, head_energy=torch.stack([e.float().sum(0) for e in energy]) if energy else None, info=info), path)
        state["count"] = state.get("count", 0) + 1
        torch.save({str(k): (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in state.items()}, out / "metric.pt")
        print(f"{d:3d} {doc['name'][:34]:34s} L {L} " + " ".join(f"{k}:{a:.1f}/{m:.1f}/{e:.2g}" for k, a, m, e in info) + f" {time.time() - t:.1f}s", flush=True)
        del kv
    return True
