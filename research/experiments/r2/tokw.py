"""Query-agnostic token sensitivity measured at compress time.

One suffix asks the model to continue several random snippets of the document itself (nothing about the later question is known or used).
The squared gradient of the answer margins with respect to the cached K/V, summed per token, is the token weight."""
import random
import torch
from collect import ASK, QUOTE, margin_gradient

GENERIC = ("Summarize the text above in two sentences.", "List the most important names, numbers and dates in the text above.", "Write one question that can be answered from the text above, and then answer it.")


def quote_suffix(tok, ids, rng, count, snippet=8, answer=16):
    enc = lambda s: tok.encode(s, add_special_tokens=False); suf, keep, target = [], [], []
    lo, hi = 20, len(ids) - snippet - answer - 12
    for j in range(count):
        at = int(lo + (hi - lo) * (j + rng.random()) / count); snip = tok.decode(ids[at:at + snippet]).strip(); a = ids[at + snippet:at + snippet + answer]
        s = enc(("<|im_end|>\n<|im_start|>user\n" if j else "\n\n") + rng.choice(QUOTE).format(snip) + ASK); suf += s; keep += list(range(len(suf) - 1, len(suf) - 1 + len(a))); suf += a; target += a
    return suf, keep, target


def token_energy(E, tok, kv, ids, seed=0, count=8, groups=1):
    """[L, 36, 2] energies of d(margins)/d(K, V)."""
    L = kv[0][0].size(2); rng = random.Random(seed); en = torch.zeros(L, 36, 2, device="cuda")
    for j in range(groups):
        suf, keep, target = quote_suffix(tok, ids, rng, count)
        flow = margin_gradient_at(E, kv, suf[:-1] if keep[-1] == len(suf) - 2 else suf, keep, torch.tensor(target, device="cuda"), seed + j); m = next(flow)
        for i, gk, gv in flow: en[:, i] += torch.stack((gk[0].float().square().sum((0, 2)), gv[0].float().square().sum((0, 2))), 1)
    return en, m


def margin_gradient_at(E, kv, ids, keep, targets, seed):
    """margin_gradient for scattered answer positions: the last hidden states of `keep` are scored against `targets`."""
    import torch.nn.functional as F
    from engine import rms
    past = kv[0][0].size(2)
    with torch.no_grad():
        x = E.embed_ids(ids); t = x.size(1); cos, sin = E.rope(torch.arange(past, past + t)); mask = E._mask(past, t); inputs = []
        for i, w in E.weights(range(E.n)): inputs.append(x); x, _, _ = E.layer(w, x, cos, sin, past=kv[i][:2], mask=mask)
    with torch.enable_grad():
        leaf = x.detach().requires_grad_(); logits = F.linear(rms(leaf[:, torch.tensor(keep, device="cuda")], E.norm), E.head)[0].float()
        lp = logits.log_softmax(-1).gather(1, targets[:, None])[:, 0]; rest = logits.scatter(1, targets[:, None], -torch.inf).logsumexp(-1) - logits.logsumexp(-1); margin = lp - rest
        gen = torch.Generator(device="cuda").manual_seed(seed); sign = torch.randint(0, 2, margin.shape, generator=gen, device="cuda").float() * 2 - 1
        back = torch.autograd.grad((sign * margin / margin.detach().abs().clamp_min(1.0)).sum() / len(margin) ** 0.5, leaf)[0]
    yield margin.detach()
    for i, w in E.weights(range(E.n - 1, -1, -1)):
        with torch.enable_grad():
            leaf = inputs.pop().detach().requires_grad_(); key = kv[i][0].detach().clone().requires_grad_(); value = kv[i][1].detach().clone().requires_grad_()
            y, _, _ = E.layer(w, leaf, cos, sin, past=(key, value), mask=mask); back, gk, gv = torch.autograd.grad(y, (leaf, key, value), grad_outputs=back)
        yield i, gk, gv


def step_scale(w, gamma=0.375, floor=0.03, lo=0.0, hi=1e9):
    """Per-token step multipliers with mean log 0 over the document tokens (positions >= 3)."""
    w = w[3:] / w[3:].mean(); s = (w + floor) ** -gamma; s = s / s.log().mean().exp(); return s.clamp(lo, hi) if lo or hi < 1e9 else s
