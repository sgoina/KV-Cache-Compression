"""Second calibration pass: complete prompts (document, generic question, chat-template tail) and sensitivity-weighted statistics.

The grader may compress the whole prompt, so the question and the tail tokens are part of the cache. Questions are generic templates filled with words of the
document itself. A token coded with step 2^(-level/2) should count 2^level times in the covariance; those extra rows are added here."""
import math, random, re, time
import torch
import latfisher as LF
import tokw as TW
from collect import ASK, PREFIX, FACT

TURN = "<|im_end|>\n<|im_start|>user\n"
QUESTIONS = ("What does the text say about {w}?", "Who or what is {n}?", "Which part of the text mentions \"{s}\"?", "When did the events around {n} take place?", "How many times does {w} appear?", "Where is {n} mentioned?", "Why is {w} important here?",
             "What happened after \"{s}\"?", "Is {n} mentioned in the text? Answer yes or no.", "What is the relation between {n} and {w}?", "List everything the text says about {n}.", "What number is given for {w}?", "Which name appears together with {w}?",
             "Give the exact sentence that contains \"{s}\".", "What is the main topic of the text?", "Name three facts from the text.", "Complete the sentence: \"{s}", "What does the author conclude about {w}?", "Explain \"{s}\" in one sentence.", "Find the value that belongs to {n}.")
FRAMES = ("\n\n{q}", "\n\nQuestion: {q}\nAnswer:", "\n\nQuestion: {q}", "\n\nBased on the text above, answer this question briefly.\n{q}", "\n\nNow answer the following. {q} Only give the answer.", "\n{q}", "\n\nAnswer the question using only the text above.\n\nQuestion: {q}\n\nAnswer:", "\n</document>\n\n{q}", "\n\nMy question: {q}\nReply as shortly as possible.")


def question(doc, tok, rng):
    if doc["facts"] and rng.random() < 0.7: q = rng.choice(FACT).format(rng.choice(doc["facts"])[0])
    else:
        at = rng.randrange(0, max(1, len(doc["ids"]) - 400)); text = tok.decode(doc["ids"][at:at + 400]); words = re.findall(r"[a-zA-Z]{5,}", text) or ["this"]; names = re.findall(r"(?:[A-Z][a-z]+ ){1,2}[A-Z][a-z]+|[A-Z][a-z]{3,}", text) or words; s = tok.decode(doc["ids"][at + 40:at + 40 + rng.randrange(4, 10)]).strip().replace("\n", " "); q = rng.choice(QUESTIONS).format(w=rng.choice(words), n=rng.choice(names), s=s)
    return rng.choice(FRAMES).format(q=q)


def full_prompt(tok, B, dec, E, d, cap=8000, tail=0.65, answer=0.35):
    """token ids of one calibration prompt and the length of its question + template tail (0 = document only)"""
    rng = random.Random(5150 + d); doc = B.get(d); doc["ids"] = doc["ids"][:cap]
    if doc["facts"]: kept = tok.decode(doc["ids"]); doc["facts"] = [f for f in doc["facts"] if f[1] in kept] or None
    ids = tok.encode(PREFIX + doc["lead"], add_special_tokens=False) + doc["ids"]; n = 0
    if rng.random() < tail: t = B.enc(question(doc, tok, rng) + ASK); ids = ids + t; n = len(t)
    return ids, n, doc["name"], rng, n > 0 and rng.random() < answer


def crop(kv, n): return [(k[:, :, :n], v[:, :, :n]) for k, v in kv]


def continuation(E, dec, kv, ids, n=24, eos=(151645, 151643)):
    """the model's own greedy continuation of the cache; the last token is fed again"""
    return list(dec.run(crop(kv, len(ids) - 1), [ids[-1]], n, eos))


def weights(E, tok, codec, kv, ids, rng, tail, out, groups=2, count=8):
    """normalised squared gradients in coefficient space per token (positions >= 3): quotation prompts [groups, T] and the continuation [T]"""
    L = len(ids); pos = torch.arange(L, device="cuda"); a = []
    for j in range(groups):
        suf, keep, target = TW.quote_suffix(tok, ids[:L - tail] if tail else ids, rng, count)
        if tail: extra = tok.encode(TURN, add_special_tokens=False); suf = extra + suf[1:]; keep = [k + len(extra) - 1 for k in keep]          # the first prompt starts with a blank-line token
        flow = TW.margin_gradient_at(E, kv, suf, keep, torch.tensor(target, device="cuda"), rng.randrange(1 << 30)); next(flow); g = LF.project(E, codec, kv, flow, pos).square().sum(1); a.append(g / g.mean())
    c = crop(kv, L - 1); s = [ids[-1]] + out[:-1]; flow = TW.margin_gradient_at(E, c, s, list(range(len(s))), torch.tensor(out, device="cuda"), rng.randrange(1 << 30)); next(flow); g = LF.project(E, codec, c, flow, pos[:-1]).square().sum(1); g = torch.cat((g, g[-1:])); return torch.stack(a), g / g.mean()


def levels(a, b, share=0.3, use_b=True, top=8):
    u = (a + 1e-3).log().mean(0); ref = u.quantile(1 - share)
    if use_b: u = torch.maximum(u, (b + 1e-3).log())
    return ((u - ref) * 0.5 / math.log(2)).round().clamp(0, top).long()


@torch.inference_mode()
def add_weighted(cov, E, kv, lev, rho, cap=64.0):
    """rows of tokens with level >= 1 once more, weight rho * (2^level - 1)"""
    L = kv[0][0].size(2); w = (rho * (torch.exp2(lev.float()).clamp_max(cap) - 1)).sqrt(); keep = (lev > 0).nonzero()[:, 0]
    if cov.fill + len(keep) > cov.buffer: cov.flush()
    for g in cov.groups:
        parts = torch.cat([cov.rows(E, kv, g, s, min(L, s + 2048)) for s in range(3, L, 2048)]); parts -= parts.mean(0); cov.X[g][cov.fill:cov.fill + len(keep)].copy_((parts[keep] * w[keep, None]).bfloat16()); del parts
    cov.fill += len(keep)


def run(E, tok, B, dec, cov, codec, st, docs, rho, budget=280.0, log=print):
    t0 = time.time()
    for d in docs:
        if d in st.setdefault("done", []): continue
        if time.time() - t0 > budget: return False
        t = time.time(); ids, tail, name, rng, ans = full_prompt(tok, B, dec, E, d); kv = E.prefill(ids); out = continuation(E, dec, kv, ids)
        if ans and len(out) > 8: ids = ids + out[:rng.randrange(1, 9)]; tail += 1; kv = E.prefill(ids); out = continuation(E, dec, kv, ids)
        if len(out) < 2: out = out + [198]
        a, b = weights(E, tok, codec, kv, ids, rng, tail, out); lev = levels(a, b); cov.add(E, kv, seed=d); add_weighted(cov, E, kv, lev, rho); st.setdefault("lev", {})[d] = lev.cpu().to(torch.uint8); st.setdefault("tail", {})[d] = tail; st["done"].append(d)
        if len(st["done"]) % 5 == 1: h = torch.bincount(lev, minlength=9).tolist(); log(f"{d:4d} {name[:28]:28s} L {len(ids):5d} tail {tail:3d} levels {h} tail levels {lev[-12:].tolist() if tail else '-'} {time.time() - t:.1f}s", flush=True)
        del kv
    return True
