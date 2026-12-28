"""KL divergence as a second measure next to the scores, for anchor_eval.py. The answers are produced first and are not changed. Afterwards the same restored cache is cut back to the
prefix and the answer of BF16 is read through it (teacher forcing, at most 32 tokens). Row fields: kl (mean over the positions, BF16 against candidate), kl_first (first answer token),
agree (share of positions with the same most likely token). None: no BF16 reference (rows from before this file) or a candidate that masks tokens."""
import hashlib
from pathlib import Path
import torch

HOLD = {}


def install(R, folder):
    import custom.model_qa as Q
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); generate, write, plain = Q.generate_masked_with_suffix, R.append, Q.DynamicCache

    def keep(*a, **k): HOLD["cache"] = plain(*a, **k); return HOLD["cache"]

    def wrapped(model, suffix_ids, restored, length, limit, *a, **k):
        HOLD.clear(); free = all(len(l) < 3 or l[2] is None for l in restored); slots = max(l[0].size(-2) for l in restored); Q.DynamicCache = keep
        try: out = generate(model, suffix_ids, restored, length, limit, *a, **k)
        finally: Q.DynamicCache = plain
        HOLD.update(model=model, suffix=suffix_ids, length=length, slots=slots, usable=free and slots == length); return out

    def measure(entry, timing):
        f = folder / (timing + "-" + hashlib.sha256(entry["id"].encode()).hexdigest()[:24] + ".pt"); own = entry["candidate"] == "bf16"
        if not HOLD.get("usable") or not own and not f.exists(): return {}
        ref = None if own else torch.load(f, weights_only=True); toks = entry["token_ids"][:32] if own else ref["tokens"].tolist(); m, suf, n, L = HOLD["model"], HOLD["suffix"], len(toks), HOLD["length"]
        c = HOLD["cache"]; c.crop(HOLD["slots"]); ids = torch.cat((suf, torch.tensor([toks], device=suf.device, dtype=suf.dtype)), 1); p = torch.arange(L, L + ids.size(1), device=suf.device)
        with torch.inference_mode(): lp = m(input_ids=ids, past_key_values=c, cache_position=p, position_ids=p[None], use_cache=True, logits_to_keep=n + 1).logits[0].float().log_softmax(-1)
        if own: torch.save(dict(tokens=torch.tensor(toks), logp=lp.half().cpu()), f); return dict(kl=0.0, kl_first=0.0, agree=1.0)
        b = ref["logp"].to(lp.device).float().log_softmax(-1); kl = (b.exp() * (b - lp)).sum(-1).clamp_min(0); return dict(kl=kl.mean().item(), kl_first=kl[0].item(), agree=(b.argmax(-1) == lp.argmax(-1)).float().mean().item())

    def append(path, row):
        if row.get("status") == "OK":
            try: row.update(dict(kl=None, kl_first=None, agree=None), **{}); row.update(measure(row, row["timing"]))
            except Exception as e: print("KL not measured:", repr(e)[:200], flush=True)
        HOLD.clear(); write(path, row)
    Q.generate_masked_with_suffix = wrapped; R.append = append
