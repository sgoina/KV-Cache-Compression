"""Rate-quality curves in the full-prompt flow with the real codec: the cache holds document + question + chat tail (+ answer prefix), the last prompt
token is fed again after decompression, greedy answers, scorer of ruler_eval.

One row per (codec, sample, base step): real bytes on request, otherwise the code length of the static tables plus all side information."""
import io, json, math, random, time
from pathlib import Path
import torch
import acodec as C
from ruler_eval import SUFFIX, score


def prompt_ids(tok, r): e = lambda s: tok.encode(s, add_special_tokens=False, verbose=False); return e("<|im_start|>user\n" + r["context"]) + e(r["question"] + SUFFIX + r["prefix"])


def estimate(codec, q, odd, mean, lev, base, mode):
    """bytes of the payload from the static tables (entropy coder overhead below 0.5%)"""
    T, r = q.shape; b = -torch.from_numpy(codec.freq).cuda().float().div(1 << C.PREC).log2(); low = torch.from_numpy(C.LOWS).cuda().long(); bits = 0.0
    for a in range(0, T, 2048): e = (codec.gcls + 2 * lev[a:a + 2048, None] - base).clamp(0, C.NC - 1); w = low[e]; h = q[a:a + 2048].int() >> w; s = torch.where(h.abs() <= 15, h + 15, 31); bits += (b[e * 2 + odd[a:a + 2048].long(), s].double().sum() + w.double().sum() + 32.0 * (s == 31).sum()).item()
    lanes = min(2048, max(64, T // 16)); return (bits + b[2 * C.NC + mode][lev - C.LMIN].sum().item() + (codec.net.k if hasattr(codec, "net") else 2) * T * int(T).bit_length() + r * (int(mean.abs().max()).bit_length() + 1) + lanes * 16) / 8 + 1300


class Curve:
    def __init__(self, E, tok, dec, codec, out, name, eos=(151645, 151643)):
        self.E, self.tok, self.dec, self.codec, self.name, self.eos, self.out = E, tok, dec, codec, name, eos, Path(out); self.rows = [json.loads(l) for l in self.out.read_text(encoding="utf-8").split("\n") if l] if self.out.exists() else []

    def save(self, row):
        self.rows.append(row)
        with self.out.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @torch.no_grad()
    def run(self, samples, bases, mode="own", budget=280.0, floor=None, log=print):
        """mode own: levels as in the submission (continuation + floor); generic: question-independent levels; flat: level 0 everywhere"""
        t0 = time.time(); c = self.codec; have = {(r["name"], r["id"], r["base"]) for r in self.rows}
        for s in samples:
            todo = [b for b in bases if (self.name, s["id"], b) not in have]
            if not todo: continue
            if time.time() - t0 > budget: return False
            t = time.time(); ids = prompt_ids(self.tok, s); L = len(ids); at = L - 1; kv = [(k.clone(), v.clone()) for k, v in self.E.prefill(ids)]; out = c._continue(kv, at, ids[-1], s["cap"]); text = self.tok.decode(out, skip_special_tokens=True); base = score(s["task"], text, s["answer"]); cut = out[:c.cfg["cap"]]; seq = [ids[-1]] + cut[:-1]
            full = [ids[-1]] + out[:-1]; ref = c._score(iter(kv), at, full); target = torch.tensor(out, device="cuda"); x = c._analyse(kv, L); T = L - 3; S, N = C.layout(T); a = (x - x.mean(0)) * c.mw; m = C.match((a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), S, N); del a; rng = random.Random(L)
            if mode == "own":
                own = sum(c._gradient(kv, at, seq, list(range(len(seq))), cut, rng) for _ in range(c.cfg["sketches"])) / c.cfg["sketches"]; own = torch.cat((own, own[-1:])); f = c.cfg["floor"] if floor is None else floor
                if f: g = c._generic(kv, ids, rng, True).exp(); own = own + f * g / g.mean()
                w = (own + 1e-7).log(); lev = ((w - w.mean()) * c.cfg["gain"] / math.log(2)).round().clamp(C.LMIN, C.LMAX).long()
            elif mode == "generic": w = c._generic(kv, ids, rng, True); lev = ((w - w.quantile(1 - c.cfg["share"])) * 0.5 / math.log(2)).round().clamp(0, C.LMAX).long()
            else: lev = torch.zeros(T, dtype=torch.long, device="cuda")
            del kv; row = []
            for b in todo:
                y, q, odd, mean = c._code(x, m, N, lev, b); size = estimate(c, q, odd, mean, lev, b, int(mode == "own")); lp = c._score((p for g in range(C.GROUPS) for p in c._group(y, g, at)), at, full); kl = (ref.exp() * (ref - lp)).nan_to_num(0).sum(-1); top = lp.gather(1, target[:, None])[:, 0]; gap = top - lp.scatter(1, target[:, None], -torch.inf).amax(-1); same = bool((gap > 0).all()); answer, sc = text, base
                if not same: hat = [p for g in range(C.GROUPS) for p in c._group(y, g, at)]; answer = self.tok.decode(c._continue(hat, at, ids[-1], s["cap"]), skip_special_tokens=True); sc = score(s["task"], answer, s["answer"]); del hat
                self.save(dict(name=self.name, id=s["id"], task=s["task"], length=s["length"], tokens=L, base=b, bytes=size, kl=kl.mean().item(), klmax=kl.max().item(), gap=gap.min().item(), kl_cap=kl[:len(cut)].mean().item(), gap_cap=gap[:len(cut)].min().item(), n=len(out), same=same, score=sc, bf16=base, text=answer)); row.append(f"{147456 * L / size:.0f}x/{kl.mean().item():.3f}/{'=' if same else f'{sc:.2f}'}"); del y, q, odd
            log(f"{s['id'][:34]:34s} L {L:5d} n {len(out):3d} BF16:{base:.2f} " + " ".join(row) + f" {time.time() - t:.0f}s", flush=True); del x
        return True

    def table(self, bases, name=None, log=print, where=lambda r: True):
        name = name or self.name; rows = [r for r in self.rows if r["name"] == name and where(r)]; ids = set.intersection(*[{r["id"] for r in rows if r["base"] == b} for b in bases]); log(f"{name}: {len(ids)} samples")
        for b in bases:
            R = [r for r in {r["id"]: r for r in rows if r["base"] == b and r["id"] in ids}.values()]; ln = lambda k: sum(math.log(r[k] + 1e-3) for r in R) / len(R); miss = {}
            for r in R:
                if r["score"] < r["bf16"]: miss[r["task"]] = miss.get(r["task"], 0) + round(r["bf16"] - r["score"], 2)
            log(f"base {b:3d}: ratio {147456 * sum(r['tokens'] for r in R) / sum(r['bytes'] for r in R):7.0f} performance {100 * sum(r['score'] for r in R) / max(1e-9, sum(r['bf16'] for r in R)):6.2f} same answer {sum(r['same'] for r in R)}/{len(R)} KL {sum(r['kl'] for r in R) / len(R):.3f} geo {math.exp(ln('kl')):.3f} lost {miss}")
