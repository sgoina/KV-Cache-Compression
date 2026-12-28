"""Rate-quality curves in the document-only flow with the real codec: the cache holds `<|im_start|>user\\n` + document, the question, the template tail and
the answer prefix are fed after decompression, greedy answers, scorer and row format of ruler_eval (RULER and LongBench samples).

A variant is (rule, base) or (rule, base, rank): rule(ctx) returns the precision level of every token without looking at the question, base is the step index of acodec.
Sizes are code lengths of the static tables plus all side information (checked against real files, see aware_eval.estimate); real=True (or a list of variants) writes the real payload, decodes it and compares all codes."""
import io, json, math, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
import acodec as C
import latfisher as LF
import tokw as TW
from aware_eval import estimate
from ruler_eval import SUFFIX
from suite import grade

LENGTHS = ("4096", "8192", "16384", "lb")


def adaptor(codec): return SimpleNamespace(dic=dict(D=codec.D), st=SimpleNamespace(nb=codec.nb))


def quote_weights(E, tok, codec, kv, ids, rng, groups=2, count=8):
    """squared gradient per token (positions >= 3) in coefficient space for `groups` quotation prompts, each with mean 1: [groups, T]"""
    pos = torch.arange(len(ids), device="cuda"); out = []; ad = adaptor(codec)
    for _ in range(groups): suf, keep, target = TW.quote_suffix(tok, ids, rng, count); flow = TW.margin_gradient_at(E, kv, suf[:keep[-1] + 1], keep, torch.tensor(target, device="cuda"), rng.randrange(1 << 30)); next(flow); g = LF.project(E, ad, kv, flow, pos).square().sum(1); out.append(g / g.mean())
    return torch.stack(out)


def flat(ctx): return torch.zeros(ctx.L - 3, dtype=torch.long, device="cuda")


def quotes(share=0.3, gain=0.5, groups=2, top=8):
    """the rule of experiment R2-24: log average over quotation prompts, finer steps for the most sensitive tokens only"""
    def rule(ctx): w = (ctx.memo(("quotes", groups), lambda: quote_weights(ctx.E, ctx.tok, ctx.codec, ctx.kv, ctx.ids, random.Random(ctx.L), groups)) + 1e-3).log().mean(0); return ((w - w.quantile(1 - share)) * gain / math.log(2)).round().clamp(0, top).long()
    return rule


def code_many(c, x, m, N, plans):
    """codes one document with several (levels, base) plans side by side in one closed loop; same result format as c._code for each plan"""
    T, r = x.shape; full = -(-T // N) * N; xs, ms, sh, mean, scale = [], [], [], [], []
    for i, (lev, base) in enumerate(plans):
        st = c.fine * 2 ** (base / 4) / 2; mu = (x.mean(0) / st).round().clamp(-32767, 32767); xs.append(torch.cat((x - mu * st, x.new_zeros(full - T, r)))); ms.append(torch.cat((torch.where(m < 0, m, m + i * full), m.new_full((full - T, m.size(1)), -1)))); sh.append(torch.cat((2 * lev - base, lev.new_zeros(full - T)))); mean.append(mu); scale.append(st)
    if hasattr(c, "net"): y, q, o = sys.modules[type(c).__module__].closed_loop(c.net, c.fine, c.trellis, N, c.gcls, torch.cat(sh), m=torch.cat(ms), x=torch.cat(xs))          # staged codecs (ncodec, bcodec)
    else: y, q, o = C.closed_loop(c.P, c.fine, c.trellis, torch.cat(ms), N, c.gcls, torch.cat(sh), x=torch.cat(xs))
    del xs
    return [(y[i * full:i * full + T] + mean[i] * scale[i], q[i * full:i * full + T], o[i * full:i * full + T], mean[i]) for i in range(len(plans))]


class Curve:
    def __init__(self, E, tok, dec, codec, out, tag, eos=(151645, 151643), refs=()):
        """refs: jsonl files with BF16 rows of ruler_eval that may be reused"""
        self.E, self.tok, self.dec, self.codec, self.tag, self.eos, self.out = E, tok, dec, codec, tag, eos, Path(out); self.rows, self.bf = {}, {}
        for f in (*refs, out):
            for line in (Path(f).read_text(encoding="utf-8").split("\n") if Path(f).exists() else []):
                if line:
                    r = json.loads(line)
                    if r["name"] == "BF16": self.bf[r["id"]] = r
                    elif "base" in r: self.rows[r["name"], r["id"]] = r

    def save(self, row):
        if row["name"] == "BF16": self.bf[row["id"]] = row
        else: self.rows[row["name"], row["id"]] = row
        with self.out.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @torch.no_grad()
    def run(self, samples, variants, budget=280.0, real=False, log=print):
        t0 = time.time(); c = self.codec; enc = lambda s: self.tok.encode(s, add_special_tokens=False, verbose=False)
        for s in samples:
            todo = [v for v in variants if (f"{self.tag}/{v}", s["id"]) not in self.rows]
            if not todo: continue
            if time.time() - t0 > budget: return False
            t = time.time(); ids = enc("<|im_start|>user\n" + s["context"]); suf = enc(s["question"] + SUFFIX + s["prefix"]); L = len(ids); kv = self.E.prefill(ids); info = dict(id=s["id"], suite=s.get("suite", "ruler"), length=s["length"], task=s["task"], tokens=L)
            if s["id"] not in self.bf or not self.bf[s["id"]].get("out"): out = list(self.dec.run(kv, suf, s["cap"], self.eos)); text = self.tok.decode(out, skip_special_tokens=True); self.save(dict(name="BF16", score=grade(s, text), text=text, bytes=147456 * L, kl=0.0, out=out, **info))
            bf = self.bf[s["id"]]; out = bf["out"]; target = torch.tensor(out, device="cuda"); full = suf + out[:-1]; ref = self.E.suffix_logits(kv, full, tail=len(out)).log_softmax(-1)
            x = c._analyse(kv, L); T = L - 3; S, N = C.layout(T); a = (x - x.mean(0)) * c.mw; m = c._match(x, S, N) if hasattr(c, "_match") else C.match((a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), S, N); del a; store = {}
            ctx = SimpleNamespace(E=self.E, tok=self.tok, dec=self.dec, codec=c, kv=kv, ids=ids, L=L, x=x, m=m, N=N, memo=lambda key, fn: store[key] if key in store else store.setdefault(key, fn())); levels = {}
            for v in todo:
                if variants[v][0] not in levels: levels[variants[v][0]] = variants[v][0](ctx)
            del kv, ctx; store.clear(); torch.cuda.empty_cache(); row = []; width = max(1, int(70000 // T)); coded = []
            for j, v in enumerate(todo):
                rule, base, *cut = variants[v]; lev = levels[rule]
                if not coded: coded = code_many(c, x, m, N, [(levels[variants[u][0]], variants[u][1]) for u in todo[j:j + width]])
                y, q, odd, mean = coded.pop(0)
                if cut: y[:, cut[0]:] = y[:, cut[0]:].mean(0)          # what is lost without the directions behind cut[0] (the size is not corrected)
                if real is True or v in (real or ()): qn, on = (z.T.cpu().numpy().astype("int32") for z in (q, odd)); b = io.BytesIO(); z = c._write(L, base, 0, lev.cpu().numpy().astype("int32"), qn, on, mean.cpu().numpy().astype("int64"), m.cpu().numpy() + 1); torch.save(z, b); size = b.tell(); d = c._read(z.numpy()); assert (d[3] == qn).all() and (d[4] == on).all() and (d[2] == lev.cpu().numpy()).all() and (d[6] == m.cpu().numpy()).all(), "payload does not decode to the same codes"
                else: size = estimate(c, q, odd, mean, lev, base, 0)
                del q, odd; hat = [p for g in range(C.GROUPS) for p in c._group(y, g, L)]; del y; lp = self.E.suffix_logits(hat, full, tail=len(out)).log_softmax(-1); kl = (ref.exp() * (ref - lp)).nan_to_num(0).sum(-1); top = lp.gather(1, target[:, None])[:, 0]; gap = top - lp.scatter(1, target[:, None], -torch.inf).amax(-1); same = bool((gap > 0).all()); text, sc = bf["text"], bf["score"]; del lp
                if not same: text = self.tok.decode(self.dec.run(hat, suf, s["cap"], self.eos), skip_special_tokens=True); sc = grade(s, text)
                del hat; self.save(dict(name=f"{self.tag}/{v}", base=base, bytes=size, kl=kl.mean().item(), gap=gap.min().item(), same=same, score=sc, bf16=bf["score"], text=text, **info)); row.append(f"{v} {147456 * L / size:.0f}x/{kl.mean().item():.3f}/{'=' if same else f'{sc:.2f}'}")
            log(f"{s['id'][:34]:34s} L {L:5d} BF16:{bf['score']:.2f} " + " | ".join(row) + f" {time.time() - t:.0f}s", flush=True); del x, m, ref
        return True

    def table(self, names=None, where=lambda r: True, log=print):
        names = names or sorted({n for n, _ in self.rows}); keep = set.intersection(*[{i for (n, i), r in self.rows.items() if n == v and where(r)} for v in names]); log(f"{len(keep)} common samples; BF16 raw {100 * sum(self.bf[i]['score'] for i in keep) / max(1, len(keep)):.1f}")
        for v in names:
            R = [self.rows[v, i] for i in sorted(keep)]; perf = lambda R: 100 * sum(r["score"] for r in R) / max(1e-9, sum(r["bf16"] for r in R)); ratio = lambda R: 147456 * sum(r["tokens"] for r in R) / sum(r["bytes"] for r in R); miss = {}
            for r in R:
                if r["score"] != r["bf16"]: miss[r["task"].replace("niah_", "")] = round(miss.get(r["task"].replace("niah_", ""), 0) + r["score"] - r["bf16"], 2)
            log(f"{v:26s} ratio {ratio(R):6.0f} performance {perf(R):6.2f} same {sum(r['same'] for r in R)}/{len(R)} KL {sum(r['kl'] for r in R) / len(R):.3f} geo {math.exp(sum(math.log(r['kl'] + 1e-3) for r in R) / len(R)):.3f} | " + " ".join(f"{n}:{perf([r for r in R if r['length'] == n]):.1f}@{ratio([r for r in R if r['length'] == n]):.0f}" for n in LENGTHS if any(r["length"] == n for r in R)) + f" | {miss}", flush=True)
