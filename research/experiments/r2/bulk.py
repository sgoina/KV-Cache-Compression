"""Large evaluation runs for one or two finished settings: like gen_eval.Curve (question after decompression, greedy answers, same row format and scorers), but
several documents share one closed loop, so the 1,024 sequential steps are paid once per group.
A variant is a base (equal precision) or a dict(base, q3, usual, slope) with the precision rules of bcodec.py: gradient levels, document rule. Sizes are code lengths; every `check`-th document
is also written, decoded and compared. Rows are appended at once, BF16 rows are reused, an interrupted run continues."""
import json, math, sys, time
import torch
from aware_eval import estimate
from costrule import STEP, token_bits
from gen_eval import Curve, quotes
from litrule import kinds
from ruler_eval import SUFFIX
from suite import grade


def code_docs(c, docs, limit=1 << 30):
    """docs: (x, m, N, levels, base) per document -> [(reconstruction, codes, quantiser index, mean)]; segments of all documents are padded to one length"""
    M = sys.modules[type(c).__module__]; NN = max(d[2] for d in docs); X, MM, SH, put, mean, scale, at = [], [], [], [], [], [], 0
    for x, m, N, lev, base in docs:
        T, r = x.shape; S = -(-T // N); t = torch.arange(T, device=x.device); pos = lambda i: at + torch.div(i, N, rounding_mode="floor") * NN + i % N; p = pos(t); st = c.fine * 2 ** (base / 4) / 2; mu = (x.mean(0) / st).round().clamp(-32767, 32767)
        full = x.new_zeros(S * NN, r); full[p - at] = x - mu * st; mm = m.new_full((S * NN, m.size(1)), -1); mm[p - at] = torch.where(m < 0, m, pos(m.clamp_min(0))); sh = lev.new_zeros(S * NN); sh[p - at] = 2 * lev - base; X.append(full); MM.append(mm); SH.append(sh); put.append(p); mean.append(mu); scale.append(st); at += S * NN
    X, MM, SH = torch.cat(X), torch.cat(MM), torch.cat(SH)
    if hasattr(c, "net"): y, q, o = M.closed_loop(c.net, c.fine, c.trellis, NN, c.gcls, SH, m=MM, x=X, **({} if limit >= 1 << 30 else dict(limit=limit)))
    else: y, q, o = M.closed_loop(c.P, c.fine, c.trellis, MM, NN, c.gcls, SH, x=X)
    return [(y[p] + mu * st, q[p], o[p], mu) for p, mu, st in zip(put, mean, scale)]


def park(E):
    """model weights to host memory, so that a wide group of documents fits on the card while it is coded (the closed loop is limited by launching kernels, not by their width)"""
    if not hasattr(E, "host"): E.host = [s.cpu().pin_memory() if s.is_cuda else s for s in E.store]
    E.where = [s.is_cuda for s in E.store]; E.store[:] = E.host; torch.cuda.empty_cache()


def unpark(E): torch.cuda.empty_cache(); E.store[:] = [h.to("cuda", non_blocking=True) if w else h for h, w in zip(E.host, E.where)]; torch.cuda.synchronize()


class Bulk(Curve):
    extra = before = None          # optional self-check: before(kv, ids) -> dict kept with the document, extra(reconstruction, document) -> fields of the row

    @torch.no_grad()
    def run(self, samples, variants, budget=3000.0, width=64000, check=8, swap=False, log=print):
        """variants: {name: base or dict(base, q3, usual, slope, vgain, lit=(level of tokens with digits, of rare words))}; cfg limit of the codec holds for the whole run; swap: weights leave the card while a group is coded, allows about four times the width"""
        t0 = time.time(); rule = quotes(); variants = {n: dict(base=v) if not isinstance(v, dict) else v for n, v in variants.items()}; zero = lambda g: torch.zeros(len(g["x"]), dtype=torch.long, device="cuda"); c = self.codec; M = sys.modules[type(c).__module__]; enc = lambda s: self.tok.encode(s, add_special_tokens=False, verbose=False); todo = [s for s in samples if any((f"{self.tag}/{v}", s["id"]) not in self.rows for v in variants)]; done = n = 0; group, size = [], 0
        for i, s in enumerate([*todo, None]):
            if s is not None and time.time() - t0 < budget:
                ids = enc("<|im_start|>user\n" + s["context"]); suf = enc(s["question"] + SUFFIX + s["prefix"]); L = len(ids); need = -(-(L - 3) // 1024) * 1024 * len(variants)
            else: s = None
            if group and (s is None or size + need > width):
                if swap: park(self.E)
                X = {id(g): g["x"].cuda() for g in group}
                first = [(g, b) for g in group for b in sorted({v["base"] for v in variants.values() if v.get("usual")})]; bits = {}
                if first:
                    for (g, b), (_, q, o, _) in zip(first, code_docs(c, [(X[id(g)], g["m"], g["N"], zero(g), b) for g, b in first])): bits[id(g), b] = token_bits(c, q, o, zero(g), b).double().sum().item()
                def levels(g, v):
                    lev = g["lev"] if v.get("q3") else zero(g)
                    if v.get("lit"): lev = torch.maximum(lev, torch.tensor((0, *v["lit"]), device="cuda")[g["kind"]])
                    if not v.get("usual"): return lev
                    more = v["slope"] * math.log(147456 * 8 * len(lev) / bits[id(g), v["base"]] / (v["usual"] * 1.31 ** v["base"])) / math.log(STEP); return lev.clamp_min(min(M.LMAX, max(0, round(more))))
                jobs = [(g, n, v["base"], levels(g, v)) for g in group for n, v in variants.items()]; coded = code_docs(c, [(X[id(g)], g["m"], g["N"], lev, b) for g, n, b, lev in jobs], c.cfg.get("limit", 1 << 30)); sizes = []; X = None
                for k, (g, v, b, lev) in enumerate(jobs):
                    y, q, o, mu = coded[k]; T = len(y); nbytes = estimate(c, q, o, mu, lev, b, 0); n += 1
                    if check and n % check == 0: qn, on = (z.T.cpu().numpy().astype("int32") for z in (q, o)); z = c._write(T + 3, b, 0, lev.cpu().numpy().astype("int32"), qn, on, mu.cpu().numpy().astype("int64"), g["m"].cpu().numpy() + 1); d = c._read(z.numpy()); assert (d[3] == qn).all() and (d[4] == on).all(), "payload does not decode to the same codes"; nbytes = len(z) + 1300
                    coded[k] = y.cpu() if swap else y; sizes.append(nbytes); del q, o, y
                if swap: unpark(self.E)
                for k, (g, v, b, lev) in enumerate(jobs):
                    y = coded[k].cuda(); coded[k] = None; r = g["s"]; T = len(y); nbytes = sizes[k]; c.cfg["vgain"] = variants[v].get("vgain", 1.0); c.gains = variants[v].get("gains"); hat = [p for a in range(M.GROUPS) for p in c._group(y, a, T + 3)]; del y; bf = self.bf[r["id"]]; out = bf["out"]; target = torch.tensor(out, device="cuda"); ref = g["ref"].cuda().float()
                    lp = self.E.suffix_logits(hat, g["suf"] + out[:-1], tail=len(out)).log_softmax(-1); kl = (ref.exp() * (ref - lp)).nan_to_num(0).sum(-1).mean().item(); gap = (lp.gather(1, target[:, None])[:, 0] - lp.scatter(1, target[:, None], -torch.inf).amax(-1)); bad = (gap <= 0).nonzero(); gap = gap.min().item(); j = int(bad[0]) if len(bad) else 0; del lp, ref; more = self.extra(hat, g) if self.extra else {}          # one pass over the BF16 answer: every token still first choice = same answer, otherwise the answer is generated from the first token that changed
                    text = bf["text"] if gap > 0 else self.tok.decode(out[:j] + self.dec.run(hat, g["suf"] + out[:j], r["cap"] - j, self.eos), skip_special_tokens=True); del hat
                    self.save(dict(name=f"{self.tag}/{v}", base=b, bytes=nbytes, kl=kl, gap=gap, same=text == bf["text"], score=grade(r, text), bf16=bf["score"], text=text, id=r["id"], suite=r.get("suite", "ruler"), length=r["length"], task=r["task"], tokens=T + 3, **more))
                done += len(group); log(f"{done}/{len(todo)} {time.time() - t0:.0f}s, last {group[-1]['s']['id'][:40]} BF16 {self.bf[group[-1]['s']['id']]['score']:.2f} " + " ".join(f"{v} {self.rows[f'{self.tag}/{v}', group[-1]['s']['id']]['score']:.2f}" for v in variants), flush=True); group, size = [], 0; torch.cuda.empty_cache()
            if s is None: break
            kv = self.E.prefill(ids)
            if not self.bf.get(s["id"], {}).get("out"): out = list(self.dec.run(kv, suf, s["cap"], self.eos)); text = self.tok.decode(out, skip_special_tokens=True); self.save(dict(name="BF16", score=grade(s, text), text=text, bytes=147456 * L, kl=0.0, out=out, id=s["id"], suite=s.get("suite", "ruler"), length=s["length"], task=s["task"], tokens=L))
            from types import SimpleNamespace
            out = self.bf[s["id"]]["out"]; ref = self.E.suffix_logits(kv, suf + out[:-1], tail=len(out)).log_softmax(-1).cpu()
            lev = rule(SimpleNamespace(E=self.E, tok=self.tok, codec=c, kv=kv, ids=ids, L=L, memo=lambda key, fn: fn())) if any(v.get("q3") for v in variants.values()) else None
            more = self.before(kv, ids) if self.extra else {}; x = c._analyse(kv, L); del kv; S, N = M.layout(L - 3); a = (x - x.mean(0)) * c.mw; m = c._match(x, S, N) if hasattr(c, "_match") else M.match((a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), S, N); del a; group.append(dict(s=s, suf=suf, x=x.cpu() if swap else x, m=m, N=N, lev=lev, ref=ref, kind=kinds(self.tok, ids[3:]).cuda(), **more)); size += need
        return done == len(todo)
