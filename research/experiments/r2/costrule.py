"""Precision from the coding cost itself, no model passes, no question: text that is very cheap to code at one common step (UUID lists, repeated word lists) carries its
information in small differences and is the first to fail, so tokens in cheap surroundings get a finer step. Rules for gen_eval.Curve."""
import math
import torch
import acodec as C
STEP = 1.72          # bits grow by about this factor per level (half an octave of the step)


def token_bits(codec, q, odd, lev, base):
    """code length of every token from the static tables (the sum is what aware_eval.estimate counts for the coefficients)"""
    b = -torch.from_numpy(codec.freq).cuda().float().div(1 << C.PREC).log2(); low = torch.from_numpy(C.LOWS).cuda().long(); out = []
    for a in range(0, len(q), 2048): e = (codec.gcls + 2 * lev[a:a + 2048, None] - base).clamp(0, C.NC - 1); w = low[e]; h = q[a:a + 2048].int() >> w; s = torch.where(h.abs() <= 15, h + 15, 31); out.append((b[e * 2 + odd[a:a + 2048].long(), s] + w + 32.0 * (s == 31)).sum(1))
    return torch.cat(out)


def smooth(v, win):
    """centred moving average over win tokens; win = 0: the whole document"""
    if not win or win >= len(v): return v.mean().expand(len(v))
    c = torch.cat((v.new_zeros(1), v.double().cumsum(0))); i = torch.arange(len(v), device=v.device); lo, hi = (i - win // 2).clamp_min(0), (i + win // 2 + 1).clamp_max(len(v)); return ((c[hi] - c[lo]) / (hi - lo)).float()


def by_cost(base, cap, win, gain=1.0, top=6):
    """levels so that no surrounding of `win` tokens is coded at more than `cap` times compression (estimated from one pass with equal precision at `base`)"""
    def rule(ctx):
        lev0 = torch.zeros(ctx.L - 3, dtype=torch.long, device="cuda")
        def first():
            from gen_eval import code_many
            y, q, odd, _ = code_many(ctx.codec, ctx.x, ctx.m, ctx.N, [(lev0, base)])[0]; return token_bits(ctx.codec, q, odd, lev0, base)
        bits = ctx.memo(("bits", base), first); return ((147456 * 8 / cap / smooth(bits, win)).log() / math.log(STEP) * gain).round().clamp(0, top).long()
    return rule
