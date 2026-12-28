"""KV cache codec for Qwen3-8B: one linear transform over all 36 layers, closed-loop linear prediction, trellis-coded quantisation, static rANS,
finer steps for the few tokens that the model reads most.

compress:   K without RoPE and with its norm split off, V -> rows of 74016 numbers -> r coefficients on a fixed basis -> prediction from the
            two previous and two matched earlier tokens (already coded values only) -> trellis-coded quantisation -> rANS -> one uint8 tensor.
            The step of a token is 2^(-level/2). Levels come from the gradient of the model's answers to generic prompts about random snippets
            of the document itself; the later question is neither known nor used.
decompress: the inverse. No model access. The first 3 tokens (chat template) have constant K/V and come from the assets.
All fixed parameters are generic and were fitted on our own calibration text."""
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

LAYERS, HEADS, DIM, SINK = 36, 8, 128, 3
GROUPS, GX, GN = 6, 12288, 48          # six 6-layer groups: 12288 K/V values + 48 key log-norms
PREC, LOW = 14, 1 << 16                # probability bits, lower bound of the rANS state
ESC = 31                               # symbols 0..30 are -15..15, 31 is an escape
STEPS = 1024                           # sequential coding steps per document (tokens are split into parallel segments)
# trellis: state -> next state for even / odd levels; odd states use the odd quantiser (values 0, +-1, +-3, ...), even states 0, +-2, +-4, ...
NEXT = ((0, 2), (5, 7), (1, 3), (6, 4), (2, 0), (4, 6), (3, 1), (7, 5))
MAGIC = 3
NC, LEVELS = 64, 9                     # effective variance classes (4 per octave, a level adds 2), token levels 0..8
ASK = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QUOTE = ('Question: Which words come right after "{}" in the text above? Reply with the exact words.', 'Continue this quotation from the text above, word for word: "{}"',
         'Find the passage "{}" in the text and copy what follows it.')


def raw_low(e):
    """raw low bits of a level in effective class e (class index = 4 log2(sigma / fine step) + 14)"""
    return np.clip(np.ceil((np.asarray(e, np.float64) - 14) / 4 - 2.5), 0, 12).astype(np.int64)



# ------------------------------------------------------------------ entropy coding (integers only, NumPy)
def tables(prob):
    """float probabilities [C, 32] -> integer frequencies with sum 2^PREC, every symbol codable"""
    f = np.maximum(1, np.floor(prob / prob.sum(1, keepdims=True) * ((1 << PREC) - 32)).astype(np.int64)); f[np.arange(len(f)), f.argmax(1)] += (1 << PREC) - f.sum(1)
    cum = np.concatenate((np.zeros((len(f), 1), np.int64), f.cumsum(1)[:, :-1]), 1); lut = np.stack([np.repeat(np.arange(32, dtype=np.uint8), r) for r in f]); return f, cum, lut


def rans_encode(chunks, freq, cum, lanes):
    """chunks: list of (symbols, classes); within a chunk step i codes symbols i*lanes .. (i+1)*lanes-1. Returns (states uint32, words uint16)."""
    x = np.full(lanes, LOW, np.uint64); out = []; freq, cum = freq.reshape(-1).astype(np.uint64), cum.reshape(-1).astype(np.uint64); shift, p, s16 = np.uint64(32 - PREC), np.uint64(PREC), np.uint64(16)
    for sym, cls in reversed(chunks):
        flat = cls.astype(np.int64) * 32 + sym; f_all, c_all = freq[flat], cum[flat]
        for a in range((len(sym) - 1) // lanes * lanes, -1, -lanes):
            f, c = f_all[a:a + lanes], c_all[a:a + lanes]; m = len(f); y = x[:m]; big = np.flatnonzero(y >= (f << shift))
            if big.size: out.append((y[big[::-1]] & np.uint64(0xFFFF)).astype(np.uint16)); y[big] >>= s16
            q, r = np.divmod(y, f); x[:m] = (q << p) + r + c
    return x.astype(np.uint32), np.ascontiguousarray(np.concatenate(out)[::-1] if out else np.zeros(0, np.uint16))


class RansDecoder:
    def __init__(self, states, words, freq, cum, lut):
        self.x = states.astype(np.uint64); self.w = np.concatenate((words.astype(np.uint64), np.zeros(1, np.uint64))); self.pos = 0; self.f, self.c, self.lut = freq.reshape(-1).astype(np.uint64), cum.reshape(-1).astype(np.uint64), lut.reshape(-1)

    def take(self, cls):
        n, lanes = len(cls), len(self.x); sym = np.empty(n, np.uint8); mask, p, s16, low = np.uint64((1 << PREC) - 1), np.uint64(PREC), np.uint64(16), np.uint64(LOW)
        for a in range(0, n, lanes):
            k = cls[a:a + lanes].astype(np.int64); y = self.x[:len(k)]; slot = y & mask; s = self.lut[(k << PREC) + slot.astype(np.int64)]; sym[a:a + lanes] = s; j = (k << 5) + s
            y = self.f[j] * (y >> p) + slot - self.c[j]; small = np.flatnonzero(y < low)
            if small.size: y[small] = (y[small] << s16) | self.w[self.pos:self.pos + small.size]; self.pos += small.size
            self.x[:len(k)] = y
        return sym

    def finish(self):
        if self.pos != len(self.w) - 1: raise ValueError("corrupt stream")


def pack_bits(v, width):
    """v: non-negative ints, width: bits per value (array or scalar) -> uint8 array"""
    v = np.asarray(v, np.uint64); width = np.broadcast_to(np.asarray(width, np.int64), v.shape); keep = width > 0; v, width = v[keep], width[keep]
    if not len(v): return np.zeros(0, np.uint8)
    owner = np.repeat(np.arange(len(v)), width); off = np.arange(len(owner)) - np.repeat(np.cumsum(width) - width, width); return np.packbits(((v[owner] >> off.astype(np.uint64)) & np.uint64(1)).astype(np.uint8), bitorder="little")


def unpack_bits(buf, width):
    width = np.asarray(width, np.int64); total = int(width.sum()); bits = np.unpackbits(buf, count=total, bitorder="little").astype(np.int64); owner = np.repeat(np.arange(len(width)), width); off = np.arange(total) - np.repeat(np.cumsum(width) - width, width)
    return np.bincount(owner, weights=(bits << off).astype(np.float64), minlength=len(width)).astype(np.int64)


def matrix_decode(d):
    """Fixed matrices: integers with one step per row and an energy class per (row, block of columns); class c keeps low[c] raw low bits."""
    n, m, blk = d["shape"]; cls = np.repeat(d["cls"].numpy().reshape(n, -1), blk, 1)[:, :m].reshape(-1); dec = RansDecoder(d["states"].numpy(), d["words"].numpy(), *tables(d["prob"].double().numpy())); q = dec.take(cls).astype(np.int16) - 15; dec.finish()
    low = d["low"].numpy().astype(np.int16)[cls]; at = np.flatnonzero(low); w = low[at]; q[at] = (q[at] << w) + unpack_bits(d["raw"].numpy(), w).astype(np.int16); return torch.from_numpy(q.reshape(n, m)), d["step"]


# ------------------------------------------------------------------ trellis-coded quantisation
class Trellis:
    """Levels k with value 2k (even states) or 2k - sign(k) (odd states) in units of the fine step, plus a centroid offset.

    off [NC, 2, 3]: offsets of |k| = 1, 2, 3+ per effective class and quantiser. bits [NC, 2, 16]: code length of |k| (sign included). lam: price of a bit."""
    def __init__(self, off, bits, lam, block):
        dev = off.device; n = off.size(0); self.block, self.ns = block, len(NEXT); self.off = torch.cat((torch.zeros(n, 2, 1, device=dev), off, off[:, :, 2:].expand(n, 2, 12)), 2).reshape(-1); self.cost = (bits * lam).reshape(-1); self.half = torch.tensor([0, 0, 16, 16], device=dev)
        pre = [[(s, p) for s in range(self.ns) for p in (0, 1) if NEXT[s][p] == t] for t in range(self.ns)]                                                      # two predecessors (state, parity) per state
        two = [[(s0, (s0 & 1) * 2 + p0, (s1 & 1) * 2 + p1) for s1, p1 in pre[t] for s0, p0 in pre[s1]] for t in range(self.ns)]                                       # four two-step paths per state
        self.src = torch.tensor([[a[0] for a in b] for b in two], device=dev); self.b0 = torch.tensor([[a[1] for a in b] for b in two], device=dev); self.b1 = torch.tensor([[a[2] for a in b] for b in two], device=dev); self.path = (self.src * 16 + self.b0 * 4 + self.b1).reshape(-1)
        self.q = torch.tensor([0, 0, 1, 1], device=dev); self.p = torch.tensor([0, 1, 0, 1], device=dev); self.start = torch.full((self.ns,), 1e9, device=dev); self.start[0] = 0

    def value(self, k, odd, e):
        """signed levels, quantiser index and effective class [.., r] -> multiples of the token's step"""
        a = k.abs(); return (2 * a - odd * (a > 0) + self.off[e * 32 + odd.long() * 16 + a.clamp_max(15).long()]) * k.sign()

    def states(self, k):
        """quantiser index of every level, from the parities; k [.., r]"""
        nxt = torch.tensor(NEXT, device=k.device); par = (k.long() & 1).view(*k.shape[:-1], -1, self.block); s = torch.zeros(par.shape[:-1], dtype=torch.long, device=k.device); out = []
        for i in range(self.block): out.append(s & 1); s = nxt[s, par[..., i]]
        return torch.stack(out, -1).view(k.shape)

    def search(self, z, e):
        """z, e [B, r] -> signed levels and quantiser index minimising (z - value)^2 + lam * bits, blocks of directions are independent"""
        B = z.size(0); a = z.abs()[..., None]; q, p = self.q, self.p; base = e[..., None] * 32 + self.half; lo = 2 * (((a + q) * 0.5 - p) * 0.5).floor() + p; up = lo + 2; none = lo < 0; lo = lo.clamp_min(0)     # two nearest levels of each parity
        def price(k): i = base + k.clamp_max(15).long(); return (a - (2 * k - q * (k > 0) + self.off[i])).square() + self.cost[i]
        cl, cu = price(lo).masked_fill(none, 1e9), price(up); take = cu < cl; c = torch.where(take, cu, cl).view(B, -1, self.block, 4); k = torch.where(take, up, lo)
        both = (c[:, :, 0::2][..., self.b0] + c[:, :, 1::2][..., self.b1]).unbind(2); J = self.start.expand(B, c.size(1), self.ns); back = []
        for m in both: J, w = (J[..., self.src] + m).min(-1); back.append(w)
        s = J.argmin(-1); br = []
        for w in reversed(back): h = self.path[s * 4 + w.gather(-1, s[..., None])[..., 0]]; s = h >> 4; br += [h & 3, (h >> 2) & 3]
        b = torch.stack(br[::-1], -1).view(B, -1); return k.gather(-1, b[..., None])[..., 0] * z.sign(), b >> 1


# ------------------------------------------------------------------ geometry
def rope_tables(positions, device):
    inv = 1.0 / (1000000.0 ** (torch.arange(0, DIM, 2, dtype=torch.float32, device=device) / DIM)); a = positions.to(device).float()[:, None] * inv; a = torch.cat((a, a), -1); return a.cos(), a.sin()


def rotate(k, cos, sin): return k * cos + torch.cat((-k[..., 64:], k[..., :64]), -1) * sin


def layout(T):
    """parallel segments: (number of segments, tokens per segment)"""
    S = max(1, -(-T // STEPS)); return S, -(-T // S)


def match(a, S, N):
    """a [T, r] unit rows. Two most similar tokens with a smaller index inside their segment (gap > 2), for tokens 4.. of each segment; -1 = none."""
    T = len(a); idx = torch.arange(T, device=a.device) % N; m = torch.full((T, 2), -1, dtype=torch.long, device=a.device)
    if T <= 4: return m
    for s in range(0, T, 2048): i = idx[s:s + 2048]; C = (a[s:s + 2048] @ a.T).float(); C.masked_fill_(idx[None] >= i[:, None] - 2, -2.0); m[s:s + 2048] = C.topk(2, 1).indices.masked_fill(i[:, None] < 4, -1)
    return m


def closed_loop(P, fine, trellis, m, N, cls, lev, x=None, values=None):
    """x [T, r] coefficients -> (reconstruction, codes, quantiser index); or values [T, r] (decoded, in coefficient units) -> reconstruction.
    cls [r]: class of a direction at level 0; lev [T]: precision level of a token."""
    ref = x if x is not None else values; T, r = ref.shape; S = -(-T // N); dev = ref.device; y = torch.zeros(N + 2, S, r, device=dev); PT = P.T; j = torch.where(m < 0, 0, m); mi, ms = torch.where(m < 0, 0, j % N + 2), torch.where(m < 0, 0, j // N); pad = S * N - T
    if pad: mi, ms = (torch.cat((v, v.new_zeros(pad, 2))) for v in (mi, ms)); ref = torch.cat((ref, ref.new_zeros(pad, r)))
    lv = torch.cat((lev, lev.new_zeros(pad))).view(S, N).T; step = fine * torch.exp2(-0.5 * lv.float()); ref = ref.view(S, N, r).transpose(0, 1); mi, ms = mi.view(S, N, 2).transpose(0, 1), ms.view(S, N, 2).transpose(0, 1); K = []
    for n in range(N):
        p = torch.cat((y[n + 1], y[n], y[mi[n, :, 0], ms[n, :, 0]], y[mi[n, :, 1], ms[n, :, 1]]), 1) @ PT
        if x is not None: st, e = step[n][:, None], (cls + 2 * lv[n][:, None]).clamp_max(NC - 1); k, o = trellis.search((ref[n] - p) / st, e); y[n + 2] = p + trellis.value(k, o, e) * st; K.append((k.to(torch.int16), o.to(torch.uint8)))
        else: y[n + 2] = p + ref[n]
    out = y[2:].transpose(0, 1).reshape(S * N, r)[:T]
    if x is None: return out
    return out, *(torch.stack([k[i] for k in K], 1).view(S * N, r)[:T] for i in (0, 1))


class KVCompressor:
    query_window = 1
    lev = None                         # calibration only: externally supplied levels

    def __init__(self, model, tokenizer, path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); dev = self.device; self.model, self.tokenizer = model, tokenizer
        with torch.inference_mode(False), torch.no_grad():
            a = torch.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt"), map_location="cpu", weights_only=True)
            self.l0, self.mu, self.prefix = a["l0"].to(dev).float(), a["mu"].to(dev).float(), a["prefix"].to(dev); self.nb = self.l0.exp2(); self.fine = float(a["fine"]); self.block = int(a["block"])
            q, s = matrix_decode(a["U"]); r = self.rank = q.size(0); W = self._blocks(a["W"].to(dev), a["W_scale"].to(dev)); wn = a["wn"].to(dev).float()
            U = q.to(dev).float() * s.to(dev).float()[:, None]; G = torch.zeros(r, r, device=dev, dtype=torch.float64)
            for i in range(0, U.size(1), 8192): u = U[:, i:i + 8192].double(); G += u @ u.T
            C = torch.linalg.inv(G).float(); Wi = torch.linalg.inv(W.double()).float(); self.A, self.D = [], []
            for g in range(GROUPS):
                u = U[:, g * (GX + GN):(g + 1) * (GX + GN)]; b = slice(g * 96, (g + 1) * 96); n = wn[g * 48:(g + 1) * 48]; v = u[:, :GX].reshape(r, 96, 128).transpose(0, 1)
                self.D.append(torch.cat((torch.bmm(v, Wi[b]).transpose(0, 1).reshape(r, GX), u[:, GX:] / n), 1).half()); self.A.append((C @ torch.cat((torch.bmm(v, W[b]).transpose(0, 1).reshape(r, GX), u[:, GX:] * n), 1)).half())
            del U, G, C, Wi, u, v
            q, s = matrix_decode(a["P"]); self.P = q.to(dev).float() * s.to(dev).float()[:, None] * a["P_col"].to(dev).float()[None]
            self.cls = a["cls"].numpy().astype(np.int64); self.freq, self.cum, self.lut = tables(a["prob"].double().numpy()); self.mw = a["mw"].to(dev).float()
            self.trellis = Trellis(a["off"].to(dev).float(), level_bits(a["prob"].to(dev)), float(a["lam"]), self.block); self.groups, self.share = int(a["groups"]), float(a["share"])

    @staticmethod
    def _blocks(q, scale):
        i = torch.tril_indices(DIM, DIM, device=q.device); w = torch.zeros(len(q), DIM, DIM, device=q.device); v = q.float() * scale[:, None].float(); w[:, i[0], i[1]] = v; w[:, i[1], i[0]] = v; return w

    # -------------------------------------------------------------- transform
    def _analyse(self, kv, L):
        out = []
        for s in range(SINK, L, 1024):
            e = min(L, s + 1024); cos, sin = rope_tables(torch.arange(s, e), self.device); c = 0
            for g in range(GROUPS):
                ls = range(6 * g, 6 * g + 6); k = torch.stack([rotate(kv[i][0][0, :, s:e].to(self.device).float(), cos, -sin) for i in ls]); v = torch.stack([kv[i][1][0, :, s:e].to(self.device).float() for i in ls])     # [6, 8, n, 128]
                n = k.square().mean(-1).clamp_min(1e-8).sqrt(); k = k / n[..., None] * self.nb[6 * g:6 * g + 6][:, :, None, None]
                x = (torch.stack((k, v), 1).permute(3, 0, 1, 2, 4) - self.mu[6 * g:6 * g + 6]).reshape(e - s, GX); ln = (n.log2() - self.l0[6 * g:6 * g + 6][:, :, None]).permute(2, 0, 1).reshape(e - s, GN); c = c + torch.cat((x, ln), 1) @ self.A[g].float().T
            out.append(c)
        return torch.cat(out)

    def _synthesise(self, y, L):
        kv = [[torch.empty(1, HEADS, L, DIM, dtype=torch.bfloat16, device=self.device) for _ in range(2)] for _ in range(LAYERS)]
        for i in range(LAYERS): kv[i][0][0, :, :SINK] = self.prefix[i, 0]; kv[i][1][0, :, :SINK] = self.prefix[i, 1]
        for s in range(SINK, L, 1024):
            e = min(L, s + 1024); n = e - s; cos, sin = rope_tables(torch.arange(s, e), self.device)
            for g in range(GROUPS):
                z = y[s - SINK:e - SINK] @ self.D[g].float(); x = z[:, :GX].view(n, 6, 2, HEADS, DIM) + self.mu[6 * g:6 * g + 6]; ln = (z[:, GX:].view(n, 6, HEADS) + self.l0[6 * g:6 * g + 6]).exp2(); k = x[:, :, 0]; k = k / k.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt() * ln[..., None]
                for j in range(6): kv[6 * g + j][0][0, :, s:e] = rotate(k[:, j].transpose(0, 1), cos, sin).bfloat16(); kv[6 * g + j][1][0, :, s:e] = x[:, j, 1].transpose(0, 1).bfloat16()
        return [tuple(p) for p in kv]

    # -------------------------------------------------------------- precision levels
    def _prompt(self, ids, rng, count=8, snippet=8, answer=16):
        """one suffix that asks for `count` quotations from random places; positions and tokens of the expected answers"""
        enc = lambda t: self.tokenizer.encode(t, add_special_tokens=False); suf, keep, target = [], [], []; lo, hi = 20, len(ids) - snippet - answer - 12
        for j in range(count):
            at = int(lo + (hi - lo) * (j + rng.random()) / count); words = self.tokenizer.decode(ids[at:at + snippet]).strip(); a = ids[at + snippet:at + snippet + answer]
            suf += enc(("<|im_end|>\n<|im_start|>user\n" if j else "\n\n") + rng.choice(QUOTE).format(words) + ASK); keep += range(len(suf) - 1, len(suf) - 1 + len(a)); suf += a; target += a
        return suf, keep, target

    def _attend(self, layer, x, cos, sin, key, value, mask):
        a = layer.self_attn; n = x.size(1); h = layer.input_layernorm(x); q = a.q_norm(a.q_proj(h).view(1, n, 32, DIM)).transpose(1, 2); k = a.k_norm(a.k_proj(h).view(1, n, HEADS, DIM)).transpose(1, 2); v = a.v_proj(h).view(1, n, HEADS, DIM).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin); k, v = torch.cat((key, k), 2).repeat_interleave(4, 1), torch.cat((value, v), 2).repeat_interleave(4, 1); y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(1, n, 32 * DIM)
        x = x + a.o_proj(y); return x + layer.mlp(layer.post_attention_layernorm(x))

    def _sensitivity(self, kv, ids, rng):
        """squared gradient of the answer margins per token, measured in coefficient space [T]"""
        m = self.model.model; dev = self.device; suf, keep, target = self._prompt(ids, rng); L, n = kv[0][0].size(2), len(suf); cos, sin = (c.bfloat16() for c in rope_tables(torch.arange(L, L + n), dev)); c0, s0 = rope_tables(torch.arange(SINK, L), dev)
        mask = torch.ones(n, L + n, dtype=torch.bool, device=dev); mask[:, L:] = torch.ones(n, n, dtype=torch.bool, device=dev).tril(); target = torch.tensor(target, device=dev); keep = torch.tensor(keep, device=dev); inputs = []
        with torch.no_grad():
            x = m.embed_tokens(torch.tensor([suf], device=dev))
            for i in range(LAYERS): inputs.append(x); x = self._attend(m.layers[i], x, cos, sin, kv[i][0].to(dev), kv[i][1].to(dev), mask)
        with torch.enable_grad():
            leaf = x.detach().clone().requires_grad_(); z = self.model.lm_head(m.norm(leaf[:, keep]))[0].float(); lp = z.log_softmax(-1).gather(1, target[:, None])[:, 0]; margin = lp - (z.scatter(1, target[:, None], -torch.inf).logsumexp(-1) - z.logsumexp(-1))
            sign = torch.tensor([rng.choice((-1.0, 1.0)) for _ in keep], device=dev); back = torch.autograd.grad((sign * margin / margin.detach().abs().clamp_min(1.0)).sum() / len(margin) ** 0.5, leaf)[0]
        out = 0
        for i in range(LAYERS - 1, -1, -1):
            with torch.enable_grad():
                leaf = inputs.pop().detach().clone().requires_grad_(); key, value = kv[i][0].detach().to(dev).clone().requires_grad_(), kv[i][1].detach().to(dev).clone().requires_grad_(); back, gk, gv = torch.autograd.grad(self._attend(m.layers[i], leaf, cos, sin, key, value, mask), (leaf, key, value), grad_outputs=back)
            g, j = divmod(i, 6); k, q = (rotate(t[0, :, SINK:].float(), c0, -s0) for t in (kv[i][0].to(dev), gk)); n2 = k.square().sum(-1, keepdim=True).clamp_min(1e-6); dot = (q * k).sum(-1, keepdim=True); a = (q - k * dot / n2) * (n2 / DIM).sqrt() / self.nb[i][:, None, None]; T = L - SINK; D = self.D[g].float()
            out = out + torch.cat((a.transpose(0, 1).reshape(T, 1024), gv[0, :, SINK:].float().transpose(0, 1).reshape(T, 1024)), 1) @ D[:, j * 2048:(j + 1) * 2048].T + (dot[..., 0].T * math.log(2)) @ D[:, GX + 8 * j:GX + 8 * j + 8].T
        return out.square().sum(1)

    def _levels(self, kv, ids):
        """token level: step (w_ref / w)^(1/4) in half octaves, w_ref = quantile of the weights, never coarser than 1"""
        T = len(ids) - SINK
        if self.model is None or self.groups < 1 or T < 200: return torch.zeros(T, dtype=torch.long, device=self.device)
        rng = random.Random(len(ids)); w = 0
        with torch.inference_mode(False):
            for _ in range(self.groups): g = self._sensitivity(kv, ids, rng); w = w + (g / g.mean().clamp_min(1e-30) + 1e-3).log()
        w = w / self.groups; return ((w - w.quantile(1 - self.share)) * 0.5 / math.log(2)).round().clamp(0, LEVELS - 1).long()

    # -------------------------------------------------------------- interface
    def compress(self, kv, queries, info):
        with torch.inference_mode():
            L = kv[0][0].size(2)
            if L <= SINK + 1: return {"raw": [(k.cpu().clone(), v.cpu().clone()) for k, v in kv]}
            ids = info.get("input_ids") if isinstance(info, dict) else None; ids = list(range(L)) if ids is None else torch.as_tensor(ids).reshape(-1).tolist()[:L]; lev = self._levels(kv, ids) if self.lev is None else self.lev
            c = self._analyse(kv, L); T, r = c.shape; S, N = layout(T); ms = self.fine / 2; mean = (c.mean(0) / ms).round().clamp(-32767, 32767); x = c - mean * ms; a = x * self.mw; m = match((a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), S, N); del a, c
            _, q, odd = closed_loop(self.P, self.fine, self.trellis, m, N, torch.from_numpy(self.cls).to(self.device), lev, x=x); q, odd = (v.T.cpu().numpy().astype(np.int32) for v in (q, odd)); mean, m, lev = mean.cpu().numpy().astype(np.int64), m.cpu().numpy() + 1, lev.cpu().numpy().astype(np.int32)
        e = np.minimum(self.cls[:, None] + 2 * lev, NC - 1).astype(np.int32); low = LOWS[e]; h = q >> low; at_low = low > 0; lo = (q - (h << low))[at_low]; s = np.where(np.abs(h) <= 15, h + 15, ESC); lanes = int(min(2048, max(64, T // 8))); cls = e * 2 + odd; chunks, ev = [(lev, np.full(T, 2 * NC, np.int32))], []
        for i in range(self.block): chunks.append((s[i::self.block].reshape(-1), cls[i::self.block].reshape(-1))); ev.append(h[i::self.block][s[i::self.block] == ESC])          # position inside the block runs slowest
        states, words = rans_encode(chunks, self.freq, self.cum, lanes); ev = np.concatenate(ev).astype(np.int32); mv = np.abs(mean); mb = max(1, int(mv.max()).bit_length()); at = int(T).bit_length()
        parts = [np.array([MAGIC, L, lanes, len(words), len(ev), mb], np.int32).view(np.uint8), states.view(np.uint8), words.view(np.uint8), ev.view(np.uint8), pack_bits(mv, mb), pack_bits(mean < 0, 1), pack_bits(m.reshape(-1), at), pack_bits(lo, low[at_low])]
        return torch.from_numpy(np.concatenate(parts).copy())

    def decompress(self, compressed):
        if isinstance(compressed, dict): return [(k.to(self.device), v.to(self.device)) for k, v in compressed["raw"]]
        b = compressed.cpu().numpy(); pos = 24; magic, L, lanes, nw, ne, mb = np.frombuffer(b[:24].tobytes(), np.int32).tolist(); T, r = L - SINK, self.rank; S, N = layout(T); at = int(T).bit_length()
        if magic != MAGIC: raise ValueError("unknown format")

        def take(count, dtype=np.uint8): nonlocal pos; size = count * np.dtype(dtype).itemsize; v = np.frombuffer(b[pos:pos + size].tobytes(), dtype); pos += size; return v
        states, words, ev = take(lanes, np.uint32), take(nw, np.uint16), take(ne, np.int32); mean = unpack_bits(take((mb * r + 7) // 8), np.full(r, mb)); neg = unpack_bits(take((r + 7) // 8), np.ones(r, np.int64)); m = unpack_bits(take((2 * T * at + 7) // 8), np.full(2 * T, at)).reshape(T, 2) - 1
        dec = RansDecoder(states, words, self.freq, self.cum, self.lut); lev = dec.take(np.full(T, 2 * NC, np.int32)).astype(np.int32); e = np.minimum(self.cls[:, None] + 2 * lev, NC - 1).astype(np.int32); low = LOWS[e]; at_low = low > 0; w = low[at_low]; lo = np.zeros((r, T), np.int32); lo[at_low] = unpack_bits(take((int(w.sum()) + 7) // 8), w)
        nxt = np.array(NEXT, np.uint8); st = np.zeros((r // self.block, T), np.uint8); q, odd = np.empty((r, T), np.int32), np.empty((r, T), np.uint8); used = 0
        for i in range(self.block):
            o = st & 1; h = dec.take((e[i::self.block] * 2 + o).reshape(-1)).astype(np.int32).reshape(st.shape); esc = h == ESC; h -= 15; n = int(esc.sum())
            if n: h[esc] = ev[used:used + n]; used += n
            k = (h << low[i::self.block]) + lo[i::self.block]; q[i::self.block] = k; odd[i::self.block] = o; st = nxt[st, k & 1]
        dec.finish()
        with torch.inference_mode():
            dev = self.device; lv = torch.from_numpy(lev).to(dev).long(); v = torch.empty(T, r, device=dev); cl = torch.from_numpy(self.cls).to(dev)
            for a in range(0, T, 2048): b = min(T, a + 2048); v[a:b] = self.trellis.value(torch.from_numpy(q[:, a:b].T.copy()).to(dev).float(), torch.from_numpy(odd[:, a:b].T.copy()).to(dev), (cl + 2 * lv[a:b, None]).clamp_max(NC - 1)) * (self.fine * torch.exp2(-0.5 * lv[a:b, None].float()))
            y = closed_loop(self.P, self.fine, self.trellis, torch.from_numpy(m).to(dev), N, cl, lv, values=v); del v
            return self._synthesise(y + torch.from_numpy(np.where(neg > 0, -mean, mean)).to(dev).float() * (self.fine / 2), L)


LOWS = raw_low(np.arange(NC)).astype(np.int32)


def level_bits(prob):
    """prob [2 NC + 1, 32] -> code length of |k| per effective class and quantiser [NC, 2, 16]; classes with raw low bits are searched for distortion only"""
    b = -(prob / prob.sum(1, keepdim=True)).log2().float(); b = b[:2 * NC].view(NC, 2, 32)[:, :, 15:31]; return b * torch.from_numpy(LOWS == 0).to(b.device)[:, None, None]
