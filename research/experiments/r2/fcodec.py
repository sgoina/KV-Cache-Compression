"""KV cache codec for Qwen3-8B: linear transform over all 36 layers, closed-loop prediction in stages with codebooks, trellis-coded quantisation,
static rANS, one precision level per token.

compress:   K without RoPE and with its norm split off, V -> rows of 74016 numbers -> r coefficients on a fixed basis. The coefficients of a token are
            coded in stages. Prediction: a linear map of the previous token, the one before and one similar earlier token (already coded values only).
            After every stage the nearest entry of a codebook (key: the stages of this token decoded so far) adds its mean correction to the rest.
            Residual -> trellis-coded quantisation -> rANS -> one uint8 tensor. The step of a token is base * 2^(-level/2).
            - cfg share = 0: all tokens have the same step and the model is not run at all.
            - cfg share > 0: levels follow the squared gradient of the model's answer margins for generic quotation prompts about random snippets of the
              text. A question behind the text is neither known nor used. If the prompt itself ends with the generation header, tokens that the
              model's own continuation depends on get finer steps, never coarser ones.
            - cfg tail = {n, level, step, layers}: the last n tokens of whatever is in the cache get at least this level, no value gain, and the part of their
              values that the basis cannot hold is coded for some layers with one step per layer and head. Only the position counts. The model reads
              its task from the end of the cache, so errors there cost far more than anywhere else.
            Values are never moved towards an answer, and no answer tokens are stored.
decompress: the inverse. No model access. The first 3 tokens are the header of the chat template. Their K/V depend on nothing behind them, so
            the two usual headers (user, system) come from the assets. compress() compares; any other start is stored as it is.
All fixed parameters are generic: averages, ridge regression and k-means on our own calibration text."""
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

LAYERS, HEADS, DIM, SINK = 36, 8, 128, 3
GROUPS, GX, GN = 6, 12288, 48          # six 6-layer groups: 12288 K/V values + 48 key log-norms
PREC, LOW = 16, 1 << 16                # probability bits, lower bound of the rANS state
ESC = 31                               # symbols 0..30 are -15..15, 31 is an escape
STEPS = 1024                           # sequential coding steps per document (tokens are split into parallel segments)
# trellis: state -> next state for even / odd levels; odd states use the odd quantiser (values 0, +-1, +-3, ...), even states 0, +-2, +-4, ...
NEXT = ((0, 2), (5, 7), (1, 3), (6, 4), (2, 0), (4, 6), (3, 1), (7, 5))
MAGIC, TAIL = 6, 7
NC, LMIN, LMAX = 64, -8, 8             # variance classes (4 per octave), token levels (half octaves)
RAW_BITS = 36 * 2 * HEADS * DIM * 16          # per token in the original cache
HEADER, EOS = (151644, 77091), (151645, 151643)      # <|im_start|>assistant ; <|im_end|>, <|endoftext|>
ASK = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TURN = "<|im_end|>\n<|im_start|>user\n"
QUOTE = ('Question: Which words come right after "{}" in the text above? Reply with the exact words.', 'Continue this quotation from the text above, word for word: "{}"',
         'Find the passage "{}" in the text and copy what follows it.')
LOWS = np.clip(np.ceil((np.arange(NC) - 14) / 4 - 2.5), 0, 12).astype(np.int32)      # raw low bits of a level in class 4 log2(sigma / step) + 14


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
    def __init__(self, states, words, freq, cum, lut, prec=PREC):
        self.x = states.astype(np.uint64); self.w = np.concatenate((words.astype(np.uint64), np.zeros(1, np.uint64))); self.pos = 0; self.p = prec; self.f, self.c, self.lut = freq.reshape(-1).astype(np.uint64), cum.reshape(-1).astype(np.uint64), lut.reshape(-1)

    def take(self, cls):
        n, lanes = len(cls), len(self.x); sym = np.empty(n, np.uint8); mask, p, s16, low = np.uint64((1 << self.p) - 1), np.uint64(self.p), np.uint64(16), np.uint64(LOW)
        for a in range(0, n, lanes):
            k = cls[a:a + lanes].astype(np.int64); y = self.x[:len(k)]; slot = y & mask; s = self.lut[(k << self.p) + slot.astype(np.int64)]; sym[a:a + lanes] = s; j = (k << 5) + s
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
    """Levels k with value 2k (even states) or 2k - sign(k) (odd states) in units of the step, plus a centroid offset.

    off [NC, 2, 3]: offsets of |k| = 1, 2, 3+ per class and quantiser. bits [NC, 2, 16]: code length of |k| (sign included). lam: price of a bit."""
    def __init__(self, off, bits, lam, block):
        dev = off.device; n = off.size(0); self.block, self.ns = block, len(NEXT); self.off = torch.cat((torch.zeros(n, 2, 1, device=dev), off, off[:, :, 2:].expand(n, 2, 12)), 2).reshape(-1); self.cost = (bits * lam).reshape(-1); self.half = torch.tensor([0, 0, 16, 16], device=dev)
        if block % 4 or block > 32: raise ValueError("block")
        pre = [[(s, p) for s in range(self.ns) for p in (0, 1) if NEXT[s][p] == t] for t in range(self.ns)]                                                     # two predecessors (state, parity) per state
        four = [[(s0, [(s & 1) * 2 + p for s, p in ((s0, p0), (s1, p1), (s2, p2), (s3, p3))]) for s3, p3 in pre[t] for s2, p2 in pre[s3] for s1, p1 in pre[s2] for s0, p0 in pre[s1]] for t in range(self.ns)]      # 16 four-step paths per state
        self.src = torch.tensor([[a for a, _ in v] for v in four], device=dev); self.i01 = torch.tensor([[b[0] * 4 + b[1] for _, b in v] for v in four], device=dev); self.i23 = torch.tensor([[b[2] * 4 + b[3] for _, b in v] for v in four], device=dev)
        self.code = torch.tensor([a << 8 | b[0] << 6 | b[1] << 4 | b[2] << 2 | b[3] for v in four for a, b in v], device=dev); self.at = torch.arange(self.ns, device=dev) * 16; self.sh = torch.arange(block - 1, -1, -1, device=dev) * 2
        self.q = torch.tensor([0, 0, 1, 1], device=dev); self.p = torch.tensor([0, 1, 0, 1], device=dev); self.start = torch.full((self.ns,), 1e9, device=dev); self.start[0] = 0

    def value(self, k, odd, e):
        """signed levels, quantiser index and class [.., r] -> multiples of the token's step"""
        a = k.abs(); return (2 * a - odd * (a > 0) + self.off[e * 32 + odd.long() * 16 + a.clamp_max(15).long()]) * k.sign()

    def search(self, z, e):
        """z, e [B, r] -> signed levels and quantiser index minimising (z - value)^2 + lam * bits, blocks of directions are independent"""
        B = z.size(0); a = z.abs()[..., None]; q, p = self.q, self.p; base = e[..., None] * 32 + self.half; lo = 2 * (((a + q) * 0.5 - p) * 0.5).floor() + p; up = lo + 2; none = lo < 0; lo = lo.clamp_min(0)     # two nearest levels of each parity
        def price(k): i = base + k.clamp_max(15).long(); return (a - (2 * k - q * (k > 0) + self.off[i])).square() + self.cost[i]
        cl, cu = price(lo).masked_fill(none, 1e9), price(up); take = cu < cl; c = torch.where(take, cu, cl).view(B, -1, self.block // 4, 4, 4); k = torch.where(take, up, lo)
        m = (c[..., 0, :, None] + c[..., 1, None, :]).flatten(-2)[..., self.i01] + (c[..., 2, :, None] + c[..., 3, None, :]).flatten(-2)[..., self.i23]; J = self.start.expand(B, c.size(1), self.ns); H = None
        for x in m.unbind(2): J, w = (J[..., self.src] + x).min(-1); h = self.code[self.at + w]; H = h & 255 if H is None else H.gather(-1, h >> 8) << 8 | h & 255          # H: the four branch types per iteration, 2 bits each
        b = (H.gather(-1, J.argmin(-1, keepdim=True)) >> self.sh & 3).view(B, -1); return k.gather(-1, b[..., None])[..., 0] * torch.where(z < 0, -1, 1), b >> 1


def level_bits(prob):
    """prob [>= 2 NC, 32] -> code length of |k| per class and quantiser [NC, 2, 16]; classes with raw low bits are searched for distortion only"""
    b = -(prob / prob.sum(1, keepdim=True)).log2().float(); return b[:2 * NC].view(NC, 2, 32)[:, :, 15:31] * torch.from_numpy(LOWS == 0).to(b.device)[:, None, None]


# ------------------------------------------------------------------ geometry and prediction
def rope_tables(positions, device):
    inv = 1.0 / (1000000.0 ** (torch.arange(0, DIM, 2, dtype=torch.float32, device=device) / DIM)); a = positions.to(device).float()[:, None] * inv; a = torch.cat((a, a), -1); return a.cos(), a.sin()


def rotate(k, cos, sin): return k * cos + torch.cat((-k[..., 64:], k[..., :64]), -1) * sin


def layout(T):
    """parallel segments: (number of segments, tokens per segment)"""
    S = max(1, -(-T // STEPS)); return S, -(-T // S)


def match(a, S, N, k):
    """a [T, r] unit rows. The k most similar tokens with a smaller index inside their segment (gap > 2), for tokens 4.. of each segment; -1 = none."""
    T = len(a); idx = torch.arange(T, device=a.device) % N; m = torch.full((T, k), -1, dtype=torch.long, device=a.device)
    if T <= 4: return m
    for s in range(0, T, 2048): i = idx[s:s + 2048]; C = (a[s:s + 2048] @ a.T).float(); C.masked_fill_(idx[None] >= i[:, None] - 2, -2.0); m[s:s + 2048] = C.topk(k, 1).indices.masked_fill(i[:, None] < 4, -1)
    return m


class Predictor:
    """P [refs r, r]: linear prediction from the references scaled by mw. Stage j covers cut[j]..cut[j+1]; C[j] [K, cut[j+1]] are the centroids of the
    decoded, scaled leading coefficients, M[j] [K, r - cut[j+1]] the mean corrections of the coefficients behind them."""
    early = 0

    def __init__(self, P, C, M, cut, k, mw): self.P, self.C, self.M, self.cut, self.k, self.mw = P, C, M, list(cut), int(k), mw; self.half = [c.square().sum(1) for c in C]

    def run(self, u, steps, coder, late=None):
        z = u.flatten(1) @ self.P; out = []
        for j in range(len(self.cut) - 1):
            a, b = self.cut[j], self.cut[j + 1]; out.append(coder(j, a, b, z[:, a:b]))
            if j < len(self.C): z = torch.cat((z[:, :b], z[:, b:] + self.M[j][(2 * (torch.cat(out, 1) * self.mw[:b]) @ self.C[j].T - self.half[j]).argmax(1)]), 1)
        return out


def closed_loop(net, fine, trellis, N, cls, shift, m=None, x=None, values=None, limit=1 << 30):
    """x [T, r] coefficients -> (reconstruction, codes, quantiser index); or values [T, r] (decoded, in coefficient units) -> reconstruction.
    cls [r]: class of a direction at the step `fine`; shift [T]: quarter octaves by which the step of a token is below `fine`; m [T, k]: similar tokens.
    limit: directions from here on are only predicted (encoder choice, the stream format does not change)."""
    ref = x if x is not None else values; T, r = ref.shape; S = -(-T // N); dev = ref.device; k, early, mw = net.k, net.early, net.mw; pad = S * N - T; u = torch.zeros(N + 2, S, r, device=dev); valid = torch.ones(S * N, device=dev); valid[T:] = 0; Y, K = [], []
    if pad: ref = torch.cat((ref, ref.new_zeros(pad, r)))
    sh = torch.cat((shift, shift.new_zeros(pad))).view(S, N).T; step = token_step(fine, sh); ref = ref.view(S, N, r).transpose(0, 1); valid = valid.view(S, N).T[:, :, None]; f = torch.zeros(N + 2, S, device=dev); f[2:] = sh.float() / 8; row = torch.arange(S, device=dev)
    if early: E = torch.zeros(N, S, early, device=dev)
    else: j = torch.where(m < 0, 0, m); mi, ms = (torch.cat((v, v.new_zeros(pad, k))).view(S, N, k).transpose(0, 1) for v in (torch.where(m < 0, 0, j % N + 2), torch.where(m < 0, 0, j // N)))
    for n in range(N):
        st = step[n][:, None]; code = []
        if x is not None: e = (cls + sh[n][:, None]).clamp(0, NC - 1)

        def coder(j, a, b, p):
            if x is None: return p + ref[n][:, a:b]
            d = (ref[n][:, a:b] - p) / st
            if limit < b: d[:, max(0, limit - a):] = 0
            q, o = trellis.search(d, e[:, a:b]); code.append((q.to(torch.int16), o.to(torch.uint8))); return p + trellis.value(q, o, e[:, a:b]) * st

        def similar(y0):
            g = y0 * mw[:early]; g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-6) * valid[n]; E[n] = g
            if n < 4: i = torch.zeros(S, k, dtype=torch.long, device=dev)
            else: i = (g @ E[:n - 2].reshape(-1, early).T).topk(k, 1).indices + 2 * S
            return torch.cat((torch.stack((u[n + 1], u[n]), 1), u.view(-1, r)[i]), 1), torch.cat((f[n + 2][:, None], f[n + 1][:, None], f[n][:, None], f.view(-1)[i]), 1)
        if early: out = net.run(torch.stack((u[n + 1], u[n]), 1), torch.stack((f[n + 2], f[n + 1], f[n]), 1), coder, similar)
        else: i = mi[n] * S + ms[n]; out = net.run(torch.cat((torch.stack((u[n + 1], u[n]), 1), u.view(-1, r)[i]), 1), torch.cat((f[n + 2][:, None], f[n + 1][:, None], f[n][:, None], f.view(-1)[i]), 1), coder)
        y = torch.cat(out, 1); Y.append(y); u[n + 2] = y * mw * valid[n]
        if x is not None: K.append(tuple(torch.cat(v, 1) for v in zip(*code)))
    back = lambda v: torch.stack(v, 1).reshape(S * N, r)[:T]
    return back(Y) if x is None else (back(Y), back([v[0] for v in K]), back([v[1] for v in K]))


def token_step(fine, shift): return fine * torch.exp2(-0.25 * shift.float())


class KVCompressor:
    query_window = 1
    forced = None                      # calibration and tests only: (levels [T], base) used instead of the model passes

    def __init__(self, model, tokenizer, path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); dev = self.device; self.model, self.tokenizer, self.log = model, tokenizer, {}
        with torch.inference_mode(False), torch.no_grad():
            a = torch.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt"), map_location="cpu", weights_only=True); self.cfg = a["cfg"]
            self.l0, self.mu, self.prefix = a["l0"].to(dev).float(), a["mu"].to(dev).float(), a["prefix"].to(dev).reshape(-1, LAYERS, 2, HEADS, SINK, DIM); self.start = self.prefix[0]; self.nb = self.l0.exp2(); self.fine = float(a["fine"]); self.block = int(a["block"])
            q, s = matrix_decode(a["U"]); r = self.rank = q.size(0); W = self._blocks(a["W"].to(dev), a["W_scale"].to(dev)); wn = a["wn"].to(dev).float()
            U = q.to(dev).float() * s.to(dev).float()[:, None]; G = torch.zeros(r, r, device=dev, dtype=torch.float64)
            for i in range(0, U.size(1), 8192): u = U[:, i:i + 8192].double(); G += u @ u.T
            C = torch.linalg.inv(G).float(); Wi = torch.linalg.inv(W.double()).float(); self.A, self.D = [], []
            for g in range(GROUPS):
                u = U[:, g * (GX + GN):(g + 1) * (GX + GN)]; b = slice(g * 96, (g + 1) * 96); n = wn[g * 48:(g + 1) * 48]; v = u[:, :GX].reshape(r, 96, 128).transpose(0, 1)
                self.D.append(torch.cat((torch.bmm(v, Wi[b]).transpose(0, 1).reshape(r, GX), u[:, GX:] / n), 1).half()); self.A.append((C @ torch.cat((torch.bmm(v, W[b]).transpose(0, 1).reshape(r, GX), u[:, GX:] * n), 1)).half())
            del U, G, C, Wi, u, v
            self.cls = a["cls"].numpy().astype(np.int32); self.gcls = torch.from_numpy(self.cls).to(dev).long(); self.freq, self.cum, self.lut = tables(a["prob"].double().numpy()); self.mw = a["mw"].to(dev).float(); self.trellis = Trellis(a["off"].to(dev).float(), level_bits(a["prob"].to(dev)), float(a["lam"]), self.block)
            w = lambda v: self._weight(v, dev); self.net = Predictor(w(a["P"]).T.contiguous(), [w(v) for v in a["C"]], [w(v) for v in a["M"]], a["cut"], a["k"], self.mw)

    @staticmethod
    def _weight(v, dev):
        """entropy-coded matrix (one step per row, one scale per column) or plain tensor"""
        if isinstance(v, torch.Tensor): return v.to(dev).float()
        q, s = matrix_decode(v); q = q.to(dev).float() * s.to(dev).float()[:, None]; return q * v["col"].to(dev).float() if "col" in v else q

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

    def _group(self, y, g, L):
        """K/V of the six layers of group g from coefficients y [>= L - 3, r]. cfg vgain: constant factor on the centred values; the reconstruction loses strength
        in every direction that is not kept, and the model reads that as weaker evidence (experiments R2-72, R2-73). Keys keep their norm by construction."""
        kv = [[torch.empty(1, HEADS, L, DIM, dtype=torch.bfloat16, device=self.device) for _ in range(2)] for _ in range(6)]; D = self.D[g].float(); mu, l0 = self.mu[6 * g:6 * g + 6], self.l0[6 * g:6 * g + 6]
        for j in range(6): kv[j][0][0, :, :SINK] = self.start[6 * g + j, 0]; kv[j][1][0, :, :SINK] = self.start[6 * g + j, 1]
        for s in range(SINK, L, 1024):
            e = min(L, s + 1024); n = e - s; cos, sin = rope_tables(torch.arange(s, e), self.device); z = y[s - SINK:e - SINK] @ D; x = z[:, :GX].view(n, 6, 2, HEADS, DIM); x[:, :, 1] *= torch.where(torch.arange(s, e, device=self.device) >= L - self._tail(L), 1.0, self.cfg.get("vgain", 1.0))[:, None, None, None]; x = x + mu; ln = (z[:, GX:].view(n, 6, HEADS) + l0).exp2(); k = x[:, :, 0]; k = k / k.square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt() * ln[..., None]
            for j in range(6): kv[j][0][0, :, s:e] = rotate(k[:, j].transpose(0, 1), cos, sin).bfloat16(); kv[j][1][0, :, s:e] = x[:, j, 1].transpose(0, 1).bfloat16()
        return [tuple(p) for p in kv]

    # -------------------------------------------------------------- start of the prompt
    def _head(self, kv):
        """index of the stored header that equals the first tokens up to rounding (another GPU gives about 1%), else their K/V as bytes"""
        x = torch.stack([torch.stack((k[0, :, :SINK], v[0, :, :SINK])) for k, v in kv]).to(self.device); n = lambda t: t.float().square().sum((0, 1, 2, 4)).sqrt()
        for i, p in enumerate(self.prefix):
            if bool((n(x.float() - p.float()) <= 0.1 * n(p)).all()): return i, None
        return len(self.prefix), x.bfloat16().cpu().contiguous().view(torch.uint8).numpy().reshape(-1)

    # -------------------------------------------------------------- end of the prompt
    def _tail(self, L): t = self.cfg.get("tail"); return min(int(t["n"]), L - SINK) if t else 0

    def _tail_values(self, y, L):
        """values of the last tokens in the refined layers, float32 [layers, 8, n, 128], before their residual is added; same code in both directions"""
        n = self._tail(L); lo, hi = self.cfg["tail"]["layers"]; out = []
        for g in range(lo // 6, (hi - 1) // 6 + 1): v = (y[-n:] @ self.D[g].float())[:, :GX].view(n, 6, 2, HEADS, DIM)[:, :, 1] + self.mu[6 * g:6 * g + 6, 1]; out += [v[:, i - 6 * g].transpose(0, 1) for i in range(max(lo, 6 * g), min(hi, 6 * g + 6))]
        return torch.stack(out)

    def _tail_write(self, kv, y, L):
        n = self._tail(L); lo, hi = self.cfg["tail"]["layers"]; d = torch.stack([kv[i][1][0, :, L - n:].to(self.device).float() for i in range(lo, hi)]) - self._tail_values(y, L)
        c = (4 * d.square().mean((2, 3)).clamp_min(1e-12).log2() / 2).round().clamp(-128, 127) + 128; q = (d / self._tail_step(c)).round().clamp(-32767, 32767).cpu().numpy().astype(np.int32).reshape(-1); s = np.where(np.abs(q) <= 15, q + 15, ESC); hist = np.bincount(s, minlength=32).astype(np.uint32); ev = q[s == ESC]
        f, cum, _ = tables(hist[None].astype(np.float64)); states, words = rans_encode([(s, np.zeros(len(s), np.int32))], f, cum, 128)
        return np.concatenate([np.array([len(words), len(ev)], np.int32).view(np.uint8), c.cpu().numpy().astype(np.uint8).reshape(-1), hist.view(np.uint8), states.view(np.uint8), words.view(np.uint8), ev.view(np.uint8)])

    def _tail_step(self, c): return (torch.exp2((c.float() - 128) / 4) * self.cfg["tail"]["step"])[:, :, None, None]

    def _tail_read(self, b, y, L):
        n = self._tail(L); lo, hi = self.cfg["tail"]["layers"]; pos = 0

        def take(count, dtype): nonlocal pos; size = count * np.dtype(dtype).itemsize; v = np.frombuffer(b[pos:pos + size].tobytes(), dtype); pos += size; return v
        nw, ne = take(2, np.int32).tolist(); c = torch.from_numpy(take((hi - lo) * HEADS, np.uint8).copy()).to(self.device).view(hi - lo, HEADS); f, cum, lut = tables(take(32, np.uint32)[None].astype(np.float64)); dec = RansDecoder(take(128, np.uint32), take(nw, np.uint16), f, cum, lut); ev = take(ne, np.int32)
        q = dec.take(np.zeros((hi - lo) * HEADS * n * DIM, np.int32)).astype(np.int32); dec.finish(); q[q == ESC] = ev + 15 if ne else 0; q -= 15
        if pos != len(b): raise ValueError("corrupt stream")
        return self._tail_values(y, L) + torch.from_numpy(q).to(self.device).float().view(hi - lo, HEADS, n, DIM) * self._tail_step(c)

    # -------------------------------------------------------------- model passes (compress only)
    @staticmethod
    def _call(module, x):
        """module(x); weights created in inference mode are copied first because autograd cannot use them"""
        if torch.is_grad_enabled() and any(p.is_inference() for p in module.parameters()): return torch.func.functional_call(module, {n: p.clone() for n, p in module.named_parameters()}, (x,))
        return module(x)

    def _layer(self, layer, x, cos, sin, keys, values, mask):
        """one decoder layer on new tokens x [1, n, 4096]; keys / values: lists of cached parts [1, 8, *, 128]"""
        a = layer.self_attn; n = x.size(1); f = self._call; h = f(layer.input_layernorm, x); q = f(a.q_norm, f(a.q_proj, h).view(1, n, 32, DIM)).transpose(1, 2); k = f(a.k_norm, f(a.k_proj, h).view(1, n, HEADS, DIM)).transpose(1, 2); v = f(a.v_proj, h).view(1, n, HEADS, DIM).transpose(1, 2)
        q, k = rotate(q, cos, sin).reshape(1, HEADS, 4 * n, DIM), rotate(k, cos, sin); y = F.scaled_dot_product_attention(q, torch.cat((*keys, k), 2), torch.cat((*values, v), 2), attn_mask=mask).reshape(1, 32, n, DIM).transpose(1, 2).reshape(1, n, 32 * DIM)
        x = x + f(a.o_proj, y); return x + f(layer.mlp, f(layer.post_attention_layernorm, x)), k, v

    def _setup(self, at, n):
        """rotary tables and causal mask (four query heads per key head) for n tokens behind a cache of length at"""
        dev = self.device; cos, sin = (c.to(self.model.dtype) for c in rope_tables(torch.arange(at, at + n), dev)); mask = None
        if n > 1: mask = torch.ones(n, at + n, dtype=torch.bool, device=dev); mask[:, at:] = torch.ones(n, n, dtype=torch.bool, device=dev).tril(); mask = mask.repeat(4, 1)
        return cos, sin, mask

    def _logits(self, x): return self._call(self.model.lm_head, self._call(self.model.model.norm, x))[0].float()

    def _continue(self, kv, at, token, cap):
        """greedy continuation: `token` is fed at position `at` behind the first `at` cached tokens"""
        m = self.model.model; new = [([], []) for _ in range(LAYERS)]; out = []
        while len(out) < cap:
            x = m.embed_tokens(torch.tensor([[token]], device=self.device)); cos, sin, mask = self._setup(at + len(out), 1)
            for i in range(LAYERS): nk, nv = new[i]; x, k, v = self._layer(m.layers[i], x, cos, sin, [kv[i][0][:, :, :at], *nk], [kv[i][1][:, :, :at], *nv], mask); new[i] = ([torch.cat((*nk, k), 2)], [torch.cat((*nv, v), 2)])
            token = int(self._logits(x)[-1].argmax()); out.append(token)
            if token in EOS: break
        return out

    def _gradient(self, kv, at, tokens, keep, target, rng):
        """squared gradient of the answer margins per cached token 3..at-1, measured in coefficient space; random signs over the answer positions"""
        m = self.model.model; dev = self.device; cos, sin, mask = self._setup(at, len(tokens)); c0, s0 = rope_tables(torch.arange(SINK, at), dev); target = torch.tensor(target, device=dev); keep = torch.tensor(keep, device=dev); inputs = []; T = at - SINK
        with torch.no_grad():
            x = m.embed_tokens(torch.tensor([tokens], device=dev))
            for i in range(LAYERS): inputs.append(x); x, _, _ = self._layer(m.layers[i], x, cos, sin, [kv[i][0][:, :, :at]], [kv[i][1][:, :, :at]], mask)
        with torch.enable_grad():
            leaf = x.detach().clone().requires_grad_(); z = self._logits(leaf[:, keep]); lp = z.log_softmax(-1).gather(1, target[:, None])[:, 0]; margin = lp - (z.scatter(1, target[:, None], -torch.inf).logsumexp(-1) - z.logsumexp(-1))
            sign = torch.tensor([rng.choice((-1.0, 1.0)) for _ in range(len(target))], device=dev); back = torch.autograd.grad((sign * margin / margin.detach().abs().clamp_min(1.0)).sum() / len(margin) ** 0.5, leaf)[0]
        out = 0
        for i in range(LAYERS - 1, -1, -1):
            with torch.enable_grad():
                leaf = inputs.pop().detach().clone().requires_grad_(); key, value = (t[:, :, :at].detach().to(dev).clone().requires_grad_() for t in kv[i]); y, _, _ = self._layer(m.layers[i], leaf, cos, sin, [key], [value], mask); back, gk, gv = torch.autograd.grad(y, (leaf, key, value), grad_outputs=back)
            with torch.no_grad():
                g, j = divmod(i, 6); k, q = (rotate(t[0, :, SINK:].float(), c0, -s0) for t in (key.detach(), gk)); n2 = k.square().sum(-1, keepdim=True).clamp_min(1e-6); dot = (q * k).sum(-1, keepdim=True); a = (q - k * dot / n2) * (n2 / DIM).sqrt() / self.nb[i][:, None, None]; D = self.D[g].float()
                out = out + torch.cat((a.transpose(0, 1).reshape(T, 1024), gv[0, :, SINK:].float().transpose(0, 1).reshape(T, 1024)), 1) @ D[:, j * 2048:(j + 1) * 2048].T + (dot[..., 0].T * math.log(2)) @ D[:, GX + 8 * j:GX + 8 * j + 8].T
        w = out.square().sum(1); return w / w.mean().clamp_min(1e-30)

    def _quotes(self, ids, rng, inside, count=8, snippet=8, answer=16):
        """a suffix that asks for quotations from random places of the text; positions and tokens of the expected answers"""
        enc = lambda t: self.tokenizer.encode(t, add_special_tokens=False); suf, keep, target = [], [], []; lo, hi = 20, len(ids) - snippet - answer - 12
        for j in range(count):
            at = int(lo + (hi - lo) * (j + rng.random()) / count); words = self.tokenizer.decode(ids[at:at + snippet]).strip(); a = ids[at + snippet:at + snippet + answer]
            suf += enc((TURN if j or inside else "\n\n") + rng.choice(QUOTE).format(words) + ASK); keep += range(len(suf) - 1, len(suf) - 1 + len(a)); suf += a; target += a
        return suf, keep, target

    # -------------------------------------------------------------- precision
    @staticmethod
    def _asks(ids):
        """True if the prompt ends in the generation header, i.e. the next token is the first answer token"""
        at = max((i for i, t in enumerate(ids) if t == HEADER[0]), default=-1); return 0 <= at < len(ids) - 1 and ids[at + 1] == HEADER[1] and len(ids) - at < 256

    def _generic(self, kv, ids, rng, inside):
        w = 0
        for _ in range(self.cfg["groups"]): w = w + (self._gradient(kv, len(ids), *self._quotes(ids, rng, inside), rng) + 1e-3).log()
        return w / self.cfg["groups"]

    def _rank(self, w, share, gain):
        """log weights -> levels: the `share` most sensitive tokens get finer steps"""
        return ((w - w.quantile(1 - share)) * gain / math.log(2)).round().clamp(0, LMAX).long()

    def _plan(self, kv, ids):
        """-> (levels [T], base, mode)"""
        c = self.cfg; T = len(ids) - SINK; base = next((b for n, b in c.get("bases", ()) if len(ids) <= n), c["base"])          # longer documents may use a finer step
        if self.forced is not None: return self.forced[0].to(self.device).long(), int(self.forced[1]), 0
        if self.model is None or T < 200 or not c["share"]: return torch.zeros(T, dtype=torch.long, device=self.device), base, 0
        rng = random.Random(len(ids)); asks = self._asks(ids); lev = self._rank(self._generic(kv, ids, rng, asks), c["share"], c["gain"])
        if not asks: return lev, base, 0
        at = len(ids) - 1; out = self._continue(kv, at, ids[-1], c["cap"]); seq = [ids[-1]] + out[:-1]; own = 0
        for _ in range(c["sketches"]): own = own + self._gradient(kv, at, seq, list(range(len(seq))), out, rng) / c["sketches"]
        return torch.maximum(lev, self._rank((torch.cat((own, own[-1:])) + 1e-7).log(), c["own_share"], c["own_gain"])), base, 1

    # -------------------------------------------------------------- interface
    def _code(self, x, m, N, lev, base):
        """closed loop at one base step: (reconstruction including the document mean, codes, quantiser index, integer mean)"""
        ms = self.fine * 2 ** (base / 4) / 2; mean = (x.mean(0) / ms).round().clamp(-32767, 32767); y, q, odd = closed_loop(self.net, self.fine, self.trellis, N, self.gcls, 2 * lev - base, m=m, x=x - mean * ms, limit=self.cfg.get("limit", 1 << 30)); return y + mean * ms, q, odd, mean

    def _relief(self, x, m, N, base):
        """cfg usual > 0: extra levels for a document that is unusually cheap. Lists of random codes or repeated words carry their information in small differences
        and are damaged first. The document is coded once with equal precision; `usual` is the compression ratio of ordinary text at base 0, every quarter octave of
        the step is worth a factor of 1.31, and the excess is answered `slope` times: level = slope * log(ratio / usual) / log(1.72). Never coarser."""
        usual = self.cfg.get("usual", 0); T = len(x)
        if not usual: return 0
        lev = torch.zeros(T, dtype=torch.long, device=self.device); _, q, odd, _ = self._code(x, m, N, lev, base); b = -torch.from_numpy(self.freq).to(self.device).float().div(1 << PREC).log2(); e = (self.gcls - base).clamp(0, NC - 1); w = torch.from_numpy(LOWS).to(self.device).long()[e]; bits = 0.0
        for a in range(0, T, 2048): h = q[a:a + 2048].int() >> w; s = torch.where(h.abs() <= 15, h + 15, ESC); bits += (b[e * 2 + odd[a:a + 2048].long(), s] + w + 32.0 * (s == ESC)).double().sum().item()
        return min(LMAX, max(0, round(self.cfg["slope"] * math.log(RAW_BITS * T / bits / (usual * 1.31 ** base)) / math.log(1.72))))

    def _match(self, x, S, N):
        if self.net.early: return None
        a = (x - x.mean(0)) * self.mw; return match((a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(), S, N, self.net.k)

    def compress(self, kv, queries, info):
        with torch.inference_mode(False), torch.no_grad():
            L = kv[0][0].size(2)
            if L <= SINK + 1: return {"raw": [(k.cpu().clone(), v.cpu().clone()) for k, v in kv]}
            ids = info.get("input_ids") if isinstance(info, dict) else None; ids = list(range(L)) if ids is None else torch.as_tensor(ids).reshape(-1).tolist()[:L]
            x = self._analyse(kv, L); S, N = layout(len(x)); m = self._match(x, S, N)
            try: lev, base, mode = self._plan(kv, ids)
            except RuntimeError as e: self.log = dict(error=repr(e)); torch.cuda.empty_cache(); lev, base, mode = torch.zeros(len(x), dtype=torch.long, device=self.device), self.cfg["safe"], 0      # uniform precision without model passes
            lev = lev.clamp_min(self._relief(x, m, N, base)); n = self._tail(L)
            if n: lev[-n:] = lev[-n:].clamp_min(int(self.cfg["tail"]["level"]))
            y, q, odd, mean = self._code(x, m, N, lev, base); del x; tail = self._tail_write(kv, y, L) if n else None; del y
            q, odd = (v.T.cpu().numpy().astype(np.int32) for v in (q, odd)); mean, m, lev = mean.cpu().numpy().astype(np.int64), None if m is None else m.cpu().numpy() + 1, lev.cpu().numpy().astype(np.int32)
        self.log.update(base=base, mode=mode, levels=np.bincount(lev - LMIN, minlength=LMAX - LMIN + 1).tolist()); return self._write(L, base, mode, lev, q, odd, mean, m, tail, *self._head(kv))

    def _write(self, L, base, mode, lev, q, odd, mean, m, tail=None, head=0, start=None):
        T = L - SINK; e = np.clip(self.cls[:, None] + 2 * lev - base, 0, NC - 1).astype(np.int32); low = LOWS[e]; h = q >> low; at_low = low > 0; lo = (q - (h << low))[at_low]; s = np.where(np.abs(h) <= 15, h + 15, ESC); lanes = int(min(2048, max(64, T // 16))); cls = e * 2 + odd; chunks, ev = [(lev - LMIN, np.full(T, 2 * NC + mode, np.int32))], []
        for i in range(self.block): chunks.append((s[i::self.block].reshape(-1), cls[i::self.block].reshape(-1))); ev.append(h[i::self.block][s[i::self.block] == ESC])          # position inside the block runs slowest
        states, words = rans_encode(chunks, self.freq, self.cum, lanes); ev = np.concatenate(ev).astype(np.int32); mv = np.abs(mean); mb = max(1, int(mv.max()).bit_length()); at = int(T).bit_length()
        parts = [np.array([MAGIC if tail is None else TAIL, L, lanes, len(words), len(ev), mb, base, mode + 2 * head], np.int32).view(np.uint8), states.view(np.uint8), words.view(np.uint8), ev.view(np.uint8), pack_bits(mv, mb), pack_bits(mean < 0, 1), *([] if m is None else [pack_bits(m.reshape(-1), at)]), pack_bits(lo, low[at_low]), *([] if tail is None else [tail]), *([] if start is None else [start])]
        return torch.from_numpy(np.concatenate(parts).copy())

    def _read(self, b):
        pos = 32; magic, L, lanes, nw, ne, mb, base, mode = np.frombuffer(b[:32].tobytes(), np.int32).tolist(); T, r = L - SINK, self.rank; at = int(T).bit_length(); head, mode = divmod(mode, 2)
        if magic != (TAIL if self._tail(L) else MAGIC): raise ValueError("unknown format")
        if head < len(self.prefix): self.start = self.prefix[head]
        else: size = LAYERS * 2 * HEADS * SINK * DIM * 2; self.start = torch.from_numpy(b[-size:].copy()).view(torch.bfloat16).view(LAYERS, 2, HEADS, SINK, DIM).to(self.device); b = b[:-size]

        def take(count, dtype=np.uint8): nonlocal pos; size = count * np.dtype(dtype).itemsize; v = np.frombuffer(b[pos:pos + size].tobytes(), dtype); pos += size; return v
        states, words, ev = take(lanes, np.uint32), take(nw, np.uint16), take(ne, np.int32); mean = unpack_bits(take((mb * r + 7) // 8), np.full(r, mb)); neg = unpack_bits(take((r + 7) // 8), np.ones(r, np.int64)); k = self.net.k; m = None if self.net.early else unpack_bits(take((k * T * at + 7) // 8), np.full(k * T, at)).reshape(T, k) - 1
        dec = RansDecoder(states, words, self.freq, self.cum, self.lut); lev = dec.take(np.full(T, 2 * NC + mode, np.int32)).astype(np.int32) + LMIN; e = np.clip(self.cls[:, None] + 2 * lev - base, 0, NC - 1).astype(np.int32); low = LOWS[e]; at_low = low > 0; w = low[at_low]; lo = np.zeros((r, T), np.int32); lo[at_low] = unpack_bits(take((int(w.sum()) + 7) // 8), w)
        nxt = np.array(NEXT, np.uint8); st = np.zeros((r // self.block, T), np.uint8); q, odd = np.empty((r, T), np.int32), np.empty((r, T), np.uint8); used = 0
        for i in range(self.block):
            o = st & 1; h = dec.take((e[i::self.block] * 2 + o).reshape(-1)).astype(np.int32).reshape(st.shape); esc = h == ESC; h -= 15; n = int(esc.sum())
            if n: h[esc] = ev[used:used + n]; used += n
            k = (h << low[i::self.block]) + lo[i::self.block]; q[i::self.block] = k; odd[i::self.block] = o; st = nxt[st, k & 1]
        dec.finish(); self._rest = b[pos:]; return L, base, lev, q, odd, np.where(neg > 0, -mean, mean), m

    def _restore(self, b):
        """coefficients [T, r], equal to the reconstruction of the encoder"""
        L, base, lev, q, odd, mean, m = self._read(b); T, r = L - SINK, self.rank; dev = self.device; shift = 2 * torch.from_numpy(lev).to(dev).long() - base; v = torch.empty(T, r, device=dev); st = token_step(self.fine, shift)
        for a in range(0, T, 2048): b = min(T, a + 2048); v[a:b] = self.trellis.value(torch.from_numpy(q[:, a:b].T.copy()).to(dev).float(), torch.from_numpy(odd[:, a:b].T.copy()).to(dev), (self.gcls + shift[a:b, None]).clamp(0, NC - 1)) * st[a:b, None]
        return closed_loop(self.net, self.fine, self.trellis, layout(T)[1], self.gcls, shift, m=None if m is None else torch.from_numpy(m).to(dev), values=v) + torch.from_numpy(mean).to(dev).float() * (self.fine * 2 ** (base / 4) / 2), L

    def decompress(self, compressed):
        if isinstance(compressed, dict): return [(k.to(self.device), v.to(self.device)) for k, v in compressed["raw"]]
        with torch.inference_mode():
            y, L = self._restore(compressed.cpu().numpy()); kv = [p for g in range(GROUPS) for p in self._group(y, g, L)]; n = self._tail(L)
            if n:
                for i, v in enumerate(self._tail_read(self._rest, y, L), self.cfg["tail"]["layers"][0]): kv[i][1][0, :, L - n:] = v.bfloat16()
            return kv
