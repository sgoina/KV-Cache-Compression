"""KV cache codec for Qwen3-8B: one transform over all 36 layers, closed-loop linear prediction, static-table rANS.

compress:   K without RoPE and with its norm split off, V -> rows of 74016 numbers -> 'rank' coefficients on a fixed basis
            -> prediction from two previous and two matched earlier tokens -> uniform quantisation -> rANS.
decompress: the inverse; no model access. The first 3 tokens (chat template) are constant and come from the assets.
All fixed parameters are generic and were fitted on our own calibration text."""
import os

import numpy as np
import torch

LAYERS, HEADS, DIM, SINK = 36, 8, 128, 3
GROUPS, GX, GN = 6, 12288, 48          # six 6-layer groups: 12288 K/V values + 48 key log-norms
PREC, LOW = 14, 1 << 16                # probability bits, lower bound of the rANS state
ESC = 31                               # symbols 0..30 are -15..15, 31 is an escape
MAGIC = 1


# ------------------------------------------------------------------ entropy coding (integers only, NumPy)
def rans_encode(sym, cls, freq, cum, lanes):
    """sym, cls: 1-D arrays of equal length. Step i handles symbols i*lanes .. (i+1)*lanes-1. Returns (states uint32, words uint16)."""
    n = len(sym); steps = -(-n // lanes); x = np.full(lanes, LOW, np.uint64); out = []
    flat = cls.astype(np.int64) * 32 + sym; f_all = freq.reshape(-1).astype(np.uint64)[flat]; c_all = cum.reshape(-1).astype(np.uint64)[flat]
    shift = np.uint64(32 - PREC); p = np.uint64(PREC); s16 = np.uint64(16)
    for i in range(steps - 1, -1, -1):
        f = f_all[i * lanes:(i + 1) * lanes]; c = c_all[i * lanes:(i + 1) * lanes]; m = len(f); y = x[:m]
        big = np.flatnonzero(y >= (f << shift))
        if big.size: out.append((y[big[::-1]] & np.uint64(0xFFFF)).astype(np.uint16)); y[big] >>= s16
        q, r = np.divmod(y, f); x[:m] = (q << p) + r + c
    words = np.concatenate(out)[::-1] if out else np.zeros(0, np.uint16)
    return x.astype(np.uint32), np.ascontiguousarray(words)


def rans_decode(states, words, cls, freq, cum, lut, n):
    lanes = len(states); x = states.astype(np.uint64); sym = np.empty(n, np.uint8); pos = 0; mask = np.uint64((1 << PREC) - 1); p = np.uint64(PREC); s16 = np.uint64(16)
    w = np.concatenate((words.astype(np.uint64), np.zeros(1, np.uint64))); f32 = freq.reshape(-1).astype(np.uint64); c32 = cum.reshape(-1).astype(np.uint64); lut = lut.reshape(-1); low = np.uint64(LOW)
    for a in range(0, n, lanes):
        b = min(n, a + lanes); y = x[:b - a]; k = cls[a:b].astype(np.int64); slot = y & mask; s = lut[(k << PREC) + slot.astype(np.int64)]; sym[a:b] = s; j = (k << 5) + s
        y = f32[j] * (y >> p) + slot - c32[j]; small = np.flatnonzero(y < low)
        if small.size: y[small] = (y[small] << s16) | w[pos:pos + small.size]; pos += small.size
        x[:b - a] = y
    if pos != len(words): raise ValueError("corrupt stream")
    return sym


def tables(prob):
    """float probabilities [C, 32] -> integer frequencies with sum 2^PREC, every symbol codable"""
    f = np.maximum(1, np.floor(prob / prob.sum(1, keepdims=True) * ((1 << PREC) - 32)).astype(np.int64)); f[np.arange(len(f)), f.argmax(1)] += (1 << PREC) - f.sum(1)
    cum = np.concatenate((np.zeros((len(f), 1), np.int64), f.cumsum(1)[:, :-1]), 1); lut = np.stack([np.repeat(np.arange(32, dtype=np.uint8), r) for r in f]); return f, cum, lut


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
    n, m, blk = d["shape"]; f, cum, lut = tables(d["prob"].double().numpy()); cls = np.repeat(d["cls"].numpy().reshape(n, -1), blk, 1)[:, :m].reshape(-1)
    q = rans_decode(d["states"].numpy(), d["words"].numpy(), cls, f, cum, lut, n * m).astype(np.int16) - 15; low = d["low"].numpy().astype(np.int16)[cls]; at = np.flatnonzero(low); w = low[at]; q[at] = (q[at] << w) + unpack_bits(d["raw"].numpy(), w).astype(np.int16)
    return torch.from_numpy(q.reshape(n, m)), d["step"]


# ------------------------------------------------------------------ geometry
def rope_tables(positions, device):
    inv = 1.0 / (1000000.0 ** (torch.arange(0, DIM, 2, dtype=torch.float32, device=device) / DIM)); a = positions.to(device).float()[:, None] * inv; a = torch.cat((a, a), -1); return a.cos(), a.sin()


def rotate(k, cos, sin): return k * cos + torch.cat((-k[..., 64:], k[..., :64]), -1) * sin


class KVCompressor:
    query_window = 1

    def __init__(self, model, tokenizer, path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); dev = self.device
        with torch.inference_mode(False), torch.no_grad():
            a = torch.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.pt"), map_location="cpu", weights_only=True)
            self.l0, self.mu, self.prefix = a["l0"].to(dev).float(), a["mu"].to(dev).float(), a["prefix"].to(dev); self.nb = self.l0.exp2(); self.step = float(a["step"])
            q, s = matrix_decode(a["U"]); r = self.rank = q.size(0); W = self._blocks(a["W"].to(dev), a["W_scale"].to(dev)); wn = a["wn"].to(dev).float()
            U = q.to(dev).float() * s.to(dev).float()[:, None]; G = torch.zeros(r, r, device=dev, dtype=torch.float64)
            for i in range(0, U.size(1), 8192): u = U[:, i:i + 8192].double(); G += u @ u.T
            C = torch.linalg.inv(G).float(); Wi = torch.linalg.inv(W.double()).float(); self.A, self.D = [], []
            for g in range(GROUPS):
                u = U[:, g * (GX + GN):(g + 1) * (GX + GN)]; b = slice(g * 96, (g + 1) * 96); n = wn[g * 48:(g + 1) * 48]; v = u[:, :GX].reshape(r, 96, 128).transpose(0, 1)
                self.D.append(torch.cat((torch.bmm(v, Wi[b]).transpose(0, 1).reshape(r, GX), u[:, GX:] / n), 1).half()); self.A.append((C @ torch.cat((torch.bmm(v, W[b]).transpose(0, 1).reshape(r, GX), u[:, GX:] * n), 1)).half())
            del U, G, C, Wi
            q, s = matrix_decode(a["P"]); self.P = q.to(dev).float() * s.to(dev).float()[:, None] * a["P_col"].to(dev).float()[None]
            self.cls = a["cls"].numpy().astype(np.int64); self.low = a["low"].numpy().astype(np.int64); f, c, lut = tables(a["prob"].double().numpy()); self.freq, self.cum, self.lut = f, c, lut
            self.rec, self.th, self.mw = a["rec"].to(dev).float(), a["th"].to(dev).float(), a["mw"].to(dev).float()                  # per direction: centroid offsets and thresholds of |k| = 1, 2, 3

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

    # -------------------------------------------------------------- prediction and quantisation
    def _matches(self, x):
        T = len(x); a = x * self.mw; a = (a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)).half(); m = torch.zeros(T, 2, dtype=torch.long, device=x.device)
        for s in range(0, T, 2048):
            S = (a[s:s + 2048] @ a.T).float(); i = torch.arange(s, min(T, s + 2048), device=x.device); S.masked_fill_(torch.arange(T, device=x.device)[None] >= (i - 2).clamp_min(1)[:, None], -2.0); m[s:s + 2048] = S.topk(2, 1).indices if T > 1 else 0
        return m * (torch.arange(T, device=x.device)[:, None] >= 4)

    def _restore(self, k):
        """integer codes [r] -> multiples of the step; rec holds the class centroid offsets of |k| = 1, 2, 3+"""
        a = k.abs(); return k.sign() * (a + self.rec.gather(1, (a.clamp(1, 3) - 1).long()[:, None])[:, 0]) * (a > 0)

    def _quantise(self, z):
        """class thresholds for |k| = 1, 2, 3, uniform cells above"""
        a = z.abs(); k = (a > self.th[:, 0]).float() + (a > self.th[:, 1]) + (a > self.th[:, 2]); return torch.where(a >= 3.6, (a + 0.4).floor(), k) * z.sign()

    def _loop(self, m, x=None, codes=None):
        T, r = (x if x is not None else codes).shape; y = torch.zeros(T + 2, r, device=self.device); q = torch.empty(T, r, dtype=torch.int16, device=self.device) if x is not None else None; P, step = self.P, self.step; m = (m + 2).tolist()
        for t in range(T):
            p = P @ torch.cat((y[t + 1], y[t], y[m[t][0]], y[m[t][1]]))
            if x is not None: k = self._quantise((x[t] - p) / step); q[t] = k.to(torch.int16)
            else: k = codes[t].float()
            y[t + 2] = p + self._restore(k) * step
        return y[2:], q

    # -------------------------------------------------------------- interface
    def compress(self, kv, queries, info):
        with torch.inference_mode():
            L = kv[0][0].size(2)
            if L <= SINK + 1: return {"raw": [(k.cpu().clone(), v.cpu().clone()) for k, v in kv]}
            c = self._analyse(kv, L); T, r = c.shape; ms = self.step / 4; mean = (c.mean(0) / ms).round().clamp(-32767, 32767); x = c - mean * ms; m = self._matches(x); _, q = self._loop(m, x=x)
            q = q.T.cpu().numpy().astype(np.int64)                                     # [r, T]
        low = self.low[:, None]; h = q >> low; lo = (q - (h << low)).reshape(-1); lanes = int(min(2048, max(64, T // 8))); s = np.where(np.abs(h) <= 15, h + 15, ESC).reshape(-1); esc = np.flatnonzero(s == ESC); cls = np.repeat(self.cls, T)
        states, words = rans_encode(s, cls, self.freq, self.cum, lanes); wid = np.repeat(self.low, T); mv = np.abs(mean.cpu().numpy().astype(np.int64)); mw = np.zeros(1, np.int64) + max(1, int(mv.max()).bit_length()); sg = (mean.cpu().numpy() < 0).astype(np.int64); at = max(1, int(T - 1).bit_length())
        parts = [np.array([MAGIC, L, lanes, len(words), len(esc), int(mw[0])], np.int32).view(np.uint8), states.view(np.uint8), words.view(np.uint8), esc.astype(np.uint32).view(np.uint8), h.reshape(-1)[esc].astype(np.int32).view(np.uint8),
                 pack_bits(mv, int(mw[0])), pack_bits(sg, 1), pack_bits(m.cpu().numpy().reshape(-1), at), pack_bits(lo, wid)]
        return torch.from_numpy(np.concatenate(parts).copy())

    def decompress(self, compressed):
        if isinstance(compressed, dict): return [(k.to(self.device), v.to(self.device)) for k, v in compressed["raw"]]
        b = compressed.cpu().numpy(); pos = 24; _, L, lanes, nw, ne, mb = np.frombuffer(b[:24].tobytes(), np.int32).tolist(); T, r = L - SINK, self.rank; n = T * r

        def take(count, dtype=np.uint8): nonlocal pos; size = count * np.dtype(dtype).itemsize; v = np.frombuffer(b[pos:pos + size].tobytes(), dtype); pos += size; return v
        states, words, esc, ev = take(lanes, np.uint32), take(nw, np.uint16), take(ne, np.uint32), take(ne, np.int32); mean = unpack_bits(take((mb * r + 7) // 8), np.full(r, mb)); sg = unpack_bits(take((r + 7) // 8), np.ones(r, np.int64)); at = max(1, int(T - 1).bit_length())
        m = unpack_bits(take((2 * T * at + 7) // 8), np.full(2 * T, at)).reshape(T, 2); h = rans_decode(states, words, np.repeat(self.cls, T), self.freq, self.cum, self.lut, n).astype(np.int64) - 15; h[esc] = ev
        q = h.reshape(r, T); hi = np.flatnonzero(self.low); w = np.repeat(self.low[hi], T); lo = unpack_bits(take((int(w.sum()) + 7) // 8), w).reshape(len(hi), T); q[hi] = (q[hi] << self.low[hi][:, None]) + lo
        with torch.inference_mode():
            codes = torch.from_numpy(q.T.astype(np.int16)).to(self.device); y, _ = self._loop(torch.from_numpy(m), codes=codes); return self._synthesise(y + torch.from_numpy(np.where(sg > 0, -mean, mean)).to(self.device).float() * (self.step / 4), L)
