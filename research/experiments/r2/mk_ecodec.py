"""Writes ecodec.py (version 7) from the frozen source of dm1g (sha256 e96e2cd0...): the last tokens of the prompt are coded more finely.   mk_ecodec.py DM1G/compress.py ecodec.py"""
import hashlib, sys
s = open(sys.argv[1], encoding="utf-8").read(); assert hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest().startswith("e96e2cd0c8c91f81")


def sub(a, b): global s; assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)


sub('            Values are never moved towards an answer', '''            - cfg tail = {n, level, step, layers}: the last n tokens of whatever is in the cache get at least this level, no value gain, and the part of their
              values that the basis cannot hold is coded for some layers with one step per layer and head. Only the position counts. The model reads
              its task from the end of the cache, so errors there cost far more than anywhere else.
            Values are never moved towards an answer''')
sub('MAGIC = 6\n', 'MAGIC, TAIL = 6, 7\n')
sub('else: x[:, :, 1] *= self.cfg.get("vgain", 1.0)' if 'else: x[:, :, 1] *=' in s else 'x[:, :, 1] *= self.cfg.get("vgain", 1.0)', 'x[:, :, 1] *= torch.where(torch.arange(s, e, device=self.device) >= L - self._tail(L), 1.0, self.cfg.get("vgain", 1.0))[:, None, None, None]')
sub('    # -------------------------------------------------------------- model passes (compress only)', '''    # -------------------------------------------------------------- end of the prompt
    def _tail(self, L): t = self.cfg.get("tail"); return min(int(t["n"]), L - SINK) if t else 0

    def _tail_values(self, y, L):
        """values of the last tokens in the refined layers, float32 [layers, 8, n, 128], before their residual is added; same code in both directions"""
        n = self._tail(L); lo, hi = self.cfg["tail"]["layers"]; out = []
        for g in range(lo // 6, (hi - 1) // 6 + 1): v = (y[-n:] @ self.D[g].float())[:, :GX].view(n, 6, 2, HEADS, DIM)[:, :, 1] + self.mu[6 * g:6 * g + 6, 1]; out += [v[:, i - 6 * g].transpose(0, 1) for i in range(max(lo, 6 * g), min(hi, 6 * g + 6))]
        return torch.stack(out)

    def _tail_write(self, kv, y, L):
        n = self._tail(L); lo, hi = self.cfg["tail"]["layers"]; d = torch.stack([kv[i][1][0, :, L - n:].to(self.device).float() for i in range(lo, hi)]) - self._tail_values(y, L)
        c = (4 * d.square().mean((2, 3)).clamp_min(1e-12).log2()/2).round().clamp(-128, 127) + 128; q = (d / self._tail_step(c)).round().clamp(-32767, 32767).cpu().numpy().astype(np.int32).reshape(-1); s = np.where(np.abs(q) <= 15, q + 15, ESC); hist = np.bincount(s, minlength=32).astype(np.uint32); ev = q[s == ESC]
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

    # -------------------------------------------------------------- model passes (compress only)''')
sub('lev = lev.clamp_min(self._relief(x, m, N, base)); _, q, odd, mean = self._code(x, m, N, lev, base); del x', '''lev = lev.clamp_min(self._relief(x, m, N, base)); n = self._tail(L)
            if n: lev[-n:] = lev[-n:].clamp_min(int(self.cfg["tail"]["level"]))
            y, q, odd, mean = self._code(x, m, N, lev, base); del x; tail = self._tail_write(kv, y, L) if n else None; del y''')
sub('return self._write(L, base, mode, lev, q, odd, mean, m)\n', 'return self._write(L, base, mode, lev, q, odd, mean, m, tail)\n')
sub('def _write(self, L, base, mode, lev, q, odd, mean, m):', 'def _write(self, L, base, mode, lev, q, odd, mean, m, tail=None):')
sub('parts = [np.array([MAGIC, L,', 'parts = [np.array([MAGIC if tail is None else TAIL, L,')
sub('pack_bits(lo, low[at_low])]\n', 'pack_bits(lo, low[at_low]), *([] if tail is None else [tail])]\n')
sub('if magic != MAGIC: raise', 'if magic != (TAIL if self._tail(L) else MAGIC): raise')
sub('dec.finish(); return L, base, lev, q, odd, np.where(neg > 0, -mean, mean), m', 'dec.finish(); self._rest = b[pos:]; return L, base, lev, q, odd, np.where(neg > 0, -mean, mean), m')
sub('with torch.inference_mode(): y, L = self._restore(compressed.cpu().numpy()); return [p for g in range(GROUPS) for p in self._group(y, g, L)]', '''with torch.inference_mode():
            y, L = self._restore(compressed.cpu().numpy()); kv = [p for g in range(GROUPS) for p in self._group(y, g, L)]; n = self._tail(L)
            if n:
                for i, v in enumerate(self._tail_read(self._rest, y, L), self.cfg["tail"]["layers"][0]): kv[i][1][0, :, L - n:] = v.bfloat16()
            return kv''')
s = s.replace("log2()/2", "log2() / 2"); open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(s); print(len(s), hashlib.sha256(s.encode()).hexdigest())
