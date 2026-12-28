"""Writes fcodec.py (version 8) from ecodec.py (sha256 8e5872b4...): the first three tokens are compared with the stored ones before they are left out.   mk_fcodec.py ecodec.py fcodec.py"""
import hashlib, sys
s = open(sys.argv[1], encoding="utf-8").read(); assert hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest().startswith("8e5872b4d33e29f5")


def sub(a, b): global s; assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)


sub("The first 3 tokens (chat template) have constant K/V and come from the assets.", '''The first 3 tokens are the header of the chat template. Their K/V depend on nothing behind them, so
            the two usual headers (user, system) come from the assets. compress() compares; any other start is stored as it is.''')
sub('a["prefix"].to(dev); self.nb', 'a["prefix"].to(dev).reshape(-1, LAYERS, 2, HEADS, SINK, DIM); self.start = self.prefix[0]; self.nb')
sub('kv[j][0][0, :, :SINK] = self.prefix[6 * g + j, 0]; kv[j][1][0, :, :SINK] = self.prefix[6 * g + j, 1]', 'kv[j][0][0, :, :SINK] = self.start[6 * g + j, 0]; kv[j][1][0, :, :SINK] = self.start[6 * g + j, 1]')
sub('    # -------------------------------------------------------------- end of the prompt\n', '''    # -------------------------------------------------------------- start of the prompt
    def _head(self, kv):
        """index of the stored header that equals the first tokens up to rounding (another GPU gives about 1%), else their K/V as bytes"""
        x = torch.stack([torch.stack((k[0, :, :SINK], v[0, :, :SINK])) for k, v in kv]).to(self.device); n = lambda t: t.float().square().sum((0, 1, 2, 4)).sqrt()
        for i, p in enumerate(self.prefix):
            if bool((n(x.float() - p.float()) <= 0.1 * n(p)).all()): return i, None
        return len(self.prefix), x.bfloat16().cpu().contiguous().view(torch.uint8).numpy().reshape(-1)

    # -------------------------------------------------------------- end of the prompt
''')
sub('return self._write(L, base, mode, lev, q, odd, mean, m, tail)\n', 'return self._write(L, base, mode, lev, q, odd, mean, m, tail, *self._head(kv))\n')
sub('mean, m, tail=None):', 'mean, m, tail=None, head=0, start=None):')
sub('mb, base, mode], np.int32).view(np.uint8), states', 'mb, base, mode + 2 * head], np.int32).view(np.uint8), states')
sub('*([] if tail is None else [tail])]\n', '*([] if tail is None else [tail]), *([] if start is None else [start])]\n')
sub('at = int(T).bit_length()\n        if magic != (TAIL', 'at = int(T).bit_length(); head, mode = divmod(mode, 2)\n        if magic != (TAIL')
sub('raise ValueError("unknown format")\n', '''raise ValueError("unknown format")
        if head < len(self.prefix): self.start = self.prefix[head]
        else: size = LAYERS * 2 * HEADS * SINK * DIM * 2; self.start = torch.from_numpy(b[-size:].copy()).view(torch.bfloat16).view(LAYERS, 2, HEADS, SINK, DIM).to(self.device); b = b[:-size]
''')
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(s); print(len(s), hashlib.sha256(s.encode()).hexdigest())
