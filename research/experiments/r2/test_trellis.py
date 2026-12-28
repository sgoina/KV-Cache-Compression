"""Symbols of the trellis quantiser must follow the state path that the decoder replays, also where the prediction is exact (z == 0). CPU, a few seconds."""
import sys
import numpy as np, torch
import acodec, bcodec, ncodec, vcodec
bad = 0
for M in (acodec, vcodec, ncodec, bcodec):
    g = torch.Generator().manual_seed(0); off = torch.rand(M.NC, 2, 3, generator=g) * 0.4 - 0.3; bits = torch.rand(M.NC, 2, 16, generator=g).cumsum(-1) * 2; n = 32 if M in (ncodec, bcodec) else 64; q = M.Trellis(off, bits, 0.25, n)
    for scale in (0.02, 0.5, 3.0, 200.0):
        z = torch.randn(512, 1024, generator=g) * scale; z[torch.rand(z.shape, generator=g) < 0.05] = 0.0; e = torch.randint(0, M.NC, z.shape, generator=g); k, o = q.search(z, e); k, o = k.long().numpy(), o.long().numpy(); st = np.zeros((512, 1024 // n), np.int64); nxt = np.array(M.NEXT); wrong = 0
        for i in range(n): wrong += int(((st & 1) != o[:, i::n]).sum()); st = nxt[st, k[:, i::n] & 1]
        y = q.value(torch.from_numpy(k), torch.from_numpy(o), e); err = (y - z).abs().max().item(); print(M.__name__, scale, "symbols off the path:", wrong, "largest error in steps", round(err, 2)); bad += wrong
print("FAIL" if bad else "PASS"); sys.exit(bool(bad))
