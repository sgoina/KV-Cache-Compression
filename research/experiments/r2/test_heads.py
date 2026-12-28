"""Start of the prompt in version 8 against version 7, CPU, real development cache cut to N tokens.   test_heads.py V7-FOLDER V8-FOLDER CACHE.pt HEADS.pt N"""
import importlib.util, sys, time
from pathlib import Path
import torch
sys.dont_write_bytecode = True; torch.set_num_threads(6); N = int(sys.argv[5])
def load(p): s = importlib.util.spec_from_file_location("c" + Path(p).name, Path(p) / "compress.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.KVCompressor(None, None)
kv = [(k[:, :, :N].clone(), v[:, :, :N].clone()) for k, v in torch.load(sys.argv[3], map_location="cpu", mmap=True)]; H = torch.load(sys.argv[4], weights_only=True)
def start(h, noise=0.0): g = torch.Generator().manual_seed(0); return [tuple(torch.cat(((h[i, j] * (1 + noise * torch.randn(h[i, j].shape, generator=g))).to(t.dtype)[None], t[:, :, 3:]), 2) for j, t in enumerate(p)) for i, p in enumerate(kv)]
err = lambda a, b: max(((x[0, :, :3].float() - y[0, :, :3].float()).square().sum((0, 2)).sqrt() / y[0, :, :3].float().square().sum((0, 2)).sqrt()).max().item() for p, q in zip(a, b) for x, y in zip(p, q))
new, old = load(sys.argv[2]), load(sys.argv[1]); info = dict(input_ids=torch.zeros(1, N, dtype=torch.long)); size = lambda z: z.numel()
z7, z8 = old.compress(kv, None, info), new.compress(kv, None, info); assert torch.equal(z7, z8); d7, d8 = old.decompress(z7), new.decompress(z8); assert all(torch.equal(x, y) for p, q in zip(d7, d8) for x, y in zip(p, q)); print("user header: same bytes and same tensors as version 7,", size(z8), "bytes, error of the first tokens %.3f" % err(d8, kv), flush=True)
random = torch.randn_like(H["user"].float()).to(torch.bfloat16)
CASES = sys.argv[6].split(",") if len(sys.argv) > 6 else None
for name, h, noise in (("system", H["system"], 0.0), ("system, 1% noise", H["system"], 0.01), ("other start", random, 0.0), ("user again", H["user"], 0.0)):
    if CASES and name not in CASES: continue
    p = start(h, noise); z = new.compress(p, None, info); d = new.decompress(z); e8 = err(d, p); e7 = err(old.decompress(old.compress(p, None, info)), p); print(f"{name}: {size(z)} bytes ({size(z) - size(z8):+d}), error of the first tokens: version 7 {e7:.3f}, version 8 {e8:.3f}", flush=True)
    assert e8 < 0.15 and all(torch.equal(x[:, :, 3:], y[:, :, 3:]) for a, b in zip(d, d8) for x, y in zip(a, b)); assert name != "other start" or e8 == 0
print("PASS")
