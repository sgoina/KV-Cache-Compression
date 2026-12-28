"""cfg usual / slope on the K/V of real development documents with stand-in assets: ordinary documents unchanged, cheap ones get a finer step, repeat identical, payload decodes."""
import fcntl, sys
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.dont_write_bytecode = True; lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); torch.cuda.set_per_process_memory_fraction(0.82)
import bcodec
c = bcodec.KVCompressor(None, None, str(R / ".cache/r2/standin6/assets.pt")); parts = lambda z: list(z.values()) if isinstance(z, dict) else [z]; size = lambda z: sum(t.numel() * t.element_size() for t in parts(z)); c.cfg["slope"] = 2.5
for f in sorted((R / ".cache/r2/standin").glob("kv_*.pt"))[:2]:
    kv = [(k.cuda(), v.cuda()) for k, v in torch.load(f)]; raw = 147456 * kv[0][0].size(2); c.cfg["usual"] = 0; one = c.compress(kv, None, {}); base = raw / size(one); line = [round(base, 1)]
    for part in (1.1, 0.9, 0.6):
        c.cfg["usual"] = base * part; z = c.compress(kv, None, {}); same = all(torch.equal(a, b) for a, b in zip(parts(z), parts(c.compress(kv, None, {})))); y = c.decompress(z); lev = [i - 8 for i, n in enumerate(c.log["levels"]) if n]; line.append((part, lev, round(raw / size(z), 1))); assert same and all(bool(torch.isfinite(t).all()) for p in y for t in p) and (part < 1 or size(z) == size(one)) and (part > 0.7 or lev[0] >= 1)
    print(f.name, line, flush=True)
print("PASS")
