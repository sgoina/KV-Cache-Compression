"""Adds the stored K/V of the system header to the assets of version 7: prefix [2, 36, 2, 8, 3, 128], user first and unchanged.   mk_heads.py ecodec-folder heads.pt fcodec.py FOLDER"""
import hashlib, shutil, sys
from pathlib import Path
import torch
old, heads, code, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]); a = torch.load(old / "assets.pt", map_location="cpu", weights_only=True); h = torch.load(heads, weights_only=True); u = a["prefix"]
assert u.shape == h["system"].shape == (36, 2, 8, 3, 128) and u.dtype == h["system"].dtype == torch.bfloat16 and (h["user"].float() - u.float()).norm() < 0.03 * u.float().norm()
a["prefix"] = torch.stack((u, h["system"])); out.mkdir(parents=True); shutil.copyfile(code, out / "compress.py"); torch.save(a, out / "assets.pt")
for n in ("compress.py", "assets.pt"): b = (out / n).read_bytes(); print(out.name, n, len(b), hashlib.sha256(b).hexdigest())
