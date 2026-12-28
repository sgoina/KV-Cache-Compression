"""Run a frozen AutoCache candidate with the rANS byte loops replaced by a stash (same decisions, same KV, Shannon-size bytes)."""
import importlib.util, math, struct
from pathlib import Path
from types import SimpleNamespace
import torch

R = Path(__file__).resolve().parents[3]
CFG = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=36, num_key_value_heads=8, head_dim=128, rope_theta=1000000.0))


def load(path, assets="assets/autocache.pt"):
    spec = importlib.util.spec_from_file_location("old_" + Path(path).parent.name, R / path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    stash = []
    def enc(values):
        n = max(8, math.ceil(m.ans_size(values))); stash.append(values.copy())
        return struct.pack("<Q", len(stash) - 1) + bytes(n - 8)
    def dec(wire, count): return stash[struct.unpack("<Q", bytes(wire[:8]))[0]][:count].copy()
    m.ans_encode = enc; m.ans_decode = dec
    if hasattr(m, "ans_encode_many"):
        m.ans_encode_many = lambda arrays: [enc(a) for a in arrays]
        m.ans_decode_many = lambda jobs: [dec(w, c) for w, c in jobs]
    m.KVCompressor.asset_path = R / assets
    return m, m.KVCompressor(CFG, None), stash


def nbytes(o):
    if isinstance(o, torch.Tensor): return o.nbytes
    if isinstance(o, dict): return sum(map(nbytes, o.values()))
    return sum(map(nbytes, o)) if isinstance(o, (tuple, list)) else 0


def run(loaded, kv):
    m, c, stash = loaded
    stash.clear()
    payload = c.compress(kv, None, None)
    size = nbytes(payload)
    out = c.decompress(payload)
    return out, size
