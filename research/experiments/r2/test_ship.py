"""A submission folder exactly as shipped (compress.py + assets.pt, its own settings), on K/V of real development documents.   test_ship.py FOLDER

- sizes of both files; assets load with weights_only
- the model, the question and the token ids are never used: a model that raises on any access, different `queries` and different ids give the same bytes
- compress() repeats bit for bit and does not change its input; the decoder reproduces the encoder's reconstruction bit for bit
- short documents, a constant cache and a repeated token: valid shapes, dtype, finite values
- decompress() in a fresh process without model, from the torch.save file, gives the same tensors"""
import fcntl, hashlib, importlib.util, os, subprocess, sys, tempfile, time
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.dont_write_bytecode = True; folder = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("compress", folder / "compress.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
digest = lambda kv: hashlib.sha256(b"".join(t.cpu().view(torch.uint8).numpy().tobytes() for p in kv for t in p)).hexdigest()


class Untouchable:
    def __getattr__(self, name): raise AssertionError("model used: " + name)
    def __call__(self, *a, **k): raise AssertionError("model called")


if len(sys.argv) > 2: print(digest(mod.KVCompressor(Untouchable(), None).decompress(torch.load(sys.argv[2], map_location="cpu", weights_only=True)))); sys.exit()
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); torch.cuda.set_per_process_memory_fraction(0.8)
assert (folder / "compress.py").stat().st_size <= 1 << 20 and (folder / "assets.pt").stat().st_size <= 100 << 20
c = mod.KVCompressor(Untouchable(), None); assert not c.cfg["share"], "ranking is on: use test_bcodec.py"; print("cfg", c.cfg)
info = lambda ids: dict(input_ids=torch.tensor([ids], device="cuda"), context_length=len(ids), query_window=1); size = lambda z: sum(t.numel() * t.element_size() for t in ([z] if isinstance(z, torch.Tensor) else [t for p in z["raw"] for t in p]))


def valid(hat, kv): assert len(hat) == 36 and all(a.shape == b.shape and a.dtype == torch.bfloat16 and bool(torch.isfinite(a).all()) for p, q in zip(hat, kv) for a, b in zip(p, q))


for f in sorted((R / ".cache/r2/standin").glob("kv_*.pt"))[:int(os.environ.get("DOCS", 2))]:
    kv = [(k.cuda(), v.cuda()) for k, v in torch.load(f)]; L = kv[0][0].size(2); before = digest(kv); torch.cuda.reset_peak_memory_stats(); t = time.time(); z = c.compress(kv, None, info([7] * L)); t1 = time.time(); assert "error" not in c.log and c.log["mode"] == 0, c.log
    q = [torch.randn(1, 32, 5, 128, device="cuda", dtype=torch.bfloat16) for _ in kv]
    assert torch.equal(z, c.compress(kv, q, info(list(range(L))))) and torch.equal(z, c.compress(kv, None, {})) and digest(kv) == before
    t2 = time.time(); hat = c.decompress(z); torch.cuda.synchronize(); t3 = time.time(); valid(hat, kv)
    with torch.no_grad():
        seen, code = [], c._code; c._code = lambda *a: seen.append(code(*a)) or seen[-1]; assert torch.equal(z, c.compress(kv, None, info([7] * L))); del c._code          # the reconstruction that the encoder itself used
        y = seen[-1][0]; y2, _ = c._restore(z.numpy()); x = seen.clear()
        assert torch.equal(y, y2), (y - y2).abs().max().item()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "z.pt"; torch.save(z, p); real = p.stat().st_size; want = digest(hat); del hat, x, y, y2; torch.cuda.empty_cache(); r = subprocess.run([sys.executable, __file__, str(folder), str(p)], capture_output=True, text=True); assert r.returncode == 0 and r.stdout.strip() == want, r.stderr[-800:] or "fresh process differs"
    print(f"{f.name}: {L} tokens, {147456 * L / real:.1f}x real file, compress {t1 - t:.1f}s, decompress {t3 - t2:.1f}s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
for n in (1, 2, 3, 4, 5, 9, 64, 199, 200, 201, 1023, 1025):
    p = [(k[:, :, :n], v[:, :, :n]) for k, v in kv]; z = c.compress(p, None, info([1] * n)); assert "error" not in c.log; valid(c.decompress(z), p); print(n, f"{147456 * n / size(z):.0f}x", end="  ", flush=True)
for name, p in (("constant", [(torch.ones_like(k[:, :, :600]), torch.ones_like(v[:, :, :600])) for k, v in kv]), ("repeated token", [(k[:, :, 50:51].expand(-1, -1, 600, -1), v[:, :, 50:51].expand(-1, -1, 600, -1)) for k, v in kv]), ("zero", [(torch.zeros_like(k[:, :, :600]), torch.zeros_like(v[:, :, :600])) for k, v in kv])):
    z = c.compress(p, None, info([1] * 600)); valid(c.decompress(z), p); print(name, f"{147456 * 600 / size(z):.0f}x", end="  ", flush=True)
print("\nPASS")
