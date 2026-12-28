"""Quick check of submission/ without Qwen3-8B: hashes, sizes, round trip in a second process.   python tests/check_submission.py [TOKENS] [DEVICE]
The cache is synthetic, so its ratio and error say nothing about real documents; for those see results/."""
import hashlib, importlib.util, subprocess, sys, tempfile
from pathlib import Path
import torch
S = Path(__file__).resolve().parents[1] / "submission"; sys.dont_write_bytecode = True
SHA = {"compress.py": "40decd88a6fdbcfa935fa9f2b658063504cd3486a8b84cc2a794ce2439475c23", "assets.pt": "6d55553cfaec7ed7ab1497b975a44a5b31339cc13612083e02821ae114f4aecd"}
digest = lambda kv: hashlib.sha256(b"".join(t.cpu().contiguous().view(torch.uint8).numpy().tobytes() for p in kv for t in p)).hexdigest()


class Untouchable:
    def __getattr__(self, name): raise AssertionError("model used: " + name)
    def __call__(self, *a, **k): raise AssertionError("model called")


def codec():
    spec = importlib.util.spec_from_file_location("compress", S / "compress.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.KVCompressor(Untouchable(), None)


def main(tokens=300, device="cpu"):
    for n, h in SHA.items(): assert hashlib.sha256((S / n).read_bytes()).hexdigest() == h, n + " differs (is Git LFS or line-ending conversion involved?)"
    assert (S / "compress.py").stat().st_size <= 1 << 20 and (S / "assets.pt").stat().st_size <= 100 << 20; print("hashes and sizes OK")
    g = torch.Generator().manual_seed(0); T = int(tokens); kv = [tuple(torch.randn(1, 8, T, 128, generator=g).to(torch.bfloat16).to(device) for _ in range(2)) for _ in range(36)]; before = digest(kv)
    c = codec(); info = lambda fill: dict(input_ids=torch.full((1, T), fill), context_length=T, query_window=1)
    z = c.compress(kv, None, info(7)); assert torch.equal(z, c.compress(kv, None, info(8))) and digest(kv) == before; print("repeatable, input unchanged, token ids and model not used")
    hat = c.decompress(z); assert len(hat) == 36 and all(t.shape == (1, 8, T, 128) and t.dtype == torch.bfloat16 and bool(torch.isfinite(t).all()) for p in hat for t in p)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "payload.pt"; torch.save(z, f); r = subprocess.run([sys.executable, "-B", __file__, "--decode", str(f), device], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == digest(hat), "second process decodes something else"; print("second process gives the same tensors\nPASS")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--decode"]: print(digest(codec().decompress(torch.load(sys.argv[2], map_location=sys.argv[3], weights_only=True))))
    else: main(*sys.argv[1:])
