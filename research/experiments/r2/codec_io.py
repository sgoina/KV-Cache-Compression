"""Compress / decompress saved KV caches in separate processes with a jcodec-style module and its assets.

  codec_io.py compress  MODULE_DIR KV.pt OUT.pt      (twice, checks that the bytes repeat)
  codec_io.py decompress MODULE_DIR OUT.pt HAT.pt    (no model, no original KV)
  codec_io.py compare KV.pt HAT.pt                   (shapes, dtype, NaN/Inf, relative error)"""
import importlib.util, os, sys, time
import torch


def codec(folder):
    f = os.path.join(folder, "compress.py" if os.path.exists(os.path.join(folder, "compress.py")) else "jcodec.py"); spec = importlib.util.spec_from_file_location("submission", f); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    t = time.time(); c = mod.KVCompressor(None, None); torch.cuda.synchronize(); print(f"init {time.time() - t:.1f}s, gpu {torch.cuda.memory_allocated() / 2**30:.2f} GiB, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True); return c


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compress":
        c = codec(sys.argv[2]); kv = [(k.cuda(), v.cuda()) for k, v in torch.load(sys.argv[3])]; L = kv[0][0].size(2); torch.cuda.reset_peak_memory_stats(); t = time.time(); x = c.compress(kv, [], {}); torch.cuda.synchronize(); a = time.time() - t; torch.save(x, sys.argv[4]); size = os.path.getsize(sys.argv[4]); y = c.compress(kv, [], {})
        print(f"L {L}: compress {a:.2f}s, file {size} bytes, ratio {147456 * L / size:.1f}, repeat identical {torch.equal(x, y)}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    elif mode == "decompress":
        c = codec(sys.argv[2]); t = time.time(); x = torch.load(sys.argv[3], weights_only=True); hat = c.decompress(x); torch.cuda.synchronize(); print(f"decompress {time.time() - t:.2f}s", flush=True); torch.save([(k.cpu(), v.cpu()) for k, v in hat], sys.argv[4])
    else:
        a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3]); assert len(a) == len(b) == 36; bad = 0; ek, ev = [], []
        for (k, v), (p, q) in zip(a, b):
            assert k.shape == p.shape and v.shape == q.shape and p.dtype == q.dtype == torch.bfloat16; bad += (~torch.isfinite(p)).sum().item() + (~torch.isfinite(q)).sum().item(); k, v, p, q = (x.cuda().float() for x in (k, v, p, q)); ek.append(((k - p).square().sum() / k.square().sum()).item()); ev.append(((v - q).square().sum() / v.square().sum()).item())
        print("non-finite", bad, "first 3 tokens equal", all(torch.equal(k[0, :, :3], p[0, :, :3]) and torch.equal(v[0, :, :3], q[0, :, :3]) for (k, v), (p, q) in zip(a, b)), "| key error", " ".join(f"{e:.2f}" for e in ek[::5]), "| value error", " ".join(f"{e:.2f}" for e in ev[::5]))
