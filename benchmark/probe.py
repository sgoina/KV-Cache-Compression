"""Synthetic BF16 codec test. Each stage starts in a fresh interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('U1', 'U2', 'U3', 'U3p', 'U4p')


def load_codec(name):
    import importlib.util
    path = ROOT / 'submission' / name / 'compress.py'
    spec = importlib.util.spec_from_file_location('codec_' + name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.KVCompressor


def worker(a):
    import torch
    torch.set_num_threads(3)
    dev = torch.device(a.device)
    n = a.length
    model = SimpleNamespace(config=SimpleNamespace(head_dim=128, num_hidden_layers=36,
        num_key_value_heads=8, num_attention_heads=32, hidden_size=4096, rope_theta=1e6))
    codec = load_codec(a.version)(model, None)
    result = dict(pid=os.getpid(), device=str(dev), stage=a.stage)
    if a.stage == 'encode':
        gen = torch.Generator().manual_seed(n)

        def sample(heads, length):
            return torch.randn(1, heads, length, 128, generator=gen).bfloat16().to(dev)

        kv = [(sample(8, n), sample(8, n)) for _ in range(36)]
        q = [sample(32, codec.query_window) for _ in kv]
        info = dict(input_ids=torch.zeros(1, n, dtype=torch.long, device=dev),
                    context_length=n, query_window=codec.query_window)
    else:
        payload = torch.load(a.file, weights_only=True, map_location=dev)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if a.stage == 'encode':
        payload = codec.compress(kv, q, info)
    else:
        restored = codec.decompress(payload)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
        result['peak_cuda_mib'] = torch.cuda.max_memory_allocated() / 2**20
    result['codec_s'] = time.perf_counter() - start
    if a.stage == 'encode':
        def copy_payload(x):
            if torch.is_tensor(x):
                return x.contiguous().clone()
            if isinstance(x, (tuple, list)):
                return type(x)(copy_payload(v) for v in x)
            if isinstance(x, dict):
                return {k:copy_payload(v) for k,v in x.items()}
            return x
        torch.save(copy_payload(payload), a.file)
        result['bytes'] = a.file.stat().st_size
        result['ratio'] = sum(t.nbytes for pair in kv for t in pair) / result['bytes']
    else:
        h = hashlib.sha256()
        if len(restored) != 36:
            raise ValueError('layer count')
        for k, v in restored:
            for x in (k, v):
                if x.shape != (1, 8, n, 128) or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
                    raise ValueError('invalid reconstruction')
                h.update(x.contiguous().view(torch.uint8).cpu().numpy())
        result['decoded_sha256'] = h.hexdigest()
    if sys.platform.startswith('linux'):
        import resource
        result['process_peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('version', choices=NAMES)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--length', type=int, choices=[4096, 8192, 16384], default=4096)
    p.add_argument('--stage', choices=['encode', 'decode'], help=argparse.SUPPRESS)
    p.add_argument('--file', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    if a.stage:
        return worker(a)
    with tempfile.TemporaryDirectory() as tmp:
        result = dict(version=a.version, tokens=a.length, torch_seed=a.length)
        for key in ('encode','decode'):
            cmd = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), a.version,
                   '--stage', key, '--length', str(a.length), '--device', a.device,
                   '--file', str(Path(tmp)/'cache.pt')]
            result[key] = json.loads(subprocess.check_output(cmd, cwd=tmp, text=True))
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
