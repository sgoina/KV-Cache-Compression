"""Cold JIT and independent decoder at the competition upper length."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time

import torch
from transformers import AutoConfig
from evaluate_transform import codec_for

root = Path(os.environ.get('OUT', '.cache/ac-entropy'))
cfg = AutoConfig.from_pretrained(os.environ.get('MODEL', str(Path.home()/'Edge_AI/models/Qwen3-8B')),
                                local_files_only=True)
stub = SimpleNamespace(config=cfg)
codec = codec_for(('package','submissions/autocache-entropy'),stub,None,None)
path = root/'cold.pt'
n = 16384


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main(mode):
    if mode=='encode':
        torch.manual_seed(1328)
        kv = [tuple(torch.randn((1,8,n,128),device='cuda',dtype=torch.bfloat16) for _ in range(2))
              for _ in range(36)]
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = timestamp()
        data = codec.compress(kv,[],dict(context_length=n,query_window=0))
        enc = timestamp()-start
        peak = torch.cuda.max_memory_allocated()-before
        start = timestamp()
        torch.save(data,path)
        save = timestamp()-start
        print(dict(encode=enc,save=save,peak=peak,raw=n*147456,actual=path.stat().st_size))
        base = codec_for(('package','submissions/autocache-70x'),stub,None,None)
        torch.save(base.compress(kv,[],dict(context_length=n,query_window=0)),root/'cold-base.pt')
    elif mode=='decode':
        start = timestamp()
        data = torch.load(path,weights_only=True)
        load = timestamp()-start
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        start = timestamp()
        new = codec.decompress(data)
        dec = timestamp()-start
        peak = torch.cuda.max_memory_allocated()-before
        base = codec_for(('package','submissions/autocache-70x'),stub,None,None)
        ref = base.decompress(torch.load(root/'cold-base.pt',weights_only=True))
        assert len(new)==len(ref)==36
        for a,b in zip(new,ref,strict=True):
            for u,v in zip(a,b,strict=True):
                assert u.is_cuda and u.dtype==v.dtype==torch.bfloat16 and u.shape==v.shape==(1,8,n,128)
                assert torch.equal(u.view(torch.int16),v.view(torch.int16))
        print(dict(load=load,decode=dec,peak=peak,bitwise=True))
    else:
        raise ValueError(mode)


main(sys.argv[1])
