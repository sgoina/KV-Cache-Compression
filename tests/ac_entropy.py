"""Integer, geometry, outlier, rate and fresh-process regression checks."""
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
import time
import os
from transformers import AutoConfig
from evaluate_transform import codec_for

D = Path(os.environ.get('OUT', '.cache/ac-entropy'))
BASE = 'submissions/autocache-70x'
NEW = 'submissions/autocache-entropy'
model=SimpleNamespace(config=AutoConfig.from_pretrained(
    os.environ.get('MODEL', str(Path.home()/'Edge_AI/models/Qwen3-8B')), local_files_only=True))
base=codec_for(('package',BASE),model,None,None)
new=codec_for(('package',NEW),model,None,None)
m=sys.modules[type(new).__module__]

def check(x,y):
    assert len(x)==len(y)==36
    for i,(a,b) in enumerate(zip(x,y)):
        for u,v in zip(a,b):
            assert u.shape==v.shape and u.dtype==v.dtype==torch.bfloat16
            assert torch.equal(u.view(torch.int16),v.view(torch.int16)), (i,(u!=v).sum().item())

def now():
    torch.cuda.synchronize()
    return time.perf_counter()

@torch.inference_mode()
def run(mode):
    torch.manual_seed(1209)
    if mode=='unit':
        for n in (1,511,2048,4097,81920,1725377):
            x=torch.randint(-128,128,(n,),device='cuda',dtype=torch.int8)
            assert m._symbol_stream(x,True) == sys.modules[type(base).__module__]._symbol_stream(x,True)
            assert m._symbol_stream(x[::3]*0,True) == sys.modules[type(base).__module__]._symbol_stream(x[::3]*0,True)
            c=torch.randint(0,512,(n,),device='cuda',dtype=torch.int16)
            for y in (x,torch.zeros_like(x)):
                assert torch.equal(y,m._ans_decode(m._ans_encode(y,c),c))
        for n in (127, 1024, 1569):
            q=torch.randint(-127,128,(640,n),device='cuda',dtype=torch.int8)
            q[:,1::2]=q[:,0:n-1:2]
            z=torch.randint(-127,128,(n,6,8,1),device='cuda',dtype=torch.int8)
            center=torch.ones_like(z[0],dtype=torch.float16)
            a,b=m._archive_codes(q,None,(True,center,m._bytes(m._deflate(z))))
            r,t=m._restore_codes(torch.ones(640,device='cuda',dtype=torch.float16),a,b,n,center)
            assert torch.equal(q,r.T.char()) and torch.equal(t,z)
        print('integer streams, adversarial wrap-around and tail lengths OK')
    elif mode=='encode':
        for n in [257,1024,4099]:
            kv=[tuple(torch.randn((1,8,n,128),device='cuda',dtype=torch.bfloat16) for _ in range(2)) for i in range(36)]
            for name,c in [('base',base),('new',new)]:
                path=D/f'synth-{n}-{name}.pt'
                start=now()
                pack=c.compress(kv,[],{'context_length':n,'query_window':0})
                sec=now()-start
                torch.save(pack,path)
                print('synthetic',n,name,round(n*147456/path.stat().st_size,3),round(sec,3))
                del pack
            del kv
    elif mode=='decode':
        for n in [257,1024,4099]:
            out=[c.decompress(torch.load(D/f'synth-{n}-{name}.pt',weights_only=True)) for name,c in [('base',base),('new',new)]]
            check(*out)
            print('independent synthetic',n,'bitwise OK')
            del out
    elif mode=='bench':
        for k in (3,0,17):
            f=D/f'{k:02}'
            kv=torch.load(f/'raw.pt',weights_only=True)
            length=kv[0][0].shape[-2]
            info={'context_length':length,'query_window':0}
            times=[]
            for obj in ([new,base] if k==0 else [base,new]):
                start=now()
                payload=obj.compress(kv,[],info)
                times.append((obj is new,now()-start))
                if obj is new:
                    torch.save(payload,f/'trial.pt')
                    actual=new.decompress(payload)
                else:
                    expected=base.decompress(payload)
            check(expected,actual)
            check(base.decompress(torch.load(f/'base.pt',weights_only=True)),actual)
            print(k, 'baseline',round(dict(times)[False],3),'new',round(dict(times)[True],3),
                  'ratio',round(length*147456/(f/'trial.pt').stat().st_size,3),'bitwise OK')
            del kv,actual,expected,payload
    elif mode=='pilot':
        for k in (0,3,17):
            f=D/f'{k:02}'
            ref=torch.load(f/'base.pt',weights_only=True)
            old=base.decompress(ref)
            sizes=[]
            total=now()
            groups=[]
            for i,(sinks,g) in enumerate(ref[2]):
                steps,links,sparse,stream=g[5]
                shape=(steps.numel(),ref[1]-4)
                raw=m._read_symbols(stream,sparse,shape,'cuda')
                q=raw if links is None else m._unpredict(raw,m._inflate(links,torch.uint8,(shape[1],),'cuda'))
                packet=m._repack(sinks,g,q)
                sizes.append((m._nbytes((sinks,g)),m._nbytes(packet)))
                groups.append(packet)
            elapsed=now()-total
            path=f/'pilot.pt'
            torch.save((m.PAYLOAD_VERSION,ref[1],groups),path)
            pack=torch.load(path,weights_only=True)
            start=now()
            restored=new.decompress(pack)
            dec=now()-start
            check(old,restored)
            print('pilot',k,round(ref[1]*147456/path.stat().st_size,3),'post',round(elapsed,3),'decode',round(dec,3),'bitwise OK',sizes)
            del restored,old,ref,groups,pack
    else:
        raise ValueError(mode)

run(sys.argv[1])
