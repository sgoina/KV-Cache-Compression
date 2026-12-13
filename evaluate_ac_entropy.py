"""Single-GPU, resumable document-only evaluation using the main branch protocol."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from benchmark import cast_cache, decoder_devices, load_model, measure_cache, prefill
from evaluate_ruler import PROTOCOL, cases_for, generate, write_json
from evaluate_transform import codec_for
from transformers import AutoTokenizer

BASE = Path('submissions/autocache-70x')
NEW = Path('submissions/autocache-entropy')
SMOKE = [0, 3, 17]
SCREEN = SMOKE + [6, 9, 28]
ORDER = SCREEN + [i for i in range(32) if i not in SCREEN] + list(range(32, 46))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def now():
    torch.cuda.synchronize()
    return perf_counter()


def make_cases(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cases = []
    for split, seed, suffix in [('main', 20261212, ''), ('heldout', 2026121202, '-heldout')]:
        source = Path(f'reports/data/autocache-50-70x{suffix}.jsonl')
        refs = [json.loads(line) for line in source.read_text().splitlines()]
        opts = SimpleNamespace(ruler_data=args.out / f'{split}.json', longbench=args.longbench, seed=seed)
        for case, ref in zip(cases_for(opts, tokenizer), refs, strict=True):
            for key in ('name', 'sha256', 'context_length', 'limit'):
                if case[key] != ref[key]:
                    raise ValueError((key, case[key], ref[key]))
            case['split'] = split
            cases.append(case)
    assert len(cases)==46 and len({r['sha256'] for r in cases})==46
    write_json(args.out / 'cases.json', cases)
    print('Matched 46 original cases with document boundaries, token IDs, caps and targets.')


def as_codec(path, model):
    return codec_for(('package', str(path)), model, None, None)


def load_engine(args):
    settings = SimpleNamespace(model=args.model, model_dtype='bf16', device='cuda',
                               gpu_memory=args.gpu_memory, cpu_memory='16GiB')
    model, tok, _ = load_model(settings)
    return model, tok


def capture(args, idx, case, model, tok, base, candidate):
    dest = args.out / f'{idx:02}'
    dest.mkdir(exist_ok=True)
    manifest = dest / 'record.json'
    T = case['context_length']
    inp = torch.tensor([case['ids'][:T]], device='cuda')
    info = dict(input_ids=inp, context_length=T, query_window=0)
    row = dict({k:v for k,v in case.items() if k!='ids'}, question_ids=case['ids'][T:],
               protocol=PROTOCOL, files={}, gpu_memory=args.gpu_memory)
    if manifest.exists():
        row = read(manifest)
        assert row['sha256']==case['sha256'] and row['gpu_memory']==args.gpu_memory
        assert row['files']['base']['code']==sha(BASE/'compress.py')
        if 'new' in row['files']:
            assert row['files']['new']['code']==sha(NEW/'compress.py')
        if args.mode=='capture' or ('new' in row['files'] and 'BF16' in row):
            return
        kv = torch.load(dest/'raw.pt', weights_only=True)
    else:
        start = now()
        kv, q = prefill(model, inp, 1, 1536, preallocate=True)
        del q
        cast_cache(kv, torch.bfloat16, ['cuda'] * len(kv))
        row['prefill'] = now()-start
        row['raw'] = sum(t.nbytes for layer in kv for t in layer)
        assert row['raw']==T*147456 and all(t.is_cuda for layer in kv for t in layer)
        if args.mode=='capture':
            torch.save(kv, dest/'raw.pt')
    for name, obj, folder in [('base',base,BASE), ('new',candidate,NEW)]:
        if obj is None or name in row['files']:
            continue
        torch.cuda.reset_peak_memory_stats()
        mem = torch.cuda.memory_allocated()
        start = now()
        payload = obj.compress(kv, [], info)
        elapsed = now()-start
        peak = torch.cuda.max_memory_allocated()-mem
        path = dest / (name + '.pt')
        start = now()
        torch.save(payload, path)
        save = now()-start
        del payload
        row['files'][name] = dict(size=path.stat().st_size, encode=elapsed, save=save, peak=peak,
                                  sha=sha(path), code=sha(folder/'compress.py'))
        print(idx, name, 'T',T, 'prefill',round(row['prefill'],2),'enc',round(elapsed,2),
              'ratio',round(row['raw']/path.stat().st_size,3), 'peakMiB', round(peak/2**20),flush=True)
    if args.mode!='capture':
        cast_cache(kv, model.dtype, decoder_devices(model))
        start = now()
        row['BF16'] = generate(model, tok, kv, row)
        row['BF16']['generate'] = now()-start
        print(idx, 'BF16', row['BF16'], flush=True)
    write_json(manifest, row)


def decode(args, idx, case, model, tok, base, candidate):
    dest = args.out / f'{idx:02}'
    result = dest / 'result.json'
    row = read(dest/'record.json')
    assert row['sha256']==case['sha256'] and row['gpu_memory']==args.gpu_memory
    assert row['files']['new']['code']==sha(NEW/'compress.py')
    assert row['files']['base']['code']==sha(BASE/'compress.py')
    if result.exists():
        old = read(result)
        assert old['files']==row['files'] and old['sha256']==row['sha256'] and old['bitwise']
        return
    row['decode'] = {}
    for key, codec in [('base',base), ('new',candidate)]:
        f = dest / (key+'.pt')
        assert sha(f)==row['files'][key]['sha']
        torch.cuda.reset_peak_memory_stats()
        start = now()
        pack = torch.load(f, weights_only=True)
        load = now()-start
        start = now()
        kv = list(codec.decompress(pack))
        elapsed = now()-start
        peak = torch.cuda.max_memory_allocated()
        del pack
        kept, slots = measure_cache(kv,model.config,row['context_length'])
        assert kept==slots==1 and len(kv)==36
        assert all(t.is_cuda and t.dtype==torch.bfloat16 for pair in kv for t in pair)
        row['decode'][key] = dict(load=load, restore=elapsed, retained=kept, peak=peak)
        if key=='base':
            reference = [t.view(torch.int16).cpu() for pair in kv for t in pair]
        else:
            for j,t in enumerate(t for pair in kv for t in pair):
                if not torch.equal(reference[j],t.view(torch.int16).cpu()):
                    raise AssertionError(f'{idx}: changed BF16 at layer {j//2} KV {j%2}')
            row['bitwise'] = True
            del reference
        # Verify greedy determinism explicitly on the smoke cases. For the rest
        # run new and BF16 only, with all base K/V checked before generation.
        if key=='new' or idx in SMOKE:
            cast_cache(kv, model.dtype, decoder_devices(model))
            start = now()
            row[key] = generate(model,tok,kv,row)
            row[key]['generate'] = now()-start
            print(idx,key,'decode',round(elapsed,3),row[key],flush=True)
        del kv
    if 'base' in row:
        assert row['base']['text']==row['new']['text'] and row['base']['tokens']==row['new']['tokens']
    write_json(result,row)


def summarize(args, ids):
    from statistics import mean
    rows = [read(args.out/f'{i:02}/result.json') for i in ids]
    assert all(r['bitwise'] and r['files']['new']['code']==sha(NEW/'compress.py') for r in rows)
    metrics = {}
    for split in ['all','main','heldout']:
        subset = [r for r in rows if split=='all' or r['split']==split]
        if not subset:
            continue
        result = dict(n=len(subset),bitwise=sum(r['bitwise'] for r in subset))
        for k in ['base','new']:
            raw = sum(r['raw'] for r in subset)
            packed = sum(r['files'][k]['size'] for r in subset)
            times = [r['files'][k]['encode']+r['decode'][k]['restore'] for r in subset]
            result[k] = dict(ratio=raw/packed,raw=raw,size=packed,codec_mean=mean(times),
                             codec_max=max(times),encode_peak=max(r['files'][k]['peak'] for r in subset),
                             decode_peak=max(r['decode'][k]['peak'] for r in subset))
        for suite in ['RULER','LongBench']:
            group=[r for r in subset if r['suite']==suite]
            if not group:
                continue
            ref,comp = (100*mean(r[k]['score'] for r in group) for k in ['BF16','new'])
            result[suite] = dict(n=len(group),bf16=ref,new=comp,relative=comp*100/ref if ref else None,
                                 wins=sum(r['new']['score']>r['BF16']['score'] for r in group),
                                 losses=sum(r['new']['score']<r['BF16']['score'] for r in group))
        metrics[split] = result
        print(split,json.dumps(result))
    write_json(args.out/'summary.json',metrics)
    with (args.out/'entropy.jsonl').open('w') as fp:
        for row in rows:
            record = {k:v for k,v in row.items() if k not in ('targets','question_ids')}
            for k in ('BF16','base','new'):
                if k in record:
                    text = record[k].pop('text')
                    record[k]['text_sha256'] = hashlib.sha256(text.encode()).hexdigest()
            print(json.dumps(record),file=fp)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare','capture','encode','decode','summary'))
    parser.add_argument('--out',type=Path,default=Path('.cache/ac-entropy'))
    parser.add_argument('--model',type=Path,default=Path.home()/'Edge_AI/models/Qwen3-8B')
    parser.add_argument('--longbench',type=Path,default=Path('.cache/transform-data/longbench.zip'))
    parser.add_argument('--gpu-memory',default='6GiB')
    parser.add_argument('--count',type=int,default=3,choices=(3,6,32,46))
    args = parser.parse_args()
    assert sha(BASE/'compress.py')=='380cd0548a53168176ff8c83e1b00ea032ac017a1bac86c14cd564dfbb7be3b9'
    assert sha(BASE/'assets.pt')=='1411c1007dd65c8d0d25024a8c2fa1fa8b1c24a548aef3c6e952f385b8cff15e'
    if args.mode=='prepare':
        return make_cases(args)
    cases = read(args.out/'cases.json')
    ids = ORDER[:args.count]
    if args.mode=='summary':
        return summarize(args, ids)
    if args.mode!='capture':
        assert sha(NEW/'assets.pt')==sha(BASE/'assets.pt')
    model, tok = load_engine(args)
    base = as_codec(BASE,model)
    candidate = None if args.mode=='capture' else as_codec(NEW,model)
    for idx in ids:
        fn = decode if args.mode=='decode' else capture
        fn(args,idx,cases[idx],model,tok,base,candidate)


if __name__=='__main__':
    main()
