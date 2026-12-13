"""Independent file-size and payload accounting after normal greedy replay."""
import hashlib
import io
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
import torch

path = Path(sys.argv[1])
rows = [json.loads(x) for x in (path/'entropy.jsonl').read_text().splitlines()]
archive = {json.loads(f.read_text())['sha256']: f.parent for f in path.glob('*/result.json')}


def nbytes(item):
    if isinstance(item, torch.Tensor):
        return item.nbytes
    if isinstance(item, (tuple, list)):
        return sum(nbytes(x) for x in item)
    return 0


def audit(kind, row):
    file = archive[row['sha256']]/(kind+'.pt')
    meta = row['files'][kind]
    assert meta['size']==file.stat().st_size
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['sha']
    p = torch.load(file, weights_only=True)
    stream = io.BytesIO()
    torch.save(p, stream)
    assert p[1]==row['context_length'] and row['raw']==147456*p[1]
    out = Counter(raw=row['raw'], disk=file.stat().st_size, identical_filename=stream.tell())
    out['torch_overhead'] = file.stat().st_size-nbytes(p)
    for sinks, group in p[2]:
        mean, scale, norms, gain, transform, codes, patch = group
        out['sinks'] += nbytes(sinks)
        out['coeff_norm'] += nbytes((norms, codes))
        out['patch'] += nbytes(patch)
        out['mix'] += nbytes(transform)
        out['msc'] += nbytes((mean,scale,gain))
        out['entropy_groups'] += (codes[2]=='int-archive')
        out['groups'] += 1
    assert sum(out[k] for k in ('sinks','coeff_norm','patch','mix','msc','torch_overhead'))==out['disk']
    return out


stats = {}
for key in ['base','new']:
    tot = sum((audit(key, r) for r in rows),Counter())
    total_time = [r['prefill']+r['files'][key]['encode']+r['files'][key]['save']+
                  r['decode'][key]['load']+r['decode'][key]['restore']+r['new']['generate'] for r in rows]
    times = [r['files'][key]['encode']+r['decode'][key]['restore'] for r in rows]
    ratios = [r['raw']/r['files'][key]['size'] for r in rows]
    stats[key]=dict(tot,ratio=tot['raw']/tot['disk'],ratio_equal_archive=tot['raw']/tot['identical_filename'],
                    min=min(ratios),max=max(ratios),mean=statistics.mean(times),max_seconds=max(times),
                    median=statistics.median(times),paired_mean_after_smoke=statistics.mean(times[3:] or times),
                    local_full_time_over60=sum(t>60 for t in total_time) if key=='new' else None,
                    local_full_time_total=sum(total_time) if key=='new' else None)
stats['files_smaller'] = sum(r['files']['new']['size']<r['files']['base']['size'] for r in rows)
stats['retained'] = min(r['decode']['new']['retained'] for r in rows)
stats['greedy_smoke_equal'] = sum('base' in r and r['base']['text_sha256']==r['new']['text_sha256'] for r in rows)
stats['exact'] = sum(r['bitwise'] for r in rows)
stats['count'] = len(rows)
print(json.dumps(stats, indent=2))
(path/'audit.json').write_text(json.dumps(stats, indent=2)+'\n')
