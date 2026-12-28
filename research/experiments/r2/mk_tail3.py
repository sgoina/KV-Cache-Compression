s = open("tail_study.py", encoding="utf-8").read()
a = s.index('            ref = read(kv); blob'); b = s.index('        q = len(tok.encode(r["question"]')
new = '''            ref = read(kv); res = {}; relief = m.KVCompressor._relief; vg = codec.cfg["vgain"]

            def note(name, layers, extra=0.): lp = read(layers); kl = (ref.exp() * (ref - lp)).sum(-1).clamp_min(0); res[name] = [round(kl.mean().item(), 5), round(kl[0].item(), 5), round((ref.argmax(-1) == lp.argmax(-1)).float().mean().item(), 4), round(extra)]

            def fine(W, lv):
                """levels lv for the last W tokens; value gain 1 there"""
                codec._relief = lambda x, mm, N, base: torch.where(torch.arange(len(x), device=x.device) >= len(x) - W, max(lv, int(relief(codec, x, mm, N, base))), int(relief(codec, x, mm, N, base))) if W else relief(codec, x, mm, N, base)
                blob = codec.compress(kv, None, dict(input_ids=torch.tensor([pre]), context_length=L)); del codec._relief; y, n = codec._restore(blob.cpu().numpy()); z = []
                for G in ((vg, 1.) if W else (vg,)): codec.cfg["vgain"] = G; z.append([(k.cpu(), v.cpu()) for g in range(m.GROUPS) for k, v in codec._group(y, g, n)])
                codec.cfg["vgain"] = vg; torch.cuda.empty_cache(); return blob.numel(), z[0] if not W else [tuple(torch.cat((p[:, :, :-W], q[:, :, -W:]), 2) for p, q in zip(u, w)) for u, w in zip(*z)]

            def values(rec, W, s, layers):
                """residual of the values in some layers, one step s x rms per layer and head, entropy per layer"""
                rec, bits = list(rec), 0.
                for i in layers:
                    k, y = rec[i]; d = kv[i][1][:, :, -W:].cuda().float() - y[:, :, -W:].cuda().float(); st = d.square().mean((0, 2, 3), keepdim=True).sqrt().clamp_min(1e-6) * s; q = (d / st).round(); p = torch.unique(q, return_counts=True)[1].float(); p = p / p.sum(); bits += -(p * p.log2()).sum().item() * q.numel(); z = y.clone(); z[:, :, -W:] = (y[:, :, -W:].cuda().float() + q * st).to(z.dtype).cpu(); rec[i] = (k, z)
                return rec, bits / 8
            size, base = fine(0, 0); note("base", base)
            keep = {}
            for W, lv in ((32, 6), (48, 6), (64, 6)): n, z = fine(W, lv); note(f"f{W}/{lv}", z, n - size); keep[W] = n, z

            for W, s, lo, hi in ((32, 1.5, 18, 24), (32, 1.5, 18, 30), (32, 3., 18, 30), (48, 2., 18, 30), (48, 3., 18, 30), (64, 2., 18, 30), (32, 2., 12, 36)): n, z = keep[W]; t, e = values(z, W, s, range(lo, hi)); note(f"v{W}/{s}/{lo}-{hi}", t, e + n - size)
            blob = torch.empty(size)
'''
s = s[:a] + new + s[b:]; s = s.replace('  tail_study.py MODEL OUT.jsonl', '  tail_study3.py MODEL OUT.jsonl').replace('Variants: base = codec of FOLDER;', 'Third round (written by mk_tail3.py): fW/l = level l (half octaves finer) in the basis for the last W tokens; vW/s/a-b = f32/6 plus coded value residual of layers a to b - 1. Older variants: base = codec of FOLDER;')
open("tail_study3.py", "w", encoding="utf-8", newline="\n").write(s)
