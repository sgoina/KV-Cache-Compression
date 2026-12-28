s = open("tail_study.py", encoding="utf-8").read()
s = s.replace('EXACT = (8, 16, 32, 64, 128); QUANT = ((64, .5), (64, 1.), (64, 2.), (32, 1.), (128, 1.))', 'EXACT = (16, 32); QUANT = ((16, 1.), (16, 2.), (24, 1.), (32, 1.), (32, 1.5), (32, 2.), (32, 3.), (32, 4.))')
s = s.replace('  tail_study.py MODEL OUT.jsonl', '  tail_study2.py MODEL OUT.jsonl').replace('Variants: base', 'Second round (written by mk_tail2.py from tail_study.py): where in the tail (32 tokens) does the loss sit?\npG: projection without quantisation, value gain G; +g / -g: exact only in / everywhere but in the group g of six layers; K, V: only keys, only values exact.\nVariants: base')
s = s.replace('''            for W, s in QUANT:''', '''            W = 32; mix = lambda f: [tuple(torch.cat((y[:, :, :-W], (x if f(i, j) else y)[:, :, -W:]), 2) for j, (x, y) in enumerate(zip(a, b))) for i, (a, b) in enumerate(zip(kv, rec))]
            note("K", mix(lambda i, j: j == 0)); note("V", mix(lambda i, j: j == 1))
            for g in range(6): note(f"+{g}", mix(lambda i, j: i // 6 == g)); note(f"-{g}", mix(lambda i, j: i // 6 != g))
            y = codec._analyse(kv, L)
            for G in (1., 1.3):
                old = codec.cfg["vgain"]; codec.cfg["vgain"] = G; z = [(k.cpu(), v.cpu()) for g in range(m.GROUPS) for k, v in codec._group(y, g, L)]; codec.cfg["vgain"] = old; note(f"p{G}", [tuple(torch.cat((q[:, :, :-W], x[:, :, -W:]), 2) for x, q in zip(a, b)) for a, b in zip(z, rec)])
            del y, z
            for W, s in QUANT:''')
open("tail_study2.py", "w", encoding="utf-8", newline="\n").write(s)
