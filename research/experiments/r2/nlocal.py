"""Local rehearsal of the version 5 predictor on the older J1 basis (r = 2304, 99 documents, 437K tokens): training, closed-loop fit of the entropy coder,
weight storage, comparison with the linear predictor of version 4 on the same held-out documents and levels.

  nlocal.py '{"width": 2048, "steps": 6000}'"""
import fcntl, json, sys, time
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent))
import abuild as AB, acodec as A, nbuild as NB, ncodec as C
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); t0 = time.time(); fine = 3.6; log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
O = dict(width=2048, steps=6000, top=768, cut=[0, 32, 128, 512], k=1, early=0, linear=True, lr=6e-4, noise=0.45, tail=0.25, batch=1024, save="", sweeps=2, drop=0.1); O.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}); print(json.dumps(O), flush=True)


def levels(n, seed):
    """synthetic precision levels: 30% of the tokens above 0, correlated between neighbours"""
    g = torch.Generator().manual_seed(seed); e = torch.randn(n, generator=g); v = torch.empty(n); s = 0.0
    for i, a in enumerate(e.tolist()): s = 0.6 * s + 0.8 * a; v[i] = s
    p = torch.tensor([.68, .84, .92, .96, .98, .99, .995, .998]); return torch.bucketize(v, v.quantile(p)).clamp(0, 8)


files = sorted((R / ".cache/r2/lat").glob("*.pt")); docs = [(lambda c: c - c.mean(0))(torch.load(f)["c"].float()).half() for f in files]; r = docs[0].size(1); rng = torch.Generator().manual_seed(1); bases = torch.randint(-4, 9, (len(docs),), generator=rng).tolist(); lev = [levels(len(d), i) for i, d in enumerate(docs)]
tr, va = [i for i in range(len(docs)) if i % 8 != 7], [i for i in range(len(docs)) if i % 8 == 7]; n = sum(len(docs[i]) for i in tr); var = sum(docs[i].float().square().sum(0) for i in tr) / n; step = 1.5 * fine; mw = (1 / (var + step ** 2 / 2).sqrt()).cuda(); log("tokens", n)
with torch.no_grad():
    if O["linear"]:
        G = [tr[i::8] for i in range(8)]; bl = [AB.Batch([(docs[i].float(), lev[i], bases[i], 0) for i in g[:7]], mw) for g in G[:3]]; P = AB.fit_predictor(bl, fine); fb = [AB.Batch([(docs[i].float(), lev[i], 2, 0) for i in tr[::10]], mw)]; q4, t4 = AB.fit_quantiser(fb, P, fine, rounds=3, block=32, log=lambda *a, **k: None); P = AB.fit_predictor(bl, fine, tr=t4, cls=q4["cls"], P=P); q4, t4 = AB.fit_quantiser(fb, P, fine, rounds=3, start=q4, block=32, log=lambda *a, **k: None); del bl, fb
        for base in (0, 4):
            b = AB.Batch([(docs[i].float(), lev[i], base, 0) for i in va], mw); y, k, o, e = b.loop(P, fine, t4, q4["cls"]); log(f"version 4, base {base}: {AB.code_length(k, o, e, q4['prob'].cuda()) / b.n:.0f} bits/token + 26, squared error per token {(b.x - y).square().sum().item() / b.n:.0f}"); del b, y, k, o, e
        del P; torch.cuda.empty_cache()
    s = NB.Shard([(docs[i], 2 * lev[i] - bases[i]) for i in tr], mw, O["k"], O["early"]); s.start(fine); h = NB.Shard([(docs[i], 2 * lev[i] - bases[i]) for i in va], mw, O["k"], O["early"]); h.start(fine); skips, iw = NB.linear_start([s], fine, mw); log("linear start")
cut = O["cut"] + [r]; w = NB.init_net(r, cut, O["width"], O["top"], O["k"], O["early"], skips); T = NB.Trainer(w, cut, O["top"], O["k"], O["early"], mw, iw, fine, lr=O["lr"], steps=O["steps"], drop=O["drop"]); log(f"network {sum(p.numel() for p in w.values()) / 1e6:.0f}M parameters, skip {sum(p.numel() for n, p in w.items() if n.startswith('skip')) / 1e6:.0f}M; before training: loss {'%.4f bits %.0f error %.0f' % NB.evaluate(T.net, h, fine)}")
while T.i < O["steps"]:
    if O["noise"] and T.i >= (1 - O["tail"]) * O["steps"] and not T.noise: log(f"step {T.i}: weight noise on; held out: {'%.4f bits %.0f error %.0f' % NB.evaluate(T.net, h, fine)}"); T.noise = O["noise"]
    e0 = T.i; T.visit(s)
    if T.i // 1500 > e0 // 1500: log(f"step {T.i}: training loss {T.avg.item():.4f}, held out {'%.4f bits %.0f error %.0f' % NB.evaluate(T.net, h, fine)}")
with torch.no_grad():
    fb = [NB.Batch([(docs[i].float(), lev[i], 2, 0) for i in tr[::10]], mw, O["k"], O["early"])]; vb = {base: [NB.Batch([(docs[i].float(), lev[i], base, 0) for i in va], mw, O["k"], O["early"])] for base in (0, 4)}; del s, h; torch.cuda.empty_cache()
    for rel in ([None] + [O["noise"]] * bool(O["noise"]) + [0.3, 0.6]):
        net = T.net
        if rel: sto = NB.store(w, rel); net = C.Predictor(sto[2], cut, O["top"], O["k"], O["early"], mw, iw); log(f"stored with step {rel} rms: {sto[1] / 2**20:.1f} MiB")
        else: net = C.Predictor({n: p.detach() for n, p in w.items()}, cut, O["top"], O["k"], O["early"], mw, iw)
        q, t = AB.fit_quantiser(fb, net, fine, rounds=5, block=32, log=(print if rel is None else lambda *a, **k: None)); t1 = time.time()
        for base in (0, 4): NB.report(net, vb[base], fine, t, q, 13.0 * O["k"] if not O["early"] else 0.0, name=f"  version 5, weight step {rel}, base {base}")
        log(f"closed loop of {vb[0][0].n} tokens in {(time.time() - t1) / 2:.1f} s")
if O["save"]: torch.save(dict(w={n: p.detach().half().cpu() for n, p in w.items()}, O=O, cut=cut, iw=iw.cpu(), mw=mw.cpu(), q={k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in q.items()}), R / ".cache/r2" / O["save"])
