"""Assets of the codebook codec (bcodec.py) from the coefficient dumps of the calibration documents. No gradient training: ridge regression, k-means, cluster
means, symbol statistics. Stand-alone, needs one GPU with 16 GB or more and enough RAM for the dumps.

  bbuild.py '{"r": 2560, "K": 8192, "cut": [0, 64, 256], "out": "/content/outB"}'

Inputs: lat5/*.pt (coefficients on dic4), dic4.pt, basis_a.pt, metric.pt."""
import gc, json, os, sys, time
from pathlib import Path
import torch
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent))
import abuild as AB, bcodec as C, nbuild as NB
from nlocal_data import levels

NB.C = C; WIDE = 1.5          # Batch of nbuild with the closed loop of bcodec
t0 = time.time(); log = lambda *a, **k: print(*a, f"[{time.time() - t0:.0f}s]", flush=True)


def nearest(f, C_, half): return (2 * f @ C_.T - half).argmax(1)


class Data:
    """documents in host memory; rows of a batch of documents are coded side by side in segments of 1024 tokens"""
    def __init__(self, docs, mw, size=90000):
        self.mw = mw; self.groups, n = [[]], 0
        for d in docs:
            if n + len(d[0]) > size: self.groups.append([]); n = 0
            self.groups[-1].append(d); n += len(d[0])
        self.X, self.REF, self.SH, at = [], [], [], 0
        for g in self.groups: b = self.batch(g); t = torch.arange(b.n, device="cuda"); self.REF.append(torch.where((t % b.N >= 4)[:, None], torch.stack((t - 1, t - 2, b.m[:, 0]), 1) + at, -1).cpu()); self.X.append(b.x.half().cpu()); self.SH.append(b.shift.cpu()); at += b.n; del b
        self.X, self.REF, self.SH = torch.cat(self.X), torch.cat(self.REF), torch.cat(self.SH); self.TR = torch.nonzero(self.REF.amin(1) >= 0)[:, 0]; self.n = at; self.Y = torch.empty_like(self.X); self.G = None

    def batch(self, g): return NB.Batch([(d[0].float(), d[1], d[2], 0) for d in g], self.mw, 1, 0)

    def imitate(self, fine):
        for t in torch.arange(self.n).split(65536): s = WIDE * C.token_step(fine, self.SH[t].cuda())[:, None]; z = self.X[t].cuda().float() / s; self.Y[t] = (z.sign() * (z.abs() + 0.3).floor() * s).half().cpu()

    def loop(self, net, fine, tr, cls):
        a = 0; self.G = None; torch.cuda.empty_cache()
        for g in self.groups: b = self.batch(g); self.Y[a:a + b.n] = b.loop(net, fine, tr, cls)[0].half().cpu(); a += b.n; del b
        torch.cuda.empty_cache()

    def rows(self, size=16384):
        """scaled references, decoded values, original values of the usable tokens; the decoded values stay on the GPU, the originals are streamed in order"""
        if self.G is None: self.G = self.Y.cuda()
        for a in range(0, self.n, size): b = min(self.n, a + size); ref = self.REF[a:b].cuda(); ok = torch.nonzero(ref.amin(1) >= 0)[:, 0]; x = self.X[a:b].cuda()[ok].float(); yield (self.G[ref[ok].flatten()].float().view(len(ok), 3, -1) * self.mw).flatten(1), self.G[a:b][ok].float(), x


def fit_linear(D, ridge):
    r = D.X.size(1); G, H = torch.zeros(3 * r, 3 * r, device="cuda"), torch.zeros(3 * r, r, device="cuda")
    for u, _, x in D.rows(): G.addmm_(u.T, u); H.addmm_(u.T, x)
    G.diagonal().add_(len(D.TR) * ridge * D.mw.square().repeat(3) + 1e-4 * G.diagonal()); return torch.cholesky_solve(H, torch.linalg.cholesky(G))


def fit_book(D, net, j, K, kappa=8.0, iters=10):
    """adds stage j to the predictor: k-means of the decoded leading coefficients (weighted by nothing), shrunk means of what the earlier stages leave"""
    b = net.cut[j + 1]; r = D.X.size(1); f = torch.cat([(D.Y[a:a + 65536, :b].cuda().float() * D.mw[:b]).half() for a in range(0, D.n, 65536)])[D.TR.cuda()]; g = torch.Generator("cuda").manual_seed(j); C_ = f[torch.randperm(len(f), device="cuda", generator=g)[:K]].float()
    for i in range(iters):
        N, c = torch.zeros_like(C_), torch.zeros(K, device="cuda"); q = C_.square().sum(1)
        for a in f.split(65536): a = a.float(); i = nearest(a, C_, q); N.index_add_(0, i, a); c += torch.bincount(i, minlength=K)
        C_ = torch.where(c[:, None] > 0, N / c[:, None].clamp_min(1), f[torch.randint(len(f), (K,), device="cuda", generator=g)].float())
    C_, sc = pack(C_, 0.15); M, c = torch.zeros(K, r - b, device="cuda"), torch.zeros(K, device="cuda"); q = C_.square().sum(1); del f
    for u, y, x in D.rows():
        z = u @ net.P
        for l in range(j): bl = net.cut[l + 1]; z[:, bl:] += net.M[l][nearest(y[:, :bl] * D.mw[:bl], net.C[l], net.half[l])]
        i = nearest(y[:, :b] * D.mw[:b], C_, q); M.index_add_(0, i, x[:, b:] - z[:, b:]); c += torch.bincount(i, minlength=K)
    return (C_, sc), pack(M / (c[:, None] + kappa), None, O["mstep"])


STORE = {}


def pack(v, rel, step=None):
    """quantised as it will be stored -> (values, bytes); the asset entry is kept in STORE"""
    d, size = AB.matrix_encode(v, v.square().mean(1).sqrt() * rel if step is None else torch.full((len(v),), float(step), device="cuda")); q, s = C.matrix_decode(d); w = q.cuda().float() * s.cuda().float()[:, None]; STORE[id(w)] = d; KEEP.append(w); return w, size


KEEP = []


def report(net, vb, q, tr, fine, name, ref=None):
    out = {}
    for b, B in vb.items():
        n, d = NB.report(net, B, fine, tr, q, 13.0, log=lambda *a, **k: None); out[b] = (n, d); more = "" if ref is None else f" | {n / ref[b][0] - 1:+.1%} bits {d / ref[b][1] - 1:+.1%} error, ratio at equal error {100 * (ref[b][0] / n * (ref[b][1] / d) ** 1.46 - 1):+.0f}%"; log(f"{name} base {b}: {n:.0f} bits, {147456 * 8 / (n + 8):.0f}x, error {d:.0f}{more}")
    return out


def main():
    torch.set_grad_enabled(False); r, fine = O["r"], 3.6; basis = torch.load(O["dir"] + "/basis_a.pt", mmap=True); U = basis["U"][:r].cuda().float(); U4 = torch.load(O["dir"] + "/dic4.pt", mmap=True); log("dic4 entries", {k: (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in U4.items()}, "basis", {k: tuple(v.shape) for k, v in basis.items() if hasattr(v, "shape")})
    B = basis["B"].cuda().float()          # rows: basis A in dic4 coordinates; for a shorter basis the analysis changes a little because the rows of U are not orthogonal
    G = (U.double() @ U.T.double()); full = basis["U"].cuda().float(); X = (U.double() @ full.T.double()).float() @ B[:len(full)]; B = torch.linalg.solve(G, X.double()).float(); del full, X, G; log("analysis for r", r, "ready")
    files = sorted(Path(O["dir"] + "/lat5").glob("*.pt"))[:O["docs"]]; docs, acc, cnt = [], 0, 0; g = torch.Generator().manual_seed(5)
    for i, f in enumerate(files): d = torch.load(f, mmap=True); c = d["c"].cuda().float() @ B.T; c = c - c.mean(0); acc = acc + c.square().sum(0).double(); cnt += len(c); docs.append((c.half().cpu(), levels(len(c), i) if i % 2 else torch.zeros(len(c), dtype=torch.long), int(torch.randint(-4, 9, (1,), generator=g))))
    var = (acc / cnt).float(); mw = 1 / (var + (WIDE * fine) ** 2 / 2).sqrt(); va = [i for i in range(len(docs)) if i % 25 == 5]; tr = [i for i in range(len(docs)) if i % 25 != 5]; vb = {b: [NB.Batch([(docs[i][0].float(), torch.zeros_like(docs[i][1]), b, 0) for i in va[:10]], mw, 1, 0)] for b in (0, 2)}; fb = [NB.Batch([(docs[i][0].float(), docs[i][1], 2, 0) for i in tr[::max(1, len(tr) // 9)]], mw, 1, 0)]
    D = Data([docs[i] for i in tr], mw); del docs; gc.collect(); log(len(files), "documents,", cnt, "tokens,", len(D.TR), "for fitting"); quiet = lambda *a, **k: None; rg = 0.4 * min((WIDE * C.token_step(fine, D.SH)).square().mean().item() / 12, (WIDE * fine) ** 2 / 3)
    D.imitate(fine); net = C.Predictor(fit_linear(D, rg), [], [], [0, r], 1, mw); q, tz = AB.fit_quantiser(fb, net, fine, rounds=3, block=32, log=quiet); D.loop(net, fine, tz, q["cls"]); P = fit_linear(D, rg); col = (var + (WIDE * fine) ** 2 / 12).sqrt() * mw; col = col.repeat(3)
    def store_linear(P): dp, sp = AB.matrix_encode((P.T * col), torch.full((r,), WIDE * fine * (O["peps"] / (3 * r)) ** 0.5, device="cuda")); qq, s = C.matrix_decode(dp); net.P = (qq.cuda().float() * s.cuda().float()[:, None] / col).T.contiguous(); return dp, sp
    dp, sp = store_linear(P); q, tz = AB.fit_quantiser(fb, net, fine, rounds=4, block=32, log=quiet); base = report(net, vb, q, tz, fine, f"linear, stored in {sp / 2**20:.1f} MiB,"); D.loop(net, fine, tz, q["cls"]); ref = base
    if O["out"]:
        met = torch.load(O["dir"] + "/metric.pt"); k = met["k"]; N = U.shape[1]; s = (12 * O["noise"] * 73728 / (r * N * var.clamp_min(1e-6))).sqrt().minimum(3 * U.square().mean(1).sqrt()); u, su = AB.matrix_encode(U, s); w, ws = AB.pack_blocks((met["W"] * k).reshape(-1, 128, 128).cuda()); del U
    for num, v in enumerate(O["books"]):
        for turn in range(1 + v.get("again", 0)):          # a further turn: decoded values of the finished predictor, everything fitted again (changes the linear part: put such settings last)
            if turn: D.loop(net, fine, t2, q2["cls"]); dp, sp = store_linear(fit_linear(D, rg))
            STORE.clear(); KEEP.clear(); size = sp; net.C, net.M, net.half, net.cut = [], [], [], v["cut"] + [r]
            for j in range(len(v["cut"]) - 1): (c, s1), (m, s2) = fit_book(D, net, j, v["K"]); net.C.append(c); net.M.append(m); net.half.append(c.square().sum(1)); size += s1 + s2; log(f"  stage {j}: centroids {s1 / 2**20:.1f} MiB, corrections {s2 / 2**20:.1f} MiB, rms {m.square().mean().sqrt():.2f}")
            q2, t2 = AB.fit_quantiser(fb, net, fine, rounds=4, block=32, start=q, log=quiet); report(net, vb, q2, t2, fine, f"turn {turn}, books {json.dumps(v)}, {size / 2**20:.1f} MiB,", ref)
        if not O["out"]: continue
        folder = f"{O['out']}{num}"; os.makedirs(folder, exist_ok=True)
        a = dict(cfg=dict(groups=2, sketches=1, share=0.0, floor=0.05, gain=0.5, cap=48, base=0, safe=0, own_share=0.1, own_gain=0.5), l0=met["l0"].cpu().float(), mu=met["mu"].cpu().float(), prefix=met["prefix"].cpu(), fine=fine, block=int(q2["block"]), lam=float(q2["lam"]), U=u, W=w, W_scale=ws, wn=(met["wn"] * k).reshape(-1).cpu().float(),
                 P=dict(dp, col=(1 / col).cpu().float()), C=[STORE[id(x)] for x in net.C], M=[STORE[id(x)] for x in net.M], cut=list(net.cut), k=1, mw=mw.cpu().float(), cls=q2["cls"].to(torch.int16).cpu(), prob=q2["prob"].float().cpu(), off=q2["off"].cpu().half())
        torch.save(a, folder + "/assets.pt"); log(f"{folder}: assets {os.path.getsize(folder + '/assets.pt') / 2**20:.1f} MiB: basis {su / 2**20:.1f}, predictor {size / 2**20:.1f}, metric {w.numel() * 2 / 2**20:.1f}")


O = {**dict(r=2560, docs=500, out="", dir="/content", peps=0.02, mstep=0.5, noise=0.002, books=[dict(K=8192, cut=[0, 64, 256])]), **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})}
if __name__ == "__main__": print(json.dumps(O), flush=True); main()
