"""More averages, still no gradient steps: which decoded information should select the cluster? Books are added one after the other (each on the residual of the
earlier ones); a book sits before a stage and its key joins parts of the present token (decoded stages only), the token before, or the matched token.

  cbook2.py proxy       half log2(1 + residual^2 / step^2) on held-out calibration documents with the decoded references of the linear loop
  cbook2.py loop NAME.. the same variants in the closed loop"""
import fcntl, sys, time
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent))
import abuild as AB, nbuild as NB, ncodec as C
from cbook import nearest, fit_linear
CUR, P1, P2, MA = 3, 0, 1, 2
A = [(1, [(CUR, 64, 1.0)]), (2, [(CUR, 256, 1.0)])]
SETS = {"now": A, "prev0": [(0, [(P1, 256, 1.0)])] + A, "match0": [(0, [(MA, 256, 1.0)])] + A, "pair0": [(0, [(P1, 128, 1.0), (P2, 128, 0.7)])] + A,
        "join1": [(1, [(CUR, 64, 1.0), (P1, 64, 0.5)]), (2, [(CUR, 256, 1.0)])], "join12": [(1, [(CUR, 64, 1.0), (P1, 64, 0.5)]), (2, [(CUR, 256, 1.0), (P1, 64, 0.5)])],
        "add1": [(1, [(CUR, 64, 1.0)]), (1, [(CUR, 64, 1.0), (P1, 64, 0.7)]), (2, [(CUR, 256, 1.0)])], "twice2": A + [(2, [(CUR, 256, 1.0), (P1, 128, 0.7)])]}


class Net:
    def __init__(self, P, mw, cut): self.P, self.mw, self.cut, self.books, self.k, self.early, self.iw = P, mw, cut, [], 1, 0, torch.ones_like(mw)
    def key(self, spec, u, cur): return torch.cat([(cur if s == CUR else u[:, s])[:, :w] * g for s, w, g in spec], 1)

    def run(self, u, steps, coder, late=None):
        z = u.flatten(1) @ self.P; out = []; cur = u.new_zeros(len(u), 0)
        for j in range(len(self.cut) - 1):
            a, b = self.cut[j], self.cut[j + 1]
            for at, spec, C_, M in self.books:
                if at == j: z[:, a:] += M[nearest(self.key(spec, u, cur), C_)]
            out.append(coder(j, a, b, z[:, a:b])); cur = torch.cat(out, 1) * self.mw[:b]
        return out


def residual(net, X, Y, REF, t, upto):
    """what the linear part and the first `upto` books leave, for all coefficients (books correct from their own stage on)"""
    u = Y[REF[t]].float() * net.mw; z = u.flatten(1) @ net.P; y = Y[t].float() * net.mw
    for at, spec, C_, M in net.books[:upto]: z[:, net.cut[at]:] += M[nearest(net.key(spec, u, y), C_)]
    return X[t].float() - z, u, y


def fit_book(net, at, spec, X, Y, REF, TR, K, kappa=8.0, iters=10):
    keys = lambda t: net.key(spec, Y[REF[t]].float() * net.mw, Y[t].float() * net.mw); f = torch.cat([keys(t).half() for t in TR.split(16384)]); torch.manual_seed(at); C_ = f[torch.randperm(len(f), device="cuda")[:K]].float()
    for _ in range(iters):
        N, c = torch.zeros_like(C_), torch.zeros(K, device="cuda"); q = C_.square().sum(1)
        for a in f.split(65536): a = a.float(); i = nearest(a, C_, q); N.index_add_(0, i, a); c += torch.bincount(i, minlength=K)
        C_ = torch.where(c[:, None] > 0, N / c[:, None].clamp_min(1), f[torch.randint(len(f), (K,), device="cuda")].float())
    a = net.cut[at]; M, c = torch.zeros(K, X.size(1) - a, device="cuda"), torch.zeros(K, device="cuda"); n = len(net.books)
    for t in TR.split(8192): e, u, y = residual(net, X, Y, REF, t, n); i = nearest(net.key(spec, u, y), C_); M.index_add_(0, i, e[:, a:]); c += torch.bincount(i, minlength=K)
    net.books.append((at, spec, C_, M / (c[:, None] + kappa)))


def main(mode, names):
    from nlocal_data import docs, levels
    lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(0.82); t0 = time.time(); log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True); fine = 3.6
    D = docs(); r = D[0].size(1); g = torch.Generator().manual_seed(1); bases = torch.randint(-4, 9, (len(D),), generator=g).tolist(); lev = [levels(len(d), i) for i, d in enumerate(D)]; tr, va = [i for i in range(len(D)) if i % 8 != 7], [i for i in range(len(D)) if i % 8 == 7]
    var = sum(D[i].float().square().sum(0) for i in tr) / sum(len(D[i]) for i in tr); mw = (1 / (var + (1.5 * fine) ** 2 / 2).sqrt()).cuda(); vb = {b: [NB.Batch([(D[i].float(), lev[i], b, 0) for i in va], mw, 1, 0)] for b in (0, 4)}; tb = lambda S: NB.Batch([(D[i].float(), lev[i], bases[i], 0) for i in S], mw, 1, 0); fb = [NB.Batch([(D[i].float(), lev[i], 2, 0) for i in tr[::10]], mw, 1, 0)]; parts = [tr[i::4] for i in range(4)]
    ref = lambda b, at=0: (lambda t: torch.where((t % b.N >= 4)[:, None], torch.stack((t - 1, t - 2, b.m[:, 0]), 1) + at, -1))(torch.arange(b.n, device="cuda")); X, REF, SH, at = [], [], [], 0
    for S in parts: b = tb(S); REF.append(ref(b, at)); X.append(b.x.half()); SH.append(b.shift); at += b.n; del b
    X, REF, SH = torch.cat(X), torch.cat(REF), 1.5 * C.token_step(fine, torch.cat(SH)); TR = torch.nonzero(REF.amin(1) >= 0)[:, 0]; Y = torch.empty_like(X); rg = 0.4 * min(SH.square().mean().item() / 12, (1.5 * fine) ** 2 / 3)
    for t in torch.arange(at, device="cuda").split(8192): s = SH[t][:, None]; z = X[t].float() / s; Y[t] = (z.sign() * (z.abs() + 0.3).floor() * s).half()
    net = Net(fit_linear(X, Y, REF, TR, mw, rg), mw, [0, r]); torch.cuda.empty_cache(); q, tz = AB.fit_quantiser(fb, net, fine, rounds=3, block=32, log=lambda *a, **k: None)

    def loop():
        a = 0
        for S in parts: b = tb(S); Y[a:a + b.n] = b.loop(net, fine, tz, q["cls"])[0].half(); a += b.n; del b; torch.cuda.empty_cache()
    loop(); net.P = fit_linear(X, Y, REF, TR, mw, rg); q, tz = AB.fit_quantiser(fb, net, fine, rounds=4, block=32, log=lambda *a, **k: None); base = {b: NB.report(net, vb[b], fine, tz, q, 13.0, name=f"linear, base {b}") for b in vb}; loop(); log("linear done, tokens", len(TR), "of", at)
    val = {}
    for b in vb: v = vb[b][0]; y = v.loop(net, fine, tz, q["cls"])[0]; rf = ref(v); val[b] = (v.x, y, rf, torch.nonzero(rf.amin(1) >= 0)[:, 0], 1.5 * C.token_step(fine, v.shift))

    def proxy(n):
        out = []
        for b, (x, y, rf, t, s) in val.items(): out.append(sum(0.5 * torch.log2(1 + (residual(net, x, y, rf, i, n)[0] / s[i][:, None]).square()).sum().item() for i in t.split(4096)) / len(t))
        return out
    net.cut = [0, 64, 256, r]; zero = proxy(0); print("linear", [f"{v:.0f}" for v in zero], flush=True); keep = {}
    for name in names or SETS:
        net.books = []
        for at_, spec in SETS[name]: fit_book(net, at_, spec, X, Y, REF, TR, 8192)
        log(f"{name:8s} proxy", [f"{v:.0f} ({v / z - 1:+.1%})" for v, z in zip(proxy(len(net.books)), zero)], f"{sum(b[2].numel() + b[3].numel() for b in net.books) / 1e6:.0f}M numbers;")
        if mode == "loop":
            q2, t2 = AB.fit_quantiser(fb, net, fine, rounds=4, block=32, start=q, log=lambda *a, **k: None)
            for b in vb: n, d = NB.report(net, vb[b], fine, t2, q2, 13.0, name=f"  base {b}"); print(f"    {n / base[b][0] - 1:+.1%} bits, {d / base[b][1] - 1:+.1%} error, ratio at equal error about {100 * (base[b][0] / n * (base[b][1] / d) ** 1.46 - 1):+.0f}%", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2:])
