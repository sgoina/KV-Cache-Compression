"""Training-free staged predictor in the closed loop: linear prediction from t-1, t-2 and one matched token, then after each decoded stage the nearest of K
centroids (k-means on the decoded values) adds the mean residual of its cluster to the coefficients behind. Only averages of calibration data, no gradient steps.

  cbook.py '{"cut": [0, 64, 256], "K": 8192}'      rehearsal on the J1 basis against version 4, same documents and levels as nlocal.py"""
import fcntl, json, sys, time
from pathlib import Path
import torch
R = Path(__file__).resolve().parents[3]; sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).parent))
import abuild as AB, nbuild as NB, ncodec as C


def nearest(f, C, half=None): half = C.square().sum(1) if half is None else half; return torch.cat([(2 * a @ C.T - half).argmax(1) for a in f.split(8192)])


class Net:
    """interface of ncodec.Predictor. P [3 r, r] on references scaled by mw; stage j: key = decoded coefficients 0..cut[j+1], book C[j] [K, cut[j+1]], correction M[j] [K, r - cut[j+1]]"""
    def __init__(self, P, mw, cut): self.P, self.mw, self.cut, self.C, self.M, self.k, self.early, self.iw = P, mw, cut, [], [], 1, 0, torch.ones_like(mw)

    def run(self, u, steps, coder, late=None):
        z = u.flatten(1) @ self.P; out = []; n = len(self.cut) - 1
        for j in range(n):
            a, b = self.cut[j], self.cut[j + 1]; out.append(coder(j, a, b, z[:, a:b]))
            if j < len(self.C): z[:, b:] += self.M[j][nearest(torch.cat(out, 1) * self.mw[:b], self.C[j])]
        return out


def fit_linear(X, Y, REF, TR, mw, ridge):
    r = X.size(1); G, H = torch.zeros(3 * r, 3 * r, device="cuda"), torch.zeros(3 * r, r, device="cuda")
    for t in TR.split(4096): u = (Y[REF[t]].float() * mw).flatten(1); G.addmm_(u.T, u); H.addmm_(u.T, X[t].float())
    G.diagonal().add_(len(TR) * ridge * mw.square().repeat(3) + 1e-4 * G.diagonal()); return torch.cholesky_solve(H, torch.linalg.cholesky(G))


def fit_books(net, X, Y, REF, TR, K, kappa=8.0, iters=12, log=print):
    """stage by stage: k-means of the decoded leading coefficients, cluster means of what the earlier stages leave"""
    net.C, net.M = [], []; r = X.size(1); mw = net.mw
    for j in range(len(net.cut) - 2):
        b = net.cut[j + 1]; f = torch.cat([(Y[t, :b].float() * mw[:b]).half() for t in TR.split(65536)]); torch.manual_seed(j); C_ = f[torch.randperm(len(f), device="cuda")[:K]].float()
        for _ in range(iters):
            N, c = torch.zeros_like(C_), torch.zeros(K, device="cuda"); q = C_.square().sum(1)
            for a in f.split(65536): a = a.float(); i = nearest(a, C_, q); N.index_add_(0, i, a); c += torch.bincount(i, minlength=K)
            C_ = torch.where(c[:, None] > 0, N / c[:, None].clamp_min(1), f[torch.randint(len(f), (K,), device="cuda")].float())
        M, c = torch.zeros(K, r - b, device="cuda"), torch.zeros(K, device="cuda")
        for t in TR.split(16384):
            z = (Y[REF[t]].float() * mw).flatten(1) @ net.P
            for l in range(j): bl = net.cut[l + 1]; z[:, bl:] += net.M[l][nearest(Y[t, :bl].float() * mw[:bl], net.C[l])]
            i = nearest(Y[t, :b].float() * mw[:b], C_); M.index_add_(0, i, X[t, b:].float() - z[:, b:]); c += torch.bincount(i, minlength=K)
        net.C.append(C_); net.M.append(M / (c[:, None] + kappa)); del f


def main(O):
    from nlocal_data import docs, levels
    lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(0.82); t0 = time.time(); log = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True); fine = 3.6
    D = docs(); r = D[0].size(1); g = torch.Generator().manual_seed(1); bases = torch.randint(-4, 9, (len(D),), generator=g).tolist(); lev = [levels(len(d), i) for i, d in enumerate(D)]; tr, va = [i for i in range(len(D)) if i % 8 != 7], [i for i in range(len(D)) if i % 8 == 7]
    var = sum(D[i].float().square().sum(0) for i in tr) / sum(len(D[i]) for i in tr); mw = (1 / (var + (1.5 * fine) ** 2 / 2).sqrt()).cuda(); B = lambda S, base: NB.Batch([(D[i].float(), lev[i], base, 0) for i in S], mw, 1, 0); vb = {b: [B(va, b)] for b in (0, 4)}; tb = lambda S: NB.Batch([(D[i].float(), lev[i], bases[i], 0) for i in S], mw, 1, 0); fb = [B(tr[::10], 2)]; parts = [tr[i::4] for i in range(4)]
    X, REF, SH, at = [], [], [], 0
    for S in parts:
        b = tb(S); t = torch.arange(b.n, device="cuda"); REF.append(torch.where((t % b.N >= 4)[:, None], torch.stack((t - 1, t - 2, b.m[:, 0]), 1) + at, -1)); X.append(b.x.half()); SH.append(b.shift); at += b.n; del b
    X, REF, SH = torch.cat(X), torch.cat(REF), 1.5 * C.token_step(fine, torch.cat(SH)); TR = torch.nonzero(REF.amin(1) >= 0)[:, 0]; Y = torch.empty_like(X); rg = 0.4 * min(SH.square().mean().item() / 12, (1.5 * fine) ** 2 / 3)
    for t in torch.arange(at, device="cuda").split(8192): s = SH[t][:, None]; z = X[t].float() / s; Y[t] = (z.sign() * (z.abs() + 0.3).floor() * s).half()
    net = Net(fit_linear(X, Y, REF, TR, mw, rg), mw, [0, r]); log("tokens", len(TR), "of", at)
    torch.cuda.empty_cache(); q, tz = AB.fit_quantiser(fb, net, fine, rounds=3, block=32, log=lambda *a, **k: None)

    def loop():          # decoded training values of the present predictor
        a = 0
        for S in parts: b = tb(S); Y[a:a + b.n] = b.loop(net, fine, tz, q["cls"])[0].half(); a += b.n; del b; torch.cuda.empty_cache()
    loop(); net.P = fit_linear(X, Y, REF, TR, mw, rg); q, tz = AB.fit_quantiser(fb, net, fine, rounds=4, block=32, log=lambda *a, **k: None); base = {b: NB.report(net, vb[b], fine, tz, q, 13.0, name=f"linear, base {b}") for b in vb}; log("linear done"); loop()
    for K in O["K"]:
        for cut in O["cuts"]:
            net.cut = cut + [r]; fit_books(net, X, Y, REF, TR, K); log(f"books K {K} cut {cut}: {sum(m.numel() for m in net.M + net.C) / 1e6:.0f}M numbers"); q2, t2 = AB.fit_quantiser(fb, net, fine, rounds=4, block=32, start=q, log=lambda *a, **k: None)
            for b in vb: n, d = NB.report(net, vb[b], fine, t2, q2, 13.0, name=f"  base {b}"); print(f"    {n / base[b][0] - 1:+.1%} bits, {d / base[b][1] - 1:+.1%} error, ratio at equal error about {100 * (base[b][0] / n * (base[b][1] / d) ** 1.46 - 1):+.0f}%", flush=True)
            log("")


if __name__ == "__main__": main({**dict(K=[8192], cuts=[[0, 64, 256]], base=2), **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})})
