"""CPU check of three suggestions: (1) similar layer groups predict each other, (2) all layers in one transform, (3) Hadamard before quantisation.

Part A: rows of 6 layer groups x 1,280 first-stage values (rd/z.pt; every 8th calibration document held out). Bits per token by the Gaussian test channel
(reverse water-filling) at equal total error, transforms and predictors fitted on training rows, measured on held-out rows.
Part B: real coefficients (lat/*.pt), dead-zone quantiser, ideal adaptive code length per channel, equal squared error."""
import sys, math, glob, torch
torch.set_num_threads(8); torch.set_grad_enabled(False); torch.manual_seed(0)
R = sys.argv[1]; part = sys.argv[2]; ERR = [float(v) for v in sys.argv[3].split(",")]; torch.set_num_threads(3)

def eig(a): e, U = torch.linalg.eigh(a.T @ a / len(a)); return e.clamp_min(1e-12), U

def channel(a, e, U, D):
    """forward test channel at distortion D per direction -> noisy reconstruction"""
    y = a @ U; g = (1 - D / e).clamp_min(0); return (y * g + (D * g).sqrt() * torch.randn_like(y)) @ U.T

def cost(v, e, U, D):
    """bits per token and error of held-out rows coded with the model variances e"""
    y2 = (v @ U).square().mean(0); on = e > D; bits = (0.5 * (e / D).log2() + (y2 / e - 1) * 0.5 / math.log(2) * 1.0)[on].sum().item(); err = (y2[~on].sum() + D * on.sum()).item(); return bits, err

def ridge(X, Y, k=0.02): G = X.T @ X; G.diagonal().add_(k * G.diagonal().mean()); return torch.linalg.solve(G, X.T @ Y)

if part == "A":
    d = torch.load(R + "/rd/z.pt", mmap=True); zt, zv = d["zt"].float(), d["zv"].float(); print("rows", tuple(zt.shape), tuple(zv.shape), flush=True); G = 6
    if len(zt) > 60000: zt = zt[torch.randperm(len(zt))[:60000]]
    tot = zv.square().sum((1, 2)).mean().item(); show = sys.argv[4] == "table"
    if show:
        pre = [ridge(zt[:, a], zt[:, b]) for a in range(G) for b in range(G)]
        print("share of held-out energy of group (column) explained by one other group (row), linear map, unquantised")
        for a in range(G): print(a, " ".join("  -  " if a == b else "%.3f" % (1 - (zv[:, b] - zv[:, a] @ pre[a * G + b]).square().sum().item() / zv[:, b].square().sum().item()) for b in range(G)), flush=True)
        sys.exit()
    n6 = 1280; X, V = zt.flatten(1), zv.flatten(1); Ct, Cv = X.T @ X / len(X), V.T @ V / len(V); del X, V; at = lambda ii: torch.cat([torch.arange(i * n6, (i + 1) * n6) for i in ii])
    def run(kind, D):
        """second moments only: decoded rows y = x + quantisation error; the predictor is a ridge map of the decoded rows of the source groups.
        Error of the test channel per direction min(e, D), uncorrelated with the decoded row (backward channel), so E[y y'] = E[x x'] - E, E[x y'] of other groups = E[x y']"""
        B = E = 0; N = n6 * G; Yt, Yv = torch.zeros(N, N), torch.zeros(N, N); Zt, Zv = torch.zeros(N, N), torch.zeros(N, N)          # Y = E[y y'], Z = E[y x']
        for g in range(G):
            src = {"alone": [], "pair": [g - 1] if g % 2 else [], "chain": [g - 1] if g else [], "all before": list(range(g))}[kind]; me = at([g]); T = n6
            St, Sv = Ct[me][:, me], Cv[me][:, me]; K = None
            if src:
                i = at(src); A = Yt[i][:, i].clone(); A.diagonal().add_(0.02 * A.diagonal().mean()); K = torch.linalg.solve(A, Zt[i][:, me]); f = lambda C, Y, Z: C - K.T @ Z - Z.T @ K + K.T @ Y @ K; St, Sv = f(St, Yt[i][:, i], Zt[i][:, me]), f(Sv, Yv[i][:, i], Zv[i][:, me])
            e, U = torch.linalg.eigh((St + St.T) / 2); e = e.clamp_min(1e-12); gain = (1 - D / e).clamp_min(0); P = (U * gain) @ U.T; Q = (U * (D * gain)) @ U.T
            y2 = ((U.T @ Sv) * U.T).sum(1); on = e > D; B += (0.5 * (e / D).log2() + (y2 / e - 1) * 0.5 / math.log(2))[on].sum().item(); E += (((1 - gain) ** 2) * y2 + D * gain).sum().item()
            for C, Y, Z in ((Ct, Yt, Zt), (Cv, Yv, Zv)):          # y_g = K' y_src + P (x_g - K' y_src) + noise(Q)
                R0 = (torch.eye(n6) - P) @ K.T if src else None; Zg = P @ C[me]; Yg = P @ Z[:, me].T
                if src: Zg = Zg + R0 @ Z[i]; Yg = Yg + R0 @ Y[i]
                Yself = Yg[:, i] @ R0.T if src else 0; Zself = Zg[:, me]; Yself = Yself + Zself @ P.T + Q; Yg[:, me] = Yself; Z[me] = Zg; Y[me] = Yg; Y[:, me] = Yg.T; Y[me[0]:me[-1] + 1, me[0]:me[-1] + 1] = (Yself + Yself.T) / 2
        return B, E
    for target in ERR:
        for kind in sys.argv[4].split(","):
            if kind == "joint": J = eig(zt.flatten(1)); f = lambda D: cost(zv.flatten(1), *J, D) if False else None; y2 = (zv.flatten(1) @ J[1]).square().mean(0); g_ = lambda D: (1 - D / J[0]).clamp_min(0); f = lambda D: ((0.5 * (J[0] / D).log2() + (y2 / J[0] - 1) * 0.5 / math.log(2))[J[0] > D].sum().item(), ((1 - g_(D)) ** 2 * y2 + D * g_(D)).sum().item())
            else: f = lambda D: run(kind, D)
            lo, hi, pts = target * tot / 3000, target * tot / 100, []
            for _ in range(5):
                mid = math.sqrt(lo * hi); b, e = f(mid); pts.append((e / tot, b)); lo, hi = (lo, mid) if e / tot > target else (mid, hi)
            up = min((p for p in pts if p[0] >= target), default=None); dn = max((p for p in pts if p[0] < target), default=None)
            b = up[1] + (dn[1] - up[1]) * (up[0] - target) / (up[0] - dn[0]) if up and dn else float("nan"); print(f"error {target:.2f}: {kind:10s} {b:7.0f} bits/token  points {[(round(x, 3), round(y)) for x, y in sorted(pts)]}", flush=True)
else:
    def H(n):
        h = torch.ones(1, 1)
        while len(h) < n: h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
        return h / math.sqrt(n)
    def code(x, st, dz=0.62):
        """dead-zone quantiser with centroid per channel; adaptive entropy per channel; returns bits per token, squared error"""
        a = x.abs() / st; k = (a + 1 - dz).floor(); s = (k * x.sign()).clamp(-20, 20).long() + 20; T, r = x.shape
        h = torch.zeros(r, 41).scatter_add_(1, s.T, torch.ones(r, T)); p = h / T; bits = -(p * p.clamp_min(1e-12).log2()).sum().item()
        flat = (torch.arange(r)[None] * 41 + s).flatten(); m = (torch.zeros(r * 41).scatter_add_(0, flat, x.flatten()) / h.flatten().clamp_min(1)); return bits, (x - m[flat].view(T, r)).square().sum(1).mean().item()
    def at_error(x, err):
        rms = math.sqrt(err / x.size(1)); lo, hi = rms * 0.5, rms * 30
        for _ in range(13):
            mid = math.sqrt(lo * hi); lo, hi = (lo, mid) if code(x, mid)[1] > err else (mid, hi)
        return code(x, lo)
    files = sorted(glob.glob(R + "/lat/*.pt"))[::max(1, len(glob.glob(R + "/lat/*.pt")) // 6)][:4]; tab = {}
    for f in files:
        c = torch.load(f)["c"].float()[:3000, :2048]; c = c - c.mean(0); tot = c.square().sum(1).mean().item(); big = H(2048); sm = H(8)
        for share in ERR:
            for name, x in (("plain", c), ("Hadamard 8 neighbours", (c.view(-1, 256, 8) @ sm).flatten(1)), ("Hadamard all 2,048", c @ big)):
                tab.setdefault((share, name), []).append(at_error(x, share * tot)[0])
        print(f.split("/")[-1], flush=True)
    for (s, n), v in tab.items(): print(f"error {s:.2f} {n:24s} {sum(v) / len(v):7.0f} bits/token  {100 * (sum(v) / sum(tab[(s, 'plain')]) - 1):+.1f}%")
