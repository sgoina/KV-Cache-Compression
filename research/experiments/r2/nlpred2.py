"""Architectures for the hierarchical predictor (same offline test as nlpred.py, J1 coefficients, held-out documents).

Stage j codes the coefficients cut[j]:cut[j+1]. Its prediction is linear in the references plus a network that also sees everything decoded so far of the
same token: p_j = (P x)_j + out_j(act(ref_in(x) + sum_i own_i(innovation of stage i))). Teacher forcing uses the quantised values of the previous stages."""
import fcntl, json, random, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(Path(__file__).parent)); import sim
lock = open(R / "reports/ops/gpu.lock", "a"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
step, theta, dev = 5.4, 0.2, "cuda"; files = sorted((R / ".cache/r2/lat").glob("*.pt")); torch.manual_seed(0); t0 = time.time()


def quant(x): z = x / step; q = z.sign() * (z.abs() + 0.5 - theta).floor(); return q, (q - 0.05 * q.sign()) * step


docs = [torch.load(f)["c"] for f in files]; X = [(d.to(dev).float() - d.to(dev).float().mean(0)).half() for d in docs]; del docs; r = X[0].size(1); tr = [i for i in range(len(X)) if i % 8 != 7]; va = [i for i in range(len(X)) if i % 8 == 7]
var = sum(X[i].float().square().sum(0) for i in tr) / sum(len(X[i]) for i in tr); mw = 1 / (var + step ** 2 / 2).sqrt()


def refs(i):
    x = X[i].float(); a = x * mw; a = (a / a.norm(dim=1, keepdim=True)).half(); T = len(x); m = torch.zeros(T, 2, dtype=torch.long, device=dev)
    for s in range(0, T, 2048): n = min(T, s + 2048) - s; C = (a[s:s + n] @ a.T).float(); C.masked_fill_(torch.arange(T, device=dev)[None] >= torch.arange(s, s + n, device=dev)[:, None] - 2, -2.0); m[s:s + n] = C.topk(2, 1).indices
    t = torch.arange(T, device=dev); return torch.stack((t - 1, t - 2, m[:, 0], m[:, 1]), 1)


Y = [quant(x.float())[1].half() for x in X]; M = [refs(i) for i in range(len(X))]; off = torch.tensor([0] + [len(x) for x in X]).cumsum(0).tolist(); YA, XA = torch.cat(Y), torch.cat(X); RA = torch.cat([m + o for m, o in zip(M, off)]); del X, Y
pick = lambda S: torch.cat([torch.arange(off[i] + 8, off[i + 1], device=dev) for i in S]); TR, VA = pick(tr), pick(va); ref = lambda t: YA[RA[t]].float().flatten(1)
G, H = torch.zeros(4 * r, 4 * r, device=dev), torch.zeros(4 * r, r, device=dev)
for t in TR.split(4096): x = ref(t); G.addmm_(x.T, x); H.addmm_(x.T, XA[t].float())
G.diagonal().add_(len(TR) * (0.4 * step ** 2 / 12 + 1e-3)); P = torch.cholesky_solve(H, torch.linalg.cholesky(G)).T.contiguous(); del G, H; torch.cuda.empty_cache()
iv = sum((XA[t].float() - ref(t) @ P.T).square().sum(0) for t in TR.split(4096)) / len(TR); wt = 1 / (iv + step ** 2 / 4); print(f"ready {time.time() - t0:.0f}s", flush=True)


def report(name, predict):
    bits = err = n = 0
    for i in va:
        qs = []
        with torch.no_grad():
            for a in torch.arange(off[i] + 8, off[i + 1], device=dev).split(2048): x = XA[a].float(); p, q, y = predict(a, x); qs.append(q); err += (x - y).square().sum().item(); n += len(a)
        bits += sim.coef_bits(torch.cat(qs), 32, "energy")
    global B0, E0
    if name == "linear": B0, E0 = bits, err
    print(f"{name:44s} {bits / n:7.0f} bits/token, error {err / n:7.0f}  against linear: {bits / B0 - 1:+.1%} bits, {err / E0 - 1:+.1%} error   {time.time() - t0:.0f}s", flush=True)


def lin(t, x): p = ref(t) @ P.T; q, y = quant(x - p); return p, q, p + y


class Net(nn.Module):
    def __init__(self, cut, width=2048, top=None, deep=False, drop=0.1):
        super().__init__(); self.cut = list(cut) + [r]; self.top = top or r; self.inp = nn.Linear(5 * self.top, width); self.own = nn.ModuleList(nn.Linear(b - a, width, bias=False) for a, b in zip(self.cut, self.cut[1:-1])); self.out = nn.ModuleList(nn.Linear(width, b - a) for a, b in zip(self.cut, self.cut[1:])); self.mid = nn.ModuleList(nn.Linear(width, width) for _ in self.out) if deep else None; self.drop = nn.Dropout(drop); self.norm = nn.LayerNorm(width)
        for o in self.out: nn.init.zeros_(o.weight); nn.init.zeros_(o.bias)

    def forward(self, x, target):
        """teacher forcing: prediction, integer codes, reconstruction"""
        k = self.top; p = x @ P.T; h = self.inp(torch.cat([v[:, :k] * mw[:k] for v in x.view(-1, 4, r).unbind(1)] + [p[:, :k] * mw[:k]], 1)); ps, qs, ys = [], [], []
        for j, (a, b) in enumerate(zip(self.cut, self.cut[1:])):
            z = self.drop(F.gelu(self.norm(h)))
            if self.mid is not None: z = z + self.drop(F.gelu(self.mid[j](z)))
            pj = p[:, a:b].float() + self.out[j](z).float() * wt[a:b].rsqrt(); q, e = quant(target[:, a:b] - pj.detach()); ps.append(pj); qs.append(q); ys.append(pj.detach() + e)
            if j < len(self.own): h = h + self.own[j]((ys[-1] - p[:, a:b].float()) * wt[a:b].sqrt())
        return torch.cat(ps, 1), torch.cat(qs, 1), torch.cat(ys, 1)


def train(net, epochs=12, lr=6e-4, loss="mse", wd=0.05, batch=1024):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd); steps = epochs * (len(TR) // batch); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.1); i = 0
    while i < steps:
        for t in TR[torch.randperm(len(TR), device=dev)].split(batch):
            if i >= steps: break
            with torch.autocast("cuda", torch.bfloat16): target = XA[t].float(); p, _, _ = net(ref(t), target)
            e = p - target; l = (e.square() * wt).sum(1).mean() / r if loss == "mse" else ((1 + (e / step * 2).square()).log() * 0.5).sum(1).mean() / r; opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step(); i += 1
    return net.eval()


report("linear", lin); VARIANTS = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [dict(cut=[0, 32, 128, 512]), dict(cut=[0, 64, 256, 768], top=768), dict(cut=[0, 32, 128, 512], loss="log"), dict(cut=[0, 32, 128, 512], deep=True), dict(cut=[0, 16, 64, 192, 512, 1024], top=1024)]
for v in VARIANTS:
    torch.manual_seed(0); a = dict(v); loss, epochs, lr = a.pop("loss", "mse"), a.pop("epochs", 12), a.pop("lr", 6e-4); net = train(Net(**a).to(dev), loss=loss, epochs=epochs, lr=lr); report(f"{json.dumps(v)} {sum(p.numel() for p in net.parameters()) / 1e6:.0f}M", lambda t, x: net(ref(t), x)); del net; torch.cuda.empty_cache()
