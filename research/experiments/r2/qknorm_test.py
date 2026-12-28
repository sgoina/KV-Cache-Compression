"""Idea from Qwen3's QK-Norm: before RoPE every key satisfies sum_i (k_i / w_i)^2 = 128, so the decoded direction gives a second estimate of the key norm.
CPU, one development cache, decoded by a candidate folder. Error of the coded norm, the derived norm and their best mix (weights fitted on even tokens, measured on odd ones).   qknorm_test.py FOLDER CACHE.pt MODEL N"""
import glob, importlib.util, json, sys, torch
from safetensors import safe_open
sys.dont_write_bytecode = True; torch.set_num_threads(5); N = int(sys.argv[4])
s = importlib.util.spec_from_file_location("c", sys.argv[1] + "/compress.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); c = m.KVCompressor(None, None)
kv = [(k[:, :, :N].clone(), v[:, :, :N].clone()) for k, v in torch.load(sys.argv[2], map_location="cpu", mmap=True)]; hat = c.decompress(c.compress(kv, None, dict(input_ids=torch.zeros(1, N, dtype=torch.long))))
index = json.load(open(sys.argv[3] + "/model.safetensors.index.json"))["weight_map"]; cos, sin = m.rope_tables(torch.arange(3, N), "cpu"); A, B, T, W, KE, VE = [], [], [], [], [], []
for i in range(36):
    n = f"model.layers.{i}.self_attn.k_norm.weight"; w = safe_open(sys.argv[3] + "/" + index[n], "pt").get_tensor(n).float(); k, h = (m.rotate(x[i][0][0, :, 3:].float(), cos, -sin) for x in (kv, hat))
    W.append(((k / w).square().sum(-1) / 128).sqrt()); t = k.norm(dim=-1); a = h.norm(dim=-1); u = h / a[..., None]; T.append(t.log()); A.append(a.log()); B.append((128 / (u / w).square().sum(-1)).sqrt().log()); KE.append(((h - k).norm() / k.norm()).item()); VE.append(((hat[i][1] - kv[i][1])[0, :, 3:].float().norm() / kv[i][1][0, :, 3:].float().norm()).item())
T, A, B, W = (torch.stack(x) for x in (T, A, B, W)); r = lambda e: 100 * e.square().mean().sqrt().item(); ev, od = slice(0, None, 2), slice(1, None, 2)
print("identity on original keys: mean %.4f, spread %.4f" % (W.mean(), W.std())); print("key error by layer", [round(x, 2) for x in KE]); print("value error by layer", [round(x, 2) for x in VE])
a, b, t = A - A[..., ev].mean(-1, True), B - B[..., ev].mean(-1, True), T - T[..., ev].mean(-1, True); X = torch.stack((a[..., ev].flatten(), b[..., ev].flatten()), 1); q = torch.linalg.lstsq(X, t[..., ev].flatten()[:, None]).solution[:, 0]; q1 = (X[:, 0] @ t[..., ev].flatten() / X[:, 0].square().sum()).item()
print("log-norm error in % on odd tokens: coded {:.2f}, derived {:.2f}, coded after centring and scaling {:.2f}, mix {:.2f}, weights {}".format(r((A - T)[..., od]), r((B - T)[..., od]), r(q1 * a[..., od] - t[..., od]), r(q[0] * a[..., od] + q[1] * b[..., od] - t[..., od]), [round(x, 3) for x in q.tolist()]))
