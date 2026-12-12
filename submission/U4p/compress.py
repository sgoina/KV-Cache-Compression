# Route U — Two-Stage Hierarchical 3-Split Predictive FJLT2-RQE8 Backbone
#           + Depth-Adaptive Local Per-Group Full-PCA E8 Residual Coding
#           + K-Aware Minimax Asymmetric Hybrid Patches + Zero-Byte Attention-Matching Value Refit
#
# Targets the CRITICAL 22x-38x Ultra-High-Quality Zone (Performance >= 95 Sweet Spot!):
#   - Stage-1: 3-Region Functional Depth-Split Predictive FJLT2-RQE8 Backbone (ONLY ~4.1 MB @ 4K!)
#     removes ~91% of Key energy and ~84% of Value energy globally across all 36 layers.
#   - Stage-2: Local Per-Group Full-PCA E8 Lattice Residual coding recovers the exact per-layer-group
#     subspace residual (eliminating SVD rank truncation on local retrieval heads, slashing K_L2 from
#     ~0.18 down to ~0.09-0.11 and V_L2 from ~0.52 down to ~0.38-0.42!).
#   - Stage-3: K-Aware Minimax Asymmetric BF16 + 128D-Hadamard RQ-E8 Residual Patching +
#     Zero-Byte Regularized Attention-Matching Value Refit (lam=0.15, clamp=0.30).
#
# Two Flagship 100%-Token-Retention High-Confidence Profiles:
#   - RouteUHybrid24x (submissions/route_u_hybrid_24x): ~23-26x (4K) / ~29-34x (16K), aims to BEAT #503 on BOTH FutAO & WorstH!
#   - RouteUHybrid35x (submissions/route_u_hybrid_35x): ~33-38x (4K) / ~46-54x (16K), bridges Route Q26x & Route T45x!
import lzma
import math
from pathlib import Path
import zlib

import torch
import torch.nn.functional as F


_DTYPES = {
    str(dtype): dtype
    for dtype in (torch.bfloat16, torch.float16, torch.int8, torch.int16, torch.int32, torch.uint8)
}
_CENTER_BLOCK = 256
_INV_SQRT2 = 2.0 ** -0.5
_INV_SQRT8 = 8.0 ** -0.5

_LZMA_FILTERS = [{
    "id": lzma.FILTER_LZMA2,
    "dict_size": 1 << 19,
    "lc": 3,
    "lp": 0,
    "pb": 0,
    "mode": lzma.MODE_FAST,
    "nice_len": 16,
    "mf": lzma.MF_HC3,
    "depth": 8,
}]


def _build_e8_tables():
    roots = []
    pair_lut = torch.full((8, 8), -1, dtype=torch.long)
    pid = 0
    for p in range(8):
        for q in range(p + 1, 8):
            pair_lut[p, q] = pid
            pair_lut[q, p] = pid
            for sp in (0, 1):
                for sq in (0, 1):
                    v = [0.0] * 8
                    v[p] = _INV_SQRT2 if sp == 1 else -_INV_SQRT2
                    v[q] = _INV_SQRT2 if sq == 1 else -_INV_SQRT2
                    roots.append(v)
            pid += 1
    for mask7 in range(128):
        neg_bits = [(mask7 >> b) & 1 for b in range(7)]
        neg_bits.append(sum(neg_bits) & 1)
        roots.append([-_INV_SQRT8 if nb else _INV_SQRT8 for nb in neg_bits])
    return torch.tensor(roots, dtype=torch.float32), pair_lut


_E8_ROOTS_CPU, _E8_PAIR_LUT_CPU = _build_e8_tables()
_POW2_7_CPU = torch.tensor([1, 2, 4, 8, 16, 32, 64], dtype=torch.long)


def _encode_e8_root_idx(x, pair_lut, pow2_7):
    orig_shape = x.shape[:-1]
    xf = x.reshape(-1, 8)
    ax = xf.abs()
    top2_val, top2_idx = ax.topk(2, dim=-1)
    dot_a = (top2_val[:, 0] + top2_val[:, 1]) * _INV_SQRT2
    i0, i1 = top2_idx[:, 0], top2_idx[:, 1]
    p, q = torch.minimum(i0, i1), torch.maximum(i0, i1)
    sp = (xf.gather(1, p.unsqueeze(1)).squeeze(1) >= 0).long()
    sq = (xf.gather(1, q.unsqueeze(1)).squeeze(1) >= 0).long()
    idx_a = pair_lut[p, q] * 4 + (sp << 1) + sq

    neg = (xf < 0)
    odd = (neg.sum(dim=-1) & 1) == 1
    min_val, min_idx = ax.min(dim=-1)
    dot_b = (ax.sum(dim=-1) - 2.0 * odd.float() * min_val) * _INV_SQRT8
    neg_fixed = neg.clone()
    if odd.any():
        o_rows = odd.nonzero(as_tuple=False).squeeze(-1)
        neg_fixed[o_rows, min_idx[o_rows]] = ~neg_fixed[o_rows, min_idx[o_rows]]
    idx_b = 112 + (neg_fixed[:, :7].long() * pow2_7.unsqueeze(0)).sum(dim=-1)

    use_a = dot_a >= dot_b
    return torch.where(use_a, idx_a, idx_b).to(torch.uint8).reshape(orig_shape), torch.where(use_a, dot_a, dot_b).reshape(orig_shape)


def _pack_1bit(bits_u8):
    flat = bits_u8.reshape(-1).to(torch.uint8)
    rem = -flat.numel() % 8
    if rem:
        flat = F.pad(flat, (0, rem))
    shifts = torch.arange(8, device=flat.device, dtype=torch.uint8)
    return (flat.unflatten(0, (-1, 8)) << shifts).sum(dim=-1, dtype=torch.uint8)


def _unpack_1bit(packed, orig_len):
    if orig_len == 0:
        return torch.empty((0,), device=packed.device, dtype=torch.uint8)
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).reshape(-1)[:orig_len]


def _pack_6bit_signed(q_i8):
    u = (q_i8.reshape(-1).to(torch.int16) + 31).clamp_(0, 62).to(torch.uint8)
    rem = -u.numel() % 4
    if rem:
        u = F.pad(u, (0, rem))
    g = u.unflatten(0, (-1, 4))
    b0 = g[:, 0] | ((g[:, 1] & 0x03) << 6)
    b1 = (g[:, 1] >> 2) | ((g[:, 2] & 0x0F) << 4)
    b2 = (g[:, 2] >> 4) | (g[:, 3] << 2)
    return torch.stack((b0, b1, b2), dim=-1).reshape(-1)


def _unpack_6bit_signed(packed, orig_len):
    if orig_len == 0:
        return torch.empty((0,), device=packed.device, dtype=torch.int8)
    g = packed.to(torch.uint8).unflatten(0, (-1, 3))
    u0 = g[:, 0] & 0x3F
    u1 = (g[:, 0] >> 6) | ((g[:, 1] & 0x0F) << 2)
    u2 = (g[:, 1] >> 4) | ((g[:, 2] & 0x03) << 4)
    u3 = g[:, 2] >> 2
    u = torch.stack((u0, u1, u2, u3), dim=-1).reshape(-1)[:orig_len]
    return (u.to(torch.int16) - 31).to(torch.int8)


class _AdaptiveStreamBuilder:
    def __init__(self, codec="lzma", shuffle_width=1):
        self.codec = codec
        self.shuffle_width = shuffle_width
        self._chunks = []
        self._offset = 0

    def add(self, tensor):
        flat = tensor.detach().contiguous().cpu().view(torch.uint8).reshape(-1)
        nb = flat.numel()
        meta = (self._offset, nb, str(tensor.dtype), tuple(tensor.shape))
        if nb > 0:
            self._chunks.append(flat)
            self._offset += nb
        return meta

    def finalize(self):
        if not self._chunks:
            return (0, False, 1, 0, torch.empty(0, dtype=torch.uint8))
        raw = torch.cat(self._chunks, dim=0)
        total = raw.numel()
        if self.codec == "none" or total < 256:
            return (0, False, 1, total, raw)
        sw = self.shuffle_width if (self.shuffle_width > 1 and total % self.shuffle_width == 0) else 1
        arr = raw.numpy()
        if sw > 1:
            src_bytes = arr.reshape(-1, sw).T.tobytes()
            shuffled = True
        else:
            src_bytes = memoryview(arr)
            shuffled = False

        best_mode, best_blob, best_len = 0, None, total
        z_blob = zlib.compress(src_bytes, 1)
        if len(z_blob) + 128 < best_len:
            best_mode, best_blob, best_len = 1, z_blob, len(z_blob)
        if self.codec == "lzma":
            l_blob = lzma.compress(src_bytes, format=lzma.FORMAT_XZ, check=lzma.CHECK_NONE, filters=_LZMA_FILTERS)
            if len(l_blob) + 64 < best_len:
                best_mode, best_blob, best_len = 2, l_blob, len(l_blob)
        if best_mode == 0:
            return (0, False, 1, total, raw)
        return (best_mode, shuffled, sw, total, torch.frombuffer(bytearray(best_blob), dtype=torch.uint8))


class _AdaptiveStreamReader:
    def __init__(self, stream_tuple):
        mode, shuffled, sw, total, data = stream_tuple
        if mode == 0:
            buf = data.contiguous().cpu().view(torch.uint8)
        elif mode == 1:
            buf = torch.frombuffer(bytearray(zlib.decompress(data.cpu().numpy())), dtype=torch.uint8)
        elif mode == 2:
            buf = torch.frombuffer(bytearray(lzma.decompress(data.cpu().numpy())), dtype=torch.uint8)
        else:
            raise ValueError(f"Unknown stream mode: {mode}")
        if mode != 0 and shuffled and sw > 1:
            buf = buf.reshape(sw, -1).T.contiguous().reshape(-1)
        assert buf.numel() == total, f"Stream mismatch: {buf.numel()} vs {total}"
        self._buf = buf

    def read(self, meta, target_device="cpu"):
        off, nb, dtype_str, shape = meta
        dtype = _DTYPES[dtype_str]
        if nb == 0:
            return torch.empty(shape, dtype=dtype, device=target_device)
        chunk = self._buf[off : off + nb]
        if dtype != torch.uint8:
            chunk = chunk.clone()
        return chunk.view(dtype).reshape(shape).to(target_device)


def _q8_encode(t, dim):
    x = t.float()
    s = x.abs().amax(dim=dim, keepdim=True).div_(127).clamp_min_(1e-8).half()
    return (x / s.float()).round_().clamp_(-127, 127).to(torch.int8), s


def _q8_add(t, dim, i8_sb, f16_sb):
    codes, s = _q8_encode(t, dim)
    return ("q8", i8_sb.add(codes), f16_sb.add(s))


def _q8_read(meta, i8_r, f16_r, dev):
    return (i8_r.read(meta[1], dev).float() * f16_r.read(meta[2], dev).float()).to(torch.bfloat16)


def _edge_add(t, start, stop, comp, bf16_sb, i8_sb, f16_sb):
    # t: [1, H, L, D]; sinks BF16, recent int8 (keys per channel, values per token)
    return ("e2", bf16_sb.add(t[..., :start, :].contiguous()),
            _q8_add(t[..., stop:, :].contiguous(), -2 if comp == 0 else -1, i8_sb, f16_sb))


def _edge_read(meta, bf16_r, i8_r, f16_r, dev):
    return torch.cat((bf16_r.read(meta[1], dev), _q8_read(meta[2], i8_r, f16_r, dev)), dim=-2)


def _encode_sorted_deltas(sorted_idx):
    if sorted_idx.numel() == 0:
        return torch.empty(0, dtype=torch.int16)
    idx_cpu = sorted_idx.detach().cpu().long()
    deltas = torch.empty_like(idx_cpu)
    deltas[0] = idx_cpu[0]
    if idx_cpu.numel() > 1:
        deltas[1:] = idx_cpu[1:] - idx_cpu[:-1]
    return deltas.to(torch.int16) if int(deltas.max().item()) <= 32767 else deltas.to(torch.int32)


def _decode_sorted_deltas(deltas, device="cpu"):
    if deltas.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    return deltas.to(device=device, dtype=torch.long).cumsum(dim=0)


def _rotate_keys(keys, cos, sin):
    first, second = keys.chunk(2, dim=-1)
    rotated = torch.empty(keys.shape, dtype=torch.float32, device=keys.device)
    left, right = rotated.chunk(2, dim=-1)
    torch.mul(first, cos, out=left)
    left.sub_(second * sin)
    torch.mul(second, cos, out=right)
    right.add_(first * sin)
    return rotated


def _center_blocks(features):
    length = features.size(-2)
    grouped = F.pad(features, (0, 0, 0, -length % _CENTER_BLOCK)).unflatten(-2, (-1, _CENTER_BLOCK))
    means = grouped.mean(dim=-2, keepdim=True, dtype=torch.float32)
    if length % _CENTER_BLOCK:
        means[..., -1:, :, :].mul_(_CENTER_BLOCK / (length % _CENTER_BLOCK))
    means = means.half()
    return grouped.sub_(means.to(features.dtype)).flatten(-3, -2)[..., :length, :], means


def _pack_basis_i8(basis):
    step = basis.abs().amax(dim=-2, keepdim=True).div_(127).clamp_min_(1e-8).half()
    indices = basis.div(step.float().clamp_min(1e-8)).round_().clamp_(-127, 127).to(torch.int8)
    return indices, step


def _unpack_basis_i8(indices, step):
    return indices.to(torch.float32).mul_(step.float())


def _pack_centers(means):
    means = means.squeeze(-2).float()
    origin = means.mean(dim=-2, keepdim=True).half()
    return origin, *_pack_basis_i8(means.sub_(origin.float()))


def _unpack_centers(origin, indices, step):
    return _unpack_basis_i8(indices, step).add_(origin.float()).unsqueeze(-2)


def _make_hadamard_rotation(width, seed=20261260):
    h = torch.ones(1, 1, dtype=torch.float32, device="cpu")
    while h.size(0) < width:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, (width, 1), generator=gen, device="cpu").mul_(2).sub_(1).float()
    return (h * signs * (width ** -0.5)).contiguous()


def _make_perm_pair(n, seed, device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    p = torch.randperm(n, generator=gen, device="cpu")
    inv = torch.empty_like(p)
    inv[p] = torch.arange(n, dtype=torch.long)
    return p.to(device), inv.to(device)


def _deterministic_rsvd(mat, rank, niter=2, seed=20261265):
    m, n = mat.shape
    eff_r = min(int(rank), m, n)
    q = min(eff_r + 24, m, n)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    omega = torch.randn((n, q), generator=gen, dtype=torch.float32).to(mat.device)
    Y = mat @ omega
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    for _ in range(niter):
        Z, _ = torch.linalg.qr(mat.T @ Q, mode="reduced")
        Q, _ = torch.linalg.qr(mat @ Z, mode="reduced")
    B = Q.T @ mat
    Ub, S, Vh = torch.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :eff_r]
    return U, S[:eff_r], Vh[:eff_r, :].T.contiguous()


def _compute_rope_coherence(inv_freq, horizon=256.0):
    phi = inv_freq.float() * float(horizon)
    hp = 0.5 * phi
    ch = torch.where(hp.abs() < 1e-4, torch.ones_like(hp), hp.sin().abs() / hp.abs())
    return torch.cat((ch, ch), dim=0).clamp(0.0, 1.0)


def _estimate_future_query_dist(q_mat, rope_coh, shrinkage=0.25):
    n_q, width = q_mat.shape
    dev = q_mat.device
    if n_q < 2:
        return torch.zeros(width, device=dev), torch.eye(width, device=dev)
    qf = q_mat.float()
    mu_h = qf.mean(dim=0)
    cen = qf - mu_h.unsqueeze(0)
    cov_h = (cen.T @ cen) / float(max(1, n_q - 1))
    coh = rope_coh.to(dev)
    mu_b = mu_h * coh
    cc = torch.outer(coh, coh)
    cov_b = cov_h * cc + (1.0 - cc) * torch.diag(cov_h.diagonal())
    outer_mu = torch.outer(mu_h, mu_h) * (1.0 - cc)
    cov_b = cov_b + 0.5 * outer_mu
    tr_d = cov_b.diagonal().mean().clamp_min(1e-6)
    cov_b = (1.0 - shrinkage) * cov_b + shrinkage * tr_d * torch.eye(width, device=dev)
    return mu_b, cov_b


def _expected_attention_mgf(k_all, mu_b, cov_b, start, stop, lam=0.45):
    inv_sqrt_d = k_all.size(-1) ** -0.5
    kf = k_all.float()
    mu_s = (kf @ mu_b) * inv_sqrt_d
    var_s = ((kf @ cov_b) * kf).sum(dim=-1).clamp_min_(0.0) * (inv_sqrt_d ** 2)
    p_base = (mu_s + lam * var_s).softmax(dim=-1)
    p_spike = (mu_s + 1.05 * var_s.sqrt()).softmax(dim=-1)
    mid_share = float(p_base[start:stop].sum().item())
    a_mid = p_base[start:stop]
    a_mid = a_mid / a_mid.sum().clamp_min(1e-8)
    a_sp = p_spike[start:stop]
    a_sp = a_sp / a_sp.sum().clamp_min(1e-8)
    return a_mid, a_sp, mid_share


def _make_tier_spec(rank, mode):
    r = int(rank)
    if r <= 0:
        return ()
    if mode == "hq":
        w0 = min(64, r)
        w1 = min(128, r - w0)
        w2 = r - w0 - w1
        specs = [(w0, (True, True, False))]
        if w1 > 0:
            specs.append((w1, (True, True)))
        if w2 > 0:
            specs.append((w2, (True,)))
        return tuple(specs)
    if mode == "v_hq_1b":
        w0 = min(64, r)
        w1 = min(128, r - w0)
        w2 = r - w0 - w1
        specs = [(w0, (True, True, False))]
        if w1 > 0:
            specs.append((w1, (True, True)))
        if w2 > 0:
            specs.append((w2, (False,)))
        return tuple(specs)
    if mode == "med":
        w0 = min(64, r)
        w1 = min(128, r - w0)
        w2 = r - w0 - w1
        specs = [(w0, (True, True))]
        if w1 > 0:
            specs.append((w1, (True,)))
        if w2 > 0:
            specs.append((w2, (False,)))
        return tuple(specs)
    if mode == "u_1b":
        return ((r, (False,)),)
    raise ValueError(f"Unknown tier mode: {mode}")


class _RouteUHybridBase:
    query_window = 64
    profile_name = "route_u_hybrid_base"

    key_stage1_rank = 672
    val_stage1_rank = 896
    depth_splits = ((0, 2, 384, 384), (2, 6, 256, 256), (6, 9, 384, 384))
    w_in_cap = 256
    uv0_tier_mode = "hq"
    uv_res_tier_mode = "med"
    uk_res_tier_mode = "med"
    vk_tier_mode = "v_hq_1b"
    vv_tier_mode = "v_hq_1b"

    # Stage-2 Local Per-Group Residual Plans: returns (width_k, use_rad_k_width), (width_v, use_rad_v_width)
    scale_block_tokens = 128

    prefix_tokens = 4
    exact_recent_tokens = 8
    bf16_patches_per_4k = 3200
    rq_v_patches_per_4k = 44000
    rq_k_patches_per_4k = 22000
    minimax_floor_frac = 0.40
    value_refit_lam = 0.15
    value_refit_clamp = 0.30

    entropy_codec = "lzma"
    max_observe_queries = 48
    max_ref_queries = 64

    def _local_k_plan(self, g_idx):
        return (320, 0)

    def _local_v_plan(self, g_idx):
        return (384, 0)

    def __init__(self, model, tokenizer, assets_path=None):
        config = model.config
        path = Path(assets_path) if assets_path is not None else (Path(__file__).resolve().parent / "assets.pt")
        data = torch.load(path, map_location="cpu", weights_only=True)
        expected = (int(config.head_dim), int(config.num_hidden_layers), int(config.num_key_value_heads))
        dims = tuple(int(data[k]) for k in ("head_dim", "num_layers", "num_heads"))
        if data.get("version") != 2 or dims != expected:
            raise ValueError(f"assets.pt mismatch: got v={data.get('version')} dims={dims}, expected {expected}")

        self._width = int(config.head_dim)
        self._layers = int(config.num_hidden_layers)
        self._heads = int(config.num_key_value_heads)
        self._group_size = int(data["layer_group"])
        self._head_group = int(data["head_group"])
        self._groups = data["groups"]
        self._theta = float(getattr(config, "rope_theta", 1_000_000.0))
        self._inv_freq = self._theta ** (-torch.arange(0, self._width, 2, dtype=torch.float32) / self._width)
        self._rope_coh_cpu = _compute_rope_coherence(self._inv_freq, horizon=256.0)
        self._h64_cpu = _make_hadamard_rotation(64, seed=20261260)
        self._h128_cpu = _make_hadamard_rotation(self._width, seed=20261261)

        self._kvzap_layers = data.get("kvzap_linear")
        self._proj_cache = {}
        self._dev_tables = {}
        self._perm_cache = {}
        self._prefill_ref_q = {}
        self._prefill_ref_pos = {}
        self._prefill_kvzap = {}

    def _get_tables(self, dev):
        key = str(dev)
        if key not in self._dev_tables:
            self._dev_tables[key] = (
                _E8_ROOTS_CPU.to(dev),
                _E8_PAIR_LUT_CPU.to(dev),
                _POW2_7_CPU.to(dev),
                self._h64_cpu.to(dev),
                self._h128_cpu.to(dev),
            )
        return self._dev_tables[key]

    def _get_fjlt_perms(self, width, seed_base, dev):
        key = (int(width), int(seed_base), str(dev))
        if key not in self._perm_cache:
            p1, inv1 = _make_perm_pair(width, seed_base, dev)
            p2, inv2 = _make_perm_pair(width, seed_base + 100, dev)
            self._perm_cache[key] = (p1, inv1, p2, inv2)
        return self._perm_cache[key]

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        idx = int(layer_idx)
        if queries is not None and queries.size(-2) > 0:
            t_len = queries.size(-2)
            q_start = t_len // 4
            stride = max(1, (t_len - q_start) // self.max_observe_queries)
            pos = torch.arange(q_start, t_len, stride, device=queries.device, dtype=torch.long)[: self.max_observe_queries]
            self._prefill_ref_q[idx] = queries[:, :, pos, :].detach().to(device="cpu", dtype=torch.bfloat16)
            self._prefill_ref_pos[idx] = pos.detach().cpu()
        if self._kvzap_layers is not None and hidden_states is not None and idx < len(self._kvzap_layers):
            w, b = self._kvzap_layers[idx]
            hf = hidden_states.to(dtype=torch.float16)
            sc = F.linear(hf, w.to(device=hf.device, dtype=torch.float16), b.to(device=hf.device, dtype=torch.float16))
            self._prefill_kvzap[idx] = sc.transpose(1, 2).detach().cpu()

    def _clear_observer(self):
        self._prefill_ref_q.clear()
        self._prefill_ref_pos.clear()
        self._prefill_kvzap.clear()

    def _get_ref_q(self, layer_idx, q_window, total_len, dev):
        qp, pp = [], []
        has_obs = layer_idx in self._prefill_ref_q
        if has_obs:
            qp.append(self._prefill_ref_q[layer_idx].to(dev))
            pp.append(self._prefill_ref_pos[layer_idx].to(dev))
        if q_window is not None and q_window.size(-2) > 0:
            w = q_window.size(-2)
            kt = min(w, max(48, self.max_ref_queries - (qp[0].size(-2) if has_obs else 0)))
            qp.append(q_window[:, :, -kt:, :].to(dev))
            pp.append(torch.arange(total_len - kt, total_len, device=dev, dtype=torch.long))
        if not qp:
            return None
        qc = torch.cat(qp, dim=-2)
        pc = torch.cat(pp, dim=0)
        pu, inv = torch.unique(pc, sorted=True, return_inverse=True)
        if pu.numel() < pc.numel():
            fi = torch.zeros(pu.numel(), device=dev, dtype=torch.long)
            fi.scatter_(0, inv, torch.arange(pc.numel(), device=dev, dtype=torch.long))
            qc = qc[:, :, fi, :]
        if qc.size(-2) > self.max_ref_queries:
            sel = torch.unique(torch.linspace(0, qc.size(-2) - 1, steps=self.max_ref_queries, device=dev).round().long(), sorted=True)
            qc = qc[:, :, sel, :]
        return qc

    def _projection(self, index, component, device, rank):
        key = (index, component, device, rank)
        if key not in self._proj_cache:
            scale, packed, step = self._groups[index][component]
            basis = _unpack_basis_i8(packed[..., :rank].to(device), step[..., :rank].to(device)).contiguous()
            self._proj_cache[key] = (scale.to(device=device, dtype=torch.float32).unsqueeze(-2), basis)
        return self._proj_cache[key]

    def _rotations(self, devices, start, stop):
        out = {}
        for dev in devices:
            pos = torch.arange(start, stop, device=dev, dtype=torch.float32)
            ang = pos[:, None] * self._inv_freq.to(dev)
            out[dev] = (ang.cos(), ang.sin())
        return out

    def _resolve_device(self, dev_str):
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(dev_str)

    def _join_f32(self, layers, component, start, stop, device, rot):
        shape = (self._heads // self._head_group, stop - start, len(layers), self._head_group, self._width)
        feat = torch.empty(shape, dtype=torch.float32, device=device)
        for idx, layer in enumerate(layers):
            t = layer[component][0, :, start:stop, :].to(device=device, dtype=torch.float32)
            if component == 0:
                t = _rotate_keys(t, rot[0], -rot[1])
            feat[:, :, idx].copy_(t.unflatten(0, (-1, self._head_group)).transpose(1, 2))
        return feat.flatten(-3)

    def _split_f32(self, features, n_layers):
        for t in features.unflatten(-1, (n_layers, self._head_group, self._width)).unbind(dim=-3):
            yield t.transpose(1, 2).flatten(0, 1).unsqueeze(0)

    def _active_splits(self, n_groups):
        if n_groups == 9:
            return self.depth_splits
        r_ref = min(256, self.depth_splits[0][2])
        return ((0, n_groups, r_ref, r_ref),)

    # ---- Stage-1: 2-Pass FJLT RQ-E8 on U & V + 6-Bit Predictor W ----

    def _encode_U_fjlt_rqe8(self, U, tier_mode, dev, e8_sb, rad_sb, f16_sb):
        e8_roots, pair_lut, pow2_7, h64, _ = self._get_tables(dev)
        T, R = U.shape
        Ut = U.T.contiguous()
        sc = Ut.square().mean(dim=-1, keepdim=True).sqrt().clamp_min_(1e-6).half()
        Un = Ut / sc.float()
        pad_t = -T % 64
        t_full = T + pad_t
        p1, inv1, p2, inv2 = self._get_fjlt_perms(t_full, 20261800, dev)
        Un_p = F.pad(Un, (0, pad_t)) if pad_t else Un
        Un_rot = ((Un_p[..., p1].unflatten(-1, (-1, 64)) @ h64).flatten(-2)[..., p2].unflatten(-1, (-1, 64)) @ h64).flatten(-2)
        Ur = Un_rot.unflatten(-1, (-1, 8))

        out_r = torch.zeros_like(Ur)
        tier_metas = []
        off = 0
        for width, rad_spec in _make_tier_spec(R, tier_mode):
            sub = Ur[off : off + width]
            cur = torch.zeros_like(sub)
            st_m = []
            for use_rad in rad_spec:
                idx, dot = _encode_e8_root_idx(sub - cur, pair_lut, pow2_7)
                u_hat = e8_roots[idx.long()]
                if use_rad:
                    rm = float(dot.mean().half().item())
                    rs = float(dot.std().clamp_min(1e-5).half().item())
                    hi = (dot >= rm)
                    r_hat = torch.where(hi, rm + 0.7979 * rs, rm - 0.7979 * rs)
                    cur = cur + u_hat * r_hat.unsqueeze(-1)
                    st_m.append((True, rm, rs, e8_sb.add(idx), rad_sb.add(_pack_1bit(hi))))
                else:
                    rm = float(dot.mean().half().item())
                    cur = cur + u_hat * rm
                    st_m.append((False, rm, 0.0, e8_sb.add(idx), None))
            out_r[off : off + width] = cur
            tier_metas.append((width, tuple(st_m)))
            off += width

        t1 = (out_r.flatten(-2).unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv2]
        Un_hat = (t1.unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv1][..., :T]
        return (Un_hat * sc.float()).T.contiguous(), (T, R, f16_sb.add(sc), tuple(tier_metas))

    def _decode_U_fjlt_rqe8(self, umeta, dev, e8_r, rad_r, f16_r):
        T, R, sc_m, tier_metas = umeta
        e8_roots, _, _, h64, _ = self._get_tables(dev)
        sc = f16_r.read(sc_m, dev).float()
        t_full = T + (-T % 64)
        _, inv1, _, inv2 = self._get_fjlt_perms(t_full, 20261800, dev)
        out_r = torch.zeros((R, t_full // 8, 8), dtype=torch.float32, device=dev)
        off = 0
        for width, st_m in tier_metas:
            cur = torch.zeros((width, t_full // 8, 8), dtype=torch.float32, device=dev)
            n_vec = width * (t_full // 8)
            for use_rad, rm, rs, idx_m, rad_m in st_m:
                idx = e8_r.read(idx_m, dev).long()
                u_hat = e8_roots[idx]
                if use_rad:
                    hi = _unpack_1bit(rad_r.read(rad_m, dev), n_vec).reshape(idx.shape).bool()
                    r_hat = torch.where(hi, rm + 0.7979 * rs, rm - 0.7979 * rs)
                    cur = cur + u_hat * r_hat.unsqueeze(-1)
                else:
                    cur = cur + u_hat * rm
            out_r[off : off + width] = cur
            off += width
        t1 = (out_r.flatten(-2).unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv2]
        Un_hat = (t1.unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv1][..., :T]
        return (Un_hat * sc).T.contiguous()

    def _encode_V_fjlt_rqe8(self, V, n_blocks, tier_mode, dev, e8_sb, rad_sb, f16_sb):
        e8_roots, pair_lut, pow2_7, h64, _ = self._get_tables(dev)
        D, R = V.shape
        br = D // n_blocks
        Vb = V.reshape(n_blocks, br, R).permute(0, 2, 1).contiguous()
        sc = Vb.square().mean(dim=-1, keepdim=True).sqrt().clamp_min_(1e-7).half()
        Vn = Vb / sc.float()
        pad_br = -br % 64
        w_full = br + pad_br
        p1, inv1, p2, inv2 = self._get_fjlt_perms(w_full, 20261600 + br, dev)
        Vn_p = F.pad(Vn, (0, pad_br)) if pad_br else Vn
        Vn_rot = ((Vn_p[..., p1].unflatten(-1, (-1, 64)) @ h64).flatten(-2)[..., p2].unflatten(-1, (-1, 64)) @ h64).flatten(-2)
        Vr = Vn_rot.unflatten(-1, (-1, 8))

        out_r = torch.zeros_like(Vr)
        tier_metas = []
        off = 0
        for width, rad_spec in _make_tier_spec(R, tier_mode):
            sub = Vr[:, off : off + width]
            cur = torch.zeros_like(sub)
            st_m = []
            for use_rad in rad_spec:
                idx, dot = _encode_e8_root_idx(sub - cur, pair_lut, pow2_7)
                u_hat = e8_roots[idx.long()]
                if use_rad:
                    rm = float(dot.mean().half().item())
                    rs = float(dot.std().clamp_min(1e-5).half().item())
                    hi = (dot >= rm)
                    r_hat = torch.where(hi, rm + 0.7979 * rs, rm - 0.7979 * rs)
                    cur = cur + u_hat * r_hat.unsqueeze(-1)
                    st_m.append((True, rm, rs, e8_sb.add(idx), rad_sb.add(_pack_1bit(hi))))
                else:
                    rm = float(dot.mean().half().item())
                    cur = cur + u_hat * rm
                    st_m.append((False, rm, 0.0, e8_sb.add(idx), None))
            out_r[:, off : off + width] = cur
            tier_metas.append((width, tuple(st_m)))
            off += width

        t1 = (out_r.flatten(-2).unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv2]
        Vn_hat = (t1.unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv1][..., :br]
        return (Vn_hat * sc.float()).permute(0, 2, 1).contiguous().reshape(D, R), (D, R, n_blocks, f16_sb.add(sc), tuple(tier_metas))

    def _decode_V_fjlt_rqe8(self, vmeta, dev, e8_r, rad_r, f16_r):
        D, R, n_blocks, sc_m, tier_metas = vmeta
        br = D // n_blocks
        e8_roots, _, _, h64, _ = self._get_tables(dev)
        sc = f16_r.read(sc_m, dev).float()
        w_full = br + (-br % 64)
        _, inv1, _, inv2 = self._get_fjlt_perms(w_full, 20261600 + br, dev)
        out_r = torch.zeros((n_blocks, R, w_full // 8, 8), dtype=torch.float32, device=dev)
        off = 0
        for width, st_m in tier_metas:
            cur = torch.zeros((n_blocks, width, w_full // 8, 8), dtype=torch.float32, device=dev)
            n_vec = n_blocks * width * (w_full // 8)
            for use_rad, rm, rs, idx_m, rad_m in st_m:
                idx = e8_r.read(idx_m, dev).long()
                u_hat = e8_roots[idx]
                if use_rad:
                    hi = _unpack_1bit(rad_r.read(rad_m, dev), n_vec).reshape(idx.shape).bool()
                    r_hat = torch.where(hi, rm + 0.7979 * rs, rm - 0.7979 * rs)
                    cur = cur + u_hat * r_hat.unsqueeze(-1)
                else:
                    cur = cur + u_hat * rm
            out_r[:, off : off + width] = cur
            off += width
        t1 = (out_r.flatten(-2).unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv2]
        Vn_hat = (t1.unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., inv1][..., :br]
        return (Vn_hat * sc).permute(0, 2, 1).contiguous().reshape(D, R)

    def _fit_encode_W6(self, src, tgt, w6_sb, f16_sb):
        r_in = min(int(self.w_in_cap), src.size(1))
        s = src[:, :r_in]
        G = s.T @ s
        reg = 1e-3 * G.diagonal().mean().clamp_min(1e-6)
        eye = torch.eye(r_in, device=s.device, dtype=torch.float32)
        W = torch.linalg.solve(G + reg * eye, s.T @ tgt)
        sc = W.abs().amax(dim=0, keepdim=True).div_(31.0).clamp_min_(1e-8).half()
        q = (W / sc.float()).round_().clamp_(-31, 31).to(torch.int8)
        return q.float() * sc.float(), (r_in, tgt.size(1), w6_sb.add(_pack_6bit_signed(q)), f16_sb.add(sc))

    def _decode_W6(self, wmeta, dev, w6_r, f16_r):
        r_in, r_out, q_m, sc_m = wmeta
        q = _unpack_6bit_signed(w6_r.read(q_m, dev), r_in * r_out).reshape(r_in, r_out)
        sc = f16_r.read(sc_m, dev).float()
        return r_in, q.float() * sc

    # ---- Stage-2: Local Per-Group Full-PCA E8 Residual Codec (E8-1B / Optional E8-1R Lead) ----

    def _encode_local_res(self, res, width, rad_width, dev, e8_sb, rad_sb, f16_sb):
        """Encodes local residual (g_h, n_mid, width) via Rank-1 Factored Scales + 64D-Hadamard E8."""
        w = min(int(width), res.size(-1))
        if w <= 0:
            return None, None
        e8_roots, pair_lut, pow2_7, h64, _ = self._get_tables(dev)
        x = res[..., :w]
        g_h, length, _ = x.shape
        blk = self.scale_block_tokens
        ch_sc = x.square().mean(dim=-2, keepdim=True).sqrt().clamp_min_(1e-6).half()
        xn = x / ch_sc.float()
        pad_t = -length % blk
        xnb = F.pad(xn, (0, 0, 0, pad_t)).unflatten(-2, (-1, blk))
        blk_g = xnb.square().mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min_(1e-6).half()
        xn = (xnb / blk_g.float()).flatten(-3, -2)[..., :length, :]

        pad_w = -w % 64
        xn_p = F.pad(xn, (0, pad_w)) if pad_w else xn
        xr = (xn_p.unflatten(-1, (-1, 64)) @ h64).flatten(-2).unflatten(-1, (-1, 8))  # (g_h, T, n8, 8)
        idx, dot = _encode_e8_root_idx(xr, pair_lut, pow2_7)
        u_hat = e8_roots[idx.long()]

        n8_rad = min(xr.size(-2), max(0, int(rad_width) // 8))
        if n8_rad > 0:
            d_lead = dot[..., :n8_rad]
            rm_l = float(d_lead.mean().half().item())
            rs_l = float(d_lead.std().clamp_min(1e-5).half().item())
            hi = (d_lead >= rm_l)
            r_lead = torch.where(hi, rm_l + 0.7979 * rs_l, rm_l - 0.7979 * rs_l)
            rad_m = (n8_rad, rm_l, rs_l, rad_sb.add(_pack_1bit(hi)))
            if n8_rad < xr.size(-2):
                rm_t = float(dot[..., n8_rad:].mean().half().item())
                r_all = torch.cat((r_lead, torch.full_like(dot[..., n8_rad:], rm_t)), dim=-1)
            else:
                rm_t = 0.0
                r_all = r_lead
        else:
            rm_t = float(dot.mean().half().item())
            r_all = torch.full_like(dot, rm_t)
            rad_m = None

        cur = u_hat * r_all.unsqueeze(-1)
        xn_hat = (cur.flatten(-2).unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., :w]
        xnb_hat = F.pad(xn_hat, (0, 0, 0, pad_t)).unflatten(-2, (-1, blk))
        rec = (xnb_hat * blk_g.float()).flatten(-3, -2)[..., :length, :] * ch_sc.float()
        return rec, (w, rm_t, f16_sb.add(ch_sc), f16_sb.add(blk_g), e8_sb.add(idx), rad_m)

    def _decode_local_res(self, lmeta, g_h, length, dev, e8_r, rad_r, f16_r):
        w, rm_t, ch_m, bg_m, idx_m, rad_m = lmeta
        e8_roots, _, _, h64, _ = self._get_tables(dev)
        ch_sc = f16_r.read(ch_m, dev).float()
        blk_g = f16_r.read(bg_m, dev).float()
        idx = e8_r.read(idx_m, dev).long()
        u_hat = e8_roots[idx]
        if rad_m is not None:
            n8_rad, rm_l, rs_l, rbits_m = rad_m
            hi = _unpack_1bit(rad_r.read(rbits_m, dev), g_h * length * n8_rad).reshape(g_h, length, n8_rad).bool()
            r_lead = torch.where(hi, rm_l + 0.7979 * rs_l, rm_l - 0.7979 * rs_l)
            if n8_rad < idx.size(-1):
                r_all = torch.cat((r_lead, torch.full((g_h, length, idx.size(-1) - n8_rad), rm_t, device=dev)), dim=-1)
            else:
                r_all = r_lead
            cur = u_hat * r_all.unsqueeze(-1)
        else:
            cur = u_hat * rm_t
        xn_hat = (cur.flatten(-2).unflatten(-1, (-1, 64)) @ h64.T).flatten(-2)[..., :w]
        blk = self.scale_block_tokens
        pad_t = -length % blk
        xnb_hat = F.pad(xn_hat, (0, 0, 0, pad_t)).unflatten(-2, (-1, blk))
        return (xnb_hat * blk_g).flatten(-3, -2)[..., :length, :] * ch_sc

    # ---- Stage-3: 128D-Hadamard RQ-E8 Residual Patching + Zero-Byte Sparse Value Refit ----

    def _encode_rqe8_128(self, vecs, stages, dev, e8_sb, f16_sb):
        e8_roots, pair_lut, pow2_7, _, h128 = self._get_tables(dev)
        vf = vecs.float()
        sc = vf.square().mean(dim=-1, keepdim=True).sqrt().clamp_min_(1e-6).half()
        b8 = ((vf / sc.float()) @ h128).unflatten(-1, (self._width // 8, 8))
        cur = torch.zeros_like(b8)
        st_m = []
        for _ in range(stages):
            idx, d = _encode_e8_root_idx(b8 - cur, pair_lut, pow2_7)
            r = float(d.mean().half().item())
            cur = cur + e8_roots[idx.long()] * r
            st_m.append((r, e8_sb.add(idx)))
        return (cur.flatten(-2) @ h128.T) * sc.float(), (tuple(st_m), f16_sb.add(sc.squeeze(-1)))

    def _decode_rqe8_128(self, pmeta, dev, e8_r, f16_r):
        st_m, sc_m = pmeta
        e8_roots, _, _, _, h128 = self._get_tables(dev)
        cur = None
        for r, idx_m in st_m:
            term = e8_roots[e8_r.read(idx_m, dev).long()] * r
            cur = term if cur is None else (cur + term)
        return (cur.flatten(-2) @ h128.T) * f16_r.read(sc_m, dev).float().unsqueeze(-1)

    def _select_k_minimax_patches(self, kv, base_kv, queries, start, stop, length):
        n_layers, n_heads, n_mid = len(kv), self._heads, stop - start
        total_slots = n_layers * n_heads * n_mid
        scale_t = float(n_mid) / 4044.0
        n_bf16 = min(total_slots, max(0, int(round(self.bf16_patches_per_4k * scale_t))))
        n_rq_v = min(total_slots, max(0, int(round(self.rq_v_patches_per_4k * scale_t))))
        n_rq_k = min(total_slots, max(0, int(round(self.rq_k_patches_per_4k * scale_t))))

        u_kv = torch.empty((n_layers, n_heads, n_mid), dtype=torch.float32)
        u_v = torch.empty((n_layers, n_heads, n_mid), dtype=torch.float32)
        qag_v = torch.empty((n_layers, n_heads, n_mid), dtype=torch.float32)
        u_k = torch.empty((n_layers, n_heads, n_mid), dtype=torch.float32)
        qag_k = torch.empty((n_layers, n_heads, n_mid), dtype=torch.float32)
        head_err_v = torch.empty((n_layers, n_heads), dtype=torch.float32)
        head_err_k = torch.empty((n_layers, n_heads), dtype=torch.float32)

        for l_idx in range(n_layers):
            dev = kv[l_idx][0].device
            k_orig = kv[l_idx][0][0].float()
            v_orig_m = kv[l_idx][1][0, :, start:stop, :].float()
            k_rec_m = base_kv[l_idx][0][0, :, start:stop, :].to(dev, dtype=torch.float32)
            v_rec_m = base_kv[l_idx][1][0, :, start:stop, :].to(dev, dtype=torch.float32)
            dk = (k_orig[:, start:stop, :] - k_rec_m).norm(dim=-1)
            dv = (v_orig_m - v_rec_m).norm(dim=-1)

            q_in = None if queries is None else queries[l_idx]
            ref_q = self._get_ref_q(l_idx, q_in, length, dev)
            w_l = torch.empty((n_heads, n_mid), device=dev, dtype=torch.float32)
            if ref_q is not None and ref_q.size(-2) >= 2:
                q_grp = ref_q[0].float().unflatten(0, (n_heads, -1)).flatten(1, 2)
                for h in range(n_heads):
                    mu_b, cov_b = _estimate_future_query_dist(q_grp[h], self._rope_coh_cpu, shrinkage=0.25)
                    a_mid, a_spike, mid_share = _expected_attention_mgf(k_orig[h], mu_b, cov_b, start, stop)
                    w_l[h] = (0.55 * a_mid + 0.45 * a_spike) * max(0.05, mid_share)
            else:
                w_l.fill_(1.0 / max(1, n_mid))

            if l_idx in self._prefill_kvzap:
                kz = self._prefill_kvzap[l_idx][0, :, start:stop].to(dev, dtype=torch.float32).softmax(dim=-1)
                w_l = 0.80 * w_l + 0.20 * kz

            err = dv + 0.65 * dk
            u_dro = w_l * err
            u_res = err / err.mean(dim=-1, keepdim=True).clamp_min(1e-5)
            u_kv[l_idx] = (u_dro / u_dro.mean(dim=-1, keepdim=True).clamp_min(1e-5) * 0.70 + u_res * 0.30).cpu()

            uv_d = w_l * dv
            qv = dv / dv.mean(dim=-1, keepdim=True).clamp_min(1e-5)
            qag_v[l_idx] = qv.cpu()
            u_v[l_idx] = (uv_d / uv_d.mean(dim=-1, keepdim=True).clamp_min(1e-5) * 0.65 + qv * 0.35).cpu()

            uk_d = w_l * dk
            qk = dk / dk.mean(dim=-1, keepdim=True).clamp_min(1e-5)
            qag_k[l_idx] = qk.cpu()
            u_k[l_idx] = (uk_d / uk_d.mean(dim=-1, keepdim=True).clamp_min(1e-5) * 0.65 + qk * 0.35).cpu()

            v_ref_n = v_orig_m.norm(dim=-1)
            k_ref_n = k_orig[:, start:stop, :].norm(dim=-1)
            head_err_v[l_idx] = ((w_l * dv).sum(dim=-1) / (w_l * v_ref_n).sum(dim=-1).clamp_min(1e-5)).cpu()
            head_err_k[l_idx] = ((w_l * dk).sum(dim=-1) / (w_l * k_ref_n).sum(dim=-1).clamp_min(1e-5)).cpu()

        head_err_tot = head_err_v + 0.65 * head_err_k

        def _pick(score, excl, budget, f_frac, h_err, h_pow):
            ch = torch.zeros((n_layers, n_heads, n_mid), dtype=torch.bool)
            if budget <= 0:
                return ch
            sc = score.clone()
            if excl is not None:
                sc.masked_fill_(excl, -1e9)
            per_h = min(n_mid, max(0, int(budget * f_frac / (n_layers * n_heads))))
            if per_h > 0:
                for l_idx in range(n_layers):
                    for h in range(n_heads):
                        top_i = torch.topk(sc[l_idx, h], per_h).indices
                        valid = sc[l_idx, h, top_i] > -1e8
                        if valid.any():
                            ch[l_idx, h, top_i[valid]] = True
            rem = max(0, budget - int(ch.sum().item()))
            if rem > 0:
                gs = sc * h_err.unsqueeze(-1).pow(h_pow)
                gs.masked_fill_(ch, -1e9)
                if excl is not None:
                    gs.masked_fill_(excl, -1e9)
                k_take = min(rem, int((gs > -1e8).sum().item()))
                if k_take > 0:
                    ch.reshape(-1)[torch.topk(gs.reshape(-1), k_take).indices] = True
            return ch

        ch_bf16 = _pick(u_kv, None, n_bf16, self.minimax_floor_frac, head_err_tot, 2.0)
        ch_rq_v = _pick(0.60 * u_v + 0.40 * qag_v, ch_bf16, n_rq_v, 0.35, head_err_v, 1.6)
        ch_rq_k = _pick(0.60 * u_k + 0.40 * qag_k, ch_bf16, n_rq_k, 0.40, head_err_k, 1.8)
        return ch_bf16, ch_rq_v, ch_rq_k

    def _refit_patched_values(self, k_orig_h, v_orig_h, k_final_h, v_patched_h, q_grp_h, patch_pos_abs):
        if patch_pos_abs.numel() == 0 or q_grp_h is None or q_grp_h.size(0) < 2:
            return None
        scale = self._width ** -0.5
        a_ref = ((q_grp_h @ k_orig_h.T) * scale).softmax(dim=-1)
        a_hat = ((q_grp_h @ k_final_h.T) * scale).softmax(dim=-1)
        R_out = a_ref @ v_orig_h - a_hat @ v_patched_h
        A_s = a_hat[:, patch_pos_abs]
        n_q, n_s = A_s.shape
        lam = float(self.value_refit_lam)
        if n_s <= n_q:
            M = A_s.T @ A_s + lam * torch.eye(n_s, device=A_s.device, dtype=torch.float32)
            dV = torch.linalg.solve(M, A_s.T @ R_out)
        else:
            M = A_s @ A_s.T + lam * torch.eye(n_q, device=A_s.device, dtype=torch.float32)
            dV = A_s.T @ torch.linalg.solve(M, R_out)
        v_ref_n = v_orig_h[patch_pos_abs].norm(dim=-1, keepdim=True).clamp_min(1e-5)
        dv_n = dV.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return dV * torch.clamp((float(self.value_refit_clamp) * v_ref_n) / dv_n, max=1.0)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        try:
            length = kv[0][0].size(-2)
            start = min(self.prefix_tokens, length)
            stop_mid = max(start, length - self.exact_recent_tokens)
            if stop_mid - start < 96:
                return ("ru-exact", [(k.clone(), v.clone()) for k, v in kv])

            n_mid = stop_mid - start
            n_groups = len(kv) // self._group_size
            g_h = self._heads // self._head_group
            work_dev = kv[0][0].device
            devices = {kv[i][0].device for i in range(0, len(kv), self._group_size)}
            rots = self._rotations(devices, start, stop_mid)

            ec = self.entropy_codec
            e8_sb = _AdaptiveStreamBuilder(codec="none", shuffle_width=1)
            rad_sb = _AdaptiveStreamBuilder(codec="zlib" if ec != "none" else "none", shuffle_width=1)
            w6_sb = _AdaptiveStreamBuilder(codec="zlib" if ec != "none" else "none", shuffle_width=1)
            f16_sb = _AdaptiveStreamBuilder(codec=ec, shuffle_width=2)
            i8_sb = _AdaptiveStreamBuilder(codec=ec, shuffle_width=1)
            bf16_sb = _AdaptiveStreamBuilder(codec=ec, shuffle_width=2)
            idx_sb = _AdaptiveStreamBuilder(codec=ec, shuffle_width=2)

            # 1) Stage-1 (pipelined per depth split): projection for a split's groups is computed right before
            #    that split's backbone and freed after its local residual -> peak holds ~1 split, not 9 groups.
            gK_blocks = [None] * (n_groups * g_h)
            gV_blocks = [None] * (n_groups * g_h)
            rmsK_list = [None] * (n_groups * g_h)
            rmsV_list = [None] * (n_groups * g_h)
            raw_lk_list, raw_lv_list = [None] * n_groups, [None] * n_groups
            centers_hat_k, centers_hat_v = [None] * n_groups, [None] * n_groups
            groups_center_meta = [None] * n_groups

            def _stage1(g_idx):
                first = g_idx * self._group_size
                layers = kv[first : first + self._group_size]
                dev = layers[0][0].device
                metas = []
                for comp, rank, raws, cents, rms_l, blocks in (
                        (0, self.key_stage1_rank, raw_lk_list, centers_hat_k, rmsK_list, gK_blocks),
                        (1, self.val_stage1_rank, raw_lv_list, centers_hat_v, rmsV_list, gV_blocks)):
                    feat = self._join_f32(layers, comp, start, stop_mid, dev, rots[dev])
                    cen, mn = _center_blocks(feat)
                    del feat
                    sc, bas = self._projection(g_idx, comp, dev, rank)
                    lat = cen.div_(sc) @ bas
                    del cen
                    pk = _pack_centers(mn)
                    metas.append(tuple(sb.add(t) for sb, t in zip((f16_sb, i8_sb, f16_sb), pk, strict=True)))
                    cents[g_idx] = _unpack_centers(*pk)
                    raws[g_idx] = lat
                    for hg in range(g_h):
                        x = lat[hg].to(work_dev)
                        r_s = x.square().mean().sqrt().clamp_min_(1e-6).half()
                        rms_l[g_idx * g_h + hg] = float(r_s.item())
                        blocks[g_idx * g_h + hg] = (g_idx, hg)
                        del x
                groups_center_meta[g_idx] = (str(dev), metas[0], metas[1])

            # 3) Stage-2: Local Per-Group Full-PCA E8 Residual Coding + Exact Closed-Loop Base BF16 Reconstruction!
            base_kv = [None] * len(kv)
            groups_local_meta = [None] * n_groups
            pad_c = -n_mid % _CENTER_BLOCK
            def _local(g_idx):
                first = g_idx * self._group_size
                layers = kv[first : first + self._group_size]
                dev = layers[0][0].device
                cos, sin = rots[dev]

                k_g = torch.stack([
                    GK_hat_blocks[g_idx * g_h + hg].to(dev) * rmsK_list[g_idx * g_h + hg]
                    for hg in range(g_h)
                ], dim=0)
                v_g = torch.stack([
                    GV_hat_blocks[g_idx * g_h + hg].to(dev) * rmsV_list[g_idx * g_h + hg]
                    for hg in range(g_h)
                ], dim=0)
                for hg in range(g_h):
                    GK_hat_blocks[g_idx * g_h + hg] = None
                    GV_hat_blocks[g_idx * g_h + hg] = None

                # Compute exact local residual in PCA space & encode via 64D-Hadamard E8!
                wk_loc, wk_rad = self._local_k_plan(g_idx)
                rk_rec, rk_m = self._encode_local_res(raw_lk_list[g_idx] - k_g, wk_loc, wk_rad, dev, e8_sb, rad_sb, f16_sb)
                if rk_rec is not None:
                    k_g[..., : rk_rec.size(-1)].add_(rk_rec)
                raw_lk_list[g_idx] = None

                wv_loc, wv_rad = self._local_v_plan(g_idx)
                rv_rec, rv_m = self._encode_local_res(raw_lv_list[g_idx] - v_g, wv_loc, wv_rad, dev, e8_sb, rad_sb, f16_sb)
                if rv_rec is not None:
                    v_g[..., : rv_rec.size(-1)].add_(rv_rec)
                raw_lv_list[g_idx] = None

                groups_local_meta[g_idx] = ((groups_center_meta[g_idx][0], groups_center_meta[g_idx][1], groups_center_meta[g_idx][2], rk_m, rv_m))

                sc_k, bas_k = self._projection(g_idx, 0, dev, self.key_stage1_rank)
                k_feat = (k_g @ bas_k.mT).mul_(sc_k)
                k_feat = (F.pad(k_feat, (0, 0, 0, pad_c)).unflatten(-2, (-1, _CENTER_BLOCK)).add_(centers_hat_k[g_idx])).flatten(-3, -2)[..., :n_mid, :]

                sc_v, bas_v = self._projection(g_idx, 1, dev, self.val_stage1_rank)
                v_feat = (v_g @ bas_v.mT).mul_(sc_v)
                v_feat = (F.pad(v_feat, (0, 0, 0, pad_c)).unflatten(-2, (-1, _CENTER_BLOCK)).add_(centers_hat_v[g_idx])).flatten(-3, -2)[..., :n_mid, :]

                for li, (kl, vl) in enumerate(zip(self._split_f32(k_feat, len(layers)), self._split_f32(v_feat, len(layers)), strict=True)):
                    l_idx = first + li
                    l_dev = layers[li][0].device
                    ko, vo = layers[li][0].clone(), layers[li][1].clone()
                    ko[0, :, start:stop_mid, :] = _rotate_keys(kl[0], cos, sin).to(device=l_dev, dtype=torch.bfloat16)
                    vo[0, :, start:stop_mid, :] = vl[0].to(device=l_dev, dtype=torch.bfloat16)
                    base_kv[l_idx] = (ko, vo)
            # 2) Stage-1: 3-Region Depth-Split Predictive FJLT2-RQE8 Backbone
            splits_meta = []
            GK_hat_blocks = [None] * (n_groups * g_h)
            GV_hat_blocks = [None] * (n_groups * g_h)
            prev_uv_hat = None

            for pi, (g0, g1, rk_cfg, rv_cfg) in enumerate(self._active_splits(n_groups)):
                nb = (g1 - g0) * g_h
                for g_ in range(g0, g1):
                    _stage1(g_)
                b0, b1 = g0 * g_h, g1 * g_h
                GK_p = torch.cat([raw_lk_list[g][h].to(work_dev) / rmsK_list[bi]
                                  for bi, (g, h) in enumerate(gK_blocks[b0:b1], start=b0)], dim=-1)
                GV_p = torch.cat([raw_lv_list[g][h].to(work_dev) / rmsV_list[bi]
                                  for bi, (g, h) in enumerate(gV_blocks[b0:b1], start=b0)], dim=-1)
                for bi in range(b0, b1):
                    gK_blocks[bi] = None
                    gV_blocks[bi] = None

                rk = min(int(rk_cfg), n_mid, GK_p.size(1))
                rv = min(int(rv_cfg), n_mid, GV_p.size(1))
                Ukp, Skp, Vkp = _deterministic_rsvd(GK_p, rk, niter=2, seed=20261500 + pi)
                Uvp, Svp, Vvp = _deterministic_rsvd(GV_p, rv, niter=2, seed=20261520 + pi)
                del GK_p, GV_p
                Xkp, Xvp = Ukp * Skp.unsqueeze(0), Uvp * Svp.unsqueeze(0)
                del Ukp, Skp, Uvp, Svp

                if prev_uv_hat is not None:
                    W_vv, wvv_m = self._fit_encode_W6(prev_uv_hat, Xvp, w6_sb, f16_sb)
                    pred_v = prev_uv_hat[:, : W_vv.size(0)] @ W_vv
                    res_v_hat, uv_m = self._encode_U_fjlt_rqe8(Xvp - pred_v, self.uv_res_tier_mode, work_dev, e8_sb, rad_sb, f16_sb)
                    uv_hat = pred_v + res_v_hat
                    del pred_v, res_v_hat, W_vv
                else:
                    wvv_m = None
                    uv_hat, uv_m = self._encode_U_fjlt_rqe8(Xvp, self.uv0_tier_mode, work_dev, e8_sb, rad_sb, f16_sb)
                prev_uv_hat = uv_hat

                W_vk, wvk_m = self._fit_encode_W6(uv_hat, Xkp, w6_sb, f16_sb)
                pred_k = uv_hat[:, : W_vk.size(0)] @ W_vk
                res_k_hat, uk_m = self._encode_U_fjlt_rqe8(Xkp - pred_k, self.uk_res_tier_mode, work_dev, e8_sb, rad_sb, f16_sb)
                uk_hat = pred_k + res_k_hat
                del Xkp, Xvp, pred_k, res_k_hat, W_vk

                vk_hat, vk_m = self._encode_V_fjlt_rqe8(Vkp, nb, self.vk_tier_mode, work_dev, e8_sb, rad_sb, f16_sb)
                vv_hat, vv_m = self._encode_V_fjlt_rqe8(Vvp, nb, self.vv_tier_mode, work_dev, e8_sb, rad_sb, f16_sb)
                del Vkp, Vvp

                GK_p_hat = uk_hat @ vk_hat.T
                GV_p_hat = uv_hat @ vv_hat.T
                del uk_hat, vk_hat, vv_hat
                for loc_b in range(nb):
                    GK_hat_blocks[b0 + loc_b] = GK_p_hat[:, loc_b * self.key_stage1_rank : (loc_b + 1) * self.key_stage1_rank]
                    GV_hat_blocks[b0 + loc_b] = GV_p_hat[:, loc_b * self.val_stage1_rank : (loc_b + 1) * self.val_stage1_rank]
                del GK_p_hat, GV_p_hat
                splits_meta.append((g0, g1, wvv_m, uv_m, wvk_m, uk_m, vk_m, vv_m))
                for g_ in range(g0, g1):
                    _local(g_)
                    centers_hat_k[g_] = centers_hat_v[g_] = None
            del prev_uv_hat, gK_blocks, gV_blocks

            del GK_hat_blocks, GV_hat_blocks, raw_lk_list, raw_lv_list, centers_hat_k, centers_hat_v

            # 4) Stage-3: K-Aware Minimax Hybrid Patches + Zero-Byte Sparse Value Refit
            ch_bf16, ch_rq_v, ch_rq_k = self._select_k_minimax_patches(kv, base_kv, queries, start, stop_mid, length)
            layers_meta = []
            for l_idx in range(len(kv)):
                l_dev = kv[l_idx][0].device
                ek_edge = torch.cat((kv[l_idx][0][..., :start, :], kv[l_idx][0][..., stop_mid:, :]), dim=-2)
                ev_edge = torch.cat((kv[l_idx][1][..., :start, :], kv[l_idx][1][..., stop_mid:, :]), dim=-2)
                edge_m = (_edge_add(kv[l_idx][0], start, stop_mid, 0, bf16_sb, i8_sb, f16_sb), _edge_add(kv[l_idx][1], start, stop_mid, 1, bf16_sb, i8_sb, f16_sb))

                q_in = None if queries is None else queries[l_idx]
                ref_q = self._get_ref_q(l_idx, q_in, length, l_dev) if self.value_refit_lam > 0.0 else None
                q_grp_l = ref_q[0].float().unflatten(0, (self._heads, -1)).flatten(1, 2) if (ref_q is not None and ref_q.size(-2) >= 2) else None

                head_patches = []
                for h in range(self._heads):
                    ib = ch_bf16[l_idx, h].nonzero(as_tuple=False).squeeze(-1)
                    iv = ch_rq_v[l_idx, h].nonzero(as_tuple=False).squeeze(-1)
                    ik = ch_rq_k[l_idx, h].nonzero(as_tuple=False).squeeze(-1)

                    if ik.numel() > 0:
                        ik_d = ik.to(l_dev)
                        res_k = kv[l_idx][0][0, h, start + ik_d, :].float() - base_kv[l_idx][0][0, h, start + ik_d, :].float()
                        dk_rec, rqk_p = self._encode_rqe8_128(res_k, 2, l_dev, e8_sb, f16_sb)
                        rqk_m = (idx_sb.add(_encode_sorted_deltas(ik)), rqk_p)
                    else:
                        ik_d, dk_rec, rqk_m = None, None, None

                    v_bf_target = kv[l_idx][1][0, h, start + ib.to(l_dev), :] if ib.numel() > 0 else None
                    v_rq_target = kv[l_idx][1][0, h, start + iv.to(l_dev), :].float() if iv.numel() > 0 else None
                    if q_grp_l is not None and (ib.numel() + iv.numel()) > 0:
                        k_fin = base_kv[l_idx][0][0, h].float().clone()
                        v_pat = base_kv[l_idx][1][0, h].float().clone()
                        if ib.numel() > 0:
                            ib_d = ib.to(l_dev)
                            k_fin[start + ib_d] = kv[l_idx][0][0, h, start + ib_d].float()
                            v_pat[start + ib_d] = kv[l_idx][1][0, h, start + ib_d].float()
                        if ik_d is not None:
                            k_fin[start + ik_d] = (k_fin[start + ik_d] + dk_rec).to(torch.bfloat16).float()
                        if iv.numel() > 0:
                            iv_d = iv.to(l_dev)
                            v_pat[start + iv_d] = kv[l_idx][1][0, h, start + iv_d].float()
                        pos_parts = [p for p in (start + ib.to(l_dev) if ib.numel() > 0 else None, start + iv.to(l_dev) if iv.numel() > 0 else None) if p is not None]
                        dV_ref = self._refit_patched_values(
                            kv[l_idx][0][0, h].float(), kv[l_idx][1][0, h].float(), k_fin, v_pat, q_grp_l[h], torch.cat(pos_parts, dim=0)
                        )
                        if dV_ref is not None:
                            nb_p = ib.numel()
                            if nb_p > 0:
                                v_bf_target = (v_bf_target.float() + dV_ref[:nb_p]).to(torch.bfloat16)
                            if iv.numel() > 0:
                                v_rq_target = v_rq_target + dV_ref[nb_p:]

                    if ib.numel() > 0:
                        ib_d = ib.to(l_dev)
                        bf_m = (idx_sb.add(_encode_sorted_deltas(ib)), _q8_add(kv[l_idx][0][0, h, start + ib_d, :], -1, i8_sb, f16_sb), _q8_add(v_bf_target, -1, i8_sb, f16_sb))
                    else:
                        bf_m = None

                    if iv.numel() > 0:
                        iv_d = iv.to(l_dev)
                        res_v = v_rq_target - base_kv[l_idx][1][0, h, start + iv_d, :].float()
                        _, rqv_p = self._encode_rqe8_128(res_v, 2, l_dev, e8_sb, f16_sb)
                        rqv_m = (idx_sb.add(_encode_sorted_deltas(iv)), rqv_p)
                    else:
                        rqv_m = None

                    head_patches.append((bf_m, rqv_m, rqk_m))
                layers_meta.append((str(l_dev), edge_m, tuple(head_patches)))

            return (
                "ru-hybrid-fjlt-v1q8",
                length,
                start,
                stop_mid,
                str(work_dev),
                (self.key_stage1_rank, self.val_stage1_rank),
                tuple(rmsK_list),
                tuple(rmsV_list),
                tuple(splits_meta),
                tuple(groups_local_meta),
                tuple(layers_meta),
                (
                    e8_sb.finalize(),
                    rad_sb.finalize(),
                    w6_sb.finalize(),
                    f16_sb.finalize(),
                    i8_sb.finalize(),
                    bf16_sb.finalize(),
                    idx_sb.finalize(),
                ),
            )
        finally:
            self._clear_observer()

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == "ru-exact":
            return compressed[1]
        if compressed[0] != "ru-hybrid-fjlt-v1q8":
            raise ValueError(f"Unsupported Route U tag: {compressed[0]}")

        (
            _, length, start, stop_mid, work_dev_str,
            (rk_s1, rv_s1), rmsK_list, rmsV_list, splits_meta,
            groups_local_meta, layers_meta, streams,
        ) = compressed

        n_mid = stop_mid - start
        n_groups = len(groups_local_meta)
        g_h = self._heads // self._head_group
        work_dev = self._resolve_device(work_dev_str)
        e8_r, rad_r, w6_r, f16_r, i8_r, bf16_r, idx_r = (_AdaptiveStreamReader(s) for s in streams)

        GK_hat_blocks = [None] * (n_groups * g_h)
        GV_hat_blocks = [None] * (n_groups * g_h)
        prev_uv_hat = None

        for g0, g1, wvv_m, uv_m, wvk_m, uk_m, vk_m, vv_m in splits_meta:
            nb = (g1 - g0) * g_h
            b0 = g0 * g_h
            uv_part = self._decode_U_fjlt_rqe8(uv_m, work_dev, e8_r, rad_r, f16_r)
            if wvv_m is not None:
                r_in_v, W_vv = self._decode_W6(wvv_m, work_dev, w6_r, f16_r)
                uv_hat = prev_uv_hat[:, :r_in_v] @ W_vv + uv_part
                del W_vv, uv_part
            else:
                uv_hat = uv_part
            prev_uv_hat = uv_hat

            r_in_k, W_vk = self._decode_W6(wvk_m, work_dev, w6_r, f16_r)
            uk_hat = uv_hat[:, :r_in_k] @ W_vk + self._decode_U_fjlt_rqe8(uk_m, work_dev, e8_r, rad_r, f16_r)
            del W_vk

            vk_hat = self._decode_V_fjlt_rqe8(vk_m, work_dev, e8_r, rad_r, f16_r)
            vv_hat = self._decode_V_fjlt_rqe8(vv_m, work_dev, e8_r, rad_r, f16_r)
            GK_p_hat = uk_hat @ vk_hat.T
            GV_p_hat = uv_hat @ vv_hat.T
            del uk_hat, vk_hat, vv_hat

            for loc_b in range(nb):
                GK_hat_blocks[b0 + loc_b] = GK_p_hat[:, loc_b * rk_s1 : (loc_b + 1) * rk_s1]
                GV_hat_blocks[b0 + loc_b] = GV_p_hat[:, loc_b * rv_s1 : (loc_b + 1) * rv_s1]
            del GK_p_hat, GV_p_hat
        del prev_uv_hat

        devices = {self._resolve_device(g[0]) for g in groups_local_meta} | {self._resolve_device(l[0]) for l in layers_meta}
        rots = self._rotations(devices, start, stop_mid)
        pad_c = -n_mid % _CENTER_BLOCK
        restored = [None] * len(layers_meta)

        for g_idx, (dev_str, ck_m, cv_m, rk_m, rv_m) in enumerate(groups_local_meta):
            dev = self._resolve_device(dev_str)
            cos, sin = rots[dev]

            k_g = torch.stack([
                GK_hat_blocks[g_idx * g_h + hg].to(dev) * rmsK_list[g_idx * g_h + hg]
                for hg in range(g_h)
            ], dim=0)
            v_g = torch.stack([
                GV_hat_blocks[g_idx * g_h + hg].to(dev) * rmsV_list[g_idx * g_h + hg]
                for hg in range(g_h)
            ], dim=0)
            for hg in range(g_h):
                GK_hat_blocks[g_idx * g_h + hg] = None
                GV_hat_blocks[g_idx * g_h + hg] = None

            if rk_m is not None:
                rk_rec = self._decode_local_res(rk_m, g_h, n_mid, dev, e8_r, rad_r, f16_r)
                k_g[..., : rk_rec.size(-1)].add_(rk_rec)
            if rv_m is not None:
                rv_rec = self._decode_local_res(rv_m, g_h, n_mid, dev, e8_r, rad_r, f16_r)
                v_g[..., : rv_rec.size(-1)].add_(rv_rec)

            sc_k, bas_k = self._projection(g_idx, 0, dev, rk_s1)
            k_feat = (k_g @ bas_k.mT).mul_(sc_k)
            ck_cent = _unpack_centers(f16_r.read(ck_m[0], dev), i8_r.read(ck_m[1], dev), f16_r.read(ck_m[2], dev))
            k_feat = (F.pad(k_feat, (0, 0, 0, pad_c)).unflatten(-2, (-1, _CENTER_BLOCK)).add_(ck_cent)).flatten(-3, -2)[..., :n_mid, :]

            sc_v, bas_v = self._projection(g_idx, 1, dev, rv_s1)
            v_feat = (v_g @ bas_v.mT).mul_(sc_v)
            cv_cent = _unpack_centers(f16_r.read(cv_m[0], dev), i8_r.read(cv_m[1], dev), f16_r.read(cv_m[2], dev))
            v_feat = (F.pad(v_feat, (0, 0, 0, pad_c)).unflatten(-2, (-1, _CENTER_BLOCK)).add_(cv_cent)).flatten(-3, -2)[..., :n_mid, :]

            first = g_idx * self._group_size
            for li, (kl, vl) in enumerate(zip(self._split_f32(k_feat, self._group_size), self._split_f32(v_feat, self._group_size), strict=True)):
                l_idx = first + li
                l_dev_str, (ek_m, ev_m), head_patches = layers_meta[l_idx]
                l_dev = self._resolve_device(l_dev_str)
                ek_edge = _edge_read(ek_m, bf16_r, i8_r, f16_r, l_dev)
                ev_edge = _edge_read(ev_m, bf16_r, i8_r, f16_r, l_dev)

                ko = torch.empty((1, self._heads, length, self._width), dtype=torch.bfloat16, device=l_dev)
                vo = torch.empty((1, self._heads, length, self._width), dtype=torch.bfloat16, device=l_dev)
                ko[..., :start, :] = ek_edge[..., :start, :]
                ko[..., stop_mid:, :] = ek_edge[..., start:, :]
                vo[..., :start, :] = ev_edge[..., :start, :]
                vo[..., stop_mid:, :] = ev_edge[..., start:, :]
                ko[0, :, start:stop_mid, :] = _rotate_keys(kl[0], cos, sin).to(device=l_dev, dtype=torch.bfloat16)
                vo[0, :, start:stop_mid, :] = vl[0].to(device=l_dev, dtype=torch.bfloat16)

                for h, (bf_m, rqv_m, rqk_m) in enumerate(head_patches):
                    if bf_m is not None:
                        ib = _decode_sorted_deltas(idx_r.read(bf_m[0], l_dev), l_dev)
                        ko[0, h, start + ib, :] = _q8_read(bf_m[1], i8_r, f16_r, l_dev)
                        vo[0, h, start + ib, :] = _q8_read(bf_m[2], i8_r, f16_r, l_dev)
                    if rqv_m is not None:
                        iv = _decode_sorted_deltas(idx_r.read(rqv_m[0], l_dev), l_dev)
                        vo[0, h, start + iv, :] = (vo[0, h, start + iv, :].float() + self._decode_rqe8_128(rqv_m[1], l_dev, e8_r, f16_r)).to(torch.bfloat16)
                    if rqk_m is not None:
                        ik = _decode_sorted_deltas(idx_r.read(rqk_m[0], l_dev), l_dev)
                        ko[0, h, start + ik, :] = (ko[0, h, start + ik, :].float() + self._decode_rqe8_128(rqk_m[1], l_dev, e8_r, f16_r)).to(torch.bfloat16)

                restored[l_idx] = (ko, vo)

        return restored


class RouteUHybrid24x(_RouteUHybridBase):
    """~24-28x (4K) / ~30-36x (16K): 3-Split FJLT2 Backbone + Depth-Protected Local Full-PCA E8 + 0-Byte Value Refit!"""
    profile_name = "route_u_hybrid_24x"
    depth_splits = ((0, 2, 384, 384), (2, 6, 256, 256), (6, 9, 384, 384))
    bf16_patches_per_4k = 3600
    rq_v_patches_per_4k = 44000
    rq_k_patches_per_4k = 22000

    def _local_k_plan(self, g_idx):
        if g_idx <= 1 or g_idx >= 6:
            return (512, 192)
        return (384, 128)

    def _local_v_plan(self, g_idx):
        if g_idx <= 1 or g_idx >= 6:
            return (640, 192)
        return (512, 128)


class RouteUHybrid35x(_RouteUHybridBase):
    """~34-39x (4K) / ~46-54x (16K): 3-Split FJLT2 Backbone + Lean Local Full-PCA E8 + 0-Byte Value Refit!"""
    profile_name = "route_u_hybrid_35x"
    depth_splits = ((0, 2, 384, 384), (2, 6, 256, 256), (6, 9, 384, 384))
    bf16_patches_per_4k = 3000
    rq_v_patches_per_4k = 44000
    rq_k_patches_per_4k = 22000

    def _local_k_plan(self, g_idx):
        if g_idx <= 1 or g_idx >= 6:
            return (320, 0)
        return (192, 0)

    def _local_v_plan(self, g_idx):
        if g_idx <= 1 or g_idx >= 6:
            return (384, 0)
        return (256, 0)


KVCompressor = RouteUHybrid35x


class KVCompressor(RouteUHybrid35x):
    """Claude fusion: Route U backbone + heterogeneous depth-aware local residual plans
    (groups 2-6 = layers 8-27 were the measured weak spot of U35x)."""
    profile_name = "route_claude_u4_q8"
    exact_recent_tokens = 8

    def _local_k_plan(self, g_idx):
        return (384,128) if 2 <= g_idx <= 6 else (320,0)

    def _local_v_plan(self, g_idx):
        return (512,128) if 2 <= g_idx <= 6 else (384,0)


