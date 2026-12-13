"""AutoCache dictionary and predictive coding for full-length Qwen3-8B caches."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import math
from pathlib import Path
import zlib

import numpy as np
import torch
import triton
import triton.language as tl
import torch.nn.functional as F


ASSET_VERSION = "autocache-dictionary-1"
PAYLOAD_VERSION = "autocache-entropy-1"
SINKS = 4
SEGMENT = 256
NORM_STEP = 1 / 32


def rotate(keys, cosine, sine):
    first, second = keys.float().chunk(2, dim=-1)
    return torch.cat((first * cosine - second * sine, second * cosine + first * sine), dim=-1)


def rotary(positions, frequencies):
    phase = positions.float()[:, None] * frequencies.to(positions.device)
    return phase.cos(), phase.sin()


def cache_rows(layers, positions, frequencies):
    heads, width = layers[0][0].shape[1], layers[0][0].shape[-1]
    cosine, sine = rotary(positions, frequencies)
    rows = torch.empty((positions.numel(), len(layers), 2, heads, width),
                       device=positions.device, dtype=torch.float16)
    for index, (keys, values) in enumerate(layers):
        key = keys[0].index_select(-2, positions.to(keys.device)).to(positions.device)
        value = values[0].index_select(-2, positions.to(values.device)).to(positions.device)
        rows[:, index, 0].copy_(rotate(key, cosine, -sine).transpose(0, 1))
        rows[:, index, 1].copy_(value.transpose(0, 1))
    return rows


def _bytes(stream):
    return torch.frombuffer(bytearray(stream), dtype=torch.uint8)


def _deflate(tensor):
    return zlib.compress(tensor.contiguous().cpu().numpy(), level=1)


def _inflate(stream, dtype, shape, device):
    data = bytearray(zlib.decompress(stream.cpu().numpy()))
    return torch.frombuffer(data, dtype=dtype).reshape(shape).to(device)


def pack_basis(vectors):
    steps = vectors.float().abs().amax(dim=-1, keepdim=True).div_(127).clamp_min_(1e-6).half()
    codes = vectors.float().div_(steps).round_().clamp_(-127, 127).to(torch.int8)
    return codes.cpu(), steps.cpu()


def _basis(pack, device):
    codes, steps = pack
    return codes.to(device).half().mul_(steps.to(device))


def key_norms(rows):
    keys = rows[:, :, 0]
    return torch.linalg.vector_norm(keys, dim=-1, keepdim=True, dtype=torch.float32).div_(
        math.sqrt(keys.size(-1))).clamp_min_(1e-4)


def standardize(rows, sensitivity):
    matrix = rows.flatten(1)
    mean = matrix.mean(dim=0, dtype=torch.float32).half()
    matrix.sub_(mean)
    head_rms = rows[::4].float().square().mean(dim=(0, -1), keepdim=True).sqrt_().clamp_min_(1e-4)
    scale = (head_rms / sensitivity[None, ..., None]).half().clamp_min_(1e-5)
    return rows.div_(scale).flatten(1), mean, scale.flatten()


def _encode_norms(rows, local):
    norms = key_norms(rows)
    if not local:
        return (False, norms[::4].square().mean(0).sqrt_().half(), None)
    log_norms = norms.log2()
    centers = log_norms.mean(dim=0).half()
    codes = log_norms.sub_(centers).div_(NORM_STEP).round_().clamp_(-127, 127).to(torch.int8)
    rows[:, :, 0].div_(norms)
    return True, centers, _bytes(_deflate(codes))


def _decode_norms(pack, length):
    local, reference, stream = pack
    if not local:
        return reference.float()
    codes = stream if stream.ndim > 1 else _inflate(stream, torch.int8, (length, *reference.shape), reference.device)
    return codes.float().mul_(NORM_STEP).add_(reference).exp2_()


def _pack_int4(vectors):
    values = vectors.float()
    steps = values.square().mean(-1, keepdim=True).sqrt_().mul_(0.34)
    steps = steps.maximum(values.abs().amax(-1, keepdim=True).div_(10)).clamp_min_(1e-6).half()
    codes = values.div_(steps).round_().clamp_(-7, 7).add_(7).to(torch.uint8)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    compressed = _deflate(packed)
    stream = _bytes(compressed) if len(compressed) < packed.nbytes else packed
    return (stream, steps), codes.half().sub_(7).mul_(steps)


def _unpack_int4(pack, width):
    stream, steps = pack
    if stream.ndim == 1:
        stream = _inflate(stream, torch.uint8, (*steps.shape[:-1], width // 2), steps.device)
    codes = torch.stack((stream & 15, stream >> 4), dim=-1).flatten(-2)
    return codes.half().sub_(7).mul_(steps)


def _parents(latent):
    """Match coefficient rows to earlier rows within each independently decoded segment."""
    length = latent.size(0)
    device = latent.device
    probe = latent[:, :128].float()
    spread = probe[::4].square().mean(0).clamp_min_(1e-6).pow_(0.35)
    probe = F.pad((probe / spread).half(), (0, 0, 0, -length % SEGMENT))
    probe = probe.reshape(-1, SEGMENT, probe.size(-1))
    norm = probe.float().square().sum(-1)
    similarity = 2 * (probe @ probe.mT).float() - norm[:, None, :]
    rows = torch.arange(SEGMENT, device=device)
    similarity.masked_fill_(rows[:, None] <= rows[None, :], -torch.inf)
    quality, prior = similarity.max(-1)
    offsets = torch.where(quality > norm * 0.16, rows - prior, 0).flatten()[:length].to(torch.uint8)
    return offsets


def _parent_indices(offsets):
    indices = torch.arange(offsets.numel(), device=offsets.device)
    return torch.where(offsets != 0, indices - offsets, offsets.numel())


def _unpredict(symbols, offsets):
    parent = F.pad(_parent_indices(offsets), (0, 1), value=offsets.numel())
    result = F.pad(symbols, (0, 1))
    for _ in range(SEGMENT.bit_length()):
        result = result + result.index_select(-1, parent)
        parent = parent.index_select(0, parent)
    return result[:, :-1]


def _symbol_stream(symbols, sparse):
    if not sparse:
        return _deflate(symbols)
    if symbols.is_cuda:
        return zlib.compress(_sparse_bytes(symbols), level=1)
    flat = symbols.contiguous().cpu().numpy().reshape(-1)
    mask = flat != 0
    return zlib.compress(np.packbits(mask).tobytes() + flat[mask].tobytes(), level=1)


def _read_symbols(stream, sparse, shape, device):
    if not sparse:
        return _inflate(stream, torch.int8, shape, device)
    size = math.prod(shape)
    mask_bytes = (size + 7) // 8
    data = np.frombuffer(zlib.decompress(stream.cpu().numpy()), dtype=np.uint8)
    mask = np.unpackbits(data[:mask_bytes], count=size).view(np.bool_)
    values = np.zeros(size, dtype=np.int8)
    values[mask] = data[mask_bytes:].view(np.int8)
    return torch.from_numpy(values.reshape(shape)).to(device)


def _quantize(matrix, steps):
    return matrix.div(steps[:, None]).round_().clamp_(-127, 127).to(torch.int8)


def _fit_deflate_coefficients(latent, budget, use_prediction):
    coefficients = latent.mT.contiguous().float()
    rank, length = coefficients.shape
    device = latent.device
    scale = coefficients[:, ::4].square().mean(dim=-1).clamp_min_(1e-6).pow_(0.16)
    min_steps = coefficients.abs().amax(dim=-1).div_(126).clamp_min_(1e-6)
    count = min(length // 48, 10)
    probe_indices = (torch.arange(count, device=device)[:, None] * (length // count)
                     + torch.arange(48, device=device)).flatten()
    probe = coefficients.index_select(1, probe_indices)
    probe_budget = budget * probe.size(1) / length
    offsets = _parents(latent) if use_prediction else None
    parent_pack = None
    if offsets is not None:
        parent = _parent_indices(offsets)
        parent_pack = _bytes(_deflate(offsets))
        reference = coefficients.index_select(1, parent[probe_indices].clamp_max(length - 1))
        reference.mul_((offsets[probe_indices] != 0)[None])

    def steps_for(factor):
        return (scale * factor).maximum(min_steps).half()

    def probe_stream(factor, predicted, sparse):
        steps = steps_for(factor)
        symbols = _quantize(probe, steps)
        if predicted:
            symbols.sub_(_quantize(reference, steps))
        return len(_symbol_stream(symbols, sparse))

    lower, upper = -9.0, 8.0
    for _ in range(7):
        middle = (lower + upper) / 2
        if probe_stream(2 ** middle, False, False) <= probe_budget:
            upper = middle
        else:
            lower = middle
    factor = 2 ** upper
    overhead = parent_pack.nbytes * probe.size(1) / length if parent_pack is not None else 0
    modes = ((False, False), (False, True), (True, False), (True, True)) if overhead else (
        (False, False), (False, True))
    predicted, sparse = min(modes, key=lambda mode: probe_stream(factor, *mode) + overhead * mode[0])
    if predicted:
        budget -= parent_pack.nbytes
    else:
        parent_pack = None
    budget -= rank * 2
    best = None
    lower, upper = 0.0, None
    for _ in range(7):
        steps = steps_for(factor)
        symbols = _quantize(coefficients, steps)
        encoded = symbols - F.pad(symbols, (0, 1)).index_select(1, parent) if predicted else symbols
        stream = _symbol_stream(encoded, sparse)
        fraction = len(stream) / max(budget, 1)
        if fraction <= 1:
            best = (steps, parent_pack, sparse, _bytes(stream)), symbols
            if fraction >= 0.975:
                break
            upper = factor
            factor = math.sqrt(factor * lower) if lower else factor * max(0.55, fraction ** 0.66)
        else:
            lower = factor
            factor = math.sqrt(factor * upper) if upper else factor * max(1.05, fraction ** 1.4)
    if best is None:
        steps = (2 * coefficients.abs().amax(dim=-1) + 1).half()
        symbols = torch.zeros_like(coefficients, dtype=torch.int8)
        best = (steps, None, False, _bytes(_deflate(symbols))), symbols
    packet, symbols = best
    return packet, symbols.mT.half().mul_(packet[0]), symbols


def _decode_coefficients(packet, length, device):
    steps, links, coder, stream = packet
    shape = steps.numel(), length
    symbols = _read_symbols(stream, coder, shape, device)
    if links is not None:
        symbols = _unpredict(symbols, _inflate(links, torch.uint8, (length,), device))
    return symbols.mT.half().mul_(steps)


def _encode_mix(latent, rank):
    sample = latent[::4].float()
    _, directions = torch.linalg.eigh(sample.mT @ sample)
    transform = directions[:, -rank:].flip(1).mT.contiguous()
    packet, restored = _pack_int4(transform)
    basis = restored.float()
    gram = basis @ basis.mT
    gram.diagonal().add_(0.005)
    return packet, restored, torch.linalg.solve(gram, basis).half()


def _patch(matrix, budget, span, width, importance_power):
    length, columns = matrix.shape
    blocks = columns // width
    candidates = math.ceil(length / span) * blocks
    count = min(candidates, budget // (span * (width // 2 + 2) + 4))
    if count <= 0:
        return None
    features = matrix.reshape(length, blocks, width)
    energies = torch.linalg.vector_norm(features, dim=-1, dtype=torch.float32).square_()
    priorities = F.pad(energies, (0, 0, 0, -length % span)).reshape(-1, span, blocks).mean(1)
    priorities.mul_(priorities.mean(-1, keepdim=True).clamp_min_(1e-8).pow_(importance_power))
    selected = priorities.flatten().topk(count, sorted=False).indices.sort().values
    positions = selected.div(blocks, rounding_mode="floor")[:, None] * span
    positions = positions + torch.arange(span, device=matrix.device)
    block = selected.remainder(blocks)
    rows = features[positions.clamp_max(length - 1), block[:, None]]
    packet, _ = _pack_int4(rows)
    return span, _bytes(_deflate(selected.int())), packet


def _apply_patch(matrix, patch, width):
    if patch is None:
        return
    span, indices, packet = patch
    length, columns = matrix.shape
    blocks = columns // width
    count = packet[1].size(0)
    selected = _inflate(indices, torch.int32, (count,), matrix.device).long()
    positions = selected.div(blocks, rounding_mode="floor")[:, None] * span
    positions = positions + torch.arange(span, device=matrix.device)
    block = selected.remainder(blocks)[:, None].expand_as(positions)
    valid = positions < length
    target = matrix.reshape(length, blocks, width)
    target[positions[valid], block[valid]] += _unpack_int4(packet, width)[valid]


def _nbytes(packet):
    if isinstance(packet, torch.Tensor):
        return packet.nbytes
    return sum(_nbytes(item) for item in packet) if isinstance(packet, (tuple, list)) else 0
class KVCompressor:
    """Recover BF16 K/V for every original RoPE position using a fixed dictionary."""

    target_ratio = 70
    patch_share = 0.22
    patch_span = 4
    patch_importance = 0.50
    use_prediction = True
    per_token_key_norm = True
    key_norm_power = 0.8
    sensitivity_power = 1.0
    mix_rank = 640
    asset_path = Path(__file__).with_name("assets.pt")

    def __init__(self, model, tokenizer):
        config = model.config
        table = torch.load(self.asset_path, map_location="cpu", weights_only=True)
        self._heads, self._width = config.num_key_value_heads, config.head_dim
        if (table["version"], table["layers"], table["heads"], table["width"]) != (
            ASSET_VERSION, config.num_hidden_layers, self._heads, self._width
        ):
            raise ValueError("AutoCache dictionary has a different model geometry")
        self._groups = table["groups"]
        self._group_size = table["group_size"]
        self._importance = table["sensitivity"]
        self._frequencies = config.rope_theta ** (
            -torch.arange(0, self._width, 2, dtype=torch.float32, device="cpu") / self._width
        )
        self._device_tables = {}

    def _dictionary(self, index, device):
        key = index, device
        if key not in self._device_tables:
            self._device_tables[key] = _basis(self._groups[index], device)
        return self._device_tables[key]

    def _project(self, rows, dictionary, budget):
        latent = rows @ dictionary.mT
        transform = None
        decoder = dictionary
        fit = _fit_deflate_coefficients
        codes, restored, symbols = fit(latent, budget, self.use_prediction)
        rank = min(self.mix_rank, latent.size(1) - 16)
        if rank >= 64 and rows.size(0) >= 2048 and rank * latent.size(1) // 2 < budget * 0.28:
            proposed, rotation, analysis = _encode_mix(latent, rank)
            selected, rebuilt, proposal_symbols = fit(latent @ analysis.mT, budget - _nbytes(proposed),
                                                  self.use_prediction)
            basis = rotation @ dictionary
            sample = rows[::16].float()
            baseline_error = (sample - restored[::16] @ dictionary).square().mean()
            rotated_error = (sample - rebuilt[::16] @ basis).square().mean()
            if rotated_error < baseline_error:
                symbols = proposal_symbols
                transform, codes, restored, decoder = proposed, selected, rebuilt, basis
        return codes, transform, restored @ decoder, symbols

    def _encode_group(self, rows, index, budget):
        device = rows.device
        norms = _encode_norms(rows, self.per_token_key_norm)
        offset = index * self._group_size
        importance = self._importance[offset:offset + rows.size(1)].to(device).pow(self.sensitivity_power)
        length, groups, _, _, width = rows.shape
        matrix, mean, scale = standardize(rows, importance)
        shape = length, groups, 2, self._heads, width
        budget -= _nbytes((norms, mean, scale)) + groups * 2 * self._heads * 2
        coefficient_budget = int(budget * (1 - self.patch_share))
        codes, transform, approximation, symbols = self._project(matrix, self._dictionary(index, device), coefficient_budget)
        true_energy = matrix[::8].reshape(-1, *shape[1:]).float().square().mean(dim=(0, -1))
        coded_energy = approximation[::8].reshape(-1, *shape[1:]).float().square().mean(dim=(0, -1))
        gain = (true_energy / coded_energy.clamp_min_(1e-6)).clamp_(0.5, 2.5).pow_(0.27).half()
        per_channel = gain.unsqueeze(-1).expand(shape[1:]).reshape(-1)
        difference = matrix.sub_(approximation.mul_(per_channel))
        bias = difference.mean(0, dtype=torch.float32).half()
        mean.add_(bias * scale.repeat_interleave(width))
        difference.sub_(bias)
        patch_budget = budget - _nbytes((codes, transform))
        patch = _patch(difference, patch_budget, self.patch_span, width, self.patch_importance)
        return (mean, scale, norms, gain, transform, codes, patch), symbols

    @torch.inference_mode()
    def _encode_device(self, entries, length):
        device = entries[0][1][0][0].device
        positions = torch.arange(SINKS, length, device=device)
        packets = []
        for index, layers in entries:
            sinks = [tuple(tensor[..., :SINKS, :].clone() for tensor in layer) for layer in layers]
            size = sum(tensor.nbytes for layer in layers for tensor in layer)
            budget = int(size / self.target_ratio) - _nbytes(sinks) - 6144
            rows = cache_rows(layers, positions, self._frequencies)
            packet, symbols = self._encode_group(rows, index, budget)
            packets.append((index, _repack(sinks, packet, symbols)))
            del rows, symbols
        return packets

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        if length < 1024:
            return 0, [tuple(tensor.clone() for tensor in layer) for layer in kv]
        by_device = {}
        for index, first in enumerate(range(0, len(kv), self._group_size)):
            layers = kv[first:first + self._group_size]
            device = layers[0][0].device
            by_device.setdefault(device, []).append((index, layers))
        if len(by_device) == 1:
            sequences = [self._encode_device(next(iter(by_device.values())), length)]
        else:
            encode = partial(self._encode_device, length=length)
            with ThreadPoolExecutor(max_workers=len(by_device)) as workers:
                sequences = list(workers.map(encode, by_device.values()))
        indexed = sorted(packet for sequence in sequences for packet in sequence)
        groups = [packet for _, packet in indexed]
        return PAYLOAD_VERSION, length, groups

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]
        version, length, groups = compressed
        if version != PAYLOAD_VERSION:
            raise ValueError(f"Unknown AutoCache payload {version!r}")
        restored, rotations = [], {}
        for index, (sinks, packet) in enumerate(groups):
            mean, scale, norms, gain, transform, codes, patch = packet
            device = mean.device
            if device not in rotations:
                positions = torch.arange(SINKS, length, device=device)
                rotations[device] = rotary(positions, self._frequencies)
            cosine, sine = rotations[device]
            basis = self._dictionary(index, device)
            if transform is not None:
                basis = _unpack_int4(transform, basis.size(0)) @ basis
            if codes[2] == 'int-archive':
                sinks = _restore_sinks(sinks, self._group_size, self._heads, self._width, device)
                coeff, norm_codes = _restore_codes(codes[0], codes[1], codes[3], length-SINKS, norms[1])
                norms = (True, norms[1], norm_codes)
            else:
                coeff = _decode_coefficients(codes, length - SINKS, device)
            matrix = coeff @ basis
            matrix.mul_(gain.flatten().repeat_interleave(self._width))
            _apply_patch(matrix, patch, self._width)
            matrix.mul_(scale.repeat_interleave(self._width)).add_(mean)
            rows = matrix.reshape(length - SINKS, len(sinks), 2, self._heads, self._width)
            targets = _decode_norms(norms, length - SINKS)
            key = rows[:, :, 0].float()
            rms = key.square().mean(-1, keepdim=True).sqrt_().clamp_min_(1e-4)
            if norms[0]:
                key.mul_(targets * rms.clamp_(0.25, 4.0).pow_(-self.key_norm_power))
            else:
                key.mul_((targets / rms).clamp_(0.60, 1.65).pow_(self.key_norm_power))
            for layer, (sink_key, sink_value) in enumerate(sinks):
                values = rows[:, layer, 1].transpose(0, 1).unsqueeze(0).to(sink_value)
                keys = rotate(key[:, layer].transpose(0, 1), cosine, sine).unsqueeze(0).to(sink_key)
                restored.append((torch.cat((sink_key, keys), dim=-2),
                                 torch.cat((sink_value, values), dim=-2)))
        return restored


# Lossless integer archive. Each interleaved lane has its own rANS state.
# The alphabet is the 256 possible byte patterns, including int8 wraparound.
@triton.jit
def _mask_count(Src, Counts, n, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid*B + tl.arange(0, B)
    x = tl.load(Src+i, i < n, 0)
    tl.store(Counts+pid, tl.sum((x != 0).to(tl.int32), 0))


@triton.jit
def _mask_write(Src, Offsets, Dst, n, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid*B + tl.arange(0, B)
    x = tl.load(Src+i, i < n, 0)
    nz = (x != 0).to(tl.int32)
    pairs = tl.reshape(nz, (B//8, 8))
    byte = tl.sum(pairs << (7-tl.arange(0, 8))[None, :], 1)
    j = pid*(B//8) + tl.arange(0, B//8)
    head = (n+7)//8
    tl.store(Dst+j, byte, j < head)
    off = tl.load(Offsets+pid)
    index = tl.cumsum(nz, 0)-1
    tl.store(Dst+head+off+index, x, x != 0)


def _sparse_bytes(symbols):
    # Exactly numpy.packbits(mask) followed by the nonzeros in C order.
    symbols = symbols.contiguous()
    n = symbols.numel()
    blocks = triton.cdiv(n, 1024)
    counts = torch.empty(blocks, device=symbols.device, dtype=torch.int32)
    _mask_count[(blocks,)](symbols, counts, n, 1024)
    offsets = _offsets(counts)
    dst = torch.empty((n+7)//8+int(offsets[-1]), dtype=torch.uint8, device=symbols.device)
    _mask_write[(blocks,)](symbols, offsets, dst, n, 1024)
    return dst.cpu().numpy()


@triton.jit
def _hist(X, C, H, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X + i, i < n, 0).to(tl.int32)
    c = tl.load(C + i, i < n, 0).to(tl.int32)
    tl.atomic_add(H + ((pid % 32) * 512 + c) * 256 + a, 1, mask=i < n, sem='relaxed')


@triton.jit
def _encode(X, C, Enc, Words, State, Size, n, lanes, rows, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    state = tl.full((B,), 32768, tl.int32)
    count = tl.full((B,), 0, tl.int32)
    for t in tl.range(0, rows, num_stages=1):
        j = (rows - 1 - t) * lanes + i
        x = tl.load(X+j, j < n, 0).to(tl.int32)
        c = tl.load(C+j, j < n, 0).to(tl.int32)
        entry = tl.load(Enc+c*256+x, j < n, 4096*4096)
        freq = entry >> 12
        lo = entry & 4095
        spill = (state >> 19) >= freq
        tl.store(Words+(i+1)*rows-1-count, state & 65535, spill)
        count += spill.to(tl.int32)
        reduced = tl.where(spill, state >> 16, state)
        q = reduced // freq
        state = (q << 12) + (reduced - q*freq) + lo
    tl.store(State+i, state)
    tl.store(Size+i, count)


@triton.jit
def _join(Words, Offsets, Packed, rows):
    i = tl.program_id(0)
    start = tl.load(Offsets+i)
    size = tl.load(Offsets+i+1)-start
    for j in tl.range(0, size, 256, num_stages=1):
        k = j + tl.arange(0, 256)
        val = tl.load(Words+(i+1)*rows-size+k, k < size, 0)
        tl.store(Packed+start+k, val, k < size)


@triton.jit
def _lookup(Cdf, Lookup):
    c = tl.program_id(0)
    slot = tl.arange(0, 4096)
    base = Cdf + c*257
    a = tl.full((4096,), 0, tl.int32)
    for j in tl.static_range(8):
        p = a + (128 >> j)
        a = tl.where(slot >= tl.load(base+p), p, a)
    lo = tl.load(base+a)
    hi = tl.load(base+a+1)
    # freq-1 fits 12 bits even for deterministic distributions.
    tl.store(Lookup+c*4096+slot, ((hi-lo-1) << 20) | (lo << 8) | a)


@triton.jit
def _decode(Packed, Offsets, State, C, D, X, Bad, n, lanes, rows, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    state = tl.load(State+i)
    pos = tl.load(Offsets+i)
    end = tl.load(Offsets+i+1)
    for t in tl.range(0, rows, num_stages=1):
        j = t*lanes + i
        c = tl.load(C+j, j < n, 0).to(tl.int32)
        slot = state & 4095
        entry = tl.load(D + c*4096 + slot, j < n, -1048576)
        tl.store(X + j, entry & 255, j < n)
        freq = ((entry >> 20) & 4095) + 1
        state = (state >> 12)*freq + (slot-((entry >> 8) & 4095))
        fill = state < 32768
        word = tl.load(Packed+pos, fill & (pos < end), 0).to(tl.int32) & 65535
        state = tl.where(fill, (state << 16) | word, state)
        pos += fill.to(tl.int32)
    tl.store(Bad+i, (pos != end) | (state != 32768))


def _offsets(counts):
    return F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))


def _ans_encode(x, ctx):
    x = x.contiguous().view(torch.uint8)
    dev, n = x.device, x.numel()
    bins = torch.zeros((32, 512, 256), device=dev, dtype=torch.int32)
    _hist[(triton.cdiv(n, 1024),)](x, ctx, bins, n, 1024)
    h = bins.sum(0, dtype=torch.int64)
    del bins
    # Give every observed symbol one slot, then apportion the rest exactly.
    active = (h > 0).cumsum(1)
    total = h.sum(1, keepdim=True)
    a = h.cumsum(1)
    cdf = active + (a*(4096-active[:, -1:]) + total//2)//total.clamp_min(1)
    cdf[total.flatten()==0] = 4096
    start = F.pad(cdf[:, :-1], (1, 0))
    freq = (cdf-start).int()
    table = freq*4096 + start.int()
    lanes = max(512, triton.cdiv(n, 4096*128)*128)
    rows = triton.cdiv(n, lanes)
    words = torch.empty(lanes*rows, device=dev, dtype=torch.int16)
    state = torch.empty(lanes, device=dev, dtype=torch.int32)
    length = torch.empty(lanes, device=dev, dtype=torch.int16)
    _encode[(lanes//128,)](x, ctx, table, words, state, length, n, lanes, rows, 128)
    cuts = _offsets(length)
    stream = torch.empty(int(cuts[-1]), device=dev, dtype=torch.int16)
    _join[(lanes,)](words, cuts, stream, rows)
    return _bytes(_deflate(freq.short())), state, length, stream


def _ans_decode(packet, ctx):
    header, state, length, stream = packet
    dev, n, lanes = ctx.device, ctx.numel(), state.numel()
    freq = _inflate(header, torch.int16, (512, 256), dev)
    cdf = F.pad(freq.cumsum(1, dtype=torch.int32), (1, 0))
    lookup = torch.empty((512, 4096), device=dev, dtype=torch.int32)
    _lookup[(512,)](cdf, lookup)
    out = torch.empty(n, device=dev, dtype=torch.int8)
    bad = torch.empty(lanes, device=dev, dtype=torch.bool)
    _decode[(lanes//128,)](stream, _offsets(length), state, ctx, lookup, out, bad,
                          n, lanes, triton.cdiv(n, lanes), 128)
    if bad.any():
        raise ValueError("Invalid rANS state or stream length")
    return out


def _lossless_delta(q, links):
    """One earlier column or a zero predictor. Only integer differences are sent."""
    r, n = q.shape
    device = q.device
    times = torch.arange(n, device=device)
    # Search on the quantized components after the final rate decision.
    feat = q[:512].mT.contiguous().float()
    weight = feat.square().mean(0).clamp_min_(0.002).pow_(-0.35)
    feat = feat.mul_(weight).mul_(0.125).half()
    energy = feat.float().square().sum(1)
    nearest = []
    for i in range(0, n, 512):
        stop = min(i+512, n)
        score = (feat[i:stop] @ feat[:stop].mT).float().mul_(2).sub_(energy[:stop])
        score.masked_fill_(times[i:stop, None] <= times[None, :stop], -torch.inf)
        nearest.append(score.argmax(1))
    earlier = torch.cat(nearest)
    earlier[0] = 0
    best = q
    offsets = torch.zeros_like(times)

    def price(x):
        return x.short().abs().sum(0, dtype=torch.int32) + (x != 0).sum(0, dtype=torch.int32)

    cost = price(q)
    options = [times-earlier]
    if links is not None:
        options.append(_inflate(links, torch.uint8, (n,), device).long())
    for gap in options:
        delta = q - q.index_select(1, times-gap)
        estimate = price(delta)
        take = (gap > 0) & (estimate < cost)
        best = torch.where(take[None], delta, best)
        cost = torch.where(take, estimate, cost)
        offsets = torch.where(take, gap, offsets)
    return best, offsets


def _contexts(r, activity, norm_channels):
    ranks = torch.arange(r, device=activity.device)
    edges = ranks.new_tensor([4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768])
    band = torch.bucketize(ranks, edges, right=True).short()
    main = band[:, None]*16 + activity[None]
    channels = torch.arange(norm_channels, device=activity.device, dtype=torch.int16)
    norm = 256 + channels[:, None]*4 + (activity[None] >> 2)
    return torch.cat((main.flatten(), norm.flatten()))


def _archive_codes(q, links, norms):
    r, n = q.shape
    q = q.contiguous()
    delta, offsets = _lossless_delta(q, links)
    activity = ((delta != 0).sum(0).float().div_(r).sqrt_()*16).clamp_max_(15).byte()
    local, center, wire = norms
    channels = center.numel()
    norms_q = _inflate(wire, torch.int8, (n, channels), q.device).mT.contiguous()
    parent = torch.arange(n, device=q.device)-offsets
    diff = norms_q - norms_q.index_select(1, parent)*(offsets > 0)[None]
    values = torch.cat((delta.flatten(), diff.flatten()))
    ctx = _contexts(r, activity, channels)
    side = torch.cat((offsets.short().view(torch.uint8), activity))
    return _bytes(_deflate(side)), _ans_encode(values, ctx)


def _restore_codes(steps, side, wire, n, center):
    dev = steps.device
    data = _inflate(side, torch.uint8, (3*n,), dev)
    gaps = data[:2*n].view(torch.int16).long()
    activity = data[2*n:]
    r = steps.numel()
    ctx = _contexts(r, activity, center.numel())
    x = _ans_decode(wire, ctx).view(-1, n)
    # Pointer doubling sums every path in Z/256. No FP arithmetic or re-fit.
    root = torch.arange(n, device=dev)
    parent = torch.where(gaps > 0, root-gaps, n)
    parent = F.pad(parent, (0, 1), value=n)
    x = F.pad(x, (0, 1))
    for _ in range(n.bit_length()):
        x = x + x.index_select(1, parent)
        parent = parent.index_select(0, parent)
    coeff = x[:r, :-1].mT.half().mul_(steps)
    norm_codes = x[r:, :-1].mT.contiguous().view(n, *center.shape)
    return coeff, norm_codes


def _pack_sinks(sinks):
    # Separate the sign and mantissa from the BF16 exponent without rounding.
    t = torch.stack([x for pair in sinks for x in pair]).view(torch.int16).flatten()
    low = (t & 127) | ((t >> 8) & 128)
    exponent = (t >> 7) & 255
    return _bytes(_deflate(torch.cat((low, exponent)).byte()))


def _restore_sinks(stream, count, heads, width, device):
    size = 2*count*heads*SINKS*width
    low, exp = _inflate(stream, torch.uint8, (2, size), device).short()
    bits = ((low & 128) << 8) | (exp << 7) | (low & 127)
    return bits.view(torch.bfloat16).view(count, 2, 1, heads, SINKS, width)


def _repack(sinks, packet, symbols):
    mean, scale, norms, gain, transform, codes, patch = packet
    if (not mean.is_cuda or not norms[0] or symbols.size(1) > 32767
            or norms[1].numel() > 64 or sinks[0][0].dtype != torch.bfloat16):
        return sinks, packet
    steps, links, _, _ = codes
    side, stream = _archive_codes(symbols, links, norms)
    candidate = (_pack_sinks(sinks),
                 (mean, scale, (True, norms[1], None), gain, transform,
                  (steps, side, 'int-archive', stream), patch))
    if _nbytes(candidate) + 2048 >= _nbytes((sinks, packet)):
        return sinks, packet
    return candidate
