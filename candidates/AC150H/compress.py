"""AutoCache dictionary and predictive coding for full-length Qwen3-8B caches."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import math
from pathlib import Path
import zlib

import numpy as np
import torch
import torch.nn.functional as F


ASSET_VERSION = "autocache-dictionary-1"
PAYLOAD_VERSION = "autocache-full-2h"
SINK_INT8 = True      # sink K/V stored as int8 with a per-vector fp16 scale (absmax / 127)
NORM_ANS = True       # per-token key log-norm codes entropy-coded with rANS instead of DEFLATE
MEAN_INT8 = True      # group mean stored as int8 with one fp16 step per 128-wide block
DZ_THETA = 0.15
RECON_DELTA = 0.0
SINKS = 4
SEGMENT = 256
NORM_STEP = 0.03125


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
    if NORM_ANS:
        return True, centers, _bytes(b"A" + ans_encode(_ans_array(codes)))
    return True, centers, _bytes(b"D" + _deflate(codes))


def _decode_norms(pack, length):
    local, reference, stream = pack
    if not local:
        return reference.float()
    shape = (length, *reference.shape)
    if stream.numel() and stream[0].item() == 65:
        restored = ans_decode(stream[1:].cpu().numpy(), math.prod(shape))
        codes = torch.from_numpy(restored.view(np.int8).reshape(shape)).to(reference.device)
    else:
        codes = _inflate(stream[1:], torch.int8, shape, reference.device)
    return codes.float().mul_(NORM_STEP).add_(reference).exp2_()


def _pack_sink(tensor):
    if not SINK_INT8:
        return tensor
    values = tensor.float()
    steps = values.abs().amax(-1, keepdim=True).div_(127).clamp_min_(1e-8).half()
    return values.div_(steps.float()).round_().clamp_(-127, 127).to(torch.int8), steps


def _unpack_sink(pack, dtype):
    if isinstance(pack, torch.Tensor):
        return pack
    codes, steps = pack
    return codes.float().mul_(steps.float()).to(dtype)


def _pack_mean(mean, width):
    if not MEAN_INT8:
        return mean
    values = mean.float().reshape(-1, width)
    steps = values.abs().amax(-1, keepdim=True).div_(127).clamp_min_(1e-8).half()
    return values.div_(steps.float()).round_().clamp_(-127, 127).to(torch.int8), steps


def _unpack_mean(pack):
    if isinstance(pack, torch.Tensor):
        return pack
    codes, steps = pack
    return codes.float().mul_(steps.float()).flatten().half()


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
    scaled = matrix.div(steps[:, None])
    mag = scaled.abs().add_(0.5 - DZ_THETA).floor_().clamp_(0, 127)
    return mag.mul_(scaled.sign()).to(torch.int8)


def _dequant(symbols, steps):
    # reconstruction shifted toward zero for nonzero symbols (Laplacian centroid)
    q = symbols.half() if symbols.dtype != torch.half else symbols
    return (q - q.sign() * RECON_DELTA).mul_(steps)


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
    return packet, _dequant(symbols.mT, packet[0])


def _fit_ans_coefficients(latent, budget, use_prediction):
    coefficients = latent.mT.contiguous().float()
    rank, length = coefficients.shape
    device = latent.device
    scale = coefficients[:, ::4].square().mean(dim=-1).clamp_min_(1e-6).pow_(0.11)
    min_steps = coefficients.abs().amax(dim=-1).div_(126).clamp_min_(1e-6)
    count = min(length // 48, 10)
    probe_indices = (torch.arange(count, device=device)[:, None] * (length // count)
                     + torch.arange(48, device=device)).flatten()
    probe = coefficients.index_select(1, probe_indices)
    stretch = length / probe.size(1)
    full_overhead = _ans_overhead(coefficients.numel())
    sample_overhead = _ans_overhead(probe.numel())
    offsets = _parents(latent) if use_prediction else None
    links = None
    if offsets is not None:
        parent = _parent_indices(offsets)
        links = _bytes(_deflate(offsets))
        matched = coefficients.index_select(1, parent[probe_indices].clamp_max(length - 1))
        matched.mul_((offsets[probe_indices] != 0)[None])

    def steps_for(factor):
        return (scale * factor).maximum(min_steps).half()

    def coded(matrix):
        if CLASS_CODER:
            _, values, band = class_layout_values(matrix)
            return class_data_bytes(values, band)
        return ans_size(_ans_array(matrix)) - sample_overhead

    if CLASS_CODER:
        full_overhead = class_overhead(rank, length)

    def estimate_probe(factor):
        steps = steps_for(factor)
        symbols = _quantize(probe, steps)
        plain = coded(symbols) * stretch + full_overhead
        if links is None:
            return plain, False
        residual = symbols - _quantize(matched, steps)
        predicted = coded(residual) * stretch + full_overhead + links.nbytes
        return min(plain, predicted), predicted < plain

    budget -= rank * 2
    lower, upper = -9.0, 8.0
    for _ in range(9):
        middle = (lower + upper) / 2
        if estimate_probe(2 ** middle)[0] <= budget:
            upper = middle
        else:
            lower = middle
    factor = 2 ** upper
    predicted = estimate_probe(factor)[1]
    if predicted:
        budget -= links.nbytes
    else:
        links = None
    best = None
    lower, upper = 0.0, None
    for _ in range(7):
        steps = steps_for(factor)
        symbols = _quantize(coefficients, steps)
        encoded = symbols - F.pad(symbols, (0, 1)).index_select(1, parent) if predicted else symbols
        if CLASS_CODER:
            classes, values, band = class_layout_values(encoded)
            size = class_data_bytes(values, band) + full_overhead
            values = classes, values, band
        else:
            values = _ans_array(encoded)
            size = ans_size(values)
        fraction = (size + math.ceil(rank * length / ANS_CHUNK)) / max(budget, 1)
        if fraction <= 1:
            best = steps, values, symbols
            if fraction >= 0.985:
                break
            upper = factor
            factor = math.sqrt(factor * lower) if lower else factor * max(0.55, fraction ** 0.66)
        else:
            lower = factor
            factor = math.sqrt(factor * upper) if upper else factor * max(1.05, fraction ** 1.4)
    if best is not None:
        steps, values, symbols = best
        stream = class_encode(*values) if CLASS_CODER else ans_encode(values)
        if len(stream) <= budget:
            return (steps, links, "ansc" if CLASS_CODER else "ans", _bytes(stream)), _dequant(symbols.mT, steps)
    steps = (2 * coefficients.abs().amax(dim=-1) + 1).half()
    symbols = torch.zeros_like(coefficients, dtype=torch.int8)
    return (steps, None, "deflate", _bytes(_deflate(symbols))), _dequant(symbols.mT, steps)


def _decode_coefficients(packet, length, device):
    steps, links, coder, stream = packet
    shape = steps.numel(), length
    if coder == "ansc":
        symbols = torch.from_numpy(class_decode(stream.cpu().numpy(), *shape)).to(device)
    elif coder == "ans":
        restored = ans_decode(stream.cpu().numpy(), math.prod(shape))
        symbols = torch.from_numpy(restored.view(np.int8).reshape(shape)).to(device)
    elif coder == "deflate":
        symbols = _inflate(stream, torch.int8, shape, device)
    else:
        symbols = _read_symbols(stream, coder, shape, device)
    if links is not None:
        symbols = _unpredict(symbols, _inflate(links, torch.uint8, (length,), device))
    return _dequant(symbols.mT, steps)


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

    target_ratio = 150
    patch_share = 0.0
    patch_span = 4
    patch_importance = 0.50
    use_prediction = True
    per_token_key_norm = True
    key_norm_power = 1.0
    sensitivity_power = 1.0
    mix_rank = 640
    coefficient_coder = 'ans'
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
        fit = _fit_ans_coefficients if self.coefficient_coder == "ans" else _fit_deflate_coefficients
        codes, restored = fit(latent, budget, self.use_prediction)
        rank = min(self.mix_rank, latent.size(1) - 16)
        if rank >= 64 and rows.size(0) >= 2048 and rank * latent.size(1) // 2 < budget * 0.28:
            proposed, rotation, analysis = _encode_mix(latent, rank)
            selected, rebuilt = fit(latent @ analysis.mT, budget - _nbytes(proposed),
                                                  self.use_prediction)
            basis = rotation @ dictionary
            sample = rows[::16].float()
            baseline_error = (sample - restored[::16] @ dictionary).square().mean()
            rotated_error = (sample - rebuilt[::16] @ basis).square().mean()
            if rotated_error < baseline_error:
                transform, codes, restored, decoder = proposed, selected, rebuilt, basis
        return codes, transform, restored @ decoder

    def _encode_group(self, rows, index, budget):
        device = rows.device
        norms = _encode_norms(rows, self.per_token_key_norm)
        offset = index * self._group_size
        importance = self._importance[offset:offset + rows.size(1)].to(device).pow(self.sensitivity_power)
        length, groups, _, _, width = rows.shape
        matrix, mean, scale = standardize(rows, importance)
        shape = length, groups, 2, self._heads, width
        mean_bytes = mean.numel() + mean.numel() // width * 2 if MEAN_INT8 else mean.numel() * 2
        budget -= _nbytes((norms, scale)) + mean_bytes + groups * 2 * self._heads * 2
        coefficient_budget = int(budget * (1 - self.patch_share))
        codes, transform, approximation = self._project(matrix, self._dictionary(index, device), coefficient_budget)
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
        return _pack_mean(mean, width), scale, norms, gain, transform, codes, patch

    @torch.inference_mode()
    def _encode_device(self, entries, length):
        device = entries[0][1][0][0].device
        positions = torch.arange(SINKS, length, device=device)
        packets = []
        for index, layers in entries:
            sinks = _pack_sink(torch.stack([torch.stack([tensor[0, :, :SINKS] for tensor in layer]) for layer in layers]))
            size = sum(tensor.nbytes for layer in layers for tensor in layer)
            budget = int(size / self.target_ratio) - _nbytes(sinks) - 6144
            rows = cache_rows(layers, positions, self._frequencies)
            packets.append((index, (sinks, self._encode_group(rows, index, budget))))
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
            mean = _unpack_mean(mean)
            device = mean.device
            if device not in rotations:
                positions = torch.arange(SINKS, length, device=device)
                rotations[device] = rotary(positions, self._frequencies)
            cosine, sine = rotations[device]
            basis = self._dictionary(index, device)
            if transform is not None:
                basis = _unpack_int4(transform, basis.size(0)) @ basis
            coeff = _decode_coefficients(codes, length - SINKS, device)
            matrix = coeff @ basis
            matrix.mul_(gain.flatten().repeat_interleave(self._width))
            _apply_patch(matrix, patch, self._width)
            matrix.mul_(scale.repeat_interleave(self._width)).add_(mean)
            sinks = _unpack_sink(sinks, torch.bfloat16)
            rows = matrix.reshape(length - SINKS, sinks.size(0), 2, self._heads, self._width)
            targets = _decode_norms(norms, length - SINKS)
            key = rows[:, :, 0].float()
            rms = key.square().mean(-1, keepdim=True).sqrt_().clamp_min_(1e-4)
            if norms[0]:
                key.mul_(targets * rms.clamp_(0.25, 4.0).pow_(-self.key_norm_power))
            else:
                key.mul_((targets / rms).clamp_(0.60, 1.65).pow_(self.key_norm_power))
            for layer, (sink_key, sink_value) in enumerate(sinks.unsqueeze(2)):
                values = rows[:, layer, 1].transpose(0, 1).unsqueeze(0).to(sink_value)
                keys = rotate(key[:, layer].transpose(0, 1), cosine, sine).unsqueeze(0).to(sink_key)
                restored.append((torch.cat((sink_key, keys), dim=-2),
                                 torch.cat((sink_value, values), dim=-2)))
        return restored


ANS_BITS = 12
ANS_TOTAL = 1 << ANS_BITS
ANS_STATE_MIN = 1 << 23
ANS_CHUNK = 8192
ANS_BANDS = 8


def _ans_bands(lanes):
    bands = min(lanes, ANS_BANDS)
    return np.arange(lanes, dtype=np.int32) * bands // lanes


def _ans_counts(values):
    lanes = (values.size + ANS_CHUNK - 1) // ANS_CHUNK
    padding = lanes * ANS_CHUNK - values.size
    if padding:
        values = np.pad(values, (0, padding))
    band = _ans_bands(lanes)
    boundaries = np.flatnonzero(np.diff(band)) + 1
    counts = np.stack([np.bincount(part, minlength=256)
                       for part in np.split(values, boundaries * ANS_CHUNK)])
    return values.reshape(lanes, ANS_CHUNK), band, counts


def _ans_frequencies(counts):
    active = counts != 0
    mass = counts * ((ANS_TOTAL - active.sum(axis=1)) / counts.sum(axis=1))[:, None]
    share = np.floor(mass).astype(np.uint32)
    frequencies = share + active
    for i, remainder in enumerate(ANS_TOTAL - frequencies.sum(axis=1)):
        if remainder:
            priorities = np.argsort(mass[i] - share[i])
            frequencies[i, priorities[-int(remainder):]] += 1
    return frequencies


def ans_size(values):
    _, band, counts = _ans_counts(values)
    frequencies = _ans_frequencies(counts)
    costs = ANS_BITS - np.log2(frequencies.clip(min=1))
    return (counts * costs).sum() / 8 + frequencies.size * 2 + band.size * 6


def ans_encode(values):
    rows, band, counts = _ans_counts(values)
    frequencies = _ans_frequencies(counts)
    cumulative = frequencies.cumsum(axis=1, dtype=np.uint32) - frequencies
    lanes = band.size
    state = np.full(lanes, ANS_STATE_MIN, dtype=np.uint32)
    sizes = np.zeros(lanes, dtype=np.uint16)
    output = np.empty((lanes, 2 * ANS_CHUNK), dtype=np.uint8)
    for symbols in rows.T[::-1]:
        freq = frequencies[band, symbols]
        start = cumulative[band, symbols]
        maximum = ((ANS_STATE_MIN >> ANS_BITS) << 8) * freq
        active, = np.nonzero(state >= maximum)
        while active.size:
            output[active, sizes[active]] = state[active] & 255
            sizes[active] += 1
            state[active] >>= 8
            active = active[state[active] >= maximum[active]]
        div, mod = np.divmod(state, freq)
        state = (div << ANS_BITS) + mod + start
    data = output[np.arange(output.shape[1])[None] < sizes[:, None]]
    return frequencies.astype("<u2").tobytes() + sizes.astype("<u2").tobytes() + state.astype("<u4").tobytes() + data.tobytes()


def ans_decode(wire, count):
    lanes = (count + ANS_CHUNK - 1) // ANS_CHUNK
    band = _ans_bands(lanes)
    bands = band[-1] + 1
    frequencies = np.frombuffer(wire, dtype="<u2", count=bands * 256).reshape(bands, 256).astype(np.uint32)
    offset = bands * 512
    sizes = np.frombuffer(wire, dtype="<u2", count=lanes, offset=offset)
    state = np.frombuffer(wire, dtype="<u4", count=lanes, offset=offset + lanes * 2).copy()
    source = np.frombuffer(wire, dtype=np.uint8, offset=offset + lanes * 6)
    cursors = sizes.cumsum(dtype=np.int64)
    cumulative = frequencies.cumsum(axis=1, dtype=np.uint32) - frequencies
    lookup = np.stack([np.repeat(np.arange(256, dtype=np.uint8), freq) for freq in frequencies])
    output = np.empty((ANS_CHUNK, lanes), dtype=np.uint8)
    for target in output:
        slot = state & (ANS_TOTAL - 1)
        symbols = lookup[band, slot]
        target[:] = symbols
        state = frequencies[band, symbols] * (state >> ANS_BITS) + slot - cumulative[band, symbols]
        active, = np.nonzero(state < ANS_STATE_MIN)
        while active.size:
            cursors[active] -= 1
            state[active] = (state[active] << 8) | source[cursors[active]]
            active = active[state[active] < ANS_STATE_MIN]
    return output.T.reshape(-1)[:count]


def _ans_overhead(size):
    lanes = (size + ANS_CHUNK - 1) // ANS_CHUNK
    return min(lanes, ANS_BANDS) * 512 + lanes * 6


def _ans_array(symbols):
    return symbols.contiguous().cpu().numpy().view(np.uint8).reshape(-1)


ANS_CLASSES = 8
CLASS_CODER = False


def _row_classes(encoded):
    """Equal-count classes of coefficient directions ranked by their nonzero rate (sent as one byte per direction)."""
    rate = (encoded != 0).float().mean(1)
    order = torch.argsort(-rate, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(order.numel(), device=order.device)
    return (ranks * ANS_CLASSES // order.numel()).to(torch.uint8).cpu().numpy()


def _class_layout(classes, length):
    order = np.argsort(classes, kind="stable")
    count = classes.size * length
    lanes = (count + ANS_CHUNK - 1) // ANS_CHUNK
    band = classes[order][np.arange(lanes, dtype=np.int64) * ANS_CHUNK // length].astype(np.int32)
    return order, band


def _class_counts(values, band):
    lanes = band.size
    padding = lanes * ANS_CHUNK - values.size
    if padding:
        values = np.pad(values, (0, padding))
    rows = values.reshape(lanes, ANS_CHUNK)
    counts = np.zeros((ANS_CLASSES, 256), dtype=np.int64)
    edges = np.searchsorted(band, np.arange(ANS_CLASSES + 1))
    for k in range(ANS_CLASSES):
        if edges[k + 1] > edges[k]:
            counts[k] = np.bincount(rows[edges[k]:edges[k + 1]].ravel(), minlength=256)
    counts[counts.sum(1) == 0, 0] = 1
    return rows, counts


def class_data_bytes(values, band):
    _, counts = _class_counts(values, band)
    frequencies = _ans_frequencies(counts)
    return (counts * (ANS_BITS - np.log2(frequencies.clip(min=1)))).sum() / 8


def class_overhead(rank, length):
    return ANS_CLASSES * 512 + ((rank * length + ANS_CHUNK - 1) // ANS_CHUNK) * 6 + rank


def class_layout_values(encoded):
    classes = _row_classes(encoded)
    order, band = _class_layout(classes, encoded.size(1))
    values = encoded.cpu().numpy()[order].view(np.uint8).reshape(-1)
    return classes, values, band


def class_encode(classes, values, band):
    rows, counts = _class_counts(values, band)
    frequencies = _ans_frequencies(counts)
    cumulative = frequencies.cumsum(axis=1, dtype=np.uint32) - frequencies
    lanes = band.size
    state = np.full(lanes, ANS_STATE_MIN, dtype=np.uint32)
    sizes = np.zeros(lanes, dtype=np.uint16)
    output = np.empty((lanes, 2 * ANS_CHUNK), dtype=np.uint8)
    for symbols in rows.T[::-1]:
        freq = frequencies[band, symbols]
        start = cumulative[band, symbols]
        maximum = ((ANS_STATE_MIN >> ANS_BITS) << 8) * freq
        active, = np.nonzero(state >= maximum)
        while active.size:
            output[active, sizes[active]] = state[active] & 255
            sizes[active] += 1
            state[active] >>= 8
            active = active[state[active] >= maximum[active]]
        div, mod = np.divmod(state, freq)
        state = (div << ANS_BITS) + mod + start
    data = output[np.arange(output.shape[1])[None] < sizes[:, None]]
    return (classes.astype(np.uint8).tobytes() + frequencies.astype("<u2").tobytes() + sizes.astype("<u2").tobytes()
            + state.astype("<u4").tobytes() + data.tobytes())


def class_decode(wire, rank, length):
    classes = wire[:rank].copy()
    order, band = _class_layout(classes, length)
    count = rank * length
    lanes = band.size
    offset = rank
    frequencies = np.frombuffer(wire, dtype="<u2", count=ANS_CLASSES * 256, offset=offset).reshape(ANS_CLASSES, 256).astype(np.uint32)
    offset += ANS_CLASSES * 512
    sizes = np.frombuffer(wire, dtype="<u2", count=lanes, offset=offset)
    state = np.frombuffer(wire, dtype="<u4", count=lanes, offset=offset + lanes * 2).copy()
    source = np.frombuffer(wire, dtype=np.uint8, offset=offset + lanes * 6)
    cursors = sizes.cumsum(dtype=np.int64)
    cumulative = frequencies.cumsum(axis=1, dtype=np.uint32) - frequencies
    lookup = np.stack([np.repeat(np.arange(256, dtype=np.uint8), freq) for freq in frequencies])
    output = np.empty((ANS_CHUNK, lanes), dtype=np.uint8)
    for target in output:
        slot = state & (ANS_TOTAL - 1)
        symbols = lookup[band, slot]
        target[:] = symbols
        state = frequencies[band, symbols] * (state >> ANS_BITS) + slot - cumulative[band, symbols]
        active, = np.nonzero(state < ANS_STATE_MIN)
        while active.size:
            cursors[active] -= 1
            state[active] = (state[active] << 8) | source[cursors[active]]
            active = active[state[active] < ANS_STATE_MIN]
    flat = output.T.reshape(-1)[:count].view(np.int8).reshape(rank, length)
    restored = np.empty_like(flat)
    restored[order] = flat
    return restored
