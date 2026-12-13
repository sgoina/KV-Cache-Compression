"""Full-length document KV coding with a fixed cross-layer dictionary."""

from collections import Counter
import math
from pathlib import Path
import zlib

import numpy as np
import torch
import torch.nn.functional as F


ASSET_VERSION = "dckv-dictionary-1"
PAYLOAD_VERSION = "dckv-predictive-3"
SINKS = 4
TOKEN_WEIGHTS = (0.63, 1.0, 1.55, 2.25)


def rotate(keys, cos, sin):
    first, second = keys.float().chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def rope(frequency, positions):
    phase = positions.float()[:, None] * frequency.to(positions.device)
    return phase.cos(), phase.sin()


def cache_rows(layers, positions, frequency):
    """Read pre-RoPE keys and values as token-major rows."""
    heads, width = layers[0][0].shape[1], layers[0][0].shape[-1]
    cos, sin = rope(frequency, positions)
    rows = torch.empty((positions.numel(), len(layers), 2, heads, width),
                       dtype=torch.float16, device=positions.device)
    for index, (keys, values) in enumerate(layers):
        key = keys[0].index_select(1, positions.to(keys.device)).to(positions.device)
        value = values[0].index_select(1, positions.to(values.device)).to(positions.device)
        rows[:, index, 0].copy_(rotate(key, cos, -sin).transpose(0, 1))
        rows[:, index, 1].copy_(value.transpose(0, 1))
    return rows.flatten(1)


def _bytes(data):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


def _deflate(tensor):
    return zlib.compress(tensor.contiguous().cpu().numpy(), level=1)


def _inflate(stream, dtype, shape, device):
    data = bytearray(zlib.decompress(stream.cpu().numpy()))
    return torch.frombuffer(data, dtype=dtype).view(shape).to(device)


def _context(input_ids, length):
    if input_ids is None or input_ids.numel() != length:
        return None
    ids = input_ids.flatten().tolist()
    contexts = [tuple(ids[position - 3:position + 1][::-1]) for position in range(SINKS, length)]
    counts = Counter(context[:2] for context in contexts)
    words = Counter(ids)
    order = sorted(range(len(contexts)), key=contexts.__getitem__)
    flags = []
    previous = None
    for index in order:
        pair = contexts[index][:2]
        count = counts[pair]
        token_count = words[pair[0]]
        tier = 1
        if count >= 32:
            tier = 0
        elif count <= 2 and token_count <= 3:
            tier = 3
        elif count <= 4 and token_count <= 16:
            tier = 2
        flags.append(tier | (4 if pair == previous else 0))
        previous = pair
    index_dtype = torch.int16 if length <= 32768 else torch.int32
    return (_bytes(_deflate(torch.tensor(order, dtype=index_dtype))),
            _bytes(_deflate(torch.tensor(flags, dtype=torch.uint8))))


def _context_tensors(payload, length, device):
    if payload is None:
        order = torch.arange(length, device=device)
        repeated = torch.zeros(length, dtype=torch.bool, device=device)
        weights = torch.ones((length, 1), dtype=torch.float16, device=device)
    else:
        index_dtype = torch.int16 if length + SINKS <= 32768 else torch.int32
        order = _inflate(payload[0], index_dtype, (length,), device).long()
        flags = _inflate(payload[1], torch.uint8, (length,), device)
        repeated = (flags & 4) != 0
        weights = torch.tensor(TOKEN_WEIGHTS, dtype=torch.float16, device=device)[(flags & 3).long()][:, None]
    return order, repeated, weights


def _predict(symbols, repeated):
    return torch.cat((symbols[:, :1], torch.where(repeated[1:], symbols[:, 1:] - symbols[:, :-1],
                                                 symbols[:, 1:])), dim=-1)


def _unpredict(symbols, repeated):
    positions = torch.arange(symbols.size(-1), device=symbols.device)
    starts = torch.where(repeated, 0, positions).cummax(dim=0).values
    cumulative = F.pad(symbols.cumsum(dim=-1, dtype=torch.int32), (1, 0))
    return (cumulative[:, 1:] - cumulative.index_select(-1, starts)).to(torch.int8)


def _quantize(coefficients, step):
    return coefficients.mul(1 / step).round_().clamp_(-127, 127).to(torch.int8)


def _stream(symbols, repeated, sparse=False):
    if repeated is not None:
        symbols = _predict(symbols, repeated)
    if not sparse:
        return _deflate(symbols)
    values = symbols.contiguous().cpu().numpy().reshape(-1)
    present = values != 0
    return zlib.compress(np.packbits(present).tobytes() + values[present].tobytes(), level=1)


def _read_symbols(stream, mode, rank, length, device):
    if not mode:
        return _inflate(stream, torch.int8, (rank, length), device)
    total = rank * length
    mask_size = (total + 7) // 8
    data = np.frombuffer(zlib.decompress(stream.cpu().numpy()), dtype=np.uint8)
    mask = np.unpackbits(data[:mask_size], count=total).view(np.bool_)
    values = np.zeros(total, dtype=np.int8)
    values[mask] = data[mask_size:].view(np.int8)
    return torch.from_numpy(values.reshape(rank, length)).to(device)


def _encode_coefficients(coefficients, repeated, budget):
    rank, length = coefficients.shape
    blocks = min(8, length // 64)
    stride = length // blocks
    sample = coefficients[:, :stride * blocks].view(rank, blocks, stride)[:, :, :64].flatten(1)
    matches = repeated[:stride * blocks].view(blocks, stride)[:, :64].clone()
    matches[:, 0] = False
    matches = matches.flatten()
    sample_budget = max(1, budget * sample.size(1) // length)
    peak = coefficients.abs().amax().item()
    finest = max(peak / 127, 2 ** -10)
    lower = math.log2(finest)
    upper = max(lower + 1, 10.0)
    for _ in range(8):
        middle = (lower + upper) / 2
        if len(_stream(_quantize(sample, 2 ** middle), None)) <= sample_budget:
            upper = middle
        else:
            lower = middle
    step = 2 ** upper
    sample_symbols = _quantize(sample, step)
    modes = ((False, False), (True, False), (False, True), (True, True))
    prediction, sparse = min(modes, key=lambda mode: len(_stream(sample_symbols, matches if mode[0] else None,
                                                                 mode[1])))
    predictor = repeated if prediction else None
    lower, upper, best = 0.0, None, None
    for _ in range(6):
        symbols = _quantize(coefficients, step)
        encoded = _stream(symbols, predictor, sparse)
        fraction = len(encoded) / budget
        if fraction <= 1:
            best = (step, prediction, sparse, _bytes(encoded)), symbols
            if fraction >= 0.96 or step <= finest:
                break
            upper = step
            step = math.sqrt(lower * upper) if lower else max(finest, step * max(0.55, fraction ** 0.7))
        else:
            lower = step
            step = math.sqrt(lower * upper) if upper else step * max(1.08, fraction ** 1.45)
    if best is not None:
        return best
    # The all-zero stream fits the budget for the supported context lengths.
    step = 2 * peak + 1
    symbols = _quantize(coefficients, step)
    return (step, False, False, _bytes(_deflate(symbols))), symbols


def _latent_rows(symbols, step, scales, context):
    order, _, weights = context
    coefficients = symbols.mT.float().mul_(scales).mul_(step).div_(weights).half()
    return torch.empty_like(coefficients).index_copy_(0, order, coefficients)


def pack_basis(vectors):
    step = vectors.float().abs().amax(dim=-1, keepdim=True).div_(127).clamp_min_(1e-6).half()
    return vectors.float().div_(step).round_().clamp_(-127, 127).to(torch.int8).cpu(), step.cpu()


def _basis(pack, device):
    codes, steps = pack
    return codes.to(device).half().mul_(steps.to(device))


def _encode_patch(residual, count, span, width, row_weights):
    length = residual.size(0)
    energy = torch.linalg.vector_norm(residual, dim=-1, dtype=torch.float32).square_()
    energy.mul_(row_weights.flatten().float().square_())
    priority = F.pad(energy, (0, -length % span)).view(-1, span).mean(-1)
    priority[-1] = torch.inf
    selected = priority.topk(min(count, priority.numel()), sorted=False).indices.sort().values
    indices = (selected[:, None] * span + torch.arange(span, device=residual.device)).flatten()
    indices = indices[indices < length]
    vectors = residual.index_select(0, indices).unflatten(-1, (-1, width)).float()
    steps = vectors.square().mean(-1, keepdim=True).sqrt_().mul_(0.34).clamp_min_(1e-6).half()
    symbols = vectors.div_(steps).round_().clamp_(-7, 7).add_(7).to(torch.uint8)
    packed = symbols[..., ::2] | symbols[..., 1::2] << 4
    encoded = _deflate(packed)
    stream = _bytes(encoded) if len(encoded) < packed.nbytes else packed
    return indices.to(torch.int16 if length + SINKS <= 32768 else torch.int32), stream, steps.squeeze(-1)


def _decode_patch(payload, width):
    indices, stream, steps = payload
    if stream.ndim == 1:
        stream = _inflate(stream, torch.uint8, (*steps.shape, width // 2), steps.device)
    symbols = torch.stack((stream & 15, stream >> 4), dim=-1).flatten(-2)
    residual = symbols.half().sub_(7).mul_(steps.unsqueeze(-1)).flatten(1)
    return indices.long(), residual


def _encode_rotation(latent, weights, rank):
    """Fit a document basis of combinations of calibrated dictionary directions."""
    sample = latent[::3].float().mul_(weights[::3])
    _, vectors = torch.linalg.eigh(sample.mT @ sample)
    rotation = vectors[:, -rank:].flip(1).mT.contiguous()
    step = rotation.square().mean(-1, keepdim=True).sqrt_().mul_(0.34).clamp_min_(1e-6).half()
    symbols = rotation.div_(step).round_().clamp_(-7, 7).add_(7).to(torch.uint8)
    restored = symbols.half().sub_(7).mul_(step)
    packed = symbols[:, ::2] | symbols[:, 1::2] << 4
    entropy = _deflate(packed)
    stream = _bytes(entropy) if len(entropy) < packed.nbytes else packed
    return (stream, step), restored


def _decode_rotation(payload, width):
    stream, step = payload
    if stream.ndim == 1:
        stream = _inflate(stream, torch.uint8, (step.numel(), width // 2), step.device)
    symbols = torch.stack((stream & 15, stream >> 4), dim=-1).flatten(-2)
    return symbols.half().sub_(7).mul_(step)


def _fit_latent(latent, context, budget):
    order, repeated, weights = context
    activity = latent[::4].float().square().mean(dim=0)
    steps = activity.clamp_min_(1e-6).pow_(0.18).half()
    coefficients = latent.index_select(0, order).mul_(weights).mT.contiguous().float()
    coefficients.div_(steps[:, None])
    codes, symbols = _encode_coefficients(coefficients, repeated, budget - steps.nbytes)
    return (steps, codes), _latent_rows(symbols, codes[0], steps, context)


class KVCompressor:
    """Use only a document's cache and restore each of its positions in BF16."""

    target_ratio = 97
    max_rank = 640
    patch_share = 0.22
    patch_span = 4
    norm_power = 0.35
    adaptive_rank = 320
    repeat_patch_share = 0.26
    rate_flexibility = 0.0
    asset_path = Path(__file__).with_name("assets.pt")

    def __init__(self, model, tokenizer):
        config = model.config
        asset = torch.load(self.asset_path, map_location="cpu", weights_only=True)
        self._heads, self._width = config.num_key_value_heads, config.head_dim
        if (asset["version"], asset["heads"], asset["width"], asset["layers"]) != (
            ASSET_VERSION, self._heads, self._width, config.num_hidden_layers
        ):
            raise ValueError("Projection asset and cache geometry are incompatible")
        self._group_layers = asset["group_layers"]
        self._groups = asset["groups"]
        self._device_groups = {}
        self._frequency = config.rope_theta ** (
            -torch.arange(0, self._width, 2, dtype=torch.float32, device="cpu") / self._width
        )

    def _dictionary(self, group, device):
        cache_key = group, device
        if cache_key not in self._device_groups:
            entry = self._groups[group]
            analysis = _basis(entry["basis"], device)
            synthesis = _basis(entry["synthesis"], device) if "synthesis" in entry else analysis
            self._device_groups[cache_key] = analysis, synthesis, entry["scale"].to(device)
        return self._device_groups[cache_key]

    def _encode_group(self, matrix, group, context, budget, repeated_fraction):
        device = matrix.device
        analysis, synthesis, scale = self._dictionary(group, device)
        order, _, weights = context
        length, columns = matrix.shape
        mean = matrix.mean(dim=0, dtype=torch.float32).half()
        shaped = matrix.unflatten(-1, (-1, 2, self._heads, self._width))
        norms = shaped[::16, :, 0].float().square().mean(dim=(0, -1)).sqrt_().half()
        matrix.sub_(mean).div_(scale)
        latent = matrix @ analysis.mT
        activity = latent[::4].float().square().mean(dim=0)
        count = min(self.max_rank, activity.numel())
        dims = activity.topk(count, sorted=False).indices.sort().values
        decoder = synthesis.index_select(0, dims)
        transform = dims.short()
        data_budget = budget - mean.nbytes - norms.nbytes
        patch_bytes = self.patch_span * (columns // 2 + columns // self._width * 2 + 4)
        patch_share = self.patch_share + self.repeat_patch_share * max(0.0, (repeated_fraction - 0.55) / 0.45)
        patches = max(0, int(data_budget * patch_share) // patch_bytes)
        coeff_budget = data_budget - patch_bytes * patches
        codes, tokens = _fit_latent(latent.index_select(1, dims), context, coeff_budget - transform.nbytes)
        row_weights = torch.empty_like(weights).index_copy_(0, order, weights)
        if self.adaptive_rank and length >= 2048 and latent.size(1) >= 128:
            adapted, rotation = _encode_rotation(latent, row_weights, min(self.adaptive_rank, latent.size(1)))
            rotation_bytes = sum(tensor.nbytes for tensor in adapted)
            if rotation_bytes < coeff_budget * 0.42:
                normalized = rotation.float()
                gram = normalized @ normalized.mT
                gram.diagonal().add_(0.008)
                encoder = torch.linalg.solve(gram, normalized).half()
                other_codes, other_tokens = _fit_latent(latent @ encoder.mT, context, coeff_budget - rotation_bytes)
                other_decoder = rotation @ synthesis
                sample = matrix[::8].float()
                error = (sample - (tokens[::8] @ decoder)).square().mean(dim=1)
                other_error = (sample - (other_tokens[::8] @ other_decoder)).square().mean(dim=1)
                weighted = row_weights[::8, 0].float()
                if (other_error * weighted).sum() < (error * weighted).sum():
                    transform, codes, tokens, decoder = adapted, other_codes, other_tokens, other_decoder
        residual = None
        if patches:
            difference = matrix.sub_(tokens @ decoder)
            bias = difference.mean(0, dtype=torch.float32)
            mean.add_((bias * scale).half())
            residual = _encode_patch(difference.sub_(bias), patches,
                                     self.patch_span, self._width, row_weights)
        return mean, norms, transform, codes, residual

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        if length < 1024:
            return 0, [tuple(tensor.clone() for tensor in layer) for layer in kv]
        metadata = _context(info.get("input_ids"), length)
        groups, contexts = [], {}
        repeated_fraction = 0.55
        if metadata is not None:
            flags = _inflate(metadata[1], torch.uint8, (length - SINKS,), "cpu")
            repeated_fraction = ((flags & 4) != 0).float().mean().item()
        rate_multiplier = min(1.20, max(0.80, 1 + self.rate_flexibility * (0.55 - repeated_fraction)))
        metadata_bytes = sum(tensor.nbytes for tensor in metadata) if metadata is not None else 0
        overhead = 8192 + math.ceil(metadata_bytes / len(self._groups))
        for group, first in enumerate(range(0, len(kv), self._group_layers)):
            layers = kv[first:first + self._group_layers]
            device = layers[0][0].device
            if device not in contexts:
                context = _context_tensors(metadata, length - SINKS, device)
                contexts[device] = context, torch.arange(SINKS, length, device=device)
            context, positions = contexts[device]
            sinks = [tuple(tensor[..., :SINKS, :].clone() for tensor in layer) for layer in layers]
            raw = sum(tensor.nbytes for layer in layers for tensor in layer)
            sink_bytes = sum(tensor.nbytes for layer in sinks for tensor in layer)
            budget = int(raw / self.target_ratio * rate_multiplier) - sink_bytes - overhead
            matrix = cache_rows(layers, positions, self._frequency)
            groups.append((sinks, self._encode_group(matrix, group, context, budget, repeated_fraction)))
        return PAYLOAD_VERSION, length, metadata, groups

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]
        version, length, metadata, groups = compressed
        if version != PAYLOAD_VERSION:
            raise ValueError(f"Unsupported cache payload {version!r}")
        restored, contexts = [], {}
        for group, (sinks, packed) in enumerate(groups):
            mean, norms, transform, (steps, (step, prediction, sparse, stream)), residual = packed
            device = mean.device
            if device not in contexts:
                context = _context_tensors(metadata, length - SINKS, device)
                rotary = rope(self._frequency, torch.arange(SINKS, length, device=device))
                contexts[device] = context, rotary
            context, (cos, sin) = contexts[device]
            _, synthesis, scale = self._dictionary(group, device)
            if isinstance(transform, tuple):
                basis = _decode_rotation(transform, synthesis.size(0)) @ synthesis
            else:
                basis = synthesis.index_select(0, transform.long())
            symbols = _read_symbols(stream, sparse, steps.numel(), length - SINKS, device)
            if prediction:
                symbols = _unpredict(symbols, context[1])
            latent = _latent_rows(symbols, step, steps, context)
            matrix = latent @ basis
            if residual is not None:
                indices, patch = _decode_patch(residual, self._width)
                matrix.index_add_(0, indices, patch)
            matrix.mul_(scale).add_(mean)
            features = matrix.unflatten(-1, (-1, 2, self._heads, self._width)).permute(1, 2, 3, 0, 4)
            for index, ((sink_key, sink_value), (keys, values)) in enumerate(zip(sinks, features, strict=True)):
                key_rms = keys.float().square().mean(-1, keepdim=True).sqrt_().clamp_min_(1e-4)
                gain = (norms[index, :, None, None] / key_rms).clamp_(0.6, 1.65).pow_(self.norm_power)
                key = rotate(keys.float().mul_(gain), cos, sin).unsqueeze(0).to(sink_key)
                restored.append((torch.cat((sink_key, key), dim=-2),
                                 torch.cat((sink_value, values.unsqueeze(0).to(sink_value)), dim=-2)))
        return restored
