"""Full-length xKV with entropy-coded token factors and quantized residuals."""

from collections import Counter
import math
import zlib

import torch
import torch.nn.functional as F


_LEVELS = {
    3: (0.2451, 0.7560, 1.3440, 2.1519),
    4: (0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326),
}
_TOKEN_GAINS = (0.55, 1.0, 1.65, 2.5)
_VERSION = 1


def _rotate(keys, cos, sin):
    first, second = keys.float().chunk(2, dim=-1)
    return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)


def _deflate(data):
    return zlib.compress(data.contiguous().cpu().numpy(), level=1)


def _byte_tensor(data):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8)


def _inflate(stream, dtype, shape, device):
    contents = bytearray(zlib.decompress(stream.cpu().numpy()))
    return torch.frombuffer(contents, dtype=dtype).view(shape).to(device)


def _entropy_pack(tensor):
    stream = _deflate(tensor)
    return _byte_tensor(stream) if len(stream) < tensor.nbytes else tensor


def _entropy_unpack(tensor, shape, device):
    if tensor.ndim == 1:
        return _inflate(tensor, torch.uint8, shape, device)
    return tensor


def _pack_indices(codes, bits):
    if bits == 4:
        return (codes[..., ::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    shifts = torch.arange(0, 24, 3, dtype=torch.int32, device=codes.device)
    words = (codes.unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)
    byte_shifts = torch.arange(0, 24, 8, dtype=torch.int32, device=codes.device)
    return (words.unsqueeze(-1) >> byte_shifts).to(torch.uint8).flatten(-2)


def _unpack_indices(packed, bits):
    if bits == 4:
        return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).to(torch.int32)
    byte_shifts = torch.arange(0, 24, 8, dtype=torch.int32, device=packed.device)
    words = (packed.unflatten(-1, (-1, 3)).int() << byte_shifts).sum(-1, dtype=torch.int32)
    shifts = torch.arange(0, 24, 3, dtype=torch.int32, device=packed.device)
    return ((words.unsqueeze(-1) >> shifts) & 7).flatten(-2)


def _signed_hadamard(width, device):
    table = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while table.size(0) < width:
        table = torch.cat((torch.cat((table, table), 1), torch.cat((table, -table), 1)), 0)
    rng = torch.Generator(device="cpu").manual_seed(2718)
    signs = torch.randint(0, 2, (width,), device="cpu", generator=rng).mul_(2).sub_(1)
    return (table * signs[:, None] / math.sqrt(width)).to(device=device, dtype=torch.float16)


def _encode_rotated(vectors, rotation, levels, bits):
    width = rotation.size(0)
    rotated = (vectors.unflatten(-1, (-1, width)) @ rotation).float()
    scale = rotated.square().mean(dim=-1).sqrt_().clamp_min_(1e-6).half()
    boundaries = (levels[1:] + levels[:-1]) * 0.5
    codes = torch.bucketize(rotated / scale.unsqueeze(-1), boundaries, out_int32=True)
    return _entropy_pack(_pack_indices(codes, bits)), scale


def _decode_rotated(payload, rotation, levels, bits):
    stream, scale = payload
    width = rotation.size(0)
    packed = _entropy_unpack(stream, (*scale.shape, width * bits // 8), scale.device)
    rotated = levels.half()[_unpack_indices(packed, bits)].mul_(scale.unsqueeze(-1))
    return (rotated @ rotation.mT).flatten(-2)


def _right_singular_vectors(matrix, weights, rank):
    """Approximate the xKV shared subspace by one randomized SVD power iteration."""
    rng = torch.Generator(device=matrix.device).manual_seed(1729)
    width = min(rank + 16, *matrix.shape)
    sketch = torch.randn(matrix.size(1), width, device=matrix.device, dtype=matrix.dtype, generator=rng)
    weighted = matrix * weights
    left = torch.linalg.qr((weighted @ sketch).float(), mode="reduced").Q.half()
    right = torch.linalg.qr((weighted.mT @ left).float(), mode="reduced").Q.half()
    left = torch.linalg.qr((weighted @ right).float(), mode="reduced").Q.half()
    reduced = (left.mT @ weighted).float()
    _, eigenvectors = torch.linalg.eigh(reduced @ reduced.mT)
    vectors = eigenvectors[:, -rank:].flip(1).mT @ reduced
    return F.normalize(vectors, dim=-1, eps=1e-7).half()


def _document_metadata(info, start, length):
    tokens = info.get("input_ids")
    if tokens is None or tokens.numel() != length:
        order = torch.arange(length - start, dtype=torch.int32, device="cpu")
        tiers = torch.ones_like(order, dtype=torch.uint8)
    else:
        ids = tokens.reshape(-1).tolist()
        padded = [-1, -1, -1] + ids
        contexts = [tuple(reversed(padded[position:position + 4])) for position in range(start, length)]
        word_counts = Counter(ids)
        pair_counts = Counter(context[:2] for context in contexts)
        tiers = []
        for context in contexts:
            repetitions = pair_counts[context[:2]]
            count = word_counts[context[0]]
            if repetitions >= 32:
                tiers.append(0)
            elif repetitions <= 2 and count <= 3:
                tiers.append(3)
            elif repetitions <= 4 and count <= 16:
                tiers.append(2)
            else:
                tiers.append(1)
        order = torch.tensor(sorted(range(len(contexts)), key=contexts.__getitem__), device="cpu")
        tiers = torch.tensor(tiers, dtype=torch.uint8, device="cpu")
    index_type = torch.int16 if length <= 32768 else torch.int32
    metadata = (_byte_tensor(_deflate(order.to(index_type))), _byte_tensor(_deflate(tiers)))
    return metadata, order.long(), tiers


def _quantized(codes, step, delta):
    rounded = codes.float().mul_(1 / step).round_().clamp_(-127, 127).to(torch.int8)
    if delta:
        rounded = torch.cat((rounded[..., :1], rounded.diff(dim=-1)), dim=-1)
    return _deflate(rounded)


def _fit_coefficients(coefficients, budget):
    channels = coefficients.mT.contiguous()
    length = channels.size(-1)
    blocks = min(8, max(1, length // 64))
    stride = length // blocks
    sample = channels[..., :blocks * stride].unflatten(-1, (blocks, stride))[..., :64].flatten(-2)
    sample_budget = max(1, budget * sample.size(-1) // length)
    peak = channels.abs().amax().item()
    lo = math.log2(max(peak / 256, 2 ** -14))
    hi = max(lo + 1, 8.0)
    for _ in range(7):
        probe = (lo + hi) / 2
        if len(_quantized(sample, 2 ** probe, False)) <= sample_budget:
            hi = probe
        else:
            lo = probe
    step = 2 ** hi
    delta = len(_quantized(sample, step, True)) < len(_quantized(sample, step, False))
    lower, upper, accepted = 0.0, None, None
    for _ in range(6):
        stream = _quantized(channels, step, delta)
        relative = len(stream) / max(1, budget)
        if relative <= 1:
            accepted = step, delta, _byte_tensor(stream)
            if relative >= 0.95:
                break
            upper = step
            step = math.sqrt(step * lower) if lower else step * max(0.55, relative ** 0.7)
        else:
            lower = step
            step = math.sqrt(step * upper) if upper else step * max(1.08, relative ** 1.45)
    if accepted is None:
        # The measured rate can differ between a few sample blocks and the full passage.
        # Raise the last step until the full stream fits.
        while len(stream) > budget:
            step *= 1.35
            stream = _quantized(channels, step, delta)
            if step > 2 * peak + 1 and len(stream) > budget:
                raise ValueError("The coefficient budget is smaller than a zero stream")
        accepted = step, delta, _byte_tensor(stream)
    return accepted


def _decode_coefficients(payload, length, rank, order, gains):
    step, delta, stream = payload
    symbols = _inflate(stream, torch.int8, (rank, length), order.device)
    if delta:
        symbols = symbols.cumsum(dim=-1, dtype=torch.int32).to(torch.int8)
    coefficients = torch.empty((length, rank), dtype=torch.float16, device=order.device)
    coefficients.index_copy_(0, order, symbols.mT.contiguous().half().mul_(step))
    return coefficients.div_(gains)


class KVCompressor:
    """Fit the SVD afresh on cached document tokens and restore all original positions."""

    target_ratio = 70
    prefix_tokens = 4
    group_size = 4
    key_share = 0.48
    residual_share = 0.20
    max_rank = 448
    span_width = 8

    def __init__(self, model, tokenizer):
        config = model.config
        self._width = config.head_dim
        self._heads = config.num_key_value_heads
        self._block = min(self._heads * self._width, 128)
        self._inv_freq = config.rope_theta ** (
            -torch.arange(0, self._width, 2, dtype=torch.float32, device="cpu") / self._width
        )
        self._parameters = {}

    def _device_parameters(self, device):
        if device not in self._parameters:
            rotation = _signed_hadamard(self._block, device)
            tables = {bits: torch.tensor(tuple(-x for x in reversed(values)) + values, device=device)
                      for bits, values in _LEVELS.items()}
            gains = torch.tensor(_TOKEN_GAINS, dtype=torch.float16, device=device)
            self._parameters[device] = rotation, tables, gains
        return self._parameters[device]

    def _rope(self, device, start, stop):
        positions = torch.arange(start, stop, dtype=torch.float32, device=device)
        angles = positions[:, None] * self._inv_freq.to(device)
        return angles.cos(), angles.sin()

    def _features(self, layers, component, start, device, rotary):
        width = self._heads * self._width
        length = layers[0][0].size(-2) - start
        matrix = torch.empty((length, len(layers) * width), dtype=torch.float16, device=device)
        scales = []
        for layer, pair in enumerate(layers):
            features = pair[component][0, :, start:].to(device)
            if component == 0:
                cos, sin = rotary
                features = _rotate(features, cos, -sin)
            sampled = features[:, ::32].float()
            scale = sampled.square().mean(dim=(1, 2), keepdim=True).sqrt_().clamp_min_(1e-4).half()
            matrix[:, layer * width:(layer + 1) * width].copy_(
                (features.half() / scale).transpose(0, 1).reshape(length, width)
            )
            scales.append(scale)
        mean = matrix.mean(dim=0, dtype=torch.float32).half()
        return matrix.sub_(mean), mean, torch.stack(scales)

    def _encode_basis(self, right, rotation, levels):
        leading = right[:32].float()
        step = leading.abs().amax(dim=-1, keepdim=True).div_(127).clamp_min_(1e-6).half()
        codes = leading.div_(step).round_().clamp_(-127, 127).char()
        high = (_byte_tensor(_deflate(codes)), step)
        tail = _encode_rotated(right[32:], rotation, levels[4], 4) if right.size(0) > 32 else None
        return high, tail

    def _decode_basis(self, payload, columns, rotation, levels):
        (stream, step), tail = payload
        leading = _inflate(stream, torch.int8, (step.size(0), columns), step.device).half().mul_(step)
        if tail is None:
            return leading
        return torch.cat((leading, _decode_rotated(tail, rotation, levels[4], 4)))

    def _encode_residual(self, difference, count, gains, rotation, levels):
        length = difference.size(0)
        if not count:
            return None
        span = self.span_width
        energy = difference.float().square().mean(dim=-1).mul_(gains.squeeze(-1).float())
        priorities = F.pad(energy, (0, -length % span)).view(-1, span).mean(dim=-1)
        priorities[-1] = torch.inf
        selected = priorities.topk(min(count, priorities.numel()), sorted=False).indices
        positions = (selected.sort().values[:, None] * span + torch.arange(span, device=selected.device)).flatten()
        positions = positions[positions < length]
        index_type = torch.int16 if length <= 32768 else torch.int32
        quantized = _encode_rotated(difference.index_select(0, positions), rotation, levels[3], 3)
        return positions.to(index_type), quantized

    def _factorize(self, matrix, mean, scale, budget, order, gains, position_bytes):
        length, columns = matrix.shape
        rotation, levels, _ = self._device_parameters(matrix.device)
        factor_budget = budget - mean.nbytes - scale.nbytes
        span_cost = self.span_width * (columns * 3 // 8 + columns // self._block * 2 + position_bytes)
        span_count = int(factor_budget * self.residual_share) // span_cost
        core = factor_budget - span_count * span_cost
        # The feature basis uses 4 bits per dimension after the first 32 vectors.
        # Leave approximately 2.5 bits per token coefficient for the entropy stream.
        per_rank = columns // 2 + columns // self._block * 2 + length * 5 // 16
        rank = min(self.max_rank, length, columns, max(8, (core - columns * 16) // per_rank))
        rank = rank // 8 * 8
        ideal = _right_singular_vectors(matrix, gains, rank)
        basis_payload = self._encode_basis(ideal, rotation, levels)
        right = self._decode_basis(basis_payload, columns, rotation, levels)
        (high_stream, high_step), tail = basis_payload
        basis_bytes = high_stream.nbytes + high_step.nbytes
        if tail is not None:
            basis_bytes += tail[0].nbytes + tail[1].nbytes

        # Refit the token factor against the exact quantized basis used for reconstruction.
        gram = right.float() @ right.float().mT
        gram.diagonal().add_(0.01)
        operator = torch.linalg.solve(gram, right.float()).half()
        coefficients = matrix @ operator.mT
        weighted = coefficients.mul_(gains).index_select(0, order)
        token_payload = _fit_coefficients(weighted, core - basis_bytes)
        if span_count:
            restored = _decode_coefficients(token_payload, length, rank, order, gains)
            difference = matrix.sub_(restored @ right)
            residual = self._encode_residual(difference, span_count, gains, rotation, levels)
        else:
            residual = None
        return mean, scale, basis_payload, token_payload, residual

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        start = self.prefix_tokens
        if length < 1024:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]
        metadata, order_cpu, tiers = _document_metadata(info, start, length)
        overhead = sum(tensor.nbytes for tensor in metadata)
        group_count = math.ceil(len(kv) / self.group_size)
        position_bytes = 2 if length <= 32768 else 4
        groups = []
        for first in range(0, len(kv), self.group_size):
            layers = kv[first:first + self.group_size]
            device = layers[0][0].device
            order = order_cpu.to(device)
            _, _, gains_table = self._device_parameters(device)
            gains = gains_table[tiers.to(device).long()].unsqueeze(-1)
            rotary = self._rope(device, start, length)
            sinks = [tuple(tensor[..., :start, :].clone() for tensor in layer) for layer in layers]
            raw = sum(tensor.nbytes for layer in layers for tensor in layer)
            budget = raw // self.target_ratio - sum(tensor.nbytes for pair in sinks for tensor in pair)
            budget -= 12 * 1024 + math.ceil(overhead / group_count)
            key_budget = int(budget * self.key_share)
            encoded = []
            for component, component_budget in enumerate((key_budget, budget - key_budget)):
                matrix, mean, scale = self._features(layers, component, start, device, rotary)
                encoded.append(self._factorize(matrix, mean, scale, component_budget, order, gains, position_bytes))
                del matrix
            groups.append((sinks, encoded))
        return _VERSION, length, metadata, groups

    def _restore_component(self, payload, order, gains):
        mean, scale, basis_payload, token_payload, residual = payload
        device = mean.device
        rotation, levels, _ = self._device_parameters(device)
        right = self._decode_basis(basis_payload, mean.numel(), rotation, levels)
        coefficients = _decode_coefficients(token_payload, order.numel(), right.size(0), order, gains)
        middle = coefficients @ right
        if residual is not None:
            positions, quantized = residual
            difference = _decode_rotated(quantized, rotation, levels[3], 3)
            middle.index_add_(0, positions.long(), difference)
        middle.add_(mean)
        shape = scale.size(0), self._heads, self._width
        return middle.unflatten(-1, shape).permute(1, 2, 0, 3).mul_(scale)

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]
        version, length, metadata, groups = compressed
        if version != _VERSION:
            raise ValueError(f"Unsupported xKV payload version {version}")
        start = self.prefix_tokens
        index_type = torch.int16 if length <= 32768 else torch.int32
        order_cpu = _inflate(metadata[0], index_type, (length - start,), "cpu").long()
        tiers = _inflate(metadata[1], torch.uint8, (length - start,), "cpu").long()
        restored = []
        for sinks, (key_payload, value_payload) in groups:
            device = sinks[0][0].device
            order = order_cpu.to(device)
            _, _, gains_table = self._device_parameters(device)
            gains = gains_table[tiers.to(device)].unsqueeze(-1)
            keys = self._restore_component(key_payload, order, gains)
            values = self._restore_component(value_payload, order, gains)
            cos, sin = self._rope(device, start, length)
            for (sink_key, sink_value), key, value in zip(sinks, keys, values, strict=True):
                restored.append((
                    torch.cat((sink_key, _rotate(key, cos, sin).unsqueeze(0).to(sink_key)), dim=-2),
                    torch.cat((sink_value, value.unsqueeze(0).to(sink_value)), dim=-2),
                ))
        return restored
