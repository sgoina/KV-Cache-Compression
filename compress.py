from pathlib import Path
import zlib

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# Positive Lloyd–Max reconstruction levels for a standard normal distribution.
_LEVELS = {
    1: (0.7979,),
    2: (0.4528, 1.5104),
    3: (0.2451, 0.7560, 1.3440, 2.1519),
    4: (0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326),
}
_KEY_GROUP = 128
_COEFFICIENT_GROUP = 128
_CENTER_BLOCK = 256


def _pack(codes, bits):
    if bits == 2:
        shifts = torch.arange(0, 8, 2, device=codes.device, dtype=torch.uint8)
        groups = codes.to(torch.uint8).unflatten(-1, (-1, 4))
        return (groups << shifts).sum(-1, dtype=torch.uint8)
    if bits == 4:
        return (codes[..., ::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    shifts = torch.arange(0, 8 * bits, bits, device=codes.device, dtype=torch.int32)
    words = (codes.unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.int32)
    byte_shifts = torch.arange(0, 8 * bits, 8, device=codes.device, dtype=torch.int32)
    return (words.unsqueeze(-1) >> byte_shifts).to(torch.uint8).flatten(-2)


def _unpack(packed, bits):
    if bits == 2:
        shifts = torch.arange(0, 8, 2, device=packed.device, dtype=torch.uint8)
        return ((packed.unsqueeze(-1) >> shifts) & 3).flatten(-2).to(torch.int32)
    if bits == 4:
        return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).to(torch.int32)
    byte_shifts = torch.arange(0, 8 * bits, 8, device=packed.device, dtype=torch.int32)
    words = (packed.unflatten(-1, (-1, bits)).to(torch.int32) << byte_shifts).sum(
        -1, dtype=torch.int32
    )
    shifts = torch.arange(0, 8 * bits, bits, device=packed.device, dtype=torch.int32)
    return ((words.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(-2)


def _rotate_keys(keys, cos, sin):
    first, second = keys.chunk(2, dim=-1)
    rotated = torch.empty(keys.shape, dtype=torch.float32, device=keys.device)
    left, right = rotated.chunk(2, dim=-1)
    torch.mul(first, cos, out=left)
    left.sub_(second * sin)
    torch.mul(second, cos, out=right)
    right.add_(first * sin)
    return rotated


def _key_groups(keys):
    padding = -keys.size(-2) % _KEY_GROUP
    if padding:
        keys = F.pad(keys, (0, 0, 0, padding))
    return keys.unflatten(-2, (-1, _KEY_GROUP))


def _encode_keys(keys, cos, sin, boundaries, bits):
    length = keys.size(-2)
    groups = _key_groups(_rotate_keys(keys, cos, -sin))
    variance, mean = torch.var_mean(groups, dim=-2, correction=0, keepdim=True)
    remainder = length % _KEY_GROUP
    if remainder:
        variance[..., -1:, :, :], mean[..., -1:, :, :] = torch.var_mean(
            groups[..., -1:, :remainder, :], dim=-2, correction=0, keepdim=True,
        )
    groups.sub_(mean)
    if remainder:
        groups[..., -1, remainder:, :] = 0
    # Expand the scale of channels with extreme values before quantizing.
    peak = groups.abs().amax(dim=-2, keepdim=True)
    scale = torch.maximum(variance.sqrt_(), peak / (1.5 * _LEVELS[bits][-1]))
    scale.clamp_min_(1e-6)
    # Quantize the contiguous grouped tensor, then discard the padded codes.
    codes = torch.bucketize(groups.div_(scale), boundaries, out_int32=True)
    del groups
    codes = codes.flatten(-3, -2)[..., :length, :]
    return _pack(codes, bits), scale.to(torch.float16), mean.to(torch.float16)


def _decode_keys(payload, cos, sin, levels, bits):
    packed, scale, mean = payload
    length = packed.size(-2)
    groups = _key_groups(levels[_unpack(packed, bits)])
    keys = groups.mul_(scale).add_(mean).flatten(-3, -2)[..., :length, :]
    return _rotate_keys(keys, cos, sin).to(torch.bfloat16)


def _encode_values(values, rotation, boundaries, bits):
    rotated = (values @ rotation).float()
    scale = rotated.square().mean(dim=-1, keepdim=True).sqrt_().clamp_min_(1e-6)
    codes = torch.bucketize(rotated.div_(scale), boundaries, out_int32=True)
    del rotated
    return _pack(codes, bits), scale.to(torch.float16)


def _decode_values(payload, rotation, levels, bits):
    packed, scale = payload
    rotated = levels[_unpack(packed, bits)].mul_(scale).to(torch.bfloat16)
    return rotated @ rotation.mT


def _important_positions(keys, queries, start, stop, count):
    _, heads, _, width = keys.shape
    window = queries.size(-2)
    # The last queries are from prefill and cannot see later prompt positions.
    future = torch.ones((window, window), device=keys.device, dtype=torch.bool).triu(1)
    importance = torch.zeros(keys.shape[:-1], device=keys.device, dtype=torch.float32)
    transposed_keys = keys.transpose(-2, -1)
    # One query head per KV head keeps the score and softmax buffers small.
    for group in queries.unflatten(1, (heads, -1)).unbind(2):
        scores = (group @ transposed_keys).float().mul_(width ** -0.5)
        scores[..., -window:].masked_fill_(future, -torch.inf)
        torch.maximum(importance, scores.softmax(dim=-1).amax(dim=-2), out=importance)
    return importance[..., start:stop].topk(count, sorted=False).indices + start


def _restore_positions(middle, exact, start, boundary, index):
    restored = torch.cat((exact[..., :start, :], middle, exact[..., start:boundary, :]), dim=-2)
    return restored.scatter_(-2, index, exact[..., boundary:, :])


class ScalarKVCompressor:
    """Pack Qwen3 KV states and store BF16 copies of selected positions."""

    query_window = 64
    key_bits = 3
    value_bits = 2
    recent_tokens = 64
    protected_tokens = 32
    prefix_tokens = 4

    def __init__(self, model, tokenizer):
        config = model.config
        width = config.head_dim
        self._inv_freq = config.rope_theta ** (
            -torch.arange(0, width, 2, dtype=torch.float32, device="cpu") / width
        )
        hadamard = torch.ones(1, 1, dtype=torch.float32, device="cpu")
        while hadamard.size(0) < width:
            top = torch.cat((hadamard, hadamard), dim=1)
            bottom = torch.cat((hadamard, -hadamard), dim=1)
            hadamard = torch.cat((top, bottom), dim=0)
        rng = torch.Generator(device="cpu").manual_seed(42)
        signs = torch.randint(0, 2, (width, 1), generator=rng, device="cpu").mul_(2).sub_(1)
        self._rotation = (hadamard * signs * width ** -0.5).to(torch.bfloat16)
        self._levels = {}
        self._boundaries = {}
        for bits, positive in _LEVELS.items():
            levels = torch.tensor(
                tuple(-level for level in reversed(positive)) + positive, dtype=torch.float32, device="cpu"
            )
            self._levels[bits] = levels
            self._boundaries[bits] = (levels[:-1] + levels[1:]) * 0.5

    def _rotations(self, devices, start, stop):
        params = {}
        for device in devices:
            positions = torch.arange(start, stop, dtype=torch.float32, device=device)
            angles = positions[:, None] * self._inv_freq.to(device)
            params[device] = angles.cos(), angles.sin(), self._rotation.to(device)
        return params

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        start, stop = self.prefix_tokens, length - self.recent_tokens
        if stop <= start:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]

        key_bits, value_bits = self.key_bits, self.value_bits
        params = self._rotations({keys.device for keys, _ in kv}, start, stop)
        boundaries = {
            device: (self._boundaries[key_bits].to(device), self._boundaries[value_bits].to(device))
            for device in params
        }
        count = min(self.protected_tokens, stop - start)
        layers = []
        for (keys, values), query in zip(kv, queries, strict=True):
            cos, sin, rotation = params[keys.device]
            key_boundaries, value_boundaries = boundaries[keys.device]
            key_payload = _encode_keys(keys[..., start:stop, :], cos, sin, key_boundaries, key_bits)
            value_payload = _encode_values(values[..., start:stop, :], rotation, value_boundaries, value_bits)
            positions = _important_positions(keys, query, start, stop, count)
            gather_index = positions.unsqueeze(-1).expand(-1, -1, -1, keys.size(-1))
            exact = tuple(
                torch.cat((tensor[..., :start, :], tensor[..., stop:, :], tensor.gather(-2, gather_index)), dim=-2)
                for tensor in (keys, values)
            )
            layers.append((key_payload, value_payload, positions.to(torch.int16), exact))
        return key_bits, value_bits, start, stop, layers

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]

        key_bits, value_bits, start, stop, layers = compressed
        params = self._rotations({layer[0][0].device for layer in layers}, start, stop)
        levels = {
            device: (self._levels[key_bits].to(device), self._levels[value_bits].to(device))
            for device in params
        }
        result = []
        for key_payload, value_payload, positions, (exact_keys, exact_values) in layers:
            device = positions.device
            cos, sin, rotation = params[device]
            key_levels, value_levels = levels[device]
            boundary = exact_keys.size(-2) - positions.size(-1)
            index = positions.long().unsqueeze(-1).expand(-1, -1, -1, exact_keys.size(-1))
            keys = _restore_positions(
                _decode_keys(key_payload, cos, sin, key_levels, key_bits), exact_keys, start, boundary, index,
            )
            values = _restore_positions(
                _decode_values(value_payload, rotation, value_levels, value_bits),
                exact_values, start, boundary, index,
            )
            result.append((keys, values))
        return result


def _pack_coefficients(coefficients, bits):
    length = coefficients.size(-2)
    padding = -length % _COEFFICIENT_GROUP
    grouped = F.pad(coefficients, (0, 0, 0, padding)).unflatten(-2, (-1, _COEFFICIENT_GROUP))
    low, high = torch.aminmax(grouped, dim=-2, keepdim=True)
    levels = (1 << bits) - 1
    scale = (high - low).div_(levels).clamp_min_(1e-6)
    grouped.sub_(low).div_(scale).round_().clamp_(0, levels)
    codes = grouped.flatten(-3, -2)[..., :length, :].to(torch.uint8)
    return _pack(codes, bits), low, scale


def _unpack_coefficients(payload, bits):
    packed, low, scale = payload
    length = packed.size(-2)
    codes = _unpack(packed, bits).to(torch.float16)
    padding = -length % _COEFFICIENT_GROUP
    grouped = F.pad(codes, (0, 0, 0, padding)).unflatten(-2, (-1, _COEFFICIENT_GROUP))
    return grouped.mul_(scale).add_(low).flatten(-3, -2)[..., :length, :]


def _center_blocks(features):
    length = features.size(-2)
    grouped = F.pad(features, (0, 0, 0, -length % _CENTER_BLOCK)).unflatten(-2, (-1, _CENTER_BLOCK))
    means = grouped.mean(dim=-2, keepdim=True, dtype=torch.float32)
    if length % _CENTER_BLOCK:
        means[..., -1:, :, :].mul_(_CENTER_BLOCK / (length % _CENTER_BLOCK))
    means = means.half()
    return grouped.sub_(means).flatten(-3, -2)[..., :length, :], means


def _pack_basis(basis):
    step = basis.abs().amax(dim=-2, keepdim=True).div_(127).clamp_min_(1e-8).half()
    indices = basis.div(step.float().clamp_min(1e-8)).round_().clamp_(-127, 127).to(torch.int8)
    return indices, step


def _unpack_basis(indices, step):
    return indices.to(torch.float16).mul_(step)


def _pack_centers(means):
    means = means.squeeze(-2).float()
    origin = means.mean(dim=-2, keepdim=True).half()
    return origin, *_pack_basis(means.sub_(origin))


def _unpack_centers(payload):
    origin, indices, step = payload
    return _unpack_basis(indices, step).add_(origin).unsqueeze(-2)


class TransformKVCompressor:
    """Store all positions in calibrated low-rank bases shared across adjacent layers."""

    assets_path = Path(__file__).with_name("assets.pt")
    profile = (248, 144, 4, 3)  # Key rank, Value rank, Key bits, Value bits.
    prefix_tokens = 4
    recent_tokens = 32
    query_window = 1

    def __init__(self, model, tokenizer, *, assets_path=None):
        config = model.config
        data = torch.load(assets_path or self.assets_path, map_location="cpu", weights_only=True)
        expected = (config.head_dim, config.num_hidden_layers, config.num_key_value_heads)
        dimensions = tuple(data[name] for name in ("head_dim", "num_layers", "num_heads"))
        if data["version"] != 1 or dimensions != expected:
            raise ValueError("assets.pt does not match the Qwen3 cache dimensions")
        self._width = config.head_dim
        self._group_size = data["group_size"]
        self._groups = data["groups"]
        self._parameters = {}
        self._inv_freq = config.rope_theta ** (
            -torch.arange(0, self._width, 2, dtype=torch.float32, device="cpu") / self._width
        )

    def _projection(self, index, component, device, rank):
        key = index, component, device, rank
        if key not in self._parameters:
            scale, basis = self._groups[index][component]
            if rank > basis.size(-1) or rank <= 0 or rank % 8:
                raise ValueError(f"Rank {rank} is incompatible with the projection asset")
            self._parameters[key] = scale.to(device).unsqueeze(-2), basis[..., :rank].to(device).contiguous()
        return self._parameters[key]

    def _rotations(self, devices, start, stop):
        table = {}
        for device in devices:
            positions = torch.arange(start, stop, device=device, dtype=torch.float32)
            angles = positions[:, None] * self._inv_freq.to(device)
            table[device] = angles.cos(), angles.sin()
        return table

    def _encode_group(self, layers, component, start, stop, matrix, bits, rotation):
        channel_scale, basis = matrix
        device = basis.device
        shape = (*layers[0][component].shape[:-2], stop - start, len(layers) * self._width)
        features = torch.empty(shape, device=device, dtype=torch.float16)
        for index, layer in enumerate(layers):
            tensor = layer[component][..., start:stop, :].to(device)
            if component == 0:
                cos, sin = rotation
                tensor = _rotate_keys(tensor, cos, -sin)
            features[..., index * self._width:(index + 1) * self._width].copy_(tensor)
        mean = features.mean(dim=-2, keepdim=True, dtype=torch.float32).half()
        features.sub_(mean).div_(channel_scale)
        coefficients = features @ basis
        del features
        return _pack_coefficients(coefficients, bits), mean

    def _decode_group(self, payload, matrix, bits):
        channel_scale, basis = matrix
        packed, mean = payload
        coefficients = _unpack_coefficients(packed, bits)
        return (coefficients @ basis.mT).mul_(channel_scale).add_(mean)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        start, stop = self.prefix_tokens, length - self.recent_tokens
        if stop <= start:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]
        key_rank, value_rank, key_bits, value_bits = self.profile
        if key_bits not in (2, 3, 4) or value_bits not in (2, 3, 4):
            raise ValueError("Projection coefficients need 2, 3, or 4 bits")
        devices = {kv[index][0].device for index in range(0, len(kv), self._group_size)}
        rotations = self._rotations(devices, start, stop)
        groups = []
        for group, first in enumerate(range(0, len(kv), self._group_size)):
            layers = kv[first:first + self._group_size]
            device = layers[0][0].device
            key_matrix = self._projection(group, 0, device, key_rank)
            value_matrix = self._projection(group, 1, device, value_rank)
            rotation = rotations[device]
            keys = self._encode_group(layers, 0, start, stop, key_matrix, key_bits, rotation)
            values = self._encode_group(layers, 1, start, stop, value_matrix, value_bits, rotation)
            exact = [
                tuple(torch.cat((tensor[..., :start, :], tensor[..., stop:, :]), dim=-2) for tensor in layer)
                for layer in layers
            ]
            groups.append((keys, values, exact))
        return 1, start, stop, self.profile, groups

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]
        _, start, stop, profile, groups = compressed
        key_rank, value_rank, key_bits, value_bits = profile
        devices = {keys[0][0].device for keys, _, _ in groups}
        rotations = self._rotations(devices, start, stop)
        restored = []
        for group, (keys, values, exact) in enumerate(groups):
            device = keys[0][0].device
            key_matrix = self._projection(group, 0, device, key_rank)
            value_matrix = self._projection(group, 1, device, value_rank)
            cos, sin = rotations[device]
            key_middle = self._decode_group(keys, key_matrix, key_bits)
            value_middle = self._decode_group(values, value_matrix, value_bits)
            for (exact_keys, exact_values), key, value in zip(
                exact, key_middle.split(self._width, dim=-1), value_middle.split(self._width, dim=-1), strict=True,
            ):
                key = _rotate_keys(key, cos, sin).to(device=exact_keys.device, dtype=torch.bfloat16)
                value = value.to(device=exact_values.device, dtype=torch.bfloat16)
                restored.append((
                    torch.cat((exact_keys[..., :start, :], key, exact_keys[..., start:, :]), dim=-2),
                    torch.cat((exact_values[..., :start, :], value, exact_values[..., start:, :]), dim=-2),
                ))
        return restored


def _bit_bands(rank, bits, mixed):
    # Move bits from the lowest-energy channels to the leading principal components.
    quarter = rank // 32 * 8
    if mixed and quarter and bits < 4:
        return ((quarter, bits + 1), (rank - 2 * quarter, bits), (quarter, bits - 1))
    return ((rank, bits),)


def _encode_latents(latent, bits, boundaries):
    length = latent.size(-2)
    blocks = _key_groups(latent.float())
    variance, mean = torch.var_mean(blocks, dim=-2, keepdim=True, correction=0)
    remainder = length % _KEY_GROUP
    if remainder:
        variance[..., -1:, :, :], mean[..., -1:, :, :] = torch.var_mean(
            blocks[..., -1:, :remainder, :], dim=-2, keepdim=True, correction=0,
        )
    step = variance.sqrt_().clamp_min_(1e-6).half()
    mean = mean.half()
    normalized = blocks.sub_(mean).div_(step).flatten(-3, -2)[..., :length, :].contiguous()
    codes = torch.bucketize(normalized, boundaries, out_int32=True)
    return _pack(codes, bits), mean, step


def _decode_latents(payload, bits, levels):
    packed, mean, step = payload
    length = packed.size(-2)
    values = _key_groups(levels[_unpack(packed, bits)])
    return values.mul_(step).add_(mean).flatten(-3, -2)[..., :length, :]


def _recent_attention_probabilities(keys, query):
    _, heads, _, width = keys.shape
    window = query.size(-2)
    query = query.reshape(heads, -1, width).half()
    logits = (query @ keys[0].half().mT).float().mul_(width ** -0.5)
    causal = torch.ones((window, window), dtype=torch.bool, device=keys.device).triu(1)
    logits[..., -window:].unflatten(-2, (-1, window)).masked_fill_(causal, -torch.inf)
    return logits.softmax(dim=-1).unflatten(-2, (-1, window))


def _recent_attention(keys, query, start, stop):
    attention = _recent_attention_probabilities(keys, query).flatten(1, 2)[..., start:stop]
    return attention.mean(dim=-2), attention.amax(dim=-2)


def _residual_basis(features, base, weights, rank):
    # The small sample Gram matrix yields the right singular vectors in feature space.
    length = features.size(-2)
    sample_count = min(length, max(64, 2 * rank))
    positions = torch.linspace(0, length - 1, sample_count, device=features.device).long()
    sample = features[:, positions].float()
    projection = base.float()
    sample.sub_((sample @ projection) @ projection.mT)
    if weights is not None:
        relative_mass = weights[:, positions] / weights.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        sample.mul_((0.5 + relative_mass.clamp_max_(8)).sqrt_().unsqueeze(-1))
    eigenvalues, left = torch.linalg.eigh(sample @ sample.mT)
    rank = min(rank, sample_count // 8 * 8)
    basis = (sample.mT @ left[..., -rank:]) / eigenvalues[..., None, -rank:].clamp_min(1e-8).sqrt()
    return _pack_basis(basis.flip(-1).contiguous())


def _restore_centers(middle, scale, means):
    length = middle.size(-2)
    middle.mul_(scale)
    padding = -length % _CENTER_BLOCK
    blocks = F.pad(middle, (0, 0, 0, padding)).unflatten(-2, (-1, _CENTER_BLOCK))
    return blocks.add_(_unpack_centers(means)).flatten(-3, -2)[..., :length, :]


class JointPCAKVCompressor(TransformKVCompressor):
    """Keep all tokens in calibrated PCA coordinates with an optional residual SVD."""

    query_window = 16
    # Key rank, Value rank, Key bits, Value bits, mixed bits, Value residual rank, BF16 anchors.
    profile = (672, 896, 3, 3, 1, 0, 8)
    _asset_version = 2
    _payload_version = 2

    def __init__(self, model, tokenizer, *, assets_path=None):
        config = model.config
        data = torch.load(assets_path or self.assets_path, map_location="cpu", weights_only=True)
        expected = (config.head_dim, config.num_hidden_layers, config.num_key_value_heads)
        dimensions = tuple(data[name] for name in ("head_dim", "num_layers", "num_heads"))
        if data["version"] != self._asset_version or dimensions != expected:
            raise ValueError("assets.pt does not match the joint PCA codec or cache dimensions")
        self._width = config.head_dim
        self._heads = config.num_key_value_heads
        self._group_size = data["layer_group"]
        self._head_group = data["head_group"]
        self._load_projections(data)
        self._parameters = {}
        self._inv_freq = config.rope_theta ** (-torch.arange(0, self._width, 2, dtype=torch.float32) / self._width)
        self._levels = {
            bits: torch.tensor(tuple(-x for x in reversed(positive)) + positive, dtype=torch.float16)
            for bits, positive in _LEVELS.items()
        }

    def _load_projections(self, data):
        self._groups = data["groups"]

    def _component_plan(self, group, component, device, profile):
        rank = profile[component]
        bits = profile[component + 2]
        return self._projection(group, component, device, rank), _bit_bands(rank, bits, profile[4])

    def _projection(self, index, component, device, rank):
        key = index, component, device, rank
        if key not in self._parameters:
            scale, packed, step = self._groups[index][component]
            if rank > packed.size(-1) or rank <= 0 or rank % 8:
                raise ValueError(f"Rank {rank} is incompatible with the joint PCA asset")
            basis = _unpack_basis(packed[..., :rank].to(device), step[..., :rank].to(device)).contiguous()
            self._parameters[key] = scale.to(device).unsqueeze(-2), basis
        return self._parameters[key]

    def _join(self, layers, component, start, stop, device, rotation):
        shape = (self._heads // self._head_group, stop - start, len(layers), self._head_group, self._width)
        features = torch.empty(shape, dtype=torch.float16, device=device)
        for index, layer in enumerate(layers):
            tensor = layer[component][0, :, start:stop, :].to(device)
            if component == 0:
                cos, sin = rotation
                tensor = _rotate_keys(tensor, cos, -sin)
            features[:, :, index].copy_(tensor.unflatten(0, (-1, self._head_group)).transpose(1, 2))
        return features.flatten(-3)

    def _encode_component(self, features, projection, bands, boundaries, residual_rank, weights):
        centered, means = _center_blocks(features)
        scale, basis = projection
        centered.div_(scale)
        latent = centered @ basis
        parts = latent.split([width for width, _ in bands], dim=-1)
        packed = [_encode_latents(part, bits, boundaries[bits])
                  for part, (_, bits) in zip(parts, bands, strict=True)]
        extra = None
        if residual_rank and centered.size(-2) >= 8:
            residual = _residual_basis(centered, basis, weights, residual_rank)
            coefficients = centered @ _unpack_basis(*residual)
            extra = (*residual, _encode_latents(coefficients, 3, boundaries[3]))
        return _pack_centers(means), packed, extra

    def _decode_component(self, payload, projection, bands, levels):
        means, payloads, extra = payload
        coefficients = [_decode_latents(data, bits, levels[bits])
                        for data, (_, bits) in zip(payloads, bands, strict=True)]
        scale, basis = projection
        middle = torch.cat(coefficients, dim=-1) @ basis.mT
        if extra:
            indices, step, data = extra
            correction = _decode_latents(data, 3, levels[3])
            middle.baddbmm_(correction, _unpack_basis(indices, step).mT)
        return _restore_centers(middle, scale, means)

    def _attention_metadata(self, keys, query, start, stop, anchors, *, layer_idx=None):
        mass, peaks = _recent_attention(keys, query, start, stop)
        positions = peaks.topk(anchors, sorted=False).indices + start if anchors else None
        return mass, positions

    def _split(self, features, layers):
        for tensor in features.unflatten(-1, (layers, self._head_group, self._width)).unbind(dim=-3):
            yield tensor.transpose(1, 2).flatten(0, 1).unsqueeze(0)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        start, stop = self.prefix_tokens, length - self.recent_tokens
        if stop <= start:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]
        residual_rank, anchors = self.profile[-2:]
        devices = {kv[index][0].device for index in range(0, len(kv), self._group_size)}
        rotations = self._rotations(devices, start, stop)
        boundaries = {
            device: {bits: (levels[:-1] + levels[1:]).mul_(0.5).float().to(device)
                     for bits, levels in self._levels.items()}
            for device in devices
        }
        groups = []
        for group, first in enumerate(range(0, len(kv), self._group_size)):
            layers = kv[first:first + self._group_size]
            device = layers[0][0].device
            weights = []
            exact = []
            for index, layer in enumerate(layers, first):
                positions = None
                pieces = [[tensor[..., :start, :], tensor[..., stop:, :]] for tensor in layer]
                if anchors or residual_rank:
                    query = queries[index][..., -self.query_window:, :]
                    mass, positions = self._attention_metadata(
                        layer[0], query, start, stop, min(anchors, stop - start), layer_idx=index,
                    )
                    if residual_rank:
                        weights.append(mass.to(device).unflatten(0, (-1, self._head_group)).mean(dim=1))
                    if anchors:
                        gather = positions[None, ..., None].expand(-1, -1, -1, self._width)
                        for piece, tensor in zip(pieces, layer, strict=True):
                            piece.append(tensor.gather(-2, gather))
                        positions = positions.short() if stop <= 32768 else positions.int()
                exact.append((positions, *(torch.cat(piece, dim=-2) for piece in pieces)))
            mass = torch.stack(weights).mean(dim=0) if weights else None
            key_plan, key_bands = self._component_plan(group, 0, device, self.profile)
            value_plan, value_bands = self._component_plan(group, 1, device, self.profile)
            key_payload = self._encode_component(
                self._join(layers, 0, start, stop, device, rotations[device]),
                key_plan, key_bands, boundaries[device], 0, None,
            )
            value_payload = self._encode_component(
                self._join(layers, 1, start, stop, device, rotations[device]),
                value_plan, value_bands, boundaries[device], residual_rank, mass,
            )
            groups.append((key_payload, value_payload, exact))
        return self._payload_version, start, stop, self.profile, groups

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]
        version, start, stop, profile, groups = compressed
        if version != self._payload_version:
            raise ValueError("Compressed cache does not match the codec version")
        devices = {keys[0][0].device for keys, _, _ in groups}
        rotations = self._rotations(devices, start, stop)
        levels = {device: {bits: table.to(device) for bits, table in self._levels.items()} for device in devices}
        restored = []
        for group, (keys, values, exact) in enumerate(groups):
            device = keys[0][0].device
            cos, sin = rotations[device]
            key_plan, key_bands = self._component_plan(group, 0, device, profile)
            value_plan, value_bands = self._component_plan(group, 1, device, profile)
            key = self._decode_component(keys, key_plan, key_bands, levels[device])
            value = self._decode_component(values, value_plan, value_bands, levels[device])
            layer_count = len(exact)
            for (positions, exact_key, exact_value), key_layer, value_layer in zip(
                exact, self._split(key, layer_count), self._split(value, layer_count), strict=True,
            ):
                middle = (_rotate_keys(key_layer, cos, sin), value_layer)
                pair = []
                for tensor, anchors in zip(middle, (exact_key, exact_value), strict=True):
                    tensor = tensor.to(device=anchors.device, dtype=torch.bfloat16)
                    if positions is None:
                        pair.append(torch.cat((anchors[..., :start, :], tensor, anchors[..., start:, :]), dim=-2))
                    else:
                        index = positions.long()[None, ..., None].expand(-1, -1, -1, self._width)
                        boundary = anchors.size(-2) - positions.size(-1)
                        pair.append(_restore_positions(tensor, anchors, start, boundary, index))
                restored.append(tuple(pair))
        return restored


def _turbo_scale(blocks):
    return blocks.square().mean(dim=-1).sqrt_().clamp_min_(1e-6).half()


@triton.jit(do_not_specialize=["rows", "blocks_per_token", "stride"])
def _pack_turbo_cuda(latent, boundaries, packed, scales, rows, blocks_per_token, stride,
                    WIDTH: tl.constexpr, BITS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    column = tl.arange(0, WIDTH)
    offset = row // blocks_per_token * stride + row % blocks_per_token * WIDTH
    x = tl.load(latent + offset[:, None] + column[None, :], row[:, None] < rows, other=0).to(tl.float32)
    rms = tl.sqrt(tl.sum(x * x, axis=1) * (1.0 / WIDTH))
    scale = tl.maximum(rms, 1e-6).to(tl.float16)
    tl.store(scales + row, scale, row < rows)
    normalized = tl.div_rn(x, scale[:, None].to(tl.float32))

    code = tl.full((TILE, WIDTH), 0, tl.int32)
    for index in tl.static_range(BITS):
        step = 1 << (BITS - 1 - index)
        threshold = tl.load(boundaries + code + step - 1)
        code += tl.where(normalized > threshold, step, 0)
    symbols = tl.reshape(code, (TILE, WIDTH // 8, 8))
    shifts = tl.arange(0, 8) * BITS
    word = tl.sum(symbols << shifts[None, None, :], axis=2)
    address = row[:, None] * (WIDTH * BITS // 8) + tl.arange(0, WIDTH // 8)[None, :] * BITS
    for byte in tl.static_range(BITS):
        tl.store(packed + address + byte, (word >> (8 * byte)).to(tl.uint8), row[:, None] < rows)


@triton.jit(do_not_specialize=["rows"])
def _unpack_turbo_cuda(packed, scales, levels, latent, rows,
                      WIDTH: tl.constexpr, BITS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    column = tl.arange(0, WIDTH)
    first_byte = (column * BITS) // 8
    shift = (column * BITS) % 8
    address = row[:, None] * (WIDTH * BITS // 8) + first_byte[None, :]
    word = tl.load(packed + address, row[:, None] < rows, other=0).to(tl.int32)
    if BITS == 3:
        second = tl.load(packed + address + 1, (row[:, None] < rows) & (shift[None, :] > 5), other=0)
        word |= second.to(tl.int32) << 8
    code = (word >> shift[None, :]) & ((1 << BITS) - 1)
    scale = tl.load(scales + row, row < rows, other=0).to(tl.float32)
    values = tl.load(levels + code).to(tl.float32) * scale[:, None]
    tl.store(latent + row[:, None] * WIDTH + column[None, :], values, row[:, None] < rows)


def _encode_turbo_latents(latent, width, bits, boundaries, deflate):
    if latent.is_cuda:
        blocks_per_token = latent.size(-1) // width
        scale = latent.new_empty((*latent.shape[:-1], blocks_per_token))
        packed = torch.empty((*scale.shape, width * bits // 8), device=latent.device, dtype=torch.uint8)
        with torch.cuda.device(latent.device):
            _pack_turbo_cuda[(triton.cdiv(scale.numel(), 4),)](
                latent, boundaries, packed, scale, scale.numel(), blocks_per_token, latent.stride(-2),
                width, bits, 4,
            )
    else:
        blocks = latent.unflatten(-1, (-1, width)).float()
        scale = _turbo_scale(blocks)
        codes = torch.bucketize(blocks / scale.unsqueeze(-1), boundaries, out_int32=True)
        packed = _pack(codes, bits)
    if deflate:
        encoded = zlib.compress(packed.cpu().numpy().tobytes(), level=1)
        if len(encoded) < packed.nbytes:
            # A byte tensor gives torch.save the DEFLATE stream as raw storage.
            packed = torch.frombuffer(bytearray(encoded), dtype=torch.uint8)
    return packed, scale


def _decode_turbo_latents(payload, width, bits, levels):
    packed, scale = payload
    if packed.ndim == 1:
        raw = torch.frombuffer(bytearray(zlib.decompress(packed.cpu().numpy())), dtype=torch.uint8)
        packed = raw.view(*scale.shape, width * bits // 8).to(scale.device)
    if scale.is_cuda:
        latent = scale.new_empty((*scale.shape[:-1], scale.size(-1) * width))
        with torch.cuda.device(scale.device):
            _unpack_turbo_cuda[(triton.cdiv(scale.numel(), 4),)](
                packed, scale, levels, latent, scale.numel(), width, bits, 4,
            )
        return latent
    return levels[_unpack(packed, bits)].mul_(scale.unsqueeze(-1)).flatten(-2)


class KVCompressor(JointPCAKVCompressor):
    """KVzap selection and two rates of KVTC/TurboQuant+ on retained spans."""

    profile = (0, 8)  # Value residual rank and exact anchors per KV head.
    observes_hidden_only = True
    _span_width = 8
    _tokens_per_span = 2048
    _asset_version = 3
    _payload_version = 3
    _tier_payload_version = 5
    _tier_recent = 4
    _tier_anchors = 4

    def __init__(self, model, tokenizer, *, assets_path=None, gqa_anchors=True, deflate=False):
        super().__init__(model, tokenizer, assets_path=assets_path)
        self._gqa_anchors = gqa_anchors
        self._deflate = deflate
        self._observed = {}
        self._scorer_parameters = {}
        if self._scorer is not None:
            expected = (self._heads, model.config.hidden_size)
            if len(self._scorer) != model.config.num_hidden_layers or any(
                weight.shape != expected or bias.shape != (self._heads,) for weight, bias in self._scorer
            ):
                raise ValueError("KVzap scorer does not match the Qwen3 layers and head dimensions")

    def _load_projections(self, data):
        super()._load_projections(data)
        self._block_width = data["block_width"]
        self._bit_plans = data.get("bit_plans")
        self._scorer = data.get("kvzap")
        self._tier_plans = data.get("tier_plans")
        if self._tier_plans is not None:
            self._target_ratio = data["target_ratio"]
            self._high_percent = data["high_percent"]
            projections_per_group = self._heads // self._head_group
            self._tier_rates = tuple(
                projections_per_group * sum(self._block_width * bits // 8 + 2
                                            for group in self._tier_plans for component in group
                                            for bits in component[tier] if bits)
                for tier in (0, 1)
            )

    def _component_plan(self, group, component, device, profile):
        bands = self._bit_plans[group][component]
        rank = sum(width for width, _ in bands)
        return self._projection(group, component, device, rank), bands

    @torch.no_grad()
    def observe_prefill(self, layer_idx, hidden_states, queries, keys, values):
        if self._scorer is None:
            return
        hidden = hidden_states[0].half()
        key = layer_idx, hidden.device
        if key not in self._scorer_parameters:
            self._scorer_parameters[key] = tuple(tensor.to(hidden.device) for tensor in self._scorer[layer_idx])
        scores = F.linear(hidden, *self._scorer_parameters[key]).mT.contiguous()
        self._observed.setdefault(layer_idx, []).append(scores)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        try:
            if self._observed and len(self._observed) != len(kv):
                raise ValueError("KVzap observations must cover all cache layers")
            if self._tier_plans is not None:
                return self._compress_tiers(kv, queries)
            return super().compress(kv, queries, info)
        finally:
            self._observed.clear()

    def _observed_scores(self, layer_idx, length, device):
        chunks = self._observed[layer_idx]
        scores = (chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)).to(device)
        if scores.size(-1) != length:
            raise ValueError("KVzap observations must cover the full prompt")
        return scores

    def _kvzap_anchors(self, layer_idx, positions, length, start, stop):
        scores = self._observed_scores(layer_idx, length, positions.device)
        width = self._span_width
        available = (stop - start) // width
        count = min(max(1, length // self._tokens_per_span), available - positions.size(-1))
        if count <= 0:
            return positions
        blocks = scores[..., start:start + available * width].float().unflatten(-1, (-1, width))
        priority = blocks.amax(dim=-1) + 0.25 * blocks.mean(dim=-1)
        # The extra column absorbs existing anchors in the trailing partial span.
        priority = F.pad(priority, (0, 1), value=-torch.inf)
        priority.scatter_(1, (positions - start) // width, -torch.inf)
        selected = priority[..., :available].topk(count, sorted=False).indices
        offsets = torch.arange(width, device=positions.device)
        spans = (start + selected[..., None] * width + offsets).flatten(-2)
        return torch.cat((positions, spans), dim=-1)

    def _attention_anchors(self, peaks, anchors):
        shared_peaks = peaks.amax(dim=1)
        quota = anchors // peaks.size(1)
        if self._gqa_anchors and quota and peaks.size(1) > 1:
            # Each query head gets slots in the exact anchors of its shared KV head.
            reserved = peaks.topk(quota, sorted=False).indices.flatten(1)
            shared_peaks.scatter_(1, reserved, torch.inf)
        return shared_peaks.topk(anchors, sorted=False).indices

    def _attention_metadata(self, keys, query, start, stop, anchors, *, layer_idx=None):
        peaks = _recent_attention_probabilities(keys, query)[..., start:stop].amax(dim=-2)
        positions = self._attention_anchors(peaks, anchors) + start
        if layer_idx is not None and layer_idx in self._observed:
            positions = self._kvzap_anchors(layer_idx, positions, keys.size(-2), start, stop)
        return None, positions

    def _encode_component(self, features, projection, bands, boundaries, residual_rank, weights):
        centered, means = _center_blocks(features)
        scale, basis = projection
        # The signed Hadamard rotations are folded into the fixed PCA basis.
        latent = centered.div_(scale) @ basis
        parts = latent.split([width for width, _ in bands], dim=-1)
        packed = [_encode_turbo_latents(part, self._block_width, bits, boundaries[bits], self._deflate)
                  for part, (_, bits) in zip(parts, bands, strict=True)]
        return _pack_centers(means), packed, None

    def _decode_component(self, payload, projection, bands, levels):
        means, payloads, _ = payload
        coefficients = [_decode_turbo_latents(data, self._block_width, bits, levels[bits])
                        for data, (_, bits) in zip(payloads, bands, strict=True)]
        scale, basis = projection
        return _restore_centers(torch.cat(coefficients, dim=-1) @ basis.mT, scale, means)

    def _tier_projection(self, group, component, tier, device):
        key = "tier", group, component, tier, device
        if key not in self._parameters:
            scale, packed, step = self._groups[group][component]
            plan = self._tier_plans[group][component][tier]
            order = []
            bands = []
            for bits in reversed(_LEVELS):
                blocks = [index for index, assigned in enumerate(plan) if assigned == bits]
                if blocks:
                    order.extend(blocks)
                    bands.append((len(blocks) * self._block_width, bits))
            indices, factors = (tensor.unflatten(-1, (-1, self._block_width))[..., order, :].flatten(-2).to(device)
                                for tensor in (packed, step))
            basis = _unpack_basis(indices, factors).contiguous()
            self._parameters[key] = (scale.to(device).unsqueeze(-2), basis, bands)
        return self._parameters[key]

    def _tier_counts(self, length, start, stop, layers, index_bytes):
        width = self._span_width
        spans = (stop - start) // width
        high = min(spans, length * self._high_percent // (100 * width))
        raw_per_row = layers * self._heads * self._width * 4
        center_bytes = (raw_per_row // 2) * (triton.cdiv(stop - start, _CENTER_BLOCK) + 4)
        exact_bytes = raw_per_row * (start + length - stop + self._tier_anchors)
        exact_bytes += layers * self._heads * self._tier_anchors * index_bytes
        budget = (raw_per_row * length // self._target_ratio) - center_bytes - exact_bytes - 128 * 1024
        indices = len(self._tier_plans) * (self._heads // self._head_group) * index_bytes
        low_cost, high_cost = (width * rate + indices for rate in self._tier_rates)
        low = min(spans - high, (budget - high * high_cost) // low_cost)
        return low, high

    def _tier_selection(self, layers, queries, first, start, stop, counts, device):
        length = layers[0][0].size(-2)
        scores, anchors, protected = [], [], []
        for index, ((keys, _), query) in enumerate(zip(layers, queries, strict=True), first):
            peaks = _recent_attention_probabilities(keys, query)[..., start:stop].amax(dim=-2)
            exact = self._attention_anchors(peaks, self._tier_anchors)
            anchors.append(exact)
            protected.append(exact.to(device).unflatten(0, (-1, self._head_group)).flatten(1) // self._span_width)

            attention = peaks.amax(dim=1).mul_(stop - start).log1p_()
            attention.div_(attention.amax(dim=-1, keepdim=True).clamp_min_(1e-8))
            if index in self._observed:
                observed = self._observed_scores(index, length, keys.device)[..., start:stop]
                rank = observed.argsort(dim=-1).argsort(dim=-1).float().div_(stop - start - 1).pow_(6)
                attention.mul_(0.55).add_(rank, alpha=0.45)
            scores.append(attention.to(device).unflatten(0, (-1, self._head_group)))

        scores = torch.stack(scores)
        utility = scores.amax(dim=(0, 2)).mul_(0.7).add_(scores.mean(dim=(0, 2)), alpha=0.3)
        spans = utility.unflatten(-1, (-1, self._span_width))
        priority = spans.amax(dim=-1).add_(spans.mean(dim=-1), alpha=0.25)
        low_count, high_count = counts
        priority[..., -min(high_count, 128 // self._span_width):] += 2
        high = priority.topk(high_count, sorted=False).indices.sort(dim=-1).values
        priority.scatter_(1, torch.cat(protected, dim=1), torch.inf)
        priority.scatter_(1, high, -torch.inf)
        low = priority.topk(low_count, sorted=False).indices.sort(dim=-1).values
        return (low, high), anchors

    def _span_rows(self, spans):
        offsets = torch.arange(self._span_width, device=spans.device)
        return ((spans.long().unsqueeze(-1) * self._span_width) + offsets).flatten(-2)

    def _encode_tiers(self, features, group, component, rows, boundaries):
        centered, means = _center_blocks(features)
        encoded = []
        for tier, positions in enumerate(rows):
            scale, basis, bands = self._tier_projection(group, component, tier, features.device)
            chosen = centered.gather(1, positions.unsqueeze(-1).expand(-1, -1, centered.size(-1)))
            latent = chosen.div_(scale) @ basis
            parts = latent.split([width for width, _ in bands], dim=-1)
            encoded.append([_encode_turbo_latents(part, self._block_width, bits, boundaries[bits], self._deflate)
                            for part, (_, bits) in zip(parts, bands, strict=True)])
        return _pack_centers(means), encoded

    def _compress_tiers(self, kv, queries):
        length = kv[0][0].size(-2)
        start = self.prefix_tokens
        suffix = self._tier_recent + (length - start - self._tier_recent) % self._span_width
        stop = length - suffix
        index_dtype = torch.int16 if length <= 32768 else torch.int32
        if stop <= start:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]
        counts = self._tier_counts(length, start, stop, len(kv), index_dtype.itemsize)
        # Every exact anchor must fit even when different heads choose distinct spans.
        anchor_spans = min(self._group_size, len(kv)) * self._head_group * self._tier_anchors
        if counts[1] < 1 or counts[0] < anchor_spans:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]
        devices = {kv[first][0].device for first in range(0, len(kv), self._group_size)}
        rotations = self._rotations(devices, start, stop)
        boundaries = {
            device: {bits: (levels[:-1] + levels[1:]).mul_(0.5).float().to(device)
                     for bits, levels in self._levels.items()}
            for device in devices
        }
        groups = []
        for group, first in enumerate(range(0, len(kv), self._group_size)):
            region = slice(first, first + self._group_size)
            layers = kv[region]
            device = layers[0][0].device
            spans, anchors = self._tier_selection(layers, queries[region], first, start, stop, counts, device)
            rows = tuple(self._span_rows(span) for span in spans)
            selected = torch.cat(rows, dim=1).sort(dim=-1).values.repeat_interleave(self._head_group, dim=0)
            exact = []
            for positions, layer in zip(anchors, layers, strict=True):
                compact = torch.searchsorted(selected.to(positions.device), positions.contiguous()) + start
                gather = (positions + start)[None, ..., None].expand(-1, -1, -1, self._width)
                exact.append((compact.to(index_dtype), *(torch.cat((t[..., :start, :], t[..., stop:, :],
                                                                   t.gather(-2, gather)), dim=-2) for t in layer)))
            encoded = tuple(self._encode_tiers(self._join(layers, component, start, stop, device, rotations[device]),
                                               group, component, rows, boundaries[device]) for component in (0, 1))
            groups.append((tuple(span.to(index_dtype) for span in spans), *encoded, exact))
        return self._tier_payload_version, start, stop, suffix, groups

    def _decode_tiers(self, payload, group, component, positions, order, levels):
        means, encoded = payload
        decoded = []
        for tier, packed in enumerate(encoded):
            scale, basis, bands = self._tier_projection(group, component, tier, positions.device)
            coefficients = [_decode_turbo_latents(data, self._block_width, bits, levels[bits])
                            for data, (_, bits) in zip(packed, bands, strict=True)]
            decoded.append((torch.cat(coefficients, dim=-1) @ basis.mT).mul_(scale))
        features = torch.cat(decoded, dim=1)
        del decoded
        indices = order.unsqueeze(-1).expand(-1, -1, features.size(-1))
        result = features.gather(1, indices)
        del features
        means = _unpack_centers(means).squeeze(-2)
        # Expand original block centers in tiles to keep the restore working set small.
        for start in range(0, positions.size(-1), 1024):
            tile = slice(start, start + 1024)
            centers = (positions[:, tile] // _CENTER_BLOCK).unsqueeze(-1).expand_as(indices[:, tile])
            result[:, tile].add_(means.gather(1, centers))
        return result

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] != self._tier_payload_version:
            return super().decompress(compressed)
        _, start, stop, suffix, groups = compressed
        devices = {spans[0].device for spans, _, _, _ in groups}
        rotations = self._rotations(devices, start, stop)
        levels = {device: {bits: table.to(device) for bits, table in self._levels.items()} for device in devices}
        restored = []
        for group, (spans, keys, values, exact) in enumerate(groups):
            positions, order = torch.cat([self._span_rows(span) for span in spans], dim=1).sort(dim=-1)
            device = positions.device
            key = self._decode_tiers(keys, group, 0, positions, order, levels[device])
            value = self._decode_tiers(values, group, 1, positions, order, levels[device])
            cos, sin = (table[positions].unsqueeze(1) for table in rotations[device])
            for key_layer, value_layer, (indices, *saved) in zip(
                self._split(key, len(exact)), self._split(value, len(exact)), exact, strict=True,
            ):
                rotated = _rotate_keys(key_layer[0].unflatten(0, (-1, self._head_group)), cos, sin)
                pair = (rotated.flatten(0, 1).unsqueeze(0), value_layer)
                gather = indices.long()[None, ..., None].expand(-1, -1, -1, self._width)
                restored.append(tuple(_restore_positions(t.to(device=x.device, dtype=torch.bfloat16),
                                                         x, start, start + suffix, gather)
                                      for t, x in zip(pair, saved, strict=True)))
            del key, value, key_layer, value_layer, pair, rotated
        return restored
