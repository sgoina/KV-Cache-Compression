from pathlib import Path

import torch
import torch.nn.functional as F


# Positive Lloyd–Max reconstruction levels for a standard normal distribution.
_LEVELS = {
    2: (0.4528, 1.5104),
    3: (0.2451, 0.7560, 1.3440, 2.1519),
    4: (0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326),
}
_KEY_GROUP = 128
_COEFFICIENT_GROUP = 128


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


class KVCompressor:
    """Store all positions in calibrated low-rank bases shared across adjacent layers."""

    assets_path = Path(__file__).with_name("assets.pt")
    profile = (248, 144, 4, 3)  # Key rank, Value rank, Key bits, Value bits.
    prefix_tokens = 4
    recent_tokens = 32
    query_window = 1

    def __init__(self, model, tokenizer):
        config = model.config
        data = torch.load(self.assets_path, map_location="cpu", weights_only=True)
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
