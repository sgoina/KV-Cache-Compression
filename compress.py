import torch
import torch.nn.functional as F


# Positive Lloyd–Max reconstruction levels for a standard normal distribution.
_LEVELS = {
    2: (0.4528, 1.5104),
    3: (0.2451, 0.7560, 1.3440, 2.1519),
    4: (0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326),
}
_KEY_GROUP = 128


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


class KVCompressor:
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
