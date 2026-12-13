"""Document-only KVTC with fixed PCA, uniform quantization and DEFLATE."""

from pathlib import Path
import zlib

import torch
import torch.nn.functional as F


_CENTER_BLOCK = 256
_PAYLOAD_VERSION = 1


def _rotate(keys, cos, sin):
    left, right = keys.float().chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def _deflate(codes):
    return zlib.compress(codes.contiguous().cpu().numpy(), level=1)


def _inflate(stream, shape, device):
    data = bytearray(zlib.decompress(stream.cpu().numpy()))
    return torch.frombuffer(data, dtype=torch.int8).reshape(shape).to(device)


def _byte_tensor(stream):
    return torch.frombuffer(bytearray(stream), dtype=torch.uint8)


def _center(features):
    length = features.size(-2)
    blocks = F.pad(features, (0, 0, 0, -length % _CENTER_BLOCK)).unflatten(-2, (-1, _CENTER_BLOCK))
    means = blocks.mean(dim=-2, keepdim=True, dtype=torch.float32)
    if length % _CENTER_BLOCK:
        means[..., -1:, :, :].mul_(_CENTER_BLOCK / (length % _CENTER_BLOCK))
    means = means.squeeze(-2)
    origin = means.mean(dim=-2, keepdim=True).half()
    shifted = means.sub_(origin)
    step = shifted.abs().amax(dim=-2, keepdim=True).div_(127).clamp_min_(torch.finfo(torch.float16).tiny).half()
    codes = shifted.div_(step).round_().clamp_(-127, 127).to(torch.int8)
    # Project around the same reconstructed center that the decoder will use.
    center = codes.half().mul_(step).add_(origin).unsqueeze(-2)
    centered = blocks.sub_(center).flatten(-3, -2)[..., :length, :]
    return centered, (origin, step, _byte_tensor(_deflate(codes.transpose(-1, -2))))


def _quantized_stream(latent, step):
    codes = latent.float().mul_(1 / step).round_().clamp_(-127, 127).to(torch.int8)
    return _deflate(codes)


def _fit_stream(latent, byte_budget):
    # Work in channel-major order so zeros and repeated symbols stay adjacent across positions.
    channels = latent.transpose(-1, -2).contiguous()
    length = channels.size(-1)
    count = min(8, max(1, length // 96))
    stride = length // count
    sample = channels[..., :count * stride].unflatten(-1, (count, stride))[..., :96].flatten(-2)
    sample_budget = max(1, byte_budget * sample.size(-1) // length)
    low, high = -13.0, 8.0
    for _ in range(8):
        middle = (low + high) / 2
        if len(_quantized_stream(sample, 2 ** middle)) <= sample_budget:
            high = middle
        else:
            low = middle

    # Sample ratios can differ from full-stream ratios on passages with repeated phrases.
    step = 2 ** high
    smallest_fit = None
    lower_step = 0.0
    upper_step = None
    for _ in range(5):
        stream = _quantized_stream(channels, step)
        ratio = len(stream) / max(1, byte_budget)
        if ratio <= 1:
            smallest_fit = stream, step
            if ratio >= 0.94:
                break
            upper_step = step
            step = (lower_step * step) ** 0.5 if lower_step else step * max(0.5, ratio ** 0.8)
        else:
            lower_step = step
            step = ((upper_step * step) ** 0.5 if upper_step is not None
                    else step * max(1.06, ratio ** 1.25))
    if smallest_fit is None:
        # A zero-filled stream is the minimum rate of this representation.
        step = 2 * channels.abs().amax().item() + 1
        smallest_fit = _quantized_stream(channels, step), step
    stream, step = smallest_fit
    return step, _byte_tensor(stream)


class KVCompressor:
    """Preserve all positions using a calibrated basis for adjacent layers and KV heads."""

    assets_path = Path(__file__).with_name("assets.pt")
    target_ratio = 70
    prefix_tokens = 4
    key_budget_fraction = 0.43

    def __init__(self, model, tokenizer):
        config = model.config
        asset = torch.load(self.assets_path, map_location="cpu", weights_only=True)
        self._width = config.head_dim
        self._heads = config.num_key_value_heads
        self._layers = config.num_hidden_layers
        if (asset["version"], asset["head_dim"], asset["num_heads"], asset["num_layers"]) != (
                2, self._width, self._heads, self._layers):
            raise ValueError("assets.pt is incompatible with the model's cache dimensions")
        self._layer_group = asset["layer_group"]
        self._head_group = asset["head_group"]
        self._groups = asset["groups"]
        self._projections = {}
        self._inv_freq = config.rope_theta ** (-torch.arange(0, self._width, 2, dtype=torch.float32) / self._width)

    def _projection(self, group, component, device):
        index = group, component, device
        if index not in self._projections:
            scale, indices, step = self._groups[group][component]
            basis = indices.to(device=device, dtype=torch.float16).mul_(step.to(device))
            self._projections[index] = scale.to(device).unsqueeze(-2), basis
        return self._projections[index]

    def _rotations(self, devices, start, stop):
        tables = {}
        for device in devices:
            positions = torch.arange(start, stop, dtype=torch.float32, device=device)
            angles = positions[:, None] * self._inv_freq.to(device)
            tables[device] = angles.cos(), angles.sin()
        return tables

    def _join(self, layers, component, start, stop, device, rotation):
        shape = self._heads // self._head_group, stop - start, len(layers), self._head_group, self._width
        features = torch.empty(shape, dtype=torch.float16, device=device)
        for index, layer in enumerate(layers):
            tensor = layer[component][0, :, start:stop, :].to(device)
            if component == 0:
                cos, sin = rotation
                tensor = _rotate(tensor, cos, -sin)
            features[:, :, index].copy_(tensor.unflatten(0, (-1, self._head_group)).transpose(1, 2))
        return features.flatten(-3)

    def _split(self, features, layer_count):
        shape = layer_count, self._head_group, self._width
        for layer in features.unflatten(-1, shape).unbind(dim=-3):
            yield layer.transpose(1, 2).flatten(0, 1).unsqueeze(0)

    @torch.no_grad()
    def compress(self, kv, queries, info):
        length = kv[0][0].size(-2)
        start = self.prefix_tokens
        if length <= start:
            return 0, [(keys.clone(), values.clone()) for keys, values in kv]
        groups = []
        devices = {kv[index][0].device for index in range(0, len(kv), self._layer_group)}
        rotations = self._rotations(devices, start, length)
        for group, first in enumerate(range(0, len(kv), self._layer_group)):
            layers = kv[first:first + self._layer_group]
            device = layers[0][0].device
            # Clone each prefix so serialization stores only the retained sink bytes.
            sinks = [tuple(tensor[..., :start, :].clone() for tensor in layer) for layer in layers]
            raw_bytes = sum(tensor.nbytes for layer in layers for tensor in layer)
            budget = raw_bytes // self.target_ratio - sum(tensor.nbytes for sink in sinks for tensor in sink)
            budget -= 8192  # Space for torch.save tensor headers and per-group metadata.
            latents, centers = [], []
            for component in range(2):
                features = self._join(layers, component, start, length, device, rotations[device])
                centered, center = _center(features)
                del features
                scale, basis = self._projection(group, component, device)
                latents.append(centered.div_(scale) @ basis)
                centers.append(center)
                budget -= sum(tensor.nbytes for tensor in center)
                del centered
            key_budget = int(budget * self.key_budget_fraction)
            keys = _fit_stream(latents[0], key_budget)
            values = _fit_stream(latents[1], budget - key_budget)
            groups.append((sinks, centers, (keys, values)))
            del latents
        return _PAYLOAD_VERSION, length, groups

    def _decode_component(self, group, component, length, center, coefficients):
        origin, step, stream = center
        device = origin.device
        scale, basis = self._projection(group, component, device)
        heads, width, rank = basis.shape
        blocks = (length + _CENTER_BLOCK - 1) // _CENTER_BLOCK
        codes = _inflate(stream, (heads, width, blocks), device)
        means = codes.transpose(-1, -2).half().mul_(step).add_(origin).unsqueeze(-2)
        step, stream = coefficients
        codes = _inflate(stream, (heads, rank, length), device)
        latent = codes.transpose(-1, -2).contiguous().half().mul_(step)
        projected = (latent @ basis.mT).mul_(scale)
        centered = F.pad(projected, (0, 0, 0, -length % _CENTER_BLOCK)).unflatten(-2, (-1, _CENTER_BLOCK))
        return centered.add_(means).flatten(-3, -2)[..., :length, :]

    @torch.no_grad()
    def decompress(self, compressed):
        if compressed[0] == 0:
            return compressed[1]
        version, length, groups = compressed
        if version != _PAYLOAD_VERSION:
            raise ValueError(f"Unsupported KVTC payload version {version}")
        start = self.prefix_tokens
        rotations = self._rotations({sinks[0][0].device for sinks, _, _ in groups}, start, length)
        restored = []
        for group, (sinks, centers, coefficients) in enumerate(groups):
            keys, values = (self._decode_component(group, component, length - start, center, stream)
                            for component, (center, stream) in enumerate(zip(centers, coefficients, strict=True)))
            cos, sin = rotations[sinks[0][0].device]
            key_layers = self._split(keys, len(sinks))
            value_layers = self._split(values, len(sinks))
            for (sink_key, sink_value), key, value in zip(sinks, key_layers, value_layers, strict=True):
                restored.append((
                    torch.cat((sink_key, _rotate(key, cos, sin).to(sink_key)), dim=-2),
                    torch.cat((sink_value, value.to(sink_value)), dim=-2),
                ))
        return restored
