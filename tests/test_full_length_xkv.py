import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class FullLengthXKVTests(unittest.TestCase):
    def test_serialized_factors_restore_every_position_with_a_fresh_decoder(self):
        path = Path(__file__).resolve().parents[1] / "submissions/full-length-xkv-70x/compress.py"
        spec = importlib.util.spec_from_file_location("full_length_xkv", path)
        codec = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(codec)
        length, heads, width, layers = 1029, 2, 8, 4
        config = SimpleNamespace(head_dim=width, num_key_value_heads=heads, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        rng = torch.Generator().manual_seed(71)
        tokens = torch.arange(length).remainder(41).view(1, -1)
        factors = torch.randn(length, 16, generator=rng) * 0.25
        angles = torch.arange(length).float()[:, None] * config.rope_theta ** (
            -torch.arange(0, width, 2).float() / width
        )
        cache = []
        for _ in range(layers):
            keys, values = [
                (factors @ torch.randn(16, heads * width, generator=rng)).view(length, heads, width).transpose(0, 1)
                for _ in range(2)
            ]
            keys = codec._rotate(keys, angles.cos(), angles.sin())
            cache.append((keys.unsqueeze(0).bfloat16(), values.unsqueeze(0).bfloat16()))
        original = [(key.clone(), value.clone()) for key, value in cache]
        encoder = codec.KVCompressor(model, None)
        encoder.target_ratio = 6
        payload = encoder.compress(cache, [], {"input_ids": tokens, "context_length": length})
        self.assertEqual(payload[1], length)
        serialized = io.BytesIO()
        torch.save(payload, serialized)
        serialized.seek(0)
        decoder = codec.KVCompressor(model, None)
        restored = decoder.decompress(torch.load(serialized, weights_only=True))
        for pair, unchanged, rebuilt in zip(cache, original, restored, strict=True):
            for raw, source, actual in zip(pair, unchanged, rebuilt, strict=True):
                self.assertTrue(torch.equal(raw, source))
                self.assertEqual(actual.shape, (1, heads, length, width))
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual[..., :4, :], source[..., :4, :]))
                self.assertTrue(torch.isfinite(actual).all().item())
                rms = (actual.float() - source.float()).square().mean().sqrt()
                self.assertLess(rms.item(), 0.25)
