import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


_SOURCE = Path(__file__).resolve().parents[1] / "submissions/full-length-dckv-70x/compress.py"
_SPEC = importlib.util.spec_from_file_location("full_length_dckv", _SOURCE)
codec = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(codec)


class FullLengthDCKVTests(unittest.TestCase):
    def test_serialized_predictions_restore_original_rope_positions(self):
        heads, width, length, layers = 2, 8, 4097, 4
        config = SimpleNamespace(head_dim=width, num_key_value_heads=heads, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        generator = torch.Generator().manual_seed(108)
        token_ids = torch.arange(length).remainder(51)
        latent = torch.randn((51, 7), generator=generator)[token_ids] * 0.2
        latent += torch.randn(latent.shape, generator=generator) * 0.01
        angles = torch.arange(length).float()[:, None] * config.rope_theta ** (
            -torch.arange(0, width, 2).float() / width
        )
        cache = []
        for _layer in range(layers):
            keys, values = [
                (latent @ torch.randn((7, heads * width), generator=generator))
                .reshape(length, heads, width).transpose(0, 1)
                for _kind in range(2)
            ]
            keys = codec._rotate(keys, angles.cos(), angles.sin())
            cache.append((keys.unsqueeze(0).bfloat16(), values.unsqueeze(0).bfloat16()))
        encoder = codec.KVCompressor(model, None)
        encoder.target_ratio = 4
        payload = encoder.compress(cache, [], {"input_ids": token_ids.unsqueeze(0)})
        self.assertEqual(payload[1], length)
        self.assertIsNotNone(payload[2][2])
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        buffer.seek(0)
        restored = codec.KVCompressor(model, None).decompress(torch.load(buffer, weights_only=True))
        for source_layer, restored_layer in zip(cache, restored, strict=True):
            for kind, (original, actual) in enumerate(zip(source_layer, restored_layer, strict=True)):
                self.assertEqual(actual.shape, (1, heads, length, width))
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual[..., :4, :], original[..., :4, :]))
                self.assertTrue(torch.isfinite(actual).all())
                source = original[..., 4:, :].float()
                reconstructed = actual[..., 4:, :].float()
                error = (reconstructed - source).square().mean()
                scrambled_error = (reconstructed - source.roll(1, dims=-2)).square().mean()
                self.assertLess(error.item(), 0.25 * scrambled_error.item())
                if kind == 0:
                    shifted = codec._rotate(source[0], angles[1].cos(), angles[1].sin())
                    shifted_error = (reconstructed[0] - shifted).square().mean()
                    self.assertLess(error.item(), 0.5 * shifted_error.item())
