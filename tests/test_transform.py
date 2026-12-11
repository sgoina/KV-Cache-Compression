import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from compress import TransformKVCompressor, _pack_coefficients, _unpack_coefficients


class TransformCodecTests(unittest.TestCase):
    def test_constant_and_partial_coefficient_groups(self):
        generator = torch.Generator().manual_seed(1729)
        coefficients = torch.randn(1, 2, 131, 16, generator=generator).half()
        coefficients[..., 0] = 0.5
        payload = _pack_coefficients(coefficients, 4)
        restored = _unpack_coefficients(payload, 4)
        self.assertEqual(restored.shape, coefficients.shape)
        self.assertLess((restored.float() - coefficients).square().mean().sqrt().item(), 0.13)

    def test_all_positions_survive_serialization(self):
        config = SimpleNamespace(head_dim=8, num_hidden_layers=2, num_key_value_heads=2, rope_theta=1_000_000)
        model = SimpleNamespace(config=config)
        scale = torch.ones(2, 16, dtype=torch.float16)
        identity = torch.eye(16, dtype=torch.float16).expand(2, -1, -1).contiguous()
        component = scale, identity
        assets = dict(version=1, group_size=2, head_dim=8, num_layers=2, num_heads=2,
                      groups=[(component, component)])
        generator = torch.Generator().manual_seed(1729)
        cache = [
            tuple(torch.randn(1, 2, 173, 8, generator=generator, dtype=torch.bfloat16) for _ in range(2))
            for _ in range(2)
        ]
        with tempfile.TemporaryDirectory() as directory:
            asset_path = Path(directory) / "assets.pt"
            torch.save(assets, asset_path)
            with patch.object(TransformKVCompressor, "assets_path", asset_path):
                encoder = TransformKVCompressor(model, None)
                encoder.profile = (16, 16, 4, 4)
                stream = io.BytesIO()
                torch.save(encoder.compress(cache, [], {}), stream)
                stream.seek(0)
                decoder = TransformKVCompressor(model, None)
                restored = decoder.decompress(torch.load(stream, weights_only=True))
        self.assertEqual(len(restored), len(cache))
        for layer, expected_layer in zip(restored, cache, strict=True):
            for tensor, expected in zip(layer, expected_layer, strict=True):
                self.assertEqual(tensor.shape, expected.shape)
                self.assertEqual(tensor.dtype, torch.bfloat16)
                torch.testing.assert_close(tensor[..., :4, :], expected[..., :4, :])
                torch.testing.assert_close(tensor[..., -32:, :], expected[..., -32:, :])
                relative_error = (tensor.float() - expected).norm() / expected.float().norm()
                self.assertLess(relative_error.item(), 0.2)


if __name__ == "__main__":
    unittest.main()
