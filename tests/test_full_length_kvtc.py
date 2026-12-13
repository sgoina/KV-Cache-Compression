import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch


class FullLengthKVTCTests(unittest.TestCase):
    def test_fresh_decoder_restores_sinks_and_absolute_rope_positions(self):
        source = Path(__file__).resolve().parents[1] / "submissions/full-length-70x/compress.py"
        spec = importlib.util.spec_from_file_location("full_length_kvtc", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        width, heads, layers, length = 8, 2, 2, 269
        features = width * heads * layers
        config = SimpleNamespace(head_dim=width, num_key_value_heads=heads, num_hidden_layers=layers, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        basis = (torch.ones(1, features).half(), (127 * torch.eye(features)).unsqueeze(0).char(),
                 torch.full((1, 1, features), 1 / 127, dtype=torch.float16))
        asset = dict(version=2, head_dim=width, num_heads=heads, num_layers=layers, layer_group=layers,
                     head_group=heads, groups=[(basis, basis)])

        positions = torch.arange(length, dtype=torch.float32)
        phases = positions[:, None] * config.rope_theta ** (-torch.arange(0, width, 2).float() / width)
        angles = torch.cat((phases, phases), dim=-1)
        rotated = torch.cat((torch.zeros_like(phases), torch.ones_like(phases)), dim=-1)
        unrotated = torch.cat((torch.ones_like(phases), torch.zeros_like(phases)), dim=-1)
        keys = (unrotated * angles.cos() + rotated * angles.sin()).expand(1, heads, -1, -1)
        values = torch.ones(1, heads, length, width)
        values[..., 260:, :] *= 3
        kv = [((keys * (index + 1)).bfloat16(), (values * (index + 1)).bfloat16()) for index in range(layers)]

        with tempfile.TemporaryDirectory() as directory:
            module.KVCompressor.assets_path = Path(directory) / "assets.pt"
            torch.save(asset, module.KVCompressor.assets_path)
            encoder = module.KVCompressor(model, None)
            serialized = io.BytesIO()
            torch.save(encoder.compress(kv, [], {"context_length": length}), serialized)
            serialized.seek(0)
            decoder = module.KVCompressor(model, None)
            restored = decoder.decompress(torch.load(serialized, weights_only=True))

        for source_layer, restored_layer in zip(kv, restored, strict=True):
            for original, actual in zip(source_layer, restored_layer, strict=True):
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertEqual(actual.shape, original.shape)
                self.assertTrue(torch.equal(actual[..., :4, :], original[..., :4, :]))
                torch.testing.assert_close(actual, original, atol=0.016, rtol=0.005)
