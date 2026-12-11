import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from benchmark import cache_from_pairs
from compress import JointPCAKVCompressor, _bit_bands, _center_blocks, _pack_basis, _pack_centers, _unpack_centers


class SVDCodecTests(unittest.TestCase):
    def test_generation_cache_uses_restored_tensor_storage(self):
        config = SimpleNamespace(num_hidden_layers=1)
        config.get_text_config = lambda **_: config
        keys = torch.ones(1, 2, 13, 8)
        values = 2 * keys
        cache = cache_from_pairs(config, [(keys, values)])
        self.assertEqual(cache.get_seq_length(), 13)
        self.assertIs(cache.layers[0].keys, keys)
        self.assertIs(cache.layers[0].values, values)

    def test_bit_allocation_preserves_rank_and_budget(self):
        self.assertEqual(_bit_bands(576, 2, True), ((144, 3), (288, 2), (144, 1)))
        for rank in (24, 72, 576, 832):
            for bits in (2, 3, 4):
                bands = _bit_bands(rank, bits, True)
                self.assertEqual(sum(width for width, _ in bands), rank)
                self.assertEqual(sum(width * width_bits for width, width_bits in bands), rank * bits)

    def test_block_centers_preserve_constant_and_partial_blocks(self):
        original = torch.empty((1, 519, 8), dtype=torch.float16)
        original[:, :256] = 32
        original[:, 256:512] = 34
        original[:, 512:] = 27
        centered, means = _center_blocks(original)
        torch.testing.assert_close(centered, torch.zeros_like(centered), rtol=0, atol=0)
        recovered = _unpack_centers(_pack_centers(means))
        torch.testing.assert_close(recovered, means, rtol=0, atol=0.04)

    def test_all_positions_and_exact_anchors_with_residual_svd(self):
        config = SimpleNamespace(head_dim=16, num_hidden_layers=2, num_key_value_heads=2, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        width = config.head_dim * config.num_hidden_layers * config.num_key_value_heads
        component = (torch.ones(1, width).half(), *_pack_basis(torch.eye(width).unsqueeze(0)))
        assets = dict(version=2, layer_group=2, head_group=2, head_dim=16, num_layers=2, num_heads=2,
                      groups=[(component, component)])
        generator = torch.Generator().manual_seed(1923)
        kv = [tuple(torch.randn(1, 2, 311, 16, generator=generator).bfloat16() for _ in range(2)) for _ in range(2)]
        queries = [torch.randn(1, 4, 16, 16, generator=generator).bfloat16() for _ in kv]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.pt"
            torch.save(assets, path)
            encoder = JointPCAKVCompressor(model, None, assets_path=path)
            encoder.profile = (32, 32, 2, 3, 1, 8, 4)
            stream = io.BytesIO()
            torch.save(encoder.compress(kv, queries, {}), stream)
            stream.seek(0)
            saved = torch.load(stream, weights_only=True)
            decoder = JointPCAKVCompressor(model, None, assets_path=path)
            restored = decoder.decompress(saved)
        self.assertEqual(len(restored), len(kv))
        for expected, actual, anchors in zip(kv, restored, saved[-1][0][-1], strict=True):
            positions, *_ = anchors
            index = positions.long()[None, ..., None].expand(-1, -1, -1, config.head_dim)
            for tensor, original in zip(actual, expected, strict=True):
                self.assertEqual(tensor.shape, original.shape)
                self.assertEqual(tensor.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(tensor).all())
                torch.testing.assert_close(tensor[..., :4, :], original[..., :4, :], rtol=0, atol=0)
                torch.testing.assert_close(tensor[..., -32:, :], original[..., -32:, :], rtol=0, atol=0)
                torch.testing.assert_close(tensor.gather(-2, index), original.gather(-2, index), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
