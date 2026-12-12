import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from calibrate_kvtc import choose_bits
from compress import KVCompressor, _LEVELS, _decode_turbo_latents, _encode_turbo_latents, _pack_basis


class KVTCCodecTests(unittest.TestCase):
    def test_rate_distortion_dp_counts_the_scale_and_can_drop_a_block(self):
        errors = [(12, 6, 3, 1, 0.4), (8, 2, 1.5, 0.9, 0.25), (1, 0.9, 0.8, 0.7, 0.6)]
        self.assertEqual(choose_bits(errors, 32, 24, 3), (4, 1, 0))
        self.assertEqual(choose_bits(errors, 32, 23, 3), (3, 1, 0))

    def test_deflate_decodes_to_the_same_centroids(self):
        data = torch.zeros(1, 30, 256, dtype=torch.float16)
        levels = torch.arange(-7, 8, 2, dtype=torch.float16)
        boundaries = (levels[:-1] + levels[1:]).float() / 2
        compressed = _encode_turbo_latents(data, 128, 3, boundaries, True)
        plain = _encode_turbo_latents(data, 128, 3, boundaries, False)
        self.assertEqual(compressed[0].ndim, 1)
        self.assertLess(compressed[0].nbytes, plain[0].nbytes)
        torch.testing.assert_close(_decode_turbo_latents(compressed, 128, 3, levels),
                                   _decode_turbo_latents(plain, 128, 3, levels), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for the fused codec")
    def test_cuda_packing_matches_cpu_for_strided_latent_bands(self):
        generator = torch.Generator().manual_seed(319)
        host = torch.randn(2, 7, 384, generator=generator).half()
        device = host.cuda()
        for bits, positive in _LEVELS.items():
            levels = torch.tensor(tuple(-value for value in reversed(positive)) + positive, dtype=torch.float16)
            boundaries = (levels[:-1] + levels[1:]).float() / 2
            with self.subTest(bits=bits):
                cpu = _encode_turbo_latents(host[..., 64:320], 128, bits, boundaries, False)
                gpu = _encode_turbo_latents(device[..., 64:320], 128, bits, boundaries.cuda(), False)
                for expected, actual in zip(cpu, gpu, strict=True):
                    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                torch.testing.assert_close(_decode_turbo_latents(gpu, 128, bits, levels.cuda()).cpu(),
                                           _decode_turbo_latents(cpu, 128, bits, levels), rtol=0, atol=0)

    def test_shared_kv_head_reserves_positions_for_its_queries(self):
        keys = torch.zeros(1, 1, 48, 8)
        keys[0, 0, 4:8, 0] = 10
        for index in range(1, 4):
            keys[0, 0, 7 + index, index] = 1
        queries = torch.eye(8)[:4].view(1, 4, 1, 8) * (8 ** 0.5)
        settings = KVCompressor.__new__(KVCompressor)
        settings._gqa_anchors = True
        _, positions = settings._attention_metadata(keys, queries, 4, 16, 4)
        self.assertTrue({8, 9, 10} <= set(positions[0].tolist()))
        settings._gqa_anchors = False
        _, pooled = settings._attention_metadata(keys, queries, 4, 16, 4)
        self.assertEqual(set(pooled[0].tolist()), {4, 5, 6, 7})

    def test_fresh_decoder_restores_every_position_and_exact_tokens(self):
        config = SimpleNamespace(head_dim=16, num_hidden_layers=2, num_key_value_heads=2, hidden_size=4, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        projection = (torch.ones(1, 64).half(), *_pack_basis(torch.eye(64).unsqueeze(0)))
        bands = (((32, 4), (32, 2)), ((64, 3),))
        weight = torch.eye(2, config.hidden_size).half()
        scorer = [(weight, torch.zeros(2).half()) for _ in range(config.num_hidden_layers)]
        assets = dict(version=3, layer_group=2, head_group=2, head_dim=16, num_layers=2, num_heads=2,
                      block_width=32, groups=[(projection, projection)], bit_plans=[bands], kvzap=scorer)
        generator = torch.Generator().manual_seed(425)
        kv = [tuple(torch.randn(1, 2, 309, 16, generator=generator).bfloat16() for _ in range(2)) for _ in range(2)]
        queries = [torch.randn(1, 8, 16, 16, generator=generator).bfloat16() for _ in kv]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.pt"
            torch.save(assets, path)
            encoder = KVCompressor(model, None, assets_path=path, deflate=True)
            plain = encoder.compress(kv, queries, {})
            spans = []
            for layer, (positions, *_) in enumerate(plain[-1][0][-1]):
                blocks = set(((positions - 4) // 8).flatten().tolist())
                start = 4 + 8 * next(block for block in range(30) if block not in blocks)
                spans.append(set(range(start, start + 8)))
                hidden = torch.zeros((1, 309, config.hidden_size), dtype=torch.bfloat16)
                hidden[:, start:start + 8] = 15
                encoder.observe_prefill(layer, hidden[:, :140], None, None, None)
                encoder.observe_prefill(layer, hidden[:, 140:], None, None, None)
            stream = io.BytesIO()
            torch.save(encoder.compress(kv, queries, {}), stream)
            self.assertFalse(encoder._observed)
            stream.seek(0)
            saved = torch.load(stream, weights_only=True)
            restored = KVCompressor(model, None, assets_path=path).decompress(saved)
        self.assertEqual(len(restored), len(kv))
        for layer, (original, actual, (positions, *_)) in enumerate(zip(kv, restored, saved[-1][0][-1], strict=True)):
            for anchors, baseline in zip(positions, plain[-1][0][-1][layer][0], strict=True):
                self.assertEqual(set(anchors.tolist()), spans[layer] | set(baseline.tolist()))
            index = positions.long()[None, ..., None].expand(-1, -1, -1, config.head_dim)
            for expected, tensor in zip(original, actual, strict=True):
                self.assertEqual(tensor.shape, expected.shape)
                self.assertEqual(tensor.dtype, torch.bfloat16)
                self.assertTrue(torch.isfinite(tensor).all())
                for span in (slice(0, 4), slice(-32, None)):
                    self.assertTrue(torch.equal(tensor[..., span, :], expected[..., span, :]))
                self.assertTrue(torch.equal(tensor.gather(-2, index), expected.gather(-2, index)))

    def test_tiers_prune_slots_and_keep_exact_gqa_anchors(self):
        length = 4096
        config = SimpleNamespace(head_dim=8, num_hidden_layers=2, num_key_value_heads=2, hidden_size=4, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        projection = (torch.ones(1, 32).half(), *_pack_basis(torch.eye(32).unsqueeze(0)))
        plans = ((3, 2, 0, 0), (4, 3, 2, 0))
        scorer = [(torch.eye(2, 4).half(), torch.zeros(2).half()) for _ in range(2)]
        assets = dict(version=3, layer_group=2, head_group=2, head_dim=8, num_layers=2, num_heads=2,
                      block_width=8, groups=[(projection, projection)], tier_plans=[(plans, plans)],
                      target_ratio=3, high_percent=10, kvzap=scorer)
        rng = torch.Generator().manual_seed(151)
        original = [tuple(torch.randn(1, 2, length, 8, generator=rng).bfloat16() for _ in range(2)) for _ in range(2)]
        queries = [torch.randn(1, 8, 4, 8, generator=rng).bfloat16() for _ in original]
        hidden = torch.randn(1, length, 4, generator=rng).bfloat16()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.pt"
            torch.save(assets, path)
            encoder = KVCompressor(model, None, assets_path=path)
            for layer in range(2):
                encoder.observe_prefill(layer, hidden, None, None, None)
            stream = io.BytesIO()
            torch.save(encoder.compress(original, queries, {}), stream)
            stream.seek(0)
            payload = torch.load(stream, weights_only=True)
            restored = KVCompressor(model, None, assets_path=path).decompress(payload)

        version, start, _, suffix, groups = payload
        self.assertEqual(version, 5)
        spans, _, _, exact = groups[0]
        rows = torch.cat([encoder._span_rows(span) for span in spans], dim=-1).sort().values
        self.assertGreater(rows.size(-1), 0)
        self.assertTrue((rows.diff() > 0).all())
        self.assertLess(start + rows.size(-1) + suffix, length)
        for original_layer, restored_layer, (indices, *_) in zip(original, restored, exact, strict=True):
            self.assertEqual(indices.shape, (2, 4))
            source = (rows.expand(2, -1).gather(-1, indices.long() - start) + start)[None, ..., None]
            compact = indices.long()[None, ..., None]
            for expected, actual in zip(original_layer, restored_layer, strict=True):
                self.assertEqual(actual.shape, (1, 2, start + rows.size(-1) + suffix, 8))
                self.assertTrue(torch.isfinite(actual).all())
                torch.testing.assert_close(actual.gather(-2, compact.expand(-1, -1, -1, 8)),
                                           expected.gather(-2, source.expand(-1, -1, -1, 8)), rtol=0, atol=0)
                torch.testing.assert_close(actual[..., :start, :], expected[..., :start, :], rtol=0, atol=0)
                torch.testing.assert_close(actual[..., -suffix:, :], expected[..., -suffix:, :], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
