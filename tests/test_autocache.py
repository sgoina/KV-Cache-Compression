import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch


PACKAGE = Path(__file__).resolve().parents[1] / "submissions" / "autocache-50-70x" / "compress.py"
SPEC = importlib.util.spec_from_file_location("autocache_test_codec", PACKAGE)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


class AutoCacheTests(unittest.TestCase):
    def test_rans_retains_values_at_chunk_and_band_boundaries(self):
        rng = np.random.default_rng(1425)
        symbols = rng.integers(0, 256, codec.ANS_CHUNK * 19 + 7, dtype=np.uint8)
        symbols[1::3] = 0
        symbols[::5] = 255
        self.assertTrue(np.array_equal(codec.ans_decode(codec.ans_encode(symbols), symbols.size), symbols))

    def test_prediction_inverts_int8_wrap_and_segment_boundaries(self):
        generator = torch.Generator().manual_seed(572)
        symbols = torch.randint(-128, 128, (7, 517), dtype=torch.int8, generator=generator)
        offsets = torch.ones(517, dtype=torch.uint8)
        offsets[::codec.SEGMENT] = 0
        offsets[35], offsets[287] = 32, 24
        padded = torch.nn.functional.pad(symbols, (0, 1))
        residual = symbols - padded.index_select(-1, codec._parent_indices(offsets))
        for sparse in (False, True):
            stream = codec._bytes(codec._symbol_stream(residual, sparse))
            decoded = codec._read_symbols(stream, sparse, symbols.shape, symbols.device)
            self.assertTrue(torch.equal(codec._unpredict(decoded, offsets), symbols))

    def test_serialized_cache_restores_norms_rope_and_all_original_positions(self):
        generator = torch.Generator().manual_seed(661)
        heads, width, layers, length, rank = 2, 8, 4, 2051, 24
        config = SimpleNamespace(num_key_value_heads=heads, head_dim=width, num_hidden_layers=layers, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        latent = torch.randn(length, rank, generator=generator)
        frequencies = config.rope_theta ** (-torch.arange(0, width, 2).float() / width)
        cosine, sine = codec.rotary(torch.arange(length), frequencies)
        features = (latent @ torch.randn(rank, layers * 2 * heads * width, generator=generator))
        rows = features.reshape(length, layers, 2, heads, width).permute(1, 2, 3, 0, 4)
        ranges = torch.linspace(0.30, 2.5, length)[None, :, None]
        source = [(codec.rotate(k * ranges, cosine, sine).unsqueeze(0).bfloat16(),
                   v.unsqueeze(0).bfloat16()) for k, v in rows]
        importance = torch.ones(layers, 2, heads)
        positions = torch.arange(codec.SINKS, length)
        samples = codec.cache_rows(source, positions, frequencies)
        samples[:, :, 0].div_(codec.key_norms(samples))
        covariates, _, _ = codec.standardize(samples, importance)
        _, _, basis = torch.linalg.svd(covariates.float(), full_matrices=False)
        asset = {"version": codec.ASSET_VERSION, "layers": layers, "width": width, "heads": heads,
                 "group_size": layers, "sensitivity": importance, "groups": [codec.pack_basis(basis[:rank])]}
        with TemporaryDirectory() as work:
            class LocalCodec(codec.KVCompressor):
                asset_path = Path(work) / "assets.pt"
                target_ratio = 4
                key_norm_power = 1.0

            torch.save(asset, LocalCodec.asset_path)
            payload = LocalCodec(model, None).compress(source, [], {})
            buffer = io.BytesIO()
            torch.save(payload, buffer)
            buffer.seek(0)
            result = LocalCodec(model, None).decompress(torch.load(buffer, weights_only=True))

        self.assertEqual(len(result), layers)
        for baseline, restored in zip(source, result, strict=True):
            for kind, (expected, actual) in enumerate(zip(baseline, restored, strict=True)):
                self.assertEqual(actual.shape, (1, heads, length, width))
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual[..., :codec.SINKS, :], expected[..., :codec.SINKS, :]))
                self.assertTrue(actual.isfinite().all())
                error = (expected.float() - actual.float()).square().mean()
                moved = expected.roll(1, dims=-2)
                error_wrong_position = (moved.float() - actual.float()).square().mean()
                self.assertLess(error.item(), error_wrong_position.item() * 0.40)
                if kind == 0:
                    expected_norm = expected.float().norm(dim=-1).clamp_min_(1e-4)
                    norm_error = (actual.float().norm(dim=-1).div_(expected_norm) - 1).abs().mean()
                    self.assertLess(norm_error.item(), 0.03)
