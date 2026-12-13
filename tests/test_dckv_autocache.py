import importlib.util
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch


SOURCE = Path(__file__).resolve().parents[1] / "submissions" / "dckv-autocache-100x" / "compress.py"
SPEC = importlib.util.spec_from_file_location("dckv_autocache", SOURCE)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


class DCKVAutoCacheTests(unittest.TestCase):
    def test_context_differences_round_trip_across_wraps_and_boundaries(self):
        symbols = torch.tensor([[127, -127, 48, 16, -125], [-126, 127, 0, -4, 126]], dtype=torch.int8)
        repeated = torch.tensor([False, True, True, False, True])
        for sparse in (False, True):
            stream = codec._bytes(codec._stream(symbols, repeated, sparse))
            coded = codec._read_symbols(stream, sparse, *symbols.shape, symbols.device)
            self.assertTrue(torch.equal(codec._unpredict(coded, repeated), symbols))

    def test_asset_and_payload_restore_original_token_and_rotary_positions(self):
        heads, width, layers, length, rank = 2, 8, 4, 4097, 7
        config = SimpleNamespace(num_key_value_heads=heads, head_dim=width, num_hidden_layers=layers, rope_theta=1e6)
        model = SimpleNamespace(config=config)
        rng = torch.Generator().manual_seed(401)
        token_ids = torch.arange(length).remainder(23)
        latent = torch.randn((23, rank), generator=rng)[token_ids] * 0.5
        elements = 2 * layers * heads * width
        basis = torch.linalg.qr(torch.randn((elements, rank), generator=rng), mode="reduced").Q.mT
        signals = (latent @ basis).view(length, layers, 2, heads, width).permute(1, 2, 3, 0, 4)
        frequency = config.rope_theta ** (-torch.arange(0, width, 2).float() / width)
        cos, sin = codec.rope(frequency, torch.arange(length))
        kv = [(codec.rotate(keys, cos, sin).unsqueeze(0).bfloat16(), values.unsqueeze(0).bfloat16())
              for keys, values in signals]
        asset = dict(version=codec.ASSET_VERSION, layers=layers, heads=heads, width=width, group_layers=layers,
                     groups=[{"basis": codec.pack_basis(basis), "scale": torch.ones(elements).half()}])

        with TemporaryDirectory() as work:
            class LocalCodec(codec.KVCompressor):
                asset_path = Path(work) / "assets.pt"
                target_ratio = 4
                norm_power = 0.0

            torch.save(asset, LocalCodec.asset_path)
            buffer = io.BytesIO()
            payload = LocalCodec(model, None).compress(kv, [], {"input_ids": token_ids[None]})
            self.assertEqual(payload[1], length)
            torch.save(payload, buffer)
            buffer.seek(0)
            restored = LocalCodec(model, None).decompress(torch.load(buffer, weights_only=True))

        for source, rebuilt in zip(kv, restored, strict=True):
            for kind, (expected, actual) in enumerate(zip(source, rebuilt, strict=True)):
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual[..., :4, :], expected[..., :4, :]))
                self.assertTrue(torch.isfinite(actual).all().item())
                error = (actual.float() - expected.float()).square().mean()
                shifted = expected.roll(1, dims=-2)
                self.assertLess(error.item(), 0.25 * (actual.float() - shifted.float()).square().mean().item())
                if kind == 0:
                    one_position = codec.rotate(expected[0], frequency.cos(), frequency.sin())
                    shifted_error = (actual[0].float() - one_position).square().mean()
                    self.assertLess(error.item(), 0.25 * shifted_error.item())
