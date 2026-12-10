import unittest

import torch

from compress import _important_positions, _pack, _unpack


class CompressorTests(unittest.TestCase):
    def test_two_bit_codes_match_existing_byte_layout(self):
        packed = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
        codes = torch.tensor(
            [(byte >> shift) & 3 for byte in range(256) for shift in (0, 2, 4, 6)],
            dtype=torch.int32,
        ).reshape(8, 128)

        torch.testing.assert_close(_pack(codes, 2), packed)
        torch.testing.assert_close(_unpack(packed, 2), codes)

    def test_grouped_attention_matches_full_causal_scores(self):
        generator = torch.Generator().manual_seed(1729)
        keys = torch.randn(1, 2, 137, 32, generator=generator)
        queries = torch.randn(1, 8, 7, 32, generator=generator)
        start, stop, count = 4, 119, 9

        scores = (queries.reshape(1, 2, 4, 7, 32) @ keys.unsqueeze(2).mT) * 32**-0.5
        key_positions = torch.arange(137)
        query_positions = key_positions[-7:]
        scores.masked_fill_(key_positions > query_positions[:, None], -torch.inf)
        importance = scores.softmax(dim=-1).amax(dim=(2, 3))
        expected = importance[..., start:stop].topk(count).indices + start

        actual = _important_positions(keys, queries, start, stop, count)
        torch.testing.assert_close(actual.sort().values, expected.sort().values)


if __name__ == "__main__":
    unittest.main()
