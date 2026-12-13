import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from transformers import AttentionInterface, Qwen3Config, Qwen3ForCausalLM
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

from benchmark import cast_cache, greedy, greedy_after_question, grouped_sdpa, measure_cache, prefill
from evaluate_transform import answer_scores, decode_cases, run_continuation


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        config._attn_implementation = "sdpa"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(27)
            self.model = Qwen3ForCausalLM(config).eval()
        self.model.generation_config.eos_token_id = None
        self.prompt = torch.tensor([[8, 1, 12, 16, 4, 5, 20, 3]])

    @torch.inference_mode()
    def test_first_answer_uses_restored_cache(self):
        model, prompt = self.model, self.prompt
        direct = model(prompt, use_cache=True, logits_to_keep=1)
        full = [(layer.keys, layer.values) for layer in direct.past_key_values.layers]
        expected = direct.logits[0, -1].argmax().item()
        self.assertEqual(greedy(model, prompt[:, -1:], full.copy(), 1, position_start=8), [expected])
        rng = torch.Generator().manual_seed(11)
        modified = [(keys, torch.randn(values.shape, generator=rng) * 5) for keys, values in full]
        self.assertNotEqual(greedy(model, prompt[:, -1:], modified, 1, position_start=8), [expected])

    @torch.inference_mode()
    def test_question_and_generated_tokens_follow_the_restored_document_positions(self):
        context, question = self.prompt[:, :5], self.prompt[:, 5:]
        document = self.model.model(context, use_cache=True).past_key_values
        pairs = [(layer.keys, layer.values) for layer in document.layers]
        expected = self.model(self.prompt, logits_to_keep=1).logits.argmax(dim=-1).item()
        calls = []

        def observe(_model, _args, kwargs):
            calls.append((kwargs["input_ids"].tolist(), kwargs["position_ids"].tolist(),
                          kwargs["past_key_values"].get_seq_length()))

        with self.model.register_forward_pre_hook(observe, with_kwargs=True):
            tokens = greedy_after_question(self.model, question, pairs, 3, context_length=5)

        self.assertEqual(tokens[0], expected)
        self.assertEqual(calls, [
            (question.tolist(), [[5, 6, 7]], 5),
            ([[tokens[0]]], [[8]], 8),
            ([[tokens[1]]], [[9]], 9),
        ])

    @torch.inference_mode()
    def test_grouped_sdpa_and_preallocated_prefill_agree_with_standard_sdpa(self):
        reference, queries = prefill(self.model, self.prompt, 4, 3)
        mode = "test_grouped_sdpa"
        AttentionInterface.register(mode, grouped_sdpa)
        AttentionMaskInterface.register(mode, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
        self.model.set_attn_implementation(mode)
        actual, grouped_queries = prefill(self.model, self.prompt, 4, 3, preallocate=True)
        for expected, layer, query, actual_query in zip(reference, actual, queries, grouped_queries, strict=True):
            for baseline, tensor in zip(expected, layer, strict=True):
                torch.testing.assert_close(tensor, baseline)
            torch.testing.assert_close(actual_query, query)
        expected = greedy(self.model, self.prompt[:, -1:], actual, 5, position_start=8)
        self.model.set_attn_implementation("sdpa")
        self.assertEqual(greedy(self.model, self.prompt[:, -1:], reference, 5, position_start=8), expected)

    @torch.inference_mode()
    def test_ragged_masks_keep_repeats_and_the_original_rope_positions(self):
        model, prompt = self.model, self.prompt
        initial = model.model(prompt, use_cache=True).past_key_values
        dense, compact = [], []
        for layer, positions in zip(initial.layers, ([1, 3, 6], [0, 2, 4, 5, 7]), strict=True):
            keys, values = layer.keys.bfloat16(), layer.values.bfloat16()
            keys[:, :, positions[1]] = keys[:, :, positions[0]]
            values[:, :, positions[1]] = values[:, :, positions[0]]
            visible = torch.zeros((1, 2, 8), dtype=torch.bool)
            visible[:, 0, positions] = True
            visible[:, 1, positions[1:]] = True
            dense.append((keys, values, visible))
            compact.append((keys[:, :, positions], values[:, :, positions], visible[:, :, positions]))

        self.assertEqual(measure_cache(compact, model.config, 8), (14 / 32, 16 / 32))
        keys, values, mask = compact[0]
        with self.assertRaisesRegex(ValueError, "Invalid restored attention mask"):
            measure_cache([(keys, values, mask.byte()), compact[1]], model.config, 8)
        for kv in (dense, compact):
            cast_cache(kv, model.dtype)

        _, full = run_continuation(model, dense, [3, 8, 9], [8, 9, 10], 8)
        _, shorter = run_continuation(model, compact, [3, 8, 9], [8, 9, 10], 8)
        torch.testing.assert_close(shorter, full, rtol=0, atol=1e-6)
        expected = greedy(model, prompt[:, -1:], dense, 3, position_start=8)
        steps = []

        def inspect(_module, _args, kwargs):
            steps.append((kwargs["position_ids"].item(), kwargs["past_key_values"].get_seq_length()))

        handle = model.model.register_forward_pre_hook(inspect, with_kwargs=True)
        try:
            self.assertEqual(greedy(model, prompt[:, -1:], compact, 3, position_start=8), expected)
        finally:
            handle.remove()
        self.assertEqual(steps, [(7, 3), (8, 3), (9, 4)])
        self.assertTrue(all(not layer.self_attn._forward_pre_hooks for layer in model.model.layers))

    @torch.inference_mode()
    def test_prefill_observer_gets_full_prompt_copies_with_chunked_prefill(self):
        model, prompt = self.model, self.prompt
        observed = []

        def observe(layer, states, queries, keys, values):
            self.assertEqual(layer, len(observed))
            self.assertEqual(states.shape, (1, 8, 32))
            self.assertEqual(queries.shape, (1, 4, 8, 8))
            self.assertEqual(keys.shape, (1, 2, 8, 8))
            self.assertTrue(all(t.dtype == torch.bfloat16 for t in (states, queries, keys, values)))
            observed.append(queries[..., -4:, :].clone())
            for tensor in (states, queries, keys, values):
                tensor.zero_()

        reference_cache, reference_queries = prefill(model, prompt, 4, 3)
        cache, queries = prefill(model, prompt, 4, 3, observers=(observe,))
        for reference, returned, saved in zip(reference_queries, queries, observed, strict=True):
            torch.testing.assert_close(reference.bfloat16(), returned)
            torch.testing.assert_close(saved, returned)
        for reference, returned in zip(reference_cache, cache, strict=True):
            for expected, actual in zip(reference, returned, strict=True):
                torch.testing.assert_close(actual, expected)

    @torch.inference_mode()
    def test_hidden_only_observer_receives_prompt_in_order(self):
        case = self

        class Observer:
            observes_hidden_only = True

            def __init__(self):
                self.chunks = [[], []]

            def observe(self, layer, hidden, queries, keys, values):
                case.assertEqual((queries, keys, values), (None, None, None))
                case.assertEqual(hidden.dtype, torch.bfloat16)
                self.chunks[layer].append(hidden.clone())
                hidden.zero_()

        observer = Observer()
        whole = []
        reference, _ = prefill(self.model, self.prompt, 1, 3,
                               observers=(lambda layer, hidden, *_: whole.append(hidden),))
        streamed, _ = prefill(self.model, self.prompt, 1, 3, observers=(observer.observe,))
        for expected, chunks in zip(whole, observer.chunks, strict=True):
            torch.testing.assert_close(expected, torch.cat(chunks, dim=1))
        for expected, actual in zip(reference, streamed, strict=True):
            for first, second in zip(expected, actual, strict=True):
                torch.testing.assert_close(first, second)

    def test_match_rules_distinguish_exact_substring_and_partial(self):
        self.assertTrue(answer_scores("  LIMA\n", ["Lima"], "qa")["exact"])
        result = answer_scores("The answer is Lima.", ["Lima"], "qa")
        self.assertFalse(result["exact"])
        self.assertTrue(result["match"])
        self.assertEqual(result["f1"], 0.5)
        result = answer_scores("12345,99999,34567", ["12345", "23456", "34567"], "ledger")
        self.assertEqual(result["task"], 2 / 3)
        self.assertEqual(result["f1"], 2 / 3)

    def test_decode_rejects_a_limit_that_differs_from_the_saved_baseline(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "records.json").write_text(
                json.dumps([{"kind": "qa", "max_new_tokens": 32}]), encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "same generation limit"):
                decode_cases(SimpleNamespace(max_new_tokens=64), [None], directory)


if __name__ == "__main__":
    unittest.main()
