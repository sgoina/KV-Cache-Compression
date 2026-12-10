"""Local BF16 KV round-trip and greedy decoding checks."""

import argparse
import multiprocessing
import random
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from compress import KVCompressor


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def synthetic_decoder(path, length, device_name):
    device = torch.device(device_name)
    model = SimpleNamespace(config=SimpleNamespace(head_dim=128, rope_theta=1_000_000))
    payload = torch.load(path, map_location=device, weights_only=True)
    synchronize(device)
    start = time.perf_counter()
    restored = KVCompressor(model, None).decompress(payload)
    synchronize(device)
    restore_seconds = time.perf_counter() - start
    assert len(restored) == 36
    for layer_index, layer in enumerate(restored):
        for tensor in layer:
            assert tensor.shape == (1, 8, length, 128)
            assert tensor.dtype == torch.bfloat16 and tensor.device.type == device.type
            assert torch.isfinite(tensor).all().item()
        if payload[0] == 0:
            assert all(torch.equal(tensor, original) for tensor, original in zip(layer, payload[1][layer_index]))
            continue

        prefix, stop = payload[2:4]
        boundary = prefix + length - stop
        _, _, positions, exact = payload[-1][layer_index]
        index = positions.long().unsqueeze(-1).expand(-1, -1, -1, 128)
        for tensor, anchors in zip(layer, exact, strict=True):
            assert torch.equal(tensor[..., :prefix, :], anchors[..., :prefix, :])
            assert torch.equal(tensor[..., stop:, :], anchors[..., prefix:boundary, :])
            assert torch.equal(tensor.gather(-2, index), anchors[..., boundary:, :])
    print(f"  fresh process: decompression={restore_seconds:.3f}s, BF16 anchors exact", flush=True)


@torch.inference_mode()
def run_synthetic(args, profiles):
    device = torch.device(args.device)
    model = SimpleNamespace(config=SimpleNamespace(head_dim=128, rope_theta=1_000_000))
    encoder = KVCompressor(model, None)
    torch.manual_seed(1729)
    context = multiprocessing.get_context("spawn")
    for length in args.lengths:
        shape = (1, 8, length, 128)
        kv = [
            tuple(torch.randn(shape, dtype=torch.bfloat16, device=device) for _ in range(2))
            for _ in range(36)
        ]
        query_shape = (1, 32, min(length, encoder.query_window), 128)
        queries = [torch.randn(query_shape, dtype=torch.bfloat16, device=device) for _ in kv]
        raw_size = sum(tensor.nbytes for layer in kv for tensor in layer)
        for encoder.key_bits, encoder.value_bits in profiles:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "cache.pt"
                synchronize(device)
                start = time.perf_counter()
                payload = encoder.compress(kv, queries, {"context_length": length})
                synchronize(device)
                encode_seconds = time.perf_counter() - start
                torch.save(payload, path)
                del payload
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(
                    f"{length:5d} tokens, K{encoder.key_bits} V{encoder.value_bits}: "
                    f"{raw_size / path.stat().st_size:.3f}x, compression={encode_seconds:.3f}s",
                    flush=True,
                )
                process = context.Process(target=synthetic_decoder, args=(path, length, device.type))
                process.start()
                process.join()
                if process.exitcode:
                    raise RuntimeError(f"Decode subprocess exited with status {process.exitcode}")
        del kv, queries


def make_prompt(tokenizer, length, case):
    rng = random.Random(1729 + 11 * length + case)
    answer = str(rng.randrange(10_000, 99_999))
    question = "What is the access code for depot ORCHID-X? Respond with the digits only."
    evidence = [(0.18 + 0.27 * (case % 3), f"\nDepot ORCHID-X has access code {answer}.\n")]
    if case % 3 == 1:
        question = "What is the access code for the depot assigned to crew AMBER-X? Respond with the digits only."
        evidence = [
            (0.24, f"\nDepot ORCHID-X has access code {answer}.\n"),
            (0.68, "\nCrew AMBER-X is assigned to depot ORCHID-X.\n"),
        ]
    if case % 3 == 2:
        question = "Which depot has the higher priority, ORCHID-X or QUARTZ-X? Reply with just its identifier."
        orchid, quartz = rng.sample(range(1, 100), 2)
        answer = "ORCHID-X" if orchid > quartz else "QUARTZ-X"
        evidence = [
            (0.16, f"\nDepot ORCHID-X has priority {orchid}.\n"),
            (0.82, f"\nDepot QUARTZ-X has priority {quartz}.\n"),
        ]
    marker = "__CATALOGUE__"
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Consult this fictional depot catalogue.\n{marker}\n{question}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    head, tail = (tokenizer.encode(part, add_special_tokens=False) for part in text.split(marker))
    records = "".join(
        f"Depot D-{i:04d} has access code {rng.randrange(10_000, 99_999)}. "
        f"Crew C-{i:04d} is assigned to depot D-{i:04d}.\n"
        for i in range(length // 12 + 1)
    )
    filler = tokenizer.encode(records, add_special_tokens=False)
    inserts = [(fraction, tokenizer.encode(note, add_special_tokens=False)) for fraction, note in evidence]
    filler_length = length + 1 - len(head) - len(tail) - sum(len(note) for _, note in inserts)
    body = []
    cursor = 0
    for fraction, note in inserts:
        offset = int(fraction * filler_length)
        body.extend(filler[cursor:offset])
        body.extend(note)
        cursor = offset
    ids = head + body + filler[cursor:filler_length] + tail
    assert len(ids) == length + 1
    return ids, answer


def prefill(model, input_ids, window):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    queries = [None] * len(model.model.layers)
    rotary = []

    def save_query(index):
        def hook(_module, _args, output):
            queries[index] = output[:, -window:].transpose(1, 2).contiguous()
        return hook

    def save_rotary(_module, _args, output):
        rotary.extend(tensor[:, -window:].contiguous() for tensor in output)

    hooks = [layer.self_attn.q_norm.register_forward_hook(save_query(index))
             for index, layer in enumerate(model.model.layers)]
    hooks.append(model.model.rotary_emb.register_forward_hook(save_rotary))
    try:
        cache = model(input_ids=input_ids, use_cache=True, logits_to_keep=1).past_key_values
    finally:
        for hook in hooks:
            hook.remove()
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    for index, ((keys, _), query) in enumerate(zip(kv, queries, strict=True)):
        cos, sin = (tensor.to(keys.device) for tensor in rotary)
        query = query.to(keys.device)
        queries[index], _ = apply_rotary_pos_emb(query, query, cos, sin)
    return kv, queries


def greedy(model, seed, kv, limit):
    from transformers import DynamicCache

    cache = DynamicCache(ddp_cache_data=kv, config=model.config)
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    tokens = []
    for _ in range(limit):
        output = model(input_ids=seed, past_key_values=cache, use_cache=True, logits_to_keep=1)
        seed = output.logits[:, -1:].argmax(dim=-1).to(seed.device)
        token = seed.item()
        if token in stop_ids:
            break
        tokens.append(token)
    return tokens


@torch.inference_mode()
def run_model(args, profiles):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.gpu_memory:
        placement = {"device_map": "auto", "max_memory": {0: args.gpu_memory, "cpu": args.cpu_memory}}
    else:
        placement = {"device_map": {"": args.device}}
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, **placement,
    ).eval()
    device = model.model.embed_tokens.weight.device
    encoder = KVCompressor(model, tokenizer)
    decoder = KVCompressor(model, tokenizer)
    baseline_hits = 0
    hits = {profile: 0 for profile in profiles}
    matches = hits.copy()
    sizes = hits.copy()
    raw_size = 0
    for length in args.lengths:
        for case in range(args.cases):
            ids, expected = make_prompt(tokenizer, length, case)
            prompt = torch.tensor([ids], device=device)
            start = time.perf_counter()
            kv, queries = prefill(model, prompt[:, :-1], encoder.query_window)
            baseline = greedy(model, prompt[:, -1:], kv, args.max_new_tokens)
            baseline_text = tokenizer.decode(baseline)
            baseline_hits += expected.casefold() in baseline_text.casefold()
            raw_size += sum(tensor.nbytes for layer in kv for tensor in layer)
            print(f"{length} tokens, case {case + 1}: {expected=}, BF16={baseline_text!r}, "
                  f"prefill+decode={time.perf_counter() - start:.2f}s", flush=True)
            with tempfile.TemporaryDirectory() as directory:
                paths = {profile: Path(directory) / f"k{profile[0]}v{profile[1]}.pt" for profile in profiles}
                info = {"input_ids": prompt[:, :-1], "context_length": length}
                for profile, path in paths.items():
                    encoder.key_bits, encoder.value_bits = profile
                    torch.save(encoder.compress(kv, queries, info), path)
                    sizes[profile] += path.stat().st_size
                del kv, queries

                for profile, path in paths.items():
                    restored = decoder.decompress(torch.load(path, weights_only=True))
                    tokens = greedy(model, prompt[:, -1:], restored, args.max_new_tokens)
                    text = tokenizer.decode(tokens)
                    hits[profile] += expected.casefold() in text.casefold()
                    matches[profile] += tokens == baseline
                    print(f"  K{profile[0]} V{profile[1]}: {text!r}", flush=True)
                    del restored
    total = len(args.lengths) * args.cases
    print(f"BF16 answer matches: {baseline_hits}/{total}")
    for profile in profiles:
        print(f"K{profile[0]} V{profile[1]}: {raw_size / sizes[profile]:.3f}x, "
              f"answer matches={hits[profile]}/{total}, identical greedy tokens={matches[profile]}/{total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 8193, 16384])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), nargs=2, action="append", metavar=("K", "V"))
    parser.add_argument("--model", type=Path, help="Local Qwen/Qwen3-8B model directory")
    parser.add_argument("--gpu-memory", help="Use CPU offload with this GPU weight budget, e.g. 7GiB")
    parser.add_argument("--cpu-memory", default="12GiB")
    parser.add_argument("--cases", type=int, default=2, help="Catalogue questions per context length")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    profiles = list(dict.fromkeys(map(tuple, args.bits))) if args.bits else [(KVCompressor.key_bits, KVCompressor.value_bits)]
    if args.model:
        run_model(args, profiles)
    else:
        run_synthetic(args, profiles)
