"""Local BF16 KV round-trip and greedy decoding checks."""

import argparse
import json
import multiprocessing
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from compress import ScalarKVCompressor as KVCompressor


def synchronize(*devices):
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def run_worker(context, target, *args):
    process = context.Process(target=target, args=args)
    process.start()
    process.join()
    if process.exitcode:
        raise RuntimeError(f"{target.__name__} subprocess exited with status {process.exitcode}")


def reset_cuda_peak(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device)
    return 0


def cuda_peak_delta(device, initial_bytes):
    if device.type != "cuda":
        return ""
    peak = (torch.cuda.max_memory_allocated(device) - initial_bytes) / 2**20
    return f", extra CUDA peak={peak:.1f} MiB"


def synthetic_decoder(path, length, device_name):
    device = torch.device(device_name)
    model = SimpleNamespace(config=SimpleNamespace(head_dim=128, rope_theta=1_000_000))
    payload = torch.load(path, map_location=device, weights_only=True)
    synchronize(device)
    initial_bytes = reset_cuda_peak(device)
    start = time.perf_counter()
    restored = KVCompressor(model, None).decompress(payload)
    synchronize(device)
    restore_seconds = time.perf_counter() - start
    memory = cuda_peak_delta(device, initial_bytes)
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
    print(f"  fresh process: decompression={restore_seconds:.3f}s{memory}, BF16 anchors exact", flush=True)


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
                initial_bytes = reset_cuda_peak(device)
                start = time.perf_counter()
                payload = encoder.compress(kv, queries, {"context_length": length})
                synchronize(device)
                encode_seconds = time.perf_counter() - start
                memory = cuda_peak_delta(device, initial_bytes)
                torch.save(payload, path)
                del payload
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(
                    f"{length:5d} tokens, K{encoder.key_bits} V{encoder.value_bits}: "
                    f"{raw_size / path.stat().st_size:.3f}x, {path.stat().st_size} bytes, "
                    f"compression={encode_seconds:.3f}s{memory}",
                    flush=True,
                )
                run_worker(context, synthetic_decoder, path, length, device.type)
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


def prefill(model, input_ids, window, chunk_size):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    length = input_ids.size(-1)
    window = min(window, length)
    chunk_size = chunk_size or length
    if chunk_size < window:
        raise ValueError(f"Prefill chunk size must fit all {window} observed queries")

    # Reserve the final chunk for query capture, including when length is not a multiple of chunk_size.
    final_start = max(0, length - chunk_size)
    cache = None
    for start in range(0, final_start, chunk_size):
        stop = min(start + chunk_size, final_start)
        cache = model.model(
            input_ids=input_ids[:, start:stop], past_key_values=cache, use_cache=True,
        ).past_key_values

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
        cache = model.model(
            input_ids=input_ids[:, final_start:], past_key_values=cache, use_cache=True,
        ).past_key_values
    finally:
        for hook in hooks:
            hook.remove()
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    for index, ((keys, _), query) in enumerate(zip(kv, queries, strict=True)):
        cos, sin = (tensor.to(keys.device) for tensor in rotary)
        query = query.to(keys.device)
        queries[index], _ = apply_rotary_pos_emb(query, query, cos, sin)
    return kv, queries


def cache_from_pairs(config, kv):
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer

    cache = DynamicCache(config=config)
    for layer, (keys, values) in zip(cache.layers, kv, strict=True):
        if type(layer) is DynamicLayer:
            # The full-attention layer can adopt the tensors without concatenating with empty buffers.
            layer.lazy_initialization(keys)
            layer.keys, layer.values = keys, values
        else:
            layer.update(keys, values)
    return cache


def greedy(model, seed, kv, limit):
    """Consume a layer list and generate tokens following the cache."""
    cache = cache_from_pairs(model.config, kv)
    kv.clear()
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


def load_model(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    gpu_count = torch.cuda.device_count() if args.device == "cuda" else 0
    first_gpu_layers = getattr(args, "first_gpu_layers", None)
    if first_gpu_layers is not None:
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)
        if gpu_count != 2 or not 0 < first_gpu_layers < config.num_hidden_layers:
            raise ValueError("The layer split requires two visible CUDA devices and a nonempty split")
        device_map = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 0, "lm_head": 0}
        device_map.update({f"model.layers.{i}": int(i >= first_gpu_layers) for i in range(config.num_hidden_layers)})
        placement = {"device_map": device_map}
    elif gpu_count > 1 or args.gpu_memory:
        placement = {"device_map": "balanced"}
        if args.gpu_memory:
            budgets = args.gpu_memory.split(",")
            if len(budgets) == 1:
                budgets *= gpu_count
            if len(budgets) != gpu_count:
                raise ValueError("Supply one GPU budget or one budget per visible CUDA device")
            max_memory = dict(enumerate(budgets))
            placement["max_memory"] = {**max_memory, "cpu": args.cpu_memory}
    else:
        placement = {"device_map": {"": args.device}}

    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16}
    if args.model_dtype == "auto":
        # Turing runs FP16 with the memory-efficient SDPA kernel.
        legacy_gpu = any(torch.cuda.get_device_capability(i)[0] < 8 for i in range(gpu_count))
        dtype = torch.float16 if legacy_gpu else torch.bfloat16
    else:
        dtype = dtypes[args.model_dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", local_files_only=True, **placement,
    ).eval()
    devices = sorted(
        {weight.device for weight in model.parameters() if weight.is_cuda},
        key=lambda device: device.index,
    )
    synchronize(*devices)
    layer_devices = Counter(str(layer.self_attn.q_proj.weight.device) for layer in model.model.layers)
    print(f"Loaded {dtype} model in {time.perf_counter() - start:.2f}s", flush=True)
    print(f"Decoder layers by device: {dict(layer_devices)}", flush=True)
    return model, tokenizer, devices


def cast_cache(kv, dtype):
    # Convert a layer at a time to keep only one full cache live.
    for index, (keys, values) in enumerate(kv):
        kv[index] = (keys.to(dtype=dtype), values.to(dtype=dtype))


def report_cuda_peaks(devices):
    for device in devices:
        allocated = torch.cuda.max_memory_allocated(device) / 2**30
        reserved = torch.cuda.max_memory_reserved(device) / 2**30
        print(f"{device} peak allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB", flush=True)


@torch.inference_mode()
def model_encoder(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    device = model.model.embed_tokens.weight.device
    encoder = KVCompressor(model, tokenizer)
    cases = []
    for length in args.lengths:
        for case in range(args.cases):
            ids, expected = make_prompt(tokenizer, length, case)
            prompt = torch.tensor([ids], device=device)
            start = time.perf_counter()
            kv, queries = prefill(model, prompt[:, :-1], encoder.query_window, args.prefill_chunk_size)
            cast_cache(kv, torch.bfloat16)
            queries = [query.to(dtype=torch.bfloat16) for query in queries]
            synchronize(*devices)
            prefill_seconds = time.perf_counter() - start
            raw_size = sum(tensor.nbytes for layer in kv for tensor in layer)
            results = []
            info = {
                "input_ids": prompt[:, :-1],
                "context_length": length,
                "query_window": encoder.query_window,
            }
            for key_bits, value_bits in profiles:
                encoder.key_bits, encoder.value_bits = key_bits, value_bits
                path = directory / f"{len(cases)}-k{key_bits}v{value_bits}.pt"
                start = time.perf_counter()
                payload = encoder.compress(kv, queries, info)
                synchronize(*devices)
                encode_seconds = time.perf_counter() - start
                start = time.perf_counter()
                torch.save(payload, path)
                save_seconds = time.perf_counter() - start
                del payload
                results.append({
                    "bits": [key_bits, value_bits],
                    "path": path.name,
                    "size": path.stat().st_size,
                    "encode": encode_seconds,
                    "save": save_seconds,
                })
            del queries
            start = time.perf_counter()
            cast_cache(kv, model.dtype)
            baseline = greedy(model, prompt[:, -1:], kv, args.max_new_tokens)
            synchronize(*devices)
            baseline_seconds = time.perf_counter() - start
            print(
                f"{length} tokens, case {case + 1}: {expected=}, baseline={tokenizer.decode(baseline)!r}, "
                f"prefill={prefill_seconds:.2f}s, baseline decode={baseline_seconds:.2f}s",
                flush=True,
            )
            cases.append({
                "length": length,
                "case": case + 1,
                "seed": ids[-1],
                "expected": expected,
                "baseline": baseline,
                "raw_size": raw_size,
                "prefill": prefill_seconds,
                "results": results,
            })
    (directory / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    report_cuda_peaks(devices)


@torch.inference_mode()
def model_decoder(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    device = model.model.embed_tokens.weight.device
    decoder = KVCompressor(model, tokenizer)
    cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    baseline_hits = 0
    hits = dict.fromkeys(profiles, 0)
    matches = hits.copy()
    sizes = hits.copy()
    raw_size = sum(case["raw_size"] for case in cases)
    for case in cases:
        seed = torch.tensor([[case["seed"]]], device=device)
        expected = case["expected"].casefold()
        baseline = case["baseline"]
        baseline_hits += expected in tokenizer.decode(baseline).casefold()
        print(f"{case['length']} tokens, case {case['case']} (fresh process)", flush=True)
        for result in case["results"]:
            profile = tuple(result["bits"])
            path = directory / result["path"]
            start = time.perf_counter()
            payload = torch.load(path, weights_only=True)
            synchronize(*devices)
            load_seconds = time.perf_counter() - start
            start = time.perf_counter()
            restored = decoder.decompress(payload)
            synchronize(*devices)
            restore_seconds = time.perf_counter() - start
            del payload
            path.unlink()
            start = time.perf_counter()
            cast_cache(restored, model.dtype)
            tokens = greedy(model, seed, restored, args.max_new_tokens)
            synchronize(*devices)
            decode_seconds = time.perf_counter() - start
            text = tokenizer.decode(tokens)
            hits[profile] += expected in text.casefold()
            matches[profile] += tokens == baseline
            sizes[profile] += result["size"]
            total = sum((
                case["prefill"], result["encode"], result["save"], load_seconds, restore_seconds, decode_seconds,
            ))
            print(
                f"  K{profile[0]} V{profile[1]}: {text!r}, {case['raw_size'] / result['size']:.3f}x, "
                f"compress={result['encode']:.2f}s, save={result['save']:.2f}s, load={load_seconds:.2f}s, "
                f"restore={restore_seconds:.2f}s, decode={decode_seconds:.2f}s, total={total:.2f}s",
                flush=True,
            )
    total = len(cases)
    print(f"Uncompressed BF16 cache answer matches: {baseline_hits}/{total}")
    for profile in profiles:
        performance = f"{100 * hits[profile] / baseline_hits:.1f}" if baseline_hits else "n/a"
        print(f"K{profile[0]} V{profile[1]}: {raw_size / sizes[profile]:.3f}x, "
              f"answer matches={hits[profile]}/{total}, identical greedy tokens={matches[profile]}/{total}, "
              f"local relative performance={performance}")
    report_cuda_peaks(devices)


def run_model(args, profiles):
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        run_worker(context, model_encoder, args, profiles, directory)
        run_worker(context, model_decoder, args, profiles, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 8193, 16384])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), nargs=2, action="append", metavar=("K", "V"))
    parser.add_argument("--model", type=Path, help="Local Qwen/Qwen3-8B model directory")
    parser.add_argument("--gpu-memory", help="Weight budget per visible GPU, e.g. 9GiB")
    parser.add_argument("--cpu-memory", default="12GiB")
    parser.add_argument("--model-dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument("--prefill-chunk-size", type=int, default=4096, help="Tokens per prefill step (0 for full prompt)")
    parser.add_argument("--cases", type=int, default=2, help="Catalogue questions per context length")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    if min(args.lengths) < 1 or args.cases < 1 or args.max_new_tokens < 1:
        parser.error("lengths, cases, and max-new-tokens must be positive")
    if args.prefill_chunk_size < 0:
        parser.error("prefill-chunk-size must be non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable, use --device cpu to run on the CPU")
    if args.device == "cpu" and args.gpu_memory:
        parser.error("gpu-memory requires --device cuda")
    profiles = list(dict.fromkeys(map(tuple, args.bits))) if args.bits else [(KVCompressor.key_bits, KVCompressor.value_bits)]
    if args.model:
        run_model(args, profiles)
    else:
        run_synthetic(args, profiles)
