"""Local BF16 KV round-trip and greedy decoding checks."""

import argparse
import json
import multiprocessing
import random
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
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
    filler_length = length - len(head) - len(tail) - sum(len(note) for _, note in inserts)
    if filler_length < 0:
        raise ValueError(f"A catalogue prompt needs more than {length} tokens")
    body = []
    cursor = 0
    for fraction, note in inserts:
        offset = int(fraction * filler_length)
        body.extend(filler[cursor:offset])
        body.extend(note)
        cursor = offset
    ids = head + body + filler[cursor:filler_length] + tail
    assert len(ids) == length
    return ids, answer


def _preallocated_cache(config, capacity):
    from transformers import DynamicCache

    class PreallocatedCache(DynamicCache):
        def __init__(self):
            super().__init__(config=config)
            self.buffers = {}

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            layer = self.layers[layer_idx]
            start = layer.get_seq_length()
            stop = start + key_states.size(-2)
            if not layer.is_initialized:
                layer.lazy_initialization(key_states)
                self.buffers[layer_idx] = tuple(
                    tensor.new_empty((*tensor.shape[:-2], capacity, tensor.size(-1)))
                    for tensor in (key_states, value_states)
                )
            keys, values = self.buffers[layer_idx]
            keys[..., start:stop, :].copy_(key_states)
            values[..., start:stop, :].copy_(value_states)
            layer.keys, layer.values = keys[..., :stop, :], values[..., :stop, :]
            return layer.keys.to(key_states.device), layer.values.to(value_states.device)

    if any(kind != "full_attention" for kind in config.layer_types):
        raise ValueError("Preallocated replay requires all layers to use full attention")
    return PreallocatedCache()


def prefill(model, input_ids, window, chunk_size, *, observers=(), preallocate=False):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    length = input_ids.size(-1)
    window = min(window, length) if window > 0 else length
    chunk_size = chunk_size or length
    layers = model.model.layers
    streamed = tuple(observe for observe in observers
                     if getattr(getattr(observe, "__self__", None), "observes_hidden_only", False))
    complete = tuple(observe for observe in observers if observe not in streamed)
    queries = [[] for _ in layers]
    hidden = [[] for _ in layers] if complete else None
    rotary_by_device = {}
    rotary = None
    query_start = 0

    def save_query(index):
        def hook(_module, _args, output):
            if query_start >= output.size(1):
                return
            if output.device not in rotary_by_device:
                rotary_by_device[output.device] = tuple(t[:, query_start:].to(output.device) for t in rotary)
            cos, sin = rotary_by_device[output.device]
            query = output[:, query_start:].transpose(1, 2)
            query, _ = apply_rotary_pos_emb(query, query, cos, sin)
            # Stage full observations on CPU so all 36 layers can be retained on two T4s.
            queries[index].append(query.cpu() if complete else query)
        return hook

    def save_rotary(_module, _args, output):
        nonlocal rotary
        rotary = output

    def save_hidden(index):
        def hook(_module, _args, kwargs):
            states = kwargs["hidden_states"]
            if complete:
                hidden[index].append(states.to(device="cpu", copy=True))
            for observe in streamed:
                observe(index, states.to(dtype=torch.bfloat16, copy=True), None, None, None)
        return hook

    cache = _preallocated_cache(model.config, length) if preallocate else None
    final_start = max(0, length - chunk_size)
    with ExitStack() as hooks:
        hooks.callback(model.model.rotary_emb.register_forward_hook(save_rotary).remove)
        for index, layer in enumerate(layers):
            hooks.callback(layer.self_attn.q_norm.register_forward_hook(save_query(index)).remove)
            if observers:
                hooks.callback(layer.self_attn.register_forward_pre_hook(save_hidden(index), with_kwargs=True).remove)
        for start in (*range(0, final_start, chunk_size), final_start):
            stop = min(start + chunk_size, final_start) if start < final_start else length
            query_start = 0 if complete else max(0, length - window - start)
            rotary_by_device.clear()
            cache = model.model(input_ids=input_ids[:, start:stop], past_key_values=cache, use_cache=True).past_key_values
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    recent = []
    for index, ((keys, values), chunks) in enumerate(zip(kv, queries, strict=True)):
        query = (chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-2)).to(keys.device)
        if complete:
            states = torch.cat(hidden[index], dim=1).to(device=keys.device, dtype=torch.bfloat16)
            query = query.to(dtype=torch.bfloat16)
            for observe in complete:
                observe(index, states.clone(), query.clone(), keys.to(dtype=torch.bfloat16, copy=True),
                        values.to(dtype=torch.bfloat16, copy=True))
        recent.append(query[..., -window:, :].contiguous())
    return kv, recent


def tokenize_with_context_boundary(tokenizer, text, boundary):
    """Keep the original full prompt IDs and assign any boundary-spanning token to the suffix."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    length = next((index for index, (_, end) in enumerate(encoded["offset_mapping"]) if end > boundary),
                  len(encoded["input_ids"]))
    if not 0 < length < len(encoded["input_ids"]):
        raise ValueError("The document and question must both contain tokens")
    return encoded["input_ids"], length


def cache_from_pairs(config, kv, *, read_only=False):
    from transformers import DynamicCache
    from transformers.cache_utils import DynamicLayer

    class ReadOnlyCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            layer = self.layers[layer_idx]
            return layer.keys, layer.values

    cache = (ReadOnlyCache if read_only else DynamicCache)(config=config)
    for layer, (keys, values, *_) in zip(cache.layers, kv, strict=True):
        if type(layer) is DynamicLayer:
            # The full-attention layer can adopt the tensors without concatenating with empty buffers.
            layer.lazy_initialization(keys)
            layer.keys, layer.values = keys, values
        else:
            layer.update(keys, values)
    return cache


def measure_cache(kv, config, context_length):
    """Validate the cache contract and report visible and allocated slot fractions."""
    if len(kv) != config.num_hidden_layers:
        raise ValueError(f"Expected {config.num_hidden_layers} restored layers, got {len(kv)}")
    heads = config.num_key_value_heads
    visible = physical = 0
    for index, layer in enumerate(kv):
        if len(layer) not in (2, 3):
            raise ValueError(f"Layer {index} must return K/V and an optional mask")
        keys, values, *masks = layer
        length = keys.size(-2) if keys.ndim == 4 else 0
        if (keys.shape != (1, heads, length, config.head_dim) or keys.shape != values.shape
                or keys.dtype != torch.bfloat16 or values.dtype != torch.bfloat16
                or keys.device != values.device or not 1 <= length <= context_length):
            raise ValueError(f"Invalid restored K/V at layer {index}")
        physical += heads * length
        if masks:
            mask = masks[0]
            if mask.shape != keys.shape[:-1] or mask.dtype != torch.bool or mask.device != keys.device:
                raise ValueError(f"Invalid restored attention mask at layer {index}")
            visible += int(mask.sum().item())
        else:
            visible += heads * length
    original = config.num_hidden_layers * heads * context_length
    return visible / original, physical / original


def _set_attention_mask(mask):
    def hook(_module, args, kwargs):
        kwargs["attention_mask"] = mask
        return args, kwargs
    return hook


@contextmanager
def decoding_cache(model, kv, append, *, query_length=1, read_only=False):
    """Install per-layer attention masks when Qwen's shared causal mask cannot represent the cache."""
    cache = cache_from_pairs(model.config, kv, read_only=read_only)
    with ExitStack() as hooks:
        for layer, (keys, _, *masks) in zip(model.model.layers, kv, strict=True):
            if not masks and query_length == 1:
                continue
            attention = layer.self_attn
            length = keys.size(-2)
            # SDPA slices to the live length and its CUDA kernel requires an aligned row stride.
            stride = (length + append + 7) // 8 * 8
            heads = model.config.num_attention_heads if masks else 1
            bias = torch.zeros((1, heads, query_length, stride), dtype=model.dtype, device=keys.device)
            if masks:
                visible = masks[0].repeat_interleave(attention.num_key_value_groups, dim=1).unsqueeze(2)
                bias[..., :length].masked_fill_(~visible, -torch.inf)
            if query_length > 1:
                future = torch.ones((query_length, query_length), dtype=torch.bool, device=keys.device).triu_(1)
                bias[..., length:length + query_length].masked_fill_(future, -torch.inf)
            handle = attention.register_forward_pre_hook(_set_attention_mask(bias), with_kwargs=True)
            hooks.callback(handle.remove)
        yield cache


def greedy(model, seed, kv, limit, *, position_start, replay_prompt=True):
    """Generate from a restored prompt. position_start is the logical position of the first answer token."""
    def predict(token, cache, position):
        output = model(input_ids=token, position_ids=torch.full_like(token, position), past_key_values=cache,
                       attention_mask={"full_attention": None}, use_cache=True, logits_to_keep=1)
        return output.logits[:, -1:].argmax(dim=-1).to(token.device)

    if replay_prompt:
        # The restored cache already represents the whole prompt, including any repeated slots.
        with decoding_cache(model, kv, 0, read_only=True) as cache:
            seed = predict(seed, cache, position_start - 1)
        del cache
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    tokens = []
    with decoding_cache(model, kv, limit) as cache:
        kv.clear()
        for step in range(limit):
            if step or not replay_prompt:
                seed = predict(seed, cache, position_start + step - int(replay_prompt))
            token = seed.item()
            if token in stop_ids:
                break
            tokens.append(token)
    return tokens


def greedy_after_question(model, question, kv, limit, *, context_length):
    """Append the unseen question and generate from its last position's logits."""
    cache = cache_from_pairs(model.config, kv)
    kv.clear()
    position = context_length + question.size(-1)
    positions = torch.arange(context_length, position, device=question.device).unsqueeze(0)
    logits = model(input_ids=question, position_ids=positions, past_key_values=cache,
                   use_cache=True, logits_to_keep=1).logits
    seed = logits[:, -1:].argmax(dim=-1).to(question.device)
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    tokens = []
    for step in range(limit):
        token = seed.item()
        if token in stop_ids:
            break
        tokens.append(token)
        if step + 1 < limit:
            logits = model(input_ids=seed, position_ids=torch.full_like(seed, position + step),
                           past_key_values=cache, attention_mask={"full_attention": None},
                           use_cache=True, logits_to_keep=1).logits
            seed = logits[:, -1:].argmax(dim=-1).to(question.device)
    return tokens


def grouped_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Run Qwen GQA without allocating a copy of the full KV cache per query group."""
    batch, query_heads, steps, width = query.shape
    group_shape = (key.size(1), module.num_key_value_groups)
    queries = query.unflatten(1, group_shape)
    mask = attention_mask
    if mask is not None:
        length = key.size(-2)
        mask = mask[..., :length]
        if mask.stride(-2) % 8:
            mask = torch.nn.functional.pad(mask, (0, -length % 8))[..., :length]
        if mask.size(1) == query_heads:
            mask = mask.unflatten(1, group_shape)

    def attend(query_rows, bias, causal=False):
        return torch.nn.functional.scaled_dot_product_attention(
            query_rows, key, value, attn_mask=bias, dropout_p=dropout, scale=scaling, is_causal=causal,
        )

    if steps == 1:
        if mask is not None and mask.ndim == 5:
            mask = mask.squeeze(-2)
        output = attend(queries.squeeze(-2), mask)
        return output.reshape(batch, 1, query_heads, width), None

    causal = mask is None and kwargs.get("is_causal", module.is_causal)
    values = [attend(rows, mask[:, :, index] if mask is not None and mask.ndim == 5 else mask, causal)
              for index, rows in enumerate(queries.unbind(2))]
    output = torch.stack(values, dim=2).flatten(1, 2).transpose(1, 2).contiguous()
    return output, None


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
        logits_device = int(getattr(args, "last_gpu_logits", False))
        device_map = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": logits_device,
                      "lm_head": logits_device}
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
    attention = "sdpa"
    if getattr(args, "grouped_attention", False):
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, ALL_MASK_ATTENTION_FUNCTIONS

        attention = "benchmark_grouped_sdpa"
        AttentionInterface.register(attention, grouped_sdpa)
        AttentionMaskInterface.register(attention, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation=attention, local_files_only=True, **placement,
    ).eval()
    devices = sorted(
        {weight.device for weight in model.parameters() if weight.is_cuda},
        key=lambda device: device.index,
    )
    synchronize(*devices)
    layer_devices = Counter(str(layer.self_attn.q_proj.weight.device) for layer in model.model.layers)
    print(f"Loaded {dtype} model in {time.perf_counter() - start:.2f}s", flush=True)
    print(f"Decoder layers by device: {dict(layer_devices)}", flush=True)
    print(f"Model parameter devices: {sorted({str(weight.device) for weight in model.parameters()})}, "
          f"attention: {attention}", flush=True)
    return model, tokenizer, devices


def cast_cache(kv, dtype, devices=None):
    # Convert a layer at a time to keep only one full cache live.
    for index, (keys, values, *masks) in enumerate(kv):
        device = keys.device if devices is None else devices[index]
        kv[index] = (keys.to(device=device, dtype=dtype), values.to(device=device, dtype=dtype),
                     *(mask.to(device=device) for mask in masks))


def decoder_devices(model):
    first = model.get_input_embeddings().weight.device
    # Accelerate executes a CPU-offloaded layer with meta weights on the input device.
    devices = [layer.self_attn.q_proj.weight.device for layer in model.model.layers]
    return [first if device.type == "meta" else device for device in devices]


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
            kv, queries = prefill(model, prompt, encoder.query_window, args.prefill_chunk_size)
            cast_cache(kv, torch.bfloat16)
            queries = [query.to(dtype=torch.bfloat16) for query in queries]
            synchronize(*devices)
            prefill_seconds = time.perf_counter() - start
            raw_size = sum(tensor.nbytes for layer in kv for tensor in layer)
            results = []
            info = {
                "input_ids": prompt,
                "context_length": prompt.size(-1),
                "query_window": queries[0].size(-2),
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
            baseline = greedy(model, prompt[:, -1:], kv, args.max_new_tokens, position_start=length)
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
            tokens = greedy(model, seed, restored, args.max_new_tokens, position_start=case["length"])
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
    parser.add_argument("--max-new-tokens", type=int, default=8, help="Local limit for catalogue answers (default: 8)")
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
