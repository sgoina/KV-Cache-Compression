"""Distill a quantized linear KV codec through frozen Qwen3 continuation logits."""

import argparse
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.nn.functional as F

from benchmark import cache_from_pairs, load_model, prefill, tokenize_with_context_boundary
from calibrate_dckv import codec, save
from calibrate_transform import prepare_documents


def records(tokenizer, seed):
    rng = random.Random(seed)
    labels, lines = {}, []
    for ordinal in range(160):
        label = f"{rng.choice('BCDFGHJKLMNPRSTV')}{ordinal:03d}"
        amount = rng.randrange(10000, 9_999_999)
        labels[label] = amount
        depot = rng.choice(("Glendale", "Fairview", "Cedar", "Birchwood", "Ridgeway"))
        lines.append(f"Receipt {label} was processed in {depot}. Its verified quantity is {amount}. "
                     f"The inspection class for this receipt is {rng.randrange(1, 6)}.")
    document = "\n".join(lines)
    chosen = [list(labels)[rng.randrange(8, 68)] for _ in range(2)]
    query = f"\n\nRead the receipts above. Which quantities were verified for {chosen[0]} and {chosen[1]}?"
    answer = ", ".join(f"{label}: {labels[label]}" for label in chosen)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": document + query}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids, boundary = tokenize_with_context_boundary(tokenizer, prompt + answer, prompt.index(document) + len(document))
    return ids[:boundary], ids[boundary:]


def examples(tokenizer, documents, steps, prefix, seed):
    sampled = random.Random(seed)
    titles = tuple(documents)
    tokenized = [tokenizer.encode(documents[name], add_special_tokens=False, verbose=False) for name in titles]
    for index in range(steps):
        if index % 3 == 1:
            context, continuation = records(tokenizer, seed + index)
            yield "records", context[:prefix - 96] + context[-96:], continuation
        else:
            book = index % len(titles)
            ids = tokenized[book]
            offset = sampled.randrange(2048, len(ids) - prefix - 65)
            yield titles[book], ids[offset:offset + prefix], ids[offset + prefix:offset + prefix + 64]


def fake_int8(weight):
    with torch.no_grad():
        scale = weight.abs().amax(dim=-1, keepdim=True).div_(127).clamp_min_(1e-6).half()
        rounded = weight.div(scale).round_().clamp_(-127, 127).mul_(scale)
    return (weight + (rounded - weight).detach()).half()


class Group(torch.nn.Module):
    def __init__(self, asset, rank, device):
        super().__init__()
        basis = codec._basis(asset["basis"], device)[:rank].float().contiguous()
        self.analysis = torch.nn.Parameter(basis.clone())
        self.synthesis = torch.nn.Parameter(basis.clone())
        self.register_buffer("scale", asset["scale"].to(device))

    def forward(self, matrix, context, budget):
        mean = matrix.mean(0, dtype=torch.float32).half()
        normalized = matrix.sub(mean).div_(self.scale)
        latent = normalized @ fake_int8(self.analysis).mT
        order, repeated, gains = context
        with torch.no_grad():
            scale = latent[::4].float().square().mean(0).clamp_min_(1e-6).pow_(0.18).half()
            codes = latent.index_select(0, order).mul_(gains).mT.contiguous().float().div_(scale[:, None])
            payload, symbols = codec._encode_coefficients(codes, repeated, budget)
            rounded = codec._latent_rows(symbols, payload[0], scale, context)
        approximate = (latent + (rounded - latent).detach()) @ fake_int8(self.synthesis)
        error = approximate.float() - normalized.float()
        # Preserve the global offset used by the deployed reconstruction.
        approx = approximate - error.detach().mean(0).half()
        loss = error[::8].square().mean()
        return approx.mul(self.scale).add_(mean), loss, payload[-1].nbytes

    def export(self):
        return {"basis": codec.pack_basis(self.analysis.detach()),
                "synthesis": codec.pack_basis(self.synthesis.detach()), "scale": self.scale.cpu()}


def forward_suffix(model, suffix, positions, cache):
    result = model(input_ids=suffix, position_ids=positions, past_key_values=cache_from_pairs(model.config, cache),
                   use_cache=True)
    return result.logits.float()


def train(args, asset, model, tokenizer, documents):
    model.requires_grad_(False)
    config = model.config
    group_layers = asset["group_layers"]
    heads, width = config.num_key_value_heads, config.head_dim
    input_device = model.get_input_embeddings().weight.device
    frequency = config.rope_theta ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
    groups = torch.nn.ModuleList([
        Group(entry, args.rank, model.model.layers[i * group_layers].self_attn.k_proj.weight.device)
        for i, entry in enumerate(asset["groups"])
    ])
    optimizer = torch.optim.AdamW(groups.parameters(), lr=args.learning_rate, weight_decay=0.0)
    for step, (name, prefix_ids, continuation) in enumerate(examples(tokenizer, documents, args.steps,
                                                                     args.prefix, args.seed), 1):
        now = perf_counter()
        prompt = torch.tensor([prefix_ids], device=input_device)
        suffix = torch.tensor([continuation[:96]], device=input_device)
        length = prompt.size(-1)
        positions = torch.arange(length, length + suffix.size(-1), device=input_device)[None]
        with torch.no_grad():
            original, _ = prefill(model, prompt, 1, args.prefill_chunk_size, preallocate=True)
            original = [tuple(tensor.bfloat16().to(model.dtype) for tensor in pair) for pair in original]
            teacher = forward_suffix(model, suffix, positions, original).softmax(-1)
            context_payload = codec._context(prompt, length)
        reconstructed, errors = [], []
        coefficient_bytes = 0
        for group_index, group in enumerate(groups):
            first = group_index * group_layers
            layers = original[first:first + group_layers]
            device = group.analysis.device
            span = torch.arange(codec.SINKS, length, device=device)
            context = codec._context_tensors(context_payload, span.numel(), device)
            budget = heads * width * group_layers * 4 * (length / args.ratio - codec.SINKS)
            allowance = int(budget * (1 - codec.KVCompressor.patch_share))
            matrix = codec.cache_rows(layers, span, frequency)
            restored, error, amount = group(matrix, context, allowance)
            coefficient_bytes += amount
            errors.append(error.to(device=teacher.device))
            cos, sin = codec.rope(frequency, span)
            features = restored.view(span.numel(), group_layers, 2, heads, width).permute(1, 2, 3, 0, 4)
            for (source_key, source_value), (key, value) in zip(layers, features, strict=True):
                keys = codec.rotate(key, cos, sin).unsqueeze(0).to(source_key)
                reconstructed.append((torch.cat((source_key[..., :codec.SINKS, :], keys), dim=-2),
                                      torch.cat((source_value[..., :codec.SINKS, :], value.unsqueeze(0).to(source_value)), dim=-2)))
        logits = forward_suffix(model, suffix, positions, reconstructed)
        divergence = F.kl_div(logits.log_softmax(-1), teacher, reduction="sum") / suffix.size(-1)
        mse = torch.stack(errors).mean()
        loss = divergence + 0.06 * mse
        if not torch.isfinite(loss).item():
            raise ValueError(f"Non-finite distillation loss in step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(groups.parameters(), 0.5)
        optimizer.step()
        print(f"step {step:02d} {name}: T={length}, KL={divergence.item():.5f}, MSE={mse.item():.5f}, "
              f"coefficients={coefficient_bytes / length:.1f} B/token, {perf_counter() - now:.2f}s", flush=True)
    return dict(asset, groups=[group.export() for group in groups])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--rank", type=int, default=640)
    parser.add_argument("--ratio", type=float, default=100.0)
    parser.add_argument("--prefix", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=502017)
    parser.add_argument("--prefill-chunk-size", type=int, default=1536)
    parser.add_argument("--first-gpu-layers", type=int, default=18)
    parser.set_defaults(device="cuda", model_dtype="auto", gpu_memory=None,
                        last_gpu_logits=True, grouped_attention=True)
    args = parser.parse_args()
    asset = torch.load(args.initial, map_location="cpu", weights_only=True)
    if args.steps < 1 or not 32 <= args.rank <= 700 or args.prefix < 1024:
        parser.error("Use a positive step count, a rank of 32–700 and a prefix of at least 1024")
    model, tokenizer, _ = load_model(args)
    documents = prepare_documents(args.data)
    save(train(args, asset, model, tokenizer, documents), args.output)


if __name__ == "__main__":
    main()
