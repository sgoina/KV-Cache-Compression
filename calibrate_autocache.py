"""Calibrate AutoCache's fixed PCA dictionary and K/V sensitivity from public text."""

import argparse
import importlib.util
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.nn.functional as F

from benchmark import cache_from_pairs, load_model, prefill
from calibrate_transform import SEGMENTS, prepare_documents


PACKAGE = Path(__file__).with_name("submissions") / "autocache-50-70x" / "compress.py"
SPEC = importlib.util.spec_from_file_location("autocache_codec", PACKAGE)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


def structured_passage(seed):
    rng = random.Random(seed)
    stations = ("Maple", "West", "Mariner", "Warren", "Granite", "Orchard", "Elm")
    headings = ("sampling log", "cargo manifest", "yard inspection", "inventory receipt")
    lines = []
    for i in range(230):
        label = f"{rng.choice('CDJKLMNSTV')}{rng.randrange(100, 999)}-{i + 1:03d}"
        station = rng.choice(stations)
        manifest = rng.choice(headings)
        amount = rng.randrange(999, 9999999)
        lines.append(f"The {manifest} from {station} lists reference {label} with quantity {amount}. "
                     f"An independent review assigned it grade {rng.randrange(1, 8)}.")
    return "\n".join(lines)


def passages(tokenizer, documents):
    tokenized = {name: tokenizer.encode(text, add_special_tokens=False, verbose=False)
                 for name, text in documents.items()}
    for name, start, length in SEGMENTS:
        window = tokenized[name][start:start + min(length, 6144) + 48]
        if len(window) < 4144:
            raise ValueError(f"Calibration window {name} is too short")
        yield f"{name}@{start}", window[:-48], window[-48:]
    for seed in (473, 1387, 4421):
        text = structured_passage(seed)
        tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)[:6192]
        yield f"independent records {seed}", tokens[:-48], tokens[-48:]


def sensitivity(args, model, source):
    """Estimate diagonal logit sensitivity from sampled continuation gradients."""
    device = model.get_input_embeddings().weight.device
    measured = []
    for name, prefix, suffix in source:
        now = perf_counter()
        prefix = prefix[-3072:]
        prompt = torch.tensor([prefix], device=device)
        query = torch.tensor([suffix], device=device)
        positions = torch.arange(prompt.size(1), prompt.size(1) + query.size(1), device=device)[None]
        with torch.no_grad():
            cache, _ = prefill(model, prompt, 1, args.prefill_chunk_size, preallocate=True)
        cache = [tuple(tensor.bfloat16().to(model.dtype).detach().requires_grad_() for tensor in pair)
                 for pair in cache]
        weights = model(input_ids=query, position_ids=positions, past_key_values=cache_from_pairs(model.config, cache),
                        use_cache=True).logits.float().flatten(0, 1)
        random_state = torch.Generator(device=weights.device).manual_seed(4281 + len(measured))
        labels = torch.multinomial(weights.detach().softmax(-1), 1, generator=random_state).flatten()
        loss = F.cross_entropy(weights, labels, reduction="sum")
        leaves = [tensor for pair in cache for tensor in pair]
        gradients = torch.autograd.grad(loss, leaves)
        values = []
        for tensor, gradient in zip(leaves, gradients, strict=True):
            sampled = tensor[0, :, ::8].detach().float()
            variance = sampled.sub_(sampled.mean(dim=-2, keepdim=True)).square().mean(dim=(1, 2))
            response = gradient[0].float().square().mean(dim=(1, 2)) * variance
            values.append(response.cpu())
        measured.append(torch.stack(values).view(model.config.num_hidden_layers, 2, -1))
        del cache, weights, loss, gradients, leaves
        print(f"Sensitivity {name}: {perf_counter() - now:.2f}s", flush=True)
    sensitivity = torch.stack(measured).clamp_min_(1e-12).log_().mean(0).exp_()
    gains = (sensitivity / sensitivity.median()).pow_(0.20).clamp_(0.60, 1.65)
    gains.div_(gains.square().mean().sqrt())
    print("K and V sensitivity gains by layer")
    for first, heads in enumerate(gains.mean(-1), 1):
        print(f"Layer {first:02d} K {heads[0]:.4f} V {heads[1]:.4f}")
    return gains


@torch.inference_mode()
def collect(args, model, source, gains):
    config = model.config
    device = model.get_input_embeddings().weight.device
    frequencies = config.rope_theta ** (-torch.arange(0, config.head_dim, 2).float() / config.head_dim)
    samples = [[] for _ in range(config.num_hidden_layers // args.group_size)]
    for name, prefix, _ in source:
        now = perf_counter()
        prompt = torch.tensor([prefix], device=device)
        cache, _ = prefill(model, prompt, 1, args.prefill_chunk_size, preallocate=True)
        for group_index, first in enumerate(range(0, len(cache), args.group_size)):
            group = cache[first:first + args.group_size]
            use_device = group[0][0].device
            original = [tuple(tensor.bfloat16() for tensor in pair) for pair in group]
            positions = torch.arange(codec.SINKS, len(prefix), args.sample_stride, device=use_device)
            rows = codec.cache_rows(original, positions, frequencies)
            rows[:, :, 0].div_(codec.key_norms(rows))
            rows, _, _ = codec.standardize(rows, gains[first:first + len(group)].to(use_device))
            samples[group_index].append(rows.cpu())
        del cache
        print(f"Dictionary {name}: {len(prefix)} tokens, {perf_counter() - now:.2f}s", flush=True)
    return samples


def _principal_directions(rows, rank):
    width = min(rank + 32, *rows.shape)
    rng = torch.Generator(device=rows.device).manual_seed(82435)
    probes = torch.randn((rows.size(1), width), generator=rng, dtype=rows.dtype, device=rows.device)
    left = torch.linalg.qr((rows @ probes).float(), mode="reduced").Q.half()
    right = torch.linalg.qr((rows.mT @ left).float(), mode="reduced").Q.half()
    projected = (rows @ right).float()
    _, principal = torch.linalg.eigh(projected.mT @ projected)
    return (principal[:, -rank:].flip(1).mT.half() @ right.mT).contiguous()


@torch.inference_mode()
def fit(samples, args):
    dictionary = []
    for group, corpus in enumerate(samples):
        now = perf_counter()
        rows = torch.cat(corpus).to(args.fit_device)
        basis = _principal_directions(rows, args.rank)
        pack = codec.pack_basis(basis)
        probe = rows[::8].contiguous()
        directions = probe @ codec._basis(pack, probe.device).mT
        energy = directions.float().square().sum() / probe.float().square().sum()
        dictionary.append(pack)
        print(f"Group {group + 1}: {rows.size(0)} rows, r={args.rank}, "
              f"energy {energy.item():.2%}, {perf_counter() - now:.2f}s", flush=True)
    return dictionary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--rank", type=int, default=1280)
    parser.add_argument("--sample-stride", type=int, default=2)
    parser.add_argument("--prefill-chunk-size", type=int, default=1536)
    parser.add_argument("--first-gpu-layers", type=int, default=18)
    parser.add_argument("--fit-device", default="cuda:0")
    parser.set_defaults(device="cuda", grouped_attention=True, last_gpu_logits=True,
                        model_dtype="auto", gpu_memory=None)
    args = parser.parse_args()
    if (args.group_size < 1 or 36 % args.group_size or args.rank < 64 or args.rank % 2
            or args.rank > 1344 or args.sample_stride < 1):
        parser.error("Use a layer group dividing 36, an even rank of 64–1344, and a positive sample stride")
    docs = prepare_documents(args.data)
    model, tokenizer, _ = load_model(args)
    model.requires_grad_(False)
    source = list(passages(tokenizer, docs))
    gains = sensitivity(args, model, source[::2])
    samples = collect(args, model, source, gains)
    config = model.config
    del model
    torch.cuda.empty_cache()
    asset = dict(version=codec.ASSET_VERSION, layers=config.num_hidden_layers,
                 heads=config.num_key_value_heads, width=config.head_dim, group_size=args.group_size,
                 sensitivity=gains, groups=fit(samples, args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save(asset, temporary)
    size = temporary.stat().st_size
    if size > 100 * 1024**2:
        temporary.unlink()
        raise ValueError("Dictionary exceeds the 100 MiB asset limit")
    temporary.replace(args.output)
    print(f"{args.output}: {size} bytes", flush=True)


if __name__ == "__main__":
    main()
