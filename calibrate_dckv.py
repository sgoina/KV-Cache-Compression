"""Fit the DCKV dictionary from independent public-text Qwen3 prefills."""

import argparse
import importlib.util
from pathlib import Path
import random
from time import perf_counter

import torch

from benchmark import load_model, prefill, synchronize
from calibrate_transform import SEGMENTS, prepare_documents


PACKAGE = Path(__file__).with_name("submissions") / "dckv-autocache-100x" / "compress.py"
SPEC = importlib.util.spec_from_file_location("dckv_asset_codec", PACKAGE)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


def record_passage(seed):
    """Independent calibration text with structured records and varied identifiers."""
    rng = random.Random(seed)
    subjects = ("water level", "dispatch signal", "humidity", "cargo load", "sample count", "wind reading")
    rows = []
    for number in range(192):
        subject = rng.choice(subjects)
        location = f"site {rng.randrange(10, 99)}-{rng.choice('ABCDEFGH')}"
        value = rng.randrange(1000, 10000000)
        rows.append(f"Record {number + 1} documents {subject} at {location}. The recorded value was {value}. "
                    f"The record was inspected during shift {rng.randrange(1, 8)}.")
    return "\n".join(rows)


def passages(tokenizer, documents):
    for name, offset, length in SEGMENTS:
        tokens = tokenizer.encode(documents[name], add_special_tokens=False)[offset:offset + min(length, 4608)]
        if len(tokens) < 4096:
            raise ValueError(f"Calibration passage {name} is too short")
        yield name, tokens
    for seed in (6719, 7719, 8719, 9719):
        text = tokenizer.apply_chat_template([{"role": "user", "content": record_passage(seed)}],
                                             tokenize=False, add_generation_prompt=False, enable_thinking=False)
        tokens = tokenizer.encode(text, add_special_tokens=False)[:4608]
        yield f"independent records {seed}", tokens


@torch.inference_mode()
def collect(args):
    documents = prepare_documents(args.data)
    model, tokenizer, devices = load_model(args)
    config = model.config
    device = model.get_input_embeddings().weight.device
    frequency = config.rope_theta ** (-torch.arange(0, config.head_dim, 2).float() / config.head_dim)
    count = config.num_hidden_layers // args.group_layers
    samples = [[] for _ in range(count)]
    for name, ids in passages(tokenizer, documents):
        start = perf_counter()
        prompt = torch.tensor([ids], device=device)
        kv, _ = prefill(model, prompt, 1, args.prefill_chunk_size, preallocate=True)
        for group, first in enumerate(range(0, len(kv), args.group_layers)):
            layers = kv[first:first + args.group_layers]
            target = layers[0][0].device
            positions = torch.arange(codec.SINKS, len(ids), args.sample_stride, device=target)
            rows = codec.cache_rows(layers, positions, frequency)
            rows.sub_(rows.mean(dim=0, dtype=torch.float32).half())
            samples[group].append(rows.cpu())
        del kv
        synchronize(*devices)
        print(f"{name}: prefill {len(ids)} tokens, {perf_counter() - start:.2f}s", flush=True)
    header = {"layers": config.num_hidden_layers, "heads": config.num_key_value_heads, "width": config.head_dim}
    return samples, header


def principal_components(matrix, rank):
    width = min(rank + 24, *matrix.shape)
    generator = torch.Generator(device=matrix.device).manual_seed(8731)
    sketch = torch.randn((matrix.size(1), width), dtype=matrix.dtype, device=matrix.device, generator=generator)
    left = torch.linalg.qr((matrix @ sketch).float(), mode="reduced").Q.half()
    right = torch.linalg.qr((matrix.mT @ left).float(), mode="reduced").Q.half()
    projected = (matrix @ right).float()
    _, vectors = torch.linalg.eigh(projected.mT @ projected)
    return (vectors[:, -rank:].flip(1).mT.half() @ right.mT).contiguous()


@torch.inference_mode()
def fit(samples, header, args):
    groups = []
    for index, parts in enumerate(samples):
        start = perf_counter()
        matrix = torch.cat(parts).to(args.basis_device)
        variance = matrix[::2].float().square().mean(dim=0).clamp_min_(1e-8)
        head_rms = variance.view(-1, header["width"]).mean(dim=1, keepdim=True).sqrt_()
        scale = variance.sqrt_().view(-1, header["width"]).mul_(head_rms).sqrt_().flatten().half()
        matrix.div_(scale)
        basis = principal_components(matrix, args.dictionary_rank)
        codes, steps = codec.pack_basis(basis)
        sample = matrix[::8].contiguous()
        restored = codes.to(matrix.device).half() * steps.to(matrix.device)
        coefficients = sample @ restored.mT
        total_energy = torch.linalg.vector_norm(sample, dtype=torch.float32).square()
        represented = coefficients.float().square().sum(dim=0).cumsum(dim=0) / total_energy
        print(f"group {index}: {matrix.size(0)} rows, "
              f"energy r512={represented[min(511, basis.size(0) - 1)].item():.3%}, "
              f"r{basis.size(0)}={represented[-1].item():.3%}, {perf_counter() - start:.2f}s", flush=True)
        groups.append({"basis": (codes, steps), "scale": scale.cpu()})
        del matrix, basis, sample, restored, coefficients
    return dict(version=codec.ASSET_VERSION, group_layers=args.group_layers, groups=groups, **header)


def save(asset, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(asset, temporary)
    size = temporary.stat().st_size
    if size > 100 * 1024**2:
        temporary.unlink()
        raise ValueError("Dictionary asset exceeds 100 MiB")
    temporary.replace(path)
    print(f"{path}: {size} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dictionary-rank", type=int, default=1024)
    parser.add_argument("--group-layers", type=int, default=6)
    parser.add_argument("--sample-stride", type=int, default=2)
    parser.add_argument("--prefill-chunk-size", type=int, default=1536)
    parser.add_argument("--first-gpu-layers", type=int, default=18)
    parser.add_argument("--basis-device", default="cuda:0")
    parser.set_defaults(device="cuda", model_dtype="auto", gpu_memory=None,
                        last_gpu_logits=True, grouped_attention=True)
    args = parser.parse_args()
    if args.group_layers < 1 or 36 % args.group_layers or args.sample_stride < 1:
        parser.error("Layer groups must divide the model and the sampling stride must be positive")
    samples, header = collect(args)
    torch.cuda.empty_cache()
    save(fit(samples, header, args), args.output)


if __name__ == "__main__":
    main()
