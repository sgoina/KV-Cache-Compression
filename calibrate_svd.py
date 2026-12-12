"""Fit joint PCA dictionaries on public Qwen3-8B prefills."""

import argparse
from pathlib import Path
import time

import torch

from benchmark import load_model, prefill, synchronize
from calibrate_transform import SEGMENTS, prepare_documents
from compress import _center_blocks, _pack_basis, _rotate_keys


@torch.inference_mode()
def collect_samples(args):
    documents = prepare_documents(args.data)
    model, tokenizer, devices = load_model(args)
    config = model.config
    device = model.get_input_embeddings().weight.device
    inv_freq = config.rope_theta ** (-torch.arange(0, config.head_dim, 2).float() / config.head_dim)
    layers = [[] for _ in model.model.layers]
    for name, offset, length in SEGMENTS:
        ids = tokenizer.encode(documents[name], add_special_tokens=False)[offset:offset + length]
        if len(ids) != length:
            raise ValueError(f"Expected {length} tokens from {name}")
        start = time.perf_counter()
        kv, _ = prefill(model, torch.tensor([ids], device=device), 1, args.prefill_chunk_size)
        phases = torch.arange(4, length - 64, dtype=torch.float32)[:, None] * inv_freq
        rotations = {keys.device: (phases.cos().to(keys.device), phases.sin().to(keys.device)) for keys, _ in kv}
        for index, (keys, values) in enumerate(kv):
            cos, sin = rotations[keys.device]
            keys = _rotate_keys(keys[0, :, 4:-64], cos, -sin).half()
            values = values[0, :, 4:-64].half()
            layers[index].append(tuple(_center_blocks(x)[0][:, ::4].cpu() for x in (keys, values)))
        del kv
        synchronize(*devices)
        print(f"{name} offset={offset} length={length} prefill={time.perf_counter() - start:.3f}s", flush=True)
    data = {
        "num_layers": config.num_hidden_layers, "num_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "samples": [tuple(torch.cat(parts, dim=1) for parts in zip(*layer, strict=True)) for layer in layers],
    }
    args.samples.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, args.samples)
    return data


def join_samples(samples, component, head_group, device):
    return torch.cat([
        layer[component].to(device).unflatten(0, (-1, head_group)).transpose(1, 2).flatten(-2)
        for layer in samples
    ], dim=-1).float()


@torch.inference_mode()
def fit_component(samples, component, head_group, rank, device):
    features = join_samples(samples, component, head_group, device)
    features.sub_(features.mean(dim=-2, keepdim=True))
    cov = (features.mT @ features).div_(features.size(-2))
    del features
    scale = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).pow_(0.25)
    cov.div_(scale.unsqueeze(-1)).div_(scale.unsqueeze(-2))
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    basis = eigenvectors[..., -rank:].flip(-1).contiguous()
    packed, step = _pack_basis(basis)
    energy = eigenvalues.flip(-1).clamp_min_(0).cumsum(-1)
    energy /= energy[..., -1:].clone().clamp_min(1e-8)
    ranks = sorted({rank, *(fraction for fraction in (256, 384, 512, 640, 768, 896) if fraction < rank)})
    retained = " ".join(f"r{k}={energy[:, k - 1].mean().item():.2%}" for k in ranks)
    print(f"  {'Value' if component else 'Key'} normalized energy {retained}", flush=True)
    return scale.cpu().half(), packed.cpu(), step.cpu()


def fit_assets(data, args):
    groups = []
    samples = data["samples"]
    # This span is a feature join across adjacent layers and multiple KV heads.
    for first in range(0, len(samples), args.layers):
        layers = samples[first:first + args.layers]
        print(f"Layers {first}–{first + len(layers) - 1}", flush=True)
        groups.append(tuple(fit_component(layers, component, args.heads, rank, args.basis_device)
                            for component, rank in enumerate((args.key_rank, args.value_rank))))
    header = {name: data[name] for name in ("head_dim", "num_layers", "num_heads")}
    asset = dict(version=2, layer_group=args.layers, head_group=args.heads, groups=groups, **header)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save(asset, temporary)
    size = temporary.stat().st_size
    if size > 100 * 1024**2:
        temporary.unlink()
        raise ValueError("Projection asset exceeds 100 MiB")
    temporary.replace(args.output)
    print(f"{args.output}: {size} bytes, {samples[0][0].size(1)} public-text samples per layer", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, default=Path(".cache/transform-data"))
    parser.add_argument("--samples", type=Path, default=Path(".cache/vector-samples.pt"))
    parser.add_argument("--output", type=Path, default=Path(".cache/svd-assets.pt"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--basis-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-memory", default="10GiB")
    parser.add_argument("--cpu-memory", default="12GiB")
    parser.add_argument("--model-dtype", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--key-rank", type=int, default=896)
    parser.add_argument("--value-rank", type=int, default=1024)
    args = parser.parse_args()
    if min(args.heads, args.layers) < 1 or args.key_rank % 8 or args.value_rank % 8:
        parser.error("Group sizes must be positive and ranks must be multiples of eight")
    data = (torch.load(args.samples, mmap=True, map_location="cpu", weights_only=True)
            if args.samples.exists() else collect_samples(args))
    if data["num_heads"] % args.heads or data["num_layers"] % args.layers:
        parser.error("Head and layer group sizes must divide their respective model counts")
    width = args.layers * args.heads * data["head_dim"]
    if not 8 <= min(args.key_rank, args.value_rank) <= max(args.key_rank, args.value_rank) <= width:
        parser.error(f"Both ranks must be between 8 and {width}")
    fit_assets(data, args)


if __name__ == "__main__":
    main()
