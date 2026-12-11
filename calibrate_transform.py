"""Fit a fixed cross-layer PCA basis using public text and the local Qwen3-8B."""

import argparse
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import torch

from benchmark import load_model, prefill, synchronize
from compress import _rotate_keys


GROUP_SIZE = 4
SOURCES = {
    "austen.txt": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
    "darwin.txt": "https://www.gutenberg.org/cache/epub/1228/pg1228.txt",
    "melville.txt": "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
    "argparse.py.txt": "https://raw.githubusercontent.com/python/cpython/v3.13.5/Lib/argparse.py",
    "han.txt": "https://www.gutenberg.org/cache/epub/23950/pg23950.txt",
}
SEGMENTS = (
    ("austen.txt", 2048, 4096),
    ("darwin.txt", 4096, 8192),
    ("melville.txt", 8192, 6144),
    ("argparse.py.txt", 2048, 6144),
    ("han.txt", 8192, 6144),
    ("darwin.txt", 24576, 8192),
)


def prepare_documents(directory):
    directory.mkdir(parents=True, exist_ok=True)
    documents = {}
    for name, url in SOURCES.items():
        path = directory / name
        if not path.exists():
            request = Request(url, headers={"User-Agent": "KV-Cache-Compression calibration"})
            with urlopen(request, timeout=45) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        print(f"{name}: sha256={hashlib.sha256(data).hexdigest()} {url}", flush=True)
        documents[name] = data.decode("utf-8-sig")
    return documents


def covariance(kv, layer_start, component, cos, sin):
    # Center each document independently, like the encoder.
    device = kv[layer_start][component].device
    middle = [layer[component][..., 16:-32, :].to(device)
              for layer in kv[layer_start:layer_start + GROUP_SIZE]]
    if component == 0:
        cos, sin = cos.to(device), sin.to(device)
        middle = [_rotate_keys(keys, cos, -sin) for keys in middle]
    features = torch.cat(middle, dim=-1).float()
    features.sub_(features.mean(dim=-2, keepdim=True))
    return (features.mT @ features).squeeze(0).cpu()


@torch.inference_mode()
def estimate_covariances(args, documents):
    settings = SimpleNamespace(
        model=args.model, device="cuda", gpu_memory=args.gpu_memory,
        cpu_memory="12GiB", model_dtype="auto",
    )
    model, tokenizer, devices = load_model(settings)
    config = model.config
    device = model.model.embed_tokens.weight.device
    inv_freq = config.rope_theta ** (-torch.arange(0, config.head_dim, 2, device=device).float() / config.head_dim)
    covariances = None
    observations = 0
    for name, offset, length in SEGMENTS:
        tokens = tokenizer.encode(documents[name], add_special_tokens=False)[offset:offset + length]
        if len(tokens) != length:
            raise ValueError(f"{name} has {len(tokens)} tokens in the requested {length}-token window")
        start = time.perf_counter()
        kv, _ = prefill(model, torch.tensor([tokens], device=device), window=1, chunk_size=args.prefill_chunk_size)
        positions = torch.arange(16, length - 32, device=device)
        angles = positions[:, None] * inv_freq
        cos, sin = angles.cos(), angles.sin()
        batch = [
            (covariance(kv, index, 0, cos, sin), covariance(kv, index, 1, cos, sin))
            for index in range(0, len(kv), GROUP_SIZE)
        ]
        if covariances is None:
            covariances = batch
        else:
            for previous, current in zip(covariances, batch, strict=True):
                for accumulator, sample in zip(previous, current, strict=True):
                    accumulator.add_(sample)
        observations += length - 48
        synchronize(*devices)
        print(f"{name} offset={offset}, {length} tokens: {time.perf_counter() - start:.2f}s", flush=True)
        del kv, batch
    return {
        "covariances": covariances,
        "observations": observations,
        "head_dim": config.head_dim,
        "num_layers": config.num_hidden_layers,
        "num_heads": config.num_key_value_heads,
    }


def fit_component(covariance, observations, rank, device):
    covariance = covariance.to(device).div_(observations)
    # Partial variance normalization keeps high-norm layers from dominating the fit.
    scale = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8).pow(0.25)
    covariance.div_(scale.unsqueeze(-1)).div_(scale.unsqueeze(-2))
    eigenvalues, basis = torch.linalg.eigh(covariance)
    basis = basis[..., -rank:].flip(-1).contiguous()
    eigenvalues = eigenvalues.clamp_min_(0).flip(-1)
    energy = eigenvalues.cumsum(-1) / eigenvalues.sum(-1, keepdim=True).clamp_min(1e-8)
    print("  standardized energy retained "
          + ", ".join(f"r{r}={energy[..., r - 1].mean().item():.1%}" for r in (96, 192, 256, rank)),
          flush=True)
    return scale.half().cpu(), basis.half().cpu()


def fit_assets(stats, key_rank, value_rank, output, device):
    groups = []
    for index, (keys, values) in enumerate(stats["covariances"]):
        print(f"PCA for layers {GROUP_SIZE * index}–{GROUP_SIZE * index + GROUP_SIZE - 1}", flush=True)
        groups.append((
            fit_component(keys, stats["observations"], key_rank, device),
            fit_component(values, stats["observations"], value_rank, device),
        ))
    header = {name: stats[name] for name in ("head_dim", "num_layers", "num_heads")}
    payload = {"version": 1, "group_size": GROUP_SIZE, "groups": groups, **header}
    temporary = output.with_suffix(".tmp")
    torch.save(payload, temporary)
    if temporary.stat().st_size > 100 * 1024**2:
        temporary.unlink()
        raise ValueError("Projection asset exceeds the 100 MiB submission limit")
    temporary.replace(output)
    print(f"{output}: {output.stat().st_size} bytes, {stats['observations']} observations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, default=Path(".cache/transform-data"))
    parser.add_argument("--stats", type=Path, default=Path(".cache/transform-covariance.pt"))
    parser.add_argument("--output", type=Path, default=Path(".cache/pca-247-assets.pt"))
    parser.add_argument("--gpu-memory", default="10GiB")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--key-rank", type=int, default=512)
    parser.add_argument("--value-rank", type=int, default=384)
    parser.add_argument("--basis-device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if not 256 <= min(args.key_rank, args.value_rank) <= max(args.key_rank, args.value_rank) <= 512:
        parser.error("ranks must be between 256 and 512")
    if args.stats.exists():
        stats = torch.load(args.stats, map_location="cpu", weights_only=True)
    else:
        stats = estimate_covariances(args, prepare_documents(args.data))
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        torch.save(stats, args.stats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fit_assets(stats, args.key_rank, args.value_rank, args.output, args.basis_device)
