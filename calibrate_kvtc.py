"""Calibrate KVTC bit allocation with TurboQuant+ on public Qwen3-8B prefills."""

import argparse
from pathlib import Path

import torch

from calibrate_svd import join_samples
from compress import _LEVELS, _pack_basis, _turbo_scale, _unpack_basis


def signed_hadamard(width, device):
    matrix = torch.ones((1, 1))
    while matrix.size(0) < width:
        top = torch.cat((matrix, matrix), dim=1)
        bottom = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((top, bottom), dim=0)
    generator = torch.Generator().manual_seed(421)
    signs = torch.randint(0, 2, (width, 1), generator=generator).mul_(2).sub_(1)
    return (matrix * signs * width ** -0.5).to(device)


def choose_bits(errors, width, budget, leading_bits):
    """Minimize measured distortion under a byte budget for one component."""
    rates = [0, *(width * bits // 8 + 2 for bits in _LEVELS)]
    states = {0: (0.0, ())}
    for block, costs in enumerate(errors):
        updated = {}
        minimum_bits = leading_bits if block == 0 else 0
        for used, (error, choices) in states.items():
            for bits in range(minimum_bits, len(rates)):
                size = used + rates[bits]
                if size > budget:
                    continue
                candidate = error + costs[bits]
                if size not in updated or candidate < updated[size][0]:
                    updated[size] = candidate, (*choices, bits)
        states = updated
    if not states:
        raise ValueError("The byte budget cannot encode the leading PCA block")
    return min(states.values(), key=lambda state: state[0])[1]


def rotated_projection(projection, rotation):
    scale, indices, step = projection
    width = rotation.size(0)
    rank = indices.size(-1) // width * width
    basis = _unpack_basis(indices[..., :rank].to(rotation.device), step[..., :rank].to(rotation.device))
    blocks = basis.float().unflatten(-1, (-1, width))
    indices, step = _pack_basis((blocks @ rotation).flatten(-2))
    return scale.to(rotation.device), indices, step


def measure_distortion(features, projection, width):
    scale, indices, step = projection
    features = features.half().div_(scale.unsqueeze(-2))
    blocks = (features @ _unpack_basis(indices, step)).float().unflatten(-1, (-1, width))
    rms = _turbo_scale(blocks).unsqueeze(-1)
    normalized = blocks / rms
    errors = [blocks.square().mean(dim=(0, 1, 3))]
    for positive in _LEVELS.values():
        levels = blocks.new_tensor(tuple(-x for x in reversed(positive)) + positive).half()
        boundaries = (levels[:-1] + levels[1:]).mul_(0.5).float()
        codes = torch.bucketize(normalized, boundaries, out_int32=True)
        restored = levels[codes].mul_(rms)
        errors.append((blocks - restored).square().mean(dim=(0, 1, 3)))
    return torch.stack(errors, dim=-1).cpu().tolist()


def arrange_projection(projection, plan, width):
    scale, indices, step = projection
    order = []
    bands = []
    for bits in reversed(_LEVELS):
        selected = [block for block, assigned in enumerate(plan) if bits == assigned]
        if selected:
            order.extend(selected)
            bands.append((len(selected) * width, bits))
    return (scale.cpu(), *(tensor.unflatten(-1, (-1, width))[..., order, :].flatten(-2).cpu()
                           for tensor in (indices, step))), tuple(bands)


@torch.inference_mode()
def fit_assets(args):
    data = torch.load(args.samples, map_location="cpu", mmap=True, weights_only=True)
    seed = torch.load(args.projection, map_location="cpu", mmap=True, weights_only=True)
    header = {name: seed[name] for name in ("num_heads", "num_layers", "head_dim", "head_group", "layer_group")}
    if seed["version"] != 2 or any(data[name] != header[name] for name in ("num_heads", "num_layers", "head_dim")):
        raise ValueError("The calibration samples must match the joint PCA projection")
    width = args.block_width
    rotation = (torch.eye(width, device=args.device) if args.no_rotation
                else signed_hadamard(width, args.device))
    count = data["samples"][0][0].size(1)
    stride = max(1, (count + args.sample_count - 1) // args.sample_count)
    samples = [tuple(x[:, ::stride] for x in layer) for layer in data["samples"]]
    outputs = [
        dict(version=3, block_width=width, groups=[], bit_plans=[], **header) for _ in args.budget
    ]
    print(f"Using {samples[0][0].size(1)} public-text samples per layer, block width {width}, "
          f"Hadamard={not args.no_rotation}", flush=True)

    layers_per_group = header["layer_group"]
    for group, projections in enumerate(seed["groups"]):
        first = group * layers_per_group
        layers = samples[first:first + layers_per_group]
        for output in outputs:
            output["groups"].append([])
            output["bit_plans"].append([])
        for component, projection in enumerate(projections):
            rotated = rotated_projection(projection, rotation)
            features = join_samples(layers, component, header["head_group"], args.device)
            errors = measure_distortion(features, rotated, width)
            label = ("K", "V")[component]
            for budgets, output in zip(args.budget, outputs, strict=True):
                plan = choose_bits(errors, width, budgets[component], (4, 3)[component])
                parameters, bands = arrange_projection(rotated, plan, width)
                output["groups"][-1].append(parameters)
                output["bit_plans"][-1].append(bands)
                size = sum(width * bits // 8 + 2 for bits in plan if bits)
                distortion = sum(block[bits] for block, bits in zip(errors, plan, strict=True))
                print(f"layers={first}-{first+len(layers)-1} {label} budget={budgets} "
                      f"bits={plan} bytes/token={size} latent_mse_sum={distortion:.5f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for (key, value), output in zip(args.budget, outputs, strict=True):
        rotation_suffix = "-identity" if args.no_rotation else ""
        path = args.output_dir / f"kvtc-k{key}-v{value}-b{width}{rotation_suffix}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(output, temporary)
        size = temporary.stat().st_size
        if size > 100 * 1024**2:
            temporary.unlink()
            raise ValueError("Projection asset exceeds 100 MiB")
        temporary.replace(path)
        print(f"{path}: {size} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path(".cache/vector-samples.pt"))
    parser.add_argument("--projection", type=Path, default=Path(".cache/svd-assets.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path(".cache/kvtc-assets"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--sample-count", type=int, default=1536)
    parser.add_argument("--block-width", type=int, choices=(32, 64, 128), default=128)
    parser.add_argument("--budget", nargs=2, type=int, action="append", metavar=("KEY_BYTES", "VALUE_BYTES"))
    parser.add_argument("--no-rotation", action="store_true")
    args = parser.parse_args()
    args.budget = args.budget or [(232, 248)]
    minimum = tuple(args.block_width * bits // 8 + 2 for bits in (4, 3))
    if args.sample_count < 1 or any(k < minimum[0] or v < minimum[1] for k, v in args.budget):
        parser.error("Require a positive sample count and enough bytes to encode the leading blocks")
    fit_assets(args)


if __name__ == "__main__":
    main()
