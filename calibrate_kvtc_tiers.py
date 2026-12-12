"""Fit two KVTC/TurboQuant+ rates on the same public-text PCA projections."""

import argparse
from pathlib import Path

import torch

from calibrate_kvtc import choose_bits, measure_distortion, rotated_projection, signed_hadamard
from calibrate_svd import join_samples


@torch.inference_mode()
def fit_assets(args):
    projection = torch.load(args.projection, mmap=True, map_location="cpu", weights_only=True)
    data = torch.load(args.samples, mmap=True, map_location="cpu", weights_only=True)
    dimensions = ("head_dim", "num_heads", "num_layers")
    if projection["version"] != 2 or any(projection[key] != data[key] for key in dimensions):
        raise ValueError("The public-text samples must match the version 2 PCA projections")
    width = 64
    rotation = signed_hadamard(width, args.device)
    stride = max(1, (data["samples"][0][0].size(1) + args.sample_count - 1) // args.sample_count)
    samples = [tuple(tensor[:, ::stride] for tensor in layer[:2]) for layer in data["samples"]]
    layer_group, head_group = projection["layer_group"], projection["head_group"]
    print(f"Public-text samples per layer={samples[0][0].size(1)}, layers/group={layer_group}, "
          f"heads/group={head_group}, block width={width}", flush=True)
    groups, plans = [], []
    for group, components in enumerate(projection["groups"]):
        group_basis, group_plans = [], []
        first = group * layer_group
        layers = samples[first:first + layer_group]
        for component, basis in enumerate(components):
            rotated = rotated_projection(basis, rotation)
            features = join_samples(layers, component, head_group, args.device)
            errors = measure_distortion(features, rotated, width)
            low = choose_bits(errors, width, args.low[component], (3, 2)[component])
            high = choose_bits(errors, width, args.high[component], (4, 3)[component])
            selected = [index for index, (a, b) in enumerate(zip(low, high, strict=True)) if a or b]
            scale, indices, step = rotated
            group_basis.append((scale.cpu(), *(t.unflatten(-1, (-1, width))[..., selected, :].flatten(-2).cpu()
                                                for t in (indices, step))))
            group_plans.append(tuple(tuple(tier[index] for index in selected) for tier in (low, high)))
            rates = [sum(width * bits // 8 + 2 for bits in tier if bits) for tier in (low, high)]
            losses = [sum(block[bits] for block, bits in zip(errors, tier, strict=True)) for tier in (low, high)]
            print(f"group={group} {'KV'[component]} bytes={rates} latent MSE sums={losses[0]:.5f}/{losses[1]:.5f}",
                  flush=True)
        groups.append(group_basis)
        plans.append(group_plans)
    asset = {key: projection[key] for key in (*dimensions, "layer_group", "head_group")}
    asset.update(version=3, block_width=width, groups=groups, tier_plans=plans,
                 target_ratio=args.ratio, high_percent=args.high_percent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save(asset, temporary)
    temporary.replace(args.output)
    print(f"{args.output}: {args.output.stat().st_size} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path(".cache/vector-samples.pt"))
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--sample-count", type=int, default=1536)
    parser.add_argument("--low", type=int, nargs=2, required=True, metavar=("KEY_BYTES", "VALUE_BYTES"))
    parser.add_argument("--high", type=int, nargs=2, required=True, metavar=("KEY_BYTES", "VALUE_BYTES"))
    parser.add_argument("--ratio", type=int, default=50)
    parser.add_argument("--high-percent", type=int, default=10)
    args = parser.parse_args()
    if args.sample_count < 1 or args.ratio <= 1 or not 1 <= args.high_percent < 100:
        parser.error("Require a positive sample count, ratio above one and high percentage from 1 to 99")
    if any(low < low_min or high < max(low, high_min)
           for low, high, low_min, high_min in zip(args.low, args.high, (26, 18), (34, 26), strict=True)):
        parser.error("Both budgets must fit the leading block and the high budget must cover the low budget")
    fit_assets(args)


if __name__ == "__main__":
    main()
