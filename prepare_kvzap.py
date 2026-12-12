"""Combine the full-length KVTC projections and the Qwen3-8B KVzap scorer."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file

from evaluate_transform import download


SCORER = "https://huggingface.co/nvidia/KVzap-linear-Qwen3-8B/resolve/bfb0a91/model.safetensors"
SCORER_SHA256 = "5644c68015805da08fea883a39da0ca4ef0102f6e62f0e2ea3fb76b3ad2a36d3"
LICENSE = "https://www.apache.org/licenses/LICENSE-2.0.txt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Calibrated full-length KVTC assets")
    parser.add_argument("--source", type=Path, default=Path(".cache/kvzap-linear"))
    parser.add_argument("--output", type=Path, default=Path("assets.pt"))
    args = parser.parse_args()

    license_path = download(args.source / "LICENSE.txt", LICENSE)
    checkpoint = download(args.source / "model.safetensors", SCORER)
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SCORER_SHA256:
            raise ValueError("KVzap checkpoint does not match the pinned revision")

    data = torch.load(args.base, map_location="cpu", weights_only=True)
    if data["version"] != 3 or (data["num_layers"], data["num_heads"], data["head_dim"]) != (36, 8, 128):
        raise ValueError("Expected version 3 KVTC assets for Qwen3-8B")
    weights = load_file(checkpoint)
    scorer = []
    for layer in range(data["num_layers"]):
        weight = weights[f"layers.{layer}.weight"].half()
        bias = weights[f"layers.{layer}.bias"].half()
        if weight.shape != (data["num_heads"], 4096) or bias.shape != (data["num_heads"],):
            raise ValueError("KVzap observer dimensions do not match Qwen3-8B")
        scorer.append((weight, bias))
    data.update(kvzap=scorer, kvzap_source=SCORER, kvzap_license=license_path.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save(data, temporary)
    size = temporary.stat().st_size
    if size > 100 * 1024**2:
        temporary.unlink()
        raise ValueError("Combined projections and scorer exceed the assets.pt limit")
    temporary.replace(args.output)
    print(f"{args.output}: {size} bytes, {len(scorer)} KVzap linear observers")


if __name__ == "__main__":
    main()
