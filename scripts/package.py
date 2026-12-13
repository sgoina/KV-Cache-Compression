"""Export a byte-identical, standalone competition package."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checked(path, digest, size, maximum):
    content = (ROOT / path).read_bytes()
    if len(content) != size or not 0 < size <= maximum:
        raise ValueError(f"Unexpected size for {path}")
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return content


def main():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf8"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", choices=sorted(manifest["candidates"]))
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if not args.verify_only and args.output is None:
        p.error("an output directory is required unless --verify-only is set")
    spec = manifest["candidates"][args.candidate]
    digest = spec["assets_sha256"]
    asset = manifest["assets"][digest]
    codec = checked(spec["compress"], spec["compress_sha256"], spec["compress_bytes"], 2**20)
    data = checked(asset["path"], digest, asset["bytes"], 100 * 2**20)
    tree = ast.parse(codec.decode("utf8"))
    if not any(isinstance(node, ast.ClassDef) and node.name == "KVCompressor" for node in tree.body):
        raise ValueError("Missing KVCompressor")
    if not args.verify_only:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "compress.py").write_bytes(codec)
        (args.output / "assets.pt").write_bytes(data)
        for name, expected in (("compress.py", spec["compress_sha256"]), ("assets.pt", digest)):
            if hashlib.sha256((args.output / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Export verification failed for {name}")
    print(f"{args.candidate} SHA-256 verified")


if __name__ == "__main__":
    main()
