"""Export a standalone competition package for one AutoCache rate."""

import argparse
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


SOURCE = Path(__file__).with_name("submissions") / "autocache-50-70x"
PROFILES = {
    50: {"target_ratio": 50, "coefficient_coder": "ans", "mix_rank": 0},
    70: {"target_ratio": 70, "coefficient_coder": "deflate", "mix_rank": 640},
}


def export(rate, destination):
    code = (SOURCE / "compress.py").read_text(encoding="utf-8")
    for setting, value in PROFILES[rate].items():
        code, changes = re.subn(rf"(?m)^    {setting} = [^\n]+$", f"    {setting} = {value!r}", code)
        if changes != 1:
            raise ValueError(f"Expected one AutoCache {setting} setting")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        temporary.mkdir()
        (temporary / "compress.py").write_text(code, encoding="utf-8")
        shutil.copyfile(SOURCE / "assets.pt", temporary / "assets.pt")
        temporary.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", choices=PROFILES, type=int)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.rate, args.destination)
