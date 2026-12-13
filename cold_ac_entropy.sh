#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$PWD PYTORCH_ALLOC_CONF=expandable_segments:True
PY=${PY:-$HOME/Edge_AI/.venvs/kv-cache-spec/bin/python}
out=${OUT:-.cache/ac-entropy}
mkdir -p "$out"
exec 9>"$out/bench.lock"
flock -n 9 || exit 2
for part in encode decode; do
  log="$out/cold-$part.log"
  cold=$(mktemp -d "$out/cold-$part.XXXXXX")
  export TRITON_CACHE_DIR="$(realpath "$cold")"
  if ! "$PY" -u tests/ac_entropy_cold.py "$part" >"$log" 2>&1; then tail -n 28 "$log"; exit 1; fi
  tail -n 1 "$log"
done
