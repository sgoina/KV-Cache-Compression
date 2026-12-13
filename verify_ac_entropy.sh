#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$PWD PYTORCH_ALLOC_CONF=expandable_segments:True
PY=${PY:-$HOME/Edge_AI/.venvs/kv-cache-spec/bin/python}
mkdir -p .cache/ac-entropy
exec 9>.cache/ac-entropy/bench.lock
flock -n 9 || exit 2
for part in "${@:-unit}"; do
  log=.cache/ac-entropy/test-$part.log
  if ! "$PY" -u tests/ac_entropy.py "$part" >"$log" 2>&1; then tail -n 28 "$log"; exit 1; fi
  tail -n 6 "$log"
done
