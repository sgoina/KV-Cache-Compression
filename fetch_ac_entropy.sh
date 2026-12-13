#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
PY=${PY:-$HOME/Edge_AI/.venvs/kv-cache-spec/bin/python}
MODEL=${MODEL:-$HOME/Edge_AI/models/Qwen3-8B}
out=${OUT:-.cache/ac-entropy}
mkdir -p "$out"
for suite in main heldout; do
  suffix=
  if [[ $suite = heldout ]]; then suffix=-heldout; fi
  if [[ ! -s "$out/$suite.json" ]]; then
    "$PY" ruler_cases.py "$out/$suite.json" --model "$MODEL" --source-manifest "reports/data/autocache-50-70x$suffix.jsonl" >"$out/$suite-fetch.log" 2>&1 || { tail -15 "$out/$suite-fetch.log"; exit 1; }
  fi
  wc -c "$out/$suite.json"
done
