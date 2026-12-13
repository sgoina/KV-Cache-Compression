#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export PY=${PY:-$HOME/Edge_AI/.venvs/kv-cache-spec/bin/python}
MODEL=${MODEL:-$HOME/Edge_AI/models/Qwen3-8B}
out=${OUT:-.cache/ac-entropy}
mkdir -p "$out"
exec 9>"$out/bench.lock"
flock -n 9 || { echo "Benchmark already active"; exit 2; }
run() {
  local job=$1
  shift
  local log="$out/$job.log"
  echo "$(date -Iseconds) $job" | tee -a "$out/times.log"
  if ! "$@" >> "$log" 2>&1; then tail -n 16 "$log"; exit 1; fi
  tail -n 3 "$log"
}
count=${2:-3}
opts=(--out "$out" --model "$MODEL" --count "$count" --gpu-memory "${GPU_MEMORY:-6GiB}")
if [[ ! -f "$out/cases.json" ]]; then
  bash fetch_ac_entropy.sh
  run prepare "$PY" -u evaluate_ac_entropy.py prepare "${opts[@]}"
fi
case "$1" in
capture) run capture "$PY" -u evaluate_ac_entropy.py capture "${opts[@]}" ;;
test) for job in encode decode summary; do run "$job-$count" "$PY" -u evaluate_ac_entropy.py "$job" "${opts[@]}"; done ;;
audit) run audit "$PY" -u tests/ac_entropy_audit.py "$out" ;;
*) exit 2 ;;
esac
echo "$(date -Iseconds) finished $*" >>"$out/times.log"
