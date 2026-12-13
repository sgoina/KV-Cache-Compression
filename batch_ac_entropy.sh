#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${OUT:-.cache/ac-entropy}
mkdir -p "$out"
stage() {
  local task=$1 n=$2
  local log=$out/$task-$n-driver.log
  if ! bash benchmark_ac_entropy.sh "$task" "$n" >"$log" 2>&1; then
    tail -n 16 "$log"
    exit 1
  fi
  if [[ $task = test ]]; then
    cp "$out/summary.json" "$out/summary-$n.json"
    cp "$out/entropy.jsonl" "$out/entropy-$n.jsonl"
    grep '^all ' "$log"
  else
    cp "$out/audit.json" "$out/audit-$n.json"
  fi
}
for n in "${@:-32}"; do
  stage test "$n"
  stage audit "$n"
done
