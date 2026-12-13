#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sh benchmark_dckv_autocache.sh RUN_DIRECTORY [MODEL_DIRECTORY]" >&2
    exit 2
fi
mkdir -p "$1"
dckv_work=$(cd "$1" && pwd)
dckv_model=$(cd "${2:-Qwen3-8B}" && pwd)
cd "$(dirname "$0")"

dckv_python=${KV_BENCHMARK_PYTHON:-.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export KV_BENCHMARK_BASELINE="$dckv_work/783"
export KV_LONGBENCH_ARCHIVE="$dckv_work/longbench.zip"
mkdir -p "$KV_BENCHMARK_BASELINE"
git archive --output="$dckv_work/783.tar" c09e839 compress.py assets.pt
tar -xf "$dckv_work/783.tar" -C "$KV_BENCHMARK_BASELINE"
rm "$dckv_work/783.tar"

run_logged() {
    dckv_log=$1
    shift
    if ! "$@" > "$dckv_log" 2>&1; then
        tail -n 50 "$dckv_log" >&2
        exit 1
    fi
}

for dckv_suite in main heldout; do
    dckv_run="$dckv_work/run-$dckv_suite"
    mkdir -p "$dckv_run"
    if [ "$dckv_suite" = heldout ]; then
        dckv_suffix=-heldout
        dckv_seed=2026121202
    else
        dckv_suffix=
        dckv_seed=20261212
    fi
    dckv_reference="reports/data/full-length-dckv-70x$dckv_suffix.jsonl"
    export KV_RULER_DATA="$dckv_work/$dckv_suite.json"
    if [ ! -s "$KV_RULER_DATA" ]; then
        run_logged "$dckv_run/cases.log" "$dckv_python" ruler_cases.py "$KV_RULER_DATA" \
            --model "$dckv_model" --source-manifest "$dckv_reference"
    fi
    run_logged "$dckv_run/batch.log" sh benchmark_full_length.sh run "$dckv_run" \
        submissions/dckv-autocache-100x --model "$dckv_model" \
        --first-gpu-layers "${KV_BENCHMARK_FIRST_GPU_LAYERS:-18}" --seed "$dckv_seed"
    run_logged "$dckv_run/comparison.log" "$dckv_python" verify_ruler_results.py "$dckv_run" \
        --reference "$dckv_reference" --export "$dckv_work/$dckv_suite-results.jsonl"
    cat "$dckv_run/comparison.log"
done
