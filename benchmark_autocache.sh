#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: sh benchmark_autocache.sh RUN_DIRECTORY [MODEL_DIRECTORY]" >&2
    exit 2
fi
mkdir -p "$1"
auto_work=$(cd "$1" && pwd)
auto_model=$(cd "${2:-Qwen3-8B}" && pwd)
cd "$(dirname "$0")"

auto_python=${KV_BENCHMARK_PYTHON:-.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export KV_BENCHMARK_BASELINE="$auto_work/783"
export KV_LONGBENCH_ARCHIVE="$auto_work/longbench.zip"
mkdir -p "$KV_BENCHMARK_BASELINE"
git archive --output="$auto_work/783.tar" c09e839 compress.py assets.pt
tar -xf "$auto_work/783.tar" -C "$KV_BENCHMARK_BASELINE"
rm "$auto_work/783.tar"

run_logged() {
    auto_log=$1
    shift
    if ! "$@" > "$auto_log" 2>&1; then
        tail -n 60 "$auto_log" >&2
        exit 1
    fi
}

for auto_rate in 50 70; do
    auto_package="$auto_work/autocache-${auto_rate}x"
    if [ ! -d "$auto_package" ]; then
        run_logged "$auto_work/package-$auto_rate.log" "$auto_python" package_autocache.py "$auto_rate" "$auto_package"
    fi
done
for auto_suite in main heldout; do
    auto_run="$auto_work/run-$auto_suite"
    mkdir -p "$auto_run"
    if [ "$auto_suite" = heldout ]; then
        auto_suffix=-heldout
        auto_seed=2026121202
    else
        auto_suffix=
        auto_seed=20261212
    fi
    auto_reference="reports/data/dckv-autocache-100x$auto_suffix.jsonl"
    export KV_RULER_DATA="$auto_work/$auto_suite.json"
    if [ ! -s "$KV_RULER_DATA" ]; then
        run_logged "$auto_run/cases.log" "$auto_python" ruler_cases.py "$KV_RULER_DATA" \
            --model "$auto_model" --source-manifest "$auto_reference"
    fi
    set --
    if [ -s "$auto_run/records.json" ]; then set -- --resume-encode; fi
    run_logged "$auto_run/batch.log" sh benchmark_full_length.sh run "$auto_run" \
        "$auto_work/autocache-50x" --package "$auto_work/autocache-70x" --model "$auto_model" \
        --first-gpu-layers "${KV_BENCHMARK_FIRST_GPU_LAYERS:-18}" --seed "$auto_seed" "$@"
    run_logged "$auto_run/comparison.log" "$auto_python" verify_ruler_results.py "$auto_run" \
        --reference "$auto_reference" --export "$auto_work/$auto_suite-results.jsonl"
    cat "$auto_run/comparison.log"
done
