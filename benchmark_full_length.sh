#!/bin/sh
set -eu

cd "$(dirname "$0")"
benchmark_python=${KV_BENCHMARK_PYTHON:-.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

usage() {
    echo "Usage: sh benchmark_full_length.sh run RUN_DIR CANDIDATE [benchmark options]" >&2
    echo "       sh benchmark_full_length.sh verify RUN_DIR [verification options]" >&2
    exit 2
}

run_logged() {
    benchmark_step_log=$1
    shift
    if "$@" > "$benchmark_step_log" 2>&1; then
        return
    fi
    tail -n 40 "$benchmark_step_log" >&2
    exit 1
}

[ "$#" -ge 2 ] || usage
benchmark_mode=$1
benchmark_run_dir=$2
shift 2
mkdir -p "$benchmark_run_dir"

case "$benchmark_mode" in
    run)
        [ "$#" -ge 1 ] || usage
        benchmark_candidate=$1
        shift
        benchmark_ruler_data=${KV_RULER_DATA:-.cache/document-cases.json}
        benchmark_longbench=${KV_LONGBENCH_ARCHIVE:-.cache/transform-data/longbench.zip}
        benchmark_baseline=${KV_BENCHMARK_BASELINE:-.}
        if [ ! -f "$benchmark_ruler_data" ]; then
            run_logged "$benchmark_run_dir/cases.log" "$benchmark_python" -u ruler_cases.py "$benchmark_ruler_data"
        fi
        run_logged "$benchmark_run_dir/benchmark.log" "$benchmark_python" -u evaluate_ruler.py "$benchmark_run_dir" \
            --ruler-data "$benchmark_ruler_data" --longbench "$benchmark_longbench" \
            --package "$benchmark_baseline" --package "$benchmark_candidate" "$@"
        set --
        ;;
    verify) ;;
    *) usage ;;
esac

run_logged "$benchmark_run_dir/verify-unit.log" "$benchmark_python" -m unittest discover -s tests -v
tail -n 4 "$benchmark_run_dir/verify-unit.log"
run_logged "$benchmark_run_dir/verify-summary.log" "$benchmark_python" verify_ruler_results.py "$benchmark_run_dir" "$@"
cat "$benchmark_run_dir/verify-summary.log"
