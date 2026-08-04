#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  analyze_rocm_coredump.sh --core-dir DIR --executable FILE --output-dir DIR [options]

Analyze existing ROCm GPU core files offline. When a matching host core is
present, merge it with roccoremerge before running rocgdb. Otherwise run a
GPU-only rocgdb inspection.

Required:
  --core-dir DIR           Directory containing gpucore.<pid>.gpu files.
  --executable FILE        Executable recorded by the core, usually Python.
  --output-dir DIR         New directory for merged cores and text reports.

Options:
  --host-core-dir DIR      Directory containing core.<pid>; defaults to CORE_DIR.
  --dry-run                Print resolved files and commands without writing.
  -h, --help               Show this help.

This command never starts SGLang, never changes kernel.core_pattern, and never
runs GPU management utilities. Run it only after core files are fully written
and the affected live workload has been isolated.
EOF
}

core_dir=""
host_core_dir=""
executable=""
output_dir=""
dry_run=0

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --core-dir) need_value "$@"; core_dir=$2; shift 2 ;;
        --host-core-dir) need_value "$@"; host_core_dir=$2; shift 2 ;;
        --executable) need_value "$@"; executable=$2; shift 2 ;;
        --output-dir) need_value "$@"; output_dir=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -d "$core_dir" ]] || { echo "ERROR: --core-dir is not a directory: $core_dir" >&2; exit 2; }
[[ -f "$executable" ]] || { echo "ERROR: --executable is not a file: $executable" >&2; exit 2; }
[[ -n "$output_dir" ]] || { echo "ERROR: --output-dir is required" >&2; exit 2; }
core_dir=$(realpath -- "$core_dir")
if [[ -n "$host_core_dir" ]]; then
    [[ -d "$host_core_dir" ]] || { echo "ERROR: --host-core-dir is not a directory: $host_core_dir" >&2; exit 2; }
    host_core_dir=$(realpath -- "$host_core_dir")
else
    host_core_dir=$core_dir
fi
executable=$(realpath -- "$executable")
output_dir=$(realpath -m -- "$output_dir")
[[ "$output_dir" != "$core_dir" ]] || { echo "ERROR: output directory must differ from core directory" >&2; exit 2; }

shopt -s nullglob
gpu_cores=("$core_dir"/gpucore.*.gpu)
((${#gpu_cores[@]} > 0)) || { echo "ERROR: no gpucore.<pid>.gpu files in $core_dir" >&2; exit 2; }

if ((dry_run)); then
    echo "DRY RUN: offline ROCm core analysis"
    for gpu_core in "${gpu_cores[@]}"; do
        base=$(basename -- "$gpu_core")
        pid=${base#gpucore.}
        pid=${pid%.gpu}
        host_core="$host_core_dir/core.$pid"
        if [[ -f "$host_core" ]]; then
            printf '  roccoremerge %q %q %q\n' "$output_dir/combined.$pid" "$host_core" "$gpu_core"
            printf '  rocgdb --core=%q %q\n' "$output_dir/combined.$pid" "$executable"
        else
            printf '  rocgdb --core=%q %q  # GPU-only; host core missing\n' "$gpu_core" "$executable"
        fi
    done
    exit 0
fi

command -v rocgdb >/dev/null 2>&1 || { echo "ERROR: rocgdb is not available" >&2; exit 3; }
mkdir -p "$output_dir"
summary="$output_dir/summary.txt"
: >"$summary"

for gpu_core in "${gpu_cores[@]}"; do
    base=$(basename -- "$gpu_core")
    pid=${base#gpucore.}
    pid=${pid%.gpu}
    host_core="$host_core_dir/core.$pid"
    analysis_core=$gpu_core

    if [[ -f "$host_core" ]]; then
        command -v roccoremerge >/dev/null 2>&1 || {
            echo "ERROR: roccoremerge is required for host+GPU core $pid" >&2
            exit 3
        }
        combined="$output_dir/combined.$pid"
        if roccoremerge "$combined" "$host_core" "$gpu_core" >"$output_dir/roccoremerge_$pid.log" 2>&1; then
            analysis_core=$combined
            echo "PID $pid: host+GPU merge succeeded" >>"$summary"
        else
            echo "PID $pid: host+GPU merge failed" >>"$summary"
            continue
        fi
    else
        echo "PID $pid: host core absent; using GPU-only analysis" >>"$summary"
    fi

    set +e
    rocgdb -batch \
        -ex "set pagination off" \
        -ex "info agents" \
        -ex "info dispatches" \
        -ex "info queues" \
        --core="$analysis_core" "$executable" \
        >"$output_dir/rocgdb_$pid.txt" 2>&1
    rocgdb_status=$?
    set -e
    echo "PID $pid: rocgdb exit code $rocgdb_status" >>"$summary"
done

echo "Offline core analysis complete: $summary"
cat "$summary"
