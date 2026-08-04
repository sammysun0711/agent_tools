#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  safety_preflight.sh --artifacts-dir DIR [options]

Perform process-only and filesystem checks before launching an SGLang debug
workload. This command never calls ROCm management utilities or changes GPU,
kernel, process, or filesystem state.

Required:
  --artifacts-dir DIR       Artifact root whose backing filesystem is checked.

Options:
  --min-free-gb N           Required free space in GiB (default: 10).
  --allow-existing-server   Do not fail when an SGLang server is already running.
  --allow-host-core         Accept HOST_COREDUMP=1 for a dedicated core workflow.
  --dry-run                 Print the checks that would run; make no checks.
  -h, --help                Show this help.

Safety defaults:
  HSA_COREDUMP defaults to 0. HOST_COREDUMP defaults to 0. A generic launch
  fails when HOST_COREDUMP=1 because only a dedicated core workflow may alter
  kernel.core_pattern.
EOF
}

artifacts_dir=""
min_free_gb=10
allow_existing_server=0
allow_host_core=0
dry_run=0

while (($#)); do
    case "$1" in
        --artifacts-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --artifacts-dir requires a value" >&2; exit 2; }
            artifacts_dir=$2
            shift 2
            ;;
        --min-free-gb)
            [[ $# -ge 2 ]] || { echo "ERROR: --min-free-gb requires a value" >&2; exit 2; }
            min_free_gb=$2
            shift 2
            ;;
        --allow-existing-server)
            allow_existing_server=1
            shift
            ;;
        --allow-host-core)
            allow_host_core=1
            shift
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

[[ -n "$artifacts_dir" ]] || { echo "ERROR: --artifacts-dir is required" >&2; exit 2; }
[[ "$min_free_gb" =~ ^[0-9]+$ ]] || { echo "ERROR: --min-free-gb must be a non-negative integer" >&2; exit 2; }

if ((dry_run)); then
    echo "DRY RUN: check D-state tasks, SGLang processes, unsafe GPU-tool processes,"
    echo "         core-capture policy, and ${min_free_gb} GiB free space for $artifacts_dir"
    exit 0
fi

failures=0
while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    echo "ERROR: D-state task: $line" >&2
    failures=$((failures + 1))
done < <(ps -eo stat=,pid=,comm=,args= | awk '$1 ~ /^D/ {print}')

if (( ! allow_existing_server )); then
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        echo "ERROR: existing SGLang process: $line" >&2
        failures=$((failures + 1))
    done < <(ps -eo pid=,comm=,args= | awk '
        $2 ~ /^sglang::/ || $0 ~ /sglang([.]launch_server| serve)/ {print}
    ')
fi

while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    echo "ERROR: GPU debugging/management process already running: $line" >&2
    failures=$((failures + 1))
done < <(ps -eo pid=,comm=,args= | awk '$2 == "rocgdb" || $2 == "amd-smi" {print}')

hsa_coredump=${HSA_COREDUMP:-0}
host_coredump=${HOST_COREDUMP:-0}
[[ "$hsa_coredump" == "0" || "$hsa_coredump" == "1" ]] || {
    echo "ERROR: HSA_COREDUMP must be 0 or 1" >&2
    failures=$((failures + 1))
}
[[ "$host_coredump" == "0" || "$host_coredump" == "1" ]] || {
    echo "ERROR: HOST_COREDUMP must be 0 or 1" >&2
    failures=$((failures + 1))
}
if [[ "$host_coredump" == "1" && "$allow_host_core" != "1" ]]; then
    echo "ERROR: HOST_COREDUMP=1 is restricted to the dedicated core workflow" >&2
    failures=$((failures + 1))
fi

probe_path=$artifacts_dir
while [[ ! -e "$probe_path" && "$probe_path" != "/" ]]; do
    probe_path=$(dirname -- "$probe_path")
done
available_kib=$(df -Pk "$probe_path" | awk 'NR==2 {print $4}')
required_kib=$((min_free_gb * 1024 * 1024))
if [[ -z "$available_kib" || "$available_kib" -lt "$required_kib" ]]; then
    echo "ERROR: insufficient free space under $probe_path; require ${min_free_gb} GiB" >&2
    failures=$((failures + 1))
fi

if ((failures)); then
    echo "Preflight failed with $failures issue(s)." >&2
    exit 3
fi

echo "Preflight passed: process state, core policy, and filesystem capacity are acceptable."
echo "GPU management commands were not executed."
