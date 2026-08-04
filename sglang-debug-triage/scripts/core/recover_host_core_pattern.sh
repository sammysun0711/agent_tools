#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<'EOF'
Usage:
  recover_host_core_pattern.sh --run-dir DIR [--apply] [--dry-run]

Check the host core-pattern transaction recorded by a dedicated ROCm core
capture. Use --apply only after an uncatchable wrapper termination left the
recorded run-specific pattern active.

Required:
  --run-dir DIR            Core-capture run containing core_dump/host state.

Options:
  --apply                  Restore the saved value when the active value matches.
  --dry-run                Show whether restoration would be safe; change nothing.
  -h, --help               Show this help.

Without --apply, this command is read-only and returns 5 when recovery is
required or 6 when another value has replaced the recorded active pattern. It
never overwrites a conflicting value.
EOF
}

run_dir=""
apply=0
dry_run=0

while (($#)); do
    case "$1" in
        --run-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --run-dir requires a value" >&2; exit 2; }
            run_dir=$2
            shift 2
            ;;
        --apply) apply=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$run_dir" ]] || { echo "ERROR: --run-dir is required" >&2; exit 2; }
[[ -d "$run_dir" ]] || { echo "ERROR: run directory not found: $run_dir" >&2; exit 2; }
run_dir=$(realpath -- "$run_dir")
state_dir="$run_dir/core_dump/host"
[[ -f "$state_dir/core_pattern.before" ]] || { echo "ERROR: missing core_pattern.before in $state_dir" >&2; exit 2; }
[[ -f "$state_dir/core_pattern.active" ]] || { echo "ERROR: missing core_pattern.active in $state_dir" >&2; exit 2; }
[[ -f "$state_dir/core_pattern.path" ]] || { echo "ERROR: missing core_pattern.path in $state_dir" >&2; exit 2; }

saved_pattern_file=$(<"$state_dir/core_pattern.path")
core_pattern_file=${SGLANG_DEBUG_CORE_PATTERN_FILE:-$saved_pattern_file}
core_pattern_lock=${SGLANG_DEBUG_CORE_PATTERN_LOCK:-/run/lock/sglang-debug-host-core.lock}
[[ "$core_pattern_file" == /* ]] || { echo "ERROR: recorded core-pattern path is not absolute" >&2; exit 2; }
[[ "$core_pattern_lock" == /* ]] || { echo "ERROR: core-pattern lock must be absolute" >&2; exit 2; }
[[ -f "$core_pattern_file" ]] || { echo "ERROR: core-pattern file not found: $core_pattern_file" >&2; exit 3; }

set +e
check_output=$(python3 "$SCRIPT_DIR/_core_pattern.py" check \
    --pattern-file "$core_pattern_file" --state-dir "$state_dir")
check_status=$?
set -e
echo "$check_output"

if ((dry_run)); then
    case "$check_status" in
        0) echo "DRY RUN: core_pattern is already restored." ;;
        5) echo "DRY RUN: recorded active pattern matches; --apply would restore it." ;;
        6) echo "DRY RUN: current value conflicts; restoration would be refused." ;;
        *) echo "ERROR: could not inspect the core-pattern transaction" >&2; exit "$check_status" ;;
    esac
    exit 0
fi

if (( ! apply )); then
    exit "$check_status"
fi
if ((check_status == 0)); then
    echo "Host core_pattern is already restored."
    exit 0
fi
if ((check_status != 5)); then
    echo "ERROR: refusing recovery because the current value does not match the recorded active pattern" >&2
    exit "$check_status"
fi

[[ -w "$core_pattern_file" ]] || { echo "ERROR: core-pattern file is not writable: $core_pattern_file" >&2; exit 3; }
lock_parent=$(dirname -- "$core_pattern_lock")
[[ -d "$lock_parent" && -w "$lock_parent" ]] || {
    echo "ERROR: core-pattern lock directory is not writable: $lock_parent" >&2
    exit 3
}
exec 8>"$core_pattern_lock"
flock -n 8 || { echo "ERROR: another host-core workflow holds $core_pattern_lock" >&2; exit 3; }

# Re-check while holding the machine-wide lock. The helper restores only when
# the current value still equals the value installed by this run.
python3 "$SCRIPT_DIR/_core_pattern.py" restore \
    --pattern-file "$core_pattern_file" --state-dir "$state_dir"
echo "Host core_pattern recovery completed for $run_dir"
