#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

usage() {
    cat <<'EOF'
Usage:
  HSA_COREDUMP=1 [HOST_COREDUMP=1] launch_rocm_core_capture.sh \
      --artifacts-dir DIR [options] -- [SGLang server args]

Launch one owned SGLang server for an explicit ROCm core-capture experiment.
GPU cores are enabled by HSA_COREDUMP=1. HOST_COREDUMP=1 additionally installs
a run-specific kernel.core_pattern while this supervised server is alive.

Required:
  --artifacts-dir DIR       Root for standard run artifacts.
  --                        Separator before native SGLang server arguments.

Options:
  --run-id ID               Explicit run ID.
  --entrypoint MODE         auto, cli, module, or probes (default: auto).
  --min-free-gb N           Required artifact filesystem space (default: 256).
  --settle-timeout SEC      Core-file stability timeout (default: 600).
  --stable-seconds SEC      Required unchanged metadata interval (default: 5).
  --max-hash-gb N           Skip manifest hashing above N GiB; 0 hashes all (default: 1).
  --dry-run                 Print the transaction without creating or changing state.
  -h, --help                Show this help.

Environment:
  HSA_COREDUMP=0|1          Request ROCm GPU cores.
  HOST_COREDUMP=0|1         Request paired Linux host cores.

At least one capture type must be enabled. A requested capture is satisfied only
by a non-empty core file. HSA_COREDUMP_FILE is managed by this tool and must be
unset. The command never runs ROCgdb, roccoremerge, GPU
management utilities, reset, or reboot. Use recover_host_core_pattern.sh after
an uncatchable wrapper termination such as SIGKILL.
EOF
}

artifacts_dir=""
run_id=""
entrypoint=auto
min_free_gb=256
settle_timeout=600
stable_seconds=5
max_hash_gb=1
dry_run=0
server_args=()

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --artifacts-dir) need_value "$@"; artifacts_dir=$2; shift 2 ;;
        --run-id) need_value "$@"; run_id=$2; shift 2 ;;
        --entrypoint) need_value "$@"; entrypoint=$2; shift 2 ;;
        --min-free-gb) need_value "$@"; min_free_gb=$2; shift 2 ;;
        --settle-timeout) need_value "$@"; settle_timeout=$2; shift 2 ;;
        --stable-seconds) need_value "$@"; stable_seconds=$2; shift 2 ;;
        --max-hash-gb) need_value "$@"; max_hash_gb=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; server_args=("$@"); break ;;
        *) echo "ERROR: unknown core-capture option before --: $1" >&2; usage >&2; exit 2 ;;
    esac
done

hsa_coredump=${HSA_COREDUMP:-0}
host_coredump=${HOST_COREDUMP:-0}
case "$hsa_coredump" in 0|1) ;; *) echo "ERROR: HSA_COREDUMP must be 0 or 1" >&2; exit 2 ;; esac
case "$host_coredump" in 0|1) ;; *) echo "ERROR: HOST_COREDUMP must be 0 or 1" >&2; exit 2 ;; esac
((hsa_coredump || host_coredump)) || { echo "ERROR: enable HSA_COREDUMP=1, HOST_COREDUMP=1, or both" >&2; exit 2; }
[[ -z ${HSA_COREDUMP_FILE:-} ]] || { echo "ERROR: HSA_COREDUMP_FILE is managed by this tool; unset it" >&2; exit 2; }
[[ -n "$artifacts_dir" ]] || { echo "ERROR: --artifacts-dir is required" >&2; exit 2; }
((${#server_args[@]} > 0)) || { echo "ERROR: native SGLang server arguments are required after --" >&2; exit 2; }
case "$entrypoint" in auto|cli|module|probes) ;; *) echo "ERROR: invalid --entrypoint: $entrypoint" >&2; exit 2 ;; esac
for pair in "min-free-gb:$min_free_gb" "settle-timeout:$settle_timeout" "stable-seconds:$stable_seconds"; do
    name=${pair%%:*}
    value=${pair#*:}
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --$name must be a positive integer" >&2; exit 2; }
done
[[ "$max_hash_gb" =~ ^[0-9]+$ ]] || { echo "ERROR: --max-hash-gb must be a non-negative integer" >&2; exit 2; }

core_pattern_file=${SGLANG_DEBUG_CORE_PATTERN_FILE:-/proc/sys/kernel/core_pattern}
core_pattern_lock=${SGLANG_DEBUG_CORE_PATTERN_LOCK:-/run/lock/sglang-debug-host-core.lock}
[[ "$core_pattern_file" == /* ]] || { echo "ERROR: core-pattern file must be absolute" >&2; exit 2; }
[[ "$core_pattern_lock" == /* ]] || { echo "ERROR: core-pattern lock must be absolute" >&2; exit 2; }

if ((dry_run)); then
    display_run_id=${run_id:-'<run-id>'}
    display_root=$(realpath -m -- "$artifacts_dir")/$display_run_id
    "$ROOT_DIR/safety_preflight.sh" \
        --artifacts-dir "$artifacts_dir" --min-free-gb "$min_free_gb" \
        --allow-host-core --dry-run
    echo "DRY RUN: HSA_COREDUMP=$hsa_coredump HOST_COREDUMP=$host_coredump"
    if ((max_hash_gb == 0)); then
        echo "Would content-hash all captured cores."
    else
        echo "Would skip content hashing for files larger than ${max_hash_gb} GiB."
    fi
    if ((hsa_coredump)); then
        echo "Would set HSA_COREDUMP_FILE=$display_root/core_dump/gpu/gpucore.%p.gpu"
    fi
    if ((host_coredump)); then
        echo "Would lock $core_pattern_lock"
        echo "Would save, install, verify, and compare-and-restore $core_pattern_file"
        echo "Temporary pattern: $display_root/core_dump/host/core.%p"
    fi
    HOST_COREDUMP=0 HSA_COREDUMP=$hsa_coredump \
        "$ROOT_DIR/launch_debug_server.sh" \
        --artifacts-dir "$artifacts_dir" --entrypoint "$entrypoint" --dry-run \
        -- "${server_args[@]}"
    exit 0
fi

artifacts_dir=$(realpath -m -- "$artifacts_dir")
mkdir -p "$artifacts_dir"
exec 9>"$artifacts_dir/.sglang-debug.lock"
flock -n 9 || { echo "ERROR: another debug workload holds $artifacts_dir/.sglang-debug.lock" >&2; exit 3; }

"$ROOT_DIR/safety_preflight.sh" \
    --artifacts-dir "$artifacts_dir" --min-free-gb "$min_free_gb" \
    --allow-host-core

if ((host_coredump)); then
    [[ -f "$core_pattern_file" ]] || { echo "ERROR: core-pattern file not found: $core_pattern_file" >&2; exit 3; }
    [[ -w "$core_pattern_file" ]] || { echo "ERROR: core-pattern file is not writable: $core_pattern_file" >&2; exit 3; }
    lock_parent=$(dirname -- "$core_pattern_lock")
    [[ -d "$lock_parent" && -w "$lock_parent" ]] || {
        echo "ERROR: core-pattern lock directory is not writable: $lock_parent" >&2
        exit 3
    }
    exec 8>"$core_pattern_lock"
    flock -n 8 || { echo "ERROR: another host-core workflow holds $core_pattern_lock" >&2; exit 3; }
fi

create_args=(
    create --artifacts-dir "$artifacts_dir" --tool launch_rocm_core_capture
    --tool-arg "entrypoint=$entrypoint" --tool-arg "hsa_coredump=$hsa_coredump"
    --tool-arg "host_coredump=$host_coredump" --tool-arg "min_free_gb=$min_free_gb"
    --tool-arg "settle_timeout=$settle_timeout" --tool-arg "stable_seconds=$stable_seconds"
    --tool-arg "max_hash_gb=$max_hash_gb"
)
[[ -n "$run_id" ]] && create_args+=(--run-id "$run_id")
create_args+=(-- "${server_args[@]}")
run_dir=$(python3 "$ROOT_DIR/_artifacts.py" "${create_args[@]}")
host_state_dir="$run_dir/core_dump/host"
gpu_core_dir="$run_dir/core_dump/gpu"
host_pattern="$host_state_dir/core.%p"
max_hash_bytes=$((max_hash_gb * 1024 * 1024 * 1024))

write_run_manifest() {
    local mode=${1:-normal}
    local -a manifest_args
    manifest_args=(manifest --run-dir "$run_dir")
    if [[ "$mode" == metadata-only ]]; then
        # A nonzero file may still be changing after a failed stability check.
        # Record metadata without reading its content into a misleading hash.
        manifest_args+=(--max-hash-bytes 0)
    elif ((max_hash_gb > 0)); then
        manifest_args+=(--max-hash-bytes "$max_hash_bytes")
    fi
    python3 "$ROOT_DIR/_artifacts.py" "${manifest_args[@]}"
}

manifest_hash_mode() {
    local settle_status=$1
    if ((settle_status != 0)); then
        echo metadata-only
    elif ((max_hash_gb == 0)); then
        echo full
    else
        echo size-limited
    fi
}

export HSA_COREDUMP=$hsa_coredump
export HOST_COREDUMP=$host_coredump
if ((hsa_coredump)); then
    export HSA_ENABLE_DEBUG=${HSA_ENABLE_DEBUG:-1}
    export HSA_COREDUMP_FILE="$gpu_core_dir/gpucore.%p.gpu"
else
    unset HSA_COREDUMP_FILE || true
fi

server_pid=""
pattern_installed=0
finalized=0

restore_pattern() {
    ((pattern_installed)) || return 0
    local had_errexit=0
    [[ $- == *e* ]] && had_errexit=1
    set +e
    python3 "$SCRIPT_DIR/_core_pattern.py" restore \
        --pattern-file "$core_pattern_file" --state-dir "$host_state_dir"
    local status=$?
    ((had_errexit)) && set -e
    pattern_installed=0
    return "$status"
}

owned_process_running() {
    local pid=$1 process_stat state
    [[ -r "/proc/$pid/stat" ]] || return 1
    IFS= read -r process_stat <"/proc/$pid/stat" || return 1
    # Remove through the last ") " so spaces or parentheses in comm do not
    # shift the process-state field. A zombie is ready for wait(1), not KILL.
    state=${process_stat##*) }
    state=${state%% *}
    [[ "$state" != Z && "$state" != X ]]
}

stop_server() {
    [[ -n "$server_pid" ]] || return 0
    if owned_process_running "$server_pid"; then
        echo "Stopping owned core-capture server process group $server_pid"
        if ! kill -TERM -- "-$server_pid" 2>/dev/null; then
            # The signal can arrive in the short interval before the child has
            # completed setsid(1). The exact child PID is still tool-owned.
            kill -TERM -- "$server_pid" 2>/dev/null || true
        fi
        for _ in $(seq 1 30); do
            owned_process_running "$server_pid" || break
            sleep 1
        done
        if owned_process_running "$server_pid"; then
            echo "Server did not stop after TERM; sending KILL to owned group" >&2
            if ! kill -KILL -- "-$server_pid" 2>/dev/null; then
                kill -KILL -- "$server_pid" 2>/dev/null || true
            fi
        fi
    fi
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
}

core_signature() {
    find "$gpu_core_dir" "$host_state_dir" -maxdepth 1 -type f \
        \( -name 'gpucore.*.gpu' -o -name 'core.[0-9]*' \) \
        -printf '%p %s %T@\n' | sort | sha256sum | awk '{print $1}'
}

wait_for_stable_cores() {
    local file_count signature previous="" stable=0 deadline
    file_count=$(find "$gpu_core_dir" "$host_state_dir" -maxdepth 1 -type f \
        \( -name 'gpucore.*.gpu' -o -name 'core.[0-9]*' \) | wc -l)
    ((file_count > 0)) || return 0
    deadline=$((SECONDS + settle_timeout))
    while ((SECONDS < deadline)); do
        signature=$(core_signature)
        if [[ "$signature" == "$previous" ]]; then
            stable=$((stable + 1))
            ((stable >= stable_seconds)) && return 0
        else
            previous=$signature
            stable=0
        fi
        if ((stable == 0 || stable % 30 == 0)); then
            echo "Waiting for core files to stabilize (${stable}/${stable_seconds}s stable)"
        fi
        sleep 1
    done
    echo "ERROR: core files did not stabilize within ${settle_timeout}s" >&2
    return 1
}

settle_after_restore() {
    local restore_status=$1
    if ((restore_status != 0)); then
        echo "Skipping core stability wait because core_pattern restoration failed" >&2
        return 6
    fi
    wait_for_stable_cores
}

finalize_interrupted() {
    local exit_code=$1
    local signal_name=$2
    local final_status=interrupted
    trap - EXIT INT TERM HUP
    set +e
    stop_server
    restore_pattern
    restore_status=$?
    settle_after_restore "$restore_status"
    settle_status=$?
    if ((restore_status != 0)); then
        final_status=failed
        exit_code=6
    fi
    python3 "$ROOT_DIR/_artifacts.py" refresh --run-dir "$run_dir"
    python3 "$ROOT_DIR/_artifacts.py" finish \
        --run-dir "$run_dir" --status "$final_status" --exit-code "$exit_code" \
        --detail "signal=$signal_name" \
        --detail "core_settle_exit=$settle_status" \
        --detail "core_pattern_restore_exit=$restore_status" \
        --detail "manifest_hash_mode=$(manifest_hash_mode "$settle_status")"
    if ((settle_status == 0)); then
        write_run_manifest
    else
        write_run_manifest metadata-only
    fi
    finalized=1
    exit "$exit_code"
}

emergency_cleanup() {
    local original_status=$?
    trap - EXIT INT TERM HUP
    set +e
    stop_server
    restore_pattern
    restore_status=$?
    settle_after_restore "$restore_status"
    settle_status=$?
    if (( ! finalized )); then
        ((original_status == 0)) && original_status=3
        ((restore_status != 0)) && original_status=6
        python3 "$ROOT_DIR/_artifacts.py" refresh --run-dir "$run_dir"
        python3 "$ROOT_DIR/_artifacts.py" finish \
            --run-dir "$run_dir" --status failed --exit-code "$original_status" \
            --detail "phase=unexpected_exit" \
            --detail "core_settle_exit=$settle_status" \
            --detail "core_pattern_restore_exit=$restore_status" \
            --detail "manifest_hash_mode=$(manifest_hash_mode "$settle_status")"
        if ((settle_status == 0)); then
            write_run_manifest
        else
            write_run_manifest metadata-only
        fi
    fi
    exit "$original_status"
}

trap emergency_cleanup EXIT
trap 'finalize_interrupted 130 INT' INT
trap 'finalize_interrupted 143 TERM' TERM
trap 'finalize_interrupted 129 HUP' HUP

if ((host_coredump)); then
    ulimit -c unlimited || { echo "ERROR: could not set an unlimited core-size limit" >&2; exit 3; }
    pattern_installed=1
    python3 "$SCRIPT_DIR/_core_pattern.py" install \
        --pattern-file "$core_pattern_file" --state-dir "$host_state_dir" \
        --active "$host_pattern"
else
    ulimit -c 0
fi

python3 "$ROOT_DIR/_artifacts.py" refresh --run-dir "$run_dir"
echo "ROCm core-capture artifacts: $run_dir"
echo "Run the reproduction client from another terminal; this wrapper will wait for the server."
HOST_COREDUMP=0 bash "$ROOT_DIR/launch_debug_server.sh" \
    --run-dir "$run_dir" --entrypoint "$entrypoint" -- "${server_args[@]}" \
    >"$run_dir/server/core-capture-wrapper.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$run_dir/server/server.pid"

set +e
wait "$server_pid"
server_status=$?
set -e
server_pid=""

set +e
restore_pattern
restore_status=$?
settle_after_restore "$restore_status"
settle_status=$?
set -e

python3 "$ROOT_DIR/_artifacts.py" refresh --run-dir "$run_dir"

shopt -s nullglob
gpu_core_candidates=("$gpu_core_dir"/gpucore.*.gpu)
host_core_candidates=("$host_state_dir"/core.[0-9]*)
shopt -u nullglob
gpu_cores=()
host_cores=()
for path in "${gpu_core_candidates[@]}"; do
    [[ -s "$path" ]] && gpu_cores+=("$path")
done
for path in "${host_core_candidates[@]}"; do
    [[ -s "$path" ]] && host_cores+=("$path")
done
empty_gpu_core_count=$((${#gpu_core_candidates[@]} - ${#gpu_cores[@]}))
empty_host_core_count=$((${#host_core_candidates[@]} - ${#host_cores[@]}))

declare -A gpu_pids=()
declare -A host_pids=()
for path in "${gpu_cores[@]}"; do
    name=$(basename -- "$path")
    pid=${name#gpucore.}
    pid=${pid%.gpu}
    [[ "$pid" =~ ^[0-9]+$ ]] && gpu_pids[$pid]=1
done
for path in "${host_cores[@]}"; do
    name=$(basename -- "$path")
    pid=${name#core.}
    [[ "$pid" =~ ^[0-9]+$ ]] && host_pids[$pid]=1
done
paired_pids=()
for pid in "${!gpu_pids[@]}"; do
    [[ -n ${host_pids[$pid]:-} ]] && paired_pids+=("$pid")
done
if ((${#paired_pids[@]})); then
    mapfile -t paired_pids < <(printf '%s\n' "${paired_pids[@]}" | sort -n)
fi
paired_csv=$(IFS=,; echo "${paired_pids[*]:-}")
if ((${#paired_pids[@]})); then
    paired_json="[$paired_csv]"
else
    paired_json="[]"
fi

capture_satisfied=1
((hsa_coredump == 0 || ${#gpu_cores[@]} > 0)) || capture_satisfied=0
((host_coredump == 0 || ${#host_cores[@]} > 0)) || capture_satisfied=0
if ((hsa_coredump && host_coredump && ${#paired_pids[@]} == 0)); then
    capture_satisfied=0
fi

if ((restore_status != 0)); then
    final_status=failed
    exit_status=6
elif ((settle_status != 0)); then
    final_status=inconclusive
    exit_status=6
elif ((capture_satisfied)); then
    final_status=passed
    exit_status=0
else
    final_status=inconclusive
    exit_status=5
fi

python3 "$ROOT_DIR/_artifacts.py" finish \
    --run-dir "$run_dir" --status "$final_status" --exit-code "$exit_status" \
    --detail "server_exit_code=$server_status" \
    --detail "hsa_coredump_requested=$hsa_coredump" \
    --detail "host_coredump_requested=$host_coredump" \
    --detail "gpu_core_count=${#gpu_cores[@]}" \
    --detail "host_core_count=${#host_cores[@]}" \
    --detail "empty_gpu_core_count=$empty_gpu_core_count" \
    --detail "empty_host_core_count=$empty_host_core_count" \
    --detail "paired_core_count=${#paired_pids[@]}" \
    --detail "paired_pids=$paired_json" \
    --detail "capture_satisfied=$capture_satisfied" \
    --detail "core_settle_exit=$settle_status" \
    --detail "core_pattern_restore_exit=$restore_status" \
    --detail "manifest_hash_mode=$(manifest_hash_mode "$settle_status")" \
    --detail "max_manifest_hash_gb=$max_hash_gb"
if ((settle_status == 0)); then
    write_run_manifest
else
    write_run_manifest metadata-only
fi
finalized=1
trap - EXIT INT TERM HUP

echo "Core capture status: $final_status"
echo "GPU cores: ${#gpu_cores[@]}; host cores: ${#host_cores[@]}; paired PIDs: ${paired_csv:-none}"
echo "Artifacts: $run_dir"
exit "$exit_status"
