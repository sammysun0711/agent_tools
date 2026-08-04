#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<'EOF'
Usage:
  run_request_repro.sh --snapshot FILE --attempts N --endpoint URL
      --artifacts-dir DIR [options] -- [SGLang server args]

Launch an owned SGLang server, replay trusted requests from an archived crash
snapshot, collect standard artifacts, and stop only the owned process group.

Required:
  --snapshot FILE           Trusted SGLang crash snapshot pickle.
  --attempts N              Number of times to replay the selected range.
  --endpoint URL            Server base URL, for example http://127.0.0.1:30000.
  --artifacts-dir DIR       Root for run artifacts.
  --                        Separator before native SGLang server arguments.

Selection and comparison:
  --request-index N         Replay one zero-based request index.
  --start-index N           First request in a sequence (default: 0).
  --end-index N             Last request in a sequence.
  --sampling-seed N         Override each request sampling seed.
  --target-prompt-tokens N  Require the target /tokenize count.
  --strict                  Fail on token mismatch.
  --expect-target-failure   Accept a target disconnect/incomplete response.

Diagnostics and lifecycle:
  --finite-probe SELECTOR   Add a CUDA Graph-safe finite probe; repeatable.
  --copy-snapshot           Copy the snapshot into artifacts; default is hash only.
  --entrypoint MODE         auto, cli, module, or probes (default: auto).
  --ready-timeout SEC       Server readiness timeout (default: 3600).
  --request-timeout SEC     Per-request timeout (default: 300).
  --run-id ID               Explicit run ID.
  --dry-run                 Validate and print commands without launching.
  -h, --help                Show this help.

Optional environment switches:
  SGLANG_DEBUG_FINITE_CHECKS=0|1  Enabled automatically by --finite-probe.
  SGLANG_DEBUG_KEEP_SERVER=0|1    Keep the owned server after replay (default: 0).
  HSA_COREDUMP=0|1                GPU core capture (default: 0).
  HOST_COREDUMP must be 0. This workflow never modifies kernel.core_pattern.
EOF
}

snapshot=""
attempts=""
endpoint=""
artifacts_dir=""
run_id=""
request_index=""
start_index=0
end_index=""
sampling_seed=""
target_prompt_tokens=""
ready_timeout=3600
request_timeout=300
entrypoint=auto
strict=0
expect_target_failure=0
copy_snapshot=0
dry_run=0
finite_probes=()
server_args=()

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --snapshot) need_value "$@"; snapshot=$2; shift 2 ;;
        --attempts) need_value "$@"; attempts=$2; shift 2 ;;
        --endpoint) need_value "$@"; endpoint=$2; shift 2 ;;
        --artifacts-dir) need_value "$@"; artifacts_dir=$2; shift 2 ;;
        --run-id) need_value "$@"; run_id=$2; shift 2 ;;
        --request-index) need_value "$@"; request_index=$2; shift 2 ;;
        --start-index) need_value "$@"; start_index=$2; shift 2 ;;
        --end-index) need_value "$@"; end_index=$2; shift 2 ;;
        --sampling-seed) need_value "$@"; sampling_seed=$2; shift 2 ;;
        --target-prompt-tokens) need_value "$@"; target_prompt_tokens=$2; shift 2 ;;
        --ready-timeout) need_value "$@"; ready_timeout=$2; shift 2 ;;
        --request-timeout) need_value "$@"; request_timeout=$2; shift 2 ;;
        --entrypoint) need_value "$@"; entrypoint=$2; shift 2 ;;
        --finite-probe) need_value "$@"; finite_probes+=("$2"); shift 2 ;;
        --strict) strict=1; shift ;;
        --expect-target-failure) expect_target_failure=1; shift ;;
        --copy-snapshot) copy_snapshot=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; server_args=("$@"); break ;;
        *) echo "ERROR: unknown tool option before --: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$snapshot" ]] || { echo "ERROR: --snapshot is required" >&2; exit 2; }
[[ -f "$snapshot" ]] || { echo "ERROR: snapshot not found: $snapshot" >&2; exit 2; }
[[ "$attempts" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --attempts must be a positive integer" >&2; exit 2; }
[[ -n "$endpoint" ]] || { echo "ERROR: --endpoint is required" >&2; exit 2; }
[[ "$endpoint" =~ ^https?://[^/]+/?$ ]] || {
    echo "ERROR: --endpoint must be an HTTP(S) server base URL without an API path" >&2
    exit 2
}
endpoint=${endpoint%/}
[[ -n "$artifacts_dir" ]] || { echo "ERROR: --artifacts-dir is required" >&2; exit 2; }
((${#server_args[@]} > 0)) || { echo "ERROR: native SGLang server arguments are required after --" >&2; exit 2; }
[[ ${HOST_COREDUMP:-0} == "0" ]] || {
    echo "ERROR: HOST_COREDUMP must be 0; use the dedicated core-capture workflow" >&2
    exit 3
}
for value in "$ready_timeout" "$request_timeout"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: timeout values must be positive integers" >&2; exit 2; }
done
for name in SGLANG_DEBUG_KEEP_SERVER HSA_COREDUMP; do
    value=${!name:-0}
    [[ "$value" == 0 || "$value" == 1 ]] || { echo "ERROR: $name must be 0 or 1" >&2; exit 2; }
done

if ((${#finite_probes[@]})); then
    export SGLANG_DEBUG_FINITE_CHECKS=1
    selectors=$(IFS=,; echo "${finite_probes[*]}")
    export SGLANG_CAPTURE_NONFINITE_MODULES=$selectors
fi

if ((dry_run)); then
    echo "DRY RUN: snapshot=$snapshot attempts=$attempts endpoint=$endpoint"
    "$SCRIPT_DIR/safety_preflight.sh" --artifacts-dir "$artifacts_dir" --dry-run
    launch_args=(--artifacts-dir "$artifacts_dir" --entrypoint "$entrypoint" --dry-run)
    [[ -n "$run_id" ]] && launch_args+=(--run-id "$run_id")
    "$SCRIPT_DIR/launch_debug_server.sh" "${launch_args[@]}" -- "${server_args[@]}"
    replay_args=(
        --snapshot "$snapshot" --endpoint "$endpoint" --attempts "$attempts"
        --start-index "$start_index" --timeout "$request_timeout" --dry-run
    )
    [[ -n "$request_index" ]] && replay_args+=(--request-index "$request_index")
    [[ -n "$end_index" ]] && replay_args+=(--end-index "$end_index")
    [[ -n "$sampling_seed" ]] && replay_args+=(--sampling-seed "$sampling_seed")
    [[ -n "$target_prompt_tokens" ]] && replay_args+=(--target-prompt-tokens "$target_prompt_tokens")
    ((strict)) && replay_args+=(--strict)
    ((expect_target_failure)) && replay_args+=(--expect-target-failure)
    python3 -S "$SCRIPT_DIR/replay_crash_snapshot.py" "${replay_args[@]}"
    exit 0
fi

mkdir -p "$artifacts_dir"
exec 9>"$artifacts_dir/.sglang-debug.lock"
if ! flock -n 9; then
    echo "ERROR: another SGLang debug workload holds $artifacts_dir/.sglang-debug.lock" >&2
    exit 3
fi
"$SCRIPT_DIR/safety_preflight.sh" --artifacts-dir "$artifacts_dir"

create_args=(
    create --artifacts-dir "$artifacts_dir" --tool run_request_repro
    --tool-arg "snapshot=$snapshot" --tool-arg "attempts=$attempts"
    --tool-arg "endpoint=$endpoint" --tool-arg "entrypoint=$entrypoint"
)
[[ -n "$run_id" ]] && create_args+=(--run-id "$run_id")
create_args+=(-- "${server_args[@]}")
run_dir=$(python3 "$SCRIPT_DIR/_artifacts.py" "${create_args[@]}")

source_args=(reference --run-dir "$run_dir" --path "$snapshot" --label crash_snapshot)
((copy_snapshot)) && source_args+=(--copy --filename snapshot.pkl)
python3 "$SCRIPT_DIR/_artifacts.py" "${source_args[@]}"

export HSA_COREDUMP=${HSA_COREDUMP:-0}
export HOST_COREDUMP=0
if [[ "$HSA_COREDUMP" == 1 && -z ${HSA_COREDUMP_FILE:-} ]]; then
    export HSA_COREDUMP_FILE="$run_dir/core_dump/gpu/gpucore.%p.gpu"
fi
python3 "$SCRIPT_DIR/_artifacts.py" refresh --run-dir "$run_dir"

server_pid=""
cleanup_server() {
    [[ -n "$server_pid" ]] || return 0
    if kill -0 "$server_pid" 2>/dev/null; then
        if [[ ${SGLANG_DEBUG_KEEP_SERVER:-0} == 1 ]]; then
            echo "Leaving owned server process group $server_pid running by request."
            return 0
        fi
        echo "Stopping owned server process group $server_pid"
        kill -TERM -- "-$server_pid" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "$server_pid" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$server_pid" 2>/dev/null; then
            echo "Server did not stop after TERM; sending KILL to owned group" >&2
            kill -KILL -- "-$server_pid" 2>/dev/null || true
        fi
    fi
    server_pid=""
}
handle_signal() {
    cleanup_server
    trap - EXIT INT TERM
    python3 "$SCRIPT_DIR/_artifacts.py" finish \
        --run-dir "$run_dir" --status interrupted --exit-code 130 \
        --detail phase=signal || true
    python3 "$SCRIPT_DIR/_artifacts.py" manifest --run-dir "$run_dir" || true
    exit 130
}
trap cleanup_server EXIT
trap handle_signal INT TERM

bash "$SCRIPT_DIR/launch_debug_server.sh" \
    --run-dir "$run_dir" --entrypoint "$entrypoint" -- "${server_args[@]}" \
    >"$run_dir/server/wrapper.log" 2>&1 &
server_pid=$!
printf '%s\n' "$server_pid" >"$run_dir/server/server.pid"

deadline=$((SECONDS + ready_timeout))
while ((SECONDS < deadline)); do
    if curl -fsS "$endpoint/health" >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "ERROR: server exited before readiness" >&2
        tail -100 "$run_dir/server/launch.log" >&2 2>/dev/null || true
        cleanup_server
        trap - EXIT INT TERM
        python3 "$SCRIPT_DIR/_artifacts.py" finish --run-dir "$run_dir" --status failed --exit-code 3 --detail phase=server_readiness
        python3 "$SCRIPT_DIR/_artifacts.py" manifest --run-dir "$run_dir"
        exit 3
    fi
    sleep 2
done
if ! curl -fsS "$endpoint/health" >/dev/null 2>&1; then
    echo "ERROR: server did not become healthy in ${ready_timeout}s" >&2
    cleanup_server
    trap - EXIT INT TERM
    python3 "$SCRIPT_DIR/_artifacts.py" finish --run-dir "$run_dir" --status failed --exit-code 3 --detail phase=server_readiness
    python3 "$SCRIPT_DIR/_artifacts.py" manifest --run-dir "$run_dir"
    exit 3
fi

replay_args=(
    --snapshot "$snapshot" --endpoint "$endpoint" --attempts "$attempts"
    --start-index "$start_index" --timeout "$request_timeout"
)
[[ -n "$request_index" ]] && replay_args+=(--request-index "$request_index")
[[ -n "$end_index" ]] && replay_args+=(--end-index "$end_index")
[[ -n "$sampling_seed" ]] && replay_args+=(--sampling-seed "$sampling_seed")
[[ -n "$target_prompt_tokens" ]] && replay_args+=(--target-prompt-tokens "$target_prompt_tokens")
((strict)) && replay_args+=(--strict)
((expect_target_failure)) && replay_args+=(--expect-target-failure)

set +e
python3 -S "$SCRIPT_DIR/replay_crash_snapshot.py" "${replay_args[@]}" \
    2>&1 | tee "$run_dir/client/replay.jsonl"
replay_status=${PIPESTATUS[0]}
set -e

cleanup_server
trap - EXIT INT TERM
if ((replay_status == 0)); then
    final_status=passed
else
    final_status=failed
fi
python3 "$SCRIPT_DIR/_artifacts.py" finish \
    --run-dir "$run_dir" --status "$final_status" --exit-code "$replay_status" \
    --detail "attempts=$attempts" --detail "replay_exit_code=$replay_status"
python3 "$SCRIPT_DIR/_artifacts.py" manifest --run-dir "$run_dir"

echo "Request reproduction status: $final_status"
echo "Artifacts: $run_dir"
exit "$replay_status"
