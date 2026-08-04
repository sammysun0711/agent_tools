#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

usage() {
    cat <<'EOF'
Usage:
  run_request_capture.sh --snapshot FILE --attempts N --request-index N
      --endpoint URL --world-size N --target-call N --failure-trigger SELECTOR
      --tensor-width N --artifacts-dir DIR [options] -- [SGLang server args]

Run the request-level AITER custom-all-reduce capture. The probe preserves the
preceding clean per-rank input when a selected downstream CUDA Graph boundary
first becomes non-finite.

Required tool options:
  --snapshot FILE           Trusted SGLang crash snapshot.
  --attempts N              Replays on the same fresh server.
  --request-index N         Zero-based archived request index.
  --endpoint URL            Server base URL.
  --world-size N            Expected TP rank count.
  --target-call N           Zero-based custom-AR call within one model graph.
  --failure-trigger VALUE   Module input, such as module.path:input0.
  --tensor-width N          Expected tensor last dimension.
  --artifacts-dir DIR       Root for standard run artifacts.
  --                        Separator before native SGLang server arguments.

Options:
  --target-prompt-tokens N  Require the archived prompt token count.
  --sampling-seed N         Override the request sampling seed.
  --force-use-new VALUE     auto, 0, or 1 (default: auto).
  --aiter-module-dir DIR    Isolated module_custom_all_reduce.so directory.
  --expect-capture 0|1      Positive reproducer or negative A/B (default: 1).
  --copy-snapshot           Copy snapshot content into artifacts.
  --run-id ID               Explicit run ID.
  --dry-run                 Print the composed request reproducer command.
  -h, --help                Show this help.

GPU and host core capture default to off. HSA_COREDUMP may be explicitly set;
HOST_COREDUMP must remain 0.
EOF
}

snapshot=""
attempts=""
request_index=""
endpoint=""
world_size=""
target_call=""
failure_trigger=""
tensor_width=""
artifacts_dir=""
run_id=""
target_prompt_tokens=""
sampling_seed=""
force_use_new=auto
aiter_module_dir=""
expect_capture=1
copy_snapshot=0
dry_run=0
server_args=()

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --snapshot) need_value "$@"; snapshot=$2; shift 2 ;;
        --attempts) need_value "$@"; attempts=$2; shift 2 ;;
        --request-index) need_value "$@"; request_index=$2; shift 2 ;;
        --endpoint) need_value "$@"; endpoint=$2; shift 2 ;;
        --world-size) need_value "$@"; world_size=$2; shift 2 ;;
        --target-call) need_value "$@"; target_call=$2; shift 2 ;;
        --failure-trigger) need_value "$@"; failure_trigger=$2; shift 2 ;;
        --tensor-width) need_value "$@"; tensor_width=$2; shift 2 ;;
        --artifacts-dir) need_value "$@"; artifacts_dir=$2; shift 2 ;;
        --run-id) need_value "$@"; run_id=$2; shift 2 ;;
        --target-prompt-tokens) need_value "$@"; target_prompt_tokens=$2; shift 2 ;;
        --sampling-seed) need_value "$@"; sampling_seed=$2; shift 2 ;;
        --force-use-new) need_value "$@"; force_use_new=$2; shift 2 ;;
        --aiter-module-dir) need_value "$@"; aiter_module_dir=$2; shift 2 ;;
        --expect-capture) need_value "$@"; expect_capture=$2; shift 2 ;;
        --copy-snapshot) copy_snapshot=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; server_args=("$@"); break ;;
        *) echo "ERROR: unknown tool option before --: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -f "$snapshot" ]] || { echo "ERROR: snapshot not found: $snapshot" >&2; exit 2; }
for pair in "attempts:$attempts" "world-size:$world_size" "tensor-width:$tensor_width"; do
    name=${pair%%:*}; value=${pair#*:}
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --$name must be a positive integer" >&2; exit 2; }
done
for pair in "request-index:$request_index" "target-call:$target_call"; do
    name=${pair%%:*}; value=${pair#*:}
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "ERROR: --$name must be a non-negative integer" >&2; exit 2; }
done
[[ -n "$endpoint" ]] || { echo "ERROR: --endpoint is required" >&2; exit 2; }
[[ "$failure_trigger" =~ ^.+:input[0-9]+$ ]] || { echo "ERROR: --failure-trigger must look like module.path:input0" >&2; exit 2; }
[[ -n "$artifacts_dir" ]] || { echo "ERROR: --artifacts-dir is required" >&2; exit 2; }
((${#server_args[@]} > 0)) || { echo "ERROR: native SGLang server arguments are required after --" >&2; exit 2; }
case "$force_use_new" in auto|0|1) ;; *) echo "ERROR: --force-use-new must be auto, 0, or 1" >&2; exit 2 ;; esac
case "$expect_capture" in 0|1) ;; *) echo "ERROR: --expect-capture must be 0 or 1" >&2; exit 2 ;; esac
[[ ${HOST_COREDUMP:-0} == "0" ]] || {
    echo "ERROR: HOST_COREDUMP must be 0; use the dedicated core-capture workflow" >&2
    exit 3
}
if [[ -n "$aiter_module_dir" ]]; then
    [[ -f "$aiter_module_dir/module_custom_all_reduce.so" ]] || {
        echo "ERROR: module_custom_all_reduce.so not found in $aiter_module_dir" >&2
        exit 2
    }
fi

artifacts_dir=$(realpath -m -- "$artifacts_dir")
[[ -n "$run_id" ]] || run_id="$(date -u +%Y%m%dT%H%M%SZ)-aiter-request-capture"
run_dir="$artifacts_dir/$run_id"

export SGLANG_DEBUG_CAPTURE_TENSORS=1
export SGLANG_USE_AITER_AR=1
export USE_AITER_COMM=1
export DISABLE_CUSTOM_ALL_REDUCE=0
export SGLANG_CAPTURE_AITER_AR_DIR="$run_dir/tensors"
export SGLANG_CAPTURE_AITER_AR_CALL=$target_call
export SGLANG_CAPTURE_AITER_AR_LAST_DIM=$tensor_width
export SGLANG_CAPTURE_AITER_AR_STOP=1
export SGLANG_CAPTURE_AITER_AR_TRIGGER=$failure_trigger
export SGLANG_CAPTURE_AITER_AR_SOURCE="$snapshot#request=$request_index"
export SGLANG_AITER_AR_FORCE_USE_NEW=$force_use_new
export SGLANG_SANITIZE_NAN_LOGITS=${SGLANG_SANITIZE_NAN_LOGITS:-1}
export HSA_COREDUMP=${HSA_COREDUMP:-0}
export HOST_COREDUMP=0
if [[ -n "$aiter_module_dir" ]]; then
    export SGLANG_AITER_CAR_MODULE_DIR=$(realpath -- "$aiter_module_dir")
else
    unset SGLANG_AITER_CAR_MODULE_DIR || true
fi

repro_args=(
    --snapshot "$snapshot" --attempts "$attempts" --request-index "$request_index"
    --endpoint "$endpoint" --artifacts-dir "$artifacts_dir" --run-id "$run_id"
    --entrypoint probes
)
[[ -n "$target_prompt_tokens" ]] && repro_args+=(--target-prompt-tokens "$target_prompt_tokens")
[[ -n "$sampling_seed" ]] && repro_args+=(--sampling-seed "$sampling_seed")
((copy_snapshot)) && repro_args+=(--copy-snapshot)
((expect_capture)) && repro_args+=(--expect-target-failure)
((dry_run)) && repro_args+=(--dry-run)

set +e
bash "$ROOT_DIR/run_request_repro.sh" "${repro_args[@]}" -- "${server_args[@]}"
repro_status=$?
set -e
((dry_run)) && exit "$repro_status"

if [[ ! -d "$run_dir" ]]; then
    echo "ERROR: request reproducer failed before creating artifacts" >&2
    exit "$repro_status"
fi

tensor_count=$(find "$run_dir/tensors" -maxdepth 1 -type f -name 'rank*.pt' | wc -l)
metadata_count=$(find "$run_dir/tensors" -maxdepth 1 -type f -name 'rank*.json' | wc -l)
finite_inputs=$(grep -l '"input_finite": true' "$run_dir"/tensors/rank*.json 2>/dev/null | wc -l || true)
captured_markers=$(grep -c 'SGLANG_DEBUG_AITER_AR_NONFINITE_CAPTURED=' "$run_dir/server/launch.log" 2>/dev/null || true)

capture_status=0
if ((repro_status != 0)); then
    capture_status=$repro_status
elif ((expect_capture)); then
    if ((tensor_count != world_size || metadata_count != world_size || finite_inputs != world_size)); then
        capture_status=6
    fi
else
    if ((tensor_count != 0 || captured_markers != 0)); then
        capture_status=7
    fi
fi

if ((capture_status == 0)); then final_status=passed; else final_status=failed; fi
python3 "$ROOT_DIR/_artifacts.py" finish \
    --run-dir "$run_dir" --status "$final_status" --exit-code "$capture_status" --merge \
    --detail "expected_capture=$expect_capture" --detail "tensor_files=$tensor_count" \
    --detail "metadata_files=$metadata_count" --detail "finite_inputs=$finite_inputs"
python3 "$ROOT_DIR/_artifacts.py" manifest --run-dir "$run_dir"

echo "AITER request capture status: $final_status"
echo "Captured tensor files: $tensor_count; finite inputs: $finite_inputs"
echo "Artifacts: $run_dir"
exit "$capture_status"
