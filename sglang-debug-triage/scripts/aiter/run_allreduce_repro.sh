#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

usage() {
    cat <<'EOF'
Usage:
  run_allreduce_repro.sh --world-size N --artifacts-dir DIR [options]

Compare AITER custom all-reduce against an RCCL reference in eager mode,
CUDA Graph mode, or both. Inputs may be per-rank captures, one shared tensor,
or deterministic synthetic tensors.

Required:
  --world-size N             Tensor-parallel world size.
  --artifacts-dir DIR        Root for standard run artifacts.

Input options (mutually exclusive):
  --input-dir DIR            Directory containing rank0.pt ... rankN.pt.
  --input-file FILE          One tensor file loaded by every rank.
  --shape DIMS               Comma-separated shape (default: 1,4096).
  --dtype TYPE               auto, bfloat16, float16, or float32.
  --seed N                   Synthetic input seed (default: 285943252).

Execution options:
  --profile NAME             minimal or qwen-graph (default: minimal).
  --mode MODE                eager, graph, or both (default: both).
  --eager-iterations N       Default: 20.
  --iterations N             CUDA Graph replays (default: 1000).
  --graphs N                 Captured graphs; qwen-graph default: 20.
  --calls-per-graph N        Calls per graph; qwen-graph default: 120.
  --progress-every N         Progress interval (default: 100).
  --atol VALUE               Absolute tolerance (default: 0.125).
  --rtol VALUE               Relative tolerance (default: 0.02).
  --run-id ID                Explicit run ID.
  --dry-run                  Print the torchrun command without running it.
  -h, --help                 Show this help.

Environment:
  HOST_COREDUMP must be 0. This workflow never modifies kernel.core_pattern.
EOF
}

world_size=""
artifacts_dir=""
run_id=""
input_dir=""
input_file=""
shape=1,4096
dtype=""
seed=285943252
profile=minimal
mode=both
eager_iterations=20
iterations=1000
graphs=""
calls_per_graph=""
progress_every=${SGLANG_DEBUG_PROGRESS_EVERY:-100}
atol=0.125
rtol=0.02
dry_run=0

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --world-size) need_value "$@"; world_size=$2; shift 2 ;;
        --artifacts-dir) need_value "$@"; artifacts_dir=$2; shift 2 ;;
        --run-id) need_value "$@"; run_id=$2; shift 2 ;;
        --input-dir) need_value "$@"; input_dir=$2; shift 2 ;;
        --input-file) need_value "$@"; input_file=$2; shift 2 ;;
        --shape) need_value "$@"; shape=$2; shift 2 ;;
        --dtype) need_value "$@"; dtype=$2; shift 2 ;;
        --seed) need_value "$@"; seed=$2; shift 2 ;;
        --profile) need_value "$@"; profile=$2; shift 2 ;;
        --mode) need_value "$@"; mode=$2; shift 2 ;;
        --eager-iterations) need_value "$@"; eager_iterations=$2; shift 2 ;;
        --iterations) need_value "$@"; iterations=$2; shift 2 ;;
        --graphs) need_value "$@"; graphs=$2; shift 2 ;;
        --calls-per-graph) need_value "$@"; calls_per_graph=$2; shift 2 ;;
        --progress-every) need_value "$@"; progress_every=$2; shift 2 ;;
        --atol) need_value "$@"; atol=$2; shift 2 ;;
        --rtol) need_value "$@"; rtol=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$world_size" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --world-size must be a positive integer" >&2; exit 2; }
[[ -n "$artifacts_dir" ]] || { echo "ERROR: --artifacts-dir is required" >&2; exit 2; }
[[ ${HOST_COREDUMP:-0} == "0" ]] || {
    echo "ERROR: HOST_COREDUMP must be 0; use the dedicated core-capture workflow" >&2
    exit 3
}
[[ -z "$input_dir" || -z "$input_file" ]] || { echo "ERROR: use only one of --input-dir and --input-file" >&2; exit 2; }
[[ -z "$input_dir" || -d "$input_dir" ]] || { echo "ERROR: input directory not found: $input_dir" >&2; exit 2; }
[[ -z "$input_file" || -f "$input_file" ]] || { echo "ERROR: input file not found: $input_file" >&2; exit 2; }
case "$profile" in
    minimal)
        : "${graphs:=1}"
        : "${calls_per_graph:=1}"
        ;;
    qwen-graph)
        : "${graphs:=20}"
        : "${calls_per_graph:=120}"
        ;;
    *) echo "ERROR: --profile must be minimal or qwen-graph" >&2; exit 2 ;;
esac
case "$mode" in eager|graph|both) ;; *) echo "ERROR: --mode must be eager, graph, or both" >&2; exit 2 ;; esac
if [[ -z "$dtype" ]]; then
    if [[ -n "$input_dir" || -n "$input_file" ]]; then dtype=auto; else dtype=bfloat16; fi
fi
case "$dtype" in auto|bfloat16|float16|float32) ;; *) echo "ERROR: unsupported --dtype: $dtype" >&2; exit 2 ;; esac

for value in "$eager_iterations" "$iterations" "$graphs" "$calls_per_graph" "$progress_every"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: iteration and graph values must be positive integers" >&2; exit 2; }
done

python_args=(
    --world-size "$world_size" --shape "$shape" --dtype "$dtype" --seed "$seed"
    --mode "$mode" --eager-iterations "$eager_iterations" --iterations "$iterations"
    --graphs "$graphs" --calls-per-graph "$calls_per_graph"
    --progress-every "$progress_every" --atol "$atol" --rtol "$rtol" --dump-inputs
)
[[ -n "$input_dir" ]] && python_args+=(--input-dir "$input_dir")
[[ -n "$input_file" ]] && python_args+=(--input-file "$input_file")

if ((dry_run)); then
    "$ROOT_DIR/safety_preflight.sh" --artifacts-dir "$artifacts_dir" --dry-run
    printf 'DRY RUN: torchrun --standalone --nnodes=1 --nproc-per-node=%q %q' "$world_size" "$SCRIPT_DIR/aiter_allreduce_repro.py"
    printf ' %q' "${python_args[@]}" --output-dir '<artifacts>/tensors'
    printf '\n'
    exit 0
fi

mkdir -p "$artifacts_dir"
exec 9>"$artifacts_dir/.sglang-debug.lock"
flock -n 9 || { echo "ERROR: another debug workload holds the artifact lock" >&2; exit 3; }
"$ROOT_DIR/safety_preflight.sh" --artifacts-dir "$artifacts_dir"

create_args=(
    create --artifacts-dir "$artifacts_dir" --tool aiter_allreduce_repro
    --tool-arg "world_size=$world_size" --tool-arg "profile=$profile"
    --tool-arg "mode=$mode" --tool-arg "shape=$shape" --tool-arg "dtype=$dtype"
    --tool-arg "graphs=$graphs" --tool-arg "calls_per_graph=$calls_per_graph"
)
[[ -n "$run_id" ]] && create_args+=(--run-id "$run_id")
run_dir=$(python3 "$ROOT_DIR/_artifacts.py" "${create_args[@]}")
python_args+=(--output-dir "$run_dir/tensors")

export PYTHONUNBUFFERED=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
set +e
torchrun --standalone --nnodes=1 --nproc-per-node="$world_size" \
    "$SCRIPT_DIR/aiter_allreduce_repro.py" "${python_args[@]}" \
    2>&1 | tee "$run_dir/client/driver.log"
repro_status=${PIPESTATUS[0]}
set -e

if [[ -f "$run_dir/tensors/summary.json" ]]; then
    cp -- "$run_dir/tensors/summary.json" "$run_dir/summary.json"
fi
if ((repro_status == 0)); then final_status=passed; else final_status=failed; fi
python3 "$ROOT_DIR/_artifacts.py" finish \
    --run-dir "$run_dir" --status "$final_status" --exit-code "$repro_status" --merge
python3 "$ROOT_DIR/_artifacts.py" manifest --run-dir "$run_dir"

echo "AITER all-reduce reproducer status: $final_status"
echo "Artifacts: $run_dir"
exit "$repro_status"
