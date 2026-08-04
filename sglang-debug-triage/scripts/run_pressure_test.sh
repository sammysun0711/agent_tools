#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<'EOF'
Usage:
  run_pressure_test.sh --artifacts-dir DIR [options] -- [SGLang benchmark args]

Run SGLang's native online-serving benchmark against an existing endpoint.
All arguments after -- are forwarded unchanged. This wrapper never starts or
stops a server and never installs benchmark dependencies.

Required:
  --artifacts-dir DIR       Root for standard run artifacts.
  --                        Separator before native benchmark arguments.

Options:
  --run-id ID               Explicit run ID.
  --rounds N                Repeat the unchanged native command (default: 1).
  --server-log FILE         Scan an existing server log for fatal markers.
  --entrypoint MODE         auto, cli, module, or legacy (default: auto).
  --strict                  Reject request loss and fatal server markers.
  --dry-run                 Print the resolved command without running it.
  -h, --help                Show this help.

The wrapper manages --output-file. Do not pass that native option yourself.
Typical native arguments include --backend, --base-url, --dataset-name,
--num-prompts, --request-rate, --max-concurrency, --random-input-len, and
--random-output-len.

Environment:
  SGLANG_DEBUG_STOP_ON_FAILURE=0|1  Stop after the first failed round.
  HOST_COREDUMP must be 0. Pressure never modifies kernel.core_pattern.
EOF
}

artifacts_dir=""
run_id=""
rounds=1
server_log=""
entrypoint=auto
strict=0
dry_run=0
bench_args=()

need_value() {
    [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
}

while (($#)); do
    case "$1" in
        --artifacts-dir) need_value "$@"; artifacts_dir=$2; shift 2 ;;
        --run-id) need_value "$@"; run_id=$2; shift 2 ;;
        --rounds) need_value "$@"; rounds=$2; shift 2 ;;
        --server-log) need_value "$@"; server_log=$2; shift 2 ;;
        --entrypoint) need_value "$@"; entrypoint=$2; shift 2 ;;
        --strict) strict=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; bench_args=("$@"); break ;;
        *) echo "ERROR: unknown tool option before --: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n "$artifacts_dir" ]] || { echo "ERROR: --artifacts-dir is required" >&2; exit 2; }
[[ "$rounds" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --rounds must be a positive integer" >&2; exit 2; }
((${#bench_args[@]} > 0)) || { echo "ERROR: native SGLang benchmark arguments are required after --" >&2; exit 2; }
case "$entrypoint" in auto|cli|module|legacy) ;; *) echo "ERROR: invalid --entrypoint: $entrypoint" >&2; exit 2 ;; esac
[[ -z "$server_log" || -f "$server_log" ]] || { echo "ERROR: server log not found: $server_log" >&2; exit 2; }
stop_on_failure=${SGLANG_DEBUG_STOP_ON_FAILURE:-0}
case "$stop_on_failure" in 0|1) ;; *) echo "ERROR: SGLANG_DEBUG_STOP_ON_FAILURE must be 0 or 1" >&2; exit 2 ;; esac
[[ ${HOST_COREDUMP:-0} == "0" ]] || {
    echo "ERROR: HOST_COREDUMP must be 0; use the dedicated core-capture workflow" >&2
    exit 3
}

expected_requests=""
for ((index = 0; index < ${#bench_args[@]}; index++)); do
    value=${bench_args[index]}
    case "$value" in
        --output-file|--output-file=*)
            echo "ERROR: --output-file is managed by the wrapper" >&2
            exit 2
            ;;
        --num-prompts)
            ((index + 1 < ${#bench_args[@]})) || { echo "ERROR: --num-prompts requires a value" >&2; exit 2; }
            expected_requests=${bench_args[index + 1]}
            ;;
        --num-prompts=*) expected_requests=${value#*=} ;;
    esac
done
if [[ -n "$expected_requests" && ! "$expected_requests" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --num-prompts must be a positive integer" >&2
    exit 2
fi

module_available() {
    python3 - "$1" <<'PY' >/dev/null 2>&1
import importlib.util
import sys
raise SystemExit(0 if importlib.util.find_spec(sys.argv[1]) else 1)
PY
}

bench_command=()
if [[ "$entrypoint" == cli ]]; then
    bench_command=(sglang bench serving)
elif [[ "$entrypoint" == module ]]; then
    bench_command=(python3 -m sglang.benchmark.serving)
elif [[ "$entrypoint" == legacy ]]; then
    bench_command=(python3 -m sglang.bench_serving)
elif command -v sglang >/dev/null 2>&1 && sglang bench serving --help >/dev/null 2>&1; then
    bench_command=(sglang bench serving)
elif module_available sglang.benchmark.serving; then
    bench_command=(python3 -m sglang.benchmark.serving)
elif module_available sglang.bench_serving; then
    bench_command=(python3 -m sglang.bench_serving)
else
    echo "ERROR: no supported SGLang serving benchmark entrypoint was found" >&2
    exit 3
fi

if ((dry_run)); then
    printf 'DRY RUN:'
    printf ' %q' "${bench_command[@]}" "${bench_args[@]}" --output-file '<artifacts>/client/round-NNNN/benchmark.jsonl'
    printf '\n'
    echo "Would run $rounds round(s); stop on failure: $stop_on_failure"
    [[ -n "$server_log" ]] && echo "Would scan server log: $server_log"
    exit 0
fi

create_args=(
    create --artifacts-dir "$artifacts_dir" --tool run_pressure_test
    --tool-arg "entrypoint=$entrypoint"
    --tool-arg "rounds=$rounds"
    --tool-arg "stop_on_failure=$stop_on_failure"
)
[[ -n "$run_id" ]] && create_args+=(--run-id "$run_id")
[[ -n "$server_log" ]] && create_args+=(--tool-arg "server_log=$server_log")
create_args+=(-- "${bench_args[@]}")
run_dir=$(python3 "$SCRIPT_DIR/_artifacts.py" "${create_args[@]}")
round_summaries=()
exit_status=0
attempted_rounds=0
for ((round = 1; round <= rounds; round++)); do
    round_name=$(printf 'round-%04d' "$round")
    round_dir="$run_dir/client/$round_name"
    mkdir -p "$round_dir"
    results_file="$round_dir/benchmark.jsonl"
    round_summary="$round_dir/summary.json"
    round_summaries+=("$round_summary")
    attempted_rounds=$round

    echo "Pressure round $round/$rounds"
    set +e
    "${bench_command[@]}" "${bench_args[@]}" --output-file "$results_file" \
        2>&1 | tee "$round_dir/benchmark.log"
    benchmark_status=${PIPESTATUS[0]}
    set -e

    validator_args=(
        --results "$results_file" --benchmark-exit-code "$benchmark_status"
        --output "$round_summary"
    )
    [[ -n "$expected_requests" ]] && validator_args+=(--expected-requests "$expected_requests")
    [[ -n "$server_log" ]] && validator_args+=(--server-log "$server_log")
    ((strict)) && validator_args+=(--strict)

    set +e
    if [[ -f "$results_file" ]]; then
        python3 "$SCRIPT_DIR/validate_pressure_results.py" "${validator_args[@]}"
        validation_status=$?
    else
        validation_status=4
    fi
    set -e

    round_status=$benchmark_status
    ((round_status == 0)) && round_status=$validation_status
    if ((round_status != 0)); then
        ((exit_status == 0)) && exit_status=$round_status
        if ((stop_on_failure)); then
            echo "Stopping after failed pressure round $round/$rounds"
            break
        fi
    fi
done

python3 - "$run_dir/summary.json" "$rounds" "$attempted_rounds" \
    "$stop_on_failure" "${round_summaries[@]}" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
requested = int(sys.argv[2])
attempted = int(sys.argv[3])
stop_on_failure = bool(int(sys.argv[4]))
records = []
for index, value in enumerate(sys.argv[5:], 1):
    path = Path(value)
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
    else:
        record = {
            "status": "failed",
            "benchmark_exit_code": None,
            "completed_requests": 0,
            "expected_requests": None,
            "error": "round summary was not produced",
        }
    records.append(
        {
            "round": index,
            "summary_path": str(path.relative_to(output.parent)),
            **record,
        }
    )

passed = sum(record.get("status") == "passed" for record in records)
failed = len(records) - passed
summary = {
    "schema_version": 1,
    "status": "passed" if attempted == requested and failed == 0 else "failed",
    "requested_rounds": requested,
    "attempted_rounds": attempted,
    "passed_rounds": passed,
    "failed_rounds": failed,
    "stopped_early": attempted < requested,
    "stop_on_failure": stop_on_failure,
    "rounds": records,
}
output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

if ((exit_status == 0 && attempted_rounds == rounds)); then
    final_status=passed
else
    final_status=failed
    ((exit_status == 0)) && exit_status=4
fi
python3 "$SCRIPT_DIR/_artifacts.py" finish \
    --run-dir "$run_dir" --status "$final_status" --exit-code "$exit_status" --merge \
    --detail "benchmark_entrypoint=$(printf '%s ' "${bench_command[@]}")" \
    --detail "requested_rounds=$rounds" --detail "attempted_rounds=$attempted_rounds"
python3 "$SCRIPT_DIR/_artifacts.py" manifest --run-dir "$run_dir"

echo "Pressure test status: $final_status"
echo "Artifacts: $run_dir"
exit "$exit_status"
