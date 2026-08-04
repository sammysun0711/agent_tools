#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() {
    cat <<'EOF'
Usage:
  launch_debug_server.sh --artifacts-dir DIR [options] -- [SGLang server args]

Launch an SGLang server in a new process group and record its configuration.
All arguments after -- are forwarded unchanged to SGLang.

Required:
  --artifacts-dir DIR       Root for the standard run artifact directory.
  --                        Separator before native SGLang arguments.

Options:
  --run-id ID               Run directory name; default is a UTC timestamp.
  --entrypoint MODE         auto, cli, module, or probes (default: auto).
  --dry-run                 Print the resolved command without creating files.
  -h, --help                Show this help.

Environment diagnostics:
  SGLANG_DEBUG_FINITE_CHECKS=0|1
  SGLANG_CAPTURE_NONFINITE_MODULES=<comma-separated selectors>
  HSA_COREDUMP=0|1          Default: 0. HSA_COREDUMP_FILE is placed in the run.
  HOST_COREDUMP=0|1         Must remain 0 for this generic launcher.

This command never changes kernel.core_pattern and never runs GPU management
utilities. Use scripts/core/launch_rocm_core_capture.sh for planned capture and
the dedicated offline command for analysis.
EOF
}

artifacts_dir=""
run_id=""
run_dir=""
entrypoint=auto
dry_run=0
forwarded=()

while (($#)); do
    case "$1" in
        --artifacts-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --artifacts-dir requires a value" >&2; exit 2; }
            artifacts_dir=$2
            shift 2
            ;;
        --run-id)
            [[ $# -ge 2 ]] || { echo "ERROR: --run-id requires a value" >&2; exit 2; }
            run_id=$2
            shift 2
            ;;
        --run-dir)
            # Internal composition hook used by run_request_repro.sh.
            [[ $# -ge 2 ]] || { echo "ERROR: --run-dir requires a value" >&2; exit 2; }
            run_dir=$2
            shift 2
            ;;
        --entrypoint)
            [[ $# -ge 2 ]] || { echo "ERROR: --entrypoint requires a value" >&2; exit 2; }
            entrypoint=$2
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            forwarded=("$@")
            break
            ;;
        *)
            echo "ERROR: unknown launcher option before --: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$entrypoint" in auto|cli|module|probes) ;; *) echo "ERROR: invalid --entrypoint: $entrypoint" >&2; exit 2 ;; esac
if [[ -z "$run_dir" && -z "$artifacts_dir" ]]; then
    echo "ERROR: --artifacts-dir is required" >&2
    exit 2
fi
if ((${#forwarded[@]} == 0)); then
    echo "ERROR: native SGLang arguments are required after --" >&2
    exit 2
fi
if [[ ${HOST_COREDUMP:-0} != "0" ]]; then
    echo "ERROR: HOST_COREDUMP must be 0; use the dedicated core-capture workflow" >&2
    exit 3
fi

use_probes=0
if [[ ${SGLANG_DEBUG_FINITE_CHECKS:-0} == "1" || -n ${SGLANG_CAPTURE_NONFINITE_MODULES:-} || -n ${SGLANG_CAPTURE_AITER_AR_DIR:-} ]]; then
    use_probes=1
fi
if [[ "$entrypoint" == probes ]]; then
    use_probes=1
elif [[ "$entrypoint" != auto && "$use_probes" == 1 ]]; then
    echo "ERROR: enabled probes require --entrypoint auto or probes" >&2
    exit 2
fi

command=()
if ((use_probes)); then
    command=(python3 "$SCRIPT_DIR/launch_with_probes.py")
elif [[ "$entrypoint" == cli ]]; then
    command=(sglang serve)
elif [[ "$entrypoint" == module ]]; then
    command=(python3 -m sglang.launch_server)
elif command -v sglang >/dev/null 2>&1 && sglang serve --help >/dev/null 2>&1; then
    command=(sglang serve)
else
    command=(python3 -m sglang.launch_server)
fi
command+=("${forwarded[@]}")

if ((dry_run)); then
    printf 'DRY RUN:'
    printf ' %q' "${command[@]}"
    printf '\n'
    echo "HSA_COREDUMP=${HSA_COREDUMP:-0} HOST_COREDUMP=${HOST_COREDUMP:-0}"
    exit 0
fi

if [[ -z "$run_dir" ]]; then
    create_args=(
        create --artifacts-dir "$artifacts_dir" --tool launch_debug_server
        --tool-arg "entrypoint=$entrypoint"
    )
    [[ -n "$run_id" ]] && create_args+=(--run-id "$run_id")
    create_args+=(-- "${forwarded[@]}")
    run_dir=$(python3 "$SCRIPT_DIR/_artifacts.py" "${create_args[@]}")
else
    run_dir=$(realpath -- "$run_dir")
    [[ -d "$run_dir/server" ]] || { echo "ERROR: invalid existing run directory: $run_dir" >&2; exit 2; }
fi

export HSA_COREDUMP=${HSA_COREDUMP:-0}
export HOST_COREDUMP=0
if [[ "$HSA_COREDUMP" == "1" && -z ${HSA_COREDUMP_FILE:-} ]]; then
    export HSA_COREDUMP_FILE="$run_dir/core_dump/gpu/gpucore.%p.gpu"
fi
python3 "$SCRIPT_DIR/_artifacts.py" refresh --run-dir "$run_dir"

RUN_DIR=$run_dir LAUNCHER_PID=$$ python3 - "${command[@]}" <<'PY'
import datetime as dt
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
sensitive = {"--api-key", "--authorization", "--header", "--password", "--token"}
redacted = []
hide = False
for value in args:
    if hide:
        redacted.append("<redacted>")
        hide = False
    elif value.split("=", 1)[0].lower() in sensitive:
        if "=" in value:
            redacted.append(value.split("=", 1)[0] + "=<redacted>")
        else:
            redacted.append(value)
            hide = True
    else:
        redacted.append(value)

run_dir = Path(os.environ["RUN_DIR"])
(run_dir / "server" / "command.json").write_text(
    json.dumps(
        {
            "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "argv": redacted,
            "pid": int(os.environ["LAUNCHER_PID"]),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
PY

echo "SGLang debug server artifacts: $run_dir"
echo "Launching in a new process group; PID will replace launcher PID $$"
exec setsid "${command[@]}" > >(tee -a "$run_dir/server/launch.log") 2>&1
