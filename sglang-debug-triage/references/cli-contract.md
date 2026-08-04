# CLI contract

## Contents

1. Parameter placement
2. Toolkit environment variables
3. Examples
4. Exit codes
5. Help and dry runs

Use one stable invocation shape across the toolkit:

```text
OPTIONAL_ENV=value tool --tool-option value [tool flags] -- [native SGLang args]
```

## Parameter placement

- Put required toolkit inputs before `--`: snapshots, endpoints, attempt counts,
  artifact roots, selectors, rank counts, and expected tensor dimensions.
- Put optional diagnostic toggles in environment variables.
- Put native SGLang server or benchmark arguments after `--` without rewriting
  their spelling, ordering, or values.
- Reject unknown options before `--`; a misspelled toolkit option must not be
  silently forwarded.
- Do not use environment variables for machine-local model paths, snapshot
  paths, request indexes, or source directories.

Where the same semantic value is available through more than one layer, use:

```text
explicit CLI > environment variable > documented safe default
```

Avoid duplicate controls when possible.

## Toolkit environment variables

| Variable | Default | Meaning |
| --- | ---: | --- |
| `SGLANG_DEBUG_LOG_LEVEL` | `INFO` | Toolkit verbosity |
| `SGLANG_DEBUG_FINITE_CHECKS` | `0` | Enable process-local finite probes |
| `SGLANG_DEBUG_CAPTURE_TENSORS` | `0` | Record selected tensor artifacts |
| `SGLANG_DEBUG_KEEP_SERVER` | `0` | Leave an owned server running after a replay |
| `SGLANG_DEBUG_PROGRESS_EVERY` | `100` | Long-loop progress interval |
| `SGLANG_DEBUG_STOP_ON_FAILURE` | `0` | Stop pressure rounds after the first failed round |
| `HSA_COREDUMP` | `0` | Enable ROCm GPU core capture |
| `HOST_COREDUMP` | `0` | Host core intent; accepted only by the dedicated capture launcher |

Accept only `0` and `1` for Boolean toolkit switches. Never parse Boolean
environment values with shell or Python `eval`.

`SGLANG_*`, `AITER_*`, `HIP_*`, `ROCR_*`, `TORCH_*`, and benchmark runtime
variables owned by upstream software remain upstream interfaces. Record the
relevant values after redaction; do not rename them into a second API.

## Examples

Inspect a trusted snapshot without loading Torch or SGLang:

```bash
python3 -S scripts/inspect_crash_dump.py \
  --snapshot /data/crash_dump.pkl \
  --output /tmp/snapshot-summary.json
```

Launch and replay an archived request:

```bash
scripts/run_request_repro.sh \
  --snapshot /data/crash_dump.pkl \
  --attempts 10 \
  --request-index 1 \
  --endpoint http://127.0.0.1:30000 \
  --artifacts-dir ./artifacts \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

Run the native SGLang serving benchmark against an existing endpoint:

```bash
scripts/run_pressure_test.sh --artifacts-dir ./artifacts --rounds 15 -- \
  --backend sglang-oai-chat \
  --base-url http://127.0.0.1:30000 \
  --dataset-name random \
  --num-prompts 1000 \
  --request-rate 4 \
  --max-concurrency 64 \
  --random-input-len 8000 \
  --random-output-len 500
```

The pressure wrapper detects, in order, `sglang bench serving`,
`python3 -m sglang.benchmark.serving`, and the deprecated
`python3 -m sglang.bench_serving`. It does not start a server or install
dependencies.

Configure request capture on a ready server without initializing native
`--crash-dump-folder` coredump defaults:

```bash
python3 scripts/configure_request_capture.py \
  --endpoint http://127.0.0.1:30000 \
  --crash-dump-dir /data/run/crash_snapshot/captured \
  --dry-run
```

Preview paired ROCm GPU and Linux host-core capture:

```bash
HSA_COREDUMP=1 HOST_COREDUMP=1 \
scripts/core/launch_rocm_core_capture.sh \
  --artifacts-dir ./artifacts \
  --min-free-gb 512 \
  --max-hash-gb 1 \
  --dry-run \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

The dedicated launcher manages `HSA_COREDUMP_FILE`. Native SGLang arguments
remain after `--`. Use `recover_host_core_pattern.sh --apply` only for an exact
recorded-value recovery after an uncatchable supervisor termination.

## Exit codes

| Code | Meaning |
| ---: | --- |
| `0` | Requested test or evidence collection passed |
| `2` | Invalid arguments, input format, or missing file |
| `3` | Preflight, readiness, or required-tool failure |
| `4` | Request, endpoint configuration, benchmark, or comparison failure |
| `5` | Requested evidence was not observed or recovery is required |
| `6+` | Restoration conflict or workflow-specific validation failure |

Always prefer `summary.json` over the shell exit code for detailed status.

## Help and dry runs

Every public command must support `--help`. Commands that launch a server,
run a workload, compile code, or invoke a debugger must support `--dry-run`.
A dry run may inspect executable/module availability but must not create a run
directory, contact a model endpoint, or modify the host.
