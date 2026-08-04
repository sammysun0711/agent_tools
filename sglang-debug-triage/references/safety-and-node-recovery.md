# Safety and node recovery

## Contents

1. Safe defaults
2. Process-only preflight
3. Core capture boundaries
4. Disk and instrumentation hazards
5. Owned-process cleanup
6. Recovery decision

## 1. Safe defaults

- Default `HSA_COREDUMP=0` and `HOST_COREDUMP=0`.
- Enable GPU core capture only by explicitly setting `HSA_COREDUMP=1`.
- Never let generic launch, replay, pressure, or AITER scripts modify
  `kernel.core_pattern`.
- Permit host-pattern changes only in `scripts/core/launch_rocm_core_capture.sh`
  and its exact-match recovery companion.
- Never run ROCgdb automatically after a live failure.
- Never call `rocm-smi`, `amd-smi`, GPU reset, or KFD management utilities from
  preflight code.
- Hold one workload lock and stop only the process group created by the tool.
- Refuse a new workload when an uninterruptible `D`-state task or unexpected
  SGLang workload is present.

## 2. Process-only preflight

A GPU management query can itself enter uninterruptible kernel sleep when the
ROCm/KFD stack is unhealthy. A userspace timeout cannot reap a `D`-state task.
Repeated confirmation queries may make recovery harder. Inspect `/proc` via
`ps` first and stop if the node already shows unhealthy tasks.

Do not kill externally owned monitoring such as `watch rocm-smi`. Record it and
leave ownership decisions to the operator.

## 3. Core capture boundaries

`HSA_COREDUMP_FILE` controls ROCm GPU-core output and does not require
`kernel.core_pattern`. The generic launcher places it under the run's
`core_dump/gpu/` directory when `HSA_COREDUMP=1`.

`kernel.core_pattern` controls future host-core capture, not analysis of an
existing core. The toolkit's offline analyzer never changes it. If a dedicated
operator-owned host-core capture procedure changes the pattern, it must:

1. Hold a machine-wide lock.
2. Save the exact previous value.
3. Set an absolute, run-specific destination.
4. Restore on success, error, and signal.
5. Restore only if the current value is still the value it installed.
6. Record the before, active, and restored values.

The dedicated core-capture launcher implements this transaction and keeps the
supervisor alive while the server runs. It marks the capture successful only
when requested core files exist; paired capture additionally requires a common
PID. Read [rocm-core-capture.md](rocm-core-capture.md) before using it.

No trap can restore after `SIGKILL` or power loss. Use
`scripts/core/recover_host_core_pattern.sh --run-dir DIR --dry-run` before
another workload. Apply recovery only when the current pattern exactly matches
the recorded temporary pattern. Never overwrite a conflicting value.

Request capture is not core capture. Prefer runtime `/configure_logging`
configuration after readiness. In SGLang versions where
`--crash-dump-folder` auto-enables CUDA coredump defaults, set
`SGLANG_PYSPY_DUMP_BEFORE_CRASH=0`,
`SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0`,
`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=0`, and
`CUDA_ENABLE_USER_TRIGGERED_COREDUMP=0` when request snapshots are the only
objective.

## 4. Disk and instrumentation hazards

Estimate storage before enabling core or tensor dumping. In the Qwen case, an
unfiltered kernel API level-10 dump generated about 1.5 TB during startup.
Keep kernel dumps off by default and use a narrow include filter when required.

Do not copy large snapshots by default. Record their path, size, mtime, and
SHA-256; use `--copy-snapshot` only when the portability benefit outweighs
storage and prompt-privacy costs.

## 5. Owned-process cleanup

Start a debug server in a new process group. On exit:

1. Send `TERM` to the negative owned PGID.
2. Wait a bounded interval.
3. Send `KILL` only to the same owned PGID if it remains alive.
4. Never match and kill processes by broad command-name patterns.

`SGLANG_DEBUG_KEEP_SERVER=1` is an explicit exception. Record the surviving
PGID and tell the operator that artifacts may continue changing.

## 6. Recovery decision

If the GPU stack is unhealthy but no safe userspace action can restore it,
stop experimentation. Preserve process-only evidence and request external node
recovery or reboot authority. A reboot is an operational recovery, not a root
cause, and must not be initiated implicitly by this toolkit.

Analyze existing cores only after the live workload is isolated:

```bash
scripts/offline/analyze_rocm_coredump.sh \
  --core-dir /data/core-run/core_dump/gpu \
  --host-core-dir /data/core-run/core_dump/host \
  --executable /usr/bin/python3 \
  --output-dir /data/core-run/core_dump/analysis \
  --dry-run
```
