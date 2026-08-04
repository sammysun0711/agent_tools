# ROCm host and GPU core capture

## Contents

1. Scope and authority
2. Safety contract
3. Preview and launch
4. Run the reproduction client
5. Interpret capture status
6. Recover after an uncatchable termination
7. Analyze captured cores offline
8. Limitations

## 1. Scope and authority

Use this workflow only when collecting a new ROCm GPU core, Linux host core, or
paired host/GPU core is an explicit objective. Core capture can consume hundreds
of gigabytes, pause a failing process, expose model and request memory, and
temporarily change host-wide Linux crash routing.

Choose the capture types through environment variables:

```text
HSA_COREDUMP=1 HOST_COREDUMP=0  -> GPU core only; no kernel.core_pattern change
HSA_COREDUMP=0 HOST_COREDUMP=1  -> Linux host core only
HSA_COREDUMP=1 HOST_COREDUMP=1  -> paired host and GPU cores
```

At least one value must be `1`. The dedicated launcher manages
`HSA_COREDUMP_FILE`; leave it unset.

## 2. Safety contract

The dedicated launcher:

1. Runs process-only preflight with a default 256 GiB free-space requirement.
2. Holds the normal artifact-root workload lock.
3. Holds a machine-wide host-core lock when `HOST_COREDUMP=1`.
4. Creates a new non-overwriting run before changing host state.
5. Saves the exact current `kernel.core_pattern` in the run.
6. Installs and verifies an absolute run-specific `core.%p` pattern.
7. Gives only the owned server process an unlimited host-core size limit.
8. Restores only when the current pattern still equals the installed pattern.
9. Records the before, active, after, status, and transaction history.
10. Stops only the process group it created.

A common original value is a pipe to `systemd-coredump`. Replacing it means
other processes that crash during the capture window follow the temporary file
pattern. Keep the window short and do not run unrelated workloads concurrently.

Generic launch, replay, pressure, and AITER commands continue to reject
`HOST_COREDUMP=1`. The offline analyzer never modifies the host.

## 3. Preview and launch

Preview the full transaction first:

```bash
HSA_COREDUMP=1 HOST_COREDUMP=1 \
scripts/core/launch_rocm_core_capture.sh \
  --artifacts-dir /data/sglang-debug \
  --run-id planned-core \
  --min-free-gb 512 \
  --max-hash-gb 1 \
  --dry-run \
  -- \
  --model-path /models/model \
  --tp-size 8 \
  --port 30000
```

Remove `--dry-run` to launch. The command remains in the foreground as the
supervisor and waits for the server to exit. Keep this wrapper alive; do not
run the SGLang process independently or detach only its child.

Use absolute native SGLang paths. GPU cores are written as:

```text
<run>/core_dump/gpu/gpucore.<pid>.gpu
```

Host cores are written as:

```text
<run>/core_dump/host/core.<pid>
```

## 4. Run the reproduction client

After the server becomes ready, run one controlled request replay or native
pressure command from another terminal. Do not run the offline analyzer while
the server or wrapper is alive. The wrapper restores the host pattern as soon
as the server exits, then waits for captured file metadata to remain stable
before hashing the artifacts. If restoration fails, it skips this potentially
long wait and reports the restoration failure immediately.

Use `--settle-timeout` and `--stable-seconds` to adjust the bounded stability
check. Metadata stability reduces the chance of analyzing a still-growing file;
it does not prove storage durability after a host failure.

By default, manifest generation computes SHA-256 only for files at most 1 GiB.
Larger cores retain size, mtime, and an explicit skipped-hash status. Set
`--max-hash-gb 0` only when full content hashing time and I/O are intentional.
If a normal or interrupted run cannot establish file stability, the manifest
records non-empty files without content hashes instead of reading changing core
content.

## 5. Interpret capture status

`passed` means the requested evidence was captured and the host pattern was
restored safely:

- GPU-only capture requires at least one non-empty `gpucore.<pid>.gpu`.
- Host-only capture requires at least one non-empty `core.<pid>`.
- Paired capture requires at least one PID with non-empty files in both sets.

It does not mean the underlying SGLang bug was reproduced, localized, or fixed.
Read `server_exit_code`, core counts, paired PIDs, stability status, and restore
status in `summary.json`.

No requested core yields `inconclusive`. A restoration conflict or failure
yields `failed`. The launcher never overwrites a core pattern installed by a
different process after its own installation.

## 6. Recover after an uncatchable termination

Shell traps cannot run after `SIGKILL`, power loss, or some kernel failures.
Before starting another workload, preview the recorded transaction:

```bash
scripts/core/recover_host_core_pattern.sh \
  --run-dir /data/sglang-debug/planned-core \
  --dry-run
```

`--dry-run` is read-only and prints whether recovery would be safe. To obtain a
machine-readable state code without changing the host, omit both `--dry-run`
and `--apply`; that check returns 5 when the recorded temporary value is still
active and 6 when the current value conflicts with both recorded values. Apply
recovery only when the preview reports an exact active-pattern match:

```bash
scripts/core/recover_host_core_pattern.sh \
  --run-dir /data/sglang-debug/planned-core \
  --apply
```

The apply path rechecks while holding the machine-wide lock and still refuses
to overwrite a conflicting value.

## 7. Analyze captured cores offline

After capture is complete and the live workload is isolated, preview analysis:

```bash
scripts/offline/analyze_rocm_coredump.sh \
  --core-dir /data/sglang-debug/planned-core/core_dump/gpu \
  --host-core-dir /data/sglang-debug/planned-core/core_dump/host \
  --executable /usr/bin/python3 \
  --output-dir /data/sglang-debug/planned-core/core_dump/analysis \
  --dry-run
```

Remove `--dry-run` only with explicit debugger authority. Analysis remains a
separate command and never runs automatically after capture.

## 8. Limitations

- A process must receive a core-generating host failure for Linux to write a
  host core; ordinary `SIGTERM` does not.
- Kernel limits, filesystem capacity, container boundaries, dumpable state,
  and ROCm behavior can prevent one side of a pair.
- The default free-space threshold is a guardrail, not a size prediction.
- File metadata can stabilize before remote or layered storage has fully
  persisted the content.
- A GPU core is downstream runtime evidence. Continue value-provenance and
  component A/B work before calling it a source root cause.
